"""PDCA#19: moomoo証券の「AIチャート予測」と同じ考え方（似たチャート探し）を、株コンパスの銘柄で再現して実力を測る。

moomooの公式説明（2026-12-19に確認）: 過去30日間のローソク足が似ている100銘柄を抽出し、その翌営業日に上昇した銘柄の割合と、
今後20営業日の価格推移を表示する。夜間の海外情報は使っていない（説明に出てこない）。画像認識の詳細は非公開なので、
ここでは「30日間の始値・高値・安値・終値の形（水準と振れ幅をそろえた120個の数字）の近さ」で似たチャートを探す。
先読みなし: 各四半期の予測には、答えがその四半期より前に確定しているチャートだけを使う。

使い方: python research/analog.py          # 単体の実力
        python research/analog.py --model  # 本番モデルに材料として足した時の効果も
"""
import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import forecast.overnight as ov  # noqa: E402
import research.experiment as ex  # noqa: E402
import research.newinfo as ni  # noqa: E402

W, K, H = 30, 100, 20  # 似ているかを見る日数・抽出する件数・先の予測（営業日）


def windows(px: pd.DataFrame, tks: list[str], mode: str):
    """全銘柄・全日の30日チャートを、形だけのベクトルにする。返り値: X, 日付, 銘柄, 翌日の騰落, 20日後の騰落, 答えが確定した日"""
    C, O, Hi, L = (ov._clean_spikes(px[k]) for k in ("Close", "Open", "High", "Low"))
    Xs, meta = [], []
    for s in tks:
        if s not in C.columns:
            continue
        d = pd.DataFrame({"o": O[s], "h": Hi[s], "l": L[s], "c": C[s]}).dropna()
        if len(d) < W + H + 5:
            continue
        a = d.to_numpy(np.float64)
        n = len(d) - W + 1
        w = np.lib.stride_tricks.sliding_window_view(a, W, axis=0)  # (n, 4, W)
        w = w[:, 3:, :] if mode == "close" else w
        w = w.reshape(n, -1)
        x = w - w.mean(1, keepdims=True)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)  # 内積＝形の相関
        c, dt = a[:, 3], d.index
        e = np.arange(W - 1, len(d))
        r1 = np.full(n, np.nan)
        r1[:-1] = c[e[:-1] + 1] / c[e[:-1]] - 1
        r20 = np.full(n, np.nan)
        r20[:-H] = c[e[:-H] + H] / c[e[:-H]] - 1
        d1 = np.full(n, np.datetime64("2100-01-01"), "datetime64[ns]")
        d1[:-1] = dt[e[:-1] + 1].values
        d20 = np.full(n, np.datetime64("2100-01-01"), "datetime64[ns]")
        d20[:-H] = dt[e[:-H] + H].values
        Xs.append(x.astype(np.float32))
        meta.append(pd.DataFrame({"date": dt[e], "tk": s, "r1": r1, "r20": r20, "d1": d1, "d20": d20}))
    return np.vstack(Xs), pd.concat(meta, ignore_index=True)


def search(X, M, folds, k=K):
    """四半期ごとに、それより前に答えが出ているチャートから最も似た k 件を探し、上昇の割合を出す。"""
    out = []
    end = M.date.max() + pd.Timedelta(days=1)
    for i, f0 in enumerate(folds):
        f1 = folds[i + 1] if i + 1 < len(folds) else end
        q = np.flatnonzero((M.date >= f0) & (M.date < f1))
        for col, dc, name in (("r1", "d1", "up1"), ("r20", "d20", "up20")):
            lib = np.flatnonzero((M[dc] < f0) & M[col].notna())
            y = (M[col].to_numpy()[lib] > 0).astype(np.float32)
            z = (M[col].to_numpy()[lib] != 0)
            L = X[lib]
            res, sim = np.empty(len(q), np.float32), np.empty(len(q), np.float32)
            for b in range(0, len(q), 512):
                S = X[q[b:b + 512]] @ L.T
                top = np.argpartition(-S, k, axis=1)[:, :k]
                res[b:b + 512] = (y[top] * z[top]).sum(1) / np.maximum(z[top].sum(1), 1)  # 上昇数÷(上昇+下落)
                sim[b:b + 512] = np.take_along_axis(S, top, 1).mean(1)
            if name == "up1":
                d = M.loc[q, ["date", "tk", "r1", "r20"]].assign(up1=res, sim=sim, base1=y.mean())
            else:
                d = d.assign(up20=res, base20=y.mean())
        out.append(d)
        print(f"  {f0.date()}〜 検索先{len(lib):,}件 質問{len(q):,}件", flush=True)
    return pd.concat(out)


def daily_acc(d, p, y, thr=.5):
    """日ごとの的中率の平均と標準誤差（同じ日の銘柄は一緒に動くため日単位で数える）。"""
    d = d[d[y].notna() & (d[y] != 0) & d[p].notna()]
    a = (((d[p] > thr) == (d[y] > 0)).astype(float)).groupby(d.date).mean() * 100
    return a.mean(), a.std(ddof=1) / np.sqrt(len(a)), len(a), len(d)


def rel_ic(d, p, y):
    d = d[d[y].notna() & d[p].notna()]
    v = d.groupby("date").apply(lambda g: g[p].corr(g[y], method="spearman") if len(g) >= 30 else np.nan).dropna()
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="store_true")
    a = ap.parse_args()
    panel, _, px5 = ni.base_panel()
    tks = sorted(panel.tk.unique())
    px10 = ex.load_px("10y", False)
    cut = px5.index[0]
    cols = [c for c in px10.columns if c[1] in set(tks) and c in px5.columns]
    r = (px5["Close"][tks].reindex(px5.index[:60]) / px10["Close"].reindex(columns=tks).reindex(px5.index[:60])).median()  # 取得日の違いによる配当調整の差をつなぐ
    old = px10.loc[px10.index < cut, cols].copy()
    for f in ("Open", "High", "Low", "Close"):
        for t in tks:
            if (f, t) in old.columns and np.isfinite(r[t]):
                old[(f, t)] = old[(f, t)] * r[t]
    px = pd.concat([old, px5[cols]])
    folds = pd.date_range(end=panel.date.max(), periods=15, freq="QS")
    for mode in ("ohlc", "close"):
        path = os.path.join(ex.CACHE, f"analog_{mode}.pkl")
        if os.path.exists(path):
            R = pickle.load(open(path, "rb"))
        else:
            X, M = windows(px, tks, mode)
            print(f"{mode}: チャート{len(X):,}枚 {M.date.min().date()}〜{M.date.max().date()}", flush=True)
            R = search(X, M, folds if not a.model else pd.date_range(end=panel.date.max(), periods=19, freq="QS"))
            pickle.dump(R, open(path, "wb"))
        R = R.merge(panel[["date", "tk", "y_cc", "y_gap", "y_rel"]], on=["date", "tk"])
        E = R[R.date >= folds[0]]
        for lab, D in (("直近8四半期", E[E.date >= folds[6]]), ("古い6四半期", E[E.date < folds[6]])):
            m1, s1, n, cnt = daily_acc(D, "up1", "y_cc")
            m2, s2, *_ = daily_acc(D, "up20", "r20")
            st = D[(D.up1 >= .6) | (D.up1 <= .4)]
            m3, s3, n3, c3 = daily_acc(st, "up1", "y_cc")
            hit = ((D.up1 > .5) == (D.y_cc > 0))[D.y_cc != 0].mean() * 100
            up = (D.y_cc > 0)[D.y_cc.notna() & (D.y_cc != 0)].mean() * 100
            up20 = (D.r20 > 0)[D.r20.notna()].mean() * 100
            ic, ise = rel_ic(D, "up1", "y_cc")
            ic20, ise20 = rel_ic(D, "up20", "r20")
            print(f"[{mode}] {lab} {n}日/{cnt:,}件 類似度{D.sim.mean():.2f} | 翌日の向き {hit:.1f}%（日平均{m1:.1f}±{s1:.1f}、常に『上』なら{up:.1f}%）"
                  f" | 60%以上/40%以下の時だけ {m3:.1f}±{s3:.1f}%（{c3:,}件） | 20日後 {m2:.1f}±{s2:.1f}%（常に『上』なら{up20:.1f}%）"
                  f" | 選び分けの順位相関 翌日{ic:+.3f}±{ise:.3f} 20日後{ic20:+.3f}±{ise20:.3f}", flush=True)
    if a.model:
        R = pickle.load(open(os.path.join(ex.CACHE, "analog_ohlc.pkl"), "rb"))
        P = panel.merge(R[["date", "tk", "up1", "up20"]], on=["date", "tk"], how="left")
        base = ov._validate(P, quarters=8, keep_preds=True)
        cand = ov._validate(P, quarters=8, feats=ov.FEATURES + ["up1", "up20"], keep_preds=True)
        for n, v in (("本番", base), ("本番+似たチャート", cand)):
            print(n, "終値", v["y_cc"]["accuracy"], "寄付き", v["y_gap"]["accuracy"], "AUC", v["y_cc"]["auc"], v["y_gap"]["auc"], flush=True)
        print("差 終値", ex.paired(base, cand, "y_cc"), "寄付き", ex.paired(base, cand, "y_gap"), flush=True)


if __name__ == "__main__":
    main()
