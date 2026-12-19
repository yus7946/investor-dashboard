"""PDCA#19: 引け後の適時開示の効果を検証し、本番用の係数（data/event_model.json）を作る。

先読みなし: 四半期ごとに、それより前の開示と翌日の反応だけで点数の係数（1段目）を学習。2段目（確率の合わせ直し）も、
それより前の四半期の「先読みなしの予測」だけで学習して答え合わせする。
使い方: python research/events.py [--refresh] [--save]   （3か月に1回ほど --refresh --save で係数を更新する）
"""
import argparse
import json
import os
import pickle
import sys
import time
import warnings
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402

import data.tdnet as td  # noqa: E402
import forecast.overnight as ov  # noqa: E402
import research.experiment as ex  # noqa: E402
import research.newinfo as ni  # noqa: E402
import research.relative2 as r2  # noqa: E402
from data.universe import MASTER  # noqa: E402

Q, GAP = 14, pd.Timedelta(days=3)
YS = {"y_cc": ov.FEATURES, "y_gap": ov.FEATURES, "y_rel": ov.FEATURES_REL}


def load_tdnet(refresh: bool) -> pd.DataFrame:
    path = os.path.join(ex.CACHE, "tdnet_all.pkl")
    if os.path.exists(path) and not refresh:
        return pickle.load(open(path, "rb"))
    out = []
    for t, _ in MASTER:  # 銘柄ごとに1回（全期間）。相手のサーバーに負担をかけないよう間をあける
        out.append(td.fetch(t[:4], 3000))
        time.sleep(0.7)
    D = pd.concat(out)
    pickle.dump(D, open(path, "wb"))
    return D


def assign_rows(D: pd.DataFrame, jp: pd.DatetimeIndex) -> np.ndarray:
    """開示時刻→その開示を知って予報できる最初の行t（t日の大引け後〜翌営業日6:00の開示→t）。場中・6時以降の開示は-1。"""
    day, hr = D["at"].dt.normalize(), D["at"].dt.hour + D["at"].dt.minute / 60
    close = np.where(day >= pd.Timestamp("2024-11-05"), 15.5, 15.0)  # 東証の大引けは2024-11-05から15:30
    pos, isday = jp.searchsorted(day), np.isin(day.values, jp.values)
    return np.where(isday & (hr >= close), pos, np.where(~isday, pos - 1, np.where(hr < td.CUTOFF_HOUR, pos - 1, -1)))


def reactions(px5: pd.DataFrame, tks: list[str]):
    """寄付きギャップと前日比の「その日の平均との差」（10年分。古い取得分とつなぐ）。"""
    px10, cut, G, R = ex.load_px("10y", False), px5.index[0], [], []
    for p, sel in ((px10, lambda i: i < cut), (px5, lambda i: i >= cut)):
        o, c = (ov._clean_spikes(p[f].reindex(columns=tks)) for f in ("Open", "Close"))
        c = c[sel(c.index)]
        c = c[c.notna().mean(axis=1) > .3]
        G.append(o.reindex(c.index) / c.shift(1) - 1)
        R.append(c / c.shift(1) - 1)
    G, R = pd.concat(G), pd.concat(R)
    return G.sub(G.mean(axis=1), axis=0), R.sub(R.mean(axis=1), axis=0), R.rolling(60, min_periods=20).std()


def build_docs(D, px5, tks) -> pd.DataFrame:
    G, R, vol = reactions(px5, tks)
    jp, T = G.index, len(G)
    D = D[D.tk.isin(tks) & (D["at"] >= jp[0])].copy()
    D["row"] = assign_rows(D, jp)
    doc = D[D.row >= 0].groupby(["tk", "row"]).title.agg(" ／ ".join).reset_index()
    doc = pd.concat([doc, td.categories(doc.title)], axis=1)
    c, r = doc.tk.map({s: i for i, s in enumerate(G.columns)}).to_numpy(), doc.row.to_numpy()
    v, n, last = vol.to_numpy()[r, c], np.minimum(r + 1, T - 1), r + 1 >= T
    for k, M in (("yg", G), ("yc", R)):
        doc[k] = np.where(last, np.nan, np.clip(M.to_numpy()[n, c] / v, -6, 6))  # ふだんの値動き＝1の単位
    doc["date"] = jp[r]
    return doc


def fit_score(tr: pd.DataFrame) -> dict:
    tr = tr[tr.yg.notna() & tr.yc.notna()]
    X, out = tr[list(td.CATS)].to_numpy(), {}
    for k, y in (("g", tr.yg), ("c", tr.yc), ("abs", tr.yc.abs())):
        m = Ridge(alpha=10).fit(X, y)
        out[k] = {"coef": [round(float(x), 4) for x in m.coef_], "b": round(float(m.intercept_), 4)}
    return {"cats": list(td.CATS), "score": out}


def walk(panel, doc):
    """先読みなしの予測（本番モデル）と、その時点までの開示だけで学んだ点数を並べる。"""
    folds = pd.date_range(end=panel.date.max(), periods=Q + 1, freq="QS")
    cats = doc[list(td.CATS)].to_numpy() > 0
    sc = np.full((len(doc), 3), np.nan)
    for i, f0 in enumerate(folds):
        f1 = folds[i + 1] if i + 1 < len(folds) else pd.Timestamp("2100-01-01")
        te = np.flatnonzero((doc.date >= f0) & (doc.date < f1))
        if len(te):
            m = fit_score(doc[doc.date < f0 - 2 * GAP])
            sc[te] = np.column_stack(td.score([[c for c, h in zip(td.CATS, cats[j]) if h] for j in te], m))
    E = doc[["date", "tk", "kessan"]].assign(hit=cats.any(axis=1), g=sc[:, 0], c=sc[:, 1], a=sc[:, 2]).dropna()
    out = {}
    for y, feats in YS.items():
        d, P = ov._labeled(panel, y), []
        for i, f0 in enumerate(folds):
            f1 = folds[i + 1] if i + 1 < len(folds) else d.date.max() + pd.Timedelta(days=1)
            tr, te = d[d.date < f0 - GAP], d[(d.date >= f0) & (d.date < f1)]
            if len(te) and len(tr) >= 20000:
                P.append(te[["date", "tk", "label", "y_cc", "adr_imp", "pred_ridge_adr", "vol20"]].assign(
                    p=ov._model().fit(tr[feats], tr.label).predict_proba(te[feats])[:, 1]))
        P = pd.concat(P).merge(E, on=["date", "tk"], how="left")
        ok = P.a.notna().to_numpy()
        Z = np.zeros((len(P), 7))
        e = P[ok]
        Z[ok] = td.stage2_inputs(e.p, e.g, e.c, e.a, e.adr_imp, e.pred_ridge_adr, e.vol20)
        q = P.p.to_numpy().copy()
        for i, f0 in enumerate(folds):
            f1 = folds[i + 1] if i + 1 < len(folds) else pd.Timestamp("2100-01-01")
            a, b = ok & (P.date < f0 - GAP).to_numpy(), ok & ((P.date >= f0) & (P.date < f1)).to_numpy()
            if a.sum() >= 800 and b.any():
                q[b] = LogisticRegression(C=1.0, max_iter=500).fit(Z[a], P.label[a]).predict_proba(Z[b])[:, 1]
        fin = LogisticRegression(C=1.0, max_iter=500).fit(Z[ok], P.label[ok])  # 本番用: 全期間の先読みなし予測で学習
        use = ok & P.hit.fillna(False).to_numpy(bool)  # 学習はすべての開示で、反映は21種類に当てはまる開示だけ（本番と同じ）
        out[y] = P.assign(q=np.where(use, q, P.p), ev=use), {"coef": [round(float(x), 4) for x in fin.coef_[0]], "b": round(float(fin.intercept_[0]), 4)}
    return out, folds


def boot(e, n=1000):
    """開示銘柄だけの的中の差の標準誤差（同じ日の銘柄は独立でないため、日ごとに抽出し直して測る）。"""
    d = ((e.q > .5) == e.label).astype(float) - ((e.p > .5) == e.label).astype(float)
    A = d.groupby(e.date).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(0)
    s = [np.divide(*A[rng.integers(0, len(A), len(A))].sum(0)) * 100 for _ in range(n)]
    return round(float(d.mean()) * 100, 2), round(float(np.std(s)), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    panel, _, px = ni.base_panel(a.refresh)
    tks = sorted(panel.tk.unique())
    doc = build_docs(load_tdnet(a.refresh), px, tks)
    res, folds = walk(panel, doc)
    old, stats = folds[Q - 8], {}
    acc = lambda d, c: round(float(((d[c] > .5) == d.label).mean()) * 100, 1)
    hc = lambda d, c: d[(d[c] >= ov.HIGH_CONF) | (d[c] <= 1 - ov.HIGH_CONF)]
    for y, (P, _) in res.items():
        e = P[P.ev]
        day = ((((P.q > .5) == P.label).astype(float) - ((P.p > .5) == P.label).astype(float)) * 100).groupby(P.date).mean()
        ms = lambda x: f"{x.mean():+.2f}±{x.std(ddof=1) / len(x) ** .5:.2f}"
        diff, se = boot(e)
        stats[y] = {"n": len(e), "before": acc(e, "p"), "after": acc(e, "q"), "diff": diff, "se": se,
                    "hcBefore": acc(hc(e, "p"), "p"), "hcAfter": acc(hc(e, "q"), "q"), "hcN": len(hc(e, "q"))}
        print(f"[{y}] 全体 {acc(P, 'p')}→{acc(P, 'q')}%（日平均の差 {ms(day)}pt、古い6四半期 {ms(day[day.index < old])}、直近8四半期 {ms(day[day.index >= old])}）", flush=True)
        for nm, s in (("開示あり", e), ("うち決算短信", e[e.kessan > 0]), ("うち決算以外", e[e.kessan == 0]),
                      ("ADRのある銘柄", e[e.adr_imp.notna()]), ("古い6四半期", e[e.date < old]), ("直近8四半期", e[e.date >= old])):
            d, s_ = boot(s, 300)
            h0, h1 = hc(s, "p"), hc(s, "q")
            print(f"   {nm} {len(s)}件: {acc(s, 'p')}→{acc(s, 'q')}%（{d:+.2f}±{s_:.2f}）高確信 {acc(h0, 'p')}%/{len(h0)}件→{acc(h1, 'q')}%/{len(h1)}件", flush=True)
        if y == "y_rel":
            M = lambda c: r2.rel_daily(P[["date", "tk", "y_cc"]].assign(s=P[c]))
            B = M("p")
            r2.report("本番", B, None, old)
            r2.report("+開示", M("q"), B, old)
        if y == "y_cc":  # 市場全体（上昇確率の平均）の向きが変わらないか
            g = P.groupby("date").agg(p=("p", "mean"), q=("q", "mean"), r=("y_cc", "mean"))
            print(f"   市場全体の的中 {((g.p > .5) == (g.r > 0)).mean() * 100:.1f}→{((g.q > .5) == (g.r > 0)).mean() * 100:.1f}%")
    model = {"fittedAt": datetime.now(ov.JST).strftime("%Y-%m-%d"), "through": str(doc.date.max().date()), "docs": int(doc.yc.notna().sum()),
             **fit_score(doc), "stage2": {y: m for y, (_, m) in res.items()}, "validation": stats}
    sc = sorted(zip(model["cats"], model["score"]["c"]["coef"]), key=lambda x: -x[1])
    print("終値への効き方（ふだんの値動き＝1）:", " ".join(f"{td.CATS[k][0]}{v:+.2f}" for k, v in sc))
    if a.save:
        with open(td.MODEL_PATH, "w", encoding="utf-8") as f:
            json.dump(model, f, ensure_ascii=False, indent=1)
        print("保存:", td.MODEL_PATH)


if __name__ == "__main__":
    main()
