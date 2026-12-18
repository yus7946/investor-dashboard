"""PDCA#17: 銘柄の選び分け（その日の市場平均より上か）をさらに伸ばす実験。基準は本番の選び分けモデル（FEATURES_REL・分類）。

  ens  : 分類（本番）と回帰（平均との差÷ふだんの値動き）の、日ごとの順位の平均（アンサンブル）
  more : 日ごとに平均を引いた特徴量を追加（業種ETF・SOX・ドル円・先物の感応度とその項、引け位置、前日の超過リターン）
  rank : LightGBMのランキング学習（LambdaRank）。その日の中での順位を5段階にして、並び順そのものを最適化する
  y10  : 学習期間を10年に（検証は同じ直近の四半期）
指標: 相対的中（その日の平均からの上下の向きの一致率）と順位相関（スピアマン）。日ごとの差の平均±標準誤差で基準と比べ、
--quarters が8より大きければ、候補選びに使っていない古い期間だけの差も出す。

使い方: python research/relative2.py [--quarters 14] [--exp ens,more,rank,y10] [--refresh]
"""
import argparse
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

import forecast.overnight as ov  # noqa: E402
import research.experiment as ex  # noqa: E402
from data.universe import MASTER  # noqa: E402

SECT = [f"{c}.T" for c in range(1617, 1634)]  # TOPIX-17業種のETF（NEXT FUNDS 1617〜1633）


def add_sector_hi52(panel: pd.DataFrame, cut: pd.Timestamp) -> pd.DataFrame:
    """PDCA#18: 選び分けの新しい手がかり。
    sect: 各銘柄を、検証期間より前（cut より前）の値動きで最も相関の高い業種ETFに割り当て、昨日・5日の「業種に対する行き過ぎ」
    hi52: 52週（250日）高値・安値からの距離（投資家の心理的な節目）"""
    import yfinance as yf
    sp = yf.download(SECT, period="5y", interval="1d", auto_adjust=True, group_by="column", progress=False, threads=True)["Close"]
    sr = sp.pct_change()
    r = panel.pivot(index="date", columns="tk", values="r1")
    sr = sr.reindex(r.index)
    pre = r.index < cut
    best = {}
    for tk in r.columns:
        c = sr[pre].corrwith(r.loc[pre, tk])
        if c.notna().any():
            best[tk] = c.idxmax()
    print(f"業種ETFの割り当て: {len(best)}銘柄（{len(set(best.values()))}業種）", flush=True)
    s1 = pd.DataFrame({tk: sr[best[tk]] for tk in best})  # 各銘柄の業種の日次リターン
    s5 = pd.DataFrame({tk: sp[best[tk]].reindex(r.index).pct_change(5) for tk in best})
    c = panel.pivot(index="date", columns="tk", values="close")
    feat = {
        "sec_r1": (r - s1).stack(), "sec_x5": ((c / c.shift(5) - 1) - s5).stack(), "sec_mom": s1.stack(),
        "hi52": (c / c.rolling(250, min_periods=120).max() - 1).stack(), "lo52": (c / c.rolling(250, min_periods=120).min() - 1).stack(),
    }
    F = pd.DataFrame(feat).rename_axis(["date", "tk"]).reset_index()
    out = panel.merge(F, on=["date", "tk"], how="left")
    by = out.groupby("date")
    for f in feat:
        out[f + "_dm"] = out[f] - by[f].transform("mean")
    return out


EXTRA = ["pred_xlf", "pred_xle", "pred_xli", "pred_xlv", "gbeta", "sbeta", "fbeta", "pred_sox", "pred_fx", "clv", "x1"]


def folds_of(d: pd.DataFrame, quarters: int) -> pd.DatetimeIndex:
    return pd.date_range(end=d.date.max(), periods=quarters + 1, freq="QS")


def walk(d: pd.DataFrame, feats: list[str], quarters: int, kind: str = "clf") -> pd.DataFrame:
    F, out = folds_of(d, quarters), []
    for i, f0 in enumerate(F):
        f1 = F[i + 1] if i + 1 < len(F) else d.date.max() + pd.Timedelta(days=1)
        tr = d[(d.date < f0 - pd.Timedelta(days=3)) & d.y_rel.notna() & (d.y_rel != 0)]
        te = d[(d.date >= f0) & (d.date < f1)]
        if len(te) == 0 or len(tr) < 20000:
            continue
        if kind == "clf":
            s = ov._model().fit(tr[feats], (tr.y_rel > 0).astype(int)).predict_proba(te[feats])[:, 1]
        elif kind == "reg":
            tr = tr[tr.vol20.notna() & (tr.vol20 > 0)]  # ふだんの値動きがまだ計算できない初期の行は除く
            m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=400,
                                              l2_regularization=1.0, random_state=0)
            s = m.fit(tr[feats], (tr.y_rel / tr.vol20).clip(-5, 5)).predict(te[feats])
        else:  # rank
            import lightgbm as lgb
            tr = tr.sort_values(["date", "tk"])
            lab = tr.groupby("date").y_rel.transform(lambda x: np.floor(x.rank(pct=True, method="first") * 5 - 1e-9)).astype(int)
            m = lgb.LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=400,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=0, verbose=-1)
            m.fit(tr[feats], lab, group=tr.groupby("date").size().to_numpy())
            s = m.predict(te[feats])
        out.append(te[["date", "tk"]].assign(s=s))
    return pd.concat(out)


def rel_daily(d: pd.DataFrame) -> pd.DataFrame:
    """日ごとの相対的中と順位相関。d は date, tk, s（予報の値）, y_cc。"""
    rows = []
    for dt, g in d[d.y_cc.notna()].groupby("date"):
        if len(g) < 30:
            continue
        ry, rs = g.y_cc - g.y_cc.mean(), g.s - g.s.mean()
        ok = ry != 0
        rows.append({"date": dt, "rel": float(((rs > 0) == (ry > 0))[ok].mean()) * 100,
                     "ic": float(g.s.corr(g.y_cc, method="spearman"))})
    return pd.DataFrame(rows).set_index("date")


def report(name: str, M: pd.DataFrame, B: pd.DataFrame | None, old_end):
    se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
    line = f"{name:6s} {len(M)}日 相対的中{M.rel.mean():.2f}%・順位相関{M.ic.mean():+.4f}"
    if B is not None:
        j = M.join(B, rsuffix="_b", how="inner")
        dr, di = j.rel - j.rel_b, j.ic - j.ic_b
        line += f" ／ vs 本番: 相対{dr.mean():+.2f}pt(±{se(dr):.2f}) 順位相関{di.mean():+.4f}(±{se(di):.4f})"
        if old_end is not None:
            o = j.index < old_end
            line += f" ／ 古い期間だけ: 相対{dr[o].mean():+.2f}pt(±{se(dr[o]):.2f}) 順位相関{di[o].mean():+.4f}(±{se(di[o]):.4f})"
    print(line, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quarters", type=int, default=8)
    ap.add_argument("--exp", default="ens,more,rank,y10")
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    exps = a.exp.split(",")
    target = ov._target_date(datetime.now(ov.JST))
    tickers = [t for t, _ in MASTER]
    panel, _ = ov.build_panel(ex.load_px("5y", a.refresh), tickers, target)
    by = panel.groupby("date")
    for f in EXTRA:
        panel[f + "_dm"] = panel[f] - by[f].transform("mean")
    ycc = panel[["date", "tk", "y_cc"]]
    old_end = folds_of(panel, 8)[0] if a.quarters > 8 else None
    if "sect" in exps or "hi52" in exps:
        panel = add_sector_hi52(panel, folds_of(panel, a.quarters)[0])
    print(f"panel {panel.shape} {panel.date.min().date()}〜{panel.date.max().date()} 検証{a.quarters}四半期"
          + (f"（古い期間＝{old_end.date()}より前）" if old_end is not None else ""), flush=True)

    clf = walk(panel, ov.FEATURES_REL, a.quarters, "clf")
    B = rel_daily(clf.merge(ycc, on=["date", "tk"]))
    report("本番", B, None, old_end)
    if "ens" in exps:
        reg = walk(panel, ov.FEATURES_REL, a.quarters, "reg")
        e = clf.merge(reg, on=["date", "tk"], suffixes=("_c", "_r"))
        e["s"] = e.groupby("date").s_c.rank(pct=True) + e.groupby("date").s_r.rank(pct=True)
        report("ens", rel_daily(e[["date", "tk", "s"]].merge(ycc, on=["date", "tk"])), B, old_end)
    if "more" in exps:
        mo = walk(panel, ov.FEATURES_REL + [f + "_dm" for f in EXTRA], a.quarters, "clf")
        report("more", rel_daily(mo.merge(ycc, on=["date", "tk"])), B, old_end)
    if "rank" in exps:
        rk = walk(panel, ov.FEATURES_REL, a.quarters, "rank")
        report("rank", rel_daily(rk.merge(ycc, on=["date", "tk"])), B, old_end)
    if "sect" in exps:
        se_ = walk(panel, ov.FEATURES_REL + ["sec_r1", "sec_x5", "sec_mom", "sec_r1_dm", "sec_x5_dm", "sec_mom_dm"], a.quarters, "clf")
        report("sect", rel_daily(se_.merge(ycc, on=["date", "tk"])), B, old_end)
    if "hi52" in exps:
        h5 = walk(panel, ov.FEATURES_REL + ["hi52", "lo52", "hi52_dm", "lo52_dm"], a.quarters, "clf")
        report("hi52", rel_daily(h5.merge(ycc, on=["date", "tk"])), B, old_end)
    if "y10" in exps:
        p10, _ = ov.build_panel(ex.load_px("10y", a.refresh), tickers, target)
        y10 = walk(p10, ov.FEATURES_REL, a.quarters, "clf")
        report("y10", rel_daily(y10.merge(ycc, on=["date", "tk"])), B, old_end)


if __name__ == "__main__":
    main()
