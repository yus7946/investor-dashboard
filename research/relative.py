"""精度を「市場全体の方向」と「銘柄の選び分け（その日の平均より上か下か）」に分けて測り、選び分けを伸ばす実験（PDCA#16）。

ほぼ全銘柄が同じ向きに動いた日は、市場の向きを1つ当てるだけで個別銘柄の大半が当たる（または外れる）ため、
個別銘柄の的中率は「選び分ける力」をほとんど表さない（2026-12-17、ユーザーの指摘）。そこで次の指標も出す:
  相対的中: その日の平均からの上下（予報の確率の平均からの上下 vs 実際の騰落の平均からの上下）の向きの一致率
  順位相関（IC）: その日の銘柄間で、予報の確率の順位と実際の騰落の順位の相関（スピアマン）。日ごとの平均±標準誤差
比べるもの:
  v2      : 今のモデルの終値の予報
  rel     : 「その日の平均より上か」を直接学習した分類モデル（日ごとに平均を引いた特徴量を追加）
  rel_reg : 同じく、平均からの差÷ふだんの値動き を学習した回帰モデル
  comb05/comb10: v2の確率に rel の「日ごとに平均を引いた度合い」を上乗せ（市場全体の向きは変えずに銘柄の順位だけ入れ替える）
すべて直近の四半期を1つずつ、それより前のデータだけで学習して答え合わせ（先読みなし）。

使い方: python research/relative.py [--quarters 8] [--refresh]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

import forecast.overnight as ov  # noqa: E402
import research.experiment as ex  # noqa: E402  （ov.RESEARCH=True を設定する）
from data.universe import MASTER  # noqa: E402

DM = ["pred_ridge_adr", "pred_all", "pred_gap", "adr_imp", "r1", "x5", "x20", "vol20", "beta", "gap_today", "rsi", "vratio"]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def walk(d: pd.DataFrame, feats: list[str], y: str, quarters: int, reg: bool = False) -> pd.DataFrame:
    folds = pd.date_range(end=d.date.max(), periods=quarters + 1, freq="QS")
    out = []
    for i, f0 in enumerate(folds):
        f1 = folds[i + 1] if i + 1 < len(folds) else d.date.max() + pd.Timedelta(days=1)
        tr = d[(d.date < f0 - pd.Timedelta(days=3)) & d[y].notna() & (d[y] != 0)]
        te = d[(d.date >= f0) & (d.date < f1)]
        if len(te) == 0 or len(tr) < 20000:
            continue
        if reg:
            m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=400,
                                              l2_regularization=1.0, random_state=0).fit(tr[feats], tr[y].clip(-5, 5))
            out.append(te.assign(s=m.predict(te[feats])))
        else:
            m = ov._model().fit(tr[feats], (tr[y] > 0).astype(int))
            out.append(te.assign(s=m.predict_proba(te[feats])[:, 1]))
    return pd.concat(out)[["date", "tk", "s"]]


def daily_metrics(d: pd.DataFrame, score: str) -> pd.DataFrame:
    """日ごとの 絶対的中・市場全体の的中・相対的中・順位相関。score は確率（0.5が境）または順位づけ用の値。"""
    rows = []
    for dt, g in d.groupby("date"):
        g = g[g.y_cc.notna() & (g.y_cc != 0)]
        if len(g) < 30:
            continue
        s, y = g[score].to_numpy(), g.y_cc.to_numpy()
        rel_y = y - y.mean()
        rel_s = s - s.mean()
        ok = rel_y != 0
        rows.append({"date": dt, "abs": float(((g["p_abs"] > .5) == (y > 0)).mean()) * 100,
                     "mkt": float((g["p_abs"].mean() > .5) == (y.mean() > 0)) * 100,
                     "rel": float(((rel_s > 0) == (rel_y > 0))[ok].mean()) * 100,
                     "ic": float(pd.Series(s).corr(pd.Series(y), method="spearman")),
                     "up": float((y > 0).mean())})
    return pd.DataFrame(rows).set_index("date")


def summary(name: str, M: pd.DataFrame, base: pd.DataFrame | None = None):
    se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
    line = (f"{name:8s} {len(M)}日 絶対的中{M['abs'].mean():.1f}% 市場全体{M.mkt.mean():.1f}% "
            f"相対的中{M.rel.mean():.1f}%(±{se(M.rel):.1f}) 順位相関{M.ic.mean():+.3f}(±{se(M.ic):.3f})")
    if base is not None:
        j = M.join(base, rsuffix="_b", how="inner")
        line += (f"\n         vs v2: 絶対{(j['abs'] - j.abs_b).mean():+.2f}pt(±{se(j['abs'] - j.abs_b):.2f}) "
                 f"相対{(j.rel - j.rel_b).mean():+.2f}pt(±{se(j.rel - j.rel_b):.2f}) 順位相関{(j.ic - j.ic_b).mean():+.4f}(±{se(j.ic - j.ic_b):.4f})")
    print(line, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quarters", type=int, default=8)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    px = ex.load_px("5y", a.refresh)
    from datetime import datetime
    panel, _ = ov.build_panel(px, [t for t, _ in MASTER], ov._target_date(datetime.now(ov.JST)))
    by = panel.groupby("date")
    panel["y_rel"] = panel.y_cc - by.y_cc.transform("mean")
    panel["z_rel"] = panel.y_rel / panel.vol20
    for f in DM:
        panel[f + "_dm"] = panel[f] - by[f].transform("mean")
    feats_rel = ov.FEATURES + ["rel_ridge", "rank_ridge"] + [f + "_dm" for f in DM]
    print(f"panel {panel.shape} {panel.date.min().date()}〜{panel.date.max().date()} 検証{a.quarters}四半期", flush=True)

    v = ov._validate(panel, quarters=a.quarters, keep_preds=True)
    base = v["_preds"]["y_cc"][["date", "tk", "p"]].rename(columns={"p": "p_abs"})
    base = base.merge(panel[["date", "tk", "y_cc"]], on=["date", "tk"])
    M0 = daily_metrics(base.assign(score=base.p_abs), "score")
    summary("v2", M0)
    one = (M0.up >= .8) | (M0.up <= .2)
    print(f"   ほぼ全銘柄が同じ向きの日（8割以上）{int(one.sum())}日: 絶対的中{M0['abs'][one].mean():.1f}%・相対的中{M0.rel[one].mean():.1f}%"
          f" ／ それ以外{int((~one).sum())}日: 絶対的中{M0['abs'][~one].mean():.1f}%・相対的中{M0.rel[~one].mean():.1f}%", flush=True)

    R = walk(panel, feats_rel, "y_rel", a.quarters)
    d = base.merge(R.rename(columns={"s": "p_rel"}), on=["date", "tk"])
    M1 = daily_metrics(d.assign(score=d.p_rel), "score")
    summary("rel", M1, M0)
    if a.quarters > 8:  # 候補選びに使っていない古い期間だけでの確認
        old_end = pd.date_range(end=panel.date.max(), periods=9, freq="QS")[0]
        summary("v2(古)", M0[M0.index < old_end])
        summary("rel(古)", M1[M1.index < old_end], M0[M0.index < old_end])
        summary("v2(新)", M0[M0.index >= old_end])
        summary("rel(新)", M1[M1.index >= old_end], M0[M0.index >= old_end])
    # 仮想運用の作戦E（確率60%以上・寄付きと同じ向きの上位5を寄付きで買い大引けで売る）を、v2の順位とrelの順位で比べる
    g = v["_preds"]["y_gap"][["date", "tk", "p"]].rename(columns={"p": "p_gap"})
    e = d.merge(g, on=["date", "tk"]).merge(panel[["date", "tk", "y_gap"]], on=["date", "tk"])
    e["oc"] = (1 + e.y_cc) / (1 + e.y_gap) - 1
    e = e[e.oc.notna()]
    ok = e[(e.p_abs >= .6) & (e.p_gap >= .5)]
    days = sorted(e.date.unique())
    for nm, key in (("E(v2順)", "p_abs"), ("E(rel順)", "p_rel")):
        r = ok.sort_values(key, ascending=False).groupby("date").head(5).groupby("date").oc.mean().reindex(days).fillna(0)
        t = r[r != 0]
        print(f"   仮想運用{nm}: 売買{len(t)}日 1日平均{t.mean() * 100:+.3f}%（±{t.std(ddof=1) / np.sqrt(len(t)) * 100:.3f}）"
              f" 勝ち{(t > 0).mean() * 100:.0f}% 累計{((1 + r).prod() - 1) * 100:+.1f}%", flush=True)
    RR = walk(panel, feats_rel, "z_rel", a.quarters, reg=True)
    d2 = base.merge(RR.rename(columns={"s": "s_reg"}), on=["date", "tk"])
    M2 = daily_metrics(d2.assign(score=d2.s_reg), "score")
    summary("rel_reg", M2, M0)
    # 組み合わせ: v2の確率に、relの「日ごとに平均を引いた度合い」を上乗せ（市場全体の向きは変えない）
    d["lr_dm"] = logit(d.p_rel) - d.groupby("date").p_rel.transform(lambda x: logit(x).mean())
    for w, nm in ((0.5, "comb05"), (1.0, "comb10")):
        pc = 1 / (1 + np.exp(-(logit(d.p_abs) + w * d.lr_dm)))
        dd = d.assign(p_abs=pc, score=pc)
        summary(nm, daily_metrics(dd, "score"), M0)


if __name__ == "__main__":
    main()
