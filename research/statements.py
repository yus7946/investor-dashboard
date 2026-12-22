"""PDCA#21: トランプ大統領の発言（Truth Social）は、翌朝の日本株を予報より先に動かすか。

米国の取引時間中の発言は、日本時間の朝6時までに米国株・ドル円・CME日経先物の値段に入っている。
予報に効く余地があるのは「米国の引け後〜予報を作る時刻（日本時間6:25）」と週末・米国の休日に出た発言だけ。
各東京営業日 t について、その窓に出た投稿を数え、市場全体の寄付き・終値の「予報（19指標のリッジ回帰）で説明できなかった分」と比べる。
参考として、窓を東京の寄付き（9:00）まで延ばした場合も見る（いまの予報の時刻では使えない上限）。

発言のデータ: CNNが公開しているTruth Socialの投稿の記録（登録不要・無料。2022年2月〜）
  https://ix.cnn.io/data/truth-social/truth_archive.json → research/cache/truth/truth_archive.json
使い方: python research/statements.py
"""
import html
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import research.experiment as ex  # noqa: E402
from research.newinfo import Quick  # noqa: E402
from research.world import us_last  # noqa: E402

PATH = os.path.join(ex.CACHE, "truth", "truth_archive.json")
TERM2 = pd.Timestamp("2025-01-20")  # 2期目の就任。関税の発言で相場が動くようになった
WORDS = {
    "tariff": r"tariff|duties|trade war|trade deal|reciprocal|import tax",
    "china": r"china|chinese|president xi|xi jinping",
    "japan": r"japan|japanese|ishiba|takaichi|nippon",
    "fed": r"federal reserve|\bthe fed\b|powell|interest rate|rate cut",
    "geo": r"iran|israel|russia|ukraine|putin|missile|military strike|attack|venezuela|war\b",
    "neg": r"tariff|sanction|\bban\b|terminate|retaliat|impose|penalt|will be charged",
    "pos": r"\bdeal\b|agreement|pause|exempt|ceasefire|peace|great call|very good call|progress",
}
MKT = ("tariff", "china", "japan", "fed", "geo")


def load_posts() -> pd.DataFrame:
    d = pd.DataFrame(json.load(open(PATH, encoding="utf-8")))
    d["t"] = pd.to_datetime(d.created_at, utc=True).dt.tz_localize(None)
    txt = d.content.fillna("").map(lambda s: html.unescape(re.sub(r"<[^>]+>", " ", s)).lower())
    for k, w in WORDS.items():
        d[k] = txt.str.contains(w, regex=True)
    d["mkt"] = d[list(MKT)].any(axis=1)
    return d.sort_values("t").reset_index(drop=True)


def us_close_utc(day: pd.Timestamp) -> pd.Timestamp:
    """米国の取引日 day の引け（ニューヨーク16時）をUTCで。"""
    return pd.Timestamp(day.date()).replace(hour=16).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)


def window_counts(q: Quick, posts: pd.DataFrame, end_hour_utc: float) -> pd.DataFrame:
    """各東京営業日 t の窓（最後に引けた米国の取引日の引け〜t の前日 end_hour_utc 時）に出た投稿の数。
    end_hour_utc=21.42 → 日本時間6:25、24 → 日本時間9:00（寄付き）。"""
    L = us_last(q)
    ts = posts.t.to_numpy()
    cols = ["n", "mkt"] + list(WORDS)
    cum = {k: np.concatenate([[0], np.cumsum(posts[k].to_numpy(int))]) for k in cols if k != "n"}
    rows = []
    for t, l in zip(q.idx, L):
        if pd.isna(l):
            rows.append({k: np.nan for k in cols + ["hours"]})
            continue
        a = us_close_utc(l)
        b = pd.Timestamp(t.date()) - pd.Timedelta(days=1) + pd.Timedelta(hours=end_hour_utc)
        i, j = np.searchsorted(ts, np.datetime64(a)), np.searchsorted(ts, np.datetime64(b))
        r = {"n": j - i, "hours": (b - a).total_seconds() / 3600}
        r.update({k: cum[k][j] - cum[k][i] for k in cum})
        rows.append(r)
    return pd.DataFrame(rows, index=q.idx)


def tstat(x):
    x = pd.Series(x).dropna()
    return (x.mean(), x.std() / len(x) ** .5 if len(x) > 1 else np.nan, len(x))


def main():
    posts = load_posts()
    print(f"投稿 {len(posts)}件（{posts.t.min().date()}〜{posts.t.max().date()}）、市場に関係しそうな語を含む {int(posts.mkt.sum())}件", flush=True)
    q = Quick()
    with np.errstate(all="ignore"), pd.option_context("mode.chained_assignment", None):
        import warnings
        warnings.simplefilter("ignore")
        mk = pd.DataFrame({
            "gap": np.nanmean(q.Y, axis=1), "cc": np.nanmean(q.CC, axis=1), "pred": np.nanmean(q.P0, axis=1),
        }, index=q.idx)
    last = posts.t.max()
    mk = mk[(mk.index >= posts.t.min()) & (mk.index <= last) & mk.gap.notna() & mk.pred.notna()]
    # 予報で説明できなかった分: 市場平均の寄付きギャップ／終値の前日比を、予報の想定ギャップで回帰した残り（期間ごとに推定）
    for y in ("gap", "cc"):
        X = np.column_stack([np.ones(len(mk)), mk.pred])
        b = np.linalg.lstsq(X, mk[y], rcond=None)[0]
        mk[f"r_{y}"] = mk[y] - X @ b
    out = {}
    for lab, h in (("6:25まで（いまの予報で使える）", 21 + 25 / 60), ("9:00まで（参考・上限）", 24.0)):
        w = window_counts(q, posts, h).reindex(mk.index)
        D = mk.join(w)
        D["wk"] = D.hours > 30
        print(f"\n■ 窓: 米国の引け後〜日本時間{lab}", flush=True)
        for per, m in (("2期目（2025/1/20〜）", D.index >= TERM2), ("それより前", D.index < TERM2)):
            for sub, s in (("全日", m), ("週末・休日明け", m & D.wk), ("平日の翌日", m & ~D.wk)):
                E = D[s]
                if len(E) < 20:
                    continue
                line = [f"  {per}・{sub} {len(E)}日: 窓の投稿 平均{E.n.mean():.1f}件"]
                for k in ("tariff", "neg", "pos", "geo"):
                    on = E[k] > 0
                    if on.sum() < 5:
                        continue
                    a, se, n = tstat(E.loc[on, "r_gap"] * 100)
                    c, sec, _ = tstat(E.loc[on, "r_cc"] * 100)
                    line.append(f"{k}あり{n}日 寄付き{a:+.2f}±{se:.2f}% 終値{c:+.2f}±{sec:.2f}%")
                # 発言の多さと、予報の外れの大きさ（向きは問わない）
                big = E.mkt >= max(1, E.mkt.quantile(.8))
                if big.sum() >= 5 and (~big).sum() >= 5:
                    line.append(f"|外れ| 市場の発言が多い日{E.loc[big, 'r_gap'].abs().mean() * 100:.2f}% vs 他{E.loc[~big, 'r_gap'].abs().mean() * 100:.2f}%")
                print(" ／ ".join(line), flush=True)
        # 発言の向き（関税・制裁などの語−合意・停止などの語）で、市場全体の寄付き・終値の残りを説明できるか（2期目）
        E = D[D.index >= TERM2].copy()
        E["pol"] = E.pos - E.neg
        for y in ("r_gap", "r_cc"):
            ok = E[["pol", y]].dropna()
            if len(ok) > 30 and ok.pol.std() > 0:
                c = np.corrcoef(ok.pol, ok[y])[0, 1]
                print(f"  2期目: 向き（合意系−関税系の件数）と{'寄付き' if y == 'r_gap' else '終値'}の残りの相関 {c:+.3f}（{len(ok)}日、偶然の幅±{2 / len(ok) ** .5:.3f}）", flush=True)
        out[lab] = D
    pd.to_pickle(out, os.path.join(ex.CACHE, "truth", "windows.pkl"))


def after_close():
    """発言そのものではなく「引け後の発言への市場の反応」: CME日経先物の清算（米中部15:00＝米国の引け）後〜取引の休止（16:00）の1時間の動き。
    いまの予報は清算値を使うので、この1時間（引け後の大統領の発表・決算など）は入っていない。言葉の向きを読む必要がない。
    1時間足は約2年分（Yahooの上限730日）。使えない日は0（動きなし）にして、直近8四半期で比べる。"""
    import yfinance as yf
    import forecast.overnight as ov
    path = os.path.join(ex.CACHE, "truth", "nkd_1h.pkl")
    if os.path.exists(path) and "--refresh" not in sys.argv:
        h = pd.read_pickle(path)
    else:
        h = yf.download(ov.NKD, period="730d", interval="1h", auto_adjust=True, progress=False)["Close"].squeeze().dropna()
        h.index = h.index.tz_convert("America/Chicago").tz_localize(None)
        h.to_pickle(path)
    day = h.index.normalize()
    st = h[h.index.hour == ov.FUT_SETTLE[ov.NKD]].groupby(day[h.index.hour == ov.FUT_SETTLE[ov.NKD]]).last()
    af = h[h.index.hour == ov.FUT_SETTLE[ov.NKD] + 1].groupby(day[h.index.hour == ov.FUT_SETTLE[ov.NKD] + 1]).last()
    mv = (af / st.reindex(af.index) - 1).dropna()
    q = Quick()
    L = us_last(q)
    x = np.array([mv.get(pd.Timestamp(l), np.nan) if pd.notna(l) else np.nan for l in L], float)
    have = np.isfinite(x)
    print(f"引け後1時間の先物の動きがある日 {int(have.sum())}日（{q.idx[have].min().date()}〜）。大きさ: 中央値{np.nanmedian(np.abs(x)) * 100:.2f}%・"
          f"0.5%以上 {int((np.abs(x) >= .005).sum())}日", flush=True)
    with np.errstate(all="ignore"):
        g, pr = np.nanmean(q.Y, axis=1), np.nanmean(q.P0, axis=1)
    ok = have & np.isfinite(g) & np.isfinite(pr)
    r = g[ok] - np.polyval(np.polyfit(pr[ok], g[ok], 1), pr[ok])
    print(f"市場全体の寄付きの「予報で説明できなかった分」との相関 {np.corrcoef(x[ok], r)[0, 1]:+.3f}（{int(ok.sum())}日）", flush=True)
    big = ok & (np.abs(np.nan_to_num(x)) >= .005)
    print(f"0.5%以上動いた{int(big.sum())}日: 予報の向きの的中 {np.mean(np.sign(pr[big]) == np.sign(g[big])) * 100:.0f}% → "
          f"引け後の動きを足すと {np.mean(np.sign(pr[big] + x[big] * .7) == np.sign(g[big])) * 100:.0f}%", flush=True)
    add = lambda cols: q.ridge(np.column_stack([q.fac] + cols))
    q.show("+引け後1時間の日経先物", add([np.nan_to_num(x)]))


if __name__ == "__main__":
    after_close() if "after" in sys.argv else main()
