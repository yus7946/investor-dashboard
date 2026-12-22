"""PDCA#20: 世界情勢とのつながり。まだ予報に入っていない「世界の情報」で、寄付きの想定ギャップが良くなるかを素早く比べる。

すでに検証済みで効果がなかったもの（PDCA#1・#18）: VIX・米金利・原油・金・銅・ドル指数・欧州株・社債・米国の個別株。
今回の候補（いずれも登録不要・無料。Yahoo Finance の日足／1時間足）:
  asia   : 米国で取引される中国・韓国・台湾・新興国・インド・豪州のETF（米国の引け＝日本時間6時の値。アジアの企業の夜間の評価）
  theme  : 世界情勢に敏感なテーマのETF（防衛・ばら積み船の運賃・ウラン・航空・金属・ビットコイン）
  weekend: 週末・米国の休日のあいだの世界の動き（米国の引けの後〜東京の寄付き前。ビットコイン・日曜も開くサウジの株式市場）
使い方: python research/world.py [asia theme weekend all]
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import forecast.overnight as ov  # noqa: E402
import research.experiment as ex  # noqa: E402
from research.newinfo import Quick  # noqa: E402

ASIA = {"fxi": "FXI", "kweb": "KWEB", "mchi": "MCHI", "ewy": "EWY", "ewt": "EWT", "eem": "EEM", "inda": "INDA", "ewa": "EWA"}
THEME = {"ita": "ITA", "bdry": "BDRY", "ura": "URA", "jets": "JETS", "xme": "XME", "bito": "BITO"}
SUNDAY = {"tasi": "^TASI.SR", "ta125": "^TA125.TA"}  # 日曜も取引する市場（イスラエルは2026年から月〜金）


def load(refresh=False):
    import yfinance as yf
    path = os.path.join(ex.CACHE, "world.pkl")
    if os.path.exists(path) and not refresh:
        return pickle.load(open(path, "rb"))
    syms = list(ASIA.values()) + list(THEME.values()) + list(SUNDAY.values()) + ["BTC-USD"]
    d = yf.download(syms, period="5y", interval="1d", auto_adjust=True, group_by="column", threads=True, progress=False)["Close"]
    h = yf.download("BTC-USD", period="730d", interval="1h", auto_adjust=True, progress=False)["Close"].squeeze()
    out = {"d": d, "btc_h": h}
    pickle.dump(out, open(path, "wb"))
    return out


def us_last(q: Quick) -> pd.Series:
    """各東京営業日 t について、寄付き前に最後に引けた米国の取引日（S&P500の日付）。"""
    s = q.px["Close"][ov.SPX].dropna()
    cal = pd.Series(s.index, s.index).reindex(pd.date_range(s.index[0], q.idx[-1])).ffill().shift(1)
    return cal.reindex(q.idx)


def weekend_cols(q: Quick, w: dict) -> dict:
    """米国の最後の引けの後〜東京の寄付き前（日本時間6時ごろまで）の動き。平日の翌日は0（米国の引け値に入っているため）。"""
    L = us_last(q)
    t1 = q.idx - pd.Timedelta(days=1)
    out = {}
    # ビットコイン: 1時間足（約2年）は「米国の引け(21時UTC)」どうしで比べる。それより前は日足（UTC0時）で、
    # 先読みしないよう t-2 日の日足まで（月曜なら土曜の終値＝日本時間の日曜9時まで）
    h = np.log(w["btc_h"].dropna())
    h.index = h.index.tz_convert("UTC").tz_localize(None)
    at21 = lambda d: h.asof(pd.Timestamp(d) + pd.Timedelta(hours=21)) if pd.Timestamp(d) + pd.Timedelta(hours=21) >= h.index[0] else np.nan
    dly = np.log(w["d"]["BTC-USD"].dropna())
    asof = lambda d: dly.asof(pd.Timestamp(d)) if pd.Timestamp(d) >= dly.index[0] else np.nan
    btc = []
    for t, l, e in zip(q.idx, L, t1):
        if pd.isna(l) or l >= e:
            btc.append(0.0)
            continue
        a, b = at21(l), at21(e)
        btc.append(b - a if np.isfinite(a) and np.isfinite(b) else asof(t - pd.Timedelta(days=2)) - asof(l))
    out["btc_wk"] = np.nan_to_num(np.array(btc, float))
    for k, sym in SUNDAY.items():
        c = np.log(w["d"][sym].dropna()) if sym in w["d"] else pd.Series(dtype=float)
        if len(c) < 250:
            continue
        v = [0.0 if pd.isna(l) or l >= e else c.asof(e) - c.asof(l) for l, e in zip(L, t1)]
        out[f"{k}_wk"] = np.nan_to_num(np.array(v, float))
    return out


def us_cols(q: Quick, w: dict, names: dict) -> dict:
    C = ov._clean_spikes(w["d"])
    out = {}
    for k, sym in names.items():
        if sym in C.columns and C[sym].notna().sum() >= 250:
            l = ov._last_before(C, sym, q.idx)
            out[k] = (l / l.shift(1) - 1).to_numpy(float)
    return out


def show_sub(q: Quick, name: str, P: np.ndarray, mask: np.ndarray):
    """週末明けの日だけでの比較（全体では薄まるため）。"""
    D = q.show(name, P, cmp=False)
    days = set(q.idx[mask])
    d = (D - q.B).dropna()
    d = d[d.index.isin(days)]
    if len(d) > 10:
        print(f"   └ 週末・米国休日明けの{len(d)}日だけ: " + " ".join(
            f"{c}{d[c].mean():+.3g}({d[c].mean() / d[c].std() * len(d) ** .5:+.1f}σ)" for c in d), flush=True)


def main():
    w = load("--refresh" in sys.argv)
    q = Quick()
    asia, theme, wk = us_cols(q, w, ASIA), us_cols(q, w, THEME), weekend_cols(q, w)
    print("使えた指標:", list(asia), list(theme), list(wk), flush=True)
    add = lambda cols: q.ridge(np.column_stack([q.fac] + [np.asarray(c, float) for c in cols]))
    req = [a for a in sys.argv[1:] if not a.startswith("--")] or ["asia", "theme", "weekend", "all"]
    if "asia" in req:
        q.show("+アジア新興国ETF(8)", add(asia.values()))
        for k in ("fxi", "kweb", "ewy", "ewt"):
            if k in asia:
                q.show(f"+{k}", add([asia[k]]))
    if "theme" in req:
        q.show("+テーマETF(6)", add(theme.values()))
        for k, v in theme.items():
            q.show(f"+{k}", add([v]))
    if "weekend" in req:
        mask = np.abs(wk["btc_wk"]) > 0
        print(f"週末・休日明けの日: {int(mask.sum())}日／{len(mask)}日", flush=True)
        show_sub(q, "+週末(ビットコイン)", add([wk["btc_wk"]]), mask)
        show_sub(q, "+週末(全部)", add(wk.values()), mask)
    if "all" in req:
        q.show("+アジア+テーマ+週末", add(list(asia.values()) + list(theme.values()) + list(wk.values())))


if __name__ == "__main__":
    main()
