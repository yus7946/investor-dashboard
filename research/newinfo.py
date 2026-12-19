"""PDCA#19: 米国市場の「東京が閉まった後の動き」だけを取り出す／米国の個別株から連想される動き。いずれも効果なし（不採用）。
共通の道具（base_panel）は events.py・analog.py でも使う。

Yahooの米国株・ETFの前日比（引け→引け＝日本時間6:00→翌6:00）には、東京の取引時間中にすでに織り込まれた動きが混ざる。
  co: 米国の引け→翌日の米国の寄付き（日本時間6:00→23:30。東京の取引時間を含む）
  oc: 米国の寄付き→引け（日本時間23:30→6:00。すべて東京の引け後＝純粋に新しい情報）
"""
import os
import pickle
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import forecast.overnight as ov  # noqa: E402
import research.experiment as ex  # noqa: E402
from data.universe import MASTER  # noqa: E402

# 指標 → 始値・終値がそろって取れるETF（指数や先物の日足は「始値」の時刻が米国の寄付きと違うため、ETFで代える）
ETF = {"spx": "SPY", "sox": "SMH", "fx": "FXY", "tnx": "IEF", "oil": "USO", "copper": "CPER", "gold": "GLD",
       **ov.US_SECTORS, **ov.US_SECTORS2}
# 日本の大型株と事業のつながりが深い、または同業の米国上場株（取引時間がすべて東京の引け後）
PEERS = """NVDA AMD AVGO TSM ASML MU INTC QCOM TXN ADI MRVL ARM AMAT LRCX KLAC TER ENTG WDC STX SMCI DELL ANET VRT COHR GLW APH TEL
AAPL MSFT GOOGL AMZN META NFLX ORCL CRM ADBE PLTR IBM ACN BABA BIDU EA TTWO RBLX SPOT DIS
TSLA GM F STLA TM APTV BWA MGA CAT DE CMI PCAR ETN EMR ROK PH HON GE GEV RTX LMT NOC GD BA UNP FDX UPS
JPM BAC WFC C GS MS SCHW BLK KKR BX PRU MET AIG CB TRV HSBC UBS BRK-B V MA
XOM CVX COP SLB OXY BP SHEL FCX NEM RIO BHP VALE AA NUE CLF STLD MOS LIN APD DD DOW LYB SHW
LLY PFE MRK JNJ ABBV BMY AMGN GILD NVO AZN NVS MDT SYK ISRG BSX TMO DHR ABT
PG KO PEP PM MO BTI MCD SBUX NKE LULU TGT WMT COST HD LOW TJX EL CL KMB UL
NEE DUK SO CEG VST AEP T VZ TMUS CMCSA AMT PLD SPG O EQIX DAL UAL CCL MAR BKNG ZIM MATX LPLA COIN""".split()


def load_us(refresh: bool = False) -> pd.DataFrame:
    import yfinance as yf
    path = os.path.join(ex.CACHE, "us_5y.pkl")
    if os.path.exists(path) and not refresh:
        return pickle.load(open(path, "rb"))
    syms = list(dict.fromkeys(list(ETF.values()) + PEERS))
    us = yf.download(syms, period="5y", interval="1d", auto_adjust=True, group_by="column", threads=True, progress=False)
    pickle.dump(us, open(path, "wb"))
    return us


def base_panel(refresh: bool = False):
    """本番と同じパネルと、リッジ回帰の材料（銘柄ごとの寄付きギャップ・ADR・19指標・日付）。"""
    px = ex.load_px("5y", refresh)
    got = {}
    orig = ov._ridge_preds

    def spy(gaps, adrs, fac, lam=None, prior=None):
        if "fac" not in got:
            got.update(gaps=gaps, adrs=adrs, fac=fac)
        return orig(gaps, adrs, fac, lam, prior)
    ov._ridge_preds, r = spy, ov.RESEARCH
    ov.RESEARCH = False  # 研究用の候補特徴量は作らない（速くするため）
    target = ov._target_date(datetime.now(ov.JST))
    panel, _ = ov.build_panel(px, [t for t, _ in MASTER], target)
    ov._ridge_preds, ov.RESEARCH = orig, r
    jp = px["Close"][ov.MKT]
    jp = ov._clean_spikes(px["Close"])[ov.MKT].dropna().index
    got["idx"] = jp[jp < target].append(pd.DatetimeIndex([target]))
    return panel, got, px


def us_returns(us: pd.DataFrame, syms: list[str], idx: pd.DatetimeIndex):
    """東京の営業日ごとに「その日の寄付き前に終わった米国市場」の co・oc・cc（連休で米国が複数日あいた時は合計）。"""
    C, O = (ov._clean_spikes(us[k][syms]) for k in ("Close", "Open"))
    c = C.dropna(how="all")
    o = O.reindex(c.index)
    lc, oc = np.log(c.ffill()), np.log(c) - np.log(o)
    cc = lc.diff()
    co = cc - oc
    cal = pd.date_range(c.index[0], idx[-1])

    def to_jp(x):
        s = x.reindex(cal).fillna(0).cumsum().shift(1)  # 各日dの前日までの累積
        return s.reindex(idx).diff()
    return to_jp(co.fillna(0)), to_jp(oc.fillna(0)), to_jp(cc.fillna(0))


class Quick:
    """候補の「想定ギャップ」を素早く比べる。日ごとの順位相関（寄付き・終値）と向きの的中を、現行との差±標準誤差（σ）で出す。
    モデル全体の学習をしないので1案あたり数秒。ここで良かったものだけ experiment.py で確かめる。"""

    def __init__(self):
        self.panel, g, self.px = base_panel()
        self.idx, self.fac, self.gaps, self.adrs = g["idx"], g["fac"], g["gaps"], g["adrs"]
        self.tks = list(self.gaps)
        self.Y = np.column_stack([self.gaps[s] for s in self.tks])  # 行t＝その日の寄付きギャップ
        C = ov._clean_spikes(self.px["Close"])[self.tks].reindex(self.idx)
        self.CC = (C / C.shift(1) - 1).to_numpy()
        folds = pd.date_range(end=self.panel.date.max(), periods=15, freq="QS")
        self.old0, self.new0 = folds[0], folds[6]
        self.P0 = self.ridge(self.fac)
        self.B = self.show("現行", self.P0, False)

    def ridge(self, fac, w=None):
        """指標 fac での想定ギャップ（行t＝日t。係数は前日まで）。w は日ごとの重みの平方根（重み付き最小二乗）。"""
        w = np.ones(len(self.idx)) if w is None else w
        out = ov._ridge_preds({k: v * w for k, v in self.gaps.items()}, {k: v * w for k, v in self.adrs.items()}, fac * w[:, None])[0]
        P = np.column_stack([out[s][1] for s in self.tks])
        return np.vstack([np.full((1, P.shape[1]), np.nan), P[:-1]]) / w[:, None]

    def show(self, name, P, cmp=True):
        rows, rk = [], lambda a: pd.Series(a).rank().to_numpy()
        for t in np.flatnonzero(self.idx >= self.old0):
            p, y, c = P[t], self.Y[t], self.CC[t]
            ok = np.isfinite(p) & np.isfinite(y) & np.isfinite(c)
            if ok.sum() >= 30:
                p, y, c = p[ok], y[ok], c[ok]
                rows.append((self.idx[t], np.corrcoef(rk(p), rk(y))[0, 1], np.corrcoef(rk(p), rk(c))[0, 1],
                             ((p > 0) == (y > 0))[y != 0].mean() * 100, ((p > 0) == (c > 0))[c != 0].mean() * 100))
        D = pd.DataFrame(rows, columns=["d", "相関寄", "相関終", "寄", "終"]).set_index("d")
        line = f"{name:22s} " + " ".join(f"{c}{D[c].mean():.4g}" for c in D)
        for lab, m in (("直近8Q", lambda i: i >= self.new0), ("古い6Q", lambda i: i < self.new0)) if cmp else ():
            d = (D - self.B).dropna()
            d = d[m(d.index)]
            line += f" | {lab} " + " ".join(f"{c}{d[c].mean():+.3g}({d[c].mean() / d[c].std() * len(d) ** .5:+.1f}σ)" for c in D)
        print(line, flush=True)
        return D


def exp_split(q: Quick, us):
    """米国の前日比を co（東京の取引時間を含む）と oc（東京の引け後だけ）に分ける。"""
    co, oc, cc = us_returns(us, list(dict.fromkeys(ETF.values())), q.idx)
    for mode in ("oc", "split"):
        cols = []
        for i, k in enumerate(ov.RIDGE_FACTORS):
            e, sg = ETF.get(k), -1 if k in ("fx", "tnx") else 1
            cols += [q.fac[:, i]] if e is None else [sg * oc[e].to_numpy()] + ([sg * co[e].to_numpy()] if mode == "split" else [])
        q.show(mode, q.ridge(np.nan_to_num(np.column_stack(cols))))


def exp_robust(q: Quick, us):
    """荒れた日に引きずられない推定（日ごとの動きの大きさで割る）と、新しい日ほど重くする推定。"""
    F = np.nan_to_num(q.fac)
    sd = pd.DataFrame(F).rolling(250, min_periods=60).std().shift(1).bfill().to_numpy()
    z = np.nan_to_num(np.sqrt(np.nanmean((F / np.where(sd > 0, sd, np.nan)) ** 2, axis=1)), nan=.05).clip(.05)
    q.show("重み1/max(1,z)", q.ridge(q.fac, 1 / np.maximum(1, z)))
    q.show("重み1/max(2,z)", q.ridge(q.fac, 1 / np.maximum(2, z)))
    for hl in (60, 120, 250):
        q.show(f"半減期{hl}日", q.ridge(q.fac, 0.5 ** ((len(F) - np.arange(len(F))) / hl / 2)))


def exp_peers(q: Quick, us):
    """現行の想定ギャップの外れを、米国の個別株約150銘柄の動き（19指標で説明できない分）で説明する。"""
    cc, F = np.nan_to_num(us_returns(us, PEERS, q.idx)[2].to_numpy()), np.nan_to_num(q.fac)
    E = np.nan_to_num(q.Y - q.P0)
    for lam in (3, 10):
        S = np.zeros_like(q.P0)
        for t in range(330, len(q.idx)):
            X, f = cc[t - 250:t + 1], F[t - 250:t + 1]
            A = f[:-1].T @ f[:-1]
            X = X - f @ np.linalg.solve(A + 1e-3 * np.diag(np.diag(A)) + 1e-12 * np.eye(len(A)), f[:-1].T @ X[:-1])
            s = X[:-1].std(0)
            X = np.clip(X[:, s > 1e-6] / s[s > 1e-6], -5, 5)
            K = X[:-1] @ X[:-1].T
            S[t] = X[-1] @ X[:-1].T @ np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), E[t - 250:t])
        q.show(f"米国個別株 λ{lam}", q.P0 + S)


def exp_boj(q: Quick, us):
    """ドル円を「東京17時（日銀の公表値）→翌朝6時（FXY）」にして、東京の取引時間に織り込まれた分を除く。"""
    import csv
    import io
    import urllib.request
    url = ("https://www.stat-search.boj.or.jp/api/v1/getDataCode?format=csv&lang=jp&db=FM08&code=FXERD04"
           f"&startDate={q.idx[0]:%Y%m}&endDate={q.idx[-1]:%Y%m}")
    rows = [r for r in csv.reader(io.StringIO(urllib.request.urlopen(url, timeout=60).read().decode("cp932"))) if r and r[0] == "FXERD04"]
    b = pd.Series([pd.to_numeric(r[-1], errors="coerce") for r in rows], pd.to_datetime([r[-2] for r in rows])).dropna()
    raw = ov._last_before(pd.DataFrame({"x": 1 / ov._clean_spikes(q.px["Close"])["FXY"]}), "x", q.idx) / b.reindex(q.idx).ffill().shift(1)
    f = q.fac.copy()
    f[:, ov.RIDGE_FACTORS.index("fx")] = (raw / raw.rolling(60, min_periods=20).median().shift(1) - 1).to_numpy()
    q.show("ドル円=17時→翌6時", q.ridge(f))


if __name__ == "__main__":
    # python research/newinfo.py [split robust peers boj] [--refresh]
    if "--refresh" in sys.argv:
        ex.load_px("5y", True)
    us_, q_ = load_us("--refresh" in sys.argv), Quick()
    EXP = {"split": exp_split, "robust": exp_robust, "peers": exp_peers, "boj": exp_boj}
    for n in [a for a in sys.argv[1:] if a in EXP] or list(EXP):
        EXP[n](q_, us_)
