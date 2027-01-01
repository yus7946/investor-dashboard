"""翌営業日の方向予報（寄付き前予報）。

検証の結論（2026-10、166銘柄×約4年のウォークフォワード、先読みなし）:
  - 日足テクニカル指標だけで翌日の上げ下げを当てる精度は約51%（コイン投げと同等）。
  - 東京の引け後に動く「米国株・半導体指数・ドル円・CME日経先物」と、銘柄ごとの
    それらへの感応度を使うと、翌日終値の方向は約60%、確信度上位20%では約73%、
    寄付きの方向は約68%（上位20%で約88%）当たる。予測確率と実際の上昇率もほぼ一致。
  - 寄付き後〜大引けや、5〜20日先の対市場超過リターンはほぼ当たらない（約51〜52%）。
したがって「夜間に確定した海外情報が翌日どう効くか」に絞って予報する。

追加通信は yfinance の一括ダウンロード1回のみ（朝のフル更新時だけ実行）。
"""
import json
import os
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

try:
    import yfinance as yf
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
except ImportError:
    yf = None

try:
    import jpholiday
except ImportError:
    jpholiday = None

warnings.filterwarnings("ignore", category=RuntimeWarning)

from data import tdnet, truth

JST = timezone(timedelta(hours=9))
HISTORY_PATH = "output/overnight_history.json"
MKT, N225, SPX, SOX, FX, NKD = "1306.T", "^N225", "^GSPC", "^SOX", "JPY=X", "NKD=F"
# CMEの先物の日足の終値＝清算値。清算時刻ごろの1時間足（開始時刻・米中部時間）で同じ値を再現できる（2026-11-21に照合）
FUT_SETTLE = {NKD: 14, "CL=F": 13, "GC=F": 12, "HG=F": 11}
N225_ETF = "1321.T"  # 日経225連動ETF。Yahooの^N225は前日分の反映が翌朝に間に合わない日がある
# 夜間（東京の引け後〜翌寄付き前）に確定する米国の追加指標
US_EXTRA = {"ixic": "^IXIC", "rut": "^RUT", "vix": "^VIX", "tnx": "^TNX", "oil": "CL=F", "gold": "GC=F",
            "copper": "HG=F", "ewj": "EWJ"}
# 米国の業種ETF。銘柄ごとの感応度×夜間リターンを特徴量にする
US_SECTORS = {"xlf": "XLF", "xle": "XLE", "xli": "XLI", "xlv": "XLV"}
# 残りの米国業種ETF（リッジ回帰で11業種すべてを同時に使う。2026-11 PDCA#7）
US_SECTORS2 = {"xlk": "XLK", "xly": "XLY", "xlp": "XLP", "xlb": "XLB", "xlu": "XLU", "xlc": "XLC", "xlre": "XLRE"}
# 米国で取引される日本企業の株（ADR等）。夜間についた値段から翌朝の東京の値段を逆算できる
ADR = {
    "7203.T": "TM", "6758.T": "SONY", "8306.T": "MUFG", "8316.T": "SMFG", "8411.T": "MFG", "7267.T": "HMC",
    "8604.T": "NMR", "8591.T": "IX", "4502.T": "TAK", "9984.T": "SFTBY", "7974.T": "NTDOY", "8035.T": "TOELY",
    "6857.T": "ATEYY", "6501.T": "HTHIY", "6902.T": "DNZOY", "4063.T": "SHECY", "7741.T": "HOCPY",
    "6954.T": "FANUY", "7751.T": "CAJPY", "6971.T": "KYOCY", "6367.T": "DKILY", "6723.T": "RNECY",
    "6752.T": "PCRFY", "4452.T": "KAOOY", "4911.T": "SSDOY", "8725.T": "MSADY", "8766.T": "TKOMY",
    "9433.T": "KDDIY", "9432.T": "NTTYY", "6098.T": "RCRUY", "4307.T": "NRILY", "4519.T": "CHGCY",
    "4568.T": "DSNKY", "4523.T": "ESALY", "8031.T": "MITSY", "8001.T": "ITOCY", "8002.T": "MARUY",
    "8053.T": "SSUMY", "9983.T": "FRCOY", "4661.T": "OLCLY", "2914.T": "JAPAY", "2502.T": "ASBRY",
    "2503.T": "KNBWY", "2802.T": "AJINY", "7201.T": "NSANY", "3382.T": "SVNDY", "7270.T": "FUJHY",
    "5401.T": "NPSCY", "6273.T": "SMCAY", "6594.T": "NJDCY", "6301.T": "KMTUY", "6981.T": "MRAAY",
    "6762.T": "TTDKY", "6503.T": "MIELY", "5802.T": "SMTOY", "4901.T": "FUJIY", "4578.T": "OTSKY",
    "4507.T": "SGIOY", "2801.T": "KIKOY", "8113.T": "UNICY", "4755.T": "RKUNY", "5108.T": "BRDCY",
    "4543.T": "TRUMY", "6920.T": "LSRCY", "6146.T": "DSCSY", "9735.T": "SOMLY", "7269.T": "SZKMY",
    "8750.T": "DLICY", "8630.T": "SMPNY", "8697.T": "JPXGY", "8801.T": "MTSFY", "8802.T": "MITEY",
    "5020.T": "JXHLY", "9503.T": "KAEPY", "9531.T": "TKGSY", "9101.T": "NPNYY", "9104.T": "MSLOY",
    "9107.T": "KAIKY", "9201.T": "JAPSY", "9202.T": "ALNPY", "7832.T": "NCBDY", "3436.T": "SUOPY",
}
OVERNIGHT = ["spx", "sox", "fx", "nkd", "gbeta", "sbeta", "fbeta", "pred_gap", "pred_sox", "pred_fx", "pred_all"]
STOCK = ["r1", "x1", "x5", "x20", "vol20", "vratio", "clv", "gap_today", "rsi", "beta"]
EXTRA_MKT = list(US_EXTRA) + ["ewj_imp"]
EXTRA_SEC = [f"pred_{k}" for k in US_SECTORS]
EXTRA_ADR = ["adr_imp", "adr_has"]
EXTRA_RIDGE = ["pred_ridge_adr"]
FEATURES_V1 = OVERNIGHT + STOCK + EXTRA_SEC + EXTRA_ADR  # 2026-10-13 PDCA#1で採用
FEATURES = FEATURES_V1 + EXTRA_RIDGE  # 2026-11-18 PDCA#7で採用（research/results.jsonl）
# 銘柄の選び分け（その日の平均より上か）専用モデルの特徴量（2026-12-17 PDCA#16で採用）。日ごとに平均を引いた値を足す
REL_DM = ["pred_ridge_adr", "pred_all", "pred_gap", "adr_imp", "r1", "x5", "x20", "vol20", "beta", "gap_today", "rsi", "vratio"]
FEATURES_REL = FEATURES + ["rel_ridge", "rank_ridge"] + [f + "_dm" for f in REL_DM]
# 銘柄ごとのリッジ回帰で同時に使う夜間の海外指標（19個）
RIDGE_FACTORS = ["nkd", "spx", "sox", "fx", "tnx", "oil", "copper", "gold", "ewj_imp"] + list(US_SECTORS) + list(US_SECTORS2)
RIDGE_LAM, RIDGE_N = 0.1, 250  # 係数を0へ縮める強さ（指標の大きさを揃えた尺度）・推定に使う直近の営業日数
BANDS = [0, .2, .3, .4, .45, .55, .6, .7, .8, 1.0001]
CLEAN = True  # 異常値の除去（研究用に切り替え可能）
HIGH_CONF = 0.7  # p>=0.7 または p<=0.3 を「高確信」とする
# ドル円の取り方（PDCA#18）: Yahooの JPY=X の日足は日本時間9時区切りで、対象日より前の日足は「前日の朝9時」の値＝約1日古く、
# 前の晩（米国の取引時間）の為替の動きが入らない（相関0.23）。米国の取引所の円ETF（FXY）は米国の引け＝日本時間6時に値が決まり、
# 前の晩までの動きが入る（米国の引け区切りの1日の動きと相関0.94）。True で FXY から作ったドル円を使う。
# 2026-12-18 PDCA#18で採用（14四半期: 終値+0.52±0.24pt・寄付き+0.54±0.14pt・市場全体+2.21±1.02pt、古い6四半期でも同じ向き）。
# FXY が取れない時は従来の JPY=X のまま
FX_ETF = "FXY"
FX_FROM_ETF = True
# 研究用: 世界の夜間の動き（欧州株・社債・ドル指数）
GLOBAL = {"dax": "^GDAXI", "sx5e": "^STOXX50E", "ftse": "^FTSE", "hyg": "HYG", "lqd": "LQD", "dxy": "DX-Y.NYB"}
RESEARCH = False  # True で研究用の候補特徴量も作る（research/experiment.py が設定。本番は作らない）
# 運用記録に残し、モデルごとの実績を分けて点検する（v1:〜11/18、v2: リッジ回帰、v3: ドル円をFXYから、
# v4: 引け後の適時開示があった銘柄の確率を出し直す。2026-12-19 PDCA#19、data/tdnet.py、
# v5: 日経先物を清算値ではなく米国の引け後1時間（取引休止の直前）の値に。2026-12-22 PDCA#21、nkd_after_close）
MODEL_VERSION = "v5"
# AIの仮想運用（2026-11-22 PDCA#11）: 毎朝の予報で「終値が上がる確率60%以上・寄付きと同じ向き」の上位5銘柄を
# 寄付き成行で買い、引け成行で売る（決算またぎは除く）。寄付き・大引けとも板寄せで約定するので、検証の値段＝約定する値段
PAPER_TOP, PAPER_MIN_P = 5, 0.6  # 運用記録に残し、モデルごとの実績を分けて点検できるようにする（v1: 〜2026-11-18、v2: リッジ回帰）


def _is_closed(d) -> bool:
    """東証の休場日（土日・祝日・年末年始 12/31〜1/3）。"""
    if d.weekday() >= 5 or (d.month, d.day) in ((12, 31), (1, 1), (1, 2), (1, 3)):
        return True
    return bool(jpholiday and jpholiday.is_holiday(d))


def _target_date(now: datetime) -> pd.Timestamp:
    """予報の対象日。16:00（大引け15:30＋Yahooの配信遅延）前ならその日、以降・休場日なら次の取引日。"""
    d = now.date()
    if _is_closed(d) or (now.hour, now.minute) >= (16, 0):
        d += timedelta(days=1)
        while _is_closed(d):
            d += timedelta(days=1)
    return pd.Timestamp(d)


def _last_before(close: pd.DataFrame, sym: str, idx: pd.DatetimeIndex) -> pd.Series:
    """各日dについて「d より前の暦日に確定した最終値」。米国・先物はd日の東京寄付き前に確定済み。"""
    s = close[sym].dropna()
    cal = s.reindex(pd.date_range(s.index[0], idx[-1])).ffill().shift(1)
    return cal.reindex(idx)


def _roll_ridge(y: np.ndarray, X: np.ndarray, outer: np.ndarray, lam: float, n: int = 250,
                min_n: int | None = None, prior: np.ndarray | None = None) -> np.ndarray:
    """y（寄付きギャップ）を複数の海外指標 X で同時に説明する係数を、各日までの直近n日だけで推定する（リッジ回帰）。
    指標の大きさを揃えた尺度で係数を0へ縮め、相関の強い指標どうしで係数が暴れないようにする。outer は X の外積。"""
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    Xo, yo = np.where(ok[:, None], X, 0.0), np.where(ok, y, 0.0)

    def win(a):
        c = np.cumsum(a, axis=0)
        c[n:] = c[n:] - c[:-n]
        return c
    XX = win(np.where(ok[:, None, None], outer, 0.0))
    Xy, cnt = win(Xo * yo[:, None]), win(ok.astype(float))
    k = X.shape[1]
    D = lam * np.einsum("tii->ti", XX)
    A = XX + D[:, :, None] * np.eye(k) + 1e-14 * np.eye(k)
    if prior is not None:  # 0ではなく prior（例: 全銘柄平均の係数）へ向けて縮める
        Xy = Xy + D * np.nan_to_num(prior)
    B = np.linalg.solve(A, Xy[..., None])[..., 0]
    B[cnt < (min_n or min(120, n // 2))] = np.nan
    return B


def _ridge_preds(gaps: dict, adrs: dict, fac: np.ndarray, lam: float = None, prior=None):
    """銘柄ごとのリッジ回帰で、翌営業日の想定ギャップを全銘柄分まとめて求める。
    gaps: 銘柄→寄付きギャップ(T,)、adrs: 銘柄→ADRの想定ギャップ(T,)（ADRのある銘柄だけ）、fac: 夜間の海外指標(T,k)。
    返り値: {銘柄: (指標だけの予測, ADRも使った予測)}、係数の全銘柄平均(T,k)、ADR係数の平均(T,)。
    prior=(係数の平均, ADR係数の平均) を渡すと、0ではなく全銘柄平均の係数へ向けて縮める（研究用）。"""
    lam = RIDGE_LAM if lam is None else lam
    outer = np.einsum("ti,tj->tij", np.nan_to_num(fac), np.nan_to_num(fac))
    # 予測に使う翌日の値。一部の指標だけ欠けた日（配信遅れ等）は「動きなし」とみなす（日経先物が無い日は予報自体を出さない）
    fac_next = np.nan_to_num(_next(fac))
    out, Bs, Ba = {}, [], []
    for s, g in gaps.items():
        B = _roll_ridge(g, fac, outer, lam, RIDGE_N, prior=None if prior is None else prior[0])
        p = (B * fac_next).sum(axis=1)
        Bs.append(B)
        pa = p
        if s in adrs:  # ADRのある銘柄は「ADRの想定ギャップ」も同時に説明変数に入れる。ADRが取引されなかった日は p
            a = adrs[s][:, None]
            X = np.hstack([fac, a])
            pr = None if prior is None else np.hstack([prior[0], prior[1][:, None]])
            B2 = _roll_ridge(g, X, np.einsum("ti,tj->tij", np.nan_to_num(X), np.nan_to_num(X)), lam, RIDGE_N, prior=pr)
            p2 = (B2 * np.hstack([fac_next, _next(a)])).sum(axis=1)
            Ba.append(B2[:, -1])
            pa = np.where(np.isnan(p2), p, p2)
        out[s] = (p, pa)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return out, np.nanmean(Bs, axis=0), np.nanmean(Ba, axis=0) if Ba else None


def _us_close_utc(day: pd.Timestamp) -> datetime:
    """米国の取引日 day の引け（ニューヨーク16時）。夏時間・冬時間を自動で扱う。"""
    from zoneinfo import ZoneInfo
    return datetime(day.year, day.month, day.day, 16, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)


def _next(X: np.ndarray) -> np.ndarray:
    """行tに行t+1の値（翌営業日の寄付き前に既知の海外情報）を載せる。最終行はNaN。"""
    return np.vstack([X[1:], np.full((1, X.shape[1]), np.nan)])


def _clean_spikes(df: pd.DataFrame) -> pd.DataFrame:
    """前後の日の中央値と比べて半分以下/2倍以上の値が1〜2日だけ現れる異常値を欠損にする。
    東証は値幅制限で1日に2倍・半分にはならないため、本当の値動きは消えない。
    （Yahooの1306.Tは2026-03-30/31だけ約1/10の値で、βが約120日間ほぼ0に壊れていた）"""
    med = df.rolling(5, center=True, min_periods=3).median()
    ratio = df / med
    return df.mask((ratio < 0.5) | (ratio > 2.0))


def _roll_beta(y: pd.Series, x: pd.Series, n: int = 250) -> pd.Series:
    return y.rolling(n, min_periods=60).cov(x) / x.rolling(n, min_periods=60).var()


def _world_links(fac_all: dict, gaps: dict, n: int = 250) -> dict:
    """世界の動きと日本株のつながり（画面の説明用。予報の計算には使わない）。
    moves: 各指標の今朝の動き [%（金利は%ポイント）, ふだんの1日の何倍か]
    stock: 銘柄ごとに、市場全体と違う動き（その日の全銘柄平均との差）と相関が強い指標 上位2つ [指標, 相関×100]
    links: 指標ごとに、その動きと同じ向き（+）・逆向き（-）に動きやすい銘柄 [銘柄, 相関×100]"""
    tks = list(gaps)
    if len(tks) < 30:
        return {}
    G = np.column_stack([gaps[s] for s in tks])[:-1]  # 最終行（対象日）は寄付き前で答えが無い
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        R = G - np.nanmean(G, axis=1, keepdims=True)  # 市場全体の動きを除いた、銘柄ごとの違い
    out = {"moves": {}, "links": {}, "stock": {s: [] for s in tks}, "n": n}
    for k, ser in fac_all.items():
        x_all = ser.to_numpy(float)
        x_last, x = x_all[-1], x_all[:-1][-n:]
        sd = np.nanstd(x)
        out["moves"][k] = [_pct(x_last), None if not sd or np.isnan(x_last) else round(float(abs(x_last) / sd), 1)]
        if k in ("nkd", "ewj_imp"):  # 日本株そのものの夜間の値段なので、つながりの説明には使わない
            continue
        Y = R[-n:]
        ok = np.isfinite(x)[:, None] & np.isfinite(Y)
        cnt = ok.sum(0)
        xm = np.where(ok, x[:, None], np.nan)
        xc, yc = xm - np.nanmean(xm, 0), np.where(ok, Y, np.nan) - np.nanmean(np.where(ok, Y, np.nan), 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            c = np.nansum(xc * yc, 0) / np.sqrt(np.nansum(xc ** 2, 0) * np.nansum(yc ** 2, 0))
        c = np.where(cnt >= n // 2, c, np.nan)
        order = np.argsort(-np.nan_to_num(c, nan=0))
        pos = [[tks[i], round(float(c[i]) * 100)] for i in order[:3] if c[i] >= .2]
        neg = [[tks[i], round(float(c[i]) * 100)] for i in order[::-1][:3] if c[i] <= -.2]
        out["links"][k] = pos + neg
        for i, s in enumerate(tks):
            if np.isfinite(c[i]) and abs(c[i]) >= .2:
                out["stock"][s].append([k, round(float(c[i]) * 100)])
    out["stock"] = {s: sorted(v, key=lambda e: -abs(e[1]))[:2] for s, v in out["stock"].items() if v}
    return out


def build_panel(px: pd.DataFrame, tickers: list[str], target: pd.Timestamp):
    """銘柄×日付の特徴量パネル。行tの海外系特徴は「t翌営業日の寄付き前に既知の値」。"""
    px = px[px.index < target]  # 対象日当日の値動き（寄付き後の実行時など）を絶対に使わない
    C, O, H, L = (_clean_spikes(px[k]) if CLEAN else px[k] for k in ("Close", "Open", "High", "Low"))
    if FX_FROM_ETF and FX_ETF in C.columns and C[FX_ETF].notna().sum() > 250:
        inv = 1 / C[FX_ETF]  # 円の価値の逆数＝ドル円に比例
        scale = (C[FX] / inv).dropna().tail(60).median()  # 表示用にドル円の水準へそろえる（変化率・比率には影響しない）
        C = C.copy()
        C[FX] = inv * scale
    V = px["Volume"]
    jp = C[MKT].dropna().index
    jp = jp[jp < target]
    idx = jp.append(pd.DatetimeIndex([target]))

    lv = {k: _last_before(C, k, idx) for k in (SPX, SOX, FX, NKD)}
    vix_lvl = _last_before(C, US_EXTRA["vix"], idx) if US_EXTRA["vix"] in C.columns else pd.Series(np.nan, index=idx)
    spx, sox, fx = (lv[k] / lv[k].shift(1) - 1 for k in (SPX, SOX, FX))
    # ^N225 の最新終値が欠けている日は、日経225ETFの騰落率で前回値から補完する。
    # （2026-10-14〜16に前日終値が未反映のまま1日古い値で埋まり、先物ギャップを最大5%読み違えた）
    n225 = C[N225].reindex(idx)
    n225_missing = bool(pd.isna(n225.iloc[-2]))
    if N225_ETF in C.columns:
        etf = C[N225_ETF].reindex(idx)
        n225 = n225.fillna(n225.ffill() * etf / etf.where(n225.notna()).ffill())
    n225 = n225.ffill()
    nkd_raw = lv[NKD] / n225.shift(1) - 1  # 先物が示す日経の寄付きギャップ
    nkd = nkd_raw - nkd_raw.rolling(60, min_periods=20).median()  # 金利・配当由来のベーシスを除去
    mkt = C[MKT].reindex(idx)
    mkt_r = mkt / mkt.shift(1) - 1

    def implied_gap(us_sym: str, jp_close: pd.Series) -> pd.Series:
        """米国でついた値段(円換算)÷前日の東京終値 を、通常の比率で割って求めた「翌朝の東京の想定ギャップ」。"""
        if us_sym not in C.columns or C[us_sym].notna().sum() < 120:
            return pd.Series(np.nan, index=idx)
        px_l = _last_before(C, us_sym, idx)
        vol_l = _last_before(V, us_sym, idx)
        raw = px_l * lv[FX] / jp_close.shift(1)
        raw = raw.where(vol_l > 0)  # 米国で取引が成立しなかった日の値段は古いので使わない
        ratio = raw.rolling(60, min_periods=20).median().shift(1)  # ADR比率・為替換算の通常水準
        return raw / ratio - 1

    ext = {}
    for k, sym in {**US_EXTRA, **US_SECTORS, **US_SECTORS2, **(GLOBAL if RESEARCH else {})}.items():
        if sym in C.columns and C[sym].notna().sum() >= 120:
            l = _last_before(C, sym, idx)
            ext[k] = (l - l.shift(1)) / 100 if k == "tnx" else l / l.shift(1) - 1  # 金利は%ポイント差
        else:
            ext[k] = pd.Series(np.nan, index=idx)
    ewj_imp = implied_gap("EWJ", mkt)
    fac_all = {"nkd": nkd, "spx": spx, "sox": sox, "fx": fx, "ewj_imp": ewj_imp, **ext}
    fac = np.column_stack([fac_all[k].to_numpy(float) for k in RIDGE_FACTORS])
    ridge_missing = [k for k, x in zip(RIDGE_FACTORS, fac[-1]) if np.isnan(x)]
    gaps, adrs = {}, {}  # 寄付きギャップとADRの想定ギャップを全銘柄分先に作る
    for s in tickers:
        if s in C.columns and C[s].reindex(idx).notna().sum() >= 300:
            c = C[s].reindex(idx)
            gaps[s] = (O[s].reindex(idx) / c.shift(1) - 1).to_numpy(float)
            if s in ADR:
                adrs[s] = implied_gap(ADR[s], c).to_numpy(float)
    ridge, B_mean, Ba_mean = _ridge_preds(gaps, adrs, fac)
    world = {}  # 画面の「世界の動き」用（inputs["_world"] で返し、build_overnight_forecast が取り出す）
    if not RESEARCH:
        try:
            world = _world_links(fac_all, gaps)
        except Exception as e:  # 説明用なので、失敗しても予報は出す
            print(f"  [警告] 世界の動きのつながりを計算できませんでした: {e}")
    research = {}
    if RESEARCH:
        for lam in (0.3, 1.0):  # 全銘柄平均の係数へ縮める（経験ベイズ）
            pooled = _ridge_preds(gaps, adrs, fac, lam=lam, prior=(B_mean, Ba_mean))[0]
            research[f"pred_ridge_pool{str(lam).replace('.', '')}"] = {k: v[1] for k, v in pooled.items()}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            adrb = np.nanmean(np.vstack(list(adrs.values())), axis=0)  # 日本企業ADRの想定ギャップの平均（ADRバスケット）
        research["pred_ridge_b"] = {k: v[1] for k, v in _ridge_preds(gaps, adrs, np.hstack([fac, adrb[:, None]]))[0].items()}
        fac_g = np.column_stack([fac] + [fac_all[k].to_numpy(float) for k in GLOBAL])  # 19指標＋世界の夜間の動き
        research["pred_ridge_g"] = {k: v[1] for k, v in _ridge_preds(gaps, adrs, fac_g)[0].items()}
        nxt = pd.Series(idx[1:].append(pd.DatetimeIndex([pd.NaT])), index=idx)  # 行tの「翌営業日」
        cal = pd.DataFrame({"dow": nxt.dt.dayofweek, "gapdays": (nxt - nxt.index).dt.days,
                            "monthpos": nxt.groupby(nxt.dt.to_period("M")).cumcount(),
                            "sq": ((nxt.dt.dayofweek == 4) & nxt.dt.day.between(8, 14)).astype(float)}, index=idx)
        cal["monthend"] = cal.monthpos.groupby(nxt.dt.to_period("M")).transform("max") - cal.monthpos

    frames = []
    for s in tickers:
        if s not in C.columns:
            continue
        c, o, h, l, v = (X[s].reindex(idx) for X in (C, O, H, L, V))
        if c.notna().sum() < 300:
            continue
        r = c / c.shift(1) - 1
        gap = o / c.shift(1) - 1
        f = pd.DataFrame(index=idx)
        f["r1"] = r
        for n in (1, 5, 20):
            f[f"x{n}"] = c / c.shift(n) - mkt / mkt.shift(n)
        f["vol20"] = r.rolling(20).std()
        f["vratio"] = v / v.rolling(20).mean().shift(1)
        f["clv"] = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
        f["gap_today"] = gap
        up, dn = r.clip(lower=0).rolling(14).mean(), (-r.clip(upper=0)).rolling(14).mean()
        f["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
        f["beta"] = r.rolling(120).cov(mkt_r) / mkt_r.rolling(120).var()
        # 銘柄ごとの寄付きギャップの感応度（当日までの実績のみで推定）
        f["gbeta"], f["sbeta"], f["fbeta"] = _roll_beta(gap, nkd), _roll_beta(gap, sox), _roll_beta(gap, fx)
        # 翌営業日の寄付き前に既知の海外情報を行tに載せる
        f["spx"], f["sox"], f["fx"], f["nkd"] = spx.shift(-1), sox.shift(-1), fx.shift(-1), nkd.shift(-1)
        f["pred_gap"] = f.gbeta * f.nkd
        f["pred_sox"] = f.sbeta * f.sox
        f["pred_fx"] = f.fbeta * f.fx
        f["pred_all"] = f.pred_gap + f.pred_sox + f.pred_fx
        for k in US_EXTRA:
            f[k] = ext[k].shift(-1)
        f["ewj_imp"] = ewj_imp.shift(-1)
        for k in US_SECTORS:
            f[f"pred_{k}"] = _roll_beta(gap, ext[k]) * ext[k].shift(-1)  # 感応度は当日まで、リターンは翌日分
        adr = implied_gap(ADR[s], c) if s in ADR else pd.Series(np.nan, index=idx)
        f["adr_imp"] = adr.shift(-1)
        f["adr_has"] = float(s in ADR)
        # 19の海外指標（＋ADR）で寄付きギャップを同時に説明する銘柄ごとの係数（当日までの直近250日）×翌日の指標＝想定ギャップ
        f["pred_ridge"], f["pred_ridge_adr"] = ridge[s]
        for k, v in research.items():
            f[k] = v[s]
        if RESEARCH:
            f[list(cal.columns)] = cal
            for k in GLOBAL:
                f[f"g_{k}"] = ext[k].shift(-1)  # 翌営業日の寄付き前に終わった欧州・米国の市場の動き
        f["vixlvl"] = vix_lvl.shift(-1)  # 分析用（学習には使わない）
        f["y_cc"] = r.shift(-1)
        f["y_gap"] = gap.shift(-1)
        f["close"] = c
        f["tk"] = s
        frames.append(f.iloc[:-1])  # 対象日の行自体は特徴量を持たないので落とす
    panel = pd.concat(frames).rename_axis("date").reset_index()
    # その日の全銘柄の中での位置（選び分け用）と、その日の平均との差（答え）
    by = panel.groupby("date")
    g = by.pred_ridge_adr
    panel["rel_ridge"], panel["rank_ridge"] = panel.pred_ridge_adr - g.transform("mean"), g.rank(pct=True)
    for f in REL_DM:
        panel[f + "_dm"] = panel[f] - by[f].transform("mean")
    panel["y_rel"] = panel.y_cc - by.y_cc.transform("mean")
    if RESEARCH:
        panel = _trust_features(panel)
    inputs = {
        "spxPct": _pct(spx.iloc[-1]), "soxPct": _pct(sox.iloc[-1]), "usdjpyPct": _pct(fx.iloc[-1]),
        "usdjpy": _round(lv[FX].iloc[-1], 2), "nkdPct": _pct(nkd_raw.iloc[-1]), "nkd": _round(lv[NKD].iloc[-1], 0),
        "n225": _round(n225.iloc[-2], 0), "n225Estimated": n225_missing,
        "ridgeMissing": ridge_missing,  # 点検用: 対象日の朝に欠けていた海外指標（0とみなした）
        "_world": world,
    }
    return panel, inputs


def _trust_features(panel: pd.DataFrame) -> pd.DataFrame:
    """研究用: 想定ギャップの「最近の当たり具合」。行tの y は翌営業日の値なので、行tで使えるのは行t-1までの答えだけ。
    銘柄ごと（直近60日）: 向きの的中率・実際÷想定の傾き。市場全体（直近20日）: 銘柄間の相関（寄付き/終値）と的中率。"""
    panel = panel.sort_values(["tk", "date"]).reset_index(drop=True)
    pr, yg = panel.pred_ridge_adr, panel.y_gap
    ok = pr.notna() & yg.notna() & (yg != 0)
    tmp = pd.DataFrame({"tk": panel.tk, "hit": ((pr > 0) == (yg > 0)).astype(float).where(ok),
                        "xy": (pr * yg).where(ok), "xx": (pr * pr).where(ok)})
    g = tmp.groupby("tk")
    prev = {c: g[c].transform(lambda x: x.rolling(60, min_periods=30).mean().shift(1)) for c in ("hit", "xy", "xx")}
    panel["hit_tk60"], panel["slope_tk60"] = prev["hit"], prev["xy"] / prev["xx"]
    day = panel.assign(hit=tmp.hit).groupby("date").apply(lambda d: pd.Series({
        "skill_mkt20": d.pred_ridge_adr.corr(d.y_gap), "follow_mkt20": d.pred_ridge_adr.corr(d.y_cc), "hit_mkt20": d.hit.mean()}))
    day = day.sort_index().rolling(20, min_periods=10).mean().shift(1)
    return panel.merge(day, left_on="date", right_index=True, how="left")


def _pct(x):
    return None if x is None or pd.isna(x) else round(float(x) * 100, 2)


def _round(x, nd):
    return None if x is None or pd.isna(x) else round(float(x), nd)


def _model():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=400, l2_regularization=1.0, random_state=0)


def _labeled(panel: pd.DataFrame, y: str) -> pd.DataFrame:
    d = panel[panel[y].notna() & (panel[y] != 0)]
    return d.assign(label=(d[y] > 0).astype(int))


def _band_table(p: np.ndarray, label: np.ndarray) -> list[dict]:
    rows = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum() >= 30:
            rows.append({"lo": round(lo * 100), "hi": round(min(hi, 1) * 100), "n": int(m.sum()),
                         "upRate": round(float(label[m].mean()) * 100, 1)})
    return rows


def recency_weights(dates: pd.Series, half_life_days: float | None) -> np.ndarray | None:
    """新しいデータほど重く学習するための重み（半減期は暦日）。Noneなら全期間を同じ重さで扱う。"""
    if not half_life_days:
        return None
    age = (dates.max() - dates).dt.days.to_numpy()
    return 0.5 ** (age / half_life_days)


def _validate(panel: pd.DataFrame, quarters: int = 8, feats: list[str] | None = None, model_fn=None,
              keep_preds: bool = False, half_life: float | None = None, weight_fn=None) -> dict:
    """直近8四半期を1四半期ずつ「それ以前のデータだけで学習→予測」して答え合わせする。"""
    feats = feats or FEATURES
    out = {}
    folds = pd.date_range(end=panel.date.max(), periods=quarters + 1, freq="QS")
    mkt_rows = []
    kept = {}
    for y in ("y_cc", "y_gap"):
        d = _labeled(panel, y)
        preds = []
        for i, f0 in enumerate(folds):
            f1 = folds[i + 1] if i + 1 < len(folds) else d.date.max() + pd.Timedelta(days=1)
            tr, te = d[d.date < f0 - pd.Timedelta(days=3)], d[(d.date >= f0) & (d.date < f1)]
            if len(te) == 0 or len(tr) < 20000:
                continue
            w = recency_weights(tr.date, half_life)
            if weight_fn is not None:  # 研究用: 学習時の重み（例: 値動きの大きさ）
                w = weight_fn(tr, y) * (1.0 if w is None else w)
            m = (model_fn or _model)().fit(tr[feats], tr.label, sample_weight=w)
            preds.append(te.assign(p=m.predict_proba(te[feats])[:, 1]))
        P = pd.concat(preds)
        p, lab = P.p.to_numpy(), P.label.to_numpy()
        hc = (p >= HIGH_CONF) | (p <= 1 - HIGH_CONF)
        kept[y] = P[["date", "tk", "label", "p"]]
        if keep_preds:  # 実験用: 日ごとの比較検定に使う（JSONには出さない）
            out.setdefault("_preds", {})[y] = kept[y]
        out[y] = {
            "n": int(len(P)),
            "auc": round(float(roc_auc_score(lab, p)), 4),
            "accuracy": round(float(((p > .5) == lab).mean()) * 100, 1),
            "baseline": round(float(max(lab.mean(), 1 - lab.mean())) * 100, 1),
            "highConfN": int(hc.sum()),
            "highConfAccuracy": round(float(((p[hc] > .5) == lab[hc]).mean()) * 100, 1) if hc.sum() else None,
            "bands": _band_table(p, lab),
        }
        if y == "y_cc":
            mkt_rows = P.groupby("date").agg(p=("p", "mean"), ret=("y_cc", "mean"))
        out["from"], out["to"] = str(P.date.min().date()), str(P.date.max().date())
    # 寄付きと終値の予報が逆向きの銘柄は終値の的中が約50%（2026-10-28 PDCA#4）。同じ向きの時だけ終値を予報する
    m = kept["y_cc"].merge(kept["y_gap"][["date", "tk", "p"]], on=["date", "tk"], suffixes=("", "_g"))
    agree = (m.p > .5) == (m.p_g > .5)
    out["y_cc"]["agreeShare"] = round(float(agree.mean()) * 100, 1)
    out["y_cc"]["agreeAccuracy"] = round(float(((m.p > .5) == m.label)[agree].mean()) * 100, 1)
    out["y_cc"]["splitAccuracy"] = round(float(((m.p > .5) == m.label)[~agree].mean()) * 100, 1)
    out["regimes"] = _regime_table(m, kept["y_gap"], panel)
    # 銘柄の選び分け（その日の平均より上か）。v2の確率と、選び分け専用モデルの確率で比べる（PDCA#16）
    d = _labeled(panel, "y_rel")
    rel_preds = []
    for i, f0 in enumerate(folds):
        f1 = folds[i + 1] if i + 1 < len(folds) else d.date.max() + pd.Timedelta(days=1)
        tr, te = d[d.date < f0 - pd.Timedelta(days=3)], d[(d.date >= f0) & (d.date < f1)]
        if len(te) == 0 or len(tr) < 20000:
            continue
        mr = (model_fn or _model)().fit(tr[FEATURES_REL], tr.label)
        rel_preds.append(te[["date", "tk"]].assign(p=mr.predict_proba(te[FEATURES_REL])[:, 1]))
    ycc = panel[["date", "tk", "y_cc"]]
    out["relative"] = {"v2": _rel_metrics(kept["y_cc"][["date", "tk", "p"]].merge(ycc, on=["date", "tk"])),
                       "rel": _rel_metrics(pd.concat(rel_preds).merge(ycc, on=["date", "tk"])) if rel_preds else None}
    if keep_preds and rel_preds:
        out.setdefault("_preds", {})["y_rel"] = pd.concat(rel_preds)
    out["paper"] = _paper_backtest(m, panel)
    hit = (mkt_rows.p > .5) == (mkt_rows.ret > 0)
    strong = (mkt_rows.p >= .6) | (mkt_rows.p <= .4)
    out["market"] = {
        "n": int(len(mkt_rows)), "accuracy": round(float(hit.mean()) * 100, 1),
        "baseline": round(float(max((mkt_rows.ret > 0).mean(), (mkt_rows.ret <= 0).mean())) * 100, 1),
        "strongN": int(strong.sum()),
        "strongAccuracy": round(float(hit[strong].mean()) * 100, 1) if strong.sum() else None,
        # 確率帯ごとの方向的中（2026-11-22 PDCA#12: 45〜55%は約53%で五分五分、55〜60%は約68%、65%以上は約83%）
        "bands": [{"lo": round(lo * 100), "hi": round(min(hi, 1) * 100), "n": int(sel.sum()), "acc": round(float(hit[sel].mean()) * 100, 1)}
                  for lo, hi in MKT_BANDS for sel in [(mkt_rows.p >= lo) & (mkt_rows.p < hi)] if sel.sum() >= 10],
    }
    return out


def _rel_metrics(d: pd.DataFrame) -> dict | None:
    """日ごとの「選び分け」の成績: 予報の確率の平均からの上下と、実際の騰落の平均からの上下の一致率（相対的中）と、
    銘柄間の順位相関（スピアマン）。ほぼ全銘柄が同じ向きの日でも、市場全体の向きと切り離して実力を測れる。"""
    acc, ic = [], []
    for _, g in d[d.y_cc.notna()].groupby("date"):
        if len(g) < 30:
            continue
        ry, rp = g.y_cc - g.y_cc.mean(), g.p - g.p.mean()
        ok = ry != 0
        acc.append(float(((rp > 0) == (ry > 0))[ok].mean()) * 100)
        ic.append(float(g.p.corr(g.y_cc, method="spearman")))
    if not acc:
        return None
    return {"days": len(acc), "acc": round(float(np.mean(acc)), 1), "ic": round(float(np.mean(ic)), 3),
            "icSE": round(float(np.std(ic, ddof=1) / np.sqrt(len(ic))), 3)}


def _rel_day(preds: dict, rows: pd.DataFrame) -> dict | None:
    """答え合わせの日の「選び分け」（v2の確率と、あれば選び分けモデルの確率）。"""
    tks = [t for t in preds if t in rows.index and pd.notna(rows.at[t, "y_cc"])]
    if len(tks) < 30:
        return None
    ac = rows.loc[tks, "y_cc"].astype(float).to_numpy()
    ry = ac - ac.mean()
    ok = ry != 0

    def m(p):
        rp = p - p.mean()
        return int(((rp > 0) == (ry > 0))[ok].sum()), round(float(pd.Series(p).corr(pd.Series(ac), method="spearman")), 3)
    out = {"n": int(ok.sum())}
    out["v2"], out["icV2"] = m(np.array([preds[t][0] for t in tks], float))
    if all(len(preds[t]) > 2 for t in tks):
        out["rel"], out["icRel"] = m(np.array([preds[t][2] for t in tks], float))
    return out


def _paper_backtest(m: pd.DataFrame, panel: pd.DataFrame) -> dict | None:
    """仮想運用のルールを、検証期間の予報（先読みなし）に当てはめた成績。売買コスト0%（手数料0円・板寄せ）と0.1%の両方。"""
    d = m.merge(panel[["date", "tk", "y_cc", "y_gap"]], on=["date", "tk"])
    d["oc"] = (1 + d.y_cc) / (1 + d.y_gap) - 1  # 翌営業日の寄付き→大引け
    d = d[d.oc.notna()]
    picks = d[(d.p >= PAPER_MIN_P) & (d.p_g >= .5)].sort_values("p", ascending=False).groupby("date").head(PAPER_TOP)
    daily = picks.groupby("date").oc.mean().reindex(sorted(d.date.unique())).fillna(0.0)  # 条件を満たす銘柄がない日は売買しない
    if not len(daily):
        return None

    def stats(cost):
        r = daily - cost * (daily != 0)
        eq = (1 + r).cumprod()
        return {"avg": round(float(r.mean()) * 100, 3), "total": round(float(eq.iloc[-1] - 1) * 100, 1),
                "maxDD": round(float((eq / eq.cummax() - 1).min()) * 100, 1),
                "win": round(float((r[daily != 0] > 0).mean()) * 100)}
    return {"days": int(len(daily)), "traded": int((daily != 0).sum()), "allAvg": round(float(d.groupby("date").oc.mean().mean()) * 100, 3),
            "cost0": stats(0.0), "cost10": stats(0.001)}


def _paper_live(history: dict) -> dict:
    """仮想運用の実績。寄付き後に作った予報の日は、寄付きで買えないので数えない。"""
    allp = history.get("paper") or []
    rows = [p for p in allp if not p.get("late") and not p.get("x")]
    out = {"days": len(rows), "late": sum(1 for p in allp if p.get("late")), "invalid": sum(1 for p in allp if p.get("x") and not p.get("late"))}
    if not rows:
        return out

    def stats(cost):
        r = np.array([(p["ret"] / 100 - cost) if p["picks"] else 0.0 for p in rows])
        eq = np.cumprod(1 + r)
        return {"total": round(float(eq[-1] - 1) * 100, 2), "maxDD": round(float((eq / np.maximum.accumulate(eq) - 1).min()) * 100, 2)}
    traded = [p for p in rows if p["picks"]]
    out.update({"since": rows[0]["d"], "traded": len(traded),
                "win": round(sum(p["ret"] > 0 for p in traded) / len(traded) * 100) if traded else None,
                "cost0": stats(0.0), "cost10": stats(0.001), "recent": allp[-10:][::-1]})
    return out


MKT_BANDS = [(0, .35), (.35, .40), (.40, .45), (.45, .55), (.55, .60), (.60, .65), (.65, 1.01)]


REGIMES = {
    "nkd": ("夜間の日経先物の動き（絶対値）", [0, .005, .01, .02, 1], ["0.5%未満", "0.5〜1%", "1〜2%", "2%以上"]),
    "vixlvl": ("VIX（米国の恐怖指数）", [0, 15, 20, 25, 999], ["15未満", "15〜20", "20〜25", "25以上"]),
}


def _regime_table(cc: pd.DataFrame, gap: pd.DataFrame, panel: pd.DataFrame) -> dict:
    """荒れ相場ほど当たるのか外れるのか。夜間の先物の動きの大きさ・VIX水準ごとの検証的中率。"""
    ctx = panel[["date", "tk", "nkd", "vixlvl"]]
    c = cc.merge(ctx, on=["date", "tk"]).assign(hit=lambda d: (d.p > .5) == d.label, agree=lambda d: (d.p > .5) == (d.p_g > .5))
    g = gap.merge(ctx, on=["date", "tk"]).assign(hit=lambda d: (d.p > .5) == d.label)
    out = {}
    for col, (title, bins, labels) in REGIMES.items():
        val = (lambda d: d[col].abs()) if col == "nkd" else (lambda d: d[col])
        cb, gb = pd.cut(val(c), bins, labels=labels), pd.cut(val(g), bins, labels=labels)
        rows = []
        for lab, lo, hi in zip(labels, bins[:-1], bins[1:]):
            cm, gm = cb == lab, gb == lab
            if cm.sum() < 300:
                continue
            rows.append({"label": lab, "lo": lo, "hi": hi, "days": int(c[cm].date.nunique()),
                         "cc": round(float(c[cm].hit.mean()) * 100, 1),
                         "ccAgree": round(float(c[cm & c.agree].hit.mean()) * 100, 1),
                         "gap": round(float(g[gm].hit.mean()) * 100, 1)})
        out[col] = {"title": title, "rows": rows}
    return out


def _band_hit(bands: list[dict], p: float) -> float | None:
    """予測確率pと同じ帯の過去実績から「この向きの予報が当たった率」を返す。"""
    for b in bands:
        if b["lo"] <= p * 100 < b["hi"] or (p == 1 and b["hi"] == 100):
            return b["upRate"] if p >= .5 else round(100 - b["upRate"], 1)
    return None


def _replay_pending(px: pd.DataFrame, tickers: list[str], pend: dict, panel_now: pd.DataFrame) -> dict | None:
    """前回の予報を「確定したデータだけ」で作り直した場合の入力と的中率（毎朝の自動点検）。
    本番の記録と大きく違えば、本番だけで起きたデータの欠け・遅延・混入を疑う（2026-10の^N225、11月の先物の混入はこれで見つかった）。"""
    try:
        T = pd.Timestamp(pend["d"])
        old, inp = build_panel(px, tickers, T)
        base = old.date.max()
        if str(base.date()) != pend["b"]:
            return None
        last = old[old.date == base]
        last = last[last[OVERNIGHT + STOCK].notna().all(axis=1) & last.tk.isin(list(pend["preds"]))]
        ans = panel_now[panel_now.date == base].set_index("tk")
        out = {"nkd": inp["nkdPct"]}
        probs = {}
        for y in ("y_cc", "y_gap"):
            d = _labeled(old, y)
            probs[y] = _model().fit(d[FEATURES], d.label).predict_proba(last[FEATURES])[:, 1]
        mp = float(probs["y_cc"].mean())
        probs = tdnet.adjust(last, probs, {t: {"c": v["c"]} for t, v in (pend.get("ev") or {}).items()})  # 予報の時に使った開示
        for y, key in (("y_cc", "cc"), ("y_gap", "gap")):
            p = probs[y]
            a = ans[y].reindex(last.tk).to_numpy(float)
            ok = ~np.isnan(a) & (a != 0)
            out[key] = round(float(((p > .5) == (a > 0))[ok].mean()) * 100, 1) if ok.any() else None
            if y == "y_cc":
                out["mp"] = round(mp * 100, 1)  # 市場全体の上昇確率（再現）
        return out
    except Exception as e:  # 点検の失敗で予報を止めない
        print(f"  [警告] 前回予報の再現に失敗: {e}")
        return None


def _day_flags(pend: dict, rec: dict, rp: dict | None) -> list[str]:
    """その日の予報について、点検で確認すべき点（注意）を列挙する。"""
    fl, inp = [], pend.get("in") or {}
    at = pend.get("at")
    if at and at >= "09:00":
        fl.append(f"寄付き後に作成（{at}）")
    if inp.get("est"):
        fl.append("前日の日経平均を日経225ETFで補完")
    # 先物を清算値にそろえるのは、2026-12-17以降は確定予報の通常の動作なので注意には出さない（入力の記録 futuresFixed には残す）
    if inp.get("ev") is False:
        fl.append("適時開示を取得できず、開示の反映なし")
    if inp.get("miss"):
        fl.append("欠けた指標: " + "・".join(inp["miss"]))
    if rp:
        if rp.get("nkd") is not None and inp.get("nkd") is not None and abs(rp["nkd"] - inp["nkd"]) > 0.3:
            fl.append(f"先物の入力が確定値と違う（記録{inp['nkd']:+.2f}% / 確定{rp['nkd']:+.2f}%）")
        for k, name, n in (("cc", "終値", rec["n"]), ("gap", "寄付き", rec["gn"])):
            if rp.get(k) is not None and n:
                diff = rec[k] / n * 100 - rp[k]
                if abs(diff) >= 10:  # 同じモデル・同じデータなら一致するはず。差はデータの違いを示す
                    fl.append(f"確定データでの再現と{name}の的中が{diff:+.0f}pt違う")
    return fl


HELD_DAYS = 14  # 株価がそろわず答え合わせを待つ予報を残しておく日数（暦日）


def _update_history(history: dict, panel: pd.DataFrame, today_pred: dict | None, replay: dict | None = None) -> dict:
    """前回の予報を実績と照合して日次サマリーに追加し、今回の予報を保留中として保存する。
    株価の欠けで照合できない予報は捨てずに held に残し、次の更新で照合し直す（2026-12-22の記録が消えた。PDCA#22）。
    HELD_DAYS を過ぎても照合できなければ lost に理由を残す（黙って消さない）。"""
    pend, last_date, held = history.get("pending"), panel.date.max(), []
    for old in history.pop("held", []):
        if _grade(history, panel, old, None):
            print(f"  保留していた{old['d']}の予報を答え合わせしました")
        elif last_date - pd.Timestamp(old["d"]) > pd.Timedelta(days=HELD_DAYS):
            history.setdefault("lost", []).append({"d": old["d"], "why": f"{HELD_DAYS}日たっても株価がそろわず、答え合わせできなかった"})
            print(f"  [警告] {old['d']}の予報は株価がそろわず、答え合わせできませんでした")
        else:
            held.append(old)
    if pend and pd.Timestamp(pend["b"]) < last_date:
        if not _grade(history, panel, pend, replay):
            held.append(pend)
            print(f"  [警告] {pend['d']}の株価がそろわないため、答え合わせを次の更新に持ち越します")
        history.pop("pending")
    if held:
        history["held"] = held
    if today_pred:  # 暫定予報は答え合わせ対象にしない
        history["pending"] = today_pred
    return history


def _grade(history: dict, panel: pd.DataFrame, pend: dict, replay: dict | None) -> bool:
    """予報 pend を実績と照合して history に加える。基準日か対象日の株価がまだ無く照合できなければ、何もせず False。"""
    dates = set(panel.date.unique())
    if pd.Timestamp(pend["b"]) in dates and pd.Timestamp(pend.get("d", pend["b"])) in dates:
        base = pd.Timestamp(pend["b"])
        nxt = panel.loc[panel.date > base, "date"].min()  # 予報後の最初の取引日
        if str(nxt.date()) != pend.get("d", str(nxt.date())) and not pend.get("x"):
            # 予報の基準日が古く（前営業日の株価が未取得）、答え合わせが対象日とは別の日の結果と比べることになる
            pend = {**pend, "x": f"予報の基準日（{pend['b']}）が古く、対象日（{pend['d']}）とは別の日（{nxt.date()}）の結果と比べることになった"}
        rows = panel[panel.date == base].set_index("tk")
        cc_hit = gap_hit = n = gap_n = hc_n = hc_hit = ag_n = ag_hit = 0
        for tk, (pc, pg, *_) in pend["preds"].items():  # 3つ目は平均比（pRel。PDCA#16で追加）
            if tk not in rows.index:
                continue
            ac, ag = rows.at[tk, "y_cc"], rows.at[tk, "y_gap"]
            if pd.isna(ac) or pd.isna(ag) or ac == 0:
                continue
            n += 1
            cc_hit += int((pc >= 50) == (ac > 0))
            if (pc >= 50) == (pg >= 50):  # 寄付きと同じ向きの予報（画面で終値を予報する対象）
                ag_n += 1
                ag_hit += int((pc >= 50) == (ac > 0))
            if ag != 0:  # 寄付きが前日終値と同値の銘柄は寄付きの答え合わせ対象外
                gap_n += 1
                gap_hit += int((pg >= 50) == (ag > 0))
            if pc >= HIGH_CONF * 100 or pc <= (1 - HIGH_CONF) * 100:
                hc_n += 1
                hc_hit += int((pc >= 50) == (ac > 0))
        if n:
            mret = float(rows["y_cc"].dropna().mean())
            rec = {
                "d": str(nxt.date()), "n": n, "cc": cc_hit, "gap": gap_hit, "gn": gap_n, "hcN": hc_n, "hc": hc_hit, "agN": ag_n, "ag": ag_hit,
                "mp": pend.get("mkt"), "mUp": mret > 0, "m": pend.get("model", "v1"), "at": pend.get("at"),
                **({"x": pend["x"]} if pend.get("x") else {}),  # 不具合が判明した予報（集計から除外）
            }
            if replay:
                rec["rp"] = replay
            rl = _rel_day(pend["preds"], rows)
            if rl:
                rec["rl"] = rl
            ev = {"n": 0, "cc0": 0, "cc": 0, "gn": 0, "gap0": 0, "gap": 0}  # 0が付くのは開示を反映する前の確率での的中
            for tk, v in (pend.get("ev") or {}).items():
                if tk not in rows.index or tk not in pend["preds"]:
                    continue
                for y, k, kn, j in (("y_cc", "cc", "n", 0), ("y_gap", "gap", "gn", 1)):
                    a = rows.at[tk, y]
                    if pd.notna(a) and a != 0:
                        ev[kn] += 1
                        ev[k + "0"] += int((v["p"][j] >= 50) == (a > 0))
                        ev[k] += int((pend["preds"][tk][j] >= 50) == (a > 0))
            if ev["n"]:
                rec["ev"] = ev
            fl = _day_flags(pend, rec, replay)
            if fl:
                rec["fl"] = fl
            history.setdefault("days", []).append(rec)
            if "paper" in pend:  # AIの仮想運用: 寄付きで買い大引けで売った損益（寄付き→大引け）
                pr = []
                for tk in pend["paper"]:
                    if tk in rows.index and pd.notna(rows.at[tk, "y_cc"]) and pd.notna(rows.at[tk, "y_gap"]):
                        pr.append([tk, round(((1 + rows.at[tk, "y_cc"]) / (1 + rows.at[tk, "y_gap"]) - 1) * 100, 2)])
                history.setdefault("paper", []).append({
                    "d": str(nxt.date()), "at": pend.get("at"), "picks": pr,
                    "ret": round(float(np.mean([x[1] for x in pr])), 3) if pr else 0.0,
                    **({"late": True} if (pend.get("at") or "") >= "09:00" else {}),
                    **({"x": pend["x"]} if pend.get("x") else {})})
                history["paper"] = history["paper"][-500:]
                history["paper"].sort(key=lambda x: x["d"])
            history["days"] = sorted(history["days"], key=lambda x: x["d"])[-250:]  # 持ち越した日も日付順に並べる
            return True
    return False


def _health(days: list[dict], val_acc: float) -> dict:
    """運用実績が検証時の的中率から統計的に有意に落ちていないかの判定（PDCAのCheck）。
    同じ日の銘柄は地合いで一緒に動き独立ではないため、標本は「日」単位で数える。"""
    if len(days) < 10:
        return {"status": "collecting", "note": f"実績{len(days)}日。10営業日たまると判定します"}
    acc = np.array([d["cc"] / d["n"] * 100 for d in days[-60:]])
    mean, se = float(acc.mean()), float(acc.std(ddof=1) / np.sqrt(len(acc)))
    if mean < val_acc - 2 * se:
        status, note = "degraded", "検証時より明確に低下。相場の性質が変わった可能性があり、モデルの見直し対象"
    elif mean < val_acc - se:
        status, note = "watch", "検証時をやや下回る（誤差の範囲）。経過観察"
    else:
        status, note = "ok", "検証時と同等以上"
    return {"status": status, "note": note, "recentAccuracy": round(mean, 1), "days": len(acc),
            "validationAccuracy": val_acc, "margin": round(2 * se, 1)}


def _day_row(d: dict) -> dict:
    """画面の「日々の答え合わせ」1行分。"""
    return {"d": d["d"], "at": d.get("at"), "m": d.get("m", "v1"),
            "cc": round(d["cc"] / d["n"] * 100), "gap": round(d["gap"] / max(1, d.get("gn", d["n"])) * 100),
            "ag": round(d["ag"] / d["agN"] * 100) if d.get("agN") else None,
            "mkt": None if d.get("mp") is None else (d["mp"] >= 50) == d["mUp"],
            "rp": d.get("rp"), "fl": d.get("fl", []), "x": bool(d.get("x")),
            "rl": (round(d["rl"].get("rel", d["rl"]["v2"]) / d["rl"]["n"] * 100) if d.get("rl") and d["rl"]["n"] else None)}


def _live_stats(history: dict, val_acc: float | None = None) -> dict | None:
    all_days = history.get("days") or []
    # 原因が判明し修正済みの不具合があった日（"x"に理由）は、記録は残したまま集計から外し、画面で明示する
    days = [d for d in all_days if not d.get("x")]
    excluded = []  # 原因ごとにまとめる
    for reason in dict.fromkeys(d["x"] for d in all_days if d.get("x")):
        bad = [d for d in all_days if d.get("x") == reason]
        excluded.append({"days": len(bad), "from": bad[0]["d"], "to": bad[-1]["d"], "reason": reason,
                         "ccAccuracy": round(sum(d["cc"] for d in bad) / sum(d["n"] for d in bad) * 100, 1)})
    excluded = excluded or None
    if not days:
        return {"days": 0, "n": 0, "excluded": excluded} if excluded else None
    n = sum(d["n"] for d in days)
    hc_n = sum(d["hcN"] for d in days)
    ag_n = sum(d.get("agN", 0) for d in days)
    mk = [d for d in days if d.get("mp") is not None]
    # 確定データでの再現（本番のデータの問題を除いた、モデル本来の成績）。集計外の日も含める
    rps = [d for d in all_days if d.get("rp") and d["rp"].get("cc") is not None]
    replay = {"days": len(rps), "cc": round(float(np.mean([d["rp"]["cc"] for d in rps])), 1),
              "gap": round(float(np.mean([d["rp"]["gap"] for d in rps])), 1),
              "market": round(sum((d["rp"]["mp"] >= 50) == d["mUp"] for d in rps if d["rp"].get("mp") is not None)
                              / max(1, sum(d["rp"].get("mp") is not None for d in rps)) * 100)} if rps else None
    evs = [d["ev"] for d in days if d.get("ev")]
    events = None
    if evs:  # 開示のあった銘柄だけの的中（反映前→反映後）
        t = {k: sum(e[k] for e in evs) for k in evs[0]}
        events = {"days": len(evs), "n": t["n"], "cc0": round(t["cc0"] / t["n"] * 100, 1), "cc": round(t["cc"] / t["n"] * 100, 1),
                  "gap0": round(t["gap0"] / max(1, t["gn"]) * 100, 1), "gap": round(t["gap"] / max(1, t["gn"]) * 100, 1)}
    rls = [d["rl"] for d in days if d.get("rl")]
    relative = None
    if rls:
        nr = sum(r["n"] for r in rls)  # （変数名 n は上の終値の集計で使っているので別名にする）
        relative = {"days": len(rls), "v2": round(sum(r["v2"] for r in rls) / nr * 100, 1),
                    "icV2": round(float(np.mean([r["icV2"] for r in rls])), 3)}
        rr = [r for r in rls if "rel" in r]
        if rr:
            relative.update({"relDays": len(rr), "rel": round(sum(r["rel"] for r in rr) / sum(r["n"] for r in rr) * 100, 1),
                             "icRel": round(float(np.mean([r["icRel"] for r in rr])), 3)})
    return {
        "events": events,
        "relative": relative,
        "replay": replay,
        "excluded": excluded,
        "health": _health(days, val_acc) if val_acc is not None else None,
        "days": len(days), "since": days[0]["d"], "n": n,
        "ccAccuracy": round(sum(d["cc"] for d in days) / n * 100, 1),
        "gapAccuracy": round(sum(d["gap"] for d in days) / max(1, sum(d.get("gn", d["n"]) for d in days)) * 100, 1),
        "highConfN": hc_n,
        "agreeAccuracy": round(sum(d.get("ag", 0) for d in days) / ag_n * 100, 1) if ag_n else None,
        "highConfAccuracy": round(sum(d["hc"] for d in days) / hc_n * 100, 1) if hc_n else None,
        "marketN": len(mk),
        "recent": [_day_row(d) for d in all_days[-10:]][::-1],  # 日々の答え合わせ（新しい順）
        "marketAccuracy": round(sum((d["mp"] >= 50) == d["mUp"] for d in mk) / len(mk) * 100, 1) if mk else None,
    }


def is_final_for_today(fc: dict | None, now: datetime | None = None) -> bool:
    """今日の取引日向けの確定予報がすでにあるか（あればライト更新で作り直さない）。"""
    now = now or datetime.now(JST)
    return bool(fc) and not fc.get("provisional") and fc.get("targetDate") == str(_target_date(now).date())


def download(tickers: list[str], period: str = "5y") -> pd.DataFrame:
    """予報に使う全データを1回の一括リクエストで取得する。"""
    extra = [MKT, N225, N225_ETF, SPX, SOX, FX, NKD] + list(US_EXTRA.values()) + list(US_SECTORS.values())
    extra += list(US_SECTORS2.values()) + [FX_ETF] + (list(GLOBAL.values()) if RESEARCH else [])
    extra += [ADR[t] for t in tickers if t in ADR]
    return yf.download(list(dict.fromkeys(tickers + extra)), period=period, interval="1d",
                       auto_adjust=True, group_by="column", threads=True, progress=False)


def _prev_trading_day(target: pd.Timestamp) -> pd.Timestamp:
    d = target - pd.Timedelta(days=1)
    while _is_closed(d.date()):
        d -= pd.Timedelta(days=1)
    return d


PATCH_DAYS = 4  # 日足の欠けを確かめる直近の営業日数


def patch_missing_day(px: pd.DataFrame, tickers: list[str], target: pd.Timestamp) -> tuple[pd.DataFrame, int]:
    """朝の時点でYahooの日足に直近の東京の株価がまだ載っていない日がある（2026-11-26・27、12-04に発生。
    1306.Tの分が無いと取引日ごと抜け、その日の東京の値動きを無視した予報になり、答え合わせの日もずれた）。
    日足が欠けていたら、1時間足からその日の始値・高値・安値・終値・出来高を作って補う。補った銘柄数を返す。
    前営業日だけでなく直近 PATCH_DAYS 営業日を見る（2026-12-23の朝は2営業日前の12/21が欠けていて、12/22の答え合わせが0件になった）。"""
    days, d = [], target
    for _ in range(PATCH_DAYS):
        d = _prev_trading_day(d)
        days.append(d)
    jp = [t for t in dict.fromkeys(tickers + [MKT, N225, N225_ETF]) if t in px["Close"].columns]
    have = px["Close"].reindex(days)[jp].notna()
    need = [d for d in days if not (have.at[d, MKT] and have.loc[d].mean() >= 0.5)]
    if not need:
        return px, 0
    try:
        h = yf.download(jp, period="10d", interval="60m", auto_adjust=True, group_by="column", progress=False, threads=True)
        h.index = h.index.tz_convert("Asia/Tokyo")
    except Exception as e:
        print(f"  [警告] 直近の1時間足を取得できず: {e}")
        return px, 0
    total = 0
    for prev in sorted(need):
        day = h[h.index.tz_localize(None).normalize() == prev]
        if day.empty:
            continue
        agg = {"Open": day["Open"].bfill().iloc[0], "High": day["High"].max(), "Low": day["Low"].min(),
               "Close": day["Close"].ffill().iloc[-1], "Volume": day["Volume"].sum(min_count=1)}
        if prev not in px.index:
            px = px.reindex(px.index.append(pd.DatetimeIndex([prev])).sort_values())
        n = 0
        for t in jp:
            if have.at[prev, t] or pd.isna(agg["Close"].get(t)):
                continue
            for k, v in agg.items():
                if (k, t) in px.columns:
                    px.loc[prev, (k, t)] = float(v[t])
            n += 1
        print(f"  {prev.date()}の日足が欠けていたため、1時間足から{n}銘柄を補完")
        total += n
    return px, total


def fix_futures_close(px: pd.DataFrame, target: pd.Timestamp) -> tuple[pd.DataFrame, list[str]]:
    """先物の「前日の終値」を、対象日より前で最後の清算値（清算時刻ごろの1時間足の終値）にそろえる。
    Yahooの最新の日足の終値は、清算（米中部15:00）の後も取引が続く16:00まで（日本時間 冬6〜7時）と、夕方17:00の再開後
    （冬8:00〜）は「いまの価格」になる。学習データの日足の終値はおおむね清算値なので、本番でも清算値を使う。
    - 寄付き後の実行で東京時間の値動きが混ざる（2026-11-18〜20。11/19は-0.29%を+0.75%と読んだ）
    - 6時台の実行で清算後の取引の価格になる（12/9・12/11・12/15に0.3〜0.4ptずれた）
    - 月曜・祝日明けは日曜夕方からの取引の価格になり、前営業日の清算値にたどり着けなかった（12/14に約1ptずれた）
    いずれも、1時間足から清算値を取り直し、その後〜対象日前日の日足は使わない（欠損にする）ことで防ぐ。
    - 米国の短縮取引の日（感謝祭の翌日・12/24など）は昼で終わり清算時刻の足が無いので、その日の最後の足を使う
      （2026-12-28の予報は12/24を飛ばして12/23の値を使い、+1.32%を+1.68%と読んだ。PDCA#22）"""
    syms = [s for s in FUT_SETTLE if s in px["Close"].columns]
    try:
        h = yf.download(syms, period="10d", interval="1h", auto_adjust=True, group_by="column", progress=False)["Close"]
        h.index = h.index.tz_convert("America/Chicago")
    except Exception as e:  # 取得できなければ日足のまま（予報は出す）
        print(f"  [警告] 先物の1時間足を取得できず: {e}")
        return px, []
    fixed = []
    for s in syms:
        if s not in h.columns:
            continue
        bars = h[s].dropna()
        # 米中部の日付ごとに1本: 清算時刻ごろの足。夕方17時の再開後の足は翌日の取引なので含めない
        bars = bars[(bars.index.hour < 17) & (bars.index.hour <= FUT_SETTLE[s]) & (bars.index.dayofweek < 5)]
        settle = bars.groupby(bars.index.tz_localize(None).normalize()).last()
        settle = settle[settle.index < target]
        if settle.empty:
            continue
        d, v = settle.index[-1], float(settle.iloc[-1])  # 対象日より前で最後の清算値
        col = px["Close"][s]
        later = col.index[(col.index > d) & (col.index < target) & col.notna()]
        if len(later):  # 清算後〜対象日前日の日足（日曜夕方の取引・進行中の取引）は使わない
            px.loc[later, ("Close", s)] = np.nan
        if d not in px.index:
            px = px.reindex(px.index.append(pd.DatetimeIndex([d])).sort_values())
        old = px.loc[d, ("Close", s)]
        if len(later) or pd.isna(old) or abs(old / v - 1) > 0.0005:
            px.loc[d, ("Close", s)] = v
            fixed.append(s)
    return px, fixed


def nkd_hourly(period: str = "730d") -> pd.Series | None:
    """日経先物の1時間足（米中部時間、Yahooで取れる約2年分）。取れなければ None（予報は清算値のまま出す）。"""
    try:
        h = yf.download(NKD, period=period, interval="1h", auto_adjust=True, progress=False)["Close"].squeeze().dropna()
        h.index = h.index.tz_convert("America/Chicago").tz_localize(None)
        return h if len(h) > 100 else None
    except Exception as e:
        print(f"  [警告] 日経先物の1時間足を取得できず、清算値のまま使います: {e}")
        return None


def nkd_after_close(px: pd.DataFrame, h: pd.Series | None, target: pd.Timestamp) -> tuple[pd.DataFrame, dict | None]:
    """日経先物の各日の値を、清算（米中部15:00＝米国の引け）の値から、取引が休止する16:00直前の値に置き換える（PDCA#21、v5）。
    米国の引け後に出た発表（大統領の発言・決算など）への市場の反応が入る。言葉の向きを読まなくても、値段が向きを示す。
    検証（直近2年、先読みなし）: 引け後に0.5%以上動いた19日は寄付きの的中 69.7→75.7%、1%以上の6日は 59.3→75.9%、
    それ以外の518日は変わらない。1時間足のある約2年分の学習データも同じ値にそろえる（学習と本番で同じ定義）。
    冬時間に6時台（米中部15時台）で作ると、その時点までの値になる。返り値の2つ目は、予報に使う日の引け後の動き（画面の表示用）。"""
    if h is None or NKD not in px["Close"].columns:
        return px, None
    day, hr = h.index.normalize(), FUT_SETTLE[NKD]
    st = h[h.index.hour == hr].groupby(day[h.index.hour == hr]).last()
    af = h[h.index.hour == hr + 1].groupby(day[h.index.hour == hr + 1]).last()
    mv = (af / st.reindex(af.index) - 1).dropna()
    mv = mv[(mv.abs() < .08) & (mv.index < target)]  # 異常な値（1時間で8%以上）は使わない
    if mv.empty:
        return px, None
    px = px.copy()
    common = mv.index.intersection(px.index)
    px.loc[common, ("Close", NKD)] = af[common].to_numpy()
    last = px["Close"][NKD].dropna()
    last = last.index[last.index < target]
    d = last[-1] if len(last) else None
    info = {"d": str(d.date()), "pct": _pct(mv[d])} if d is not None and d in mv.index else None
    return px, info


def build_overnight_forecast(universe: list[tuple[str, str]], now: datetime | None = None,
                             earnings: dict[str, str] | None = None) -> dict | None:
    if yf is None:
        print("  [警告] yfinance/scikit-learn未導入のため翌日予報をスキップ")
        return None
    now = now or datetime.now(JST)
    names = dict(universe)
    tickers = list(names)
    target = _target_date(now)
    ev_base = _prev_trading_day(target)
    ev_result = tdnet.start_after_close(ev_base, target, tickers)  # 応答が遅いので、株価の取得・学習と並行して取り始める
    px = download(tickers)
    if px is None or px.empty:
        return None
    # 確定予報になるのは、対象日の6:25（米国の確定データ・先物の清算値が出そろう時刻）〜大引け前に作った予報だけ
    final_window = target.date() == now.date() and (6, 25) <= (now.hour, now.minute) < (15, 30)
    px, patched = patch_missing_day(px, tickers, target)
    # 先物を清算値にそろえるのは確定予報を作る時だけ。夜の暫定予報は、東京の引け後の動きを含む「いまの価格」のほうが新しい
    # （夜に清算値へそろえると、東京の取引より前の清算値と東京の終値を比べることになり、その日の東京の値動きが逆向きに出る）
    px, fixed = fix_futures_close(px, target) if final_window else (px, [])
    px, after = nkd_after_close(px, nkd_hourly(), target)
    panel, inputs = build_panel(px, tickers, target)
    world = inputs.pop("_world", {})
    inputs["nkdAfter"] = after  # 米国の引け後1時間の日経先物の動き（予報に反映済み）。None は1時間足が取れず清算値のまま
    if world:
        us = px["Close"][SPX].dropna()
        us = us.index[us.index < target]
        world["posts"] = truth.recent(_us_close_utc(us[-1])) if len(us) else None  # 説明用。予報の確率には使わない
    inputs["futuresFixed"] = fixed  # 点検用: 取引再開後の価格を清算値に置き換えた先物
    inputs["patchedDay"] = patched  # 点検用: 前営業日の日足を1時間足から補った銘柄数
    expected_base = _prev_trading_day(target)
    stale = panel.date.max() < expected_base  # 補っても前営業日の株価が無い → 予報の土台が古い
    if stale:
        inputs["staleBase"] = str(panel.date.max().date())
        print(f"  [警告] 前営業日（{expected_base.date()}）の株価が取得できず、{panel.date.max().date()}の終値を基準にしています（暫定扱い）")
    if inputs["nkdPct"] is None or inputs["spxPct"] is None:
        print("  [警告] 夜間の海外データが取得できないため翌日予報を出しません")
        return None

    validation = _validate(panel)
    latest = panel[panel.date == panel.date.max()]
    latest = latest[latest[OVERNIGHT + STOCK].notna().all(axis=1)]  # ADR等は無い銘柄があるので必須にしない
    probs = {}
    for y in ("y_cc", "y_gap"):
        d = _labeled(panel, y)
        m = _model().fit(d[FEATURES], d.label)
        probs[y] = m.predict_proba(latest[FEATURES])[:, 1]
    d = _labeled(panel, "y_rel")  # 銘柄の選び分け（その日の平均より上か）
    probs["y_rel"] = _model().fit(d[FEATURES_REL], d.label).predict_proba(latest[FEATURES_REL])[:, 1]
    mkt_p = round(float(np.mean(probs["y_cc"])) * 100, 1)
    # 前営業日の引け後に適時開示（決算・自社株買いなど）があった銘柄は、その反応を見込んで確率を出し直す
    events = ev_result() if panel.date.max() == ev_base else tdnet.after_close(panel.date.max(), target, tickers)
    raw, probs = probs, tdnet.adjust(latest, probs, events)
    ev_model = tdnet.load_model() or {}
    inputs["events"] = None if events is None else len(events)  # 点検用: 開示のあった銘柄数（None は取得失敗）

    stocks = []
    base_s, target_s = str(panel.date.max().date()), str(target.date())
    ev_pend, over = {}, set()
    for (_, row), pc, pg, pr, pc0, pg0 in zip(latest.iterrows(), probs["y_cc"], probs["y_gap"], probs["y_rel"], raw["y_cc"], raw["y_gap"]):
        e = (earnings or {}).get(row.tk)
        ev = (events or {}).get(row.tk)
        if ev:
            ev_pend[row.tk] = {"c": ev["c"], "p": [round(pc0 * 100), round(pg0 * 100)]}
        if e and base_s <= e <= target_s:
            over.add(row.tk)  # 決算発表をまたぐ銘柄（仮想運用では従来どおり買わない）
        stocks.append({
            "ticker": row.tk, "name": names.get(row.tk, row.tk), "close": _round(row.close, 1),
            "pUp": round(pc * 100), "pGapUp": round(pg * 100),
            "pRel": round(pr * 100),  # その日の市場平均（全銘柄の平均）より上がる確率
            "expGapPct": _pct(row.pred_gap),
            "hitRate": _band_hit(validation["y_cc"]["bands"], pc),
            "gapHitRate": _band_hit(validation["y_gap"]["bands"], pg),
            # 決算発表をまたぐ日は値動きが決算内容で決まり、海外要因の予報は当てにならない。
            # 前日の引け後に決算が出た銘柄は、開示とADRの反応を反映した予報が普段並みに当たる（終値62%、PDCA#19）ので参考外にしない
            "earnings": row.tk in over and not (ev and "kessan" in ev["c"] and ev_model),
            **({"ev": {"c": [tdnet.CATS[k][0] for k in ev["c"]], "t": ev["t"], "p0": round(pc0 * 100)}} if ev else {}),
            # 寄付きと終値の予報が逆向き＝終値は五分五分（検証で的中約50%）なので終値の予報は出さない
            "split": bool((pc >= .5) != (pg >= .5)),
        })
    stocks.sort(key=lambda s: -abs(s["pUp"] - 50))
    paper_today = [s["ticker"] for s in sorted(
        (s for s in stocks if s["pUp"] >= PAPER_MIN_P * 100 and s["pGapUp"] >= 50 and s["ticker"] not in over),
        key=lambda s: -s["pUp"])[:PAPER_TOP]]

    history = {}
    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH, encoding="utf-8") as f:
            history = json.load(f)
    base = str(panel.date.max().date())
    provisional = stale or not final_window
    pend = history.get("pending")
    replay = (_replay_pending(px, tickers, pend, panel)
              if pend and pend.get("preds") and pd.Timestamp(pend["b"]) < panel.date.max() else None)
    history = _update_history(history, panel, None if provisional else {
        "b": base, "d": str(target.date()), "mkt": mkt_p, "model": MODEL_VERSION, "at": now.strftime("%H:%M"),
        "in": {"nkd": inputs["nkdPct"], "est": inputs["n225Estimated"], "fixed": fixed, "miss": inputs["ridgeMissing"],
               "ev": events is not None, "af": after and after["pct"]},  # af: 引け後1時間の日経先物の動き%（v5。大きく動いた日の成績の点検用）
        "preds": {s["ticker"]: [s["pUp"], s["pGapUp"], s["pRel"]] for s in stocks},
        "ev": ev_pend,  # 開示のあった銘柄: 分類と、反映する前の確率（運用での効果の点検用）
        "paper": paper_today,
    }, replay)
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, separators=(",", ":"))

    return {
        "generatedAt": now.strftime("%Y-%m-%d %H:%M"),
        "baseDate": base,
        "targetDate": str(target.date()),
        # 米国の取引終了(JST 5〜6時)〜東京の大引け前に作った予報だけが「確定」。夜間の手動実行などは暫定。
        "provisional": provisional,
        "beforeOpen": not provisional and now.hour < 9,
        "inputs": inputs,
        "market": {"pUp": mkt_p},
        "stocks": stocks,
        "world": world,
        "events": {"n": inputs["events"], "validation": ev_model.get("validation"), "through": ev_model.get("through")},
        "validation": validation,
        "live": _live_stats(history, validation["y_cc"]["accuracy"]),
        "paper": {"today": paper_today, "backtest": validation.get("paper"), "live": _paper_live(history),
                  "rule": f"毎朝の予報で、終値が上がる確率{round(PAPER_MIN_P * 100)}%以上かつ寄付きも上がる向きの銘柄から上位{PAPER_TOP}銘柄を、"
                          "寄付きで買って大引けで売る（決算発表をまたぐ銘柄は除く）。同じ金額ずつ買う"},
        "basis": "夜間に確定した米S&P500・米半導体指数(SOX)・ドル円・CME日経先物（米国の引け後1時間の動きまで）・米国11業種・金利・原油・日本企業のADRなどの動きと、"
                 "銘柄ごとの過去の感応度（19指標を同時に推定するリッジ回帰）を機械学習（勾配ブースティング）で組み合わせた確率。"
                 "前日の引け後に決算や自社株買いなどの適時開示が出た銘柄は、過去の似た開示の翌日の反応とADRの動きで出し直す。的中率はすべて、その時点より前のデータだけで"
                 "学習した予測の答え合わせ（先読みなし）。寄付き後の値動きや数日先は予測力が確認できないため対象外。",
    }
