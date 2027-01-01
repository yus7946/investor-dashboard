"""引け後の適時開示（決算・業績修正・自社株買いなど）を予報に反映する（2026-12-19 PDCA#19、モデルv4）。

出どころ: TDnet WEB-API（非公式・登録不要・無料 https://webapi.yanoshin.jp/tdnet/）。朝の予報1回につきアクセスは1〜2回。
仕組み（係数は data/event_model.json。research/events.py が過去の開示と翌日の値動きから学習）:
  1. 見出しを21種類に分類し、種類ごとの「翌日の反応」の平均から点数を出す（寄付き・終値・値動きの大きさ）
  2. 分類に当てはまる開示のあった銘柄だけ、予報の確率とこの点数、ADR（米国で取引される同じ会社の株）の夜間の反応を合わせて確率を出し直す
取得に失敗した時は何もしない（従来の予報のまま出す）。
"""
import json
import os
import re
import threading
import time
import unicodedata
import urllib.request

import numpy as np
import pandas as pd

API = "https://webapi.yanoshin.jp/webapi/tdnet/list/{}.json?limit={}"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "event_model.json")
PDF_URL = re.compile(r"https://www\.release\.tdnet\.info/inbs/[\w.\-]+")
CUTOFF_HOUR = 6  # 対象日のこの時刻までの開示を使う（学習と同じ条件）

# 分類名: (画面の表示, 含む, 含まない)。見出しは全角半角をそろえてから当てはめる
CATS = {
    "kessan": ("決算短信", "決算短信", "訂正|開示遅延"),
    "up": ("上方修正", "上方修正", None),
    "down": ("下方修正", "下方修正", None),
    "rev": ("業績予想の修正", "業績予想.*修正|業績.*予想の修正", "上方|下方"),
    "buy": ("自社株買い", "自己株式.{0,12}取得.{0,30}(?:決定|決議|枠|設定|方針)|自己株式取得に係る事項|自己株式の取得及び",
            "状況|結果|終了|完了|訂正"),
    "tost": ("自社株買い（立会外）", "自己株式立会外|ToSTNeT", None),
    "cancel": ("自社株の消却", "自己株式.{0,6}消却", None),
    "divup": ("増配", "増配", None),
    "divdn": ("減配・無配", "減配|無配", None),
    "divrev": ("配当予想の修正", "配当予想の修正|配当予想修正", "増配|減配|無配"),
    "offer": ("増資・売出し", "新株式発行|公募|株式の?売出|株式売出", "自己株式の処分|ストック|譲渡制限"),
    "cb": ("転換社債", "転換社債|新株予約権付社債", None),
    "split": ("株式分割", "株式分割", None),
    "loss": ("特別損失・減損", "特別損失|減損", None),
    "gain": ("特別利益", "特別利益", None),
    "tob": ("TOB", "公開買付", None),
    "monthly": ("月次", "月次|月度", None),
    "press": ("報道へのコメント", "報道", None),
    "diff": ("予想と実績の差", "差異", None),
    "ma": ("提携・買収", "提携|買収|子会社化|株式.*取得.*子会社", None),
    "plan": ("中計・株主還元", "中期経営計画|経営計画|株主還元", None),
}


def normalize(title: str) -> str:
    return unicodedata.normalize("NFKC", title or "")


def categories(titles: pd.Series) -> pd.DataFrame:
    """見出し（正規化済み）→ 21種類の当てはまり（0/1）。"""
    has = lambda p: titles.str.contains(p, regex=True)
    return pd.DataFrame({k: has(inc) & ~has(exc) if exc else has(inc) for k, (_, inc, exc) in CATS.items()}).astype(float)


# 取得先は応答が始まるまで20〜60秒以上かかる日が多い（2026-12-23〜30は40秒の制限で6日中5日失敗。PDCA#22）
TIMEOUT, MAX_WAIT = 150, 480


def fetch(cond: str, limit: int = 5000, tries: int = 3) -> pd.DataFrame:
    """適時開示の一覧。cond は「YYYYMMDD-YYYYMMDD」または証券コード。失敗したら例外。"""
    for k in range(tries):
        try:
            req = urllib.request.Request(API.format(cond, limit), headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                items = [x["Tdnet"] for x in json.load(r)["items"]]
            break
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(3)
    df = pd.DataFrame([{"tk": f"{str(x['company_code'])[:4]}.T", "at": x["pubdate"], "title": normalize(x["title"]),
                        "url": (x.get("document_url") or "").split("rd.php?")[-1]} for x in items], columns=["tk", "at", "title", "url"])
    df["at"] = pd.to_datetime(df["at"])
    return df.drop_duplicates(["tk", "at", "title"])


def start_after_close(base: pd.Timestamp, target: pd.Timestamp, tickers: list[str]):
    """after_close を裏で始めておき、結果を受け取る関数を返す（応答の遅い間に予報の計算を進め、予報を遅らせない）。
    受け取り側は開始から最長 MAX_WAIT 秒まで待ち、それでも終わらなければ None（開示の反映なし）。"""
    box, t0 = {}, time.time()
    th = threading.Thread(target=lambda: box.update(r=after_close(base, target, tickers)), daemon=True)
    th.start()

    def result() -> dict | None:
        th.join(max(0.0, MAX_WAIT - (time.time() - t0)))
        if th.is_alive():
            print(f"  [警告] 適時開示の応答が{MAX_WAIT}秒以内に終わらず、開示の反映なしで予報します")
        return box.get("r")
    return result


def after_close(base: pd.Timestamp, target: pd.Timestamp, tickers: list[str]) -> dict | None:
    """前営業日 base の大引け後〜対象日 target の朝6時に出た開示（見出しは画面に埋め込むため記号を除く）。{銘柄: {"c": [分類], "t": [見出し…]}}。取得できなければ None。"""
    try:
        df = fetch(f"{base:%Y%m%d}-{target:%Y%m%d}")
        if df.empty:  # 平日に1件も無いことはない。取得元の不調とみなす
            raise ValueError("開示が0件")
        df = df[(df["at"] >= base + pd.Timedelta(hours=15, minutes=30)) & (df["at"] < target + pd.Timedelta(hours=CUTOFF_HOUR))]
        df = df[df.tk.isin(tickers)].sort_values("at")
        out = {}
        for tk, g in df.groupby("tk"):
            hit = categories(pd.Series([" ／ ".join(g.title)])).iloc[0]
            if not hit.any():  # 分類に当てはまらない開示（子会社の配当・人事など）は的中が変わらなかったので使わない（+0.02±0.31pt）
                continue
            out[tk] = {"c": [k for k in CATS if hit[k] > 0],
                       "t": [{"t": re.sub(r"[<>&\"']", " ", r.title)[:80], "at": r.at_.strftime("%m/%d %H:%M"), **({"u": r.url} if PDF_URL.fullmatch(r.url) else {})}
                             for r in g.rename(columns={"at": "at_"}).head(4).itertuples()]}
        return out
    except Exception as e:
        print(f"  [警告] 適時開示を取得できず、開示の反映なしで予報します: {e}")
        return None


def load_model() -> dict | None:
    try:
        with open(MODEL_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def stage2_inputs(p, ev_g, ev_c, ev_abs, adr_imp, pred_ridge, vol20) -> np.ndarray:
    """2段目（ロジスティック回帰）の材料。学習（research/events.py）と本番で同じ関数を使う。"""
    p = np.clip(np.asarray(p, float), .01, .99)
    L = np.log(p / (1 - p))
    z = np.maximum(np.nan_to_num(np.asarray(vol20, float), nan=.02), .005)  # ふだんの値動きの大きさ
    a, r = np.asarray(adr_imp, float) / z, np.nan_to_num(np.asarray(pred_ridge, float) / z)
    dx = np.where(np.isfinite(a), np.clip(np.nan_to_num(a), -4, 4) - np.clip(r, -4, 4), 0.0)  # ADRだけが大きく動いた分＝開示への反応
    return np.column_stack([L, L * ev_abs, ev_g, ev_c, ev_abs, dx, dx * ev_abs])


def score(cats: list[list[str]], model: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """分類→翌日の反応の点数（寄付き・終値の向き、値動きの大きさ。ふだんの値動き＝1の単位）。"""
    X = np.array([[float(k in c) for k in model["cats"]] for c in cats])
    return tuple(X @ np.array(model["score"][k]["coef"]) + model["score"][k]["b"] for k in ("g", "c", "abs"))


def adjust(rows: pd.DataFrame, probs: dict, events: dict | None, model: dict | None = None) -> dict:
    """開示のあった銘柄だけ確率を出し直す。rows は tk・adr_imp・pred_ridge_adr・vol20 を持つ予報対象の行、probs は {y: 確率の配列}。"""
    model = model or load_model()
    if not events or not model:
        return probs
    tks = rows.tk.tolist()
    i = np.array([k for k, t in enumerate(tks) if t in events], int)
    if not len(i):
        return probs
    g, c, a = score([events[tks[k]]["c"] for k in i], model)
    out = {}
    for y, p in probs.items():
        q = np.array(p, float)
        if y in model["stage2"]:
            m = model["stage2"][y]
            Z = stage2_inputs(q[i], g, c, a, *(rows[k].to_numpy(float)[i] for k in ("adr_imp", "pred_ridge_adr", "vol20")))
            q[i] = 1 / (1 + np.exp(-(Z @ np.array(m["coef"]) + m["b"])))
        out[y] = q
    return out
