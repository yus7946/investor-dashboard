"""トランプ大統領のTruth Socialの投稿（画面の「世界の動き」用。予報の確率には使わない。PDCA#21）

検証（research/statements.py、2022年2月〜2026年12月の約3.8万件）: 米国の引け後〜予報の時刻・週末に出た投稿を
「関税」「中国」などの語で数えても、翌朝の寄付き・終値の予報の外れは説明できなかった（向きと外れの相関+0.04、偶然の幅±0.09）。
発言への市場の反応は、引け後1時間の日経先物（forecast/overnight.py の nkd_after_close）で予報に入っている。
ここでは「米国の引け後に何を言ったか」を見られるようにするだけ。

出どころ: trumpstruth.org のRSS（登録不要・無料。直近100件＝約10日分）。取れなければ None（画面に出さないだけ）。
"""
import html
import re
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

FEED = "https://www.trumpstruth.org/feed"
JST = timezone(timedelta(hours=9))
TAGS = {  # 画面に出す分類（英語の投稿から語で判定）
    "関税": r"tariff|duties|trade war|trade deal|reciprocal|import tax",
    "中国": r"\bchina\b|chinese|president xi|xi jinping",
    "日本": r"japan|japanese|takaichi|ishiba|nippon",
    "金利": r"federal reserve|\bthe fed\b|powell|interest rate|rate cut",
    "紛争": r"\biran\b|israel|russia|ukraine|putin|missile|military strike|\bwar\b|venezuela",
    "株価": r"stock market|\bdow\b|nasdaq|s&p|\bstocks\b",
}
NS = "{https://truthsocial.com/ns}originalUrl"


def recent(since_utc: datetime, now: datetime | None = None, max_items: int = 5) -> dict | None:
    """since_utc（米国の引け）以降の投稿の件数と、相場に関係しそうな語を含む投稿（新しい順に最大 max_items 件）。"""
    try:
        req = urllib.request.Request(FEED, headers={"User-Agent": "Mozilla/5.0 (compatible; kabu-compass)"})
        root = ET.fromstring(urllib.request.urlopen(req, timeout=20).read())
    except Exception as e:
        print(f"  [警告] 大統領の投稿（RSS）を取得できず: {e}")
        return None
    now = now or datetime.now(timezone.utc)
    n, tags, items = 0, {k: 0 for k in TAGS}, []
    for it in root.iter("item"):
        try:
            t = parsedate_to_datetime(it.findtext("pubDate"))
        except Exception:
            continue
        if not (since_utc <= t <= now):
            continue
        n += 1
        text = html.unescape(re.sub(r"<[^>]+>", " ", (it.findtext("title") or "") + " " + (it.findtext("description") or ""))).lower()
        hit = [k for k, w in TAGS.items() if re.search(w, text)]
        for k in hit:
            tags[k] += 1
        if hit:
            items.append((t, hit, it.findtext(NS) or it.findtext("link")))
    items.sort(key=lambda x: x[0], reverse=True)
    return {
        "since": since_utc.astimezone(JST).strftime("%m/%d %H:%M"), "n": n,
        "tags": {k: v for k, v in tags.items() if v},
        "items": [{"t": t.astimezone(JST).strftime("%m/%d %H:%M"), "tags": h, "url": u} for t, h, u in items[:max_items]],
    }
