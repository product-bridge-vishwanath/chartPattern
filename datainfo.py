"""Which prices a scan used, and how fresh they are. Pure functions on timestamps and price frames, no Streamlit (same as patterns.py).

Two moments matter and are kept apart: when the prices were DOWNLOADED (the saved file is reused all day) and when the scan RAN. A scan that runs at
15:00 on prices downloaded at 10:00 has never seen the afternoon. The analysis also only uses COMPLETED bars (NSE closes 15:30, with 15 minutes allowed
for the data to settle), so the latest bar in the data and the latest bar the analysis used can differ; both are shown.
All times are Indian time (IST), as everywhere in the app.
"""
import pandas as pd

from patterns import an_completed, an_resample

BAR_WORD = {"Daily": "the session of", "Weekly": "the week ending", "Monthly": "the month ending"}


def stamp(ts):
    return f"{ts:%a %d %b %Y, %H:%M} IST"


def short(ts):
    return f"{ts:%a %d %b, %H:%M} IST"


def ago(a, b):
    """'2 h 29 min' between two timestamps (b later than a)."""
    mins = max(int((b - a).total_seconds() // 60), 0)
    if mins < 60:
        return f"{mins} min"
    if mins < 48 * 60:
        return f"{mins // 60} h {mins % 60:02d} min"
    return f"{mins // 1440} days"


def _after_close(now):
    return (now.hour, now.minute) >= (15, 45)


def last_close(now):
    """The most recent moment (a weekday, 15:45 IST) at which a session's data was complete. Exchange holidays are not known, so on a holiday this
    can name a session that never happened; refreshing then simply finds nothing new."""
    t = now.normalize() + pd.Timedelta(hours=15, minutes=45)
    if now.weekday() >= 5 or now < t:
        t -= pd.Timedelta(days=1)
        while t.weekday() >= 5:
            t -= pd.Timedelta(days=1)
    return t


def stale_notes(fetched, now):
    """Warnings about prices downloaded before a session they should include had closed (list of plain sentences, empty when fine).
    Old prices are fine as long as no session has closed since: Friday's evening download is current until Monday's close."""
    if fetched is None:
        return []
    lc = last_close(now)
    if fetched < lc:
        return [f"These prices were downloaded {short(fetched)}, before the close of {lc:%a %d %b}, so that session is missing or only partly in them. "
                "Press Refresh price data and scan again to include it."]
    return []


def pre_scan(fetched, now):
    """What the next press of Run scan will do about prices. fetched = when today's saved prices were downloaded, or None if there are none.
    Returns dict(lines, warnings)."""
    if fetched is None:
        lines = ["**Next scan:** no saved prices for this list yet, so they are downloaded when you press Run scan (a few minutes for a big list)."]
        warn = []
    else:
        lines = [f"**Next scan** reuses saved prices downloaded {short(fetched)} ({ago(fetched, now)} ago). Refresh price data downloads them again."]
        warn = stale_notes(fetched, now)
    if now.weekday() < 5 and not _after_close(now) and (now.hour, now.minute) >= (9, 15):
        lines.append("The market is open: today's bar is still forming. The scan can see it; the Setup analysis uses completed bars only.")
    return dict(lines=lines, warnings=warn)


def scan_summary(px, tf, fetched, now, universe=None):
    """Facts about one finished scan. px = {symbol: daily frame}; fetched = when those prices were downloaded (None if unknown); now = when the scan ran."""
    as_of = min(now, fetched) if fetched is not None else now  # a bar open at download time stays incomplete, however late it is read
    last = {s: d.index[-1] for s, d in px.items() if len(d)}
    if not last:
        return None
    top = max(last, key=last.get)
    last_bar = pd.Timestamp(last[top]).normalize()
    d = px[top]
    d = d.tz_localize(None) if d.index.tz is not None else d
    daily_complete = an_completed(an_resample(d, "Daily"), as_of) == len(d)
    full = an_resample(d, tf)
    m = an_completed(full, as_of)
    return dict(scan_at=now, fetched=fetched, tf=tf, universe=universe, n_stocks=len(px), last_bar=last_bar, last_bar_complete=bool(daily_complete),
                tf_bar=None if m == 0 else pd.Timestamp(full.index[m - 1]).normalize(), tf_forming=bool(m < len(full)),
                n_behind=int(sum(pd.Timestamp(v).normalize() < last_bar - pd.Timedelta(days=4) for v in last.values())))


def describe(info):
    """The scan's data note as short markdown lines."""
    first = f"**Scan run** {stamp(info['scan_at'])}"
    if info.get("fetched") is not None:
        first += f" on prices **downloaded** {short(info['fetched'])} ({ago(info['fetched'], info['scan_at'])} before the scan)"
    lines = [first + "."]
    state = "complete" if info["last_bar_complete"] else "still forming, so the analysis leaves it out"
    second = f"Latest price bar in the data: {info['last_bar']:%a %d %b %Y} ({state})."
    if info.get("tf_bar") is not None:
        second += f" {info['tf']} analysis uses completed bars up to {BAR_WORD.get(info['tf'], 'the bar of')} {info['tf_bar']:%d %b %Y}."
    lines.append(second)
    if info.get("tf_forming"):
        lines.append(f"A {info['tf'].lower()} bar is still forming: the scan table can include a pattern on it, but its Setup score waits for the bar to close.")
    if info.get("n_behind"):
        lines.append(f"{info['n_behind']} stock(s) have no price bar in the last few days (possibly halted or delisted).")
    return lines


def _fmt(x):
    """'2026-11-30 12:45' -> '30 Nov 2026, 12:45'; a date only ('2026-11-29') -> '29 Nov 2026'."""
    t = pd.Timestamp(x)
    return f"{t:%d %b %Y}" if len(str(x)) <= 10 else f"{t:%d %b %Y, %H:%M}"


def provenance(item):
    """One sentence for a watchlist item: when it was added and which data its plan was drawn from. Older items without the new fields still work."""
    s = f"Added {_fmt(item.get('added_at') or item['saved'])}" + (" IST" if item.get("added_at") else "")
    s += f" · plan drawn from {item['tf'].lower()} bars up to {_fmt(item['asof'])}"
    if item.get("data_fetched"):
        s += f" · prices downloaded {_fmt(item['data_fetched'])} IST"
    if item.get("scan_at"):
        s += f" · scan run {_fmt(item['scan_at'])} IST"
    return s


def trade_provenance(t):
    """The same for a journal trade: where its plan came from."""
    if not t.get("plan_asof"):
        return None
    s = f"Plan from {t['tf'].lower()} bars up to {_fmt(t['plan_asof'])}"
    if t.get("watched_at"):
        s += f" · added to the watchlist {_fmt(t['watched_at'])}" + (" IST" if len(str(t["watched_at"])) > 10 else "")
    if t.get("plan_fetched"):
        s += f" · prices downloaded {_fmt(t['plan_fetched'])} IST"
    if t.get("logged_at"):
        s += f" · logged here {_fmt(t['logged_at'])} IST"
    return s