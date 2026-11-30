"""Watchlist and trade-journal logic. Pure functions on plain dicts and price frames, no Streamlit (same as patterns.py and fundamentals.py).

A watchlist item is a frozen copy of a plan from Auto analyze, so later prices cannot rewrite it. watch_status() then walks the bars that have closed
since, with the same rules the report uses (a CLOSE above the trigger, a close below the cancel level cancels, 'highest buy price', the signal's
validity window), and says where the setup stands. A journal trade is what you actually bought; open ones are followed with the exit rules (exits.py).

Everything is judged on completed bars only, after the close: nothing here can warn you about an intraday move.
Prices come from Yahoo adjusted for splits / bonuses / dividends (auto_adjust). When a corporate action happens after a plan was saved, the saved
levels are put on the new basis by comparing the close on the saved date then and now (adj_factor).
"""
import math

import numpy as np
import pandas as pd

import exits
from patterns import AN_BANDS, AN_MIN_SCORE, an_completed, an_resample
from store import new_id

PLAN_KEYS = ("trigger", "slope", "max_buy", "stop", "cancel", "cancel_what", "target", "rr", "risk_pct", "hold", "unit", "valid", "state",
             "entry", "trigger_what", "stop_why", "target_why", "atr", "vol_needed")
PRICE_KEYS = ("trigger", "slope", "max_buy", "stop", "cancel", "target", "entry", "atr", "vol_needed_px")
ALERT = {"buy", "ran_past", "slipped", "cancelled", "expired", "stopped", "target", "late"}  # watchlist statuses that make the banner
DEVIATIONS_OK = "Followed the plan"


def _d(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else str(pd.Timestamp(x).date())


def _f(x):
    return None if x is None else float(x)


def money(x):
    return f"Rs {x:,.2f}"


# ---------------------------------------------------------------- prices
def fetch_daily(symbols, period="3y"):
    """Daily OHLCV for NSE symbols from Yahoo, adjusted, as {symbol: frame}. Raises when nothing at all came back, so a failure is not cached."""
    import yfinance as yf
    symbols = list(symbols)
    raw = yf.download([s + ".NS" for s in symbols], period=period, interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo returned no prices")
    if not isinstance(raw.columns, pd.MultiIndex):
        raw = pd.concat({symbols[0] + ".NS": raw}, axis=1)
    out = {}
    for s in symbols:
        try:
            d = raw[s + ".NS"].dropna(subset=["Close"])[["Open", "High", "Low", "Close", "Volume"]]
        except KeyError:
            continue
        if d.index.tz is not None:
            d.index = d.index.tz_localize(None)
        if len(d) > 60:
            out[s] = d
    if not out:
        raise RuntimeError("Yahoo returned no usable prices for " + ", ".join(symbols))
    return out


def prepare(daily, tf, as_of):
    """The completed bars of the plan's timeframe. as_of is the earlier of 'now' and when the prices were downloaded (a bar still open at that
    moment holds only part of its session, however late it is read)."""
    full = an_resample(daily, tf)
    return full.iloc[:an_completed(full, as_of)]


def adj_factor(full, ref_date, ref_close):
    """How much Yahoo's adjusted price of the saved date has moved since it was saved (a split or bonus makes it < 1). 1.0 when it cannot be told."""
    if not ref_close or ref_close <= 0 or not len(full):
        return 1.0
    i = full.index.searchsorted(pd.Timestamp(ref_date), side="right") - 1
    if i < 0:
        return 1.0
    f = float(full.Close.iloc[i]) / float(ref_close)
    return f if math.isfinite(f) and 0.05 < f < 20 else 1.0


def scaled(plan, f):
    p = dict(plan)
    for k in ("trigger", "slope", "max_buy", "stop", "cancel", "target", "entry", "atr"):
        if p.get(k) is not None:
            p[k] = p[k] * f
    if p.get("t1"):
        p["t1"] = [p["t1"][0] * f, p["t1"][1]]
    return p


# ---------------------------------------------------------------- watchlist
def snapshot(sym, name, res, note="", now=None, scan=None):
    """A frozen watchlist item from Auto analyze's result. Needs res['plan'] (a plan exists).
    now = Indian time of adding it; scan = the scan_summary() dict of the scan it came from (when the scan ran, when its prices were downloaded)."""
    q = res["plan"]
    if any(q.get(k) is None for k in ("slope", "valid", "ref_date")):  # an analysis made by an older patterns.py, kept in the session since
        raise ValueError("This analysis was made before the app was updated and lacks fields the watchlist needs. Run the scan again, then add it.")
    plan = {k: q.get(k) for k in PLAN_KEYS}
    plan["t1"] = [float(q["t1"][0]), q["t1"][1]] if q.get("t1") else None
    plan["ref_date"], plan["breakout_date"] = _d(q.get("ref_date")), _d(q.get("breakout_date"))
    for k in PRICE_KEYS:
        if plan.get(k) is not None:
            plan[k] = float(plan[k])
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now()
    scan = scan or {}
    stamp = lambda t: None if t is None else f"{pd.Timestamp(t):%Y-%m-%d %H:%M}"
    return dict(id=new_id(), symbol=sym, name=name, tf=res["tf"], pattern=res["pattern"], saved=str(now.date()), added_at=stamp(now),
                scan_at=stamp(scan.get("scan_at")), data_fetched=stamp(scan.get("fetched")),
                asof=_d(res["asof"]), ref_close=float(q["close"]), score=res["score"], verdict=res["verdict"], plan=plan, status="active", note=note)


def watch_status(item, full):
    """Where a watchlist item stands on the bars that have closed (full = completed bars of the item's timeframe).
    Returns dict(status, tone, headline, lines, alert, ...). status: waiting, buy, ran_past, slipped, cancelled, expired, stopped, target, late, nodata."""
    p = item["plan"]
    gone = [k for k in ("slope", "valid", "ref_date", "hold", "trigger", "max_buy", "stop", "cancel", "target") if p.get(k) is None]
    if gone:  # saved from an analysis made before the update: it cannot be followed, and guessing the missing values would be misleading
        return dict(status="outdated", tone="no", alert=False, headline="Saved before the tracking update: cannot be checked",
                    lines=["This item is missing " + ", ".join(gone) + ". Remove it, run the scan again, and add it afresh."])
    n = len(full)
    pos = full.index.searchsorted(pd.Timestamp(item["asof"]), side="right") - 1 if n else -1
    if pos < 0:
        return dict(status="nodata", tone="no", alert=False, headline="No price data for this stock", lines=["Yahoo returned no prices for it."])
    sc = adj_factor(full, item["asof"], item["ref_close"])
    q = scaled(p, sc)
    c, h, l, v = (full[x].to_numpy(dtype=float) for x in ("Close", "High", "Low", "Volume"))
    last, unit = n - 1, p["unit"]
    lvl = lambda j: q["trigger"] + q["slope"] * (j - pos)  # the trigger can be a sloping line
    rp = full.index.searchsorted(pd.Timestamp(p["ref_date"]), side="right") - 1
    end_valid = rp + p["valid"]
    day = lambda j: f"{full.index[j]:%d %b %Y}"
    lines, state, b, cancel_bar = [], p["state"], None, None
    if sc != 1.0 and abs(sc - 1) > .005:
        lines.append(f"Prices were adjusted for a corporate action since this was saved; the levels were rescaled by {sc:.3f}.")
    if state == "triggered":
        b = full.index.searchsorted(pd.Timestamp(p["breakout_date"]), side="right") - 1 if p.get("breakout_date") else pos
    elif state == "waiting":
        for j in range(pos + 1, min(last, end_valid) + 1):
            if c[j] > lvl(j):
                state, b = "triggered", j
                break
            if c[j] < q["cancel"]:
                state, cancel_bar = "cancelled", j
                break
    base = dict(last_date=full.index[last], scale=sc, close=float(c[last]))
    if state == "cancelled":
        return dict(base, status="cancelled", tone="no", alert=True, headline="Setup cancelled",
                    lines=[f"A close at {money(c[cancel_bar])} on {day(cancel_bar)} fell below {money(q['cancel'])} (under {p['cancel_what']}) before any breakout. "
                           "The idea is off."] + lines)
    if state == "waiting":
        if last >= end_valid:
            return dict(base, status="expired", tone="no", alert=True, headline="Signal expired",
                        lines=[f"No {unit} closed above the trigger within {p['valid']} {unit}s, so the setup is over."] + lines)
        nxt = lvl(last + 1)
        return dict(base, status="waiting", tone="info", alert=False, headline=f"Waiting: needs a close above {money(nxt)}", trigger=nxt,
                    lines=[f"Latest close {money(c[last])}, {(nxt / c[last] - 1) * 100:+.1f}% from the trigger. {end_valid - last} {unit}(s) left before the signal expires.",
                           f"It is cancelled by a close below {money(q['cancel'])}."] + lines)
    # triggered: has it already failed, and is it still worth buying?
    for j in range(b + 1, last + 1):
        if l[j] <= q["stop"]:
            return dict(base, status="stopped", tone="no", alert=True, headline="Stop level was hit after the breakout",
                        lines=[f"Price traded down to {money(q['stop'])} on {day(j)}, so this plan is dead. Wait for a new setup."] + lines)
        if h[j] >= q["target"]:
            return dict(base, status="target", tone="no", alert=True, headline="Target was reached without you",
                        lines=[f"Price reached {money(q['target'])} on {day(j)}. It is too late to enter this plan."] + lines)
    if last - b >= p["hold"]:
        return dict(base, status="late", tone="no", alert=True, headline="Past the plan's holding window",
                    lines=[f"The breakout was {last - b} {unit}s ago, past the {p['hold']} {unit}s this plan allows."] + lines)
    vr = v[b] / v[max(0, b - 20):b].mean() if b >= 5 and v[max(0, b - 20):b].mean() > 0 else None
    vol = []
    if vr is not None and vr < 1:
        vol = [f"The breakout came on weak volume ({vr:.1f} x average). The cheatsheet treats that as suspect."]
    elif vr is not None and vr < 1.5:
        vol = [f"Breakout volume was {vr:.1f} x average, short of 1.5 x. Treat the breakout as less convincing."]
    when = "today" if b == last else f"{(last - b)} {unit}(s) ago"
    brk = f"The {unit} that broke out closed at {money(c[b])} on {day(b)} ({when})."
    if c[last] > q["max_buy"]:
        return dict(base, status="ran_past", tone="wait", alert=True, headline="Ran past the highest buy price: do not chase", max_buy=q["max_buy"],
                    lines=[brk, f"Latest close {money(c[last])} is above {money(q['max_buy'])}. Look again only on a pullback to {money(max(lvl(last), q['stop']))} - "
                                f"{money(q['max_buy'])}."] + vol + lines)
    if c[last] <= lvl(last):
        return dict(base, status="slipped", tone="wait", alert=True, headline="Slipped back under the trigger",
                    lines=[brk, f"Latest close {money(c[last])} is under {money(lvl(last))}. Wait for a close back above it."] + vol + lines)
    return dict(base, status="buy", tone="ok", alert=True, headline="Entry conditions met: buy zone", max_buy=q["max_buy"], stop=q["stop"], target=q["target"],
                lines=[brk, f"Buy no higher than {money(q['max_buy'])}. Stop {money(q['stop'])}, target {money(q['target'])} "
                            f"({(q['target'] - c[last]) / (c[last] - q['stop']):.1f}:1 from the latest close).",
                       "Run Auto analyze again on a fresh scan before buying: it re-checks volume, resistance ahead and the results date."] + vol + lines)


# ---------------------------------------------------------------- journal
def new_trade(watch, full, entry_date, entry_price, qty, stop, capital, risk_pct, order_type, charges=0.0, notes="", logged_at=None):
    """A journal trade from what you actually did, linked to the watchlist plan it came from. full = completed bars of the plan's timeframe
    (used to put the plan on today's price basis and to check that you bought after a breakout close)."""
    p0 = watch["plan"]
    f = adj_factor(full, watch["asof"], watch["ref_close"])
    p = scaled(p0, f)
    pos = full.index.searchsorted(pd.Timestamp(watch["asof"]), side="right") - 1
    eb = full.index.searchsorted(pd.Timestamp(entry_date), side="left")  # the bar you bought in
    after = p0["state"] == "triggered" or any(full.Close.iloc[j] > p["trigger"] + p["slope"] * (j - pos) for j in range(pos + 1, min(eb, len(full))))
    p["trigger_at_entry"] = p["trigger"] + p["slope"] * (eb - pos) if eb < len(full) else p["trigger"] + p["slope"] * (len(full) - pos)
    return dict(id=new_id(), watch_id=watch["id"], symbol=watch["symbol"], name=watch.get("name"), tf=watch["tf"], pattern=watch["pattern"], score=watch.get("score"),
                plan=p, entry_date=_d(entry_date), entry_price=float(entry_price), qty=int(qty), stop=float(stop), stop_set=float(stop),
                capital=float(capital), risk_pct=float(risk_pct), order_type=order_type, charges=float(charges or 0), notes=notes,
                plan_asof=watch.get("asof"), watched_at=watch.get("added_at") or watch.get("saved"), plan_fetched=watch.get("data_fetched"),
                logged_at=None if logged_at is None else f"{pd.Timestamp(logged_at):%Y-%m-%d %H:%M}",
                bought_after_close=bool(after), exits=[], status="open", adj_ref_date=_d(full.index[-1]), adj_ref_close=float(full.Close.iloc[-1]))


def checks(t):
    """Where the trade departed from its plan: list of (what, detail). Empty = followed the plan."""
    p, out = t["plan"], []
    if p.get("max_buy") and t["entry_price"] > p["max_buy"] * 1.0005:
        out.append(("Bought above the highest sensible buy price", f"paid {money(t['entry_price'])}, limit {money(p['max_buy'])}"))
    if not t.get("bought_after_close", True):
        out.append(("Bought before a close above the trigger", "the plan asks for a close above it first"))
    if p.get("stop") and t["stop"] < p["stop"] * (1 - .001):
        out.append(("Stop is wider than the plan", f"your stop {money(t['stop'])}, plan {money(p['stop'])}"))
    risk_amt, allowed = t["qty"] * (t["entry_price"] - t["stop"]), t["capital"] * t["risk_pct"] / 100
    if allowed > 0 and risk_amt > allowed * 1.10:
        out.append(("Position bigger than your risk limit", f"risks about {money(risk_amt)} against a limit of {money(allowed)}"))
    if any(e["reason"] == "Discretionary" for e in t["exits"]):
        out.append(("Exited by choice, not by a rule", "at least one exit was marked Discretionary"))
    return out


def result(t):
    """Quantities and money so far. r is profit divided by the amount first put at risk; it is the final result once closed."""
    q_out = sum(e["qty"] for e in t["exits"])
    risk_ps = t["entry_price"] - t["stop"]
    gross = sum(e["qty"] * (e["price"] - t["entry_price"]) for e in t["exits"])
    pnl = gross - t.get("charges", 0.0) * min(1.0, q_out / t["qty"])
    closed = q_out >= t["qty"]
    return dict(q_out=q_out, q_left=max(0, t["qty"] - q_out), closed=closed, pnl=float(pnl),
                r=float(pnl / (t["qty"] * risk_ps)) if risk_ps > 0 else None,
                days=(pd.Timestamp(max(e["date"] for e in t["exits"])) - pd.Timestamp(t["entry_date"])).days if t["exits"] else None)


def position_status(t, full, cfg):
    """An open trade followed with the exit rules on the bars since you bought (from the bar AFTER your purchase). Returns dict(status, alert, lines, suggest_stop).
    status: new (no bar has closed since), open, exit (an exit rule has fired). The suggested stop is on the price basis you traded at."""
    p, lines = t["plan"], []
    n = len(full)
    sc = adj_factor(full, t["adj_ref_date"], t["adj_ref_close"])
    eb = full.index.searchsorted(pd.Timestamp(t["entry_date"]), side="left")
    first = eb + 1
    if first >= n:
        return dict(status="new", alert=False, lines=["No bar has closed since you bought. Tracking starts after the next close."], suggest_stop=t["stop_set"])
    o, h, l, c = (full[x].to_numpy(dtype=float) for x in ("Open", "High", "Low", "Close"))
    # the plan was put on the price basis of the day the trade was created; sc moves everything to today's Yahoo basis (1.0 unless a split / bonus / dividend since)
    buy, stop0, target = t["entry_price"] * sc, t["stop"] * sc, p["target"] * sc
    t1 = p["t1"][0] * sc if p.get("t1") else None
    cost = t["charges"] / (t["qty"] * t["entry_price"]) * 100 if t.get("charges") else .30
    m = exits.manage(o, h, l, c, first, int(p["hold"]), buy, stop0, target, t1, exits.atr_series(h, l, c), exits.ema_series(c), cost, cfg)
    back = lambda x: x / sc
    if not m["open"]:
        d = f"{full.index[m['exit_idx']]:%d %b %Y}"
        text = {"stop": f"Your stop ({money(back(m['stop']))}) was hit on {d}.", "trail": f"Your raised stop ({money(back(m['stop']))}) was hit on {d}.",
                "target": f"The target ({money(back(target))}) was reached on {d}.",
                "stall": f"Stall rule on {d}: the trade has not closed at {cfg['stall_r']:g}R within {exits.stall_bars(int(p['hold']), cfg)} bars. Exit or reassess.",
                "time": f"Time limit on {d}: {int(p['hold'])} bars have passed without stop or target. Exit or reassess."}[m["how"]]
        return dict(status="exit", alert=True, lines=[text, f"Under the rules this trade ended about {money(back(m['px']))} ({m['r']:+.1f}R after costs)."],
                    suggest_stop=back(m["stop"]), how=m["how"], exit_date=full.index[m["exit_idx"]])
    sug = back(m["stop"])
    alert = False
    if sug > t["stop_set"] * 1.001:
        alert = True
        lines.append(f"**Raise your stop to {money(exits.tick_near(sug))}** (now {money(t['stop_set'])}). "
                     + ("Breakeven has been reached." if m["be"] else "") + (" The trail has moved up." if sug > buy / sc * 1.01 else ""))
    if m["part"] and not any(e["reason"] == "Partial at first obstacle" for e in t["exits"]):
        alert = True
        lines.append(f"The first obstacle ({money(back(t1))}) has been reached: your rules say to book {cfg['partial']}% (log it as an exit when done).")
    lines.append(f"{m['bars']} bar(s) since you bought; latest close {money(back(c[-1]))}; the stop to hold is {money(exits.tick_near(sug))}.")
    return dict(status="open", alert=alert, lines=lines, suggest_stop=sug, be=m["be"], part=m["part"])


def summarize(trades):
    """Results of CLOSED trades: overall, and by score band, pattern and whether the plan was followed. R after your own charges."""
    rows = []
    for t in trades:
        r = result(t)
        if r["closed"] and r["r"] is not None:
            rows.append(dict(r=r["r"], pnl=r["pnl"], score=t.get("score"), pattern=t["pattern"], followed=not checks(t), days=r["days"]))

    def stats(rs):
        x = np.array([a["r"] for a in rs], dtype=float)
        if not len(x):
            return dict(n=0, win=None, avg=None, total=None, pnl=0.0)
        return dict(n=len(x), win=100 * float((x > 0).mean()), avg=float(x.mean()), total=float(x.sum()), pnl=float(sum(a["pnl"] for a in rs)),
                    best=float(x.max()), worst=float(x.min()))

    bands = [dict(label=f"Score {name}", **stats([a for a in rows if a["score"] is not None and lo <= a["score"] < hi])) for name, lo, hi in AN_BANDS]
    pats = {}
    for a in rows:
        pats.setdefault(a["pattern"], []).append(a)
    return dict(all=stats(rows), bands=bands, patterns=[dict(label=k, **stats(v)) for k, v in sorted(pats.items(), key=lambda kv: -len(kv[1]))],
                followed=dict(label=DEVIATIONS_OK, **stats([a for a in rows if a["followed"]])),
                deviated=dict(label="Departed from the plan", **stats([a for a in rows if not a["followed"]])), n_closed=len(rows),
                n_enough=30, min_score=AN_MIN_SCORE)