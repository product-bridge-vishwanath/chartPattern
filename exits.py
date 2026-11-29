"""What to do AFTER you have bought: breakeven stop, partial booking, trailing stop, stall rule, gap risk and stop-order guidance.

One rule set (manage()) is used by three places, so they can never disagree: the history test (patterns.an_replay), the "After you buy" block of the
report, and the journal's open positions. Pure numpy / pandas, no Streamlit, same as patterns.py. Nothing here changes the Setup score or the
scan: the initial stop, target and 2:1 gate are untouched, and these rules only act once a trade is open.

Every setting is in EXIT_PARAMS and can be changed by the user (sidebar > Exit rules); the defaults are judgement calls from the cheatsheet
(scale out at the first target, trail under a swing low or short MA, cut a trade that goes nowhere), not fitted to data.
The history test shows the result with and without these rules, side by side.
"""
import math

import numpy as np
import pandas as pd

BE_MODES = ["First close above the first obstacle (+1R if none)", "First close at +1R", "First close at +1.5R", "Never"]
TRAIL_MODES = ["Swing low", "20 EMA", "None"]
TICK = 0.05  # NSE equity price tick
# setting id -> widget spec (same idea as patterns.PARAMS): t is int / float / sel / bool
EXIT_PARAMS = {
    "be": dict(t="sel", label="Move the stop to breakeven", d=BE_MODES[0], opts=BE_MODES,
               help="Breakeven = your entry price plus trading costs. Applied after a bar CLOSES, so the new stop works from the next bar."),
    "trail": dict(t="sel", label="Then trail the stop under", d="Swing low", opts=TRAIL_MODES,
                  help="Only starts once breakeven is reached. The stop only ever moves up. A swing low is the lowest point of a pause that has "
                       "already been confirmed by later bars; it must have formed after you bought."),
    "trail_atr": dict(t="float", label="Trail buffer (x ATR below the line)", d=.25, lo=0.0, hi=2.0, step=.05,
                      help="How far under the swing low / 20 EMA the stop sits, so normal noise does not knock you out."),
    "swing_k": dict(t="int", label="Swing strength (bars each side)", d=4, lo=2, hi=10),
    "partial": dict(t="int", label="Book this % at the first obstacle (0 = off)", d=50, lo=0, hi=90,
                    help="Sell this share of the position when price touches the first obstacle (only when the plan has one)."),
    "stall_on": dict(t="bool", label="Exit a trade that goes nowhere (stall rule)", d=True),
    "stall_r": dict(t="float", label="Stall: needs a close of at least (R)", d=1.0, lo=.25, hi=3.0, step=.25,
                    help="1R = the amount you risk per share (entry minus stop)."),
    "stall_frac": dict(t="float", label="Stall: within this share of the holding window", d=.5, lo=.2, hi=1.0, step=.1,
                       help="0.5 = if half of the plan's holding window has passed without a close at the level above, exit or reassess."),
    "limit_pct": dict(t="float", label="Limit price below the trigger (%), for stop-limit and GTT", d=.5, lo=.1, hi=3.0, step=.1,
                      help="A stop-limit or GTT sell places a LIMIT order after the trigger. A wider gap between trigger and limit fills more "
                           "often in a fast fall, at a worse price."),
}
ORDER_TYPES = ["Stop-market (SL-M)", "Stop-limit (SL)", "GTT"]
EXIT_REASONS = ["Stop", "Stopped at breakeven / trail", "Target", "Partial at first obstacle", "Stall / time exit", "Discretionary"]
HOW_TEXT = {"stop": "initial stop", "trail": "breakeven / trailing stop", "target": "target", "stall": "stall rule", "time": "time limit"}


def settings(over=None):
    """The exit settings: defaults with the user's changes on top. Out-of-range or unknown values fall back to the default,
    so an old saved setting can never break a run."""
    over, out = over or {}, {}
    for k, sp in EXIT_PARAMS.items():
        v = over.get(k, sp["d"])
        try:
            if sp["t"] == "sel":
                v = v if v in sp["opts"] else sp["d"]
            elif sp["t"] == "bool":
                v = bool(v)
            elif sp["t"] == "int":
                v = int(min(sp["hi"], max(sp["lo"], int(v))))
            else:
                v = float(min(sp["hi"], max(sp["lo"], float(v))))
        except (TypeError, ValueError):
            v = sp["d"]
        out[k] = v
    return out


def sig(cfg):
    """A short, hashable summary of the settings (used to know when a stored history-test result is out of date)."""
    return tuple(sorted(settings(cfg).items()))


def atr_series(h, l, c, n=14):
    """Wilder ATR as a numpy array (same maths as patterns.indicator('ATR (14)'))."""
    h, l, c = (pd.Series(np.asarray(x, dtype=float)) for x in (h, l, c))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()


def ema_series(c, n=20):
    return pd.Series(np.asarray(c, dtype=float)).ewm(span=n, adjust=False).mean().to_numpy()


def _swing_low(l, lo, j, k):
    """Index of the latest bar i in [lo, j - k] whose low is the lowest of i - k .. i + k, i.e. a swing low already confirmed by bar j."""
    for i in range(j - k, lo - 1, -1):
        if i - k < 0:
            break
        if l[i] <= l[i - k:i + k + 1].min():
            return i
    return None


def be_trigger(cfg, buy, risk, t1):
    """Price a CLOSE must reach before the stop moves to breakeven, or None if breakeven is switched off."""
    cfg = settings(cfg)
    if cfg["be"] == BE_MODES[3]:
        return None
    if cfg["be"] == BE_MODES[1]:
        return buy + risk
    if cfg["be"] == BE_MODES[2]:
        return buy + 1.5 * risk
    return float(t1) if t1 else buy + risk


def stall_bars(hold, cfg):
    return max(1, int(round(settings(cfg)["stall_frac"] * hold)))


def manage(o, h, l, c, first, hold, buy, stop, target, t1, atr, ema20, cost_pct, cfg):
    """Follow one long trade bar by bar under the exit rules. o/h/l/c/atr/ema20 are numpy arrays of the same length; the trade was bought at
    price `buy` and tracking starts at bar `first`; `stop` is the initial stop, `t1` the first obstacle (or None).
    Bar order inside one bar is unknown, so the stop is always assumed to be hit before a target on the same bar (as the history test does),
    and a stop or breakeven / trail level changed at the END of a bar only works from the next bar (no peeking).
    A stop that is gapped through fills at the open. Returns a dict:
      open: True if the data ended before the trade did (then `stop` is the stop to hold for the next bar), else the trade is finished:
      how (stop / trail / target / stall / time), exit_idx, bars, r (R after costs), px; always: stop, be (breakeven reached), part (partial booked), ppx."""
    cfg = settings(cfg)
    n, risk = len(c), buy - stop
    end = min(n, first + hold)
    cur, be, part, ppx, best_close = float(stop), False, False, None, -math.inf
    f = cfg["partial"] / 100 if (t1 and buy < t1 < target) else 0.0
    be_at = be_trigger(cfg, buy, risk, t1)
    s_at, s_bars = buy + cfg["stall_r"] * risk, stall_bars(hold, cfg)
    cost = cost_pct / 100 * buy / risk

    def result(j, px, how):
        gain = (f * (ppx - buy) + (1 - f) * (px - buy)) if part else (px - buy)
        return dict(open=False, how=how, exit_idx=j, bars=j - first + 1, px=float(px), r=float(gain / risk - cost), stop=cur, be=be, part=part, ppx=ppx)

    for j in range(first, end):
        if l[j] <= cur:  # stop first, gap-aware
            return result(j, min(o[j], cur), "trail" if cur > stop + 1e-9 else "stop")
        if f and not part and h[j] >= t1:
            part, ppx = True, max(o[j], t1)
        if h[j] >= target:
            return result(j, max(o[j], target), "target")
        best_close = max(best_close, c[j])
        if not be and be_at is not None:
            reached = c[j] > be_at if (t1 and cfg["be"] == BE_MODES[0]) else c[j] >= be_at  # "above" the obstacle, "at" a +R level
            if reached:
                be, cur = True, max(cur, buy * (1 + cost_pct / 100))
        if be and cfg["trail"] != "None" and np.isfinite(atr[j]):
            if cfg["trail"] == "Swing low":
                i = _swing_low(l, first, j, cfg["swing_k"])
                cand = None if i is None else l[i] - cfg["trail_atr"] * atr[j]
            else:
                cand = ema20[j] - cfg["trail_atr"] * atr[j] if np.isfinite(ema20[j]) else None
            if cand is not None and cur < cand < c[j]:
                cur = float(cand)
        if cfg["stall_on"] and j == first + s_bars - 1 and not part and best_close < s_at:
            return result(j, c[j], "stall")
    if end - first == hold:  # the whole window passed: out at the last close
        return result(end - 1, c[end - 1], "time")
    return dict(open=True, how=None, exit_idx=None, bars=end - first, px=None, r=None, stop=cur, be=be, part=part, ppx=ppx)


def trail_refs(h, l, c, cfg):
    """Where the two trailing methods would sit on the latest bar if you were in the trade (for display; needs no entry)."""
    cfg = settings(cfg)
    atr, ema = atr_series(h, l, c), ema_series(c)
    j = len(c) - 1
    if j < 1 or not np.isfinite(atr[j]):
        return dict(swing=None, swing_low=None, ema=None)
    i = _swing_low(np.asarray(l, dtype=float), max(0, j - 80), j, cfg["swing_k"])
    swing = None if i is None else float(l[i] - cfg["trail_atr"] * atr[j])
    return dict(swing=swing, swing_low=None if i is None else float(l[i]), ema=float(ema[j] - cfg["trail_atr"] * atr[j]), ema_line=float(ema[j]))


def gap_stats(daily, risk_pct, years=2):
    """Overnight gaps (today's open against yesterday's close) over the last `years` years, against the plan's stop distance."""
    d = daily.tail(int(252 * years) + 1)
    g = (d.Open / d.Close.shift() - 1).dropna() * 100
    g = g[np.isfinite(g)]
    if len(g) < 30 or not risk_pct:
        return None
    worst = float(g.min())
    return dict(n=len(g), worst=worst, worst_date=g.idxmin(), worst_r=abs(worst) / risk_pct if worst < 0 else 0.0,
                over_stop=int((g <= -risk_pct).sum()), risk_pct=float(risk_pct))


def tick_down(x, t=TICK):
    return math.floor(x / t + 1e-9) * t


def tick_near(x, t=TICK):
    return round(x / t) * t


def ladder(plan, cfg, cost_pct):
    """The three stages of the exit plan as plain numbers, from the report's plan dict. Prices are Rs; None where a stage is off."""
    cfg = settings(cfg)
    entry, stop = plan["entry"], plan["stop"]
    risk = entry - stop
    t1 = plan["t1"][0] if plan.get("t1") else None
    trig = be_trigger(cfg, entry, risk, t1)
    return dict(entry=entry, stop=stop, risk=risk, t1=t1, t1_what=plan["t1"][1] if plan.get("t1") else None, target=plan["target"],
                be_at=trig, be_px=entry * (1 + cost_pct / 100), partial=cfg["partial"] if (t1 and entry < t1 < plan["target"]) else 0,
                stall_at=entry + cfg["stall_r"] * risk, stall_bars=stall_bars(plan["hold"], cfg), hold=plan["hold"], unit=plan["unit"])


def _gap_line(gs):
    if not gs:
        return "Not enough price history to measure this stock's overnight gaps."
    return (f"Over the last {gs['n'] / 252:.1f} years this stock's worst overnight gap was {gs['worst']:.1f}% on {gs['worst_date']:%d %b %Y}, "
            f"about {gs['worst_r']:.1f}R at this plan's {gs['risk_pct']:.1f}% stop distance. It gapped below a stop this far away on "
            f"{gs['over_stop']} of {gs['n']} sessions.")


def order_tab(kind, lad, cfg, gs):
    """Markdown lines for one stop-order type: what to place, what a gap does, how to raise it. Generic exchange / broker behaviour only;
    brokers differ in what they offer and for how long an order lasts, so the last line of each tab says what to check with yours."""
    cfg = settings(cfg)
    stop = tick_near(lad["stop"])
    lim = tick_down(stop * (1 - cfg["limit_pct"] / 100))
    raise_ = ("After each close the stage rules ask for a higher stop (breakeven first, then the trail), **raise** the trigger to the new level. "
              "Never lower it.")
    gap = _gap_line(gs)
    if kind == ORDER_TYPES[0]:
        return [f"**Place:** SELL, stop-loss **market**, trigger **Rs {stop:,.2f}**. No limit price.",
                "**If the stock gaps below the trigger:** the order fires at the open and sells at whatever the market pays. You are out, "
                "but possibly well below the trigger, most of all in thinly traded stocks.",
                f"**Gap risk here:** {gap}", f"**Raising it:** {raise_}",
                "**Check with your broker:** whether stop-market orders are allowed for the kind of account / product you use, and how long "
                "they stay valid. Many exchange stop orders last one session only, so a swing position may need re-placing every day."]
    if kind == ORDER_TYPES[1]:
        return [f"**Place:** SELL, stop-loss **limit**, trigger **Rs {stop:,.2f}**, limit **Rs {lim:,.2f}** (trigger minus {cfg['limit_pct']:g}%).",
                f"**If the stock gaps below the limit (Rs {lim:,.2f}):** the limit order can sit unfilled and **you are still holding**. "
                "Look at the open: if it is far below, cancel and sell at market, or accept a lower limit.",
                f"**Gap risk here:** {gap}",
                f"**Raising it:** {raise_} Modify trigger and limit together (keep the same gap between them).",
                "**Check with your broker:** how long a stop-limit order stays valid. It is often one session, so it may need re-placing every day."]
    return [f"**Place:** GTT (good-till-triggered) SELL, trigger **Rs {stop:,.2f}**, limit **Rs {lim:,.2f}** (trigger minus {cfg['limit_pct']:g}%). "
            "It stays active for days or weeks, so it suits a swing position you do not watch all day.",
            "**What happens at the trigger:** the broker then places a **limit** order at your limit price, so the gap risk is the same as for a "
            f"stop-limit: after a gap below Rs {lim:,.2f} it may not fill, and you must act by hand.",
            f"**Gap risk here:** {gap}",
            f"**Raising it:** {raise_} Edit the GTT's trigger and limit.",
            "**Two-leg option:** if your broker offers a two-leg (OCO) GTT you can set the stop and the target together. After you book a partial "
            "profit, reduce the quantity.",
            "**Check with your broker:** how long a GTT stays valid, how its trigger is decided, and whether it can be edited or only replaced."]


def plan_lines(lad, cfg, refs=None):
    """The stages of the exit plan as markdown bullet text (the same for every order type). Stages that are switched off or do not apply are left
    out and the rest are numbered in order."""
    cfg = settings(cfg)
    out = []
    add = lambda title, body="": out.append(f"**{len(out) + 1}. {title}**" + (f" {body}" if body else ""))
    add(f"Initial stop: Rs {lad['stop']:,.2f}.", "Never move it further away.")
    if lad["partial"] and lad["t1"]:
        add(f"Book {lad['partial']}% at the first obstacle: Rs {lad['t1']:,.2f}", f"({lad['t1_what']}).")
    if lad["be_at"] is not None:
        what = f"a close above the first obstacle (Rs {lad['t1']:,.2f})" if cfg["be"] == BE_MODES[0] and lad["t1"] else f"a close at or above Rs {lad['be_at']:,.2f}"
        add("Breakeven:", f"after {what}, move the stop to **Rs {lad['be_px']:,.2f}** (entry plus costs). It works from the next bar.")
        if cfg["trail"] != "None":
            t = (f"after breakeven, raise the stop under the {'last confirmed swing low' if cfg['trail'] == 'Swing low' else '20 EMA'}, "
                 f"{cfg['trail_atr']:g} ATR below it, once each bar closes. It only moves up.")
            now = (refs or {}).get("swing" if cfg["trail"] == "Swing low" else "ema")
            if now:
                t += f" As an example, on the latest bar that line would be Rs {now:,.2f}."
            add("Trail:", t)
    else:
        add("Breakeven:", "switched off in your exit settings, so the stop stays at the initial level until an exit.")
    if cfg["stall_on"]:
        add("Stall rule:", f"if price has not closed at Rs {lad['stall_at']:,.2f} or higher ({cfg['stall_r']:g}R) within {lad['stall_bars']} "
                           f"{lad['unit']}s of buying, exit or reassess.")
    add("Time limit:", f"if neither stop nor target has been hit {lad['hold']} {lad['unit']}s after the breakout, exit or reassess.")
    return out