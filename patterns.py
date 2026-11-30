"""Candlestick and chart pattern detection. Pure numpy/pandas, no TA-Lib needed.

Bearish patterns are found by running the bullish tests on a mirrored (1/price) series.
Every detected pattern is a dict: kind, n (name), b (up/dn/ne), s/e (start/end bar index),
ln (overlay lines as (i1, p1, i2, p2, style) with style 0 solid, 1 dashed, 2 thin), tg (target), cf (0-100).
"""
from collections import namedtuple
import numpy as np
import pandas as pd

import exits

K = namedtuple("K", "o h l c v")
Pv = namedtuple("Pv", "i p t")
BL = {"up": "Bullish", "dn": "Bearish", "ne": "Neutral"}


def _k(d):
    return K(*(d[x].values.astype(float) for x in ["Open", "High", "Low", "Close", "Volume"]))


def mirror(d):
    return pd.DataFrame({"Open": 1 / d.Open, "High": 1 / d.Low, "Low": 1 / d.High, "Close": 1 / d.Close, "Volume": d.Volume}, index=d.index)


# ---------- candlesticks ----------
cl = lambda v: max(0.0, min(1.0, v))
D = lambda k, i: k.c[i] < k.o[i]
U = lambda k, i: k.c[i] > k.o[i]
M = lambda k, i: (k.o[i] + k.c[i]) / 2
B = lambda k, i: abs(k.c[i] - k.o[i])


def _s(k, i):
    return B(k, i), (k.h[i] - k.l[i]) or 1e-9, k.h[i] - max(k.o[i], k.c[i]), min(k.o[i], k.c[i]) - k.l[i]


def ab(k, i):
    j = max(0, i - 10)
    return float(np.abs(k.c[j:i] - k.o[j:i]).mean()) if i > j else 0.0


def hammer(k, i):
    b, r, uw, lw = _s(k, i)
    return cl(lw / (8 * b) + .45) if b > .05 * r and lw >= 2 * b and uw <= .35 * b else 0


def inv_hammer(k, i):
    b, r, uw, lw = _s(k, i)
    return cl(uw / (8 * b) + .45) if b > .05 * r and uw >= 2 * b and lw <= .35 * b else 0


def doji(k, i):
    b, r, uw, lw = _s(k, i)
    return .7 if b <= .08 * r and uw > .2 * r and lw > .2 * r else 0


def dragonfly(k, i):
    b, r, uw, lw = _s(k, i)
    return .75 if b <= .1 * r and lw >= .65 * r and uw <= .1 * r else 0


def marubozu(k, i):
    b, r, uw, lw = _s(k, i)
    return .8 if U(k, i) and b >= .93 * r and b >= 1.2 * ab(k, i) else 0


def engulfing(k, i):
    p = i - 1
    ok = D(k, p) and U(k, i) and k.o[i] <= k.c[p] and k.c[i] >= k.o[p] and B(k, i) > B(k, p)
    return cl(.5 + .3 * (B(k, i) / B(k, p) - 1)) if ok else 0


def harami(k, i):
    p = i - 1
    return .7 if D(k, p) and U(k, i) and B(k, p) >= ab(k, i) and k.o[i] >= k.c[p] and k.c[i] <= k.o[p] and B(k, i) < .6 * B(k, p) else 0


def piercing(k, i):
    p = i - 1
    ok = D(k, p) and U(k, i) and k.o[i] < k.c[p] and M(k, p) < k.c[i] < k.o[p]
    return cl(.5 + (k.c[i] - M(k, p)) / (k.o[p] - M(k, p)) * .4) if ok else 0


def tweezer(k, i):
    p = i - 1
    return .7 if D(k, p) and U(k, i) and abs(k.l[i] - k.l[p]) <= .0015 * k.l[i] else 0


def morning_star(k, i):
    q, p = i - 2, i - 1
    return .8 if D(k, q) and B(k, q) >= .9 * ab(k, i) and B(k, p) <= .5 * B(k, q) and max(k.o[p], k.c[p]) < k.c[q] and U(k, i) and k.c[i] > M(k, q) else 0


def soldiers(k, i):
    q, p = i - 2, i - 1
    return .8 if all(U(k, j) for j in (q, p, i)) and k.c[p] > k.c[q] and k.c[i] > k.c[p] and k.o[q] < k.o[p] < k.c[q] and k.o[p] < k.o[i] < k.c[p] else 0


# (bullish name, bearish mirror name or None, candles, needs trend context, test)
CANDLES = [
    ("Hammer", "Shooting Star", 1, 1, hammer),
    ("Inverted Hammer", "Hanging Man", 1, 1, inv_hammer),
    ("Doji", None, 1, 0, doji),
    ("Dragonfly Doji", "Gravestone Doji", 1, 1, dragonfly),
    ("Bullish Marubozu", "Bearish Marubozu", 1, 0, marubozu),
    ("Bullish Engulfing", "Bearish Engulfing", 2, 1, engulfing),
    ("Bullish Harami", "Bearish Harami", 2, 1, harami),
    ("Piercing Line", "Dark Cloud Cover", 2, 1, piercing),
    ("Tweezer Bottom", "Tweezer Top", 2, 1, tweezer),
    ("Morning Star", "Evening Star", 3, 1, morning_star),
    ("Three White Soldiers", "Three Black Crows", 3, 1, soldiers),
]
CHART_NAMES = ["Head & Shoulders", "Inverse Head & Shoulders", "Double Top", "Double Bottom", "Rising Wedge", "Falling Wedge",
               "Bull Flag", "Bear Flag", "Cup & Handle", "Rectangle", "Ascending Triangle", "Descending Triangle", "Symmetrical Triangle"]
CANDLE_NAMES = [n for c in CANDLES for n in (c[0], c[1]) if n]
ALL_NAMES = CANDLE_NAMES + CHART_NAMES


def candles(df, rec, ctx=True, vol_confirm=False):
    """Candlestick patterns completed within the last `rec` bars."""
    n, out, vol = len(df), [], df.Volume.values
    for mir in (0, 1):
        k = _k(mirror(df) if mir else df)
        for i in range(max(7, n - rec), n):
            for nm, mn, sp, cx, f in CANDLES:
                if mir and not mn:
                    continue
                f0 = i - sp + 1
                if f0 < 7:
                    continue
                q = f(k, i)
                if not q:
                    continue
                if ctx and cx and (k.c[f0 - 1] - k.c[f0 - 6]) / k.c[f0 - 6] > -.02:
                    continue
                if vol_confirm and vol[i] < 1.2 * vol[max(0, i - 20):i].mean():
                    continue
                out.append(dict(kind="candle", n=mn if mir else nm, b="ne" if nm == "Doji" else "dn" if mir else "up",
                                s=f0, e=i, cf=int(50 + q * 45), ln=[], tg=None))
    return out


# ---------- chart patterns ----------
MN = {"Double Bottom": "Double Top", "Inverse Head & Shoulders": "Head & Shoulders", "Falling Wedge": "Rising Wedge",
      "Bull Flag": "Bear Flag", "Ascending Triangle": "Descending Triangle"}


def pivots(h, l, k):
    H, Lw = pd.Series(h), pd.Series(l)
    ph = (H == H.rolling(2 * k + 1, center=True).max()) & (H > H.shift(1).rolling(k).max())
    pl = (Lw == Lw.rolling(2 * k + 1, center=True).min()) & (Lw < Lw.shift(1).rolling(k).min())
    P = [Pv(int(i), h[i], "H") for i in np.flatnonzero(ph.values)] + [Pv(int(i), l[i], "L") for i in np.flatnonzero(pl.values & ~ph.values)]
    P.sort(key=lambda x: x.i)
    R = []
    for x in P:
        if R and R[-1].t == x.t:
            if (x.p > R[-1].p) if x.t == "H" else (x.p < R[-1].p):
                R[-1] = x
        else:
            R.append(x)
    return R


def core(df, k, mir):
    o, h, l, c = (df[x].values.astype(float) for x in ["Open", "High", "Low", "Close"])
    n, R, out = len(df), pivots(h, l, k), []
    L = len(R)

    def add(nm, b, s, e, ln, tg, cf):
        if mir:
            nm, b, ln, tg = MN[nm], "dn", [(a, 1 / p, bb, 1 / q, st) for a, p, bb, q, st in ln], (1 / tg if tg else tg)
        out.append(dict(kind="chart", n=nm, b=b, s=int(s), e=int(e), ln=ln, tg=tg, cf=int(max(45, min(95, cf)))))

    zz = lambda P: [(P[j].i, P[j].p, q.i, q.p, 2) for j, q in enumerate(P[1:])]
    T = lambda j, t: L >= j and R[L - j].t == t

    if T(3, "L") and T(2, "H") and T(1, "L"):  # double bottom
        x, y, z = R[-3:]
        d = abs(x.p - z.p) / x.p
        if d <= .03 and (y.p - max(x.p, z.p)) / y.p >= .04 and z.i - x.i >= 8:
            add("Double Bottom", "up", x.i, z.i, zz([x, y, z]) + [(y.i, y.p, n - 1, y.p, 1)], 2 * y.p - min(x.p, z.p), 92 - 300 * d)

    if L >= 5 and T(5, "L") and T(4, "H") and T(3, "L") and T(2, "H") and T(1, "L"):  # inverse head & shoulders
        P = R[-5:]
        ls, t1, hd, t2, rs = P
        d = abs(ls.p - rs.p) / ls.p
        if hd.p < min(ls.p, rs.p) * .98 and d <= .06 and abs(t1.p - t2.p) / t1.p <= .05:
            nk, sl = (t1.p + t2.p) / 2, (t2.p - t1.p) / (t2.i - t1.i)
            add("Inverse Head & Shoulders", "up", ls.i, rs.i, zz(P) + [(t1.i, t1.p, n - 1, t1.p + sl * (n - 1 - t1.i), 1)], 2 * nk - hd.p, 92 - 300 * d)

    Hs, Ls = [x for x in R if x.t == "H"][-3:], [x for x in R if x.t == "L"][-3:]
    if len(Hs) > 1 and len(Ls) > 1:  # triangles, wedges, rectangle from trendlines through recent pivots
        h0, h1, l0, l1 = Hs[0], Hs[-1], Ls[0], Ls[-1]
        s, e = min(h0.i, l0.i), max(h1.i, l1.i)
        u = lambda i: h0.p + (h1.p - h0.p) * (i - h0.i) / (h1.i - h0.i)
        lo = lambda i: l0.p + (l1.p - l0.p) * (i - l0.i) / (l1.i - l0.i)
        dh, dl, g0, g1 = (u(e) - u(s)) / u(s), (lo(e) - lo(s)) / lo(s), u(s) - lo(s), u(n - 1) - lo(n - 1)
        if e - s >= 10 and g0 > 0 and g1 > 0 and lo(n - 1) * .97 < c[-1] < u(n - 1) * 1.03:
            fh, fl, cv = abs(dh) <= .025, abs(dl) <= .025, g1 < g0
            cf = 92 - 300 * max(0, .07 - .01 * (len(Hs) + len(Ls)))
            ln = [(h0.i, u(h0.i), n - 1, u(n - 1), 0), (l0.i, lo(l0.i), n - 1, lo(n - 1), 0)]
            if fh and dl > .025 and cv:
                add("Ascending Triangle", "up", s, e, ln, u(n - 1) + g0, cf)
            elif dh < -.025 and dl < -.025 and dh < dl and cv:
                add("Falling Wedge", "up", s, e, ln, u(s), cf)
            elif not mir and dh < -.025 and dl > .025 and cv:
                add("Symmetrical Triangle", "ne", s, e, ln, None, cf)
            elif not mir and fh and fl:
                add("Rectangle", "ne", s, e, ln, None, cf)

    done = False  # bull flag: sharp pole then a shallow pullback channel ending at the latest bar
    for fl in (5, 8, 12):
        f0 = n - fl
        for pl in (6, 10, 14):
            p0 = f0 - pl
            if p0 < 0:
                continue
            lo_, hi = l[p0:f0].min(), h[p0:f0].max()
            fh, fw = h[f0:].max(), l[f0:].min()
            if hi == lo_:
                continue
            rt, dr = (hi - fw) / (hi - lo_), (c[-1] - c[f0]) / c[f0]
            if c[f0 - 1] / o[p0] >= 1.1 and rt <= .5 and fh <= hi * 1.02 and -.12 <= dr <= .01 and (fh - fw) / fh <= .1:
                add("Bull Flag", "up", p0, n - 1, [(f0, fh, n - 1, fh, 0), (f0, fw, n - 1, fw, 0), (p0, o[p0], f0 - 1, c[f0 - 1], 2)], fh + hi - lo_, 90 - 60 * rt)
                done = True
                break
        if done:
            break

    if not mir:  # cup and handle
        for d in (3, 4):
            if L < d or not (R[L - d].t == "H" and R[L - d + 1].t == "L" and R[L - d + 2].t == "H"):
                continue
            A, Bp, Cc = R[L - d], R[L - d + 1], R[L - d + 2]
            w = Cc.i - A.i
            if w <= 0:
                continue
            dp, hp, r = (A.p - Bp.p) / A.p, (Cc.p - l[Cc.i:].min()) / Cc.p, (Bp.i - A.i) / w
            if .12 <= dp <= .35 and abs(Cc.p - A.p) / A.p <= .05 and w >= 20 and .3 < r < .7 and 3 <= n - 1 - Cc.i <= w / 2 \
                    and .02 <= hp <= .12 and c[-1] > Bp.p + .5 * (A.p - Bp.p):
                arc = [Pv(round(A.i + w * j / 10), Bp.p + (A.p - Bp.p) * (2 * j / 10 - 1) ** 2, "") for j in range(11)]
                add("Cup & Handle", "up", A.i, n - 1, zz(arc) + [(A.i, A.p, n - 1, A.p, 1)], Cc.p + A.p - Bp.p, 90 - 300 * abs(Cc.p - A.p) / A.p)
                break
    return out


def chart_patterns(df, k):
    return core(df, k, 0) + core(mirror(df), k, 1)


def expect(p):
    if p["kind"] == "candle":
        return {"up": "Bullish; confirm with a higher close", "dn": "Bearish; confirm with a lower close", "ne": "Indecision; wait for the next candle"}[p["b"]]
    if p["b"] == "ne":
        return "Neutral; trade the breakout side"
    return f"{BL[p['b']]} bias; target {p['tg']:.0f}"


# ---------- on-demand indicators ----------
# Nothing below runs during a scan. app.py calls indicator() only for the chart being viewed and only
# for the indicators the user added. Each call returns a spec dict that app.py plots:
#   on_price: draw on the price panel (True) or in its own sub-panel (False)
#   lines: (name, Series, color, width, dash)   bars: (name, Series, color or Series of colors)
#   hl: (y, color, label) reference lines      bands: (y0, y1, color, label) shaded zones
#   yr: fixed y-range for sub-panels           msg: set when the indicator cannot be drawn
#   candles: (name, o, h, l, c) candlestick series drawn in the panel (HARSI)
#   draw: optional callable(fig, row) for sub-panels that fundamentals.py draws itself (EPS, Quarterly results)
EVENTS = "Events (E / D / S)"
VOL_PROFILE = "Volume profile (POC, value area)"
VP_PROFILES = ["Weekly", "Monthly"]
INDICATORS = {
    "Trend": ["20 EMA", "50 SMA", "200 SMA", "ADX (14)"],
    "Momentum": ["RSI (14)", "HARSI (14,7)", "MACD (12,26,9)", "Stochastic (14,3,3)"],
    "Volume": ["Volume + 20-bar avg", "OBV", "CMF (20)"],
    "Volatility": ["Bollinger Bands (20,2)", "ATR (14)"],
    "Key levels": ["Support / Resistance", "Fibonacci retracement", VOL_PROFILE],
    "Context": ["Relative strength vs Nifty 50", "Nifty 50 trend (50/200 SMA)", "India VIX"],
    "Fundamentals & events": [EVENTS, "EPS", "Quarterly results", "Key stats"],
}
# indicators drawn on top of the price chart; every other indicator gets its own panel below it (and can be moved up/down)
ON_PRICE = {"20 EMA", "50 SMA", "200 SMA", "Bollinger Bands (20,2)", "Support / Resistance", "Fibonacci retracement", VOL_PROFILE, EVENTS}
# "Fundamentals & events" items come from Yahoo (fundamentals.py), not from indicator(). Key stats is a card under the chart, not a panel.
FUND = {EVENTS, "EPS", "Quarterly results", "Key stats"}
CARD = {"Key stats"}
NO_PANEL = ON_PRICE | CARD  # everything that does not get its own sub-panel (so no up/down arrows)
REF = {"Relative strength vs Nifty 50": "^NSEI", "Nifty 50 trend (50/200 SMA)": "^NSEI", "India VIX": "^INDIAVIX"}
UP_C, DN_C, GR_C = "#13805a", "#c43d2f", "#888888"
TV_UP, TV_DN = "#26a69a", "#ef5350"  # TradingView's default candle colours (green / red)


# ---------- customisable settings ----------
# PARAMS[indicator] maps a setting id to a widget spec. app.py draws those widgets behind the gear button on each indicator and passes the
# chosen values back to indicator() as cfg. Every default below equals the value that used to be hard-coded, so an untouched indicator is unchanged.
p_int = lambda label, d, lo, hi: dict(t="int", label=label, d=d, lo=lo, hi=hi)
p_float = lambda label, d, lo, hi, step=.1: dict(t="float", label=label, d=d, lo=lo, hi=hi, step=step)
p_sel = lambda label, d, opts: dict(t="sel", label=label, d=d, opts=list(opts))
p_multi = lambda label, d, opts: dict(t="multi", label=label, d=d, opts=list(opts))
p_color = lambda label, d: dict(t="color", label=label, d=d)
MA_TYPES = ["EMA", "SMA"]
EVENT_KINDS = ["Earnings", "Dividend", "Split / bonus"]  # same names as fundamentals.EV
VP_PARTS = ["Histogram", "High-volume zones", "Low-volume gaps"]
_ob = lambda d: p_int("Overbought level", d, 50, 99)
_os = lambda d: p_int("Oversold level", d, 1, 50)
PARAMS = {
    "20 EMA": dict(kind=p_sel("Type", "EMA", MA_TYPES), n=p_int("Length", 20, 2, 500), color=p_color("Line colour", "#e08a00")),
    "50 SMA": dict(kind=p_sel("Type", "SMA", MA_TYPES), n=p_int("Length", 50, 2, 500), color=p_color("Line colour", "#2a6fdb")),
    "200 SMA": dict(kind=p_sel("Type", "SMA", MA_TYPES), n=p_int("Length", 200, 2, 500), color=p_color("Line colour", "#7a2fbf")),
    "ADX (14)": dict(n=p_int("Length", 14, 2, 100), level=p_int("Trend-strength line", 25, 5, 60)),
    "RSI (14)": dict(n=p_int("Length", 14, 2, 100), ob=_ob(70), os=_os(30)),
    "HARSI (14,7)": dict(n=p_int("RSI length (candles)", 14, 2, 100), smooth=p_int("Smoothing", 7, 1, 50), line=p_int("RSI line length", 7, 2, 100),
                         ob=_ob(70), os=_os(30)),
    "MACD (12,26,9)": dict(fast=p_int("Fast length", 12, 2, 100), slow=p_int("Slow length", 26, 3, 200), sig=p_int("Signal length", 9, 2, 100)),
    "Stochastic (14,3,3)": dict(n=p_int("%K length", 14, 2, 100), ks=p_int("%K smoothing", 3, 1, 20), d=p_int("%D smoothing", 3, 1, 20),
                                ob=_ob(80), os=_os(20)),
    "Volume + 20-bar avg": dict(n=p_int("Average length", 20, 2, 200)),
    "OBV": dict(n=p_int("Average length", 20, 2, 200)),
    "CMF (20)": dict(n=p_int("Length", 20, 2, 100)),
    "Bollinger Bands (20,2)": dict(n=p_int("Length", 20, 2, 200), mult=p_float("Std deviations", 2.0, .5, 5.0)),
    "ATR (14)": dict(n=p_int("Length", 14, 2, 100)),
    "Support / Resistance": dict(look=p_int("Look-back (bars)", 250, 50, 1000), k=p_int("Swing strength (bars each side)", 4, 2, 12),
                                 tol=p_float("Zone width (%)", 1.5, .3, 5.0), touches=p_int("Min touches", 2, 2, 8), per=p_int("Levels per side", 3, 1, 8)),
    "Fibonacci retracement": dict(look=p_int("Look-back (bars)", 250, 50, 1000), k=p_int("Swing strength (bars each side)", 4, 2, 12)),
    VOL_PROFILE: dict(main=p_sel("POC / value area / histogram from", "Weekly", VP_PROFILES), zones=p_multi("High-volume zones from", VP_PROFILES, VP_PROFILES),
                      weeks=p_int("Weekly look-back (weeks)", 52, 13, 156), months=p_int("Monthly look-back (months)", 36, 12, 60),
                      rows=p_int("Price rows", 50, 20, 120), va=p_int("Value area (% of volume)", 70, 50, 90),
                      hvn=p_float("High volume: at least (x average row)", 1.3, 1.0, 3.0), lvn=p_float("Low volume: at most (x average row)", .5, .1, .9),
                      show=p_multi("Show", VP_PARTS, VP_PARTS)),
    "Relative strength vs Nifty 50": dict(n=p_int("Average length", 20, 2, 200)),
    "Nifty 50 trend (50/200 SMA)": dict(fast=p_int("Short SMA", 50, 2, 300), slow=p_int("Long SMA", 200, 3, 500)),
    "India VIX": dict(n=p_int("Average length", 20, 2, 200)),
    EVENTS: dict(show=p_multi("Show", EVENT_KINDS, EVENT_KINDS)),
}
_LABEL = {  # how an indicator is named once its settings change (the defaults give back the original names)
    "20 EMA": lambda p: f"{p['n']} {p['kind']}", "50 SMA": lambda p: f"{p['n']} {p['kind']}", "200 SMA": lambda p: f"{p['n']} {p['kind']}",
    "ADX (14)": lambda p: f"ADX ({p['n']})", "RSI (14)": lambda p: f"RSI ({p['n']})", "HARSI (14,7)": lambda p: f"HARSI ({p['n']},{p['smooth']})",
    "MACD (12,26,9)": lambda p: f"MACD ({p['fast']},{p['slow']},{p['sig']})",
    "Stochastic (14,3,3)": lambda p: f"Stochastic ({p['n']},{p['ks']},{p['d']})", "Volume + 20-bar avg": lambda p: f"Volume + {p['n']}-bar avg",
    "CMF (20)": lambda p: f"CMF ({p['n']})", "Bollinger Bands (20,2)": lambda p: f"Bollinger Bands ({p['n']},{p['mult']:g})",
    "ATR (14)": lambda p: f"ATR ({p['n']})", "Nifty 50 trend (50/200 SMA)": lambda p: f"Nifty 50 trend ({p['fast']}/{p['slow']} SMA)",
}


def settings(name, over=None):
    """An indicator's settings: its defaults with the user's changes (over) on top."""
    over = over or {}
    return {k: over.get(k, sp["d"]) for k, sp in PARAMS.get(name, {}).items()}


def label(name, over=None):
    f = _LABEL.get(name)
    return f(settings(name, over)) if f else name


def _sp(on_price, title="", lines=(), bars=(), hl=(), bands=(), yr=None, msg=None, candles=()):
    return dict(on_price=on_price, title=title, lines=list(lines), bars=list(bars), hl=list(hl), bands=list(bands), yr=yr, msg=msg, candles=list(candles))


def _wilder(s, n=14):
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def _rsi(s, n=14):
    d = s.diff()
    return 100 - 100 / (1 + _wilder(d.clip(lower=0), n) / _wilder((-d).clip(lower=0), n))


def _harsi(o, h, l, c, n=14, smooth=7):
    """Heikin-Ashi candles of RSI (the TradingView HARSI): RSI is taken of the close, high and low; the candle's open is the previous bar's
    close RSI, its close is the average of the four values, and the displayed open is smoothed (prev open * smooth + prev close) / (smooth + 1)."""
    rc, rh, rl = _rsi(c, n), _rsi(h, n), _rsi(l, n)
    ro = rc.shift().fillna(rc)
    hi, lo = np.maximum(rh, rl), np.minimum(rh, rl)
    hc = (ro + hi + lo + rc) / 4
    ho = np.full(len(c), np.nan)
    for i in range(len(c)):
        if np.isnan(hc.iloc[i]):
            continue
        j = i - 1
        ho[i] = (ro.iloc[i] + rc.iloc[i]) / 2 if j < 0 or np.isnan(ho[j]) else (ho[j] * smooth + hc.iloc[j]) / (smooth + 1)
    ho = pd.Series(ho, index=c.index)
    return ho, np.maximum(hi, np.maximum(ho, hc)), np.minimum(lo, np.minimum(ho, hc)), hc


def _align(ref, idx):
    """Put a reference series (Nifty, VIX) on the stock's dates, carrying the last value over gaps."""
    r = ref.copy()
    if getattr(r.index, "tz", None) is not None:
        r.index = r.index.tz_localize(None)
    i2 = idx.tz_localize(None) if getattr(idx, "tz", None) is not None else idx
    return pd.Series(r.reindex(r.index.union(i2)).ffill().reindex(i2).values, index=idx)


def _levels(df, k=4, tol=.015, look=250, touches=2):
    """Support/resistance zones: swing pivots from the last `look` bars clustered within tol; zones need `touches`+ touches."""
    d = df.tail(look)
    pr = sorted(x.p for x in pivots(d.High.values.astype(float), d.Low.values.astype(float), k))
    groups = []
    for p in pr:
        if groups and p <= np.mean(groups[-1]) * (1 + tol):
            groups[-1].append(p)
        else:
            groups.append([p])
    out = []
    for g in groups:
        if len(g) >= touches:
            mid = (min(g) + max(g)) / 2
            out.append((min(min(g), mid * .997), max(max(g), mid * 1.003), len(g)))
    return out


def indicator(df, name, ref=None, start=None, cfg=None):
    """Compute one indicator on the full price frame df (Open/High/Low/Close/Volume).
    ref is a Close series for Nifty/VIX (context indicators); start is the first bar on screen (used to rebase RS);
    cfg holds the user's changes to the indicator's settings (see PARAMS), missing ones use the defaults."""
    o, h, l, c, v = df.Open, df.High, df.Low, df.Close, df.Volume
    P, lab = settings(name, cfg), label(name, cfg)

    # ----- trend -----
    if name in ("20 EMA", "50 SMA", "200 SMA"):
        n = int(P["n"])
        return _sp(True, lines=[(lab, c.ewm(span=n, adjust=False).mean() if P["kind"] == "EMA" else c.rolling(n).mean(), P["color"], 1.5, "solid")])
    if name == "ADX (14)":
        n = int(P["n"])
        up, dn = h.diff(), -l.diff()
        pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=c.index)
        mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=c.index)
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        atr = _wilder(tr, n)
        pdi, mdi = 100 * _wilder(pdm, n) / atr, 100 * _wilder(mdm, n) / atr
        adx = _wilder(100 * (pdi - mdi).abs() / (pdi + mdi), n)
        return _sp(False, "ADX", [("ADX", adx, "#222222", 2, "solid"), ("+DI", pdi, UP_C, 1, "solid"), ("-DI", mdi, DN_C, 1, "solid")],
                   hl=[(P["level"], GR_C, "")])

    # ----- momentum -----
    if name == "RSI (14)":
        return _sp(False, "RSI", [(lab, _rsi(c, int(P["n"])), "#7a2fbf", 1.5, "solid")], hl=[(P["os"], GR_C, ""), (50, GR_C, ""), (P["ob"], GR_C, "")], yr=[0, 100])
    if name == "HARSI (14,7)":
        ho, hh, hl_, hc = _harsi(o, h, l, c, int(P["n"]), int(P["smooth"]))
        return _sp(False, "HARSI", [(f"RSI ({P['line']})", _rsi(c, int(P["line"])), "#7a2fbf", 1.2, "solid")], candles=[(lab, ho, hh, hl_, hc)],
                   hl=[(P["os"], GR_C, ""), (50, GR_C, ""), (P["ob"], GR_C, "")], yr=[0, 100])
    if name == "MACD (12,26,9)":
        if P["fast"] >= P["slow"]:
            return _sp(False, msg="the fast length must be shorter than the slow length")
        m = c.ewm(span=int(P["fast"]), adjust=False).mean() - c.ewm(span=int(P["slow"]), adjust=False).mean()
        sg = m.ewm(span=int(P["sig"]), adjust=False).mean()
        hist = m - sg
        hc = pd.Series(np.where(hist >= 0, UP_C, DN_C), index=hist.index)
        return _sp(False, "MACD", [("MACD", m, "#2a6fdb", 1.5, "solid"), ("Signal", sg, "#e08a00", 1.5, "solid")],
                   bars=[("Histogram", hist, hc)], hl=[(0, GR_C, "")])
    if name == "Stochastic (14,3,3)":
        ll, hh = l.rolling(int(P["n"])).min(), h.rolling(int(P["n"])).max()
        kk = (100 * (c - ll) / (hh - ll).replace(0, np.nan)).rolling(int(P["ks"])).mean()
        return _sp(False, "Stoch", [("%K", kk, "#2a6fdb", 1.5, "solid"), ("%D", kk.rolling(int(P["d"])).mean(), "#e08a00", 1.5, "solid")],
                   hl=[(P["os"], GR_C, ""), (P["ob"], GR_C, "")], yr=[0, 100])

    # ----- volume -----
    if name == "Volume + 20-bar avg":
        vc = pd.Series(np.where(c >= o, UP_C, DN_C), index=c.index)
        return _sp(False, "Volume", [(f"Vol avg ({P['n']})", v.rolling(int(P["n"])).mean(), "#222222", 1.5, "solid")], bars=[("Volume", v, vc)])
    if name == "OBV":
        obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
        return _sp(False, "OBV", [("OBV", obv, "#2a6fdb", 1.5, "solid"), (f"OBV avg ({P['n']})", obv.rolling(int(P["n"])).mean(), "#e08a00", 1, "solid")])
    if name == "CMF (20)":
        mfv = (((c - l) - (h - c)) / (h - l).replace(0, np.nan)).fillna(0) * v
        n = int(P["n"])
        cmf = mfv.rolling(n).sum() / v.rolling(n).sum().replace(0, np.nan)
        return _sp(False, "CMF", [(lab, cmf, "#2a6fdb", 1.5, "solid")], hl=[(0, GR_C, "")])

    # ----- volatility -----
    if name == "Bollinger Bands (20,2)":
        n, m = int(P["n"]), float(P["mult"])
        mid, sd = c.rolling(n).mean(), c.rolling(n).std(ddof=0)
        return _sp(True, lines=[(f"BB upper ({n},{m:g})", mid + m * sd, "#2a6fdb", 1, "dash"), (f"BB mid ({n})", mid, "#888888", 1, "solid"),
                                (f"BB lower ({n},{m:g})", mid - m * sd, "#2a6fdb", 1, "dash")])
    if name == "ATR (14)":
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        return _sp(False, "ATR", [(lab, _wilder(tr, int(P["n"])), "#c0562a", 1.5, "solid")])

    # ----- key levels (drawn on the price panel) -----
    if name == "Support / Resistance":
        z, last = _levels(df, int(P["k"]), P["tol"] / 100, int(P["look"]), int(P["touches"])), float(c.iloc[-1])
        mid = lambda x: (x[0] + x[1]) / 2
        sup = sorted([x for x in z if mid(x) < last], key=lambda x: last - mid(x))[:int(P["per"])]
        res = sorted([x for x in z if mid(x) >= last], key=lambda x: mid(x) - last)[:int(P["per"])]
        if not sup and not res:
            return _sp(True, msg="no repeated swing levels found in the recent history")
        return _sp(True, bands=[(a, b, UP_C, f"Support · {n} touches") for a, b, n in sup] + [(a, b, DN_C, f"Resistance · {n} touches") for a, b, n in res])
    if name == "Fibonacci retracement":
        d = df.tail(int(P["look"]))
        pv = pivots(d.High.values.astype(float), d.Low.values.astype(float), int(P["k"]))
        if len(pv) < 2:
            return _sp(True, msg="no clear swing high/low found in the recent history")
        a, b = pv[-2], pv[-1]
        hi, lo = max(a.p, b.p), min(a.p, b.p)
        rise = b.t == "H"  # last swing was up, so retracements are measured down from the high
        key = (.382, .5, .618)
        return _sp(True, hl=[(hi - r * (hi - lo) if rise else lo + r * (hi - lo), "#d98b00" if r in key else GR_C,
                              f"Fib {r * 100:.1f}% · {hi - r * (hi - lo) if rise else lo + r * (hi - lo):.0f}")
                             for r in (0, .236, .382, .5, .618, .786, 1)])

    # ----- context (need Nifty / VIX data) -----
    if name in REF:
        if ref is None:
            return _sp(False, msg="could not download the reference data (%s)" % REF[name])
        rf = _align(ref, c.index)
        if name == "Relative strength vs Nifty 50":
            r = c / rf
            rs = r.loc[start:].dropna() if start is not None else r.dropna()
            base = (rs if len(rs) else r.dropna()).iloc[0]
            return _sp(False, "RS vs Nifty", [("RS (rebased 100)", r / base * 100, "#2a6fdb", 1.5, "solid"),
                                              (f"RS avg ({P['n']})", r.rolling(int(P["n"])).mean() / base * 100, "#e08a00", 1, "solid")], hl=[(100, GR_C, "")])
        if name == "Nifty 50 trend (50/200 SMA)":
            return _sp(False, "Nifty 50", [("Nifty 50", rf, "#222222", 1.5, "solid"), (f"Nifty SMA {P['fast']}", rf.rolling(int(P["fast"])).mean(), "#2a6fdb", 1.2, "solid"),
                                           (f"Nifty SMA {P['slow']}", rf.rolling(int(P["slow"])).mean(), "#7a2fbf", 1.2, "solid")])
        return _sp(False, "India VIX", [("India VIX", rf, "#c43d2f", 1.5, "solid"), (f"VIX avg ({P['n']})", rf.rolling(int(P["n"])).mean(), "#222222", 1, "solid")])

    return _sp(True, msg="unknown indicator")


# ---------- volume profile ----------
# Volume-by-price from the daily Yahoo OHLCV the app already downloads: POC, value area, high / low volume zones.
# APPROXIMATE: daily bars do not say at which prices the volume traded, so each day's volume is spread evenly across its
# low-high range. There is no buy / sell split. Like the indicators above, it only runs when it is added to a chart.
# profile name -> (setting that holds its look-back, pandas DateOffset unit, zone fill, text colour)
# The zone colours are deliberately not the green / red of Support / Resistance, so an overlap of the two is easy to see.
_VP_STYLE = {"Weekly": ("weeks", "weeks", "#e08a00", "#9a5f00"), "Monthly": ("months", "months", "#7a2fbf", "#5b218f")}
VP_TAG = "vp"  # name on the shapes that app.py's y-axis refit script must ignore (otherwise the histogram would squash the candles)
VP_HIST_W = .28  # the longest histogram row, as a share of the chart width


# ----- volume profile: calculation
def vp_profile(d, rows=50):
    """Volume per price row for the daily bars d. Returns (edges, vol): rows + 1 price edges and the volume in each row, or None."""
    d = d[["High", "Low", "Volume"]].dropna()
    d = d[d.Volume > 0]
    if d.empty:
        return None
    h, l, v = (d[x].to_numpy(dtype=float) for x in ["High", "Low", "Volume"])
    bot, top = l.min(), h.max()
    if not top > bot:
        return None
    edges = np.linspace(bot, top, rows + 1)
    rng = h - l
    # share of each bar's range that falls in each row (bars x rows)
    part = np.clip(np.minimum(h[:, None], edges[None, 1:]) - np.maximum(l[:, None], edges[None, :-1]), 0, None)
    share = np.divide(part, rng[:, None], out=np.zeros_like(part), where=rng[:, None] > 0)
    flat = np.flatnonzero(rng <= 0)  # a bar with a single price puts all its volume in that price's row
    share[flat, np.clip(np.searchsorted(edges, l[flat], side="right") - 1, 0, rows - 1)] = 1.0
    return edges, v @ share


def vp_value_area(vol, pct=.70):
    """(first row, last row, POC row). Starts at the busiest row and keeps adding the busier neighbour until pct of all volume is inside."""
    poc = int(np.argmax(vol))
    a = b = poc
    total, got = vol.sum(), vol[poc]
    while got < pct * total - 1e-9 and (a > 0 or b < len(vol) - 1):
        below = vol[a - 1] if a > 0 else -1.0
        above = vol[b + 1] if b < len(vol) - 1 else -1.0
        if above >= below:
            b += 1
            got += above
        else:
            a -= 1
            got += below
    return a, b, poc


def _vp_runs(mask):
    """(first, last) row of each unbroken stretch of True."""
    i = np.flatnonzero(mask)
    if not len(i):
        return []
    cut = np.flatnonzero(np.diff(i) > 1) + 1
    return [(int(g[0]), int(g[-1])) for g in np.split(i, cut)]


def vp_nodes(vol, hi_x=1.3, lo_x=.5):
    """High- and low-volume rows. Volumes are lightly smoothed (3 rows) so one odd row does not make or split a zone, then
    compared with the average row. Returns two boolean arrays (high, low)."""
    p = np.pad(vol, 1, mode="edge")
    sm = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    avg = vol.mean()
    return sm >= hi_x * avg, sm <= lo_x * avg


def vp_build(daily, kind, cfg):
    """One profile (Weekly or Monthly look-back) as a dict, or None when there is no usable volume in the window."""
    key, unit, _, _ = _VP_STYLE[kind]
    span = int(cfg[key])
    start = daily.index[-1] - pd.DateOffset(**{unit: span})
    d = daily[daily.index > start]
    res = vp_profile(d, int(cfg["rows"]))
    if res is None:
        return None
    edges, vol = res
    a, b, poc = vp_value_area(vol, cfg["va"] / 100)
    high, low = vp_nodes(vol, cfg["hvn"], cfg["lvn"])
    zone = lambda r: (float(edges[r[0]]), float(edges[r[1] + 1]))
    hv = [zone(r) for r in _vp_runs(high)]
    lv = [zone(r) for r in _vp_runs(low)]
    gaps = [zone(r) for r in _vp_runs(low) if r[0] > 0 and r[1] < len(vol) - 1]  # thin areas with traded prices on both sides
    return dict(kind=kind, span=span, unit=unit, edges=edges, vol=vol, poc=float((edges[poc] + edges[poc + 1]) / 2),
                val=float(edges[a]), vah=float(edges[b + 1]), va_rows=(a, b), poc_row=poc, high=high, low=low, hv=hv, lv=lv, gaps=gaps,
                short=daily.index[0] > start + pd.Timedelta(days=10), first=d.index[0])


# ----- volume profile: context for the selected pattern
def _vp_rs(x):
    return f"Rs {x:,.1f}"


def _vp_zr(z):
    return f"Rs {z[0]:,.1f}–{z[1]:,.1f}"


def _vp_overlap(zones, a, b):
    return sum(max(0.0, min(z1, b) - max(z0, a)) for z0, z1 in zones)


def _vp_ahead(pr, last, up, target):
    """What lies between the latest close and higher (up=True) or lower prices in one profile."""
    inside = next((z for z in pr["hv"] if z[0] <= last <= z[1]), None)
    here = next((z for z in pr["lv"] if z[0] <= last <= z[1]), None)
    side = sorted((z for z in pr["hv"] if (z[0] > last if up else z[1] < last)), key=lambda z: z[0] if up else -z[1])
    nxt = side[0] if side else None
    edge = None if nxt is None else (nxt[0] if up else nxt[1])  # the side of the next zone that price reaches first
    top, bot = float(pr["edges"][-1]), float(pr["edges"][0])
    word = "above" if up else "below"
    bits = []
    if inside:
        bits.append(f"price is **inside a high-volume zone** ({_vp_zr(inside)}), where moves often slow down or chop")
    elif here:
        bits.append(f"price is in a **low-volume area** ({_vp_zr(here)}), where there is little traded history to slow it")
    reach = edge if edge is not None else (top if up else bot)
    thin = [(max(z[0], min(last, reach)), min(z[1], max(last, reach))) for z in pr["lv"]]
    thin = [z for z in thin if z[1] > z[0]]
    if thin and not here:
        z = min(thin, key=lambda z: z[0] if up else -z[1])
        bits.append(f"a **low-volume gap** lies {word} at {_vp_zr(z)}")
    if nxt:
        clear = "" if thin or here else ", with no low-volume gap before it"
        bits.append(f"the next high-volume zone {word} is {_vp_zr(nxt)}, {abs(edge / last - 1) * 100:.1f}% away{clear}")
    elif (last >= top) if up else (last <= bot):
        bits.append(f"price is {'at or above the highest' if up else 'at or below the lowest'} price in this window, so there is no volume history {word}")
    else:
        bits.append(f"there is no further high-volume zone {word} in this window")
    if target:
        if (target <= last) if up else (target >= last):
            bits.append(f"the pattern target {_vp_rs(target)} has already been reached")
        else:
            a, b = sorted((last, target))
            size = b - a
            fh, fl = _vp_overlap(pr["hv"], a, b) / size, _vp_overlap(pr["lv"], a, b) / size
            out = max(0.0, b - max(a, top)) / size if up else max(0.0, min(b, bot) - a) / size
            txt = f"of the price range to the target {_vp_rs(target)}, {fh * 100:.0f}% is high-volume and {fl * 100:.0f}% low-volume"
            if out > .005:
                txt += f" ({out * 100:.0f}% is outside the prices traded in this window)"
            bits.append(txt)
    return f"**{pr['kind']}**, looking {word}: " + "; ".join(bits) + "."


def vp_context(profiles, last, p):
    """Readable lines on the room ahead of the selected pattern p. A bullish pattern looks up, a bearish one down, a neutral one both ways."""
    ways = {"up": [True], "dn": [False]}.get(p["b"], [True, False])
    return [_vp_ahead(pr, last, up, p.get("tg") if p["b"] != "ne" else None) for pr in profiles for up in ways]


# ----- volume profile: chart
def _vp_hist(fig, row, pr):
    """Horizontal volume-by-price bars along the left edge of the price panel. Drawn as shapes: x is a share of the width, so they stay
    put while the chart is panned."""
    a, b = pr["va_rows"]
    peak = pr["vol"].max()
    shapes = []
    for i, v in enumerate(pr["vol"]):
        if v <= 0:
            continue
        y0, y1 = float(pr["edges"][i]), float(pr["edges"][i + 1])
        gap = (y1 - y0) * .08
        colr, op = ("#d6336c", .75) if i == pr["poc_row"] else (("#2a6fdb", .38) if a <= i <= b else ("#888888", .28))
        shapes.append(dict(type="rect", xref="x domain", yref="y" if row == 1 else f"y{row}", x0=0, x1=float(VP_HIST_W * v / peak),
                           y0=y0 + gap, y1=y1 - gap, fillcolor=colr, opacity=op, line=dict(width=0), layer="below", name=VP_TAG))
    fig.update_layout(shapes=list(fig.layout.shapes) + shapes)


def _vp_draw(fig, row, main, profiles, cfg, last):
    show = cfg["show"]
    if "Histogram" in show:
        _vp_hist(fig, row, main)
    if "Low-volume gaps" in show:
        for y0, y1 in main["gaps"]:
            fig.add_shape(type="rect", xref="x domain", yref="y", x0=0, x1=1, y0=y0, y1=y1, fillcolor="#888888", opacity=.09, line_width=0,
                          layer="below", name=VP_TAG)
    if "High-volume zones" in show:
        for pr in profiles:
            _, _, fill, ink = _VP_STYLE[pr["kind"]]
            for y0, y1 in pr["hv"]:
                role = "support" if y1 < last else "resistance" if y0 > last else "price inside"
                fig.add_hrect(y0=y0, y1=y1, fillcolor=fill, opacity=.13, line=dict(width=1, color=fill, dash="dot"), layer="below",
                              annotation_text=f"{pr['kind']} high volume · {role}", annotation_font=dict(size=10, color=ink),
                              annotation_position="top right" if pr["kind"] == "Weekly" else "bottom right", row=row, col=1)
    tag = main["kind"][0]  # W or M
    for key, lab, colr, w, dash in (("poc", "POC", "#d6336c", 1.8, "solid"), ("vah", "VAH", "#2a6fdb", 1.2, "dash"), ("val", "VAL", "#2a6fdb", 1.2, "dash")):
        fig.add_hline(y=main[key], line=dict(color=colr, width=w, dash=dash), annotation_text=f"{tag} {lab} {main[key]:,.1f}",
                      annotation_position="top left", annotation_font=dict(size=10, color=colr), row=row, col=1)


def vp_spec(daily, cfg, p):
    """Same dict shape as patterns.indicator() returns (an overlay on the price panel that draws itself), plus 'summary': the text shown
    under the chart. daily is the stock's full daily OHLCV, whatever timeframe the chart shows. cfg is patterns.settings(VOL_PROFILE, ...)."""
    base = dict(on_price=True, title="", lines=[], bars=[], hl=[], bands=[], yr=None, msg=None, draw=None, summary=None)
    wanted = [k for k in VP_PROFILES if k == cfg["main"] or k in cfg["zones"]]
    built = {k: vp_build(daily, k, cfg) for k in wanted}
    main = built.get(cfg["main"])
    if main is None:
        return dict(base, msg="no traded volume in the look-back window")
    zoned = [built[k] for k in VP_PROFILES if k in cfg["zones"] and built.get(k)]
    shown = [main] + [pr for pr in zoned if pr is not main]
    last = float(daily.Close.iloc[-1])
    levels = []
    for pr in sorted(shown, key=lambda x: VP_PROFILES.index(x["kind"])):
        since = f" (history starts {pr['first']:%d %b %Y}, shorter than the look-back)" if pr["short"] else ""
        hv = ", ".join(_vp_zr(z) for z in pr["hv"]) or "none"
        levels.append(f"**{pr['kind']} profile**, last {pr['span']} {pr['unit']}{since}: POC {_vp_rs(pr['poc'])} · value area "
                      f"{_vp_zr((pr['val'], pr['vah']))} ({cfg['va']}%) · high-volume zones: {hv}")
    summary = dict(last=last, levels=levels, ahead=vp_context(sorted(shown, key=lambda x: VP_PROFILES.index(x["kind"])), last, p))
    return dict(base, summary=summary, draw=lambda fig, row: _vp_draw(fig, row, main, zoned, cfg, last))


# ---------- auto analyze ----------
# A rule-based trade plan for the selected stock, following cheatsheet.md. It only runs when "Auto analyze" is pressed.
# - The SCORE (0-100) counts how many independent confirmations agree. It is NOT a probability of winning. The weights are a judgement call made
#   from the cheatsheet, not fitted to data; an_replay() is how to check whether higher scores really did better.
# - HARD RULES (2:1 reward-to-risk, room under resistance, stop width, results date, ...) override the score.
# - The plan (trigger, stop, target) is fixed from the bars available when the signal appeared, so later prices cannot rewrite it.
# - Indicators use their standard settings (not the chart's customised ones), so scores stay comparable between stocks and with the replay.
# - Long (buy) side only, like the cheatsheet.
AN_WEIGHTS = {  # family -> {check: points}. Related indicators share one family, so they cannot pile up as if they were independent. Total 100.
    "Trend": {"above50": 4, "above200": 5, "ma_stack": 3, "ma_slope": 2, "structure": 4, "adx": 3, "higher_tf": 4},
    "Momentum": {"rsi": 6, "macd": 6, "stoch_harsi": 3},
    "Volume": {"breakout_vol": 8, "obv": 6, "cmf": 6},
    "Structure": {"pattern": 6, "room": 8, "support": 6},
    "Context": {"nifty": 8, "rs": 8, "vix": 4},
}
AN_TF = {  # per timeframe: bars a signal stays open for its trigger, bars to hold before giving up, widest stop allowed (% of entry)
    "Daily": dict(valid_candle=3, valid_chart=10, hold_candle=20, hold_chart=40, max_stop=8.0, unit="trading day"),
    "Weekly": dict(valid_candle=3, valid_chart=8, hold_candle=12, hold_chart=26, max_stop=15.0, unit="week"),
    "Monthly": dict(valid_candle=2, valid_chart=4, hold_candle=6, hold_chart=12, max_stop=25.0, unit="month"),
}
AN_MIN_RR, AN_MIN_SCORE, AN_STRONG = 2.0, 55, 70
AN_RESULTS_DAYS = 14  # wait if quarterly results are due within this many calendar days
AN_EXTENDED = 3.0  # wait if price is more than this many ATRs above the 20 EMA
AN_BANDS = [("below 55", 0, AN_MIN_SCORE), ("55 to 69", AN_MIN_SCORE, AN_STRONG), ("70 and above", AN_STRONG, 101)]


def an_resample(daily, tf):
    if tf == "Daily":
        return daily
    try:
        r = daily.resample("W-FRI" if tf == "Weekly" else "ME")
    except ValueError:  # older pandas
        r = daily.resample("W-FRI" if tf == "Weekly" else "M")
    return r.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()


def an_completed(frame, now):
    """How many bars of frame have closed. now is Indian time; NSE closes 15:30, with 15 minutes allowed for the data to settle."""
    if not len(frame):
        return 0
    last = frame.index[-1].date()
    still_open = last > now.date() or (last == now.date() and (now.hour, now.minute) < (15, 45))
    return len(frame) - 1 if still_open else len(frame)


def an_features(full, daily, tf, nifty=None, vix=None):
    """Every indicator the score uses, one row per bar of the trade timeframe. All are backward-looking: a row never uses later bars,
    which is what lets the replay reuse them. nifty / vix are DAILY close series (or None)."""
    c = full.Close
    line = lambda name, i=0: indicator(full, name)["lines"][i][1]
    f = pd.DataFrame(index=full.index)
    dc = daily.Close
    s50, s200 = dc.rolling(50).mean(), dc.rolling(200).mean()
    f["sma50"], f["sma200"] = _align(s50, full.index), _align(s200, full.index)
    f["sma50_prev"] = _align(s50.shift(20), full.index)
    f["ema20"] = line("20 EMA")
    f["adx"], f["pdi"], f["mdi"] = line("ADX (14)", 0), line("ADX (14)", 1), line("ADX (14)", 2)
    f["rsi"] = _rsi(c, 14)
    macd = indicator(full, "MACD (12,26,9)")
    f["hist"] = macd["bars"][0][1]
    f["hist_prev"] = f["hist"].shift()
    f["rsi_prev"] = f["rsi"].shift()
    f["k"], f["d"] = line("Stochastic (14,3,3)", 0), line("Stochastic (14,3,3)", 1)
    ho, _, _, hc = _harsi(full.Open, full.High, full.Low, c)
    f["harsi_up"] = (hc >= ho).where(ho.notna()).astype(float)
    f["vol_ratio"] = full.Volume / full.Volume.shift().rolling(20).mean()  # against the 20 bars BEFORE this one
    f["vol_avg"] = full.Volume.rolling(20).mean()
    f["obv"], f["obv_avg"] = line("OBV", 0), line("OBV", 1)
    f["cmf"] = line("CMF (20)")
    f["atr"] = line("ATR (14)")
    mid, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    f["bb_width"] = 4 * sd / mid
    f["bb_rank"] = f["bb_width"].rolling(120, min_periods=60).rank(pct=True)
    # higher timeframe: weekly 20 EMA for daily signals, 10-month average for weekly ones; only finished weeks / months are used
    higher = {"Daily": "Weekly", "Weekly": "Monthly"}.get(tf)
    f["higher_ok"] = np.nan
    if higher:
        h = an_resample(daily, higher).Close
        avg = h.ewm(span=20, adjust=False, min_periods=20).mean() if higher == "Weekly" else h.rolling(10).mean()
        ok = ((h > avg) & (avg > avg.shift())).astype(float).where(avg.shift().notna())
        f["higher_ok"] = _align(ok.dropna(), full.index) if ok.notna().any() else np.nan
    f["nifty_pts"] = f["rs_ok"] = f["vix_ok"] = np.nan
    if nifty is not None and len(nifty) > 200:
        a, b = nifty.rolling(50).mean(), nifty.rolling(200).mean()
        pts = (0.5 * (nifty > a) + 0.5 * (nifty > b)).where(b.notna())
        f["nifty_pts"] = _align(pts.dropna(), full.index)
        rs = c / _align(nifty, full.index)
        f["rs_ok"] = (rs > rs.rolling(20).mean()).astype(float).where(rs.rolling(20).mean().notna())
    if vix is not None and len(vix) > 20:
        avg = vix.rolling(20).mean()
        f["vix_ok"] = _align((vix <= avg).astype(float).where(avg.notna()).dropna(), full.index)
    return f


def _an_line(seg, i):
    i1, p1, i2, p2, _ = seg
    return p2 if i2 == i1 else p1 + (p2 - p1) * (i - i1) / (i2 - i1)


def an_trigger(full, p):
    """(level(bar), description). The price a bar must CLOSE above before there is an entry."""
    if p["kind"] == "candle":
        hi = float(full.High.iloc[p["s"]:p["e"] + 1].max())
        return (lambda i: hi), "the high of the candle pattern"
    dashed = [x for x in p["ln"] if x[4] == 1]
    if dashed:
        return (lambda i: _an_line(dashed[0], i)), "the pattern's neckline / rim"
    solid = [x for x in p["ln"] if x[4] == 0]
    if solid:
        upper = max(solid, key=lambda x: x[3])
        return (lambda i: _an_line(upper, i)), "the pattern's upper line"
    hi = float(full.High.iloc[p["s"]:p["e"] + 1].max())
    return (lambda i: hi), "the pattern high"


def _an_swing_low(full, p, r):
    """The price below which the pattern idea is wrong, using bars up to r."""
    if p["kind"] == "candle":
        return float(full.Low.iloc[p["s"]:p["e"] + 1].min()), "the candle pattern's low"
    if p["n"] in ("Double Bottom", "Inverse Head & Shoulders"):
        return float(full.Low.iloc[p["e"]]), "the second low" if p["n"] == "Double Bottom" else "the right shoulder"
    solid = [x for x in p["ln"] if x[4] == 0]
    if len(solid) > 1:
        return float(min(_an_line(x, r) for x in solid)), "the pattern's lower line"
    return float(full.Low.iloc[max(0, r - 9):r + 1].min()), "the low of the last 10 bars (the handle)"


def _an_map(full, daily_upto, r):
    """Price levels known at bar r: (resistance, support) as lists of (low, high, name). Uses the app's Support / Resistance, volume profile,
    Fibonacci and 52-week high."""
    d = full.iloc[max(0, r - 249):r + 1]
    zones = [(a, b, f"support / resistance zone ({n} touches)") for a, b, n in _levels(d)]
    cfg = settings(VOL_PROFILE)
    pocs = []
    for kind in VP_PROFILES:
        pr = vp_build(daily_upto, kind, cfg)
        if pr:
            zones += [(a, b, f"{kind.lower()} high-volume zone") for a, b in pr["hv"]]
            pocs.append((pr["poc"], pr["poc"], f"{kind.lower()} POC"))
    hi52 = float(daily_upto.High.tail(252).max())
    extra = [(hi52, hi52, "52-week high")]
    fib = []
    pv = pivots(d.High.values.astype(float), d.Low.values.astype(float), 4)
    if len(pv) > 1 and pv[-1].t == "H":
        lo, hi = sorted((pv[-2].p, pv[-1].p))
        fib = [(hi - x * (hi - lo),) * 2 + (f"Fib {x * 100:.1f}%",) for x in (.382, .5, .618)]
    return zones + extra, zones + pocs + fib


def an_geometry(full, daily, feats, p, tf, r):
    """Trigger, stop, targets and the highest sensible buy price, using only bars up to r (the bar on which the signal was known)."""
    atr = float(feats.atr.iloc[r])
    if not np.isfinite(atr) or atr <= 0:
        return None
    base_level, level_what = an_trigger(full, p)
    upto = daily[daily.index <= full.index[r]]
    resist, support = _an_map(full, upto, r)
    # Resistance starting within half an ATR of the trigger is the same barrier the breakout has to clear, not a separate obstacle after it:
    # raise the trigger to the top of that zone (by 1 ATR at most), so the close has to get through all of it.
    trig0 = trig = float(base_level(r))
    cleared = []
    for z in sorted(resist, key=lambda z: z[0]):
        if z[0] <= trig + .5 * atr and trig < z[1] <= trig0 + atr:
            trig = float(z[1])
            cleared.append("the " + z[2])
    if cleared:
        level_what += f", raised to also clear {' and '.join(dict.fromkeys(cleared))} just above it"
    lift = trig - trig0
    level = lambda i: base_level(i) + lift
    entry = trig + .1 * atr
    low, low_what = _an_swing_low(full, p, r)
    stop, stop_why = low - .25 * atr, f"just below {low_what}"
    if entry - stop < atr:
        stop, stop_why = entry - 1.5 * atr, f"1.5 x ATR below entry ({low_what} is so close that normal noise would hit it)"
    elif entry - stop > 3 * atr:
        stop, stop_why = entry - 2 * atr, f"2 x ATR below entry ({low_what} is more than 3 ATR away)"
    risk = entry - stop
    if risk <= 0 or stop <= 0:
        return None
    above = sorted((z for z in resist if z[0] > entry), key=lambda z: z[0])
    inside = [z for z in resist if z[0] <= entry < z[1] - .25 * atr]
    first = above[0] if above else None
    room = None if first is None else (first[0] - entry) / risk
    tg = p.get("tg")
    if tg and tg > entry:
        target, target_why = float(tg), "the pattern's measured-move target"
    else:
        far = next((z for z in above if (z[0] - entry) / risk >= AN_MIN_RR), None)
        if far:
            target, target_why = float(far[0]), f"the first {far[2]} that pays at least {AN_MIN_RR:g}:1"
        elif not above:
            target, target_why = entry + AN_MIN_RR * risk, f"a {AN_MIN_RR:g}:1 projection (no resistance found above, so no chart level to aim at)"
        else:
            target, target_why = None, ""
    t1 = first if (first is not None and target is not None and room >= 1 and first[0] < target - 1e-9) else None
    rr = None if target is None else (target - entry) / risk
    # With no target, rr is None and the plan is ruled out. The scan table still wants a number: the reward to the highest chart level above
    # entry, i.e. the best this chart offers (always under AN_MIN_RR here, or there would be a target).
    rr_best = rr if rr is not None else ((max(z[0] for z in above) - entry) / risk if above else None)
    max_buy = None if target is None else min(trig + .5 * atr, (target + AN_MIN_RR * stop) / (1 + AN_MIN_RR))
    lo_s = stop - .5 * atr
    held = [z for z in support if z[1] >= lo_s and z[0] <= entry and (z[0] + z[1]) / 2 < entry]
    for key, name in (("ema20", "20 EMA"), ("sma50", "50 SMA")):
        v = float(feats[key].iloc[r])
        if lo_s <= v < entry:
            held.append((v, v, name))
    fails = []
    if target is None:
        fails.append(f"No chart level gives {AN_MIN_RR:g}:1 reward-to-risk; resistance sits in the way.")
    elif rr < AN_MIN_RR - 1e-9:
        fails.append(f"Reward-to-risk is only {rr:.1f}:1 (at least {AN_MIN_RR:g}:1 is required).")
    if room is not None and room < 1:
        fails.append(f"Resistance is too close: the {first[2]} at Rs {first[0]:,.1f} leaves {room:.1f}R of room (R = the amount risked).")
    if risk / entry * 100 > AN_TF[tf]["max_stop"]:
        fails.append(f"The stop is {risk / entry * 100:.1f}% away, wider than the {AN_TF[tf]['max_stop']:g}% limit for {tf} signals.")
    # Two different "wrong" prices: before entry, the idea is cancelled only if the PATTERN breaks (a close below its low); the stop is where a
    # bought position is sold. They differ when the pattern's low is far away and the stop had to be pulled closer.
    cancel, cancel_what = float(low - .25 * atr), low_what
    return dict(level=level, level_what=level_what, trigger=trig, entry=entry, stop=float(stop), stop_why=stop_why, cancel=cancel,
                cancel_what=cancel_what, risk=risk, atr=atr,
                target=target, target_why=target_why, t1=None if t1 is None else (float(t1[0]), t1[2]), rr=rr, rr_best=rr_best, max_buy=max_buy,
                first=first, above=above, room=room, inside=inside, held=held, fails=fails)


def an_score(full, feats, p, geo, a, breakout=None):
    """The checks at bar a. breakout is the bar that closed above the trigger (None while waiting: its volume cannot be judged yet, so that
    check is left out of the total instead of counting against the setup). Returns (score, items, family -> % or None, coverage %)."""
    x = feats.iloc[a]
    c = float(full.Close.iloc[a])
    have = lambda *v: all(pd.notna(q) for q in v)
    out = {}

    def put(key, value, text):
        out[key] = (None if value is None else float(value), text)

    put("above50", c > x.sma50 if have(x.sma50) else None, "Close above the 50-day SMA")
    put("above200", c > x.sma200 if have(x.sma200) else None, "Close above the 200-day SMA")
    put("ma_stack", x.sma50 > x.sma200 if have(x.sma50, x.sma200) else None, "50-day SMA above the 200-day SMA")
    put("ma_slope", x.sma50 > x.sma50_prev if have(x.sma50, x.sma50_prev) else None, "50-day SMA rising")
    d = full.iloc[max(0, a - 119):a + 1]
    pv = pivots(d.High.values.astype(float), d.Low.values.astype(float), 4)
    hs, ls = [q.p for q in pv if q.t == "H"][-2:], [q.p for q in pv if q.t == "L"][-2:]
    put("structure", ((hs[1] > hs[0]) + (ls[1] > ls[0])) / 2 if len(hs) == 2 and len(ls) == 2 else None,
        "Higher swing highs and higher swing lows (half marks for one of the two)")
    put("adx", x.adx >= 20 and x.pdi > x.mdi if have(x.adx) else None,
        f"ADX {x.adx:.0f}: at least 20 with +DI above -DI" if have(x.adx) else "ADX")
    put("higher_tf", x.higher_ok if have(x.higher_ok) else None, "Higher timeframe is in an uptrend (above a rising average)")
    if have(x.rsi, x.rsi_prev):
        dip = 40 <= x.rsi < 50 and x.rsi > x.rsi_prev and have(x.sma200) and c > x.sma200
        put("rsi", 1 if 50 <= x.rsi <= 70 or dip else .5 if 70 < x.rsi <= 80 else 0,
            f"RSI {x.rsi:.0f}: 50 to 70, or turning up from 40 to 50 in an uptrend (half marks at 70 to 80)")
    else:
        put("rsi", None, "RSI")
    put("macd", .5 * (x["hist"] > 0) + .5 * (x["hist"] > x.hist_prev) if have(x["hist"], x.hist_prev) else None,
        "MACD histogram above zero (half) and rising (half)")
    put("stoch_harsi", .5 * (x.k > x.d) + .5 * x.harsi_up if have(x.k, x.d, x.harsi_up) else None,
        "Stochastic %K above %D (half) and a green HARSI candle (half)")
    if breakout is None:
        put("breakout_vol", None, "Breakout volume at least 1.5 x average (judged once price breaks out)")
    else:
        v = feats.vol_ratio.iloc[breakout]
        put("breakout_vol", (1 if v >= 1.5 else .4 if v >= 1 else 0) if pd.notna(v) else None,
            f"Breakout volume {v:.1f} x the previous 20-bar average (1.5 x for full marks)" if pd.notna(v) else "Breakout volume")
    put("obv", x.obv > x.obv_avg if have(x.obv, x.obv_avg) else None, "OBV above its 20-bar average")
    put("cmf", x.cmf > 0 if have(x.cmf) else None, f"Chaikin Money Flow {x.cmf:+.2f}: above zero" if have(x.cmf) else "Chaikin Money Flow")
    put("pattern", max(0.0, min(1.0, (p["cf"] - 50) / 40)), f"Pattern quality: {p['n']} at {p['cf']}% scanner confidence")
    room = geo["room"]
    put("room", 1 if room is None or room >= AN_MIN_RR else .4 if room >= 1 else 0,
        "No resistance found above the entry" if room is None else f"Room to the first resistance: {room:.1f}R (2R for full marks)")
    names = ", ".join(dict.fromkeys(z[2] for z in geo["held"]))
    put("support", bool(geo["held"]), f"Support between the stop and the entry: {names}" if names else "No support found between the stop and the entry")
    put("nifty", x.nifty_pts if have(x.nifty_pts) else None, "Nifty 50 above its 50-day (half) and 200-day (half) SMA")
    put("rs", x.rs_ok if have(x.rs_ok) else None, "Relative strength vs Nifty 50 above its 20-bar average")
    put("vix", x.vix_ok if have(x.vix_ok) else None, "India VIX at or below its 20-day average (calm)")

    items, fam, got_all, max_all = [], {}, 0.0, 0.0
    for family, checks in AN_WEIGHTS.items():
        got = avail = 0.0
        for key, pts in checks.items():
            value, text = out[key]
            items.append(dict(family=family, key=key, text=text, points=pts, value=value))
            if value is not None:
                got += pts * value
                avail += pts
        fam[family] = None if not avail else 100 * got / avail
        got_all += got
        max_all += avail
    possible = sum(sum(v.values()) for v in AN_WEIGHTS.values()) - (AN_WEIGHTS["Volume"]["breakout_vol"] if breakout is None else 0)
    return int(round(100 * got_all / max_all)) if max_all else 0, items, fam, int(round(100 * max_all / possible))


def an_when(frame, tf, from_bar, ahead):
    """Calendar date of the bar `ahead` bars after from_bar. Future dates count weekdays only (NSE holidays are not known here)."""
    j = from_bar + ahead
    if j < len(frame):
        return frame.index[j]
    last, more = frame.index[-1], j - (len(frame) - 1)
    if tf == "Daily":
        return last + pd.offsets.BDay(more)
    if tf == "Weekly":
        return last + pd.Timedelta(weeks=more)
    return last + pd.offsets.MonthEnd(more)


def an_confirm(full, geo, start, end):
    """First bar in start..end that closes above the trigger: ('triggered', bar), ('failed', bar) if one closed below the pattern's
    cancel level first, else ('waiting', None)."""
    for j in range(start, end + 1):
        cl_ = float(full.Close.iloc[j])
        if cl_ > geo["level"](j):
            return "triggered", j
        if cl_ < geo["cancel"]:
            return "failed", j
    return "waiting", None


def an_analyze(daily, tf, p, sdf_start, sdf_len, now, nifty=None, vix=None, next_results=None, results_known=False, fetched=None):
    """The full report for one scanned signal. p's bar numbers refer to the scan frame: the sdf_len bars starting at date sdf_start.
    next_results: date of the next quarterly results; results_known: False when Yahoo's calendar could not be fetched.
    fetched: when the prices were downloaded. A bar still open at that moment holds only part of its session, however late it is read."""
    as_of = now if fetched is None else min(now, fetched)
    every = an_resample(daily, tf)
    shift = every.index.get_loc(sdf_start)
    m = an_completed(every, as_of)
    full = every.iloc[:m]
    q = dict(p, s=p["s"] + shift, e=p["e"] + shift, ln=[(a + shift, b, c + shift, d_, s) for a, b, c, d_, s in p["ln"]])
    det = shift + sdf_len - 1  # the bar the scan saw the pattern on
    res = dict(verdict="NO TRADE", tone="no", why=[], notes=[], score=None, items=[], families={}, coverage=0, plan=None, rr=None, timing=[], todo=[],
               asof=full.index[-1] if m else None, tf=tf, pattern=p["n"])

    def done(verdict, tone, *why):
        res.update(verdict=verdict, tone=tone, why=list(why) + res["why"])
        return res

    if p["b"] == "dn":
        return done("NO TRADE", "no", f"{p['n']} is a bearish pattern. This plan covers buying only (as the cheatsheet does). "
                                      "Treat it as a caution and wait for a fresh bullish setup.")
    if q["e"] >= m:
        return done("WAIT", "wait", f"The {tf.lower()} bar that completes this pattern had not closed when these prices were downloaded. "
                                    "The pattern can still disappear. After it closes, press Refresh price data and run the scan again.")
    a = m - 1
    candle = p["kind"] == "candle"
    ref = q["e"] if candle else min(det, a)
    prm = AN_TF[tf]
    valid, hold = prm["valid_candle" if candle else "valid_chart"], prm["hold_candle" if candle else "hold_chart"]
    daily_done = daily.iloc[:an_completed(daily, as_of)]
    feats = an_features(full, daily_done, tf, nifty, vix)
    geo = an_geometry(full, daily_done, feats, q, tf, ref)
    if geo is None:
        return done("NO TRADE", "no", "There is not enough price history to measure volatility (ATR) and place a stop.")
    res["rr"] = geo["rr_best"]  # kept even when the plan is ruled out (plan stays None), so the scan table can show it for every row

    if float(full.Close.iloc[ref]) > geo["level"](ref):  # a chart pattern the scan first saw already broken out: find where that run began
        state, b = "triggered", ref
        while b - 1 > q["e"] and float(full.Close.iloc[b - 1]) > geo["level"](b - 1):
            b -= 1
    else:  # the same walk the replay does: bars after the one on which the plan was drawn up
        state, b = an_confirm(full, geo, ref + 1, min(a, ref + valid))
    score, items, fam, coverage = an_score(full, feats, q, geo, a, b if state == "triggered" else None)
    res.update(score=score, items=items, families=fam, coverage=coverage)
    close, atr = float(full.Close.iloc[a]), float(feats.atr.iloc[a])
    expires = an_when(full, tf, ref, valid)
    unit = prm["unit"]
    blocks, waits = list(geo["fails"]), []

    if state == "failed":
        blocks.insert(0, f"The setup failed: price closed below Rs {geo['cancel']:,.1f} (under {geo['cancel_what']}) on {full.index[b]:%d %b %Y}, "
                         "before any breakout.")
    elif state == "waiting" and a >= ref + valid:
        blocks.insert(0, f"The signal expired: no close above the trigger within {valid} {unit}s.")
    if state == "triggered" and geo["target"] is not None:
        after = full.iloc[b + 1:a + 1]
        for day, row in after.iterrows():
            if row.Low <= geo["stop"]:
                blocks.insert(0, f"This plan already hit its stop on {day:%d %b %Y}.")
                break
            if row.High >= geo["target"]:
                blocks.insert(0, f"This move already reached the target on {day:%d %b %Y}. It is too late to enter.")
                break
        if a - b >= hold:
            blocks.insert(0, f"The breakout was {a - b} {unit}s ago, past this plan's holding window.")

    if fam.get("Trend") is not None and fam["Trend"] < 40:
        blocks.append(f"The trend is against this trade (trend checks {fam['Trend']:.0f}%, at least 40% needed).")
    if score < AN_MIN_SCORE:
        blocks.append(f"Too few confirmations: score {score}, at least {AN_MIN_SCORE} needed.")

    buy_now = None
    if state == "triggered" and geo["target"] is not None:
        if close > geo["max_buy"]:
            waits.append(f"Price (Rs {close:,.1f}) has run past the highest sensible buy price (Rs {geo['max_buy']:,.1f}). Do not chase it. "
                         f"Look again only if it pulls back to Rs {geo['level'](a):,.1f} to {geo['max_buy']:,.1f}.")
        elif close <= geo["level"](a):
            waits.append(f"Price broke out on {full.index[b]:%d %b %Y} but has slipped back under the trigger (Rs {geo['level'](a):,.1f}). "
                         "Wait for a close back above it.")
        else:
            buy_now = close
        v = feats.vol_ratio.iloc[b]
        if pd.notna(v) and v < 1:
            waits.append(f"The breakout came on weak volume ({v:.1f} x average). The cheatsheet treats low-volume breakouts as suspect.")
        elif pd.notna(v) and v < 1.5:
            res["notes"].append(f"Breakout volume was {v:.1f} x average, short of the cheatsheet's 1.5 x. Treat the breakout as less convincing.")
        # room was first measured from the planned entry; if buying now, measure it again from today's price
        near = next((z for z in geo["above"] if z[0] > close), None)
        if buy_now is not None and near is not None and near[0] < geo["target"] and (near[0] - close) / (close - geo["stop"]) < 1:
            waits.append(f"From today's price there is less than 1R of room to the {near[2]} at Rs {near[0]:,.1f}. Wait for a close above it, "
                         "or a pullback.")
            buy_now = None
    ext = (close - float(feats.ema20.iloc[a])) / atr
    if ext > AN_EXTENDED:
        waits.append(f"Price is stretched {ext:.1f} ATR above its 20 EMA. Wait for a pullback or a tight pause.")
    today = pd.Timestamp(now.date())
    if next_results is not None and 0 <= (next_results - today).days <= AN_RESULTS_DAYS:
        waits.append(f"Quarterly results are due {next_results:%d %b %Y} (in {(next_results - today).days} days). A results gap can jump "
                     "straight past a stop. Look again after they are out.")
    elif next_results is not None:
        res["notes"].append(f"Next results: {next_results:%d %b %Y}. Decide before then whether to hold through them.")
    else:
        res["notes"].append("Next results date: " + ("not announced on Yahoo. Check the NSE calendar." if results_known else
                                                     "could not be fetched. Check the NSE calendar yourself."))

    stale = (today - daily.index[-1]).days
    if stale > 5:
        res["notes"].append(f"The newest price is {stale} days old. Refresh price data before relying on this.")
    if m < len(every):
        res["notes"].append(f"The latest {tf.lower()} bar was unfinished when the prices were downloaded, so it was left out. Once it has closed, "
                            "press Refresh price data and scan again.")
    if fam.get("Context") is None:
        res["notes"].append("Nifty / VIX data was unavailable, so market context is missing from the score.")
    if coverage < 80:
        res["notes"].append(f"Only {coverage}% of the score's points could be checked (missing data or short history). Treat the score with caution.")
    if pd.notna(feats.bb_rank.iloc[a]) and feats.bb_rank.iloc[a] <= .2:
        res["notes"].append("Bollinger Bands are in a squeeze (narrow versus recent history): a larger move may be building, in either direction.")
    if geo["inside"]:
        z = geo["inside"][0]
        res["notes"].append(f"The entry sits inside a {z[2]} (Rs {z[0]:,.1f} to {z[1]:,.1f}); expect some friction there.")
    if p["b"] == "ne":
        res["notes"].append(f"{p['n']} is neutral: this plan applies only if price breaks UPWARD.")

    res["why"] = blocks + waits
    if blocks:
        res.update(verdict="NO TRADE", tone="no")
        return res

    entry = buy_now if buy_now is not None else geo["entry"]
    res["plan"] = dict(trigger=geo["level"](a), trigger_what=geo["level_what"], entry=entry, max_buy=geo["max_buy"], stop=geo["stop"],
                       stop_why=geo["stop_why"], cancel=geo["cancel"], cancel_what=geo["cancel_what"], target=geo["target"], target_why=geo["target_why"],
                       t1=geo["t1"] if geo["t1"] and geo["t1"][0] > entry else None,
                       rr=(geo["target"] - entry) / (entry - geo["stop"]), risk_pct=(entry - geo["stop"]) / entry * 100,
                       reward_pct=(geo["target"] - entry) / entry * 100, atr_to_target=(geo["target"] - entry) / geo["atr"],
                       close=close, state=state, vol_needed=float(1.5 * full.Volume.iloc[max(0, a - 19):a + 1].mean()), hold=hold, unit=unit,
                       # the next five keys are for the watchlist and the exit plan only: slope = how much a sloping trigger moves per bar, valid = bars the
                       # signal stays open (counted from ref_date), breakout_date = the bar that first closed above the trigger (None while waiting)
                       slope=float(geo["level"](a + 1) - geo["level"](a)), atr=float(geo["atr"]), valid=int(valid), ref_date=full.index[ref],
                       breakout_date=full.index[b] if state == "triggered" else None)
    check = f"after each {tf.lower()} close" + (" (Friday)" if tf == "Weekly" else "")
    if state == "waiting":
        left = ref + valid - a
        res["timing"] = [f"**When to look:** {check}. The next {left} {unit}{'s' if left != 1 else ''} count, through about **{expires:%a %d %b %Y}**.",
                         f"**Cancel** if price first closes below Rs {geo['cancel']:,.1f} (under {geo['cancel_what']}), or no close above the "
                         "trigger arrives by that date."]
        res["todo"] = [f"A {tf.lower()} **close** above Rs {geo['level'](a):,.1f} (an intraday poke does not count)",
                       f"Breakout volume of at least **{res['plan']['vol_needed']:,.0f} shares** (about 1.5 x the 20-bar average)",
                       f"Then buy no higher than Rs {geo['max_buy']:,.1f}. If it opens above that, skip it or wait for a pullback",
                       "Run Auto analyze again after the breakout bar, so volume and the other checks are judged on it"]
        slope = geo["level"](a + 1) - geo["level"](a)
        if abs(slope) >= .05:
            res["timing"].append(f"The trigger is a sloping line: it {'rises' if slope > 0 else 'falls'} about Rs {abs(slope):,.1f} per {unit}. "
                                 "Run Auto analyze again for the current level.")
    else:
        res["timing"] = [f"**Breakout:** {full.index[b]:%a %d %b %Y} ({a - b} {unit}{'s' if a - b != 1 else ''} before the latest closed bar).",
                         f"**Time limit:** if neither target nor stop is hit by about **{an_when(full, tf, b, hold):%d %b %Y}** "
                         f"({hold} {unit}s after the breakout), exit or reassess."]
    res["timing"].append(f"The target is {res['plan']['atr_to_target']:.1f} ATR away. No one can say when, or whether, it will get there; "
                         "the history test below shows how long past setups took.")
    if waits:
        return done("WAIT" if state != "waiting" else "WAIT: not ready yet", "wait")
    if state == "waiting":
        return done("WATCH: waiting for the breakout", "wait")
    return done("ENTRY CONDITIONS MET", "ok")


def an_replay(daily, tf, nifty=None, vix=None, k=5, min_cf=60, cost_pct=.30, now=None, progress=None, exit_cfg=None):
    """Walk forward through one stock's history. On each bar, detect bullish patterns using only the bars up to then, build the same plan,
    and follow it: wait for the breakout close, buy the NEXT bar's open (skipped if above the max buy price or below the stop), then exit at
    the stop, the target or the time limit. If one bar touches both stop and target, the stop is assumed to come first. One open signal per stock
    at a time. The results-date, weak-volume, over-stretched and pullback rules are not replayed. Returns finished trades (R after costs).
    exit_cfg: the exits.py settings. When given, every trade is ALSO followed under those exit rules (breakeven, partial booking, trailing stop, stall
    rule) from the same entry, and the result is stored as m_r / m_how / m_bars beside the fixed stop / target result (r / how / bars), so the two can be
    compared on identical trades. The fixed results and which trades are taken do not depend on exit_cfg."""
    if now is not None:
        daily = daily.iloc[:an_completed(daily, now)]
    full = an_resample(daily, tf)
    if now is not None:
        full = full.iloc[:an_completed(full, now)]
    n = len(full)
    start = {"Daily": 220, "Weekly": 60, "Monthly": 30}[tf]
    if n <= start + 2:
        return []
    feats = an_features(full, daily, tf, nifty, vix)
    prm, out, i = AN_TF[tf], [], start
    o, h, l, c = (full[x].to_numpy(dtype=float) for x in ["Open", "High", "Low", "Close"])
    atr_a, ema_a = feats["atr"].to_numpy(dtype=float), feats["ema20"].to_numpy(dtype=float)
    k = min(k, 3) if tf == "Monthly" else k
    while i < n - 1:
        if progress and i % 50 == 0:
            progress((i - start) / (n - start))
        base = max(0, i - 249)
        d = full.iloc[base:i + 1]
        found = candles(d, 1, True, False) + [x for x in chart_patterns(d, k) if len(d) - 1 - x["e"] <= 1 + k + 3]
        found = [x for x in found if x["b"] == "up" and x["cf"] >= min_cf]
        if not found:
            i += 1
            continue
        p = max(found, key=lambda x: x["cf"])
        q = dict(p, s=p["s"] + base, e=p["e"] + base, ln=[(a + base, b_, c_ + base, d_, s) for a, b_, c_, d_, s in p["ln"]])
        geo = an_geometry(full, daily, feats, q, tf, i)
        if geo is None or geo["fails"]:
            i += 1
            continue
        candle = p["kind"] == "candle"
        valid, hold = prm["valid_candle" if candle else "valid_chart"], prm["hold_candle" if candle else "hold_chart"]
        if c[i] > geo["level"](i):  # already above the trigger when first seen: not a fresh breakout
            i += 1
            continue
        score, _, fam, _ = an_score(full, feats, q, geo, i)  # the score as it stood while waiting, like the live report
        trend = fam["Trend"]
        state, b = an_confirm(full, geo, i + 1, min(n - 1, i + valid))
        if state != "triggered" or b + 1 >= n:
            i = (b if b is not None else i + valid) + 1
            continue
        first = b + 1
        buy = o[first]
        if buy > geo["max_buy"] or buy <= geo["stop"]:
            i = first
            continue
        exit_at = exit_px = how = None
        for j in range(first, min(n, first + hold)):
            if l[j] <= geo["stop"]:
                exit_at, exit_px, how = j, min(o[j], geo["stop"]), "stop"
                break
            if h[j] >= geo["target"]:
                exit_at, exit_px, how = j, max(o[j], geo["target"]), "target"
                break
        if exit_at is None:
            if first + hold > n:  # still open at the end of the data: not counted
                break
            exit_at, exit_px, how = first + hold - 1, c[first + hold - 1], "time"
        risk = buy - geo["stop"]
        trade = dict(signal=full.index[i], entry_date=full.index[first], exit_date=full.index[exit_at], pattern=p["n"], score=score,
                     trend=trend, how=how, bars=exit_at - first + 1, r=(exit_px - buy - buy * cost_pct / 100) / risk)
        if exit_cfg is not None:  # the same trade under the exit rules; if it somehow cannot be followed, it keeps the fixed result
            t1 = geo["t1"][0] if geo["t1"] and geo["t1"][0] > buy else None
            m = exits.manage(o, h, l, c, first, hold, buy, geo["stop"], geo["target"], t1, atr_a, ema_a, cost_pct, exit_cfg)
            if m["open"]:
                trade.update(m_how=how, m_bars=trade["bars"], m_r=trade["r"])
            else:
                trade.update(m_how=m["how"], m_bars=m["bars"], m_r=m["r"])
        out.append(trade)
        i = exit_at + 1
    return out


def an_summary(trades, managed=False):
    """Results by score band, plus a plain verdict on whether higher scores did better.
    managed=True summarises the same trades under the exit rules (breakeven / trailing / stall; needs an_replay(exit_cfg=...))."""
    if managed:
        trades = [dict(x, r=x["m_r"], how=x["m_how"], bars=x["m_bars"]) for x in trades if x.get("m_r") is not None]
    def stats(t):
        r = np.array([x["r"] for x in t], dtype=float)
        if not len(r):
            return dict(n=0, win=None, hit=None, avg=None, se=None, bars=None)
        return dict(n=len(r), win=100 * float((r > 0).mean()), hit=100 * float(np.mean([x["how"] == "target" for x in t])),
                    avg=float(r.mean()), se=float(r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else None,
                    bars=float(np.median([x["bars"] for x in t])))

    rows = [dict(band=name, **stats([x for x in trades if lo <= x["score"] < hi])) for name, lo, hi in AN_BANDS]
    allr = dict(band="All setups", **stats(trades))
    passed = stats([x for x in trades if x["score"] >= AN_MIN_SCORE and (x["trend"] is None or x["trend"] >= 40)])
    won = [x["bars"] for x in trades if x["how"] == "target"]
    high = passed
    low = stats([x for x in trades if not (x["score"] >= AN_MIN_SCORE and (x["trend"] is None or x["trend"] >= 40))])
    if high["n"] < 30 or low["n"] < 30:
        verdict = (f"**Too few trades to judge.** {high['n']} setups passed the score and trend rules and {low['n']} did not; at least 30 of each "
                   "are needed before a difference means much. More stocks (a bigger universe, tested all together) give a larger sample.")
    else:
        diff = high["avg"] - low["avg"]
        se = float(np.hypot(high["se"], low["se"]))
        if diff > 2 * se:
            verdict = f"**In this test, setups that passed did better** than those that failed, by {diff:+.2f}R per trade."
        elif diff < -2 * se:
            verdict = f"**In this test, setups that passed did WORSE** ({diff:+.2f}R per trade). Do not rely on the score."
        else:
            verdict = (f"**No clear difference** between setups that passed and failed ({diff:+.2f}R per trade, within normal luck). "
                       "On this data the score has not shown that it picks winners.")
        if high["avg"] - 2 * high["se"] <= 0:
            verdict += f" Setups that passed averaged {high['avg']:+.2f}R, which is not clearly above zero."
    return dict(rows=rows + [allr], passed=dict(band="Passed score + trend rules", **passed), verdict=verdict,
                days_to_target=float(np.median(won)) if won else None, n_target=len(won))