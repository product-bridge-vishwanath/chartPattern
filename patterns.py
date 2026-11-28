"""Candlestick and chart pattern detection. Pure numpy/pandas, no TA-Lib needed.

Bearish patterns are found by running the bullish tests on a mirrored (1/price) series.
Every detected pattern is a dict: kind, n (name), b (up/dn/ne), s/e (start/end bar index),
ln (overlay lines as (i1, p1, i2, p2, style) with style 0 solid, 1 dashed, 2 thin), tg (target), cf (0-100).
"""
from collections import namedtuple
import numpy as np
import pandas as pd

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