"""Fundamentals and corporate events for the chart (Yahoo Finance through yfinance).

Nothing here runs until a "Fundamentals & events" item is added to a chart. The get_* functions make the network calls
(app.py wraps them in st.cache_data); everything else turns that data into chart traces, panels and the key-stats card text.
No Streamlit in this file, same as patterns.py.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yfinance as yf

from patterns import DN_C, UP_C

DAY = 86400000
BAR_W = {"Daily": 8 * DAY, "Weekly": 14 * DAY, "Monthly": 40 * DAY}  # width of EPS / results bars per timeframe (ms on a date axis)
NEUTRAL = "#2a6fdb"
EV = {"E": ("Earnings", "#3446c9"), "D": ("Dividend", UP_C), "S": ("Split / bonus", "#d98b00")}  # badge letter -> (name, colour)


# ---------------------------------------------------------------- fetching (network)
def _day(idx):
    """Timestamps as plain dates (tz dropped, time of day removed) so they line up with the price bars."""
    i = pd.DatetimeIndex(idx)
    return (i.tz_localize(None) if i.tz is not None else i).normalize()


def _series(s):
    if s is None or len(s) == 0:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    return pd.Series(pd.to_numeric(s, errors="coerce").to_numpy(dtype=float), index=_day(s.index)).sort_index()


def get_events(sym):
    """Earnings dates (EPS estimate / reported / surprise %), dividends (ex-dates) and splits for an NSE symbol.
    Raises when Yahoo gave nothing at all, so a failed fetch is not cached as 'no events'."""
    t = yf.Ticker(sym + ".NS")
    raw, errs = {}, []
    for key, call in (("earn", lambda: t.get_earnings_dates(limit=40)), ("div", lambda: t.dividends), ("split", lambda: t.splits)):
        try:
            raw[key] = call()
        except Exception as ex:  # one source failing should not lose the other two
            raw[key] = None
            errs.append(f"{key}: {ex}")
    e = raw["earn"]
    if e is None or len(e) == 0:
        earn = pd.DataFrame({"est": [], "eps": [], "sur": []}, index=pd.DatetimeIndex([]), dtype=float)
    else:
        col = lambda n: pd.to_numeric(e[n], errors="coerce").to_numpy(dtype=float) if n in e else np.full(len(e), np.nan)
        earn = pd.DataFrame({"est": col("EPS Estimate"), "eps": col("Reported EPS"), "sur": col("Surprise(%)")}, index=_day(e.index))
        earn = earn[~earn.index.duplicated(keep="first")].sort_index()
    out = dict(earn=earn, div=_series(raw["div"]), split=_series(raw["split"]))
    if not len(out["earn"]) and not len(out["div"]) and not len(out["split"]):
        raise RuntimeError("Yahoo returned no earnings, dividend or split data" + (f" ({'; '.join(errs)})" if errs else ""))
    return out


def get_stmt(sym):
    """Quarterly revenue, net profit and EPS, indexed by quarter-end date. Yahoo only keeps the last few quarters."""
    t = yf.Ticker(sym + ".NS")
    q = None
    for attr in ("quarterly_income_stmt", "quarterly_financials"):  # the second name is the older yfinance spelling
        try:
            q = getattr(t, attr)
        except Exception:
            q = None
        if q is not None and len(q):
            break
    if q is None or len(q) == 0:
        raise RuntimeError("Yahoo returned no quarterly statements")
    pick = lambda *names: next((q.loc[n] for n in names if n in q.index), None)
    cols = {"rev": pick("Total Revenue", "Operating Revenue"), "ni": pick("Net Income", "Net Income Common Stockholders"),
            "eps": pick("Diluted EPS", "Basic EPS")}
    df = pd.DataFrame({k: pd.to_numeric(v, errors="coerce") for k, v in cols.items() if v is not None}).reindex(columns=["rev", "ni", "eps"])
    df.index = _day(df.index)
    df = df.sort_index().dropna(how="all")
    if df.empty:
        raise RuntimeError("Yahoo's quarterly statements had no revenue, profit or EPS rows")
    return df


INFO_KEYS = ("marketCap", "trailingPE", "trailingEps", "revenueGrowth", "earningsGrowth", "profitMargins", "debtToEquity",
             "returnOnEquity", "heldPercentInsiders", "heldPercentInstitutions")


def get_info(sym):
    info = yf.Ticker(sym + ".NS").info
    if not info or len(info) < 3:
        raise RuntimeError("Yahoo returned no company info")
    return {k: info.get(k) for k in INFO_KEYS}


# ---------------------------------------------------------------- events: E / D / S badges
def _snap(idx, dates):
    """Position of the chart bar each date falls in (the first bar on or after it, so a Saturday result lands on Monday,
    and a date inside a weekly / monthly bar lands on that bar). -1 where the date is outside the chart's history."""
    dates = pd.DatetimeIndex(dates)
    ix = idx.tz_localize(None) if idx.tz is not None else idx  # event dates are tz-naive
    pos = ix.searchsorted(dates)
    lo = ix[0] - (ix[1] - ix[0]) if len(ix) > 1 else ix[0]
    return np.where((dates > lo) & (pos < len(ix)), pos, -1)


def _n(v):
    return v is not None and pd.notna(v)


def event_traces(idx, ev, show="EDS"):
    """One scatter trace per badge type (E / D / S), y on a hidden 0-1 axis so the badges sit along the bottom of the price panel
    whatever the price range. show is the badge letters to draw. If several land on the same bar they stack upwards. app.py attaches the axis."""
    items = []  # (bar position, letter, hover text)
    e = ev["earn"]
    for p, (d, r) in zip(_snap(idx, e.index), e.iterrows()):
        if p < 0:
            continue
        txt = f"Earnings · {d:%d %b %Y}"
        if _n(r.eps):
            txt += f"<br>EPS {r.eps:.2f}" + (f" vs est {r.est:.2f}" if _n(r.est) else "") + (f" ({r.sur:+.1f}%)" if _n(r.sur) else "")
        items.append((p, "E", txt))
    dv = ev["div"]
    for p, (d, v) in zip(_snap(idx, dv.index), dv.items()):
        if p >= 0:
            items.append((p, "D", f"Dividend · Rs {v:g} / share<br>ex-date {d:%d %b %Y}"))
    sp = ev["split"]
    for p, (d, v) in zip(_snap(idx, sp.index), sp.items()):
        if p >= 0 and v > 0:
            ratio = f"{v:g}-for-1" if v >= 1 else f"1-for-{1 / v:g} (reverse)"
            items.append((p, "S", f"Split / bonus · {ratio}<br>{d:%d %b %Y}"))
    items = [it for it in items if it[1] in show]  # the user can switch badge types off
    by_bar = {}
    for p, k, txt in items:
        by_bar.setdefault(p, {}).setdefault(k, []).append(txt)
    pts = {}
    for p, kinds in sorted(by_bar.items()):
        for lvl, k in enumerate(sorted(kinds, key="EDS".index)):
            t = pts.setdefault(k, dict(x=[], y=[], h=[]))
            t["x"].append(idx[p])
            t["y"].append(0.045 + 0.055 * lvl)
            t["h"].append("<br>".join(kinds[k]))
    return [go.Scatter(x=t["x"], y=t["y"], mode="markers+text", text=[k] * len(t["x"]), textposition="middle center",
                       textfont=dict(color="white", size=9), marker=dict(size=16, color=EV[k][1], line=dict(color="white", width=1)),
                       name=EV[k][0], hoverinfo="text", hovertext=t["h"], showlegend=False)
            for k in "EDS" if (t := pts.get(k))]


# ---------------------------------------------------------------- EPS and quarterly results panels
def _spec(msg=None, title="", draw=None):
    """Same dict shape as patterns.indicator() returns, so app.py's _plot_indicators places the panel; draw does the plotting."""
    return dict(on_price=False, title=title, lines=[], bars=[], hl=[], bands=[], yr=None, msg=msg, draw=draw)


def panel(name, src, idx, tf):
    """Spec for the 'EPS' or 'Quarterly results' sub-panel. src(kind) returns the Yahoo data ('events' / 'stmt') or None if it failed."""
    w = BAR_W[tf]
    if name == "EPS":
        ev = src("events")
        e = ev["earn"].dropna(subset=["eps"]) if ev is not None else None
        if e is None or e.empty:  # Yahoo has no earnings history for some NSE stocks, so fall back to the quarterly statements' EPS
            s = src("stmt")
            e = None if s is None else pd.DataFrame({"est": np.nan, "eps": s["eps"], "sur": np.nan}).dropna(subset=["eps"])
        if e is None or e.empty:
            return _spec("no EPS history from Yahoo for this stock")
        pos = _snap(idx, e.index)
        e = e[pos >= 0]
        if e.empty:
            return _spec("no EPS reports inside this chart's history")
        x = idx[pos[pos >= 0]]

        def draw(fig, row):
            col = np.where(e.est.isna(), NEUTRAL, np.where(e.eps >= e.est, UP_C, DN_C)).tolist()  # beat / miss vs estimate; blue if no estimate
            tip = [f"EPS {a:.2f}" + (f" vs est {b:.2f}" if _n(b) else "") + (f" ({c:+.1f}%)" if _n(c) else "") for a, b, c in zip(e.eps, e.est, e.sur)]
            fig.add_bar(x=x, y=e.eps, name="Reported EPS", marker_color=col, width=w, showlegend=False, hoverinfo="text", hovertext=tip, row=row, col=1)
            m = e.est.notna().to_numpy()
            if m.any():
                fig.add_scatter(x=x[m], y=e.est[m], mode="markers", name="EPS estimate", showlegend=False, hoverinfo="skip",
                                marker=dict(symbol="diamond-open", size=9, color="#222222", line=dict(width=1.5)), row=row, col=1)
        return _spec(title="EPS (Rs)", draw=draw)

    if name == "Quarterly results":
        s = src("stmt")
        if s is None:
            return _spec("no quarterly results from Yahoo for this stock")
        pos = _snap(idx, s.index)
        s = s[pos >= 0]
        if s.empty or s[["rev", "ni"]].isna().all(axis=None):
            return _spec("no quarterly results inside this chart's history")
        x = idx[pos[pos >= 0]]
        cr = lambda v: v / 1e7  # Yahoo gives rupees; Indian results are quoted in crore

        def draw(fig, row):
            fig.update_layout(barmode="overlay")  # net profit is drawn narrower, in front of revenue
            if s.rev.notna().any():
                fig.add_bar(x=x, y=cr(s.rev), name="Revenue (Rs Cr)", marker_color="rgba(52,70,201,.35)", width=w, showlegend=False,
                            hoverinfo="text", hovertext=[f"Revenue Rs {cr(v):,.0f} Cr" for v in s.rev], row=row, col=1)
            if s.ni.notna().any():
                tip = [f"Net profit Rs {cr(n):,.0f} Cr" + (f" · margin {n / r * 100:.1f}%" if _n(r) and r else "") for n, r in zip(s.ni, s.rev)]
                fig.add_bar(x=x, y=cr(s.ni), name="Net profit (Rs Cr)", marker_color=[UP_C if (_n(v) and v >= 0) else DN_C for v in s.ni],
                            width=w * 0.5, showlegend=False, hoverinfo="text", hovertext=tip, row=row, col=1)
        return _spec(title="Results (Rs Cr)", draw=draw)
    return _spec(f"unknown fundamentals item {name}")


# ---------------------------------------------------------------- key stats card
def _f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _grp(n):
    """Integer with Indian digit grouping (12,34,567)."""
    s = f"{abs(int(n))}"
    if len(s) > 3:
        h, t = s[:-3], s[-3:]
        s = ",".join(reversed([h[max(i - 2, 0):i] for i in range(len(h), 0, -2)])) + "," + t
    return ("-" if n < 0 else "") + s


def stats_rows(info, ev, last):
    """(label, text) pairs for the card: the cheatsheet's fundamentals (growth, margins, debt, holdings) plus the calendar (next results, dividend).
    info / ev are the Yahoo data or None; last is the latest close. Returns None when there is nothing to show."""
    if info is None and ev is None:
        return None
    g = (info or {}).get
    pct = lambda k: (lambda v: "—" if v is None else f"{v * 100:.1f}%")(_f(g(k)))
    num = lambda k, f: (lambda v: "—" if v is None else f.format(v))(_f(g(k)))
    cap = _f(g("marketCap"))
    de = _f(g("debtToEquity"))  # Yahoo quotes this as a percentage (45 = 0.45x)
    nxt, dy = "—", "—"
    if ev is not None:
        today = pd.Timestamp.today().normalize()
        up = ev["earn"].index[ev["earn"].index >= today]
        nxt = f"{up.min():%d %b %Y} (in {(up.min() - today).days} days)" if len(up) else "not announced"
        d = ev["div"]
        paid = float(d[d.index > today - pd.Timedelta(days=365)].sum()) if len(d) else 0.0
        dy = f"{paid / last * 100:.2f}%" if paid > 0 and last else "none in last 12 months"
    return [("Market cap", "—" if cap is None else f"Rs {_grp(cap / 1e7)} Cr"), ("P/E (TTM)", num("trailingPE", "{:.1f}")),
            ("EPS (TTM)", num("trailingEps", "Rs {:.2f}")), ("Next results", nxt),
            ("Revenue growth (YoY)", pct("revenueGrowth")), ("Earnings growth (YoY)", pct("earningsGrowth")),
            ("Net profit margin", pct("profitMargins")), ("Return on equity", pct("returnOnEquity")),
            ("Debt / equity", "—" if de is None else f"{de / 100:.2f}x"), ("Dividend yield (12m)", dy),
            ("Promoter / insider holding", pct("heldPercentInsiders")), ("Institutional holding", pct("heldPercentInstitutions"))]