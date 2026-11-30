# pip3 install -r requirements.txt python3 -m streamlit run app.py
"""Nifty pattern scanner. Run with:  streamlit run app.py"""
import hashlib
import json
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf

import datainfo
import exits
import fundamentals as fm
import news as nw
import tracking_ui as tui
from patterns import (ALL_NAMES, BL, CANDLE_NAMES, CARD, CHART_NAMES, EVENTS, FUND, INDICATORS, NO_PANEL, ON_PRICE, PARAMS, REF, TV_DN, TV_UP, VOL_PROFILE,
                      AN_MIN_SCORE, AN_STRONG, an_analyze, an_replay, an_summary, candles, chart_patterns, expect, indicator, label, settings, vp_spec)

AA = "Auto analysis"  # entry / stop / target lines of the selected signal, drawn on the price chart
PAT = "Pattern"  # the candle or chart pattern found on the selected signal, drawn on the price chart
FIXED = [PAT, AA]  # always in the "On chart" list: they can be hidden and shown again, but have no settings and cannot be removed
NOP = set(NO_PANEL) | set(FIXED)  # items without their own sub-panel

DATA = Path("data")
DATA.mkdir(exist_ok=True)
BASE = "https://archives.nseindia.com/content/indices/ind_{}list.csv"
LISTS = {"Nifty 500": "nifty500", "Nifty 100": "nifty100", "Nifty 50": "nifty50"}
TFS = ["Daily", "Weekly", "Monthly"]
RANK = {t: i for i, t in enumerate(TFS)}

st.set_page_config(page_title="Nifty Pattern Scanner", layout="wide")

# Selectboxes are plain dropdowns, but Streamlit renders them with a text input, so on a phone the keyboard pops up.
# inputmode="none" tells the browser not to show the on-screen keyboard for them (a desktop keyboard can still type to jump).
# Text / number fields and the searchable multiselects are left alone. The script runs in the component iframe and patches the parent page.
components.html("""<script>
const d = window.parent.document;
if (!window.parent.__noKbSelect) {
  window.parent.__noKbSelect = true;
  const fix = () => d.querySelectorAll('[data-testid="stSelectbox"] input').forEach(i => { if (i.inputMode !== "none") i.inputMode = "none"; });
  new MutationObserver(fix).observe(d.body, {childList: true, subtree: true});
  fix();
}
</script>""", height=0)


@st.cache_data(ttl=86400)
def load_universe(name):
    f = DATA / f"{LISTS[name]}.csv"
    try:
        r = requests.get(BASE.format(LISTS[name]), headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        f.write_bytes(r.content)
    except Exception:
        if not f.exists():
            return None
    return pd.read_csv(f)


def _px_file(symbols):
    """Today's saved-prices file for this list of stocks (the one load_prices reuses)."""
    return DATA / f"px_{hashlib.md5(','.join(symbols).encode()).hexdigest()[:10]}_{date.today()}.pkl"


def _px_fetched(symbols):
    """When today's saved prices for this list were downloaded (Indian time), or None if there are none yet."""
    f = _px_file(symbols)
    return pd.Timestamp(datetime.fromtimestamp(f.stat().st_mtime, timezone(timedelta(hours=5, minutes=30))).replace(tzinfo=None)) if f.exists() else None


@st.cache_resource(ttl=3600, show_spinner="Downloading price history (first run takes a few minutes)...")
def load_prices(symbols: tuple):
    f = _px_file(symbols)
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = {}
    for i in range(0, len(symbols), 100):
        part = symbols[i:i + 100]
        raw = yf.download([s + ".NS" for s in part], period="5y", interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=True)
        if not isinstance(raw.columns, pd.MultiIndex):
            raw = pd.concat({part[0] + ".NS": raw}, axis=1)
        for s in part:
            try:
                d = raw[s + ".NS"].dropna(subset=["Close"])[["Open", "High", "Low", "Close", "Volume"]]
            except KeyError:
                continue
            if len(d) > 60:
                out[s] = d
    f.write_bytes(pickle.dumps(out))
    return out


def tf_df(d, tf, n=250):
    if tf == "Daily":
        return d.tail(n) if n else d
    try:
        r = d.resample("W-FRI" if tf == "Weekly" else "ME")
    except ValueError:  # older pandas
        r = d.resample("W-FRI" if tf == "Weekly" else "M")
    out = r.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    return out.tail(n) if n else out


@st.cache_data(ttl=3600)
def load_ref(ticker):
    """Nifty 50 / India VIX history. Only downloaded when a context indicator is added to a chart."""
    try:
        raw = yf.download(ticker, period="5y", interval="1d", auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        d = raw[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
        if d.index.tz is not None:
            d.index = d.index.tz_localize(None)
        return d if len(d) > 60 else None
    except Exception:
        return None


def ref_close(ticker, tf):
    d = load_ref(ticker)
    return None if d is None else tf_df(d, tf, None).Close


# "Fundamentals & events" data. Only fetched (per stock, cached 6h) when one of those items is added to the chart being viewed.
# A failed fetch raises, so it is not cached; draw() catches it and shows a note.
@st.cache_data(ttl=21600, show_spinner="Fetching earnings, dividends and splits from Yahoo...")
def fund_events(sym):
    return fm.get_events(sym)


@st.cache_data(ttl=21600, show_spinner="Fetching quarterly results from Yahoo...")
def fund_stmt(sym):
    return fm.get_stmt(sym)


@st.cache_data(ttl=21600, show_spinner="Fetching key stats from Yahoo...")
def fund_info(sym):
    return fm.get_info(sym)


# "News sentiment": only runs when its button is pressed, for the selected stock. Cached 3h per stock; a failure raises, so it is not cached.
# _key starts with an underscore so Streamlit leaves it out of the cache key.
@st.cache_data(ttl=10800, show_spinner="Fetching headlines and rating them with Gemini...")
def news_read(sym, name, _key):
    return nw.get_news(sym, name, _key)


def _gemini_key():
    """st.secrets first, then the environment. Never written in the code."""
    try:
        k = st.secrets.get("GEMINI_API_KEY")
    except Exception:  # no secrets.toml at all
        k = None
    return k or os.environ.get("GEMINI_API_KEY")


def scan(syms, sector, px, tf, c):
    rows, bar = [], st.progress(0.0, "Scanning...")
    for j, s in enumerate(syms):
        bar.progress((j + 1) / len(syms))
        d = px.get(s)
        if d is None or (d.Close * d.Volume).tail(20).mean() / 1e7 < c["liq"]:
            continue
        df = tf_df(d, tf)
        n, k = len(df), (min(c["k"], 3) if tf == "Monthly" else c["k"])
        ps = []
        if "Candlestick" in c["types"]:
            ps += candles(df, c["rec"], c["ctx"], c["vol"])
        if "Chart pattern" in c["types"]:
            ps += [p for p in chart_patterns(df, k) if n - 1 - p["e"] <= c["rec"] + k + 3]
        for p in ps:
            if p["n"] in c["pats"] and BL[p["b"]] in c["bias"] and p["cf"] >= c["cf"]:
                ago = n - 1 - p["e"]
                rows.append(dict(Symbol=s, Sector=sector.get(s, ""), Price=round(float(df.Close.iloc[-1]), 2), Pattern=p["n"],
                                 Type="Candle" if p["kind"] == "candle" else "Chart", Bias=BL[p["b"]], Confidence=p["cf"],
                                 Seen="forming" if p["kind"] == "chart" and p["s"] != p["e"] else ("latest bar" if ago == 0 else f"{ago} bars ago"),
                                 Expect=expect(p), _p=p))
    bar.empty()
    return sorted(rows, key=lambda r: -r["Confidence"])


# Runs in the browser after the chart loads and on every pan/zoom: refits each panel's y-axis to the candles/values currently in view
# (Plotly itself keeps the y-range of the whole history, which would flatten the recent candles). Panels with a fixed range (RSI, Stoch) are skipped.
_FIT_JS = '''
var gd = document.getElementById('{plot_id}'), FIXED = __FIXED__, busy = false;
function fit() {
  var fl = gd._fullLayout, xa = fl.xaxis, lo = xa.r2l(xa.range[0]), hi = xa.r2l(xa.range[1]), ext = {}, upd = {};
  gd._fullData.forEach(function (t) {
    if (t.visible !== true || !t.x) return;
    var id = t.yaxis || 'y', cols = t.type === 'candlestick' ? [t.high, t.low] : [t.y];
    var e = ext[id] = ext[id] || {mn: Infinity, mx: -Infinity, bar: false};
    if (t.type === 'bar') e.bar = true;
    for (var i = 0; i < t.x.length; i++) {
      var xv = xa.d2l(t.x[i]);
      if (xv < lo || xv > hi) continue;
      for (var c = 0; c < cols.length; c++) {
        var v = cols[c] ? cols[c][i] : null;
        if (v === null || v === undefined || !isFinite(v)) continue;
        if (v < e.mn) e.mn = v;
        if (v > e.mx) e.mx = v;
      }
    }
  });
  Object.keys(fl).filter(function (k) { return /^yaxis\\d*$/.test(k); }).forEach(function (k) {
    var id = fl[k]._id, e = ext[id];
    if (FIXED.indexOf(id) >= 0 || !e || e.mn > e.mx) return;
    var a = e.mn, b = e.mx, tol = Math.max(0.15 * Math.abs((a + b) / 2), 0.5 * (b - a));
    (fl.shapes || []).forEach(function (s) {  // keep nearby levels (targets, support/resistance, fib) in view
      if (s.yref !== id || s.name === 'vp') return;  // the volume-profile histogram and gap shading must not stretch the axis
      [s.y0, s.y1].forEach(function (y) {
        if (typeof y === 'number' && y >= e.mn - tol && y <= e.mx + tol) { a = Math.min(a, y); b = Math.max(b, y); }
      });
    });
    var pad = (b - a) * 0.05 || Math.abs(b) * 0.05 || 1;
    upd[k + '.range'] = [(e.bar && a >= 0) ? 0 : a - pad, b + pad];
  });
  if (Object.keys(upd).length) {
    busy = true;
    Plotly.relayout(gd, upd).then(function () { busy = false; }, function () { busy = false; });
  }
}
gd.on('plotly_relayout', function (ev) {
  if (!busy && Object.keys(ev).some(function (k) { return /^xaxis\\d*\\.(range|autorange)/.test(k); })) fit();
});
fit();
'''

# TradingView-style hover, also run in the browser (Plotly's own hover is switched off in draw):
#  - a dotted crosshair follows the cursor: the vertical line snaps to the bar and runs down through every panel, the horizontal line carries the
#    exact value at the cursor on the right-hand axis, and the bar's date sits under the last panel
#  - each panel shows its indicators' values for that bar in its top-left corner
#  - the candle's own OHLC box (and an E / D / S badge's details) appears only while the cursor is on it
# All text is set with textContent, never as HTML.
_HOVER_JS = r'''
(function () {
var gd = document.getElementById('{plot_id}'), TF = '__TF__', mouse = null, queued = false, cache = {};
gd.style.position = 'relative';
var css = document.createElement('style');
css.textContent = '.js-plotly-plot .plotly .nsewdrag { cursor: crosshair !important; }';
document.head.appendChild(css);

function box(id, style) {
  var d = document.createElement('div');
  d.setAttribute('data-xh', id);
  d.style.cssText = 'position:absolute;display:none;pointer-events:none;z-index:900;box-sizing:border-box;' +
    'font:11px/1.45 "Open Sans",verdana,arial,sans-serif;' + style;
  gd.appendChild(d);
  return d;
}
var TAG = 'background:#131722;color:#fff;padding:1px 5px;border-radius:2px;white-space:nowrap;';
var vline = box('vline', 'width:0;border-left:1px dashed #5d606b;'), hline = box('hline', 'height:0;border-top:1px dashed #5d606b;');
var ptag = box('price', TAG), dtag = box('date', TAG);
var tip = box('tip', 'background:#fff;color:#131722;border:1px solid #c9ccd3;border-radius:4px;padding:5px 8px;white-space:pre;' +
  'box-shadow:0 2px 8px rgba(0,0,0,.18);z-index:950;');
var legends = {};

function hide() {
  [vline, hline, ptag, dtag, tip].concat(Object.keys(legends).map(function (k) { return legends[k]; })).forEach(function (d) { d.style.display = 'none'; });
}
function put(d, left, top) { d.style.display = 'block'; d.style.left = left + 'px'; d.style.top = top + 'px'; }
function num(v) { return v !== null && v !== undefined && v !== '' && isFinite(v); }
function fmt(v) {
  var a = Math.abs(v);
  if (a >= 1e9) return (v / 1e9).toFixed(2) + 'B';
  if (a >= 1e6) return (v / 1e6).toFixed(2) + 'M';
  var dp = a > 0 && a < 1 ? 3 : 2;
  return Number(v).toLocaleString('en-IN', {minimumFractionDigits: dp, maximumFractionDigits: dp});
}
function day(x) {  // x is the bar's ISO date; read as plain text so the viewer's time zone cannot move it to another day
  var s = String(x), d = new Date(Date.UTC(+s.slice(0, 4), +s.slice(5, 7) - 1, +s.slice(8, 10)));
  var m = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][d.getUTCMonth()];
  if (TF === 'Monthly') return m + ' ' + d.getUTCFullYear();
  return ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'][d.getUTCDay()] + ' ' + d.getUTCDate() + ' ' + m + ' ' + d.getUTCFullYear();
}
function times(i, xa) {  // a trace's x values as axis numbers, plus a lookup from number to position (worked out once; the data never changes)
  if (!cache[i]) {
    var t = gd._fullData[i], at = [], by = new Map();
    for (var j = 0; j < t.x.length; j++) { var v = xa.d2l(t.x[j]); at.push(v); by.set(v, j); }
    cache[i] = {at: at, by: by};
  }
  return cache[i];
}
function solid(c) { return String(c || '#131722').replace(/^rgba\(([^,]+),([^,]+),([^,]+),[^)]+\)$/, 'rgb($1,$2,$3)'); }

function reading(t, i, xa, when) {  // [text, colour] for one indicator trace at the bar `when`, or null
  var tm = times(i, xa), k = tm.by.get(when), raw = gd.data[i];
  if (raw.hovertext) {  // EPS / quarterly results: reported a few times a year, so between reports show the latest one up to this bar
    var old = k === undefined;
    if (old) for (var n = 0; n < tm.at.length && tm.at[n] <= when; n++) k = n;
    if (k === undefined) return null;
    var c = t.marker && t.marker.color;
    return [String(t.hovertext[k]).replace(/<br>/g, ' · ') + (old ? ' (latest, from the ' + day(t.x[k]) + ' bar)' : ''), solid(Array.isArray(c) ? c[k] : c)];
  }
  if (k === undefined) return null;
  if (t.type === 'candlestick') {  // HARSI
    if (!num(t.close[k])) return null;
    var side = +t.close[k] >= +t.open[k] ? t.increasing : t.decreasing;
    return [raw.name + '  O ' + fmt(t.open[k]) + '  H ' + fmt(t.high[k]) + '  L ' + fmt(t.low[k]) + '  C ' + fmt(t.close[k]), side.line.color];
  }
  if (!t.y || !num(t.y[k])) return null;
  var colr = t.type === 'bar' ? t.marker.color : t.line.color;
  return [raw.name + '  ' + fmt(t.y[k]), solid(Array.isArray(colr) ? colr[k] : colr)];
}

function render() {
  queued = false;
  hide();
  var fl = gd._fullLayout;
  if (!mouse || !fl || !fl.xaxis) return;
  var xa = fl.xaxis, mx = mouse[0], my = mouse[1], left = xa._offset, right = left + xa._length;
  var axes = Object.keys(fl).filter(function (k) { return /^yaxis\d*$/.test(k); }).map(function (k) { return fl[k]; });
  var panes = axes.filter(function (a) { return !a.overlaying; });  // the E / D / S badge axis lies on top of the price panel
  var top = Math.min.apply(null, panes.map(function (a) { return a._offset; }));
  var bottom = Math.max.apply(null, panes.map(function (a) { return a._offset + a._length; }));
  if (mx < left || mx > right || my < top || my > bottom) return;
  var X = function (v) { return left + xa.l2p(v); };

  // the bar nearest the cursor, among the candles in view
  var main = gd._fullData[0], at = times(0, xa).at, r0 = xa.r2l(xa.range[0]), r1 = xa.r2l(xa.range[1]);
  var j = null, best = Infinity, seen = [];
  for (var n = 0; n < at.length; n++) {
    if (at[n] < r0 || at[n] > r1) continue;
    var px = X(at[n]);
    seen.push(px);
    if (Math.abs(px - mx) < best) { best = Math.abs(px - mx); j = n; }
  }
  var gaps = seen.slice(1).map(function (v, n) { return v - seen[n]; }).sort(function (a, b) { return a - b; });
  var step = gaps.length ? gaps[Math.floor(gaps.length / 2)] : 10;
  if (best > step) j = null;  // empty space before the first or after the last candle: the crosshair follows the cursor, with no bar values
  var vx = j === null ? mx : X(at[j]);

  put(vline, Math.round(vx), top);
  vline.style.height = (bottom - top) + 'px';
  var pane = panes.filter(function (a) { return my >= a._offset && my <= a._offset + a._length; })[0];
  if (pane) {  // not in the space between two panels
    put(hline, left, Math.round(my));
    hline.style.width = (right - left) + 'px';
    ptag.textContent = fmt(pane.p2l(my - pane._offset));
    put(ptag, right + 1, my - 9);
  }
  if (j === null) return;
  dtag.textContent = day(main.x[j]);
  put(dtag, 0, bottom + 3);
  dtag.style.left = Math.max(0, Math.min(vx - dtag.offsetWidth / 2, gd.clientWidth - dtag.offsetWidth)) + 'px';

  // indicator values for this bar, in each panel's top-left corner
  panes.forEach(function (a) {
    var items = [];
    gd._fullData.forEach(function (t, i) {
      var raw = gd.data[i];  // unnamed traces are pattern lines; EPS-estimate markers are already part of the EPS text
      if (i === 0 || t.visible !== true || !raw.name || raw.hoverinfo === 'skip' || !t.x || (t.yaxis || 'y') !== a._id) return;
      var v = reading(t, i, xa, at[j]);
      if (v) items.push(v);
    });
    if (!items.length) return;
    var d = legends[a._id] || (legends[a._id] = box('legend-' + a._id, 'background:rgba(255,255,255,.88);padding:2px 6px;border-radius:3px;'));
    d.textContent = '';
    items.forEach(function (it) {
      var s = document.createElement('span');
      s.textContent = it[0];
      s.style.cssText = 'color:' + it[1] + ';margin-right:12px;display:inline-block;white-space:pre-wrap;';
      d.appendChild(s);
    });
    put(d, left + 4, a._offset + 2);
    d.style.maxWidth = (right - left - 8) + 'px';
  });

  // details box: only while the cursor is on an E / D / S badge or on the candle itself
  var text = null;
  gd._fullData.forEach(function (t) {
    var a = axes.filter(function (q) { return q._id === t.yaxis && q.overlaying; })[0];
    if (!a || t.visible !== true || !t.hovertext) return;
    for (var n = 0; n < t.x.length; n++)
      if (Math.hypot(X(xa.d2l(t.x[n])) - mx, a._offset + a.l2p(t.y[n]) - my) <= 9) text = String(t.hovertext[n]).replace(/<br>/g, '\n');
  });
  var price = panes.filter(function (a) { return a._id === 'y'; })[0];
  if (!text && pane === price && Math.abs(mx - vx) <= Math.max(step * 0.35, 3)) {
    var hi = price._offset + price.l2p(+main.high[j]), lo = price._offset + price.l2p(+main.low[j]);
    if (my >= hi - 3 && my <= lo + 3) {
      text = day(main.x[j]) + '\nOpen   ' + fmt(main.open[j]) + '\nHigh   ' + fmt(main.high[j]) + '\nLow    ' + fmt(main.low[j]) +
        '\nClose  ' + fmt(main.close[j]);
      if (j > 0) {
        var ch = main.close[j] - main.close[j - 1];
        text += '\nChange ' + (ch >= 0 ? '+' : '') + fmt(ch) + ' (' + (ch >= 0 ? '+' : '') + (ch / main.close[j - 1] * 100).toFixed(2) + '%)';
      }
    }
  }
  if (!text) return;
  tip.textContent = text;
  put(tip, 0, 0);
  var w = tip.offsetWidth, h = tip.offsetHeight;
  put(tip, mx + 16 + w <= right ? mx + 16 : mx - 16 - w, Math.max(top, Math.min(my + 14, bottom - h)));
}
function later() { if (!queued) { queued = true; requestAnimationFrame(render); } }
function track(e) {
  if (e.buttons || (e.target.closest && e.target.closest('.modebar'))) { mouse = null; hide(); return; }  // dragging to pan, or on the toolbar
  var r = gd.getBoundingClientRect();
  mouse = [e.clientX - r.left, e.clientY - r.top];
  later();
}
gd.addEventListener('mousemove', track);
gd.addEventListener('mouseup', track);
gd.addEventListener('mousedown', hide);
gd.addEventListener('mouseleave', function () { mouse = null; hide(); });
gd.addEventListener('wheel', later, {passive: true});
gd.on('plotly_afterplot', later);  // zoom or refit moved the candles under a still cursor
gd.on('plotly_relayout', later);
})();
'''


def _show(fig, height, fixed, tf):
    """Render the chart in the browser (not st.plotly_chart) so the y-axes can refit while the user pans."""
    html = fig.to_html(full_html=False, include_plotlyjs="cdn", default_height=height, default_width="100%",
                       config=dict(displaylogo=False, scrollZoom=True),
                       post_script=[_FIT_JS.replace("__FIXED__", json.dumps(fixed)), _HOVER_JS.replace("__TF__", tf)])
    components.html(html, height=height + 20)


def _axis_name(fig, row, text):
    """Name of a panel, written vertically on its left edge. The y-axis values sit on the right (see draw), so name and values never collide."""
    fig.add_annotation(text=text, xref="paper", yref="y domain" if row == 1 else f"y{row} domain", x=0, y=.5, xanchor="right", yanchor="middle",
                       textangle=-90, showarrow=False, xshift=-10, font=dict(size=13))


def _at(sdf, df, i, scan_tf, tf, edge=0):
    """Where bar i of the scan timeframe (sdf) sits on the timeframe being viewed (df). Pattern numbers (s, e, ln) count bars of the scan timeframe.
    Same timeframe: the bar itself. Coarser view: the bar that holds it. Finer view: the scan bar's own date, or with edge=-1 / +1 the first / last
    day it covers, so a highlighted span covers the whole bar."""
    d = sdf.index[i]
    if scan_tf == tf:
        return d
    if RANK[tf] > RANK[scan_tf]:
        return df.index[min(df.index.searchsorted(d), len(df) - 1)]
    if edge < 0:
        return d - pd.Timedelta(days=4) if scan_tf == "Weekly" else d.replace(day=1)
    return min(d, df.index[-1]) + (pd.Timedelta(hours=12) if edge > 0 and tf == "Daily" else pd.Timedelta(0))


def _plot_indicators(fig, v, specs, notes, tf):
    """Add the user-selected indicators to the chart: overlays on the price panel, the rest in their own sub-panels."""
    row, fixed = 1, []
    for name, sp in specs:
        if not sp["on_price"]:
            row += 1
        r = 1 if sp["on_price"] else row
        if sp.get("draw"):  # EPS / Quarterly results panels draw themselves (fundamentals.py)
            sp["draw"](fig, r)
        for nm, s, colr, w, dash in sp["lines"]:
            s = s.reindex(v.index)
            if s.notna().sum() == 0:
                notes.append(f"{nm}: not enough history on the {tf} timeframe")
                continue
            fig.add_scatter(x=v.index, y=s, mode="lines", name=nm, line=dict(color=colr, width=w, dash=dash), row=r, col=1)
        for nm, o_, h_, l_, c_ in sp.get("candles", []):  # HARSI
            fig.add_trace(go.Candlestick(x=v.index, open=o_.reindex(v.index), high=h_.reindex(v.index), low=l_.reindex(v.index), close=c_.reindex(v.index),
                                         name=nm, showlegend=False, increasing=dict(line=dict(color=TV_UP), fillcolor=TV_UP),
                                         decreasing=dict(line=dict(color=TV_DN), fillcolor=TV_DN)), row=r, col=1)
        for nm, s, colr in sp["bars"]:
            fig.add_bar(x=v.index, y=s.reindex(v.index), name=nm, showlegend=False,
                        marker_color=colr.reindex(v.index).tolist() if isinstance(colr, pd.Series) else colr, row=r, col=1)
        for y, colr, lab in sp["hl"]:
            # annotation_* args create an annotation even when the text is None (the browser then shows Plotly's "new text"), so only pass them for labelled lines
            fig.add_hline(y=y, line_dash="dot", line_width=1, line_color=colr, row=r, col=1,
                          **(dict(annotation_text=lab, annotation_position="top left") if lab else {}))
        for y0, y1, colr, lab in sp["bands"]:
            fig.add_hrect(y0=y0, y1=y1, fillcolor=colr, opacity=.15, line_width=0, annotation_text=lab, annotation_position="top left", row=r, col=1)
        if not sp["on_price"]:
            _axis_name(fig, r, sp["title"])
            if sp["yr"]:
                fig.update_yaxes(range=sp["yr"], row=r, col=1)
                fixed.append("y" if r == 1 else f"y{r}")
    return fixed


def draw(sym, tf, p, px, inds=(), scan_tf=None, cfgs=None, plan=None, pats=None):
    """pats: every pattern to draw (default just p, the one the analysis and volume profile follow). tf is the timeframe being viewed; scan_tf the one the scan ran on (the pattern's bar numbers refer to it); cfgs holds each indicator's settings."""
    scan_tf, cfgs = scan_tf or tf, cfgs or {}
    df = tf_df(px[sym], tf)
    sdf = df if scan_tf == tf else tf_df(px[sym], scan_tf)
    n = len(df)
    drawn = [p] if pats is None else pats
    span = int((df.index >= _at(sdf, df, min([p["s"]] + [q["s"] for q in drawn]), scan_tf, tf, -1)).sum())  # bars from the pattern's start to now (n - p["s"] on the scan timeframe)
    v = df.iloc[n - min(n, max(60, span + 25), 160):]
    specs, notes = [], []
    full = tf_df(px[sym], tf, None)  # the whole downloaded history is drawn, so panning back shows older candles (v is just the opening view)
    got = {}

    def src(kind):  # one Yahoo source for this stock, fetched the first time something on the chart needs it; a failure is noted once
        if kind not in got:
            try:
                got[kind] = {"events": fund_events, "stmt": fund_stmt, "info": fund_info}[kind](sym)
            except Exception as ex:
                got[kind] = None
                notes.append(f"Yahoo {kind} data for {sym}.NS could not be fetched: {ex}")
        return got[kind]

    if inds:  # computed here, on demand, for the chart being viewed only, over the whole history so they extend as far back as the candles
        for nm in inds:
            if nm == EVENTS or nm in CARD or nm in FIXED:  # the E / D / S badges, the key-stats card, the pattern and the Auto analysis levels are added elsewhere
                continue
            if nm == VOL_PROFILE:  # always built from the daily bars (the finest data we have), whatever timeframe is on screen
                sp = vp_spec(px[sym], settings(nm, cfgs.get(nm)), p)
            else:
                sp = fm.panel(nm, src, full.index, tf) if nm in FUND else indicator(full, nm, ref_close(REF[nm], tf) if nm in REF else None, v.index[0], cfgs.get(nm))
            if sp["msg"]:
                notes.append(f"{label(nm, cfgs.get(nm))}: {sp['msg']}")
            else:
                specs.append((nm, sp))
    nsub = sum(not sp["on_price"] for _, sp in specs)
    fig = make_subplots(rows=1 + nsub, cols=1, shared_xaxes=True, vertical_spacing=.05, row_heights=[1.0] + [.3] * nsub)
    fig.add_trace(go.Candlestick(x=full.index, open=full.Open, high=full.High, low=full.Low, close=full.Close, name=sym,
                                 increasing=dict(line=dict(color=TV_UP), fillcolor=TV_UP), decreasing=dict(line=dict(color=TV_DN), fillcolor=TV_DN)), row=1, col=1)
    for q in ([] if PAT not in inds else drawn):  # PAT hidden with the 👁 button = none drawn
        col = {"up": "#13805a", "dn": "#c43d2f", "ne": "#3446c9"}[q["b"]]
        if q["kind"] == "candle":
            fig.add_vrect(x0=_at(sdf, df, q["s"], scan_tf, tf, -1), x1=_at(sdf, df, q["e"], scan_tf, tf, 1), fillcolor=col, opacity=.2, line_width=1,
                          line_color=col, row=1, col=1)
        else:
            for i1, p1, i2, p2, sty in q["ln"]:
                fig.add_scatter(x=[_at(sdf, df, i1, scan_tf, tf), _at(sdf, df, i2, scan_tf, tf)], y=[p1, p2], mode="lines", showlegend=False,
                                line=dict(color="#3446c9", width=1 if sty == 2 else 2, dash="dash" if sty == 1 else "solid"), row=1, col=1)
            if q["tg"]:
                fig.add_hline(y=q["tg"], line_dash="dot", line_color=col, annotation_text=f"Target {q['tg']:.0f}", row=1, col=1)
    fixed = _plot_indicators(fig, full, specs, notes, tf)
    if plan:  # Auto analyze's levels. The target label sits under its line so it does not cover the pattern's own target label.
        levels_ = [("trigger", "Auto trigger", "#2a6fdb", "dash", "top right"), ("target", "Auto target", "#13805a", "solid", "bottom right"),
                   ("stop", "Auto stop (after buying)", "#c43d2f", "solid", "bottom right")]
        if plan["state"] == "waiting":
            levels_.append(("cancel", "Auto cancel (before buying)", "#777777", "dot", "bottom right"))
        for key_, lab_, colr, dash, pos in levels_:
            fig.add_hline(y=plan[key_], line=dict(color=colr, width=1.6, dash=dash), annotation_text=f"{lab_} {plan[key_]:,.1f}",
                          annotation_position=pos, annotation_font=dict(color=colr, size=11), row=1, col=1)
    letters = "".join(c_ for c_, (nm_, _) in fm.EV.items() if nm_ in settings(EVENTS, cfgs.get(EVENTS))["show"])  # badge types the user left on
    if EVENTS in inds and letters and src("events") is not None:  # E / D / S badges along the bottom of the price panel, on a hidden 0-1 y-axis overlaid on it
        badges = fm.event_traces(full.index, got["events"], letters)
        if badges:
            ax = 2 + nsub  # next free y-axis after the price panel and the sub-panels
            fig.update_layout(**{f"yaxis{ax}": dict(overlaying="y", anchor="x", domain=list(fig.layout.yaxis.domain), range=[0, 1], visible=False, fixedrange=True)})
            for t in badges:
                fig.add_trace(t.update(xaxis="x", yaxis=f"y{ax}"))
            fixed.append(f"y{ax}")  # the y-refit script must leave it alone
        else:
            notes.append(f"{EVENTS}: no earnings, dividends or splits inside this chart's history")
    card = fm.stats_rows(src("info"), src("events"), float(px[sym].Close.iloc[-1])) if "Key stats" in inds else None
    fig.update_layout(height=560 + 170 * nsub, xaxis_rangeslider_visible=False, margin=dict(t=20, b=50, l=45, r=70))  # r leaves room for the crosshair's price tag
    _axis_name(fig, 1, f"{sym} · {tf} · " + (" + ".join(f"{q['n']} ({q['cf']}%)" for q in drawn) or "no pattern drawn") + (f" · found on {scan_tf}" if scan_tf != tf else ""))
    fig.update_yaxes(side="right", automargin=True)  # prices / values on the right
    fig.update_xaxes(automargin=True)  # keep the date labels under the last panel from being cut off
    fig.update_xaxes(rangeslider_visible=False)  # candlestick traces in sub-panels (HARSI) switch a range slider on for that panel's x-axis; the layout flag above only covers the first
    if specs:
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1))
    fig.update_layout(hovermode=False)  # crosshair, values and the candle box are drawn by _HOVER_JS
    if tf == "Daily":
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_xaxes(showticklabels=True, row=1, col=1)  # keep dates on the main chart even when panels sit below it
    pad = (v.index[-1] - v.index[0]) / len(v)
    fig.update_xaxes(range=[v.index[0] - pad, v.index[-1] + 3 * pad])  # open on the recent window; older candles are one pan away
    fig.update_yaxes(fixedrange=True)  # drag pans through time only; y refits to what is in view (see _FIT_JS)
    fig.update_layout(dragmode="pan")
    if notes:
        st.warning("\n\n".join(notes))
    if scan_tf != tf:
        st.caption(f"The pattern was found on the {scan_tf} chart; it is drawn here at the dates of its {scan_tf} bars, so lines and levels are approximate on {tf}.")
    _show(fig, 560 + 170 * nsub, fixed, tf)
    for _, sp in specs:
        if sp.get("summary"):
            _profile_card(sym, sp["summary"])
    if card:
        _stats_card(sym, card)


def _profile_card(sym, s):
    """Volume-profile levels and what lies ahead of the selected pattern, under the chart."""
    with st.container(border=True):
        st.caption(f"Volume profile · {sym} · latest close Rs {s['last']:,.1f} · approximate: each day's volume is spread evenly across its "
                   "high-low range, with no buy / sell split.")
        st.markdown("\n".join(f"- {x}" for x in s["levels"]))
        st.markdown("**Room ahead of this pattern** (context, not a signal)")
        st.markdown("\n".join(f"- {x}" for x in s["ahead"]))


def _stats_card(sym, rows):
    """Key stats under the chart: the cheatsheet's fundamentals and calendar, four to a row."""
    with st.container(border=True):
        st.caption(f"Key stats · {sym} · Yahoo Finance, can lag or have gaps for NSE stocks. Dates for upcoming results can be provisional.")
        for i in range(0, len(rows), 4):
            for c, (label, value) in zip(st.columns(4), rows[i:i + 4]):
                c.metric(label, value)


def _add_ind(name):
    inds = st.session_state.setdefault("inds", [])
    if name not in inds:
        inds.append(name)
    st.session_state.setdefault("hidden", set()).discard(name)  # adding a hidden indicator again shows it


def _toggle_ind(name):
    """Hide an indicator from the chart, or show it again. It stays in the list with its place and settings."""
    st.session_state.setdefault("hidden", set()).symmetric_difference_update({name})


def _rm_ind(name=None):
    """Remove one indicator, or all of them (name=None). Pattern and Auto analysis always stay."""
    inds, hidden, cfg = st.session_state.get("inds", []), st.session_state.get("hidden", set()), st.session_state.get("ind_cfg", {})
    if name:
        st.session_state["inds"] = [x for x in inds if x != name]
        hidden.discard(name)
        cfg.pop(name, None)
        prefix = f"cfg_{name}_"
    else:
        st.session_state["inds"] = [x for x in inds if x in FIXED]
        hidden.intersection_update(FIXED)
        cfg.clear()
        prefix = "cfg_"
    for k_ in [k_ for k_ in st.session_state if k_.startswith(prefix)]:  # an indicator that is removed goes back to its defaults
        del st.session_state[k_]


def _reset_cfg(name):
    for k_, sp in PARAMS[name].items():
        st.session_state[f"cfg_{name}_{k_}"] = sp["d"]


def _cfg_widget(name, key, sp):
    """One setting of one indicator. The widget's value is copied into session_state["ind_cfg"], which outlives the widget (Streamlit drops a
    widget's state when it is not drawn, e.g. while no row is selected)."""
    wk = f"cfg_{name}_{key}"
    store = st.session_state.setdefault("ind_cfg", {}).setdefault(name, {})
    # Re-assigned on every run, not just the first: Streamlit only sends a keyed widget's value to the browser on runs that assign it, so a
    # settings popover opened after a later rerun would otherwise show minimums / blanks (and the next edit would apply them).
    st.session_state[wk] = st.session_state.get(wk, store.get(key, sp["d"]))
    t, lab = sp["t"], sp["label"]
    if t == "int":
        v = st.number_input(lab, sp["lo"], sp["hi"], step=1, key=wk)
    elif t == "float":
        v = st.number_input(lab, float(sp["lo"]), float(sp["hi"]), step=float(sp["step"]), format="%.1f", key=wk)
    elif t == "sel":
        v = st.selectbox(lab, sp["opts"], key=wk)
    elif t == "multi":
        v = st.multiselect(lab, sp["opts"], key=wk)
    else:
        v = st.color_picker(lab, key=wk)
    store[key] = v


def _mv_ind(name, d):
    """Swap an indicator panel with the next panel up (d=-1) or down (d=1); overlays keep their place."""
    inds = st.session_state.get("inds", [])
    panels = [x for x in inds if x not in NOP]
    j = panels.index(name) + d
    if 0 <= j < len(panels):
        a, b = inds.index(name), inds.index(panels[j])
        inds[a], inds[b] = inds[b], inds[a]


def _keep_open(sel):
    """Streamlit can draw an expander closed again on a rerun when what is inside it changes, so any widget inside the details marks them
    as in use for this signal and the expander is drawn open from then on."""
    st.session_state["aa_open"] = sel


def _aa_body(sym, res, err, px, sel, tk=""):
    if res is None:
        st.error(f"Auto analyze could not finish for {sym}: {err}")
    else:
        st.caption("Auto analysis checks the indicators for this signal, whether or not they are on the chart, and gives an entry, stop and "
                   "target only if the rules allow one. The 👁 button above shows or hides its levels on the chart.")
        show_analysis(sym, res, px, sel, tk)


def indicator_controls(sel, sym, res, err, px, pat_label="", members=None):
    """Pick an indicator and add it to the chart. Nothing is calculated until one is added (Auto analysis is the exception: the scan already did it)."""
    inds = st.session_state.setdefault("inds", [])
    inds[:0] = [x for x in FIXED if x not in inds]  # Pattern and Auto analysis are always listed (first), whatever happened to the list
    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 2, 1])
        cat = c1.selectbox("Indicator type", list(INDICATORS))
        pick = c2.selectbox("Indicator", INDICATORS[cat])
        c3.write("")
        c3.button("Add to chart", type="primary", on_click=_add_ind, args=(pick,), use_container_width=True)
        if inds:
            panels = [x for x in inds if x not in NOP]
            st.caption("On chart · 👁 hides or shows an indicator without removing it · ⚙ changes its settings · "
                       "use ▲ ▼ to move a panel up or down so it sits right under the price chart")
            hidden = st.session_state.setdefault("hidden", set())
            for nm in [x for x in inds if x in NOP] + panels:
                n1, n2, n3, n_eye, n4, n5 = st.columns([6, 1, 1, 1, 1, 1])
                if nm in PARAMS:  # drawn before the name so the name already shows the new settings
                    with n5.popover("⚙", help="Settings", use_container_width=True):
                        st.caption(f"{nm} · applies to the chart straight away")
                        for key, sp in PARAMS[nm].items():
                            _cfg_widget(nm, key, sp)
                        st.button("Reset to defaults", key=f"rst_{nm}", on_click=_reset_cfg, args=(nm,))
                lab = f"Pattern · {pat_label}" if nm == PAT else label(nm, st.session_state.get("ind_cfg", {}).get(nm))
                text = lab if nm in panels else f"{lab} ({'card under chart' if nm in CARD else 'on price chart'})"
                if nm == AA and not (res and res["plan"]):
                    text += " · no trade plan for this signal, so nothing to draw"
                n1.write(f":gray[{text} · hidden]" if nm in hidden else text)
                n_eye.button("🙈" if nm in hidden else "👁", key=f"eye_{nm}", on_click=_toggle_ind, args=(nm,),
                             help="Show on chart" if nm in hidden else "Hide from chart", use_container_width=True)
                if nm in panels:
                    i = panels.index(nm)
                    n2.button("▲", key=f"up_{nm}", on_click=_mv_ind, args=(nm, -1), disabled=i == 0, use_container_width=True)
                    n3.button("▼", key=f"dn_{nm}", on_click=_mv_ind, args=(nm, 1), disabled=i == len(panels) - 1, use_container_width=True)
                if nm not in FIXED:  # Pattern and Auto analysis can only be hidden or shown
                    n4.button("✕", key=f"rm_{nm}", on_click=_rm_ind, args=(nm,), use_container_width=True)
            st.button("Clear all", on_click=_rm_ind)
        with st.expander("View auto analyse details", expanded=st.session_state.get("aa_open") == sel):
            if members and len(members) > 1:  # one tab per pattern found on this stock
                st.caption("One tab per pattern. The levels drawn on the chart (👁 Auto analysis) follow the best-ranked pattern switched on above the chart.")
                for i_, (tab, (_, rs_, er_)) in enumerate(zip(st.tabs([m_[0] for m_ in members]), members)):
                    with tab:
                        _aa_body(sym, rs_, er_, px, sel, f"_{i_}")
            else:
                _aa_body(sym, res, err, px, sel)


# ---------------- auto analyze ----------------
def _now_ist():
    return pd.Timestamp(datetime.now(timezone(timedelta(hours=5, minutes=30))).replace(tzinfo=None))


def _naive(d):
    return d.tz_localize(None) if d.index.tz is not None else d


def _ref_daily(ticker):
    d = load_ref(ticker)
    return None if d is None else d.Close


def _prices_time(symbols):
    """When the scan's prices were downloaded, in Indian time: the save time of load_prices' cache file (it is reused all day)."""
    key = hashlib.md5(",".join(symbols).encode()).hexdigest()[:10]
    files = sorted(DATA.glob(f"px_{key}_*.pkl"), key=lambda f: f.stat().st_mtime)
    if not files:
        return None
    return pd.Timestamp(datetime.fromtimestamp(files[-1].stat().st_mtime, timezone(timedelta(hours=5, minutes=30))).replace(tzinfo=None))


def run_analysis(sym, scan_tf, p, px, earn=False):
    """Gather what the report needs (price history, Nifty, VIX, results date) and analyse this one signal.
    earn: the stock's earnings-date table when the caller already has it (None = Yahoo failed); False = fetch it here."""
    d, now = _naive(px[sym]), _now_ist()
    sdf = tf_df(d, scan_tf)  # the same frame the scan ran on; the pattern's bar numbers refer to it
    nxt, known = None, False
    try:
        if earn is False:
            earn = fund_events(sym)["earn"]
        known = earn is not None and len(earn) > 0
        if known:
            ahead = earn.index[earn.index >= now.normalize()]
            nxt = ahead.min() if len(ahead) else None
    except Exception:
        pass
    return an_analyze(d, scan_tf, p, sdf.index[0], len(sdf), now, _ref_daily("^NSEI"), _ref_daily("^INDIAVIX"), nxt, known,
                      st.session_state.get("px_time"))


def _earn_dates(sym):
    try:
        return fm.get_events(sym)["earn"]
    except Exception:
        return None


def setup_value(res):
    """One number per signal so the table column sorts by score: the score, plus 0.5 when the analysis found a trade plan (T; the plan may still
    be waiting for its breakout). Without 0.5 it is NT (a rule ruled the trade out). NaN when the analysis stopped before scoring (bearish
    pattern, bar not closed yet). _setup_text() turns the number into '69; T' for display only."""
    if res["score"] is None:
        return float("nan")
    return res["score"] + (0.5 if res["plan"] else 0.0)


def _setup_text(v):
    return f"{int(v)}; {'T' if v % 1 else 'NT'}"


def analyze_all(rows, scan_tf, px):
    """Auto analyze every scanned signal (same analysis as the single-stock button) and put the result in each row's 'Setup score'."""
    if not rows:
        return
    bar = st.progress(0.0, "Fetching results dates...")
    syms = sorted({r["Symbol"] for r in rows})
    with ThreadPoolExecutor(6) as pool:  # Yahoo calls are the slow part, so they run side by side; the analysis itself is quick
        earn = dict(zip(syms, pool.map(_earn_dates, syms)))
    for j, r in enumerate(rows):
        bar.progress((j + 1) / len(rows), f"Analyzing {r['Symbol']} ({j + 1} of {len(rows)})...")
        try:
            r["_a"] = run_analysis(r["Symbol"], scan_tf, r["_p"], px, earn=earn[r["Symbol"]])  # kept, so selecting the row needs no second analysis
            r["Setup score"] = setup_value(r["_a"])
            rr_ = r["_a"]["plan"]["rr"] if r["_a"]["plan"] else r["_a"].get("rr")  # same number as the detail card; for ruled-out trades, the planned-entry value
            r["Reward : risk"] = float("nan") if rr_ is None else float(rr_)
        except Exception:
            r["_a"], r["Setup score"], r["Reward : risk"] = None, float("nan"), float("nan")
    bar.empty()


def show_analysis(sym, res, px, sel, tk=""):
    """tk: suffix for this tab's widget keys, so several patterns can each show the same toggles."""
    with st.container():
        asof = "" if res["asof"] is None else f" · last closed bar {res['asof']:%d %b %Y}"
        if st.session_state.get("px_time") is not None:
            asof += f" · prices downloaded {datainfo.short(st.session_state['px_time'])}"
        st.markdown(f"#### {sym} · {res['tf']} · {res['pattern']}")
        box_ = {"ok": st.success, "wait": st.warning, "no": st.error}[res["tone"]]
        box_("**" + res["verdict"] + "**" + ("\n\n" + "\n".join(f"- {x}" for x in res["why"]) if res["why"] else ""))
        st.caption(f"A rule-based reading of past prices{asof}. It is not a prediction or investment advice.")

        if res["score"] is not None:
            s = res["score"]
            grade = "strong agreement" if s >= AN_STRONG else "moderate agreement" if s >= AN_MIN_SCORE else "weak agreement"
            cols = st.columns(6)
            cols[0].metric("Setup score", f"{s} / 100", help=f"How many weighted confirmations agree. NOT the chance of winning. {AN_MIN_SCORE}+ is needed, "
                           f"{AN_STRONG}+ is strong. A hard rule can still say no at any score.")
            for col_, (fam, v) in zip(cols[1:], res["families"].items()):
                col_.metric(fam, "—" if v is None else f"{v:.0f}%")
            st.caption(f"{grade.capitalize()} · {res['coverage']}% of the score's points could be checked · the score is not a win probability; "
                       "use the history test below to see how it has done.")

        q = res["plan"]
        if q:
            ready = res["verdict"] == "ENTRY CONDITIONS MET"
            c1, c2, c3, c4, c5 = st.columns(5)
            if q["state"] == "waiting":
                c1.metric("Buy only after a close above", f"Rs {q['trigger']:,.1f}")
            else:
                c1.metric("Latest close" if ready else "Reference entry", f"Rs {q['entry']:,.1f}")
            c2.metric("Highest buy price", f"Rs {q['max_buy']:,.1f}")
            c3.metric("Stop-loss (after buying)", f"Rs {q['stop']:,.1f}")
            c4.metric("Target", f"Rs {q['target']:,.1f}")
            c5.metric("Reward : risk", f"{q['rr']:.1f} : 1")
            lines = [f"**Trigger:** Rs {q['trigger']:,.1f}, {q['trigger_what']}.",
                     f"**Stop:** {q['stop_why']}. From an entry of Rs {q['entry']:,.1f}, that risks {q['risk_pct']:.1f}%.",
                     f"**Target:** {q['target_why']} (+{q['reward_pct']:.1f}%)."]
            if q["t1"]:
                lines.append(f"**First obstacle:** Rs {q['t1'][0]:,.1f} ({q['t1'][1]}). Consider booking part of the position there.")
            lines.append(f"**Highest buy price:** above Rs {q['max_buy']:,.1f} the trade is being chased, or pays less than 2:1.")
            if q["state"] == "waiting" and q["close"] <= q["stop"]:
                st.info(f"The latest close (Rs {q['close']:,.1f}) is below the stop-loss. That is expected: the stop applies only after you buy, "
                        f"near Rs {q['entry']:,.1f}. Until then, the level that cancels the idea is Rs {q['cancel']:,.1f}.")
            st.markdown("\n".join(f"- {x}" for x in lines))

            if res["todo"]:
                st.markdown("**What must happen before entry**\n" + "\n".join(f"- [ ] {x}" for x in res["todo"]))
            elif ready:
                st.markdown("**If you take it**\n"
                            f"- Buy no higher than Rs {q['max_buy']:,.1f}; if it opens above that, skip it\n"
                            f"- Set the stop at Rs {q['stop']:,.1f} when you buy, and never move it further away")
        if res["timing"]:
            st.markdown("**Timing**\n" + "\n".join(f"- {x}" for x in res["timing"]))

        if q:
            st.markdown("**Position size** (your cheatsheet's formula)")
            k1, k2, k3 = st.columns([1, 1, 2])
            for key_, dflt in ((f"an_capital{tk}", 500000.0), (f"an_risk{tk}", 1.0)):  # re-assigned each run so the typed value survives reruns
                st.session_state[key_] = st.session_state.get(key_, dflt)
            capital = k1.number_input("Capital (Rs)", 0.0, step=50000.0, key=f"an_capital{tk}", format="%.0f", on_change=_keep_open, args=(sel,))
            risk = k2.number_input("Risk per trade (%)", 0.1, 5.0, step=0.1, key=f"an_risk{tk}", format="%.1f", on_change=_keep_open, args=(sel,))
            per = q["entry"] - q["stop"]
            qty = int(min(capital * risk / 100 / per, capital / q["entry"]))
            k3.markdown(f"**{qty:,} shares** · position Rs {qty * q['entry']:,.0f} · loss if stopped about Rs {qty * per:,.0f}, before costs. "
                        "A gap down can make the loss bigger.")
            tui.watch_button(sym, res, sel, _keep_open, tk)
            tui.exit_block(sym, res, px, sel, _keep_open, tk)

        for note in res["notes"]:
            st.caption("• " + note)

        if res["items"]:
            if st.toggle("Score breakdown: every check and its points", key=f"aa_bd{tk}", on_change=_keep_open, args=(sel,)):
                mark = lambda v: "— not judged" if v is None else "✅ yes" if v >= .999 else "❌ no" if v <= .001 else "◐ partly"
                st.dataframe(pd.DataFrame([{"Family": i["family"], "Check": i["text"], "Result": mark(i["value"]),
                                            "Points": "—" if i["value"] is None else f"{i['points'] * i['value']:g} of {i['points']}"} for i in res["items"]]),
                             hide_index=True, use_container_width=True)
                st.caption("Also used outside the score: ATR (stop distance), Support / Resistance, volume profile, Fibonacci and the 52-week high "
                           "(trigger, target, obstacles), 20 EMA (over-stretched check), Bollinger squeeze (note) and the results date (wait rule). "
                           "Standard indicator settings are used, not your chart's custom ones.")
        if st.toggle("Company fundamentals (for your judgement, not part of the score)", key=f"aa_fund{tk}", on_change=_keep_open, args=(sel,)):
            info = events = None
            try:
                info = fund_info(sym)
            except Exception:
                pass
            try:
                events = fund_events(sym)
            except Exception:
                pass
            card = fm.stats_rows(info, events, float(px[sym].Close.iloc[-1]))
            if card:
                st.markdown("\n".join(f"- {name}: **{value}**" for name, value in card))
            else:
                st.write("Yahoo returned no fundamentals for this stock.")
        _news_section(sym, res, sel, tk)
        if st.toggle("Have these rules worked before? Run the history test", key=f"aa_hist{tk}", on_change=_keep_open, args=(sel,)):
            _history_test(sym, res["tf"], px, sel, tk)


def _md(t):
    """Headline / reason text made safe for st.markdown (no broken links, no accidental LaTeX)."""
    return str(t).replace("[", "(").replace("]", ")").replace("$", "\\$")


def _news_line(it):
    t = nw.tag(it["sent"])
    col = {"Positive": "green", "Negative": "red", "Neutral": "gray"}[t]
    head = f"[{_md(it['title'])}]({it['link']})" if it["link"].startswith("http") else _md(it["title"])
    why = f" · {_md(it['reason'])}" if it["reason"] else ""
    return (f"- :{col}[**{t}** {it['sent']:+.1f}] · {nw.EVENT_TEXT[it['event']]} · {head}  \n"
            f"  :gray[{_md(it['source'])} · {it['date']:%d %b}{why}]")


def _news_section(sym, res, sel, tk=""):
    """News sentiment (information only) and, under it, the optional adjusted score. Nothing is fetched until the button is pressed."""
    if not st.toggle("News sentiment (AI reading of recent headlines, for your judgement)", key=f"aa_news{tk}", on_change=_keep_open, args=(sel,)):
        return
    name = st.session_state.get("names", {}).get(sym) or sym
    store = st.session_state.setdefault("news_res", {})
    st.caption(f"Reads the last {nw.DAYS} days of Google News headlines for {nw.clean_company(name) or sym}, up to {nw.MAX_ITEMS}, and has Gemini rate each one. "
               f"Only this stock; nothing is fetched until you press the button. Not part of the Setup score.")
    if st.button("Fetch and rate news", key=f"news_go{tk}", on_click=_keep_open, args=(sel,)):
        key = _gemini_key()
        try:
            if not key:
                raise nw.NewsError(nw.NO_KEY)
            store[sym] = news_read(sym, name, key)
        except nw.NewsError as ex:
            st.warning(str(ex))
        except Exception as ex:
            st.warning(f"News could not be fetched: {str(ex)[:200]}")
    got = store.get(sym)
    if got and _now_ist() - got["asof"] > timedelta(hours=3):  # same life as the cache, so an old result is not shown as current
        got = None
    if not got:
        return
    s = got["summary"]
    if s["flags"]:
        st.error(f"**Serious negative news in the last {nw.DAYS} days, whatever the average says:**\n"
                 + "\n".join(f"- {nw.flag_kind(it)}: {_md(it['title'])} ({it['date']:%d %b})" for it in s["flags"]))
    col = {"Positive": "green", "Negative": "red", "Mixed": "orange", "Not enough news": "gray"}[s["label"]]
    st.markdown(f"#### :{col}[{s['label']}] · {s['detail']}")
    if not got["items"]:
        st.write(f"No headlines found for {got['company']} in the last {nw.DAYS} days.")
    shown = [it for it in got["items"] if it["rated"] and it["rel"]]
    if shown:
        st.markdown("\n".join(_news_line(it) for it in shown))
    dropped = [it for it in got["items"] if not (it["rated"] and it["rel"])]
    if dropped and st.toggle(f"Show the {len(dropped)} headline(s) left out (not about this company, or not rated)", key=f"aa_news_drop{tk}",
                             on_change=_keep_open, args=(sel,)):
        st.markdown("\n".join(f"- :gray[{_md(it['title'])} · {_md(it['source'])}, {it['date']:%d %b}]" for it in dropped))
    st.caption(f"An AI reading of headlines only (the articles were not read), not advice and not a prediction. {got['model']} · rated {got['asof']:%d %b %H:%M} IST · "
               f"newer headlines count more (half the weight every {nw.HALF_LIFE_DAYS:g} days) · repeated stories are counted once. "
               f"Pressing the button again within 3 hours reuses this result.")

    if st.toggle("Adjust the Setup score for news (unvalidated)", key=f"aa_news_adj{tk}", on_change=_keep_open, args=(sel,)):
        if res["score"] is None:
            st.info("This signal has no Setup score (the analysis stopped before scoring), so there is nothing to adjust.")
            return
        base, adj = res["score"], nw.adjustment(s)
        new = max(0, min(100, base + adj))
        c1, c2, c3 = st.columns(3)
        c1.metric("Setup score (base)", f"{base:g} / 100", help="The score from the rules, unchanged. The history test above also runs on this score only.")
        c2.metric("With news", f"{base:g} → {new:g}", delta=f"{adj:+d} from news" if adj else "no change", delta_color="normal" if adj else "off",
                  help=f"Weighted news sentiment x {nw.MAX_ADJ} points, at most {nw.MAX_ADJ} up or down, and 0 when there is not enough news.")
        c3.metric("Trade plan", "T" if res["plan"] else "NT", delta="unchanged by news", delta_color="off",
                  help="News never overrides a rule: an NT stays NT, and the entry, stop and target are not changed.")
        if s["label"] == "Not enough news":
            st.caption("Not enough relevant news, so the adjustment is 0.")
        else:
            st.caption(f"News reading {s['avg']:+.2f} x {nw.MAX_ADJ} = {adj:+d} points.")
        if not res["plan"]:
            st.caption("NT stays NT: a rule ruled this trade out, and news cannot turn that around.")
        elif new < AN_MIN_SCORE <= base:
            st.warning(f"With news the score falls below the {AN_MIN_SCORE} the rules ask for. The trade plan above is not changed, "
                       "but the news weakens the case.")
        st.caption("Unvalidated: there is no archive of past headlines, so this was never back-tested. It is shown here only, "
                   "not in the table, and the history test keeps using the base score.")


def _history_test(sym, tf, px, sel, tk=""):
    """Replay the same rules over past data, so the score can be judged by results instead of taken on trust."""
    with st.container(border=True):
        st.caption("Walks through past prices one bar at a time, using only what was known then: same patterns (bullish, confidence 60+, medium "
                   "sensitivity), score, trigger, stop and target. Buys the next bar's open after the breakout close.")
        for key_, dflt in ((f"an_scope{tk}", "This stock"), (f"an_cost{tk}", 0.30)):
            st.session_state[key_] = st.session_state.get(key_, dflt)
        c1, c2 = st.columns([3, 1])
        every = f"All {len(px)} scanned stocks (better sample, slow)"
        if st.session_state[f"an_scope{tk}"] != "This stock":
            st.session_state[f"an_scope{tk}"] = every
        scope = c1.radio("Test on", ["This stock", every], key=f"an_scope{tk}", horizontal=True, on_change=_keep_open, args=(sel,))
        cost = c2.number_input("Round-trip costs + slippage (%)", 0.0, 2.0, step=0.05, key=f"an_cost{tk}", format="%.2f", on_change=_keep_open, args=(sel,))
        names = [sym] if scope == "This stock" else list(px)
        if len(names) > 1:
            st.caption(f"Roughly {max(1, round(len(names) * (5 if tf == 'Daily' else 1) / 60))} minute(s) or more, depending on your computer. "
                       "Changing anything on the page while it runs stops it.")
        xcfg = tui.exit_cfg()  # the exit rules from the sidebar; a change makes an earlier result out of date, like any other setting
        stamp = (tuple(names), tf, cost, str(max(px[s].index[-1] for s in names).date()), exits.sig(xcfg))
        if st.button("Run history test", key=f"an_run{tk}", on_click=_keep_open, args=(sel,)):
            bar, trades, failed = st.progress(0.0, "Replaying..."), [], 0
            nifty, vix = _ref_daily("^NSEI"), _ref_daily("^INDIAVIX")
            for j, s in enumerate(names):
                try:
                    trades += an_replay(_naive(px[s]), tf, nifty, vix, cost_pct=cost, now=st.session_state.get("px_time") or _now_ist(), exit_cfg=xcfg,
                                        progress=lambda f_, j=j, s=s: bar.progress(min(1.0, (j + f_) / len(names)), f"Replaying {s}..."))
                except Exception:
                    failed += 1
            bar.empty()
            st.session_state["replay"] = dict(stamp=stamp, summary=an_summary(trades), summary_m=an_summary(trades, managed=True), xcfg=xcfg,
                                              failed=failed, no_market=nifty is None or vix is None)
        got = st.session_state.get("replay")
        if not got or got["stamp"] != stamp:
            return
        fmt_ = lambda v, f_: "—" if v is None else f_.format(v)
        row_ = lambda r, label_, style_: {"Setups": label_, "Exit style": style_, "Trades": r["n"], "Made money": fmt_(r["win"], "{:.0f}%"),
                                          "Hit target": fmt_(r["hit"], "{:.0f}%"), "Average result": fmt_(r["avg"], "{:+.2f}R"),
                                          "Likely range of the average": "too few trades" if r["n"] < 10 else f"{r['avg'] - 2 * r['se']:+.2f}R to {r['avg'] + 2 * r['se']:+.2f}R",
                                          "Median bars held": fmt_(r["bars"], "{:.0f}")}
        FIXED_X, MANAGED_X = "Fixed stop and target", "With exit rules"
        st.markdown("**Same trades, two ways of exiting**")
        st.dataframe(pd.DataFrame([row_(a_, lab_, sty_) for lab_, pick_ in (("All setups", lambda o_: o_["rows"][-1]), ("Passed score + trend rules", lambda o_: o_["passed"]))
                                   for sty_, a_ in ((FIXED_X, pick_(got["summary"])), (MANAGED_X, pick_(got["summary_m"])))]),
                     hide_index=True, use_container_width=True)
        st.caption(f"Exit rules used: {tui.cfg_text(got['xcfg'])}. Both rows follow exactly the same entries. Change the rules in the sidebar under Exit rules "
                   "and run the test again. A bar that touches both a stop and a target counts as the stop; costs are charged once, even when sold in parts.")
        style = st.radio("Show the score bands and verdict below for", [FIXED_X, MANAGED_X], key=f"an_style{tk}", horizontal=True, on_change=_keep_open, args=(sel,))
        out = got["summary_m"] if style == MANAGED_X else got["summary"]
        st.dataframe(pd.DataFrame([{"Setups": r["band"] if r["band"].startswith(("All", "Passed")) else f"Score {r['band']}", "Trades": r["n"],
                                    "Made money": fmt_(r["win"], "{:.0f}%"), "Hit target": fmt_(r["hit"], "{:.0f}%"),
                                    "Average result": fmt_(r["avg"], "{:+.2f}R"),
                                    "Likely range of the average": "too few trades" if r["n"] < 10 else f"{r['avg'] - 2 * r['se']:+.2f}R to {r['avg'] + 2 * r['se']:+.2f}R",
                                    "Median bars held": fmt_(r["bars"], "{:.0f}")} for r in out["rows"] + [out["passed"]]]),
                     hide_index=True, use_container_width=True)
        st.markdown(out["verdict"])
        if out["days_to_target"] is not None:
            st.markdown(f"Trades that **did** reach their target took a median of **{out['days_to_target']:.0f} {'trading days' if tf == 'Daily' else tf.lower()[:-2] + 's'}** "
                        f"({out['n_target']} trades). Many others never reached it.")
        st.caption("1R = the amount risked on a trade: +2R made twice the risk, -1R lost it. Limits: about 5 years of data; today's index members only "
                   "(stocks that dropped out are missing, which flatters results); overlapping market moves make trades less independent than the range "
                   "assumes; the results-date, weak-volume and over-stretched wait rules are not replayed. Past results do not promise future ones. "
                   "Do not keep changing weights until this table looks good: that only fits the past."
                   + (" Nifty / VIX data was missing in this run." if got["no_market"] else "")
                   + (f" {got['failed']} stock(s) could not be replayed." if got["failed"] else ""))


# ---------------- one row per stock ----------------
def _rank(r):
    """Best pattern of a stock = highest Setup value (a trade plan counts a little more), then highest confidence."""
    v = r.get("Setup score")
    return (-1.0 if v is None or v != v else v, r["Confidence"])


def group_rows(rows):
    """One table row per stock. It shows the stock's best pattern (and '+N more'); every pattern found stays in '_members', best first,
    each with its own analysis, so the pickers under the table can show or analyse any of them."""
    by = {}
    for r in rows:
        by.setdefault(r["Symbol"], []).append(r)
    out = []
    for ms in by.values():
        ms.sort(key=_rank, reverse=True)
        out.append(dict(ms[0], Pattern=ms[0]["Pattern"] + (f" (+{len(ms) - 1} more)" if len(ms) > 1 else ""), _members=ms))
    return out


def _pat_text(m):
    sc = m.get("Setup score")
    return f"{m['Pattern']} · {m['Seen']} · conf {m['Confidence']}%" + ("" if sc is None or sc != sc else f" · score {_setup_text(sc)}")


# ---------------- sidebar ----------------
sb = st.sidebar
sb.header("Scan settings")
uni = sb.selectbox("Universe", [*LISTS, "Custom list"], index=list(LISTS).index("Nifty 50"))
sector, syms, names = {}, [], {}
if uni == "Custom list":
    txt = sb.text_area("NSE symbols, comma separated", "RELIANCE, TCS, INFY, HDFCBANK")
    syms = [x.strip().upper() for x in txt.replace("\n", ",").split(",") if x.strip()]
else:
    u = load_universe(uni)
    if u is None:
        st.error("Could not download the NSE constituents list. Use Custom list, or save the CSV as data/%s.csv." % LISTS[uni])
        st.stop()
    if "Company Name" in u:
        names = dict(zip(u["Symbol"], u["Company Name"]))  # for the news search; a custom list has no names, so the symbol is used
    secs = sb.multiselect("Sector (optional)", sorted(u["Industry"].unique()))
    if secs:
        u = u[u["Industry"].isin(secs)]
    syms, sector = list(u["Symbol"]), dict(zip(u["Symbol"], u["Industry"]))
tf = sb.radio("Scan timeframe", TFS, index=TFS.index("Weekly"), horizontal=True)
rec = sb.select_slider("Completed in the last N candles", [1, 3, 5, 10], 3)
k = {"High (more patterns)": 3, "Medium": 5, "Low (cleaner)": 8}[sb.selectbox("Sensitivity", ["High (more patterns)", "Medium", "Low (cleaner)"], 1)]
cf = sb.slider("Min confidence", 50, 90, 60)
ctx = sb.checkbox("Require trend context", True)
vol = sb.checkbox("Volume confirmation (1.2x 20-bar average)", True)
liq = sb.number_input("Min traded value (Rs Cr/day)", 0.0, value=0.0)
bias = sb.multiselect("Bias", list(BL.values()), [BL["up"]])
types = sb.multiselect("Pattern type", ["Candlestick", "Chart pattern"], ["Candlestick", "Chart pattern"])
pats = sb.multiselect("Patterns", ALL_NAMES, ALL_NAMES)
go_ = sb.button("Run scan", type="primary", use_container_width=True, on_click=tui.goto_scanner)
if sb.button("Refresh price data", use_container_width=True):
    load_prices.clear()
    for f in DATA.glob("px_*.pkl"):
        f.unlink()
if syms:  # which prices the next scan will use, and how old they are
    pre_ = datainfo.pre_scan(_px_fetched(tuple(syms)), _now_ist())
    for line_ in pre_["lines"]:
        sb.caption(line_)
    for w_ in pre_["warnings"]:
        sb.warning(w_)
tui.exit_sidebar(sb)

# ---------------- main ----------------
st.title("Nifty Pattern Scanner")
page = tui.view_switch()  # Scanner / Watchlist / Journal
if go_:
    scan_at = _now_ist()
    px = load_prices(tuple(syms))
    st.session_state["px_time"] = _prices_time(tuple(syms))
    st.session_state.update(rows=scan(syms, sector, px, tf, dict(k=k, rec=rec, cf=cf, ctx=ctx, vol=vol, liq=liq, bias=bias, types=types, pats=set(pats))),
                            tf=tf, px=px, names=names)
    analyze_all(st.session_state["rows"], tf, px)
    st.session_state["scan_info"] = datainfo.scan_summary(px, tf, st.session_state["px_time"], scan_at, uni)  # what this scan ran on (shown under the title)
    st.session_state.pop("sel", None)  # a new scan puts the chart back on the scan timeframe
    st.session_state.pop("aa_open", None)
    st.session_state.pop("replay", None)
tui.banner()  # watchlist / position updates, on every view; nothing at all when there are none
if page == "Watchlist":
    tui.watchlist_view()
    st.stop()
if page == "Journal":
    tui.journal_view()
    st.stop()
rows = st.session_state.get("rows")
if rows is None:
    st.info("Pick your settings in the sidebar and press Run scan.")
    st.stop()
px = st.session_state["px"]
info_ = st.session_state.get("scan_info")
if info_:  # which data this scan used: when it ran, when the prices were downloaded, which bars the analysis could see
    for line_ in datainfo.describe(info_):
        st.caption(line_)
    for w_ in datainfo.stale_notes(info_.get("fetched"), _now_ist()):
        st.warning(w_)
if not rows:
    st.caption(f"0 signals from {len(px)} stocks · {st.session_state['tf']}")
    st.warning("No patterns match. Try a longer window, lower confidence, or higher sensitivity.")
    st.stop()
groups = group_rows(rows)  # one row per stock; its other patterns are picked under the table
st.caption(f"{len(groups)} stocks with signals ({len(rows)} patterns) from {len(px)} scanned · {st.session_state['tf']} · select a row to see the chart")
view = pd.DataFrame([{k_: v_ for k_, v_ in g.items() if not k_.startswith("_")} for g in groups])
if "Setup score" in view:  # two columns right after Confidence: the score, then T / NT (setup_value() packs both into one number)
    packed_ = view["Setup score"]
    view["Trade"] = packed_.apply(lambda v_: "T" if v_ == v_ and v_ % 1 else "NT")  # no score (analysis stopped before scoring) counts as NT
    view["Setup score"] = packed_.apply(lambda v_: v_ if v_ != v_ else float(int(v_)))
    cols_ = [c_ for c_ in view.columns if c_ not in ("Setup score", "Trade", "Reward : risk")]
    cols_[cols_.index("Confidence") + 1:cols_.index("Confidence") + 1] = ["Setup score", "Trade"] + (["Reward : risk"] if "Reward : risk" in view else [])
    view = view[cols_]
ev = st.dataframe(view, hide_index=True, use_container_width=True, on_select="rerun", selection_mode="single-row",
                  column_config={"Price": st.column_config.NumberColumn(format="%.2f"),
                                 "Confidence": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%"),
                                 "Setup score": st.column_config.NumberColumn(
                                     format="%d", help="Auto analysis score out of 100: how many weighted confirmations agree. Not the chance of winning. "
                                                       "Blank when the analysis stopped before scoring (for example a bearish pattern). Select a row for the full analysis."),
                                 "Reward : risk": st.column_config.NumberColumn(
                                     format="%.1f",
                                     help="Reward divided by risk, from the planned entry to the target and the stop (2.0 means a 2:1 trade; at least 2 is required). "
                                          "Shown for every row, trade or not. When no chart level pays 2:1, it is the reward up to the highest chart level above the entry (the best the chart offers). Blank only when no plan could be drawn: a bearish pattern, a bar that has not closed yet, or too little history."),
                                 "Trade": st.column_config.TextColumn(
                                     help="T = a trade plan exists (entry, stop, target; it may still be waiting for its breakout). "
                                          "NT = no trade: a rule ruled it out.")})
if ev.selection.rows:
    g = groups[ev.selection.rows[0]]
    mem = g["_members"]
    scan_tf = st.session_state["tf"]
    sel = (ev.selection.rows[0], g["Symbol"], "", scan_tf)
    if st.session_state.get("sel") != sel:  # a different stock opens on the timeframe it was found on
        st.session_state["sel"], st.session_state["view_tf"] = sel, scan_tf
    names_ = [m_["Pattern"] for m_ in mem]
    labels_ = [n_ if names_.count(n_) == 1 else f"{n_} · {m_['Seen']}" for n_, m_ in zip(names_, mem)]  # tab names and pill labels, unique per stock
    pick_key = f"pat_on_{sel}_{len(mem)}"
    # The pills are drawn just above the timeframe buttons, i.e. after the details, but the details need to know the choice, so it is read
    # from session_state first (a widget's value is already there at the start of the run). Default: the best pattern only.
    on_i = [0] if len(mem) < 2 else [i for i in st.session_state.get(pick_key, [0]) if i < len(mem)]
    an_i = min(on_i) if on_i else 0  # the chart's trade levels and volume profile follow the best-ranked pattern that is drawn
    r = mem[an_i]
    members = []  # (tab name, analysis, error) for every pattern; the scan already analysed each of them
    for i_, m_ in enumerate(mem):
        res_, err_ = m_.get("_a"), None
        if res_ is None:
            try:
                res_ = run_analysis(m_["Symbol"], scan_tf, m_["_p"], px)
            except Exception as ex:
                err_ = str(ex)
        members.append((labels_[i_], res_, err_))
    result, err = members[an_i][1], members[an_i][2]
    indicator_controls(sel, r["Symbol"], result, err, px, pat_label=" + ".join(mem[i]["Pattern"] for i in on_i) or "none picked", members=members)
    if len(mem) > 1:  # same look as the timeframe buttons, right above them; several can be on at once
        pick = getattr(st, "pills", None)
        pargs = dict(format_func=lambda i: labels_[i], key=pick_key, help=f"{g['Symbol']} has {len(mem)} patterns, best first. Switch any of them on to draw it on the chart, "
                     "together if you like. Trade levels and the volume profile follow the best-ranked one that is on. Each pattern's analysis has its own tab in the details.")
        if pick:
            pick("Patterns drawn on the chart", range(len(mem)), selection_mode="multi", default=[0], **pargs)
        else:  # older Streamlit has no pills
            st.multiselect("Patterns drawn on the chart", range(len(mem)), default=[0], **pargs)
    st.radio("Chart timeframe", TFS, key="view_tf", horizontal=True, format_func=lambda t: f"{t} (scanned)" if t == scan_tf else t,
             help="Switch the chart between Daily, Weekly and Monthly. Nothing is rescanned; the signal list stays as it is.")
    shown = [x for x in st.session_state.get("inds", []) if x not in st.session_state.get("hidden", set())]  # hidden ones are not drawn or fetched
    plan = result["plan"] if result and AA in shown else None  # Auto analysis levels on the chart: only while that item is on and not hidden
    draw(r["Symbol"], st.session_state["view_tf"], r["_p"], px, shown, scan_tf, st.session_state.get("ind_cfg", {}), plan, pats=[mem[i]["_p"] for i in on_i])
    st.write(f"**{r['Bias']}** · {r['Expect']}. Signals are for review, not predictions.")