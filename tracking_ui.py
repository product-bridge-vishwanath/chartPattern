"""The Streamlit side of the exit plan, the watchlist and the journal. The logic is in exits.py, tracker.py and store.py (no Streamlit there);
this file only draws it and wires the buttons. app.py calls: exit_sidebar, exit_cfg, view_switch, banner, watchlist_view, journal_view,
and, from the Auto analyze report, watch_button and exit_block.

Saved data: Supabase when SUPABASE_URL and SUPABASE_KEY are in the secrets, otherwise a file in data/ (lost on Streamlit Cloud restarts, and the
app says so). The saved lists are read once per session and kept in session_state, so ordinary clicks do not wait on the database.
Prices for the watchlist and open positions are fetched for those symbols only, at most once per half hour. Everything is judged on completed bars,
after the close: the banner cannot warn about an intraday move, so a stop must be a real order with your broker.
"""
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st

import datainfo as di
import exits
import store as sto
import tracker as tr

VIEWS = ["Scanner", "Watchlist", "Journal"]
COST_PCT = .30  # round-trip trading cost assumed in the breakeven level, same default as the history test
TONE = {"ok": st.success, "wait": st.warning, "no": st.error, "info": st.info}
STATUS_ICON = {"buy": "🟢", "waiting": "⚪", "ran_past": "🟠", "slipped": "🟠", "cancelled": "🔴", "expired": "🔴", "stopped": "🔴", "target": "🔴", "late": "🔴", "outdated": "⚠️"}
OTHER_ORDER = "Other / none yet"


def now_ist():
    return pd.Timestamp(datetime.now(timezone(timedelta(hours=5, minutes=30))).replace(tzinfo=None))


# ---------------------------------------------------------------- saved data
def _secret(name):
    try:
        v = st.secrets.get(name)
    except Exception:
        v = None
    return v or os.environ.get(name)


def get_store():
    if "_store" not in st.session_state:
        st.session_state["_store"] = sto.make_store(_secret("SUPABASE_URL"), _secret("SUPABASE_KEY"), _secret("TRACKER_OWNER") or "me", "data/tracker.json")
    return st.session_state["_store"]


def _items(kind, force=False):
    """The saved items of one kind, read once per session (force=True reads again)."""
    key = f"_tr_{kind}"
    if force or key not in st.session_state:
        try:
            st.session_state[key], st.session_state["_tr_err"] = get_store().list(kind), None
        except sto.StoreError as ex:
            st.session_state[key], st.session_state["_tr_err"] = [], str(ex)
    return st.session_state[key]


def _upsert(kind, item):
    """Save to the store first; the session copy is changed only if that worked. Raises StoreError."""
    saved = get_store().put(kind, item)
    lst = _items(kind)
    st.session_state[f"_tr_{kind}"] = [saved if x["id"] == saved["id"] else x for x in lst] + ([] if any(x["id"] == saved["id"] for x in lst) else [saved])
    st.session_state.pop("_tr_ev", None)  # statuses are worked out again
    return saved


def _remove(kind, item_id):
    get_store().delete(kind, item_id)
    st.session_state[f"_tr_{kind}"] = [x for x in _items(kind) if x["id"] != item_id]
    st.session_state.pop("_tr_ev", None)


def _flash(kind, text):
    st.session_state["_flash"] = (kind, text)


def _show_flash():
    f = st.session_state.pop("_flash", None)
    if f:
        {"success": st.success, "error": st.error, "info": st.info}[f[0]](f[1])


def _store_notes():
    """Warnings about where the data is kept (shown at the top of the Watchlist and Journal views)."""
    err = st.session_state.get("_tr_err")
    if err:
        st.error(err)
    if not get_store().persistent:
        st.warning("Saved only in a file on this server. On Streamlit Community Cloud that file is erased when the app restarts or is redeployed. "
                   "Add SUPABASE_URL and SUPABASE_KEY to the app's secrets (see supabase_setup.sql) to keep your watchlist and journal.")


def _sizing():
    if "_tr_sizing" not in st.session_state:
        try:
            v = get_store().get_setting("sizing", {}) or {}
        except sto.StoreError:
            v = {}
        st.session_state["_tr_sizing"] = dict(capital=float(v.get("capital", 500000)), risk_pct=float(v.get("risk_pct", 1.0)))
    return st.session_state["_tr_sizing"]


# ---------------------------------------------------------------- exit settings (sidebar)
def exit_cfg():
    """The exit settings the user has on screen (defaults until the sidebar has been drawn)."""
    return exits.settings({k: st.session_state[f"ex_{k}"] for k in exits.EXIT_PARAMS if f"ex_{k}" in st.session_state})


def _ex_reset():
    for k, sp in exits.EXIT_PARAMS.items():
        st.session_state[f"ex_{k}"] = sp["d"]


def _ex_save():
    try:
        get_store().set_setting("exit_cfg", exit_cfg())
        st.session_state["_ex_msg"] = "Saved. These are your defaults from now on."
    except sto.StoreError as ex:
        st.session_state["_ex_msg"] = str(ex)


def exit_sidebar(sb):
    """The exit rules: one set of settings used by the report's exit plan, the history test and the journal's open positions."""
    if "_ex_loaded" not in st.session_state:  # once per session: the user's saved defaults
        st.session_state["_ex_loaded"] = True
        try:
            saved = get_store().get_setting("exit_cfg")
        except sto.StoreError:
            saved = None
        for k, v in (exits.settings(saved) if saved else {}).items():
            st.session_state[f"ex_{k}"] = v
    with sb.expander("Exit rules (after you buy)"):
        st.caption("Breakeven, partial booking, trailing stop and the stall rule. They apply to the exit plan in the report, to the history test "
                   "(shown next to the fixed stop / target result) and to your open positions in the Journal.")
        for k, sp in exits.EXIT_PARAMS.items():
            wk = f"ex_{k}"
            st.session_state[wk] = st.session_state.get(wk, sp["d"])
            if sp["t"] == "sel":
                st.selectbox(sp["label"], sp["opts"], key=wk, help=sp.get("help"))
            elif sp["t"] == "bool":
                st.checkbox(sp["label"], key=wk, help=sp.get("help"))
            elif sp["t"] == "int":
                st.number_input(sp["label"], sp["lo"], sp["hi"], step=1, key=wk, help=sp.get("help"))
            else:
                st.number_input(sp["label"], float(sp["lo"]), float(sp["hi"]), step=float(sp["step"]), format="%.2f", key=wk, help=sp.get("help"))
        c1, c2 = st.columns(2)
        c1.button("Save as my defaults", on_click=_ex_save, use_container_width=True)
        c2.button("Reset", on_click=_ex_reset, use_container_width=True)
        if st.session_state.get("_ex_msg"):
            st.caption(st.session_state.pop("_ex_msg"))


def cfg_text(cfg=None):
    """The exit settings in one plain sentence (for captions)."""
    c = exits.settings(cfg or exit_cfg())
    parts = [f"breakeven: {c['be'].lower()}" if c["be"] != exits.BE_MODES[3] else "no breakeven move",
             f"trail: {c['trail'].lower()}" + (f" ({c['trail_atr']:g} ATR buffer)" if c["trail"] != "None" else ""),
             f"book {c['partial']}% at the first obstacle" if c["partial"] else "no partial booking",
             f"stall rule: {c['stall_r']:g}R within {c['stall_frac']:g} of the window" if c["stall_on"] else "no stall rule"]
    return "; ".join(parts)


# ---------------------------------------------------------------- the report: watch button and exit plan
def watch_button(sym, res, sel, keep, tk=""):
    """'Add to watchlist' under a plan. keep(sel) is app._keep_open (keeps the report's expander open after the click)."""
    if not res or not res.get("plan"):
        return
    same = [w for w in _items("watch") if w.get("status") == "active" and w["symbol"] == sym and w["pattern"] == res["pattern"] and w["tf"] == res["tf"]]
    if same:
        st.caption(f"On your watchlist since {same[0]['saved']} (Watchlist view). Its levels are frozen as they were then.")
        return
    if st.button("Add to watchlist", key=f"wl_add{tk}", on_click=keep, args=(sel,),
                 help="Saves this plan as it stands now. The Watchlist view and the banner then tell you when it triggers, runs away, fails or expires."):
        try:
            name = (st.session_state.get("names") or {}).get(sym) or sym
            _upsert("watch", tr.snapshot(sym, name, res, now=now_ist(), scan=st.session_state.get("scan_info")))
            st.success("Added. Open the Watchlist view to see it. Its status is checked each time you open the app.")
        except (sto.StoreError, ValueError) as ex:
            st.error(str(ex))


def exit_block(sym, res, px, sel, keep, tk=""):
    """'After you buy': the stages of the exit plan and, in one tab per stop-order type, what to place. Worked out here, at display time, from the
    user's current exit settings, so it never goes stale in the scan's stored results."""
    q = res.get("plan") if res else None
    if not q:
        return
    if not st.toggle("After you buy: exit plan (breakeven, trailing stop, stop orders)", key=f"aa_exit{tk}", on_change=keep, args=(sel,)):
        return
    cfg = exit_cfg()
    d = px[sym]
    d = d.tz_localize(None) if d.index.tz is not None else d
    as_of = min(now_ist(), st.session_state.get("px_time") or now_ist())
    full = tr.prepare(d, res["tf"], as_of)
    lad = exits.ladder(q, cfg, COST_PCT)
    refs = exits.trail_refs(full.High.to_numpy(float), full.Low.to_numpy(float), full.Close.to_numpy(float), cfg) if len(full) > 30 else None
    gs = exits.gap_stats(d, q["risk_pct"])
    st.markdown("**The plan after you buy**")
    st.markdown("\n".join(f"- {x}" for x in exits.plan_lines(lad, cfg, refs)))
    st.markdown("**Place your stop with** (pick the order type your broker lets you use)")
    for tab, kind in zip(st.tabs(exits.ORDER_TYPES), exits.ORDER_TYPES):
        with tab:
            st.markdown("\n".join(f"- {x}" for x in exits.order_tab(kind, lad, cfg, gs)))
    st.caption(f"Your exit settings: {cfg_text(cfg)}. Change them in the sidebar under Exit rules. Breakeven includes {COST_PCT:g}% of costs. "
               "Levels are checked after each close, so the stop itself must be an order with your broker. Order behaviour is general; check your "
               "broker's rules. Not advice.")


# ---------------------------------------------------------------- prices and statuses (the banner and the two views)
@st.cache_data(ttl=1800, show_spinner="Checking prices for your watchlist and positions...")
def _prices(symbols):
    return tr.fetch_daily(symbols), now_ist()


def evaluate():
    """Status of every active watchlist item and open position. Kept in session_state until something is saved or 'Check again' is pressed."""
    ev = st.session_state.get("_tr_ev")
    if ev is not None:
        return ev
    watch = [w for w in _items("watch") if w.get("status") == "active"]
    trades = [t for t in _items("trade") if t.get("status") == "open"]
    ev = dict(watch={}, trades={}, err=None, frames=None, as_of=None)
    syms = tuple(sorted({w["symbol"] for w in watch} | {t["symbol"] for t in trades}))
    if syms:
        try:
            frames, fetched = _prices(syms)
        except Exception as ex:
            ev["err"] = f"Could not get prices ({str(ex)[:120]}). Statuses are not shown; try 'Check again' in a few minutes."
            frames = None
        if frames is not None:
            as_of, cfg = min(now_ist(), fetched), exit_cfg()
            ev.update(frames=frames, as_of=as_of, fetched=fetched)
            for kind, lst, fn in (("watch", watch, lambda it, full: tr.watch_status(it, full)), ("trades", trades, lambda it, full: tr.position_status(it, full, cfg))):
                for it in lst:
                    d = frames.get(it["symbol"])
                    try:
                        ev[kind][it["id"]] = (dict(status="nodata", alert=False, tone="no", headline="No price data for this stock", lines=[]) if d is None
                                              else fn(it, tr.prepare(d, it["tf"], as_of)))
                    except Exception as ex:  # one broken item must not hide the others
                        ev[kind][it["id"]] = dict(status="error", alert=False, tone="no", headline="Could not be checked", lines=[f"{type(ex).__name__}: {str(ex)[:100]}"])
    st.session_state["_tr_ev"] = ev
    return ev


def _recheck():
    _prices.clear()
    st.session_state.pop("_tr_ev", None)
    for kind in ("watch", "trade"):
        _items(kind, force=True)


def view_switch():
    st.session_state.setdefault("view", "Scanner")
    return st.radio("View", VIEWS, key="view", horizontal=True, label_visibility="collapsed")


def goto_scanner():
    st.session_state["view"] = "Scanner"


def banner():
    """One box at the top, on every view, when something on the watchlist or in the journal needs a look. Nothing at all when there is nothing."""
    if not (_items("watch") or _items("trade")):
        return
    ev = evaluate()
    hot = [(w, ev["watch"][w["id"]]) for w in _items("watch") if w["id"] in ev["watch"] and ev["watch"][w["id"]].get("alert")]
    pos = [(t, ev["trades"][t["id"]]) for t in _items("trade") if t["id"] in ev["trades"] and ev["trades"][t["id"]].get("alert")]
    if not hot and not pos:
        return
    out = [f"- **{w['symbol']}** ({w['tf'].lower()} {w['pattern']}): {s['headline']}" for w, s in hot]
    out += [f"- **{t['symbol']}** (your position): {s['lines'][0].replace('**', '')}" for t, s in pos]
    st.warning(f"🔔 **{len(out)} update{'s' if len(out) > 1 else ''} on your watchlist and positions.** Checked on the latest completed bars; open the "
               "Watchlist or Journal view for the details.\n\n" + "\n".join(out[:8]) + ("\n- ..." if len(out) > 8 else ""))


# ---------------------------------------------------------------- watchlist view
def _bought_form(w, ev):
    sz, p = _sizing(), tr.scaled(w["plan"], ev["watch"][w["id"]].get("scale", 1.0))
    last = float(ev["watch"][w["id"]].get("close") or p["entry"])
    with st.form(f"buy_{w['id']}"):
        c1, c2, c3 = st.columns(3)
        day = c1.date_input("Date bought", value=now_ist().date(), max_value=now_ist().date())
        price = c2.number_input("Price paid (Rs)", min_value=0.05, value=round(last, 2), step=0.05, format="%.2f")
        stop = c3.number_input("Stop you placed (Rs)", min_value=0.05, value=round(p["stop"], 2), step=0.05, format="%.2f")
        c4, c5, c6 = st.columns(3)
        cap = c4.number_input("Capital (Rs)", min_value=1000.0, value=sz["capital"], step=10000.0)
        rk = c5.number_input("Risk per trade (%)", min_value=0.1, max_value=10.0, value=sz["risk_pct"], step=0.1)
        dflt = max(1, int(min(cap * rk / 100 / max(last - p["stop"], .05), cap / last)))
        qty = c6.number_input("Shares bought", min_value=1, value=dflt, step=1)
        order = st.radio("Stop order type", exits.ORDER_TYPES + [OTHER_ORDER], horizontal=True)
        c7, c8 = st.columns([1, 2])
        chg = c7.number_input("Charges so far (Rs, optional)", min_value=0.0, value=0.0, step=10.0)
        note = c8.text_input("Note (optional)")
        ok = st.form_submit_button("Save to journal", type="primary")
    if ok:
        if stop >= price:
            st.error("The stop must be below the price you paid.")
            return
        try:
            d = ev["frames"][w["symbol"]]
            full = tr.prepare(d, w["tf"], ev["as_of"])
            _upsert("trade", tr.new_trade(w, full, pd.Timestamp(day), price, qty, stop, cap, rk, order, chg, note, logged_at=now_ist()))
            _upsert("watch", dict(w, status="bought"))
            st.session_state["_tr_sizing"] = dict(capital=float(cap), risk_pct=float(rk))
            get_store().set_setting("sizing", st.session_state["_tr_sizing"])
            _flash("success", f"{w['symbol']} saved to your Journal as an open position.")
            st.rerun()
        except sto.StoreError as ex:
            st.error(str(ex))


def watchlist_view():
    st.subheader("Watchlist")
    _show_flash()
    _store_notes()
    items = [w for w in _items("watch") if w.get("status") == "active"]
    if not items:
        st.info("Nothing here yet. Open a stock in the Scanner, run its Auto analyze and press **Add to watchlist** under a plan. Each time you open "
                "this app the plan is checked against the latest completed bars: has it triggered, run away, been cancelled or expired.")
        return
    ev = evaluate()
    top = st.columns([3, 1])
    top[0].caption(f"Checked on completed bars, after the close; prices fetched {ev['fetched']:%d %b %H:%M} IST." if ev.get("fetched") is not None else
                   "Checked on completed bars, after the close.")
    top[1].button("Check again", on_click=_recheck, use_container_width=True)
    if ev["err"]:
        st.error(ev["err"])
    rank = {"buy": 0, "ran_past": 1, "slipped": 1, "stopped": 2, "target": 2, "late": 2, "cancelled": 2, "expired": 2, "outdated": 2, "waiting": 3}
    for w in sorted(items, key=lambda x: (rank.get(ev["watch"].get(x["id"], {}).get("status"), 4), x["symbol"])):
        s = ev["watch"].get(w["id"])
        with st.container(border=True):
            st.markdown(f"**{w['symbol']}** {STATUS_ICON.get(s['status'], '') if s else ''} · {w['tf']} · {w['pattern']} · score {w['score']} · saved {w['saved']}"
                        + (f" · {w['name']}" if w.get("name") and w["name"] != w["symbol"] else ""))
            st.caption(di.provenance(w))  # when it was added and which data the plan was drawn from
            if s is None:
                st.info("Not checked yet.")
                continue
            TONE[s["tone"]](s["headline"])
            if s["lines"]:
                st.markdown("\n".join(f"- {x}" for x in s["lines"]))
            p = tr.scaled(w["plan"], s.get("scale", 1.0))
            m = st.columns(5)
            m[0].metric("Trigger (close above)", f"{s.get('trigger', p['trigger']):,.2f}")
            m[1].metric("Highest buy", f"{p['max_buy']:,.2f}")
            m[2].metric("Stop", f"{p['stop']:,.2f}")
            m[3].metric("Target", f"{p['target']:,.2f}")
            m[4].metric("Reward : risk", f"{w['plan']['rr']:.1f} : 1")
            b1, b2, _ = st.columns([1, 1, 3])
            if b2.button("Remove", key=f"rm_{w['id']}", use_container_width=True, help="Takes it off the list and keeps nothing."):
                try:
                    _remove("watch", w["id"])
                    st.rerun()
                except sto.StoreError as ex:
                    st.error(str(ex))
            if s["status"] not in ("nodata", "error", "outdated"):  # allowed in every state: you may have bought days ago and only now log it
                with st.expander("I bought this"):
                    if ev["frames"] and w["symbol"] in ev["frames"]:
                        _bought_form(w, ev)
                    else:
                        st.caption("Prices are needed to record a purchase; press Check again.")


# ---------------------------------------------------------------- journal view
def _log_exit_form(t, left):
    with st.form(f"exit_{t['id']}"):
        c = st.columns(4)
        day = c[0].date_input("Exit date", value=now_ist().date(), max_value=now_ist().date())
        px = c[1].number_input("Price (Rs)", min_value=0.05, value=round(t["entry_price"], 2), step=0.05, format="%.2f")
        qty = c[2].number_input("Shares sold", min_value=1, max_value=int(left), value=int(left), step=1)
        why = c[3].selectbox("Why", exits.EXIT_REASONS)
        ok = st.form_submit_button("Log this exit")
    if ok:
        t2 = dict(t, exits=t["exits"] + [dict(date=str(day), price=float(px), qty=int(qty), reason=why)])
        if tr.result(t2)["closed"]:
            t2["status"] = "closed"
        try:
            _upsert("trade", t2)
            _flash("success", f"{t['symbol']}: exit logged" + (" and the trade is closed." if t2["status"] == "closed" else "."))
            st.rerun()
        except sto.StoreError as ex:
            st.error(str(ex))


def _open_card(t, s):
    r = tr.result(t)
    with st.container(border=True):
        st.markdown(f"**{t['symbol']}** · {t['tf']} · {t['pattern']} · score {t['score']} · bought {t['entry_date']} at Rs {t['entry_price']:,.2f} · "
                    f"{r['q_left']} of {t['qty']} shares open · stop order type: {t.get('order_type') or '-'}")
        if di.trade_provenance(t):
            st.caption(di.trade_provenance(t))
        if s:
            (st.warning if s.get("alert") else st.info)(s["lines"][0] if s["lines"] else "")
            if len(s["lines"]) > 1:
                st.markdown("\n".join(f"- {x}" for x in s["lines"][1:]))
        else:
            st.info("Not checked yet.")
        m = st.columns(4)
        m[0].metric("Initial stop", f"{t['stop']:,.2f}")
        m[1].metric("Stop you have set now", f"{t['stop_set']:,.2f}")
        m[2].metric("Target", f"{t['plan']['target']:,.2f}")
        m[3].metric("Booked so far", f"Rs {r['pnl']:,.0f}" if t["exits"] else "-")
        dev = tr.checks(t)
        if dev:
            st.caption("Departed from the plan: " + "; ".join(f"{a} ({b})" for a, b in dev))
        with st.expander("Log an exit, update your stop, or delete"):
            _log_exit_form(t, r["q_left"])
            with st.form(f"stop_{t['id']}"):
                c1, c2 = st.columns([2, 1])
                new = c1.number_input("The stop I have now set with my broker (Rs)", min_value=0.05, value=round(t["stop_set"], 2), step=0.05, format="%.2f")
                ok = c2.form_submit_button("Update stop")
            if ok:
                try:
                    _upsert("trade", dict(t, stop_set=float(new)))
                    st.rerun()
                except sto.StoreError as ex:
                    st.error(str(ex))
            if st.checkbox("Delete this trade (cannot be undone)", key=f"cfd_{t['id']}") and st.button("Delete", key=f"del_{t['id']}"):
                try:
                    _remove("trade", t["id"])
                    st.rerun()
                except sto.StoreError as ex:
                    st.error(str(ex))


def _fmt_stats(rows):
    df = pd.DataFrame([dict(Group=r["label"], Trades=r["n"], **{"Made money": f"{r['win']:.0f}%" if r["win"] is not None else "-",
                                                                "Average R": f"{r['avg']:+.2f}" if r["avg"] is not None else "-",
                                                                "Total R": f"{r['total']:+.1f}" if r["total"] is not None else "-",
                                                                "Profit / loss (Rs)": f"{r['pnl']:,.0f}"}) for r in rows])
    st.dataframe(df, hide_index=True, use_container_width=True)


def journal_view():
    st.subheader("Journal")
    _show_flash()
    _store_notes()
    trades = _items("trade")
    if not trades:
        st.info("Nothing here yet. When you buy something from your watchlist, open its **I bought this** form in the Watchlist view. Then log each exit here, "
                "and this page follows the trade with your exit rules and tells you how you did against your own plan.")
        return
    open_t = [t for t in trades if t.get("status") == "open"]
    closed = [t for t in trades if t.get("status") == "closed"]
    tab_o, tab_c, tab_r = st.tabs([f"Open positions ({len(open_t)})", f"Closed trades ({len(closed)})", "Results"])
    with tab_o:
        if open_t:
            ev = evaluate()
            c = st.columns([3, 1])
            c[0].caption("Followed with your exit rules on completed bars, from the bar after you bought. " + cfg_text())
            c[1].button("Check again", key="jr_chk", on_click=_recheck, use_container_width=True)
            if ev["err"]:
                st.error(ev["err"])
            for t in open_t:
                _open_card(t, ev["trades"].get(t["id"]))
        else:
            st.caption("No open positions.")
    with tab_c:
        if closed:
            rows = []
            for t in sorted(closed, key=lambda x: max(e["date"] for e in x["exits"]) if x["exits"] else "", reverse=True):
                r, dev = tr.result(t), tr.checks(t)
                rows.append({"Stock": t["symbol"], "Pattern": t["pattern"], "Score": t["score"], "Bought": t["entry_date"], "Plan data up to": t.get("plan_asof"), "On watchlist since": t.get("watched_at"),
                             "Sold": max(e["date"] for e in t["exits"]), "Days": r["days"], "Shares": t["qty"], "Entry": t["entry_price"],
                             "R": round(r["r"], 2) if r["r"] is not None else None, "Profit / loss (Rs)": round(r["pnl"]),
                             "Plan followed": "Yes" if not dev else "No: " + "; ".join(a for a, _ in dev), "Stop order": t.get("order_type"), "Note": t.get("notes", "")})
            df = pd.DataFrame(rows)
            st.dataframe(df, hide_index=True, use_container_width=True)
            st.download_button("Download as CSV (a backup you keep)", df.to_csv(index=False).encode("utf-8"), "journal.csv", "text/csv")
            pick = st.selectbox("Delete a closed trade", [""] + [f"{t['symbol']} · bought {t['entry_date']} · {t['id'][:6]}" for t in closed])
            if pick and st.button("Delete it for good"):
                try:
                    _remove("trade", next(t["id"] for t in closed if t["id"][:6] == pick[-6:]))
                    st.rerun()
                except sto.StoreError as ex:
                    st.error(str(ex))
        else:
            st.caption("No closed trades yet.")
    with tab_r:
        sm = tr.summarize(trades)
        if not sm["n_closed"]:
            st.caption("Results appear once a trade is closed.")
            return
        a = sm["all"]
        m = st.columns(5)
        m[0].metric("Closed trades", a["n"])
        m[1].metric("Made money", f"{a['win']:.0f}%")
        m[2].metric("Average per trade", f"{a['avg']:+.2f}R")
        m[3].metric("Total", f"{a['total']:+.1f}R")
        m[4].metric("Profit / loss", f"Rs {a['pnl']:,.0f}")
        if sm["n_closed"] < sm["n_enough"]:
            st.warning(f"Only {sm['n_closed']} closed trade{'s' if sm['n_closed'] != 1 else ''}. Below about {sm['n_enough']}, win rates and averages move a lot on luck alone, so treat these as a diary, "
                       "not as evidence about the score or the rules.")
        st.markdown("**Did following your own plan matter?**")
        _fmt_stats([sm["followed"], sm["deviated"]])
        st.markdown("**By Setup score**")
        _fmt_stats([b for b in sm["bands"] if b["n"]] or [dict(label="-", n=0, win=None, avg=None, total=None, pnl=0)])
        st.markdown("**By pattern**")
        _fmt_stats(sm["patterns"])
        st.caption("R = profit divided by the amount you first put at risk (shares x entry minus stop), after the charges you entered. Compare these averages with "
                   "the history test's average per trade: if real trades are far worse, check the 'Plan followed' column first.")