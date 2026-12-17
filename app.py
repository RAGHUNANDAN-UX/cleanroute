"""CleanRoute - smart garbage collection (Streamlit)."""
import heapq
import math
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="CleanRoute", page_icon="🚛", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, label { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3, .cr-title, .cr-num { font-family: 'Bricolage Grotesque', sans-serif !important; letter-spacing: -0.01em; }
.block-container { padding-top: 1.6rem; max-width: 1280px; }
.cr-hero { padding: 26px 30px; border-radius: 18px; margin-bottom: 18px;
  background: linear-gradient(120deg, #123a4a 0%, #14243a 55%, #1b2f4d 100%);
  border: 1px solid #25405f; }
.cr-title { font-size: 2.5rem; font-weight: 800; line-height: 1.05; margin: 0; color: #f2f7ff; }
.cr-sub { color: #a9bbd3; margin-top: 8px; font-size: 1.02rem; max-width: 780px; }
.cr-kpi { background: #14243a; border: 1px solid #243b5a; border-left: 5px solid var(--c);
  border-radius: 14px; padding: 14px 18px; height: 100%; }
.cr-num { font-size: 2rem; font-weight: 800; color: #f2f7ff; line-height: 1.1; }
.cr-lab { color: #9db0c9; font-size: .88rem; margin-top: 2px; }
.cr-chip { display: inline-block; padding: 5px 13px; border-radius: 999px; margin: 0 8px 8px 0;
  font-size: .88rem; font-weight: 600; color: #0e1a2b; }
.cr-note { color: #9db0c9; font-size: .85rem; }
div[data-testid="stTabs"] button { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.02rem; }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------------- data
# Sample city layout (km). Positions and names are sample values, not a real map.
BINS_XY = {
    "Market": (2.0, 3.0), "Bus Stand": (4.0, 5.5), "School": (0.8, 6.0),
    "Hospital": (6.0, 2.5), "Mall": (8.0, 5.5), "Park": (2.5, -2.5),
    "Apartments": (5.0, -1.0), "Temple Street": (8.0, 0.5), "College": (10.5, 3.0),
    "Railway Station": (11.0, 6.5), "Hostel": (7.5, -3.0), "Canteen": (4.0, 2.0),
    "Tech Park": (12.5, 0.0), "Lakeside": (10.0, -3.5),
}
BINS = list(BINS_XY)
XY = {"Depot": (0.0, 0.0), "Landfill": (13.5, -3.0), **BINS_XY}
NODES = list(XY)

BIN_TONNES = 0.5          # a full bin holds 0.5 tonne
SPEED_KMH = 25            # truck speed in the city
STOP_MIN, DUMP_MIN = 3, 15
LITRES_PER_KM = 0.4
CO2_PER_LITRE = 2.68
GREEN, AMBER, RED, SKY = "#22c55e", "#f59e0b", "#ef4444", "#38bdf8"


def key(a, b):
    return tuple(sorted((a, b)))


def build_roads():
    """Join each place to its 3 nearest neighbours, then make sure the city is connected."""
    rng = np.random.default_rng(3)
    edges = set()
    for a in NODES:
        near = sorted((n for n in NODES if n != a), key=lambda n: math.dist(XY[a], XY[n]))[:3]
        edges.update(key(a, n) for n in near)
    comp = {n: n for n in NODES}

    def find(n):
        while comp[n] != n:
            n = comp[n]
        return n
    for a, b in edges:
        comp[find(a)] = find(b)
    pairs = sorted(((math.dist(XY[a], XY[b]), a, b) for a in NODES for b in NODES if a < b))
    for _, a, b in pairs:
        if find(a) != find(b):
            edges.add(key(a, b))
            comp[find(a)] = find(b)
    return {e: 1.25 * math.dist(XY[e[0]], XY[e[1]]) * float(rng.uniform(0.95, 1.2)) for e in sorted(edges)}


ROADS = build_roads()
ADJ = {n: [] for n in NODES}
for (a, b), d in ROADS.items():
    ADJ[a].append((b, d))
    ADJ[b].append((a, d))

# --------------------------------------------------------------- routing
@lru_cache(maxsize=4096)
def shortest(src, blocked):
    dist, prev, heap = {src: 0.0}, {}, [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, math.inf):
            continue
        for v, w in ADJ[u]:
            if key(u, v) in blocked:
                continue
            if d + w < dist.get(v, math.inf):
                dist[v], prev[v] = d + w, u
                heapq.heappush(heap, (d + w, v))
    return dist, prev


def road_path(a, b, blocked):
    dist, prev = shortest(a, blocked)
    if b not in dist:
        return None
    p = [b]
    while p[-1] != a:
        p.append(prev[p[-1]])
    return p[::-1]


def tour_cost(order, blocked):
    pts = ["Depot"] + list(order) + ["Landfill"]
    return sum(shortest(a, blocked)[0][b] for a, b in zip(pts, pts[1:]))


def best_order(stops, blocked):
    """Nearest neighbour first, then 2-opt swaps until the tour cannot be shortened."""
    left, here, order = list(stops), "Depot", []
    while left:
        nxt = min(left, key=lambda s: shortest(here, blocked)[0][s])
        order.append(nxt)
        left.remove(nxt)
        here = nxt
    improved = True
    while improved:
        improved = False
        for i in range(len(order) - 1):
            for j in range(i + 1, len(order)):
                cand = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                if tour_cost(cand, blocked) < tour_cost(order, blocked) - 1e-9:
                    order, improved = cand, True
    return order


def make_route(order, levels, blocked, cap):
    """Visit the stops in order, going to the landfill whenever the truck is full."""
    wps, load, trips = ["Depot"], 0.0, 1
    for b in order:
        w = levels[b] / 100 * BIN_TONNES
        if load + w > cap and load > 0:
            wps.append("Landfill")
            trips, load = trips + 1, 0.0
        wps.append(b)
        load += w
    wps += ["Landfill", "Depot"]
    path, stop_at = ["Depot"], {}
    for a, b in zip(wps, wps[1:]):
        p = road_path(a, b, blocked)
        path += p[1:]
        if b in BINS:
            stop_at[b] = len(path) - 1
    km = sum(ROADS[key(a, b)] for a, b in zip(path, path[1:]))
    mins = km / SPEED_KMH * 60 + STOP_MIN * len(order) + DUMP_MIN * trips
    fuel = km * LITRES_PER_KM
    return dict(path=path, stop_at=stop_at, km=km, mins=mins, fuel=fuel, co2=fuel * CO2_PER_LITRE,
                trips=trips, order=list(order), tonnes=sum(levels[b] / 100 * BIN_TONNES for b in order))


def reachable(blocked):
    dist = shortest("Depot", blocked)[0]
    back = shortest("Landfill", blocked)[0]
    return [b for b in BINS if b in dist and b in back] if "Landfill" in dist else []


# ------------------------------------------------------- fill-level model
def growth(t):
    """Integral of (1 + 0.4 sin(pi s / 12)) ds from 0 to t: busy daytime, quiet night."""
    return t + 0.4 * (12 / math.pi) * (1 - math.cos(math.pi * t / 12))


def level_at(l0, rate, t):
    return min(100.0, l0 + rate * growth(t))


def time_to_full(l0, rate, t_now):
    if level_at(l0, rate, t_now) >= 100:
        return t_now
    for t in np.arange(t_now, t_now + 48, 0.05):
        if level_at(l0, rate, t) >= 100:
            return float(t)
    return None


def clock(t):
    h = (6 + t) % 24
    hh, mm = int(h), int((h - int(h)) * 60)
    return f"{(hh % 12) or 12}:{mm:02d} {'AM' if hh < 12 else 'PM'}"


@st.cache_data
def gen_bins(seed):
    rng = np.random.default_rng(seed)
    return ({b: float(rng.uniform(0, 25)) for b in BINS},      # level at 6:00 AM (%)
            {b: float(rng.uniform(2.0, 7.0)) for b in BINS})   # fill rate (% per hour)


def sweep_order(bins):
    return sorted(bins, key=lambda b: math.atan2(XY[b][1], XY[b][0]))


EMPTY = dict(path=["Depot"], stop_at={}, km=0.0, mins=0.0, fuel=0.0, co2=0.0, trips=0, order=[], tonnes=0.0)


def plan(l0, rate, t_now, thr, look, cap, blocked, reports):
    ok = reachable(blocked)
    levels = {b: 100.0 if b in reports else level_at(l0[b], rate[b], t_now) for b in BINS}
    full_at = {b: time_to_full(l0[b], rate[b], t_now) if b not in reports else t_now for b in BINS}
    why = {}
    if not ok:
        return levels, full_at, why, EMPTY, EMPTY, ok
    for b in ok:
        if b in reports:
            why[b] = "Citizen report"
        elif levels[b] >= thr:
            why[b] = f"Above {thr}% full"
        elif full_at[b] is not None and full_at[b] - t_now <= look:
            why[b] = f"Full within {look:g} h"
    smart = make_route(best_order(list(why), blocked), levels, blocked, cap) if why else EMPTY
    normal = make_route(sweep_order(ok), levels, blocked, cap)
    return levels, full_at, why, smart, normal, ok


@st.cache_data
def weekly(seed, t_now, thr, look, cap, blocked):
    out = []
    for d in range(7):
        l0, rate = gen_bins(seed + 100 + d)
        *_, smart, normal, _ = plan(l0, rate, t_now, thr, look, cap, frozenset(blocked), frozenset())
        out.append((normal["fuel"] - smart["fuel"], normal["km"] - smart["km"],
                    (normal["co2"] - smart["co2"])))
    return out


# ------------------------------------------------------------------- map
def colour(level):
    return GREEN if level < 50 else AMBER if level < 70 else RED


def build_map(levels, full_at, t_now, route, blocked, title_route):
    fig = go.Figure()
    xs, ys, bx, by = [], [], [], []
    for (a, b) in ROADS:
        (xs if key(a, b) not in blocked else bx).extend([XY[a][0], XY[b][0], None])
        (ys if key(a, b) not in blocked else by).extend([XY[a][1], XY[b][1], None])
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#3a5273", width=3),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", line=dict(color=RED, width=3, dash="dot"),
                             hoverinfo="skip", showlegend=False))
    px, py = [XY[n][0] for n in route["path"]], [XY[n][1] for n in route["path"]]
    fig.add_trace(go.Scatter(x=px, y=py, mode="lines", line=dict(color="#2dd4bf", width=6),
                             opacity=.85, hoverinfo="skip", showlegend=False))
    for name, sym, col in (("Depot", "square", "#e8eef7"), ("Landfill", "diamond", "#a78bfa")):
        fig.add_trace(go.Scatter(x=[XY[name][0]], y=[XY[name][1]], mode="markers+text", text=[name],
                                 textposition="bottom center", textfont=dict(color="#c9d6ea", size=12),
                                 marker=dict(size=16, symbol=sym, color=col, line=dict(color="#0e1a2b", width=2)),
                                 hoverinfo="skip", showlegend=False))
    names = list(BINS)
    hover = [f"<b>{b}</b><br>{levels[b]:.0f}% full<br>full by "
             f"{clock(full_at[b]) if full_at[b] is not None else 'later than 48 h'}" for b in names]
    sizes = [16 + levels[b] * .2 for b in names]
    fig.add_trace(go.Scatter(
        x=[XY[b][0] for b in names], y=[XY[b][1] for b in names], mode="markers+text", text=names,
        textposition="top center", textfont=dict(color="#e8eef7", size=11), hovertext=hover,
        hoverinfo="text", showlegend=False,
        marker=dict(size=sizes, color=[colour(levels[b]) for b in names],
                    line=dict(color="#0e1a2b", width=2))))
    bins_idx = len(fig.data) - 1
    fig.add_trace(go.Scatter(x=[px[0]], y=[py[0]], mode="markers+text", text=["🚛"],
                             textfont=dict(size=24), marker=dict(size=14, color="rgba(0,0,0,0)"),
                             hoverinfo="skip", showlegend=False))
    truck_idx = len(fig.data) - 1
    frames = []
    if len(route["path"]) > 1:
        steps, path = 6, route["path"]
        for i in range(len(path) - 1):
            for s in range(steps):
                f = s / steps
                x = XY[path[i]][0] + f * (XY[path[i + 1]][0] - XY[path[i]][0])
                y = XY[path[i]][1] + f * (XY[path[i + 1]][1] - XY[path[i]][1])
                done = {b for b, idx in route["stop_at"].items() if idx <= i}
                frames.append(go.Frame(traces=[bins_idx, truck_idx], data=[
                    go.Scatter(marker=dict(color=[SKY if b in done else colour(levels[b]) for b in names])),
                    go.Scatter(x=[x], y=[y], text=["🚛"])]))
        frames.append(go.Frame(traces=[bins_idx, truck_idx], data=[
            go.Scatter(marker=dict(color=[SKY if b in route["stop_at"] else colour(levels[b]) for b in names])),
            go.Scatter(x=[px[-1]], y=[py[-1]], text=["🚛"])]))
    fig.frames = frames
    fig.update_layout(
        height=600, margin=dict(l=0, r=0, t=30, b=0), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#101e32", xaxis=dict(visible=False, range=[-1.8, 15]),
        yaxis=dict(visible=False, scaleanchor="x", range=[-5.2, 7.8]), title=dict(text=title_route, x=.01),
        font=dict(color="#e8eef7"),
        updatemenus=[dict(type="buttons", showactive=False, x=.01, y=.02, xanchor="left", yanchor="bottom",
                          bgcolor="#2dd4bf", font=dict(color="#0e1a2b", size=14),
                          buttons=[dict(label="  ▶  Send the truck  ", method="animate",
                                        args=[None, dict(frame=dict(duration=45, redraw=True),
                                                         fromcurrent=True, transition=dict(duration=0))])])]
        if frames else [])
    return fig


def kpi(col, value, label, colour_):
    col.markdown(f'<div class="cr-kpi" style="--c:{colour_}"><div class="cr-num">{value}</div>'
                 f'<div class="cr-lab">{label}</div></div>', unsafe_allow_html=True)


# ====================================================================== UI
st.markdown("""
<div class="cr-hero">
  <div class="cr-title">CleanRoute: the garbage truck that only goes where it's needed</div>
  <div class="cr-sub">The app predicts which bins are about to overflow, plans the shortest tour through
  them, and shows the kilometres, fuel and money saved against a normal fixed route.
  Bin sensors and city layout are simulated samples.</div>
</div>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Controls")
    t_now = st.slider("Time now", 0.0, 16.0, 9.0, 0.5,
                      format="%.1f h after 6 AM", help="0 = 6:00 AM, 9 = 3:00 PM")
    st.caption(f"Current time: **{clock(t_now)}**")
    thr = st.slider("Collect bins fuller than (%)", 40, 95, 70, 5)
    look = st.slider("Also collect bins full within (hours)", 0.0, 6.0, 2.0, 0.5)
    cap = st.slider("Truck capacity (tonnes)", 1.0, 5.0, 2.5, 0.5)
    price = st.number_input("Diesel price (₹ per litre)", 50.0, 200.0, 90.0, 1.0)
    st.header("City")
    seed = st.number_input("City day (changes the bin levels)", 0, 999, 5)
    labels = {f"{a} ↔ {b}": key(a, b) for a, b in sorted(ROADS)}
    chosen = st.multiselect("Block roads (accident or works)", list(labels))
    blocked = frozenset(labels[c] for c in chosen)
    reports = frozenset(st.multiselect("Citizens report overflowing bins", BINS))

l0, rate = gen_bins(int(seed))
levels, full_at, why, smart, normal, ok = plan(l0, rate, t_now, thr, look, cap, blocked, reports)
if len(ok) < len(BINS):
    st.warning("Blocked roads cut off: " + ", ".join(b for b in BINS if b not in ok) + ".")
if "Landfill" not in shortest("Depot", blocked)[0]:
    st.error("The depot cannot reach the landfill. Unblock a road.")
    st.stop()

saved_km, saved_fuel = normal["km"] - smart["km"], normal["fuel"] - smart["fuel"]
pct = saved_km / normal["km"] * 100 if normal["km"] else 0
c = st.columns(5)
kpi(c[0], f"{pct:.0f}%", f"less distance ({saved_km:.1f} km saved)", "#2dd4bf")
kpi(c[1], f"{saved_fuel:.1f} L", "diesel saved today", "#f59e0b")
kpi(c[2], f"₹{saved_fuel * price:,.0f}", "money saved today", "#a78bfa")
kpi(c[3], f"{normal['co2'] - smart['co2']:.1f} kg", "CO₂ not emitted", "#22c55e")
kpi(c[4], f"{len(why)} of {len(BINS)}", "bins need emptying now", "#38bdf8")
st.write("")

tab_map, tab_pred, tab_sav, tab_why = st.tabs(
    ["🗺️ Live map", "📈 Fill predictions", "💰 Savings", "📋 Why this route"])

with tab_map:
    n_g = sum(levels[b] < 50 for b in BINS)
    n_a = sum(50 <= levels[b] < 70 for b in BINS)
    n_r = sum(levels[b] >= 70 for b in BINS)
    st.markdown(
        f'<span class="cr-chip" style="background:{GREEN}">{n_g} bins under 50%</span>'
        f'<span class="cr-chip" style="background:{AMBER}">{n_a} bins 50–70%</span>'
        f'<span class="cr-chip" style="background:{RED}">{n_r} bins over 70%</span>'
        f'<span class="cr-chip" style="background:{SKY}">emptied by the truck</span>', unsafe_allow_html=True)
    view = st.radio("Show", ["CleanRoute plan", "Normal fixed route"], horizontal=True,
                    label_visibility="collapsed")
    route = smart if view == "CleanRoute plan" else normal
    if view == "CleanRoute plan" and not why:
        st.success("No bin needs emptying right now, so the truck stays at the depot.")
    st.plotly_chart(build_map(levels, full_at, t_now, route, blocked,
                              f"{view}: {route['km']:.1f} km, {route['mins']:.0f} min, "
                              f"{len(route['order'])} bins, {route['trips']} dump trip(s)"),
                    width="stretch")
    st.markdown('<div class="cr-note">Dotted red roads are blocked. Press ▶ to watch the truck work through '
                'the route; bins turn blue once emptied. Hover a bin for its level and overflow time.</div>',
                unsafe_allow_html=True)

with tab_pred:
    left, right = st.columns([3, 2])
    soonest = sorted(BINS, key=lambda b: full_at[b] if full_at[b] is not None else 99)[:5]
    pick = left.multiselect("Bins to plot", BINS, default=soonest)
    fig = go.Figure()
    ts = np.linspace(0, 18, 200)
    for b in pick:
        fig.add_trace(go.Scatter(x=ts, y=[level_at(l0[b], rate[b], t) for t in ts], name=b, mode="lines"))
    fig.add_hline(y=thr, line=dict(color=AMBER, dash="dash"), annotation_text=f"collect above {thr}%")
    fig.add_vline(x=t_now, line=dict(color="#e8eef7", dash="dot"), annotation_text="now")
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=20, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="#101e32", font=dict(color="#e8eef7"),
                      yaxis=dict(title="Bin fill level (%)", range=[0, 105]),
                      xaxis=dict(tickvals=list(range(0, 19, 3)), ticktext=[clock(t) for t in range(0, 19, 3)]),
                      legend=dict(orientation="h", y=-0.15))
    left.plotly_chart(fig, width="stretch")
    right.dataframe(pd.DataFrame({
        "Bin": BINS, "Now (%)": [round(levels[b]) for b in BINS],
        "Fills at (%/h)": [round(rate[b], 1) for b in BINS],
        "Full by": [clock(full_at[b]) if full_at[b] is not None else "later" for b in BINS],
    }).sort_values("Now (%)", ascending=False), hide_index=True, width="stretch", height=430)
    with st.expander("How the prediction works"):
        st.markdown(
            "Each bin fills at its own rate that is faster by day and slower at night, "
            "`rate(t) = r·(1 + 0.4·sin(πt/12))`. The fill level is the **integral** of that rate, "
            "`level(t) = start + ∫ rate dt`, and the app solves `level(t) = 100%` to predict the overflow time.")

with tab_sav:
    a, b = st.columns(2)
    comp = go.Figure()
    for metric, lab in (("km", "Distance (km)"), ("mins", "Time (min)"), ("fuel", "Diesel (L)")):
        comp.add_trace(go.Bar(name=lab, x=["Normal fixed route", "CleanRoute"],
                              y=[normal[metric], smart[metric]], text=[f"{normal[metric]:.1f}", f"{smart[metric]:.1f}"],
                              textposition="outside"))
    comp.update_layout(barmode="group", height=380, margin=dict(l=0, r=0, t=20, b=0),
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#101e32", font=dict(color="#e8eef7"),
                       title=dict(text="Today: before and after", x=.01))
    a.plotly_chart(comp, width="stretch")
    wk = weekly(int(seed), t_now, thr, look, cap, tuple(sorted(blocked)))
    days = ["Day 1", "Day 2", "Day 3", "Day 4", "Day 5", "Day 6", "Day 7"]
    wfig = go.Figure()
    wfig.add_trace(go.Bar(x=days, y=[w[0] * price for w in wk], name="Saved each day (₹)", marker_color="#2dd4bf"))
    wfig.add_trace(go.Scatter(x=days, y=np.cumsum([w[0] * price for w in wk]), name="Total so far (₹)",
                              mode="lines+markers", line=dict(color="#f59e0b", width=3)))
    wfig.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0), paper_bgcolor="rgba(0,0,0,0)",
                       plot_bgcolor="#101e32", font=dict(color="#e8eef7"), legend=dict(orientation="h", y=-0.15),
                       title=dict(text="One simulated week at this time of day", x=.01))
    b.plotly_chart(wfig, width="stretch")
    week_l = sum(w[0] for w in wk)
    st.info(f"Over a week the truck saves about **{week_l:.0f} L** of diesel (₹{week_l * price:,.0f}) and "
            f"**{sum(w[2] for w in wk):.0f} kg** of CO₂. At this pace that is roughly "
            f"**₹{week_l * price * 52 / 12:,.0f} a month**. Fuel is estimated at {LITRES_PER_KM} L per km.")

with tab_why:
    rows = [dict(Order=i + 1, Bin=bn, **{"Level now": f"{levels[bn]:.0f}%", "Reason": why[bn],
                 "Full by": clock(full_at[bn]) if full_at[bn] is not None else "later"})
            for i, bn in enumerate(smart["order"])]
    st.subheader("Bins the truck will visit")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.write("None right now.")
    st.subheader("Bins skipped")
    skipped = [dict(Bin=bn, **{"Level now": f"{levels[bn]:.0f}%",
                               "Reason": "Cut off by blocked roads" if bn not in ok else "Not needed yet",
                               "Full by": clock(full_at[bn]) if full_at[bn] is not None else "later"})
               for bn in BINS if bn not in why]
    st.dataframe(pd.DataFrame(skipped), hide_index=True, width="stretch") if skipped else st.write("None.")
    st.markdown(
        f"The truck carries **{smart['tonnes']:.1f} t** over **{smart['trips']} trip(s)** "
        f"(capacity {cap:g} t). The normal route empties all {len(ok)} bins, including ones that are mostly empty, "
        f"and carries {normal['tonnes']:.1f} t over {normal['trips']} trips.")
    with st.expander("The maths behind the route"):
        st.markdown(
            "- **Dijkstra's algorithm** finds the shortest road path between any two places, skipping blocked roads.\n"
            "- **Tour planning (travelling salesman):** start with the nearest bin each time, then use 2-opt swaps "
            "to remove crossings until the tour cannot get shorter.\n"
            "- **Cost model:** diesel = distance × 0.4 L/km, CO₂ = diesel × 2.68 kg/L.\n"
            "- **Capacity:** when the load would pass the truck's limit, it goes to the landfill and returns.")
