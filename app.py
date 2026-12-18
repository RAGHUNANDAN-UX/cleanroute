"""CleanRoute: smart garbage collection on a live Karnataka map."""
import json, math, heapq
from datetime import time
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Smart Waste Delivery", page_icon="🚛", layout="wide")

# name: (depot, [(area, lat, lon), ...]). Coordinates are approximate.
CITIES = {
    "Bengaluru": ((12.950, 77.530), [("Majestic",12.9767,77.5713),("KR Market",12.9606,77.5775),("MG Road",12.9756,77.6066),("Indiranagar",12.9719,77.6412),("Koramangala",12.9352,77.6245),("Jayanagar",12.925,77.5938),("Malleshwaram",13.0035,77.5709),("Rajajinagar",12.9915,77.5545),("Basavanagudi",12.9422,77.5739),("Shivajinagar",12.9857,77.6057)]),
    "Mysuru": ((12.280,76.645), [("Palace",12.3052,76.6552),("Devaraja Market",12.3108,76.6521),("Bus Stand",12.3085,76.658),("Railway Station",12.3163,76.645),("Kuvempunagar",12.285,76.625),("Gokulam",12.33,76.627),("Vijayanagar",12.335,76.61),("Nazarbad",12.308,76.67),("Saraswathipuram",12.30,76.63),("Chamundipuram",12.29,76.652)]),
    "Mangaluru": ((12.920,74.885), [("Hampankatta",12.87,74.843),("State Bank",12.863,74.837),("Central Market",12.865,74.839),("Kadri",12.885,74.856),("Bejai",12.889,74.842),("Urwa",12.893,74.831),("Kankanady",12.867,74.858),("Bunder",12.86,74.834),("Kodialbail",12.878,74.84),("Pumpwell",12.869,74.866)]),
    "Hubballi": ((15.390,75.090), [("Old Bus Stand",15.35,75.14),("Durgad Bail",15.347,75.138),("Railway Station",15.349,75.149),("Vidyanagar",15.368,75.124),("Keshwapur",15.357,75.152),("Gokul Road",15.355,75.11),("Unkal",15.375,75.11),("Lingaraj Nagar",15.365,75.135),("Old Hubli",15.335,75.13),("APMC Yard",15.34,75.10)]),
}
FILL0 = [62,75,40,55,48,30,66,35,52,44]              # % full at 6 AM
RATE  = [4.5,6.0,2.5,3.0,3.5,2.0,2.8,2.2,3.2,4.0]    # % per hour
OSRM = "https://router.project-osrm.org"

def lonlat(pts):
    return ";".join(f"{p[1]},{p[0]}" for p in pts)

def haversine(a, b):
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    h = math.sin((p2-p1)/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(math.radians(b[1]-a[1])/2)**2
    return 12742 * math.asin(math.sqrt(h))

@st.cache_data(ttl=3600, show_spinner=False)
def osrm_table(pts):
    r = requests.get(f"{OSRM}/table/v1/driving/{lonlat(pts)}?annotations=distance", timeout=10)
    r.raise_for_status()
    return [[d/1000 for d in row] for row in r.json()["distances"]]

@st.cache_data(ttl=3600, show_spinner=False)
def osrm_route(pts):
    r = requests.get(f"{OSRM}/route/v1/driving/{lonlat(pts)}?overview=full&geometries=geojson", timeout=15)
    r.raise_for_status()
    route = r.json()["routes"][0]
    return [[c[1], c[0]] for c in route["geometry"]["coordinates"]], [l["distance"]/1000 for l in route["legs"]]

def dijkstra(D, src, closed):
    best, heap = {src: (0, [src])}, [(0, src, [src])]
    while heap:
        d, u, path = heapq.heappop(heap)
        if d > best[u][0]:
            continue
        for v in range(len(D)):
            if v != u and frozenset((u, v)) != closed and d + D[u][v] < best.get(v, (math.inf,))[0]:
                best[v] = (d + D[u][v], path + [v])
                heapq.heappush(heap, (best[v][0], v, best[v][1]))
    return best

def shortest_tour(W, stops):
    """Exact travelling salesman (Held-Karp dynamic programming). Node 0 is the depot."""
    if not stops:
        return []
    dp = {(1 << i, i): (W[0][s], [s]) for i, s in enumerate(stops)}
    for mask in range(1, 1 << len(stops)):
        for i in range(len(stops)):
            if (mask, i) not in dp:
                continue
            cost, order = dp[mask, i]
            for j, s in enumerate(stops):
                if not mask & (1 << j):
                    key, c = (mask | 1 << j, j), cost + W[stops[i]][s]
                    if key not in dp or c < dp[key][0]:
                        dp[key] = (c, order + [s])
    full = (1 << len(stops)) - 1
    return min((dp[full, i][0] + W[s][0], dp[full, i][1]) for i, s in enumerate(stops))[1]

def with_dumps(order, fill, capacity):
    """Go back to the depot to unload whenever the truck would overflow."""
    seq, load = [0], 0
    for s in order:
        if load + fill[s] > capacity and load > 0:
            seq.append(0)
            load = 0
        seq.append(s)
        load += fill[s]
    return seq + [0] if order else seq

def expand(seq, paths):
    nodes = [0]
    for a, b in zip(seq, seq[1:]):
        nodes += paths[a][b][1][1:]
    return nodes

def length(nodes, D):
    return sum(D[a][b] for a, b in zip(nodes, nodes[1:]))

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Baloo+2:wght@600;800&display=swap');
.stApp{background:#0f1f1a;color:#eef5ea}
[data-testid="stSidebar"]{background:#16302a}
h1,h2,h3{font-family:'Baloo 2',sans-serif!important;color:#eef5ea!important}
[data-testid="stMetric"]{background:#16302a;border-left:5px solid #f6c12b;border-radius:10px;padding:10px 14px}
[data-testid="stMetric"] *, label, [data-testid="stSidebar"] p{color:#eef5ea!important}
.name-highlight{display:inline-block;background:#f6c12b;color:#0f1f1a!important;padding:2px 8px;border-radius:999px;font-weight:800}
</style>""", unsafe_allow_html=True)
st.title("🚛 Smart Delivery of Collected Waste")
st.write("A smart route that goes only where the bins need collection.")
st.markdown(
    "**Made by the team, CSE 1st Sem:** "
    "<span class='name-highlight'>Raghunandan</span>, "
    "<span class='name-highlight'>Puneeth</span>, "
    "<span class='name-highlight'>Manu</span>, "
    "<span class='name-highlight'>Prabhakar</span>, "
    "<span class='name-highlight'>Pancham</span>",
    unsafe_allow_html=True,
)

with st.sidebar:
    city = st.selectbox("City", list(CITIES))
    depot, bins = CITIES[city]
    names = ["Depot"] + [b[0] for b in bins]
    collection_time = st.time_input(
        "Collection time",
        value=time(8, 0),
        step=1800,
    )
    hour = collection_time.hour + collection_time.minute / 60 - 6
    threshold = st.slider("Collect bins above (%)", 40, 90, 70)
    ahead = st.slider("Also collect if full within (hours)", 0, 6, 2)
    reported = st.multiselect("Citizen reports: overflowing", names[1:])
    link = st.multiselect("Close the direct link between two stops", names, max_selections=2)
    capacity = st.slider("Truck capacity (% of one bin)", 200, 1000, 600, 50)
    kmpl = st.number_input("Diesel used (litres per km)", 0.1, 1.0, 0.35)
    price = st.number_input("Diesel price (₹ per litre)", 50.0, 150.0, 90.0)

pts = tuple([depot] + [(b[1], b[2]) for b in bins])
try:
    D, live = osrm_table(pts), True
except Exception:
    D, live = [[haversine(a, b) * 1.3 for b in pts] for a in pts], False
closed = frozenset(names.index(n) for n in link) if len(link) == 2 else None
paths = [dijkstra(D, i, closed) for i in range(len(pts))]
W = [[paths[i][j][0] for j in range(len(pts))] for i in range(len(pts))]

fill = [0] + [max(0, min(100, f + r * hour)) for f, r in zip(FILL0, RATE)]
for n in reported:
    fill[names.index(n)] = 100
eta = [0] + [(100 - fill[i]) / RATE[i-1] for i in range(1, len(pts))]
chosen = [i for i in range(1, len(pts)) if fill[i] >= threshold or eta[i] <= ahead]

smart = expand(with_dumps(shortest_tour(W, chosen), fill, capacity), paths)
fixed = expand(with_dumps(list(range(1, len(pts))), fill, capacity), paths)
km_s, km_f = length(smart, D), length(fixed, D)
saved = km_f - km_s

c = st.columns(5)
c[0].metric("Bins to collect", f"{len(chosen)} of {len(bins)}")
c[1].metric("Distance", f"{km_s:.1f} km", f"{-saved:.1f} km", delta_color="inverse")
c[2].metric("Diesel saved", f"{saved*kmpl:.1f} L")
c[3].metric("Money saved", f"₹{saved*kmpl*price:,.0f}")
c[4].metric("CO₂ avoided", f"{saved*kmpl*2.68:.1f} kg")

def geometry(nodes):
    coords = [pts[i] for i in nodes]
    if len(coords) < 2:
        return [list(p) for p in coords], []
    if live:
        try:
            return osrm_route(tuple(coords))
        except Exception:
            pass
    return [list(p) for p in coords], [D[a][b] for a, b in zip(nodes, nodes[1:])]

path, legs = geometry(smart)
fpath, _ = geometry(fixed)
total, run, events = sum(legs) or 1, 0, []
for node, d in zip(smart[1:], legs):
    run += d
    events.append({"node": node, "at": run / total})

data = {"pts": pts, "names": names, "fill": fill, "chosen": chosen, "path": path,
        "fixed": fpath, "events": events, "km": km_s}

MAP = """
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<style>body{margin:0;font-family:sans-serif}#map{height:600px;border-radius:14px}
#hud{position:absolute;z-index:999;left:12px;bottom:12px;background:#0f1f1aee;color:#fff;padding:12px 16px;border-radius:12px;min-width:250px}
button,select{background:#f6c12b;border:0;border-radius:7px;padding:7px 12px;font-weight:700;margin:6px 4px 0 0;cursor:pointer}
.bin{width:30px;height:30px;border-radius:50%;border:3px solid #fff;color:#fff;font:700 11px/30px sans-serif;text-align:center;box-shadow:0 2px 8px #0008}
.truck{font-size:32px;filter:drop-shadow(0 3px 4px #000)}</style>
<div id="map"></div>
<div id="hud"><div id="msg">Flying into the city…</div><div id="stat"></div>
<button id="play">▶ Start collection</button><button id="reset">↺ Reset</button>
<select id="speed"><option value="12">Slow</option><option value="7" selected>Normal</option><option value="3">Fast</option></select>
<label><input type="checkbox" id="follow"> Follow truck</label></div>
<script>
const d=__DATA__, $=id=>document.getElementById(id);
const tile=u=>L.tileLayer(u,{maxZoom:19,attribution:'© OpenStreetMap, Esri'});
const street=tile('https://tile.openstreetmap.org/{z}/{x}/{y}.png');
const sat=tile('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}');
const map=L.map('map',{layers:[street]}).setView([14.7,76.2],7);
L.control.layers({'Street':street,'Satellite':sat},null,{collapsed:false}).addTo(map);
setTimeout(()=>map.flyToBounds(L.latLngBounds(d.pts),{padding:[50,50],duration:3}),900);
L.polyline(d.fixed,{color:'#d7263d',weight:3,dashArray:'6 8',opacity:.7}).addTo(map).bindTooltip('Old fixed route');
L.polyline(d.path,{color:'#0b3d2e',weight:9,opacity:.55}).addTo(map);
const done=L.polyline([],{color:'#f6c12b',weight:6}).addTo(map);
const icon=(h,c,s)=>L.divIcon({html:h,className:c,iconSize:[s,s],iconAnchor:[s/2,s/2]});
const color=i=>d.fill[i]>=80?'#d7263d':d.fill[i]>=60?'#f08a24':'#2a9d5c';
const binIcon=(i,ok)=>icon(`<div class="bin" style="background:${ok?'#1d6fd8':color(i)}">${ok?'✓':Math.round(d.fill[i])}</div>`,'',36);
const bins=d.pts.map((p,i)=>L.marker(p,{icon:i?binIcon(i,false):icon('<div class="truck">🏭</div>','',36)})
 .addTo(map).bindTooltip(d.names[i]+(i?` · ${Math.round(d.fill[i])}% full`:'')));
const truck=L.marker(d.pts[0],{icon:icon('<div class="truck">🚛</div>','',36),zIndexOffset:2000}).addTo(map);
const cum=[0];for(let i=1;i<d.path.length;i++)cum.push(cum[i-1]+map.distance(d.path[i-1],d.path[i]));
const len=cum[cum.length-1];
let t=0,last=null,on=false,got=new Set();
function draw(){
 let s=t*len,i=1;while(i<cum.length-1&&cum[i]<s)i++;
 if(d.path.length>1){const a=d.path[i-1],b=d.path[i],f=(s-cum[i-1])/((cum[i]-cum[i-1])||1),
 p=[a[0]+(b[0]-a[0])*f,a[1]+(b[1]-a[1])*f];truck.setLatLng(p);done.setLatLngs(d.path.slice(0,i).concat([p]));
 if($('follow').checked&&on)map.setView(p,15,{animate:false});}
 d.events.forEach(e=>{if(t>=e.at-.001&&d.chosen.includes(e.node)&&!got.has(e.node)){got.add(e.node);
 bins[e.node].setIcon(binIcon(e.node,true));$('msg').textContent='Emptied '+d.names[e.node];}});
 $('stat').textContent=`${(t*d.km).toFixed(1)} of ${d.km.toFixed(1)} km · ${got.size}/${d.chosen.length} bins`;
}
function step(ts){if(!on)return;if(last!==null)t=Math.min(1,t+(ts-last)/($('speed').value*len/1000*100+8000));
 last=ts;draw();if(t<1)requestAnimationFrame(step);else{on=false;$('msg').textContent='Route complete ✅';$('play').textContent='▶ Start collection';}}
$('play').onclick=()=>{if(!d.chosen.length){$('msg').textContent='No bin needs collection yet';return;}
 if(t>=1)reset();on=!on;last=null;$('play').textContent=on?'⏸ Pause':'▶ Resume';if(on){$('msg').textContent='Truck on the way';requestAnimationFrame(step);}};
function reset(){on=false;t=0;got.clear();bins.forEach((b,i)=>i&&b.setIcon(binIcon(i,false)));draw();
 $('msg').textContent='Ready';$('play').textContent='▶ Start collection';}
$('reset').onclick=reset;draw();
</script>"""
st.iframe(MAP.replace("__DATA__", json.dumps(data)), height=610)
if live:
    st.caption("Distances and roads: OpenStreetMap via OSRM. Bin levels are simulated, not live sensors.")
else:
    st.warning("Road routing is unreachable, so lines are straight and distances estimated. Refresh to retry.")

left, right = st.columns([3, 2])
with left:
    st.subheader("Why this route")
    st.dataframe(pd.DataFrame([{
        "Area": names[i], "Fill %": round(fill[i]), "Full in (h)": round(eta[i], 1),
        "Decision": f"Stop {[n for n in smart if n in chosen].index(i)+1}" if i in chosen and i in smart else "Skip",
    } for i in range(1, len(pts))]), hide_index=True, width="stretch")
with right:
    st.subheader("7-day distance (km)")
    level, week = fill[:], []
    for day in range(1, 8):
        need = [i for i in range(1, len(pts)) if level[i] >= threshold or (100-level[i]) / RATE[i-1] <= ahead]
        week.append({"Day": day,
            "Smart": length(expand(with_dumps(shortest_tour(W, need), level, capacity), paths), D),
            "Fixed": length(expand(with_dumps(list(range(1, len(pts))), level, capacity), paths), D)})
        level = [0] + [min(100, (0 if i in need else level[i]) + RATE[i-1] * 8) for i in range(1, len(pts))]
    st.line_chart(pd.DataFrame(week).set_index("Day"), color=["#d7263d", "#f6c12b"])
    st.caption("Assumes 8 hours of filling per day.")

with st.expander("The engineering maths"):
    st.latex(r"f(t)=\min\left(100,\;f_0+\int_0^t r\,dt\right),\qquad t_{full}=\frac{100-f}{r}")
    st.write("**Dijkstra** finds the shortest way between stops, even with a link closed. "
             "**Held-Karp dynamic programming** finds the shortest visiting order (travelling salesman). "
             "Truck capacity decides when it returns to the depot to unload.")
