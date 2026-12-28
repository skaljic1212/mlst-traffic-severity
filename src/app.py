import argparse, json, sys, threading, webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ap = argparse.ArgumentParser(description="Interactive collision severity estimator in the browser.")
ap.add_argument("--base", default=str(Path(__file__).resolve().parent.parent))
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--no-browser", action="store_true")
ARGS = ap.parse_args()
BASE = Path(ARGS.base).resolve()
PORT = ARGS.port
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import ts_common as tc

MODEL = joblib.load(BASE / "models" / "selected_pipeline.joblib")
SCHEMA = json.loads((BASE / "models" / "input_schema.json").read_text())
WEIGHTS = tc.load_decision_weights(BASE / "models")

LABEL_FIX = {
    ("junction_control", "-1"): "None (not at a junction)",
    ("carriageway_hazards", "0"): "None",
    ("pedestrian_crossing", "0"): "None within 50 m",
    ("junction_detail", "0"): "Not at a junction",
    ("second_road_class", "0"): "No second road",
    ("trunk_road_flag", "1"): "Trunk (National Highways)",
}
BASE_RATES = {"Slight": 0.745, "Serious": 0.241, "Fatal": 0.0136}
SELECTS = {
    "first_road_class": "Road class", "road_type": "Road type", "junction_detail": "Junction",
    "junction_control": "Junction control", "second_road_class": "Second road", "pedestrian_crossing": "Pedestrian crossing",
    "trunk_road_flag": "Trunk road", "light_conditions": "Light", "weather_conditions": "Weather",
    "road_surface_conditions": "Road surface", "carriageway_hazards": "Hazard on the road",
}
VEHICLES = [("veh_car", "🚗", "Car"), ("veh_motorcycle", "🏍️", "Motorcycle"), ("veh_pedal_cycle", "🚲", "Bicycle"),
            ("veh_light_goods", "🚐", "Van"), ("veh_heavy_goods", "🚛", "Lorry"), ("veh_bus", "🚌", "Bus"),
            ("veh_other", "🛻", "Other")]
DAYS = [("2", "Mon"), ("3", "Tue"), ("4", "Wed"), ("5", "Thu"), ("6", "Fri"), ("7", "Sat"), ("1", "Sun")]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PRESETS = {
    "Rural road at night": dict(tc.DEMO_SCENARIO),
    "City centre, rush hour": {**tc.DEMO_SCENARIO, "first_road_class": "3", "road_type": "6", "junction_detail": "16",
                               "junction_control": "2", "second_road_class": "4", "pedestrian_crossing": "15",
                               "light_conditions": "1", "weather_conditions": "1", "road_surface_conditions": "1",
                               "urban_or_rural_area": "1", "day_of_week": "4", "speed_limit": 30.0, "hour": 8, "month": 10.0},
    "Motorway in the rain": {**tc.DEMO_SCENARIO, "first_road_class": "1", "road_type": "3", "trunk_road_flag": "1",
                             "light_conditions": "1", "hour": 15, "speed_limit": 70.0, "day_of_week": "6",
                             "veh_heavy_goods": "1", "month": 11.0},
    "Motorcycle, country lane": {**tc.DEMO_SCENARIO, "first_road_class": "6", "light_conditions": "1",
                                 "weather_conditions": "1", "road_surface_conditions": "1", "hour": 14,
                                 "day_of_week": "1", "month": 7.0, "veh_motorcycle": "1", "veh_car": "0"},
    "Cyclist at a junction": {**tc.DEMO_SCENARIO, "first_road_class": "6", "road_type": "6", "junction_detail": "13",
                              "junction_control": "4", "second_road_class": "6", "light_conditions": "1",
                              "weather_conditions": "1", "road_surface_conditions": "1", "urban_or_rural_area": "1",
                              "speed_limit": 30.0, "hour": 17, "day_of_week": "3", "month": 5.0, "veh_pedal_cycle": "1"},
}


def label(f, c):
    return LABEL_FIX.get((f, c)) or SCHEMA["categorical"][f]["labels"].get(c, c)


def select(f):
    opts = "".join(f'<option value="{c}">{label(f, c)}</option>' for c in SCHEMA["categorical"][f]["codes_seen_in_development"])
    return f'<label class="fld"><span>{SELECTS[f]}</span><select name="{f}">{opts}</select></label>'


def segmented(name, items, title, cls=""):
    btns = "".join(f'<button type="button" data-v="{v}">{t}</button>' for v, t in items)
    return f'<div class="fld {cls}"><span>{title}</span><div class="seg" data-name="{name}">{btns}</div></div>'


def tiles(name, items, title, cls=""):
    btns = "".join(f'<button type="button" class="tile" data-v="{v}"><i>{e}</i><b>{t}</b></button>' for v, e, t in items)
    return f'<div class="fld {cls}"><span>{title}</span><div class="tiles" data-name="{name}">{btns}</div></div>'


def arc(f0, f1, r=88, cx=110, cy=110):
    import math
    a0, a1 = math.pi * (1 - f0), math.pi * (1 - f1)
    x0, y0 = cx + r * math.cos(a0), cy - r * math.sin(a0)
    x1, y1 = cx + r * math.cos(a1), cy - r * math.sin(a1)
    return f"M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {x1:.1f},{y1:.1f}"


LIGHT = [("1", "☀️", "Daylight"), ("4", "💡", "Street lights on"), ("5", "🔦", "Lights off"), ("6", "🌑", "No lighting")]
WEATHER = [("1", "🌤️", "Fine"), ("2", "🌧️", "Rain"), ("3", "🌨️", "Snow"), ("4", "💨", "High winds"), ("7", "🌫️", "Fog")]
SURFACE = [("1", "🟫", "Dry"), ("2", "💧", "Wet"), ("3", "❄️", "Snow"), ("4", "🧊", "Ice"), ("5", "🌊", "Flood")]


def page():
    speeds = "".join(f'<button type="button" class="sign" data-v="{v}"><span>{v}</span></button>' for v in (20, 30, 40, 50, 60, 70))
    road = (f'<div class="fld wide2"><span>Speed limit</span><div class="signs" data-name="speed_limit">{speeds}</div></div>'
            + segmented("urban_or_rural_area", [("1", "🏙️ Urban"), ("2", "🌾 Rural")], "Area")
            + "".join(select(f) for f in ["first_road_class", "road_type", "trunk_road_flag", "junction_detail",
                                          "junction_control", "second_road_class", "pedestrian_crossing"]))
    month_opts = "".join(f'<option value="{i + 1}">{m}</option>' for i, m in enumerate(MONTHS))
    cond = (tiles("light_conditions", LIGHT, "Light", "full")
            + tiles("weather_conditions", WEATHER, "Weather", "full")
            + tiles("road_surface_conditions", SURFACE, "Road surface", "full")
            + '<div class="fld wide2"><span>Time of day <b id="hourv"></b></span><input type="range" name="hour" min="0" max="23" step="1"><div class="ticks"><i>00</i><i>06</i><i>12</i><i>18</i><i>23</i></div></div>'
            + f'<label class="fld"><span>Month</span><select name="month">{month_opts}</select></label>'
            + segmented("day_of_week", DAYS, "Day of week", "wide2")
            + select("carriageway_hazards"))
    veh = "".join(f'<button type="button" class="veh" data-name="{n}"><i>{e}</i><b>{t}</b></button>' for n, e, t in VEHICLES)
    presets = "".join(f'<button type="button" class="chip" data-p="{k}">{k}</button>' for k in PRESETS)
    labels = {f: {c: label(f, c) for c in SCHEMA["categorical"][f]["codes_seen_in_development"]} for f in tc.CATEGORICAL}
    g_low, g_mid, g_high = arc(0.0, 0.5), arc(0.5, 0.739), arc(0.739, 1.0)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Collision Severity Estimator</title><style>
*{{box-sizing:border-box}}
:root{{--ink:#111418;--ink2:#262b31;--mist:#eef0f3;--line:#e2e5e9;--muted:#6b7480;--amber:#f2a900;--red:#c8102e;--green:#2f9e6b;--slate:#8fa3b8}}
body{{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;background:var(--mist);color:var(--ink);-webkit-font-smoothing:antialiased}}
header{{background:radial-gradient(1200px 300px at 85% -40%,#3a3220 0%,transparent 60%),var(--ink);color:#fff;padding:26px 40px 64px;position:relative;overflow:hidden}}
.hrow{{display:flex;align-items:center;gap:16px;max-width:1500px}}
.logo{{width:50px;height:50px;border-radius:14px;background:var(--amber);display:grid;place-items:center;font-size:26px;box-shadow:0 6px 20px rgba(242,169,0,.35)}}
header h1{{margin:0;font-size:24px;letter-spacing:-.3px}} header p{{margin:4px 0 0;color:#a9b1bc;font-size:14px}}
.lane{{position:absolute;left:0;right:0;bottom:26px;height:4px;background:repeating-linear-gradient(90deg,rgba(242,169,0,.55) 0 46px,transparent 46px 88px)}}
.presets{{max-width:1500px;margin:-34px auto 0;padding:0 40px;display:flex;gap:8px;flex-wrap:wrap;align-items:center;position:relative}}
.chip{{border:none;background:#fff;border-radius:999px;padding:10px 16px;font-size:13px;font-weight:600;cursor:pointer;color:var(--ink2);box-shadow:0 2px 8px rgba(16,24,40,.12);transition:.15s}}
.chip:hover{{transform:translateY(-1px)}} .chip.on{{background:var(--amber);color:var(--ink)}}
main{{display:grid;grid-template-columns:minmax(0,1fr) 410px;gap:26px;padding:22px 40px 40px;max-width:1500px;margin:0 auto}}
.card{{background:#fff;border-radius:18px;padding:22px 24px;margin-bottom:20px;box-shadow:0 1px 3px rgba(16,24,40,.06),0 8px 24px rgba(16,24,40,.04)}}
.card h2{{margin:0 0 16px;font-size:16px;display:flex;align-items:center;gap:10px}}
.card h2 em{{font-style:normal;width:32px;height:32px;border-radius:10px;background:var(--mist);display:grid;place-items:center;font-size:17px}}
.card h2 small{{font-weight:400;color:var(--muted);font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px 18px}}
.fld{{display:flex;flex-direction:column;gap:7px;min-width:0}} .fld.wide2{{grid-column:span 2}} .fld.full{{grid-column:1/-1}}
.fld>span{{font-size:11.5px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.5px}}
.fld>span b{{color:var(--ink);text-transform:none;letter-spacing:0;font-size:14px;margin-left:6px}}
select{{appearance:none;width:100%;font-size:14px;padding:11px 34px 11px 12px;border:1px solid var(--line);border-radius:11px;background:#fff url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8'%3E%3Cpath d='M1 1l5 5 5-5' stroke='%236b7480' stroke-width='1.6' fill='none'/%3E%3C/svg%3E") no-repeat right 12px center;color:var(--ink);text-overflow:ellipsis;cursor:pointer;transition:.15s}}
select:hover{{border-color:#c5cad1}} select:focus,button:focus-visible{{outline:2px solid var(--amber);outline-offset:2px}}
.signs{{display:flex;gap:10px;align-items:center;height:58px}}
.sign{{width:52px;height:52px;border-radius:50%;background:#fff;border:6px solid var(--red);display:grid;place-items:center;cursor:pointer;padding:0;opacity:.45;transform:scale(.88);transition:.18s}}
.sign span{{font-weight:800;font-size:17px;color:#111;font-family:Arial,Helvetica,sans-serif}}
.sign:hover{{opacity:.8}} .sign.on{{opacity:1;transform:scale(1.08);box-shadow:0 6px 18px rgba(200,16,46,.3)}}
.seg{{display:flex;background:var(--mist);border-radius:11px;padding:3px;gap:3px}}
.seg button{{flex:1;border:none;background:transparent;padding:9px 0;border-radius:9px;font-size:14px;cursor:pointer;color:var(--ink2);transition:.15s}}
.seg button.on{{background:#fff;box-shadow:0 1px 4px rgba(0,0,0,.14);font-weight:700;color:var(--ink)}}
.tiles{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px}}
.tile{{border:1.5px solid var(--line);background:#fff;border-radius:12px;padding:10px 6px;cursor:pointer;display:flex;align-items:center;gap:8px;transition:.15s;min-width:0}}
.tile i{{font-style:normal;font-size:19px}} .tile b{{font-size:13px;font-weight:600;color:var(--ink2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.tile:hover{{border-color:#c5cad1}} .tile.on{{border-color:var(--amber);background:#fff8e6;box-shadow:0 0 0 3px rgba(242,169,0,.15)}}
input[type=range]{{-webkit-appearance:none;width:100%;height:8px;border-radius:4px;background:linear-gradient(90deg,#1d2b4f,#f6c66b 30%,#ffe9a8 50%,#f6a35b 75%,#1d2b4f);margin:14px 0 4px;cursor:pointer}}
input[type=range]::-webkit-slider-thumb{{-webkit-appearance:none;width:22px;height:22px;border-radius:50%;background:#fff;border:3px solid var(--ink);box-shadow:0 2px 6px rgba(0,0,0,.25)}}
.ticks{{display:flex;justify-content:space-between;font-size:11px;color:var(--muted)}} .ticks i{{font-style:normal}}
.vehs{{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:10px}}
.veh{{border:1.5px solid var(--line);background:#fff;border-radius:16px;padding:16px 4px 12px;cursor:pointer;display:flex;flex-direction:column;align-items:center;gap:7px;transition:.18s}}
.veh i{{font-style:normal;font-size:30px;filter:grayscale(1);opacity:.4;transition:.18s}} .veh b{{font-size:13px;font-weight:600;color:var(--muted)}}
.veh:hover{{transform:translateY(-2px)}} .veh.on{{border-color:var(--amber);background:#fff8e6;box-shadow:0 0 0 3px rgba(242,169,0,.15)}} .veh.on i{{filter:none;opacity:1;transform:scale(1.1)}} .veh.on b{{color:var(--ink)}}
aside{{position:sticky;top:20px;align-self:start}}
.res{{background:var(--ink);color:#fff;border-radius:20px;padding:22px 24px 20px;position:relative;overflow:hidden;transition:box-shadow .4s}}
.res::before{{content:"";position:absolute;inset:-40% -20% auto auto;width:280px;height:280px;border-radius:50%;background:var(--glow,#8fa3b8);opacity:.22;filter:blur(40px);transition:background .4s}}
.res small{{color:#a9b1bc;font-size:11.5px;font-weight:700;text-transform:uppercase;letter-spacing:.6px;position:relative}}
.top2{{display:flex;justify-content:space-between;align-items:flex-start;position:relative}}
.badge{{display:inline-block;margin:10px 0 0;padding:6px 18px;border-radius:12px;font-size:32px;font-weight:800;letter-spacing:-.5px;}}
.gauge{{position:relative;width:220px;margin:14px auto 0}} .gauge svg{{display:block}}
.gauge .val{{text-align:center;margin-top:6px}} .gauge .val b{{font-size:34px;letter-spacing:-1px}} .gauge .val span{{display:block;font-size:12px;color:#a9b1bc}}

.glab{{display:flex;justify-content:space-between;width:220px;margin:4px auto 0;font-size:11px;color:#a9b1bc}}
.story{{position:relative;font-size:14px;line-height:1.5;color:#d6dbe2;margin-top:14px;padding-top:14px;border-top:1px solid rgba(255,255,255,.1)}}
.panel{{background:#fff;border-radius:18px;padding:18px 22px;margin-top:14px;box-shadow:0 1px 3px rgba(16,24,40,.06)}}
.panel h3{{margin:0 0 12px;font-size:12px;text-transform:uppercase;letter-spacing:.5px;color:var(--muted)}}
.stack{{display:flex;height:16px;border-radius:8px;overflow:hidden;margin-bottom:14px}} .stack div{{transition:width .4s}}
.row{{display:grid;grid-template-columns:14px 1fr auto;align-items:center;gap:10px;font-size:14px;padding:6px 0;border-bottom:1px solid var(--line)}} .row:last-child{{border-bottom:none}}
.dot{{width:12px;height:12px;border-radius:4px}} .row i{{font-style:normal;color:var(--muted);font-size:12px;margin-left:6px}}
.mult{{font-size:12px;font-weight:700;padding:2px 7px;border-radius:6px;margin-left:8px}}
.why table{{width:100%;border-collapse:collapse;font-size:13px}} .why td{{padding:6px 0;border-bottom:1px solid var(--line)}} .why td:last-child{{text-align:right;font-variant-numeric:tabular-nums}}
.why tr.win td{{font-weight:800}} .why tr:last-child td{{border-bottom:none}} .why p{{margin:0 0 6px;font-size:13px;color:var(--muted)}}
.note{{font-size:12px;color:var(--muted);line-height:1.55;margin-top:14px;padding:0 6px}}
.warn{{margin-top:12px;background:#fdecee;color:var(--red);border-radius:12px;padding:10px 14px;font-size:13px}}
@media(max-width:1150px){{main{{grid-template-columns:1fr}} aside{{position:static}} .vehs{{grid-template-columns:repeat(4,1fr)}} .tiles{{grid-template-columns:repeat(3,1fr)}}}}
</style></head><body>
<header><div class="hrow"><div class="logo">🚦</div><div><h1>Collision Severity Estimator</h1><p>Given the conditions before impact, how severe is an injury collision likely to be? · MLST project 09 · DfT STATS19 2025</p></div></div><div class="lane"></div></header>
<div class="presets">{presets}</div>
<main><form id="f" onsubmit="return false">
<section class="card"><h2><em>🛣️</em>Road</h2><div class="grid">{road}</div></section>
<section class="card"><h2><em>🌦️</em>Conditions</h2><div class="grid">{cond}</div></section>
<section class="card"><h2><em>🚘</em>Vehicles involved <small>tap to toggle</small></h2><div class="vehs">{veh}</div></section>
</form>
<aside>
<div class="res" id="res"><div class="top2"><div><small>Predicted severity</small><div><span class="badge" id="badge">…</span></div></div></div>
<div class="gauge"><svg width="220" height="122" viewBox="0 0 220 122">
<path d="{g_low}" stroke="#2f9e6b" stroke-width="16" fill="none" stroke-linecap="round"/>
<path d="{g_mid}" stroke="#f2a900" stroke-width="16" fill="none"/>
<path d="{g_high}" stroke="#c8102e" stroke-width="16" fill="none" stroke-linecap="round"/>
<g id="needle"><line x1="110" y1="110" x2="42" y2="110" stroke="#fff" stroke-width="4" stroke-linecap="round"/><circle cx="110" cy="110" r="9" fill="#fff"/><circle cx="110" cy="110" r="4" fill="#111418"/></g>
</svg><div class="glab"><span>0.1×</span><span>1×</span><span>10×</span></div><div class="val"><b id="mult">–</b><span>Fatal risk vs an average collision</span></div></div>
<div class="story" id="story"></div></div>
<div class="panel"><h3>Probabilities</h3><div class="stack" id="stack"></div><div id="rows"></div></div>
<div class="panel why" id="why"></div><div id="warn"></div>
<div class="note">Model-estimated probabilities, assuming an injury collision has already happened; the model does not predict whether one will. "Fatal" flags a high-risk profile, not a likely death. Retrospective study of police-recorded collisions; not for operational use.</div>
</aside></main>
<script>
const PRESETS={json.dumps(PRESETS)};
const RATES={json.dumps(BASE_RATES)};
const W={json.dumps(dict(zip(tc.CLASS_NAMES, WEIGHTS)))};
const LAB={json.dumps(labels)};
const MON={json.dumps(["January","February","March","April","May","June","July","August","September","October","November","December"])};
const COL={{Slight:"#8fa3b8",Serious:"#f2a900",Fatal:"#c8102e"}};
const TXT={{Slight:"#111418",Serious:"#111418",Fatal:"#fff"}};
const VEH={json.dumps({n: t.lower() for n, e, t in VEHICLES})};
const state={{}}, f=document.getElementById("f");
function setVal(k,v){{
  v=String(k==="speed_limit"||k==="month"?parseInt(v):v); state[k]=v;
  const el=f.elements[k]; if(el&&el.type!=="button") el.value=v;
  document.querySelectorAll(`[data-name="${{k}}"] [data-v]`).forEach(b=>b.classList.toggle("on",b.dataset.v===v));
  document.querySelectorAll(`.veh[data-name="${{k}}"]`).forEach(b=>b.classList.toggle("on",v==="1"));
  if(k==="hour") document.getElementById("hourv").textContent=String(v).padStart(2,"0")+":00";
}}
function load(p,name){{ for(const[k,v] of Object.entries(p)) setVal(k,v); document.querySelectorAll(".chip").forEach(c=>c.classList.toggle("on",c.dataset.p===name)); run(); }}
function clearChip(){{ document.querySelectorAll(".chip").forEach(c=>c.classList.remove("on")); }}
f.addEventListener("input",e=>{{ if(e.target.name){{ setVal(e.target.name,e.target.value); clearChip(); run(); }} }});
document.querySelectorAll("[data-name] [data-v]").forEach(b=>b.onclick=()=>{{ setVal(b.closest("[data-name]").dataset.name,b.dataset.v); clearChip(); run(); }});
document.querySelectorAll(".veh").forEach(b=>b.onclick=()=>{{ setVal(b.dataset.name,state[b.dataset.name]==="1"?"0":"1"); clearChip(); run(); }});
document.querySelectorAll(".chip").forEach(c=>c.onclick=()=>load(PRESETS[c.dataset.p],c.dataset.p));
let ang=0,raf; function animNeedle(to){{ cancelAnimationFrame(raf); const from=ang,t0=performance.now(); const step=n=>{{ const k=Math.min(1,Math.max(0,(n-t0)/500)), e=1-Math.pow(1-k,3); ang=from+(to-from)*e; document.getElementById("needle").setAttribute("transform",`rotate(${{ang}} 110 110)`); if(k<1) raf=requestAnimationFrame(step); }}; raf=requestAnimationFrame(step); clearTimeout(animNeedle.t); animNeedle.t=setTimeout(()=>{{ cancelAnimationFrame(raf); ang=to; document.getElementById("needle").setAttribute("transform",`rotate(${{to}} 110 110)`); }},650); }}
let t; function run(){{ clearTimeout(t); t=setTimeout(go,50); }}
function story(){{
  const day=LAB.day_of_week[state.day_of_week], h=String(state.hour).padStart(2,"0")+":00";
  const area=state.urban_or_rural_area==="1"?"an urban":state.urban_or_rural_area==="2"?"a rural":"a";
  const rc=LAB.first_road_class[state.first_road_class], rt=LAB.road_type[state.road_type].toLowerCase();
  const v=Object.keys(VEH).filter(k=>state[k]==="1").map(k=>VEH[k]);
  const vs=v.length?v.join(", ").replace(/, ([^,]*)$/," and $1"):"no listed vehicle";
  return `${{day}} at ${{h}} in ${{MON[state.month-1]}} on ${{area}} ${{rc}} road (${{rt}}, ${{state.speed_limit}} mph). ${{LAB.light_conditions[state.light_conditions]}}, ${{LAB.weather_conditions[state.weather_conditions].toLowerCase()}}, ${{LAB.road_surface_conditions[state.road_surface_conditions].toLowerCase()}} surface. Involving: ${{vs}}.`;
}}
async function go(){{
  const r=await fetch("/predict",{{method:"POST",body:JSON.stringify(state)}}); const j=await r.json();
  const c=j.predicted_class, p=j.probabilities;
  const b=document.getElementById("badge"); b.textContent=c; b.style.background=COL[c]; b.style.color=TXT[c];
  document.getElementById("res").style.setProperty("--glow",COL[c]);
  const m=p.Fatal/RATES.Fatal, fr=Math.min(1,Math.max(0,(Math.log10(m)+1)/2));
  animNeedle(fr*180);
  document.getElementById("mult").textContent=(m<10?m.toFixed(1):Math.round(m))+"×";
  document.getElementById("story").textContent=story();
  document.getElementById("stack").innerHTML=Object.entries(p).map(([k,v])=>`<div style="width:${{v*100}}%;background:${{COL[k]}}"></div>`).join("");
  document.getElementById("rows").innerHTML=Object.entries(p).map(([k,v])=>{{const x=v/RATES[k];const up=x>=1;return `<div class="row"><div class="dot" style="background:${{COL[k]}}"></div><div><b>${{k}}</b><i>avg ${{(RATES[k]*100).toFixed(1)}}%</i></div><div><b>${{(v*100).toFixed(1)}}%</b><span class="mult" style="background:${{up?"#fdecee":"#e8f5ee"}};color:${{up?"#c8102e":"#2f9e6b"}}">${{x.toFixed(1)}}×</span></div></div>`}}).join("");
  const sc=Object.fromEntries(Object.entries(p).map(([k,v])=>[k,v*W[k]]));
  document.getElementById("why").innerHTML=`<h3>Why this class?</h3><p>Each probability is multiplied by its decision weight; the highest score wins.</p><table>${{Object.entries(sc).map(([k,v])=>`<tr class="${{k===c?"win":""}}"><td>${{k===c?"✓ ":""}}${{k}}</td><td>${{p[k].toFixed(3)}} × ${{W[k]}}</td><td>${{v.toFixed(3)}}</td></tr>`).join("")}}</table>`;
  document.getElementById("warn").innerHTML=j.schema_problems.length?`<div class="warn">${{j.schema_problems.join("<br>")}}</div>`:"";
}}
load(PRESETS["Rural road at night"],"Rural road at night");
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype):
        b = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self.send(page(), "text/html; charset=utf-8")

    def do_POST(self):
        raw = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        values = {f: str(raw[f]) for f in tc.CATEGORICAL}
        values.update({f: float(raw[f]) if raw.get(f) not in (None, "") else None for f in tc.NUMERIC})
        problems = tc.check_against_schema(values, SCHEMA)
        label, probs = tc.predict_scenario(MODEL, values, WEIGHTS)
        self.send(json.dumps({"predicted_class": label, "probabilities": probs, "schema_problems": problems}),
                  "application/json")


if __name__ == "__main__":
    url = f"http://127.0.0.1:{PORT}"
    server = HTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Severity estimator running at {url}  (Ctrl+C to stop)", flush=True)
    if not ARGS.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
