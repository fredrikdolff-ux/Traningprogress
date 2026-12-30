from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

BASE = Path("/Users/dolff/Documents/Python/Traning")
PROC = BASE / "data_processed"
OUT = BASE / "index.html"

MUSCLES = {
    "chest": ("Bröst", "chest_press; bench_press"),
    "shoulders": ("Axlar", "shoulder_press; lateral_raise"),
    "biceps": ("Biceps", "curl; biceps_curl"),
    "triceps": ("Triceps", "triceps_extension; dip"),
    "core": ("Bål", "plank; sit_up; crunch"),
    "quads": ("Framsida lår", "squat; lunge; leg_press"),
    "hamstrings": ("Baksida lår", "deadlift; hamstring_curl"),
    "glutes": ("Säte", "hip_thrust; glute_bridge; squat"),
    "calves": ("Vader", "calf_raise"),
    "upper_back": ("Övre rygg", "row; face_pull"),
    "lats": ("Lats", "pull_up; lat_pulldown"),
    "lower_back": ("Ländrygg", "deadlift; back_extension"),
}


def to_num(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index)
    return pd.to_numeric(df[col], errors="coerce").fillna(default)


def load_csv(name: str) -> pd.DataFrame:
    p = PROC / name
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, low_memory=False)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])
    return df


def strength_period(sets_df: pd.DataFrame, days: int, ref: datetime) -> dict:
    counts = {k: {"label": v[0], "sets": 0, "reps": 0.0} for k, v in MUSCLES.items()}
    total_sets = 0
    if not sets_df.empty:
        sub = sets_df[sets_df["date"] >= ref - timedelta(days=days - 1)]
        total_sets = int(len(sub))
        for _, r in sub.iterrows():
            cat = str(r.get("category") or "").lower()
            reps_num = pd.to_numeric(r.get("reps"), errors="coerce")
            reps = 0.0 if pd.isna(reps_num) else float(reps_num)
            matched = [k for k, (_, keys) in MUSCLES.items() if k in cat or any(t in cat for t in keys.split("; "))]
            if not matched:
                matched = ["quads", "glutes", "core"]
            for k in matched:
                counts[k]["sets"] += 1
                counts[k]["reps"] += reps / len(matched)
    mx = max((v["sets"] for v in counts.values()), default=0)
    out = {}
    for k, v in counts.items():
        reps_val = v["reps"]
        safe_reps = 0 if (pd.isna(reps_val) or not math.isfinite(reps_val)) else int(round(reps_val))
        out[k] = {
            "label": v["label"],
            "sets": v["sets"],
            "reps": safe_reps,
            "intensity": round(v["sets"] / mx, 3) if mx > 0 else 0.0,
        }
    return {"days": days, "total_sets": total_sets, "muscles": out}
def main() -> None:
    act = load_csv("activities.csv")
    sets = load_csv("strength_sets.csv")
    health = load_csv("health_daily.csv")

    runs = act[act["surface"].isin(["road", "trail", "treadmill"])].copy() if not act.empty else pd.DataFrame()
    tot_km = round(float(to_num(runs, "distance_km").sum()), 1) if not runs.empty else 0.0
    tot_hm = int(round(float(to_num(runs, "elev_gain_m").sum()))) if not runs.empty else 0

    days_idx = list(range(1, 366))
    labels = [(datetime(2025, 1, 1) + timedelta(days=d - 1)).strftime("%b %d") for d in days_idx]

    def curve(yr: int):
        if runs.empty:
            return [None] * 365
        sub = runs[runs["date"].dt.year == yr].copy()
        if sub.empty:
            return [None] * 365
        sub["doy"] = sub["date"].dt.dayofyear
        mp = {int(k): round(float(v), 1) for k, v in sub.groupby("doy")["distance_km"].sum().cumsum().items()}
        out, last = [], None
        for d in days_idx:
            if d in mp:
                last = mp[d]
            out.append(last)
        return out

    monthly = []
    if not runs.empty:
        runs["month"] = runs["date"].dt.to_period("M").astype(str)
        piv = runs.pivot_table(index="month", columns="surface", values="distance_km", aggfunc="sum", fill_value=0.0)
        for m in sorted(piv.index.tolist())[-24:]:
            monthly.append({
                "month": m,
                "road": round(float(piv.loc[m, "road"]) if "road" in piv.columns else 0.0, 1),
                "trail": round(float(piv.loc[m, "trail"]) if "trail" in piv.columns else 0.0, 1),
                "treadmill": round(float(piv.loc[m, "treadmill"]) if "treadmill" in piv.columns else 0.0, 1),
            })

    rolling = []
    if not runs.empty:
        d = runs.groupby(runs["date"].dt.date).agg(
            km=("distance_km", "sum"),
            hr=("avg_hr", "mean"),
        ).reset_index()
        d["date_s"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
        d = d.sort_values("date_s").tail(180)
        d["km28"] = d["km"].rolling(28, min_periods=1).sum().round(1)
        d["hr7"] = d["hr"].rolling(7, min_periods=1).mean().round(1)
        for _, r in d.iterrows():
            rolling.append({
                "date": r["date_s"],
                "km28": float(r["km28"]),
                "hr7": None if pd.isna(r["hr7"]) else float(r["hr7"]),
            })

    rec = []
    latest_h = {}
    if not health.empty:
        h = health.sort_values("date").tail(180).copy()
        h["date_s"] = h["date"].dt.strftime("%Y-%m-%d")
        rhr_c = next((c for c in h.columns if "rhr" in c.lower() or "resting" in c.lower() or "vilopuls" in c.lower()), None)
        hrv_c = next((c for c in h.columns if "hrv" in c.lower()), None)
        for _, r in h.iterrows():
            rhr = None if not rhr_c or pd.isna(r[rhr_c]) else float(pd.to_numeric(r[rhr_c], errors="coerce"))
            hrv = None if not hrv_c or pd.isna(r[hrv_c]) else float(pd.to_numeric(r[hrv_c], errors="coerce"))
            if rhr is not None and pd.isna(rhr):
                rhr = None
            if hrv is not None and pd.isna(hrv):
                hrv = None
            rec.append({"date": r["date_s"], "rhr": rhr, "hrv": hrv})
        if rec:
            latest_h = rec[-1]

    ref = sets["date"].max().to_pydatetime() if not sets.empty else datetime.now()
    payload = {
        "updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "tot_km": tot_km,
        "tot_hm": tot_hm,
        "latest_h": latest_h,
        "cmp": {"labels": labels, "y2025": curve(2025), "y2027": curve(2027)},
        "monthly": monthly,
        "rolling": rolling,
        "recovery": rec,
        "strength": {"7": strength_period(sets, 7, ref), "28": strength_period(sets, 28, ref)},
    }

    template = """<!DOCTYPE html><html lang="sv"><head><meta charset="UTF-8"/><meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>UKA-PAIN 100</title><script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;background:#0c0d10;color:#f3f4f6;max-width:920px;margin:0 auto;padding:20px 16px 56px}
.sub{color:#9ca3af;font-size:.85rem;margin:4px 0 12px}
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:14px}
.tab{border:1px solid #262a33;background:#16181d;color:#9ca3af;padding:8px 14px;border-radius:10px;font-weight:600;cursor:pointer}
.tab.active{background:#272b36;color:#fff;border-color:#4b5563}
.panel{display:none}.panel.active{display:block}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-bottom:12px}
.kpi,.card{background:#16181d;border:1px solid #262a33;border-radius:14px;padding:14px;margin-bottom:12px}
.val{font-size:1.25rem;font-weight:700;margin-top:4px}
.bodies{display:grid;grid-template-columns:1fr 1fr;gap:12px;justify-items:center}
svg{width:100%;max-width:200px;height:auto}.sil{fill:#1f232b;stroke:#323743}.m{fill:#2c313d;stroke:#111;cursor:pointer}
.box{margin-top:10px;padding:10px;border-radius:10px;background:#101216;border:1px solid #262a33}
</style></head><body>
<h1>UKA-PAIN 100 · Dashboard</h1><div class="sub" id="meta"></div>
<div class="tabs">
  <button class="tab active" onclick="tab('overview',this)">Översikt</button>
  <button class="tab" onclick="tab('running',this)">Löpning</button>
  <button class="tab" onclick="tab('recovery',this)">Puls &amp; Återhämtning</button>
  <button class="tab" onclick="tab('strength',this)">Styrka</button>
</div>
<div id="p-overview" class="panel active">
  <div class="kpis">
    <div class="kpi"><div class="sub" style="margin:0">Total löpning</div><div class="val" id="kKm"></div></div>
    <div class="kpi"><div class="sub" style="margin:0">Höjdmeter</div><div class="val" id="kHm"></div></div>
    <div class="kpi"><div class="sub" style="margin:0">Styrkeset (28d)</div><div class="val" id="kSets"></div></div>
    <div class="kpi"><div class="sub" style="margin:0">Vilopuls / HRV</div><div class="val" id="kH"></div></div>
  </div>
  <div class="card"><div class="sub">2025 vs 2027 kumulativ km (120 km brytpunkt · 169 km mål)</div><canvas id="cmpChart" height="110"></canvas></div>
</div>
<div id="p-running" class="panel">
  <div class="card"><div class="sub">Månad per underlag</div><canvas id="surfChart" height="115"></canvas></div>
  <div class="card"><div class="sub">Rullande 28d km &amp; 7d puls</div><canvas id="rollChart" height="115"></canvas></div>
</div>
<div id="p-recovery" class="panel">
  <div class="card"><div class="sub">Vilopuls &amp; HRV</div><canvas id="recChart" height="120"></canvas></div>
</div>
<div id="p-strength" class="panel">
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
      <div class="sub" style="margin:0">Muskel-heatmap</div>
      <div><button class="tab active" id="b7" onclick="sp(7)">7d</button><button class="tab" id="b28" onclick="sp(28)">28d</button></div>
    </div>
    <div class="bodies">
      <svg viewBox="0 0 200 420"><circle class="sil" cx="100" cy="34" r="21"/><ellipse class="m" data-m="shoulders" cx="62" cy="88" rx="16" ry="18"/><ellipse class="m" data-m="shoulders" cx="138" cy="88" rx="16" ry="18"/><path class="m" data-m="chest" d="M72,74 L99,74 L99,112 L74,108 Z"/><path class="m" data-m="chest" d="M128,74 L101,74 L101,112 L126,108 Z"/><rect class="m" data-m="biceps" x="45" y="106" width="18" height="44" rx="8"/><rect class="m" data-m="biceps" x="137" y="106" width="18" height="44" rx="8"/><rect class="m" data-m="core" x="76" y="114" width="48" height="72" rx="10"/><path class="m" data-m="quads" d="M70,192 L98,192 L94,284 L74,284 Z"/><path class="m" data-m="quads" d="M102,192 L130,192 L126,284 L106,284 Z"/><ellipse class="m" data-m="calves" cx="84" cy="336" rx="12" ry="42"/><ellipse class="m" data-m="calves" cx="116" cy="336" rx="12" ry="42"/></svg>
      <svg viewBox="0 0 200 420"><circle class="sil" cx="100" cy="34" r="21"/><path class="m" data-m="upper_back" d="M70,74 L130,74 L118,118 L82,118 Z"/><path class="m" data-m="lats" d="M68,108 L84,118 L84,162 L72,150 Z"/><path class="m" data-m="lats" d="M132,108 L116,118 L116,162 L128,150 Z"/><rect class="m" data-m="lower_back" x="85" y="122" width="30" height="58" rx="8"/><rect class="m" data-m="triceps" x="45" y="106" width="18" height="44" rx="8"/><rect class="m" data-m="triceps" x="137" y="106" width="18" height="44" rx="8"/><ellipse class="m" data-m="glutes" cx="85" cy="196" rx="17" ry="18"/><ellipse class="m" data-m="glutes" cx="115" cy="196" rx="17" ry="18"/><path class="m" data-m="hamstrings" d="M72,216 L97,216 L94,288 L74,288 Z"/><path class="m" data-m="hamstrings" d="M103,216 L128,216 L126,288 L106,288 Z"/><ellipse class="m" data-m="calves" cx="84" cy="336" rx="13" ry="44"/><ellipse class="m" data-m="calves" cx="116" cy="336" rx="13" ry="44"/></svg>
    </div>
    <div class="box" id="box">Klicka på en muskelgrupp.</div>
  </div>
</div>
<script>
const D = __DATA__; let curD = 7;
function tab(id,b){document.querySelectorAll('.panel').forEach(x=>x.classList.remove('active'));document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));document.getElementById('p-'+id).classList.add('active');b.classList.add('active');}
function col(t){if(!t)return'#2c313d';if(t<.5){const k=t*2;return`rgb(${Math.round(44+201*k)},${Math.round(49+109*k)},${Math.round(61-50*k)})`}const k=(t-.5)*2;return`rgb(${Math.round(245-6*k)},${Math.round(158-90*k)},${Math.round(11+57*k)})`}
function sp(d){curD=d;b7.classList.toggle('active',d===7);b28.classList.toggle('active',d===28);const p=D.strength[String(d)];document.querySelectorAll('.m').forEach(el=>{const m=p.muscles[el.dataset.m];el.style.fill=col(m?m.intensity:0);});}
document.querySelectorAll('.m').forEach(el=>el.addEventListener('click',()=>{const m=D.strength[String(curD)].muscles[el.dataset.m];if(m)box.textContent=`${m.label}: ${m.sets} set, ${m.reps} reps`;}));
meta.textContent='Uppdaterad '+D.updated; kKm.textContent=D.tot_km+' km'; kHm.textContent=D.tot_hm+' hm'; kSets.textContent=D.strength['28'].total_sets;
kH.textContent=`${D.latest_h.rhr??'–'} / ${D.latest_h.hrv??'–'}`;
new Chart(cmpChart,{type:'line',data:{labels:D.cmp.labels,datasets:[{label:'2025',data:D.cmp.y2025,borderColor:'#9ca3af',pointRadius:0},{label:'2027',data:D.cmp.y2027,borderColor:'#f59e0b',pointRadius:0},{label:'120 km',data:D.cmp.labels.map(()=>120),borderColor:'#ef4444',borderDash:[5,5],pointRadius:0},{label:'169 km',data:D.cmp.labels.map(()=>169),borderColor:'#22c55e',borderDash:[2,4],pointRadius:0}]}});
new Chart(surfChart,{type:'bar',data:{labels:D.monthly.map(x=>x.month),datasets:[{label:'Väg',data:D.monthly.map(x=>x.road),backgroundColor:'#60a5fa'},{label:'Trail',data:D.monthly.map(x=>x.trail),backgroundColor:'#34d399'},{label:'Maskin',data:D.monthly.map(x=>x.treadmill),backgroundColor:'#f59e0b'}]},options:{scales:{x:{stacked:true},y:{stacked:true}}}});
new Chart(rollChart,{type:'line',data:{labels:D.rolling.map(x=>x.date),datasets:[{label:'28d km',data:D.rolling.map(x=>x.km28),borderColor:'#f59e0b',pointRadius:0},{label:'7d puls',data:D.rolling.map(x=>x.hr7),borderColor:'#f87171',pointRadius:0}]}});
new Chart(recChart,{type:'line',data:{labels:D.recovery.map(x=>x.date),datasets:[{label:'Vilopuls',data:D.recovery.map(x=>x.rhr),borderColor:'#f87171',pointRadius:0},{label:'HRV',data:D.recovery.map(x=>x.hrv),borderColor:'#38bdf8',pointRadius:0}]}});
sp(7);
</script></body></html>"""
    OUT.write_text(template.replace("__DATA__", json.dumps(payload, ensure_ascii=False)), encoding="utf-8")
    print("Skrev", OUT, "set:", len(sets))


if __name__ == "__main__":
    main()
