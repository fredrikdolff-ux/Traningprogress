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


def parse_smart_date(series: pd.Series) -> pd.Series:
    raw = series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    dt = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    ymd_mask = raw.str.fullmatch(r"\d{8}")
    if ymd_mask.any():
        dt.loc[ymd_mask] = pd.to_datetime(raw[ymd_mask], format="%Y%m%d", errors="coerce")

    rem = dt.isna()
    if rem.any():
        dt.loc[rem] = pd.to_datetime(series[rem], errors="coerce")

    rem = dt.isna() | (dt.dt.year < 2000)
    if rem.any():
        num = pd.to_numeric(series[rem], errors="coerce")
        excel_m = num.between(30000, 60000)
        if excel_m.any():
            dt.loc[num[excel_m].index] = pd.to_datetime(
                num[excel_m], unit="D", origin="1899-12-30", errors="coerce"
            )
    return dt


def load_csv(name: str) -> pd.DataFrame:
    p = PROC / name
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, low_memory=False)
    dcol = next((c for c in ["date", "Date", "Datum"] if c in df.columns), None)
    if dcol:
        df["date"] = parse_smart_date(df[dcol])
        df = df.dropna(subset=["date"])
        df = df[df["date"].dt.year >= 2000]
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
            matched = [
                k for k, (_, keys) in MUSCLES.items()
                if k in cat or any(t in cat for t in keys.split("; "))
            ]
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
    if not runs.empty:
        runs["distance_km"] = to_num(runs, "distance_km")
        runs["elev_gain_m"] = to_num(runs, "elev_gain_m")
        runs["avg_hr"] = pd.to_numeric(runs.get("avg_hr"), errors="coerce")
        runs["year"] = runs["date"].dt.year.astype(int)

    years = sorted(runs["year"].unique().tolist()) if not runs.empty else [datetime.now().year]
    cur_year = years[-1]

    cur_runs = runs[runs["year"] == cur_year] if not runs.empty else pd.DataFrame()
    year_km = round(float(cur_runs["distance_km"].sum()), 1) if not cur_runs.empty else 0.0
    year_hm = int(round(float(cur_runs["elev_gain_m"].sum()))) if not cur_runs.empty else 0

    # 1 januari till 1 juni (doy 1..152)
    start_d = datetime(2025, 1, 1)
    end_d = datetime(2025, 6, 1)
    n_days = (end_d - start_d).days + 1
    days_idx = list(range(1, n_days + 1))
    labels = [(start_d + timedelta(days=i)).strftime("%b %d") for i in range(n_days)]

    def cum_curve(yr: int, col: str, is_int: bool = False):
        if runs.empty:
            return [None] * n_days
        sub = runs[(runs["year"] == yr) & (runs["date"].dt.dayofyear <= n_days)].copy()
        if sub.empty:
            return [None] * n_days
        sub["doy"] = sub["date"].dt.dayofyear
        s = sub.groupby("doy")[col].sum().cumsum()
        mp = {int(k): (int(round(v)) if is_int else round(float(v), 1)) for k, v in s.items()}
        out, last = [], None
        for d in days_idx:
            if d in mp:
                last = mp[d]
            out.append(last)
        return out

    by_year = {}
    m_names = ["Jan", "Feb", "Mar", "Apr", "Maj", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dec"]
    for yr in years:
        sub = runs[runs["year"] == yr].copy()
        sub["month"] = sub["date"].dt.month
        piv = sub.pivot_table(index="month", columns="surface", values="distance_km", aggfunc="sum", fill_value=0.0)
        monthly = [
            {
                "month": m_names[m - 1],
                "road": round(float(piv.loc[m, "road"]) if (m in piv.index and "road" in piv.columns) else 0.0, 1),
                "trail": round(float(piv.loc[m, "trail"]) if (m in piv.index and "trail" in piv.columns) else 0.0, 1),
                "treadmill": round(float(piv.loc[m, "treadmill"]) if (m in piv.index and "treadmill" in piv.columns) else 0.0, 1),
            }
            for m in range(1, 13)
        ]
        d = sub.groupby(sub["date"].dt.date).agg(km=("distance_km", "sum"), hr=("avg_hr", "mean")).reset_index()
        d["date_s"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
        d = d.sort_values("date_s")
        d["km28"] = d["km"].rolling(28, min_periods=1).sum().round(1)
        d["hr7"] = d["hr"].rolling(7, min_periods=1).mean().round(1)
        rolling = [
            {"date": r["date_s"], "km28": float(r["km28"]), "hr7": None if pd.isna(r["hr7"]) else float(r["hr7"])}
            for _, r in d.iterrows()
        ]
        by_year[str(yr)] = {
            "km": round(float(sub["distance_km"].sum()), 1),
            "hm": int(round(float(sub["elev_gain_m"].sum()))),
            "monthly": monthly,
            "rolling": rolling,
        }

    rec = []
    latest_h = {}
    if not health.empty:
        h = health.sort_values("date").tail(180).copy()
        h["date_s"] = h["date"].dt.strftime("%Y-%m-%d")
        rhr_c = next((c for c in h.columns if "resting" in c.lower() or "rhr" in c.lower()), None)
        hrv_c = next((c for c in h.columns if "hrv" in c.lower()), None)
        slp_c = next((c for c in h.columns if "total sleep" in c.lower()), None)
        for _, r in h.iterrows():
            rhr_v = pd.to_numeric(r[rhr_c], errors="coerce") if rhr_c else float("nan")
            hrv_v = pd.to_numeric(r[hrv_c], errors="coerce") if hrv_c else float("nan")
            slp_v = pd.to_numeric(r[slp_c], errors="coerce") if slp_c else float("nan")
            rec.append({
                "date": r["date_s"],
                "rhr": None if pd.isna(rhr_v) else float(rhr_v),
                "hrv": None if pd.isna(hrv_v) else float(hrv_v),
                "sleep_h": None if pd.isna(slp_v) else round(float(slp_v) / 60.0, 1),
            })
        if rec:
            latest_h = rec[-1]

    ref = sets["date"].max().to_pydatetime() if not sets.empty else datetime.now()
    payload = {
        "updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "years": years,
        "cur_year": cur_year,
        "year_km": year_km,
        "year_hm": year_hm,
        "latest_h": latest_h,
        "cmp": {
            "labels": labels,
            "km2025": cum_curve(2025, "distance_km", False),
            "km2027": cum_curve(2027, "distance_km", False),
            "hm2025": cum_curve(2025, "elev_gain_m", True),
            "hm2027": cum_curve(2027, "elev_gain_m", True),
        },
        "by_year": by_year,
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
.yrnav{display:flex;align-items:center;justify-content:space-between;margin-bottom:10px}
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
    <div class="kpi"><div class="sub" style="margin:0" id="lblKm">Årets löpning</div><div class="val" id="kKm"></div></div>
    <div class="kpi"><div class="sub" style="margin:0" id="lblHm">Årets höjdmeter</div><div class="val" id="kHm"></div></div>
    <div class="kpi"><div class="sub" style="margin:0">Styrkeset (28d)</div><div class="val" id="kSets"></div></div>
    <div class="kpi"><div class="sub" style="margin:0">Vilopuls / HRV</div><div class="val" id="kH"></div></div>
  </div>
  <div class="card"><div class="sub">1 jan – 1 jun: Kumulativ km (vänster) &amp; höjdmeter (höger), 2025 vs 2027</div><canvas id="cmpChart" height="120"></canvas></div>
</div>
<div id="p-running" class="panel">
  <div class="card">
    <div class="yrnav">
      <button class="tab" onclick="stepYear(-1)">← Föregående år</button>
      <div style="text-align:center"><strong id="yrTitle" style="font-size:1.1rem"></strong><div class="sub" style="margin:2px 0 0" id="yrSum"></div></div>
      <button class="tab" onclick="stepYear(1)">Nästa år →</button>
    </div>
    <div class="sub">Månad per underlag</div><canvas id="surfChart" height="115"></canvas>
  </div>
  <div class="card"><div class="sub">Rullande 28d km &amp; 7d puls</div><canvas id="rollChart" height="115"></canvas></div>
</div>
<div id="p-recovery" class="panel">
  <div class="card"><div class="sub">Vilopuls, HRV &amp; sömn (h)</div><canvas id="recChart" height="120"></canvas></div>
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
const D = __DATA__; let curD = 7; let yrIdx = D.years.indexOf(D.cur_year); if(yrIdx<0) yrIdx=D.years.length-1;
let surfC=null, rollC=null;
function tab(id,b){document.querySelectorAll('.panel').forEach(x=>x.classList.remove('active'));document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));document.getElementById('p-'+id).classList.add('active');b.classList.add('active');}
function col(t){if(!t)return'#2c313d';if(t<.5){const k=t*2;return`rgb(${Math.round(44+201*k)},${Math.round(49+109*k)},${Math.round(61-50*k)})`}const k=(t-.5)*2;return`rgb(${Math.round(245-6*k)},${Math.round(158-90*k)},${Math.round(11+57*k)})`}
function sp(d){curD=d;b7.classList.toggle('active',d===7);b28.classList.toggle('active',d===28);const p=D.strength[String(d)];document.querySelectorAll('.m').forEach(el=>{const m=p.muscles[el.dataset.m];el.style.fill=col(m?m.intensity:0);});}
document.querySelectorAll('.m').forEach(el=>el.addEventListener('click',()=>{const m=D.strength[String(curD)].muscles[el.dataset.m];if(m)box.textContent=`${m.label}: ${m.sets} set, ${m.reps} reps`;}));
function renderYear(){const yr=D.years[yrIdx];const y=D.by_year[String(yr)];yrTitle.textContent=yr;yrSum.textContent=`${y.km} km · ${y.hm} hm`;if(surfC)surfC.destroy();if(rollC)rollC.destroy();
surfC=new Chart(surfChart,{type:'bar',data:{labels:y.monthly.map(x=>x.month),datasets:[{label:'Väg',data:y.monthly.map(x=>x.road),backgroundColor:'#60a5fa'},{label:'Trail',data:y.monthly.map(x=>x.trail),backgroundColor:'#34d399'},{label:'Maskin',data:y.monthly.map(x=>x.treadmill),backgroundColor:'#f59e0b'}]},options:{scales:{x:{stacked:true},y:{stacked:true}}}});
rollC=new Chart(rollChart,{type:'line',data:{labels:y.rolling.map(x=>x.date),datasets:[{label:'28d km',data:y.rolling.map(x=>x.km28),borderColor:'#f59e0b',pointRadius:0},{label:'7d puls',data:y.rolling.map(x=>x.hr7),borderColor:'#f87171',pointRadius:0}]}});}
function stepYear(delta){const next=yrIdx+delta;if(next>=0&&next<D.years.length){yrIdx=next;renderYear();}}
meta.textContent='Uppdaterad '+D.updated; lblKm.textContent=`Löpning (${D.cur_year})`; lblHm.textContent=`Höjdmeter (${D.cur_year})`;
kKm.textContent=D.year_km+' km'; kHm.textContent=D.year_hm+' hm'; kSets.textContent=D.strength['28'].total_sets; kH.textContent=`${D.latest_h.rhr??'–'} / ${D.latest_h.hrv??'–'}`;
new Chart(cmpChart,{type:'line',data:{labels:D.cmp.labels,datasets:[
  {label:'2025 km',data:D.cmp.km2025,borderColor:'#9ca3af',yAxisID:'yKm',pointRadius:0},
  {label:'2027 km',data:D.cmp.km2027,borderColor:'#60a5fa',yAxisID:'yKm',pointRadius:0},
  {label:'2025 hm',data:D.cmp.hm2025,borderColor:'#d1d5db',borderDash:[5,4],yAxisID:'yHm',pointRadius:0},
  {label:'2027 hm',data:D.cmp.hm2027,borderColor:'#f59e0b',borderDash:[5,4],yAxisID:'yHm',pointRadius:0}
]},options:{scales:{yKm:{type:'linear',position:'left',title:{display:true,text:'km'}},yHm:{type:'linear',position:'right',grid:{drawOnChartArea:false},title:{display:true,text:'hm'}}}}});
new Chart(recChart,{type:'line',data:{labels:D.recovery.map(x=>x.date),datasets:[
  {label:'Vilopuls',data:D.recovery.map(x=>x.rhr),borderColor:'#f87171',pointRadius:0},
  {label:'HRV',data:D.recovery.map(x=>x.hrv),borderColor:'#38bdf8',pointRadius:0},
  {label:'Sömn (h)',data:D.recovery.map(x=>x.sleep_h),borderColor:'#a78bfa',pointRadius:0}
]}});
renderYear(); sp(7);
</script></body></html>"""
    OUT.write_text(template.replace("__DATA__", json.dumps(payload, ensure_ascii=False)), encoding="utf-8")
    print("Skrev", OUT, "set:", len(sets), "hälsa:", len(rec))


if __name__ == "__main__":
    main()