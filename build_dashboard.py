import json
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import fitdecode
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).parent
FIT_DIRS = [BASE_DIR / "Ny", BASE_DIR / "Training" / "Ny"]
EXCEL_PATH = BASE_DIR / "Excel" / "styrka.xlsx"
CSV_PATH = BASE_DIR / "Excel" / "styrka.csv"
OUTPUT_HTML = BASE_DIR / "index.html"

BODY_WEIGHT_KG = 78.0
PLANK_SEC_PER_REP = 15.0
PLANK_WEIGHT_FACTOR = 0.35

BAND_EQUIVALENT_KG = {
    "band_light": 10.0,
    "band_medium": 20.0,
    "band_heavy": 35.0,
}

CATEGORY_TO_MUSCLES = {
    "deadlift": "hamstrings; glutes; lower_back",
    "squat": "quads; glutes",
    "lunge": "quads; glutes; hamstrings",
    "bench_press": "chest; triceps; shoulders",
    "row": "upper_back; lats; biceps",
    "pull_up": "lats; biceps; upper_back",
    "shoulder_press": "shoulders; triceps",
    "plank": "core",
    "core": "core",
    "calf_raise": "calves",
}

MUSCLE_LABELS = {
    "chest": "Bröst",
    "shoulders": "Axlar",
    "biceps": "Biceps",
    "triceps": "Triceps",
    "forearms": "Underarmar",
    "core": "Bål / Mage",
    "quads": "Framsida lår",
    "calves": "Vader",
    "upper_back": "Övre rygg",
    "lats": "Lats / Rygg",
    "lower_back": "Ländrygg",
    "glutes": "Säte",
    "hamstrings": "Baksida lår",
}


def find_fit_files() -> list[Path]:
    for folder in FIT_DIRS:
        if folder.exists():
            files = sorted(folder.rglob("*.fit"))
            if files:
                return files
    return []


def parse_fit_files() -> list[dict]:
    rows = []
    for fit_path in find_fit_files():
        session_start = None
        active_sets = []

        try:
            with fitdecode.FitReader(str(fit_path)) as reader:
                for frame in reader:
                    if not isinstance(frame, fitdecode.FitDataMessage):
                        continue
                    vals = {f.name: f.value for f in frame.fields}

                    if frame.name == "session":
                        session_start = vals.get("start_time") or vals.get("timestamp")
                    elif frame.name == "set":
                        if vals.get("set_type") != "active":
                            continue
                        active_sets.append(vals)
        except Exception as exc:
            print(f"Varning: kunde inte läsa {fit_path.name}: {exc}")
            continue

        dt = pd.to_datetime(session_start, errors="coerce")
        if pd.isna(dt):
            dt = pd.to_datetime(datetime.fromtimestamp(fit_path.stat().st_mtime))
        dt = dt.tz_localize(None) if getattr(dt, "tzinfo", None) else dt

        for s in active_sets:
            cat = str(s.get("category") or "strength").lower()
            muscles = CATEGORY_TO_MUSCLES.get(cat, "quads; glutes; hamstrings; core")
            reps = float(s.get("repetitions") or 0.0)
            weight = float(s.get("weight") or 0.0)
            dur = float(s.get("duration") or 0.0)
            typ = "plank" if "plank" in cat else "weights"

            rows.append({
                "Datum": s.get("start_time") or dt,
                "Övning": f"{cat} (FIT)",
                "Muskelgrupp": muscles,
                "Typ": typ,
                "Band": "",
                "Set": 1,
                "Reps": reps,
                "Vikt_kg": weight,
                "Tid_sek": dur,
                "RPE": 7,
                "Källa": fit_path.name,
            })

    return rows


def effective_load(row: pd.Series) -> tuple[float, float]:
    typ = str(row.get("Typ", "weights")).strip().lower()
    sets = max(1.0, float(row.get("Set", 1) or 1))
    reps = float(row.get("Reps", 0) or 0)
    weight = float(row.get("Vikt_kg", 0) or 0)
    dur = float(row.get("Tid_sek", 0) or 0)
    band = str(row.get("Band", "")).strip().lower()
    rpe = float(row.get("RPE", 0) or 0)
    rpe_mult = 1.0 + max(0.0, (rpe - 7.0)) * 0.08 if rpe > 0 else 1.0

    if typ == "plank":
        eff_reps = max(1.0, dur / PLANK_SEC_PER_REP) if dur > 0 else max(1.0, reps)
        eff_kg = BODY_WEIGHT_KG * PLANK_WEIGHT_FACTOR
        return eff_reps * eff_kg * rpe_mult, eff_reps

    if typ == "bodyweight":
        eff_kg = weight if weight > 0 else BODY_WEIGHT_KG * 0.65
        eff_reps = max(1.0, sets * reps)
        return eff_reps * eff_kg * rpe_mult, eff_reps

    if typ == "ab_wheel":
        eff_kg = BODY_WEIGHT_KG * 0.60
        eff_reps = max(1.0, sets * reps)
        return eff_reps * eff_kg * rpe_mult, eff_reps

    if typ == "band":
        eff_kg = weight if weight > 0 else BAND_EQUIVALENT_KG.get(band, 15.0)
        eff_reps = max(1.0, sets * reps)
        return eff_reps * eff_kg * rpe_mult, eff_reps

    eff_reps = max(1.0, sets * reps)
    eff_kg = weight if weight > 0 else BODY_WEIGHT_KG * 0.4
    return eff_reps * eff_kg * rpe_mult, eff_reps


def load_all_data() -> pd.DataFrame:
    frames = []
    fit_rows = parse_fit_files()
    if fit_rows:
        frames.append(pd.DataFrame(fit_rows))

    if EXCEL_PATH.exists():
        frames.append(pd.read_excel(EXCEL_PATH))
    elif CSV_PATH.exists():
        frames.append(pd.read_csv(CSV_PATH))

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df["Datum"] = pd.to_datetime(df["Datum"], errors="coerce")
    df = df.dropna(subset=["Datum"])
    df["Datum"] = df["Datum"].apply(lambda d: d.tz_localize(None) if getattr(d, "tzinfo", None) else d)
    return df


def aggregate_muscles(df: pd.DataFrame, days: int, ref_date: datetime) -> dict:
    stats = {
        m: {"load": 0.0, "eff_reps": 0.0, "sets": 0.0, "exercises": set()}
        for m in MUSCLE_LABELS
    }
    if df.empty:
        sessions = 0
    else:
        cutoff = ref_date - timedelta(days=days - 1)
        sub = df[df["Datum"] >= cutoff].copy()
        sessions = int(sub["Datum"].dt.date.nunique()) if not sub.empty else 0

        for _, row in sub.iterrows():
            muscles = [
                m.strip().lower()
                for m in str(row.get("Muskelgrupp", "")).replace(",", ";").split(";")
                if m.strip()
            ]
            if not muscles:
                continue
            load, eff_reps = effective_load(row)
            sets = max(1.0, float(row.get("Set", 1) or 1))
            ex_name = str(row.get("Övning") or "Pass")

            for m in muscles:
                if m in stats:
                    stats[m]["load"] += load / len(muscles)
                    stats[m]["eff_reps"] += eff_reps / len(muscles)
                    stats[m]["sets"] += sets
                    stats[m]["exercises"].add(ex_name)

    max_load = max((v["load"] for v in stats.values()), default=0.0)
    muscles_out = {
        m: {
            "label": MUSCLE_LABELS[m],
            "load": round(v["load"], 1),
            "eff_reps": int(round(v["eff_reps"])),
            "sets": int(round(v["sets"])),
            "intensity": round(v["load"] / max_load, 3) if max_load > 0 else 0.0,
            "exercises": sorted(v["exercises"]),
        }
        for m, v in stats.items()
    }

    return {
        "days": days,
        "sessions": sessions,
        "total_sets": int(sum(v["sets"] for v in muscles_out.values())),
        "total_load": round(sum(v["load"] for v in muscles_out.values()), 0),
        "muscles": muscles_out,
    }


def build_html(payload: dict) -> str:
    data_json = json.dumps(payload, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="sv">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>UKA-PAIN · Styrke-heatmap</title>
  <style>
    :root {{ --bg:#0c0d10; --card:#16181d; --border:#262a33; --text:#f3f4f6; --muted:#9ca3af; }}
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); padding:20px 16px 48px; max-width:780px; margin:0 auto; }}
    header {{ display:flex; justify-content:space-between; align-items:flex-start; gap:12px; margin-bottom:18px; flex-wrap:wrap; }}
    h1 {{ font-size:1.5rem; }}
    .subtitle, .updated {{ color:var(--muted); font-size:0.85rem; margin-top:4px; }}
    .toggle {{ display:inline-flex; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:3px; }}
    .toggle button {{ border:none; background:transparent; color:var(--muted); padding:7px 14px; border-radius:7px; font-weight:600; cursor:pointer; }}
    .toggle button.active {{ background:#272b36; color:var(--text); }}
    .kpis {{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-bottom:16px; }}
    .kpi, .card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:14px; margin-bottom:14px; }}
    .kpi-label {{ font-size:0.75rem; color:var(--muted); }}
    .kpi-val {{ font-size:1.25rem; font-weight:700; margin-top:4px; }}
    .bodies {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; justify-items:center; }}
    .body-title {{ font-size:0.78rem; text-transform:uppercase; color:var(--muted); margin-bottom:6px; text-align:center; }}
    svg.body-svg {{ width:100%; max-width:210px; height:auto; }}
    .silhouette {{ fill:#1f232b; stroke:#323743; stroke-width:1.2; }}
    .muscle {{ fill:#2c313d; stroke:#111318; stroke-width:1.2; cursor:pointer; transition:fill 0.2s; }}
    .muscle:hover {{ stroke:#fff; stroke-width:1.8; }}
    .legend {{ display:flex; align-items:center; justify-content:center; gap:8px; margin-top:10px; font-size:0.75rem; color:var(--muted); }}
    .legend-bar {{ width:130px; height:8px; border-radius:999px; background:linear-gradient(90deg,#2c313d 0%,#f59e0b 45%,#ef4444 100%); }}
    .detail-box {{ margin-top:12px; padding:12px; border-radius:10px; background:#101216; border:1px solid var(--border); font-size:0.88rem; }}
    table {{ width:100%; border-collapse:collapse; font-size:0.88rem; }}
    th, td {{ padding:8px 6px; border-bottom:1px solid var(--border); text-align:left; }}
    th.num, td.num {{ text-align:right; }}
    .dot {{ display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:8px; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Styrke-heatmap</h1>
      <div class="subtitle">COROS APEX 4 aktiva set + normaliserad belastning</div>
      <div class="updated" id="updatedAt"></div>
    </div>
    <div class="toggle">
      <button id="btn7" class="active" onclick="setPeriod(7)">7 dagar</button>
      <button id="btn28" onclick="setPeriod(28)">28 dagar</button>
    </div>
  </header>
  <section class="kpis">
    <div class="kpi"><div class="kpi-label">Pass</div><div class="kpi-val" id="kpiSessions">–</div></div>
    <div class="kpi"><div class="kpi-label">Aktiva set</div><div class="kpi-val" id="kpiSets">–</div></div>
    <div class="kpi"><div class="kpi-label">Belastning</div><div class="kpi-val" id="kpiLoad">–</div></div>
  </section>
  <section class="card">
    <div class="bodies">
      <div>
        <div class="body-title">Framsida</div>
        <svg class="body-svg" viewBox="0 0 200 420">
          <circle class="silhouette" cx="100" cy="34" r="21" />
          <rect class="silhouette" x="90" y="54" width="20" height="16" rx="5" />
          <ellipse class="muscle" data-muscle="shoulders" cx="62" cy="88" rx="16" ry="18" />
          <ellipse class="muscle" data-muscle="shoulders" cx="138" cy="88" rx="16" ry="18" />
          <path class="muscle" data-muscle="chest" d="M72,74 L99,74 L99,112 L74,108 Z" />
          <path class="muscle" data-muscle="chest" d="M128,74 L101,74 L101,112 L126,108 Z" />
          <rect class="muscle" data-muscle="biceps" x="45" y="106" width="18" height="44" rx="8" />
          <rect class="muscle" data-muscle="biceps" x="137" y="106" width="18" height="44" rx="8" />
          <rect class="muscle" data-muscle="forearms" x="39" y="154" width="16" height="48" rx="7" />
          <rect class="muscle" data-muscle="forearms" x="145" y="154" width="16" height="48" rx="7" />
          <rect class="muscle" data-muscle="core" x="76" y="114" width="48" height="72" rx="10" />
          <path class="muscle" data-muscle="quads" d="M70,192 L98,192 L94,284 L74,284 Z" />
          <path class="muscle" data-muscle="quads" d="M102,192 L130,192 L126,284 L106,284 Z" />
          <ellipse class="muscle" data-muscle="calves" cx="84" cy="336" rx="12" ry="42" />
          <ellipse class="muscle" data-muscle="calves" cx="116" cy="336" rx="12" ry="42" />
        </svg>
      </div>
      <div>
        <div class="body-title">Baksida</div>
        <svg class="body-svg" viewBox="0 0 200 420">
          <circle class="silhouette" cx="100" cy="34" r="21" />
          <rect class="silhouette" x="90" y="54" width="20" height="16" rx="5" />
          <ellipse class="muscle" data-muscle="shoulders" cx="62" cy="88" rx="16" ry="18" />
          <ellipse class="muscle" data-muscle="shoulders" cx="138" cy="88" rx="16" ry="18" />
          <path class="muscle" data-muscle="upper_back" d="M70,74 L130,74 L118,118 L82,118 Z" />
          <path class="muscle" data-muscle="lats" d="M68,108 L84,118 L84,162 L72,150 Z" />
          <path class="muscle" data-muscle="lats" d="M132,108 L116,118 L116,162 L128,150 Z" />
          <rect class="muscle" data-muscle="lower_back" x="85" y="122" width="30" height="58" rx="8" />
          <rect class="muscle" data-muscle="triceps" x="45" y="106" width="18" height="44" rx="8" />
          <rect class="muscle" data-muscle="triceps" x="137" y="106" width="18" height="44" rx="8" />
          <rect class="muscle" data-muscle="forearms" x="39" y="154" width="16" height="48" rx="7" />
          <rect class="muscle" data-muscle="forearms" x="145" y="154" width="16" height="48" rx="7" />
          <ellipse class="muscle" data-muscle="glutes" cx="85" cy="196" rx="17" ry="18" />
          <ellipse class="muscle" data-muscle="glutes" cx="115" cy="196" rx="17" ry="18" />
          <path class="muscle" data-muscle="hamstrings" d="M72,216 L97,216 L94,288 L74,288 Z" />
          <path class="muscle" data-muscle="hamstrings" d="M103,216 L128,216 L126,288 L106,288 Z" />
          <ellipse class="muscle" data-muscle="calves" cx="84" cy="336" rx="13" ry="44" />
          <ellipse class="muscle" data-muscle="calves" cx="116" cy="336" rx="13" ry="44" />
        </svg>
      </div>
    </div>
    <div class="legend"><span>Ingen</span><div class="legend-bar"></div><span>Max</span></div>
    <div class="detail-box" id="detailBox"><strong>Klicka på en muskelgrupp</strong><br/><span style="color:var(--muted)">Visar set, effektiva reps och belastning.</span></div>
  </section>
  <section class="card">
    <table>
      <thead><tr><th>Muskelgrupp</th><th class="num">Set</th><th class="num">Eff. reps</th><th class="num">Belastning</th></tr></thead>
      <tbody id="muscleTable"></tbody>
    </table>
  </section>
  <script>
    const DATA = {data_json};
    let currentPeriod = 7;
    function color(t) {{
      if (t <= 0) return "#2c313d";
      if (t < 0.5) {{ const k=t*2; return `rgb(${{Math.round(44+201*k)}},${{Math.round(49+109*k)}},${{Math.round(61-50*k)}})`; }}
      const k=(t-0.5)*2; return `rgb(${{Math.round(245-6*k)}},${{Math.round(158-90*k)}},${{Math.round(11+57*k)}})`;
    }}
    function showDetail(id) {{
      const m = DATA.periods[String(currentPeriod)].muscles[id];
      if (!m) return;
      document.getElementById("detailBox").innerHTML = `<strong>${{m.label}}</strong><br/><span style="color:var(--muted)">${{m.sets}} set · ${{m.eff_reps}} eff. reps · ${{m.load.toLocaleString("sv-SE")}} kg-belastning<br/>${{m.exercises.join(", ") || "Inga pass"}}</span>`;
    }}
    function render() {{
      const p = DATA.periods[String(currentPeriod)];
      document.getElementById("updatedAt").textContent = "Uppdaterad: " + DATA.updated_at;
      document.getElementById("kpiSessions").textContent = p.sessions;
      document.getElementById("kpiSets").textContent = p.total_sets;
      document.getElementById("kpiLoad").textContent = p.total_load.toLocaleString("sv-SE") + " kg";
      document.querySelectorAll(".muscle").forEach(el => {{
        const m = p.muscles[el.getAttribute("data-muscle")];
        el.style.fill = m ? color(m.intensity) : "#2c313d";
      }});
      document.getElementById("muscleTable").innerHTML = Object.entries(p.muscles)
        .sort((a,b) => b[1].load - a[1].load)
        .map(([id,m]) => `<tr style="cursor:pointer" onclick="showDetail('${{id}}')"><td><span class="dot" style="background:${{color(m.intensity)}}"></span>${{m.label}}</td><td class="num">${{m.sets}}</td><td class="num">${{m.eff_reps}}</td><td class="num">${{m.load.toLocaleString("sv-SE")}}</td></tr>`)
        .join("");
    }}
    function setPeriod(days) {{
      currentPeriod = days;
      document.getElementById("btn7").classList.toggle("active", days === 7);
      document.getElementById("btn28").classList.toggle("active", days === 28);
      render();
    }}
    document.querySelectorAll(".muscle").forEach(el => {{
      el.addEventListener("click", () => showDetail(el.getAttribute("data-muscle")));
    }});
    render();
  </script>
</body>
</html>
"""


def main():
    df = load_all_data()
    ref_date = df["Datum"].max().to_pydatetime() if not df.empty else datetime.now()
    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "periods": {
            "7": aggregate_muscles(df, 7, ref_date),
            "28": aggregate_muscles(df, 28, ref_date),
        },
    }
    OUTPUT_HTML.write_text(build_html(payload), encoding="utf-8")
    print(f"Klart! Skrev {OUTPUT_HTML} ({len(df)} aktiva set-rader).")


if __name__ == "__main__":
    main()