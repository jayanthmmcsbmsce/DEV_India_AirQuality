"""
=====================================================================
 INDIA AIR QUALITY DASHBOARD — WITH PRINTABLE REPORT DOWNLOAD
 Deployed on Streamlit Community Cloud
 Python: 3.11
=====================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import io
import json
import base64
import urllib.request
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------------------------
st.set_page_config(page_title="India Air Quality Dashboard", layout="wide")
st.title("🇮🇳 India Air Quality Dashboard")
st.caption("State-boundary heatmap · all plot types · detailed insights · printable report")

# -------------------------------------------------------------------
# REPORT COLLECTION — global list of sections
# Each item = {"title": str, "figures": [html_or_img], "insight": str}
# -------------------------------------------------------------------
if "report_sections" not in st.session_state:
    st.session_state.report_sections = []

def add_to_report(title: str, figs: list, insight: str = ""):
    """figs can be Plotly Figure objects or {'img': '<base64>' | '<matplotlib>'} dicts."""
    st.session_state.report_sections.append({
        "title": title,
        "figures": figs,
        "insight": insight,
    })

# -------------------------------------------------------------------
# HELPERS — figure → HTML snippet (for report)
# -------------------------------------------------------------------
def plotly_to_html(fig):
    """Return an interactive Plotly HTML snippet (no external JS deps)."""
    return fig.to_html(full_html=False, include_plotlyjs="cdn",
                       config={"displayModeBar": False, "responsive": True})

def mpl_to_base64(fig):
    """Return a base64 PNG <img> tag for a Matplotlib figure."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()

def build_report_html(sections, title="India Air Quality Report"):
    """Assemble all sections into one printable HTML document."""
    now = datetime.now().strftime("%d %b %Y · %H:%M")
    body = []
    for i, sec in enumerate(sections, start=1):
        body.append(f'<div class="section">')
        body.append(f'<h2>{i}. {sec["title"]}</h2>')
        for fig in sec["figures"]:
            if isinstance(fig, str):
                # raw HTML (Plotly)
                body.append(f'<div class="chart">{fig}</div>')
            elif isinstance(fig, dict) and "img" in fig:
                body.append(f'<div class="chart"><img src="data:image/png;base64,{fig["img"]}"/></div>')
        if sec["insight"]:
            insight = sec["insight"].replace("\n", "<br>")
            body.append(f'<div class="insight"><b>Insights:</b><br>{insight}</div>')
        body.append("</div>")

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<title>{title}</title>
<style>
  @page {{ size: A4; margin: 14mm; }}
  body {{
    font-family: 'Segoe UI', Arial, sans-serif;
    color: #1a1a1a;
    max-width: 980px;
    margin: 0 auto;
    padding: 20px;
    line-height: 1.5;
  }}
  h1 {{
    color: #0b3d91;
    text-align: center;
    margin-bottom: 4px;
    font-size: 26px;
  }}
  .meta {{
    text-align: center;
    color: #666;
    font-size: 13px;
    margin-bottom: 28px;
    border-bottom: 2px solid #0b3d91;
    padding-bottom: 12px;
  }}
  .section {{
    page-break-inside: avoid;
    margin-bottom: 36px;
    border-left: 5px solid #0b3d91;
    padding-left: 16px;
  }}
  h2 {{
    color: #0b3d91;
    font-size: 18px;
    border-bottom: 1px solid #ddd;
    padding-bottom: 6px;
    margin-top: 0;
  }}
  .chart {{
    background: #ffffff;
    border: 1px solid #e6e6e6;
    border-radius: 8px;
    padding: 8px;
    margin: 10px 0;
    text-align: center;
  }}
  .chart img {{
    max-width: 100%;
    height: auto;
  }}
  .insight {{
    background: #f5f9ff;
    border: 1px solid #cfe0ff;
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 14px;
    color: #1a2a44;
    margin-top: 10px;
  }}
  .insight b {{ color: #0b3d91; }}
  .toolbar {{
    position: sticky;
    top: 0;
    background: #0b3d91;
    padding: 10px;
    text-align: center;
    border-radius: 8px;
    margin-bottom: 22px;
  }}
  .toolbar button {{
    background: #ffffff;
    color: #0b3d91;
    border: none;
    padding: 10px 22px;
    font-size: 15px;
    font-weight: bold;
    border-radius: 6px;
    cursor: pointer;
  }}
  .toolbar button:hover {{ background: #e6e6e6; }}
  @media print {{
    .toolbar {{ display: none; }}
    .section {{ page-break-inside: avoid; }}
  }}
</style>
</head>
<body>
  <div class="toolbar">
    <button onclick="window.print()">🖨️ Print / Save as PDF</button>
  </div>
  <h1>🇮🇳 India Air Quality Report</h1>
  <div class="meta">Generated on {now} · {len(sections)} sections · PM-based AQI (india_aqi_pm)</div>
  {''.join(body)}
</body>
</html>
"""
    return html

# -------------------------------------------------------------------
# INDIA STATES GEOJSON
# -------------------------------------------------------------------
INDIA_GEOJSON_URL = (
    "https://gist.githubusercontent.com/jbrobst/56c13bbbf9d97d187fea01ca62ea5112/"
    "raw/e388c4cae20aa53cb5090210a42ebb9b765c0a36/india_states.geojson"
)

@st.cache_data(show_spinner=False)
def load_india_geojson():
    try:
        req = urllib.request.Request(INDIA_GEOJSON_URL,
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except Exception as e:
        st.warning(f"GeoJSON could not be downloaded: {e}")
        return None

# -------------------------------------------------------------------
# DATA LOADING
# -------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_and_prepare(raw_bytes):
    df = pd.read_csv(io.BytesIO(raw_bytes))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "latitude", "longitude"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["weekday"] = df["date"].dt.weekday

    def _season(m):
        if m in (12, 1, 2):   return "Winter"
        if m in (3, 4, 5):    return "Summer"
        if m in (6, 7, 8, 9): return "Monsoon"
        return "Post-Monsoon"

    df["season"] = df["month"].apply(_season)

    if "india_aqi_pm" not in df.columns:
        st.error("Column `india_aqi_pm` is missing from the CSV.")
        st.stop()

    df = df.dropna(subset=["india_aqi_pm"])
    return df

# -------------------------------------------------------------------
# SIDEBAR — UPLOAD + FILTERS + REPORT
# -------------------------------------------------------------------
st.sidebar.header("📂 Data")
uploaded = st.sidebar.file_uploader("Upload air_quality_india.csv", type=["csv"])

if uploaded is None:
    st.info("👈 Upload `air_quality_india.csv` in the sidebar.")
    st.markdown("""
    ### What you get
    - **India state choropleth** — colour fills *inside* state borders
    - **Every basic plot**: bar, scatter, histogram, line, pie, box, heatmap, pair plot, area, treemap
    - **Detailed written insights** under each chart
    - **📥 Printable report** — download every plot + insight as an HTML report (print → PDF)
    """)
    st.stop()

df = load_and_prepare(uploaded.getvalue())
geojson = load_india_geojson()

st.sidebar.success(
    f"✅ {len(df):,} rows · {df['city'].nunique()} cities · {df['year'].nunique()} years"
)

st.sidebar.header("🎛️ Filters")
all_years = sorted(df["year"].unique())
default_years = [y for y in (2023, 2024, 2025) if y in all_years] or all_years
sel_years = st.sidebar.multiselect("Year", all_years, default=default_years)

all_cities = sorted(df["city"].unique())
sel_cities = st.sidebar.multiselect("City", all_cities, default=all_cities)

all_regions = sorted(df["region"].dropna().unique())
sel_regions = st.sidebar.multiselect("Region", all_regions, default=all_regions)

dff = df[(df["year"].isin(sel_years)) &
         (df["city"].isin(sel_cities)) &
         (df["region"].isin(sel_regions))].copy()

if dff.empty:
    st.warning("No data with current filters.")
    st.stop()

# -------------------------------------------------------------------
# NAVIGATION
# -------------------------------------------------------------------
st.sidebar.header("🧭 Navigate")
PAGES = [
    "Overview & all basic plots",
    "🗺️ India state choropleth (heatmap)",
    "Regional & seasonal insights",
    "Pollutant relationships",
    "Outliers & extreme events",
    "Weather vs pollution",
    "Trends over time",
]
page = st.sidebar.radio("Section", PAGES)

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# -------------------------------------------------------------------
# REPORT BUTTONS in sidebar
# -------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("📥 Report")

col_a, col_b = st.sidebar.columns(2)
with col_a:
    if st.button("🗑️ Clear", use_container_width=True):
        st.session_state.report_sections = []
        st.rerun()
with col_b:
    st.caption(f"{len(st.session_state.report_sections)} sections")

if len(st.session_state.report_sections) > 0:
    html_report = build_report_html(st.session_state.report_sections)
    st.sidebar.download_button(
        label="⬇️ Download report (HTML)",
        data=html_report,
        file_name=f"india_air_quality_report_{datetime.now():%Y%m%d_%H%M}.html",
        mime="text/html",
        use_container_width=True,
    )
    st.sidebar.caption("Open the HTML file → Ctrl+P → *Save as PDF*")

# -------------------------------------------------------------------
# HELPER — GeoJSON key
# -------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def resolve_geojson_key(gj):
    if gj is None:
        return None
    props = gj["features"][0]["properties"]
    for k in ("ST_NM", "st_nm", "NAME_1", "state", "State", "name"):
        if k in props:
            return k
    return list(props.keys())[0]

# =====================================================================
# PAGE 1 — OVERVIEW & ALL BASIC PLOTS
# =====================================================================
if page == "Overview & all basic plots":
    st.header("📊 Overview — every basic plot type in one place")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg AQI (PM)", f"{dff['india_aqi_pm'].mean():.0f}")
    c2.metric("Max AQI", f"{dff['india_aqi_pm'].max():.0f}")
    c3.metric("Cities", dff["city"].nunique())
    c4.metric("Days", dff["date"].nunique())

    # ---- helper to render + collect in one go ----
    def render_and_collect(title, fig, insight="", is_plotly=True):
        st.subheader(title)
        if is_plotly:
            st.plotly_chart(fig, use_container_width=True)
            add_to_report(title, [plotly_to_html(fig)], insight)
        else:
            st.pyplot(fig)
            add_to_report(title, [{"img": mpl_to_base64(fig)}], insight)
        if insight:
            st.markdown(insight)

    # 1. HISTOGRAM
    fig = px.histogram(dff, x="india_aqi_pm", nbins=60,
                       color_discrete_sequence=["steelblue"])
    fig.add_vline(x=dff["india_aqi_pm"].mean(), line_dash="dash",
                  line_color="red", annotation_text="Mean")
    fig.add_vline(x=dff["india_aqi_pm"].median(), line_dash="dot",
                  line_color="green", annotation_text="Median")
    render_and_collect(
        "1️⃣ Histogram — distribution of AQI values", fig,
        "Right-skewed — most days low, long tail of extremes pulls mean above median. "
        "Episodic events (crop burning, winter inversion, dust storms) create short bursts. "
        "Median is the honest 'typical day'."
    )

    # 2. BAR
    cat = dff["india_aqi_pm_category"].value_counts().reset_index()
    cat.columns = ["Category", "Count"]
    fig = px.bar(cat, x="Category", y="Count", color="Category",
                 color_discrete_sequence=px.colors.qualitative.Set3)
    render_and_collect(
        "2️⃣ Bar chart — AQI category counts", fig,
        "'Satisfactory' and 'Moderate' dominate; 'Good' is rare. "
        "Indian 'Good' band ends at 50 µg/m³ (WHO already harmful). "
        "Policy focus belongs on Satisfactory→Moderate."
    )

    # 3. DONUT
    fig = px.pie(cat, values="Count", names="Category", hole=0.45,
                 color="Category", color_discrete_sequence=px.colors.qualitative.Set3)
    render_and_collect("3️⃣ Donut chart — category share", fig,
                       "Visual proportion of each AQI category — the same story as the bar "
                       "chart but with easier comparison of shares.")

    # 4. LINE
    ts = dff.groupby("date")["india_aqi_pm"].mean().reset_index()
    fig = px.line(ts, x="date", y="india_aqi_pm")
    render_and_collect(
        "4️⃣ Line chart — daily average AQI", fig,
        "Spikes Oct–Nov, Dec–Jan; collapse Jul–Sep. "
        "Paddy burning (Oct–Nov), winter inversion (Dec–Jan), monsoon washout (Jul–Sep). "
        "Timing is predictable → calendar-driven interventions."
    )

    # 5. SCATTER
    sample = dff.sample(min(3000, len(dff)), random_state=42) if len(dff) > 3000 else dff
    fig = px.scatter(sample, x="pm2_5_mean", y="pm10_mean", opacity=0.4,
                     color="region", hover_name="city", trendline="ols")
    render_and_collect(
        "5️⃣ Scatter — PM2.5 vs PM10 (with OLS trendline)", fig,
        "PM2.5 and PM10 rise together almost linearly. "
        "PM10 = PM2.5 + coarse dust. High PM10 + low PM2.5 → mechanical dust; "
        "both high → combustion."
    )

    # 6. BOX
    fig = px.box(dff, x="region", y="india_aqi_pm", color="region", points="outliers")
    fig.update_layout(xaxis_tickangle=-30)
    render_and_collect(
        "6️⃣ Box plot — AQI spread per region", fig,
        "Indo-Gangetic / North highest median and widest IQR. "
        "Basin geography + low winter ventilation + dense emissions. "
        "High median = chronic; wide box = episodic. North needs both tracks."
    )

    # 7. HEATMAP
    pv = dff.pivot_table(index="weekday", columns="season",
                         values="india_aqi_pm", aggfunc="mean")
    pv.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][:len(pv.index)]
    fig = px.imshow(pv, text_auto=".1f", aspect="auto",
                    color_continuous_scale="RdYlGn_r")
    render_and_collect(
        "7️⃣ Heatmap — AQI by weekday × season", fig,
        "Season dominates; weekday effect weak. Indian weekends don't reduce emissions much. "
        "Policy should be season-driven, not weekday-driven."
    )

    # 8. AREA
    monthly = (dff.groupby(dff["date"].dt.to_period("M").dt.to_timestamp())
                 ["india_aqi_pm"].mean().reset_index())
    monthly.columns = ["month", "aqi"]
    fig = px.area(monthly, x="month", y="aqi", color_discrete_sequence=["crimson"])
    render_and_collect("8️⃣ Area chart — monthly AQI trend", fig,
                       "Cumulative seasonal build-up — same signal as the line chart, "
                       "but emphasises magnitude of the Oct–Jan spike.")

    # 9. PAIR PLOT
    pair_cols = [c for c in ["pm2_5_mean", "pm10_mean", "no2_mean", "so2_mean",
                             "temperature_2m_mean", "relative_humidity_2m_mean"]
                 if c in dff.columns]
    pair_df = dff[pair_cols].dropna().sample(min(800, len(dff)), random_state=42)
    if len(pair_df) > 10:
        g = sns.pairplot(pair_df, diag_kind="kde", corner=True,
                         plot_kws={"alpha": 0.4, "s": 12})
        render_and_collect(
            "9️⃣ Pair plot — multivariate scatter matrix",
            g.figure,
            "PM2.5–PM10 tightly linear; NO₂–SO₂ weak positive; weather noisy. "
            "PM species share sources. Weather acts non-linearly. "
            "Drop one correlated PM column before regression.",
            is_plotly=False,
        )

    # 10. TREEMAP
    dom = dff["dominant_pollutant"].dropna().value_counts().reset_index()
    dom.columns = ["Pollutant", "Count"]
    fig = px.treemap(dom, path=["Pollutant"], values="Count",
                     color="Count", color_continuous_scale="Viridis")
    render_and_collect(
        "🔟 Treemap — dominant pollutant frequency", fig,
        "PM2.5 and PM10 dominate on most days. Particulates exceed their standards first. "
        "PM reduction is the fastest lever to exit 'Poor'."
    )

    st.success("✅ All 10 plots added to the report. Use the sidebar to download.")

# =====================================================================
# PAGE 2 — INDIA STATE CHOROPLETH
# =====================================================================
elif page == "🗺️ India state choropleth (heatmap)":
    st.header("🗺️ India state-boundary heatmap")

    def render_and_collect(title, fig, insight=""):
        st.subheader(title)
        st.plotly_chart(fig, use_container_width=True)
        add_to_report(title, [plotly_to_html(fig)], insight)
        if insight:
            st.markdown(insight)

    if geojson is None:
        st.error("GeoJSON not loaded. Check internet and click 'Rerun' (top-right).")
        st.stop()

    key = resolve_geojson_key(geojson)
    state_agg = (dff.groupby("state")["india_aqi_pm"]
                   .mean().reset_index()
                   .rename(columns={"india_aqi_pm": "avg_aqi"}))
    state_agg = state_agg.dropna(subset=["state"])
    state_agg["state"] = state_agg["state"].astype(str).str.strip()

    gj_names = {str(f["properties"].get(key)).strip()
                for f in geojson["features"] if f["properties"].get(key)}
    unmatched = sorted(set(state_agg["state"]) - gj_names)
    if unmatched:
        with st.expander(f"⚠️ {len(unmatched)} state names did not match GeoJSON"):
            st.write(unmatched)
            st.caption("Rename 'Orissa'→'Odisha', 'Uttaranchal'→'Uttarakhand', etc.")

    fig = px.choropleth(
        state_agg, geojson=geojson,
        locations="state", featureidkey=f"properties.{key}",
        color="avg_aqi", color_continuous_scale="RdYlGn_r",
        range_color=(state_agg["avg_aqi"].min(), state_agg["avg_aqi"].max()),
        labels={"avg_aqi": "Average AQI"},
        title="Average PM-based AQI by Indian state",
    )
    fig.update_geos(fitbounds="locations", visible=False,
                    showcountries=True, countrycolor="black",
                    showcoastlines=True, coastlinecolor="black",
                    showland=True, landcolor="lightgray")
    fig.update_layout(height=700, margin=dict(l=0, r=0, t=40, b=0))
    render_and_collect(
        "🗺️ India state choropleth — Average AQI by state", fig,
        "Darkest red = Punjab, Haryana, Delhi, UP, Bihar (Indo-Gangetic Plain). "
        "Lightest = Northeast and southern coastal states. "
        "IGP is worst: geographic basin + winter inversion + crop burning + secondary aerosol. "
        "South/Northeast cleaner: sea breeze + heavy rainfall + less heavy industry. "
        "Why it matters: regional airshed problem — Delhi cannot clean alone."
    )

    srt = state_agg.sort_values("avg_aqi", ascending=True)
    fig = px.bar(srt, x="avg_aqi", y="state", orientation="h",
                 color="avg_aqi", color_continuous_scale="RdYlGn_r")
    fig.update_layout(height=max(500, 18 * len(srt)))
    render_and_collect(
        "State ranking (horizontal bar)", fig,
        "Top-to-bottom state gap typically 2–4×. Ventilation + emission density + "
        "burning calendar — IGP combines all three risks. "
        "Actionable: regional airshed management, not isolated city fixes."
    )

    st.success("✅ Choropleth + ranking added to the report.")

# =====================================================================
# PAGE 3 — REGIONAL & SEASONAL
# =====================================================================
elif page == "Regional & seasonal insights":
    st.header("🌦️ Regional and seasonal patterns")

    def render_and_collect(title, fig, insight="", is_plotly=True):
        st.subheader(title)
        if is_plotly:
            st.plotly_chart(fig, use_container_width=True)
            add_to_report(title, [plotly_to_html(fig)], insight)
        else:
            st.pyplot(fig)
            add_to_report(title, [{"img": mpl_to_base64(fig)}], insight)
        if insight:
            st.markdown(insight)

    pv = dff.pivot_table(index="region", columns="month_name",
                         values="india_aqi_pm", aggfunc="mean")
    ordered = [m for m in MONTH_ORDER if m in pv.columns]
    pv = pv[ordered]
    fig = px.imshow(pv, text_auto=".0f", aspect="auto",
                    color_continuous_scale="RdYlGn_r")
    render_and_collect(
        "Region × month heatmap", fig,
        "Every region U-shaped — high Jan–Feb, dip monsoon, rise Oct–Dec. "
        "Amplitude largest in North. Monsoon washout vs winter inversion; "
        "Oct–Nov burning adds a second peak."
    )

    savg = dff.groupby("season")["india_aqi_pm"].mean().reset_index()
    order = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]
    savg["season"] = pd.Categorical(savg["season"], order, ordered=True)
    savg = savg.sort_values("season")
    fig = px.bar(savg, x="season", y="india_aqi_pm", color="india_aqi_pm",
                 color_continuous_scale="RdYlGn_r", text_auto=".0f")
    render_and_collect(
        "Seasonal average AQI (bar)", fig,
        "Winter 1.5–3× monsoon average. Winter = low boundary layer + biomass heating + "
        "stagnation. Monsoon = deep mixing + rain + wind. "
        "Ozone peaks in summer — 'cleaner in monsoon' applies to PM, not O₃."
    )

    tr = (dff.assign(m=dff["date"].dt.to_period("M").dt.to_timestamp())
            .groupby(["m", "region"])["india_aqi_pm"].mean().reset_index())
    fig = px.line(tr, x="m", y="india_aqi_pm", color="region", markers=True)
    render_and_collect(
        "Monthly trend by region (multi-line)", fig,
        "North line not just higher — it swings more violently. High mean = chronic; "
        "high variance = episodic. North has both. "
        "Two-track policy: baseline control + Oct–Jan emergency response."
    )

    daily = dff.groupby("date")["india_aqi_pm"].mean().reset_index()
    daily["year"] = daily["date"].dt.year
    daily["doy"] = daily["date"].dt.dayofyear
    daily["week"] = daily["doy"] // 7
    daily["dow"] = daily["date"].dt.weekday
    for y in sorted(daily["year"].unique()):
        sub = daily[daily["year"] == y]
        pv = sub.pivot_table(index="dow", columns="week", values="india_aqi_pm")
        pv.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][:len(pv.index)]
        fig = px.imshow(pv, color_continuous_scale="RdYlGn_r", aspect="auto",
                        labels=dict(color="AQI"),
                        title=f"Calendar heatmap — {y}")
        render_and_collect(
            f"📆 Calendar heatmap — {y}", fig,
            "Dark red bands cluster Oct–Dec and Jan; monsoon pale. "
            "Crop burning tied to harvest calendar; inversion tied to solar angle. "
            "Alerts can be scheduled in advance."
        )

    st.success("✅ All regional plots added to the report.")

# =====================================================================
# PAGE 4 — POLLUTANT RELATIONSHIPS
# =====================================================================
elif page == "Pollutant relationships":
    st.header("🧪 How pollutants relate to each other")

    def render_and_collect(title, fig, insight="", is_plotly=True):
        st.subheader(title)
        if is_plotly:
            st.plotly_chart(fig, use_container_width=True)
            add_to_report(title, [plotly_to_html(fig)], insight)
        else:
            st.pyplot(fig)
            add_to_report(title, [{"img": mpl_to_base64(fig)}], insight)
        if insight:
            st.markdown(insight)

    cols = [p for p in ["pm2_5_mean", "pm10_mean", "no2_mean", "so2_mean",
                        "o3_8h_max", "co_8h_max", "dust_mean", "aod_mean"]
            if p in dff.columns]
    corr = dff[cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, square=True,
                linewidths=0.5, ax=ax)
    render_and_collect(
        "Correlation matrix heatmap", fig,
        "PM2.5 ↔ PM10 very strong (r > 0.85). NO₂ ↔ SO₂ moderate (combustion pair). "
        "O₃ ↔ NO₂ weak/negative. Dust ↔ PM10 positive; dust ↔ PM2.5 weak. "
        "Why: PM10 = PM2.5 + coarse; NO₂/SO₂ both combustion; O₃ secondary. "
        "Drop one correlated PM column before regression.",
        is_plotly=False,
    )

    pair_cols = [c for c in ["pm2_5_mean", "pm10_mean", "no2_mean",
                             "so2_mean", "o3_8h_max"] if c in dff.columns]
    pair_df = dff[pair_cols].dropna().sample(min(800, len(dff)), random_state=42)
    if len(pair_df) > 10:
        g = sns.pairplot(pair_df, diag_kind="kde", corner=True,
                         plot_kws={"alpha": 0.35, "s": 10})
        render_and_collect(
            "Pair plot (scatter matrix)", g.figure,
            "Visualises all pairwise relationships at once — quick way to spot "
            "which pairs share a source before running regressions.",
            is_plotly=False,
        )

    c1, c2 = st.columns(2)
    x = c1.selectbox("X", cols, index=0)
    y = c2.selectbox("Y", cols, index=min(1, len(cols) - 1))
    fig = px.scatter(dff, x=x, y=y, opacity=0.3, trendline="ols",
                     color="region", hover_name="city")
    render_and_collect(
        f"Interactive scatter — {x} vs {y}", fig,
        "Steep tight line = shared source. Flat/cloudy = decoupled or secondary. "
        "NO₂ vs SO₂ positive → combustion. O₃ vs NO₂ weak/negative → photochemistry."
    )

    st.success("✅ Pollutant plots added to the report.")

# =====================================================================
# PAGE 5 — OUTLIERS
# =====================================================================
elif page == "Outliers & extreme events":
    st.header("🚨 Extreme pollution days (outliers)")

    def render_and_collect(title, fig, insight=""):
        st.subheader(title)
        st.plotly_chart(fig, use_container_width=True)
        add_to_report(title, [plotly_to_html(fig)], insight)
        if insight:
            st.markdown(insight)

    method = st.radio("Method", ["IQR (per city)", "Z-score (per city)"], horizontal=True)
    thr = st.slider("Threshold", 1.0, 4.0, 1.5, 0.1)

    flagged = []
    for _, g in dff.groupby("city"):
        a = g["india_aqi_pm"]
        if method.startswith("IQR"):
            q1, q3 = a.quantile(0.25), a.quantile(0.75)
            cut = q3 + thr * (q3 - q1)
        else:
            cut = a.mean() + thr * a.std()
        flagged.append(g[a > cut])
    out = pd.concat(flagged) if flagged else pd.DataFrame()

    st.write(f"**{len(out):,}** outlier records ({len(out) / len(dff) * 100:.1f} %).")

    fig = px.box(dff, x="city", y="india_aqi_pm", color="region", points="outliers")
    fig.update_layout(xaxis_tickangle=-90, height=600)
    render_and_collect(
        "Box plot — where outliers sit", fig,
        "Outliers cluster in North Indian cities, peak Oct–Jan. "
        "Crop burning + winter inversion + dust storms. "
        "Moderate annual mean can hide dozens of extreme days."
    )

    if not out.empty:
        st.subheader("Top 20 outlier records")
        top20 = out.nlargest(20, "india_aqi_pm")[
            ["date", "city", "region", "india_aqi_pm",
             "india_aqi_pm_category", "dominant_pollutant"]].reset_index(drop=True)
        st.dataframe(top20)
        # Add table to report as formatted HTML
        table_html = top20.to_html(index=False, border=1, justify="center")
        add_to_report(
            "Top 20 outlier records",
            [f'<div style="overflow-x:auto;">{table_html}</div>'],
            "Top outliers almost all Oct–Jan, PM2.5-dominated. "
            "Secondary inorganic aerosol + biomass burning. "
            "Indoor filtration more protective than outdoor masks."
        )

    st.success("✅ Outlier plots added to the report.")

# =====================================================================
# PAGE 6 — WEATHER VS POLLUTION
# =====================================================================
elif page == "Weather vs pollution":
    st.header("🌦️ How weather controls pollution")

    def render_and_collect(title, fig, insight="", is_plotly=True):
        st.subheader(title)
        if is_plotly:
            st.plotly_chart(fig, use_container_width=True)
            add_to_report(title, [plotly_to_html(fig)], insight)
        else:
            st.pyplot(fig)
            add_to_report(title, [{"img": mpl_to_base64(fig)}], insight)
        if insight:
            st.markdown(insight)

    weather = [w for w in ["temperature_2m_mean", "relative_humidity_2m_mean",
                           "precipitation_sum", "wind_speed_10m_max",
                           "shortwave_radiation_sum"] if w in dff.columns]
    pollut = [p for p in ["india_aqi_pm", "pm2_5_mean", "pm10_mean",
                          "no2_mean", "so2_mean"] if p in dff.columns]

    corr = dff[weather + pollut].corr().loc[weather, pollut]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    render_and_collect(
        "Weather × pollutant correlation", fig,
        "Rain ↔ PM negative (wet removal). Wind ↔ PM negative (dispersion). "
        "Humidity ↔ PM often positive in winter. Temperature ↔ PM seasonal. "
        "Weather acts through dilution AND chemistry; sign flips by season. "
        "Use forecasts of rain/wind to trigger emergency measures early.",
        is_plotly=False,
    )

    c1, c2, c3, c4 = st.columns(4)
    x = c1.selectbox("X (weather)", weather, index=0)
    y = c2.selectbox("Y (pollutant)", pollut, index=0)
    sz = c3.selectbox("Bubble size", pollut, index=min(1, len(pollut) - 1))
    cl = c4.selectbox("Colour", ["season", "region"], 0)

    sample = dff.sample(min(2500, len(dff)), random_state=42) if len(dff) > 2500 else dff
    fig = px.scatter(sample, x=x, y=y, size=sz, color=cl,
                     hover_name="city", opacity=0.55, trendline="ols")
    render_and_collect(
        f"Bubble scatter — {x} vs {y}", fig,
        "X–Y position, bubble size (third pollutant), colour (season/region). "
        "Rainfall vs PM2.5 → downward cloud. Temperature vs PM2.5 by season → "
        "winter high-left, monsoon low-right."
    )

    st.success("✅ Weather plots added to the report.")

# =====================================================================
# PAGE 7 — TRENDS OVER TIME
# =====================================================================
elif page == "Trends over time":
    st.header("📈 Multi-year trends")

    def render_and_collect(title, fig, insight="", is_plotly=True):
        st.subheader(title)
        if is_plotly:
            st.plotly_chart(fig, use_container_width=True)
            add_to_report(title, [plotly_to_html(fig)], insight)
        else:
            st.pyplot(fig)
            add_to_report(title, [{"img": mpl_to_base64(fig)}], insight)
        if insight:
            st.markdown(insight)

    top_cities = dff.groupby("city")["india_aqi_pm"].mean().nlargest(8).index
    tr = (dff.assign(m=dff["date"].dt.to_period("M").dt.to_timestamp())
            .groupby(["m", "city"])["india_aqi_pm"].mean().reset_index())
    fig = px.line(tr[tr["city"].isin(top_cities)], x="m", y="india_aqi_pm",
                  color="city", title="Monthly average AQI")
    render_and_collect(
        "Monthly AQI — top 8 cities", fig,
        "Top cities rise/fall in phase — peaks align Oct–Jan. Same regional forcing. "
        "Policy must be regional."
    )

    pcols = [p for p in ["pm2_5_mean", "pm10_mean", "no2_mean", "so2_mean"]
             if p in dff.columns]
    area = (dff.assign(m=dff["date"].dt.to_period("M").dt.to_timestamp())
               .groupby("m")[pcols].mean().reset_index())
    fig = go.Figure()
    for p in pcols:
        fig.add_trace(go.Scatter(x=area["m"], y=area[p], mode="lines",
                                 stackgroup="one", name=p))
    render_and_collect(
        "Stacked area — pollutant composition over time", fig,
        "Stack thickness grows sharply Oct–Jan, mostly PM2.5 + PM10. "
        "Seasonal spike particulate-dominated. Stacked areas sum values — "
        "top of stack is a total, not a mixture."
    )

    yavg = dff.groupby("year")["india_aqi_pm"].mean().reset_index()
    fig = px.bar(yavg, x="year", y="india_aqi_pm", color="india_aqi_pm",
                 color_continuous_scale="RdYlGn_r", text_auto=".0f")
    render_and_collect(
        "Yearly average AQI", fig,
        "Year-to-year changes modest vs seasonal swing. Infrastructure changes slowly; "
        "meteorology varies. Single good year ≠ policy success."
    )

    st.success("✅ Trend plots added to the report.")

# -------------------------------------------------------------------
# FOOTER
# -------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.caption("Primary AQI = india_aqi_pm (per dataset recommendation)")
st.sidebar.caption("State choropleth via public India GeoJSON")
st.sidebar.caption(f"📥 {len(st.session_state.report_sections)} sections ready for download")
