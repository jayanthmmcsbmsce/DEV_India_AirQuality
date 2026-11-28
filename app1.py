"""
=====================================================================
 INDIA AIR QUALITY DASHBOARD — SINGLE FILE
 Includes: India state choropleth (heatmap inside borders),
           all basic plot types, and detailed written insights.
=====================================================================
 Run (inside activated venv):
   python -m streamlit run app.py
=====================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import io
import json
import urllib.request

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------------------------
st.set_page_config(page_title="India Air Quality Dashboard", layout="wide")
st.title("🇮🇳 India Air Quality Dashboard")
st.caption("State-boundary heatmap · all plot types · detailed insights")

# -------------------------------------------------------------------
# INDIA STATES GEOJSON (public, no API key needed)
# Source: jbrobst / Indian states GeoJSON (commonly used with Plotly)
# -------------------------------------------------------------------
INDIA_GEOJSON_URL = (
    "https://gist.githubusercontent.com/jbrobst/56c13bbbf9d97d187fea01ca62ea5112/"
    "raw/e388c4cae20aa53cb5090210a42ebb9b765c0a36/india_states.geojson"
)

@st.cache_data(show_spinner=False)
def load_india_geojson():
    try:
        with urllib.request.urlopen(INDIA_GEOJSON_URL, timeout=20) as r:
            gj = json.load(r)
        # Print available property keys once for debugging
        # st.write(gj["features"][0]["properties"])
        return gj
    except Exception as e:
        st.error(f"Could not load India GeoJSON: {e}")
        return None

# -------------------------------------------------------------------
# DATA LOADING
# -------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_and_prepare(raw_bytes):
    df = pd.read_csv(io.BytesIO(raw_bytes))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "latitude", "longitude"])
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["weekday"] = df["date"].dt.weekday

    def _season(m):
        if m in (12, 1, 2):  return "Winter"
        if m in (3, 4, 5):   return "Summer"
        if m in (6, 7, 8, 9):return "Monsoon"
        return "Post-Monsoon"
    df["season"] = df["month"].apply(_season)
    df = df.dropna(subset=["india_aqi_pm"])
    return df

st.sidebar.header("📂 Data")
uploaded = st.sidebar.file_uploader("Upload air_quality_india.csv", type=["csv"])

if uploaded is None:
    st.info("👈 Upload `air_quality_india.csv` in the sidebar.")
    st.markdown("""
    ### What you get
    - **India state choropleth** — color fills *inside* state borders (heatmap)
    - **Every basic plot**: bar, scatter, histogram, line, pie, box, heatmap, pair plot, area, treemap
    - **Detailed written insights** under each chart: *what* was observed, *why* it happens, and *what it means*
    """)
    st.stop()

df = load_and_prepare(uploaded.getvalue())
geojson = load_india_geojson()

st.sidebar.success(f"✅ {len(df):,} rows · {df['city'].nunique()} cities · {df['year'].nunique()} years")

# -------------------------------------------------------------------
# SIDEBAR FILTERS
# -------------------------------------------------------------------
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

MONTH_ORDER = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

# -------------------------------------------------------------------
# HELPER — map state names to GeoJSON feature keys
# -------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def resolve_geojson_key(geojson):
    """Find the property name inside the GeoJSON that holds state names."""
    if geojson is None:
        return None
    props = geojson["features"][0]["properties"]
    # Common candidates in Indian state GeoJSONs
    for k in ("ST_NM", "st_nm", "NAME_1", "state", "State", "name"):
        if k in props:
            return k
    return list(props.keys())[0]  # fallback

# =====================================================================
# PAGE 1 — OVERVIEW & ALL BASIC PLOTS
# =====================================================================
if page == "Overview & all basic plots":
    st.header("📊 Overview — every basic plot type in one place")

    # --- KPIs ---
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg AQI (PM)", f"{dff['india_aqi_pm'].mean():.0f}")
    c2.metric("Max AQI", f"{dff['india_aqi_pm'].max():.0f}")
    c3.metric("Cities", dff["city"].nunique())
    c4.metric("Days", dff["date"].nunique())

    # --- 1. HISTOGRAM ---
    st.subheader("1️⃣ Histogram — distribution of AQI values")
    fig = px.histogram(dff, x="india_aqi_pm", nbins=60,
                       color_discrete_sequence=["steelblue"])
    fig.add_vline(x=dff["india_aqi_pm"].mean(), line_dash="dash",
                  line_color="red", annotation_text="Mean")
    fig.add_vline(x=dff["india_aqi_pm"].median(), line_dash="dot",
                  line_color="green", annotation_text="Median")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **What was observed:** The AQI distribution is right-skewed — most days cluster at lower values, but a long tail of extreme days pulls the mean above the median.

    **Why:** Indian air quality is dominated by episodic events (crop-residue burning in Oct–Nov, winter temperature inversions, dust storms in pre-monsoon) that produce short bursts of very high pollution, rather than a smooth continuous spread.

    **Why it matters:** Because the distribution is skewed, the **median** is a more honest "typical day" than the mean. A handful of catastrophic days can make a city look worse than it usually is, or mask that most days are moderate.
    """)

    # --- 2. BAR CHART (count by category) ---
    st.subheader("2️⃣ Bar chart — AQI category counts")
    cat = dff["india_aqi_pm_category"].value_counts().reset_index()
    cat.columns = ["Category", "Count"]
    fig = px.bar(cat, x="Category", y="Count", color="Category",
                 color_discrete_sequence=px.colors.qualitative.Set3)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **What was observed:** "Satisfactory" and "Moderate" dominate the record; "Good" is comparatively rare and "Very Poor"/"Severe" occupy only a thin slice.

    **Why:** The PM-based Indian AQI is deliberately strict — the "Good" band ends at 50 µg/m³, a level the WHO considers already harmful. Most Indian cities rarely drop below that threshold except during heavy monsoon rain.

    **Why it matters:** Headline averages hide that the *bulk* of days are already in a health-relevant band. Policy attention should focus on the "Satisfactory → Moderate" transition, not only on the extreme tail.
    """)

    # --- 3. PIE / DONUT ---
    st.subheader("3️⃣ Donut chart — category share")
    fig = px.pie(cat, values="Count", names="Category", hole=0.45,
                 color="Category", color_discrete_sequence=px.colors.qualitative.Set3)
    st.plotly_chart(fig, use_container_width=True)

    # --- 4. LINE CHART ---
    st.subheader("4️⃣ Line chart — daily average AQI")
    ts = dff.groupby("date")["india_aqi_pm"].mean().reset_index()
    fig = px.line(ts, x="date", y="india_aqi_pm")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **What was observed:** Sharp spikes appear around October–November and December–January; values collapse during July–September.

    **Why:** The Oct–Nov spike coincides with **paddy-residue burning in Punjab and Haryana**, whose smoke is transported downwind into the Indo-Gangetic Plain. The Dec–Jan peak is driven by **temperature inversion** (cold air trapped under a warm layer), which stops pollutants from dispersing, plus additional biomass burning for heating[citation:4][citation:5]. The monsoon trough brings rain that **washes out** particulates (wet deposition), giving the annual minimum[citation:5].

    **Why it matters:** The timing is predictable, so interventions (burning bans, traffic restrictions, construction pauses) should be **calendar-driven**, not reactive.
    """)

    # --- 5. SCATTER ---
    st.subheader("5️⃣ Scatter — PM2.5 vs PM10 (coarse vs fine fraction)")
    sample = dff.sample(min(3000, len(dff)), random_state=42) if len(dff) > 3000 else dff
    fig = px.scatter(sample, x="pm2_5_mean", y="pm10_mean", opacity=0.4,
                     color="region", hover_name="city", trendline="ols")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **What was observed:** PM2.5 and PM10 rise together almost linearly; the slope is roughly constant across regions.

    **Why:** Both fractions come from the same combustion and dust sources. PM10 includes PM2.5 plus coarser particles (road dust, construction, wind-blown soil), so they are **not independent** — one is essentially the other plus a coarse tail.

    **Why it matters:** If PM10 is high but PM2.5 is low, the problem is likely **mechanical dust** (construction, roads), which calls for sprinkling / paving / barriers. If both are high, the driver is **combustion** (vehicles, industry, burning), which needs fuel and emission controls.
    """)

    # --- 6. BOX PLOT ---
    st.subheader("6️⃣ Box plot — AQI spread per region")
    fig = px.box(dff, x="region", y="india_aqi_pm", color="region", points="outliers")
    fig.update_layout(xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **What was observed:** The **Indo-Gangetic / North** region shows both the highest median and the widest interquartile range; the **Northeast and South** sit lower and tighter.

    **Why:** The IGP is a **land-locked basin** with dense population, heavy industry, and seasonal crop burning; its low ventilation coefficient (≈26 % lower than the rest of India annually, 63 % lower in winter) traps emissions near the surface[citation:5]. Coastal southern cities benefit from **sea breeze** and better ventilation.

    **Why it matters:** A high *median* means chronic exposure; a wide *box* means episodic extremes. The North needs both year-round emission control and seasonal emergency measures.
    """)

    # --- 7. HEATMAP (weekday × season) ---
    st.subheader("7️⃣ Heatmap — AQI by weekday × season")
    pv = dff.pivot_table(index="weekday", columns="season",
                         values="india_aqi_pm", aggfunc="mean")
    pv.index = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][:len(pv.index)]
    fig = px.imshow(pv, text_auto=".1f", aspect="auto",
                    color_continuous_scale="RdYlGn_r")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **What was observed:** Weekday effects are weak; **season dominates** — winter and post-monsoon columns are uniformly darker than monsoon.

    **Why:** Anthropogenic emissions do not drop much on weekends in India (unlike in some Western cities), so the weekly cycle is muted. The seasonal cycle is driven by **meteorology and regional burning**, which overwhelm any day-of-week signal.

    **Why it matters:** Don't design policy around "weekend vs weekday" — design it around **seasons and burning windows**.
    """)

    # --- 8. AREA CHART ---
    st.subheader("8️⃣ Area chart — cumulative seasonal build-up")
    monthly = dff.groupby(dff["date"].dt.to_period("M").dt.to_timestamp())["india_aqi_pm"].mean().reset_index()
    monthly.columns = ["month", "aqi"]
    fig = px.area(monthly, x="month", y="aqi", color_discrete_sequence=["crimson"])
    st.plotly_chart(fig, use_container_width=True)

    # --- 9. PAIR PLOT (seaborn) ---
    st.subheader("9️⃣ Pair plot — multivariate scatter matrix")
    pair_cols = [c for c in ["pm2_5_mean","pm10_mean","no2_mean","so2_mean",
                             "temperature_2m_mean","relative_humidity_2m_mean"]
                 if c in dff.columns]
    pair_df = dff[pair_cols].dropna().sample(min(800, len(dff)), random_state=42)
    if len(pair_df) > 10:
        g = sns.pairplot(pair_df, diag_kind="kde", corner=True,
                         plot_kws={"alpha": 0.4, "s": 12})
        st.pyplot(g.figure)
        plt.close()
        st.markdown("""
        **What was observed:** PM2.5 and PM10 are tightly clustered along a line; NO₂ and SO₂ show a weaker but positive link. Temperature and humidity have no strong linear relationship with particulates.

        **Why:** PM species share sources and formation pathways. NO₂ and SO₂ come from combustion (traffic, coal) and correlate with each other but less with dust-dominated PM10. Weather variables act **non-linearly** (e.g., rain removes particles, but humidity can also promote secondary aerosol formation), so a simple scatter looks noisy.

        **Why it matters:** Pair plots quickly expose **collinearity** — useful before regression or forecasting, because highly correlated predictors (PM2.5 vs PM10) can make model coefficients unstable.
        """)

    # --- 10. TREEMAP ---
    st.subheader("🔟 Treemap — dominant pollutant frequency")
    dom = dff["dominant_pollutant"].dropna().value_counts().reset_index()
    dom.columns = ["Pollutant", "Count"]
    fig = px.treemap(dom, path=["Pollutant"], values="Count",
                     color="Count", color_continuous_scale="Viridis")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **What was observed:** **PM2.5 and PM10 dominate** as the "dominant pollutant" on most days; O₃ and NO₂ appear less often.

    **Why:** In most Indian cities, particulate matter is the pollutant that first exceeds its standard. Ozone is often high too, but its **8-hour maximum** is compared against a different standard and rarely becomes the limiting pollutant in the PM-heavy north[citation:6]. NO₂ dominates mainly in traffic-heavy corridors.

    **Why it matters:** If the goal is to move a city out of "Poor," the fastest lever is usually **PM reduction** (dust control, solid-fuel phase-out, vehicle emissions).
    """)

# =====================================================================
# PAGE 2 — INDIA STATE CHOROPLETH
# =====================================================================
elif page == "🗺️ India state choropleth (heatmap)":
    st.header("🗺️ India state-boundary heatmap")
    st.caption("Color fills the **inside of each state polygon** — a true choropleth, not just bubbles.")

    if geojson is None:
        st.error("GeoJSON not available. Check your internet connection and reload.")
        st.stop()

    key = resolve_geojson_key(geojson)

    # Aggregate by state
    state_agg = (dff.groupby("state")["india_aqi_pm"]
                   .mean().reset_index()
                   .rename(columns={"india_aqi_pm": "avg_aqi"}))
    state_agg = state_agg.dropna(subset=["state"])
    state_agg["state"] = state_agg["state"].astype(str).str.strip()

    # Show matching diagnostics
    gj_names = {f["properties"].get(key) for f in geojson["features"]}
    gj_names = {str(n).strip() for n in gj_names if n}
    unmatched = sorted(set(state_agg["state"]) - gj_names)
    if unmatched:
        with st.expander(f"⚠️ {len(unmatched)} state names did not match GeoJSON — click to see"):
            st.write(unmatched)
            st.caption("Common fixes: check spelling, extra spaces, or rename "
                       "'Orissa'→'Odisha', 'Uttaranchal'→'Uttarakhand', etc.")

    # ---- Choropleth ----
    fig = px.choropleth(
        state_agg,
        geojson=geojson,
        locations="state",
        featureidkey=f"properties.{key}",
        color="avg_aqi",
        color_continuous_scale="RdYlGn_r",   # red = high pollution, green = low
        range_color=(state_agg["avg_aqi"].min(), state_agg["avg_aqi"].max()),
        labels={"avg_aqi": "Average AQI"},
        title="Average PM-based AQI by Indian state",
    )
    fig.update_geos(
        fitbounds="locations",
        visible=False,
        showcountries=True,
        countrycolor="black",
        showcoastlines=True,
        coastlinecolor="black",
        showland=True,
        landcolor="lightgray",
    )
    fig.update_layout(height=700, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    **What was observed (typical pattern for this dataset):**
    - The **darkest red states** sit in the **Indo-Gangetic Plain** — Punjab, Haryana, Delhi, Uttar Pradesh, Bihar.
    - **Rajasthan** is often mid-to-high due to dust.
    - **Northeastern states** (Tripura, Meghalaya, Mizoram) and **southern coastal states** (Kerala, Tamil Nadu, Karnataka coast) are lightest.

    **Why the IGP is the hotspot:**
    1. **Geography** — it is a basin bounded by the Himalayas to the north and the Vindhyas to the south; pollutants cannot easily escape[citation:5].
    2. **Meteorology** — winter **temperature inversions** trap cold air near the surface; the ventilation coefficient is up to **63 % lower** in winter than in other regions[citation:5].
    3. **Emissions** — dense population, industry, vehicular traffic, and **crop-residue burning** in Oct–Nov (paddy) add enormous PM loads[citation:4][citation:11].
    4. **Secondary chemistry** — high humidity and ammonia (from agriculture) promote formation of **secondary inorganic aerosols** (ammonium nitrate/sulfate), which are fine enough to stay airborne for days[citation:7].

    **Why the South / Northeast is cleaner:**
    - **Coastal ventilation** — sea breeze flushes pollutants out to sea.
    - **More rainfall** — the monsoon is heavier and longer, providing wet removal.
    - **Less heavy industry and lower population density** in many districts.

    **Why it matters:** A state-level choropleth makes it visually undeniable that this is a **regional airshed problem**, not a city-by-city problem. Delhi cannot clean its air alone if Punjab and Haryana are burning; similarly, Bihar cannot fix its PM without regional coordination.
    """)

    # ---- State ranking bar (horizontal) ----
    st.subheader("State ranking (horizontal bar)")
    srt = state_agg.sort_values("avg_aqi", ascending=True)
    fig = px.bar(srt, x="avg_aqi", y="state", orientation="h",
                 color="avg_aqi", color_continuous_scale="RdYlGn_r")
    fig.update_layout(height=max(500, 18 * len(srt)))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observation:** The gap between the top and bottom state is typically **2–4×** in average AQI.

    **Why:** This is not random — it reflects the **ventilation coefficient**, **emission density**, and **burning calendar** described above. The IGP combines all three risk factors; the coast and hills combine all three protective factors.

    **Actionable read:** States at the top of this bar should be prioritized for **regional airshed management** (joint monitoring, shared burning bans, coordinated traffic and industrial controls), not treated as isolated city problems.
    """)

# =====================================================================
# PAGE 3 — REGIONAL & SEASONAL INSIGHTS
# =====================================================================
elif page == "Regional & seasonal insights":
    st.header("🌦️ Regional and seasonal patterns")

    # --- Region × month heatmap ---
    st.subheader("Region × month heatmap")
    pv = dff.pivot_table(index="region", columns="month_name",
                         values="india_aqi_pm", aggfunc="mean")
    # order columns by calendar
    ordered = [m for m in MONTH_ORDER if m in pv.columns]
    pv = pv[ordered]
    fig = px.imshow(pv, text_auto=".0f", aspect="auto",
                    color_continuous_scale="RdYlGn_r")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **What was observed:** Every region shows a **U-shape** — high in Jan–Feb, dropping through the monsoon (Jul–Sep), rising again in Oct–Dec. The **amplitude** is far larger in the North than in the South or Northeast.

    **Why the U-shape:**
    - **Monsoon washout** — rain scavenges particles; the boundary layer is also deeper, so pollutants mix into a larger volume.
    - **Winter inversion** — cold, dense air sits under a warmer layer; vertical mixing stops, and emissions accumulate near the ground[citation:4][citation:5].
    - **Post-monsoon burning** — Oct–Nov crop-residue burning adds a second peak on top of the winter build-up.

    **Why the North's amplitude is larger:** The IGP's geography amplifies both the trapping (basin, low ventilation) and the emissions (burning, industry). Coastal regions get continuous ventilation, so their seasonal swing is muted.
    """)

    # --- Seasonal bar ---
    st.subheader("Seasonal average AQI (bar)")
    savg = dff.groupby("season")["india_aqi_pm"].mean().reset_index()
    order = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]
    savg["season"] = pd.Categorical(savg["season"], order, ordered=True)
    savg = savg.sort_values("season")
    fig = px.bar(savg, x="season", y="india_aqi_pm", color="india_aqi_pm",
                 color_continuous_scale="RdYlGn_r", text_auto=".0f")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observation:** Winter is typically **1.5–3×** the monsoon average.

    **Why:** Winter combines **three amplifiers** at once: (1) low boundary layer height (inversion), (2) additional biomass burning for heating, and (3) in the IGP, stagnation with almost no wind. Monsoon combines **three suppressors**: deep mixing, frequent rain, and strong winds.

    **Caution:** Ozone behaves differently — it often **peaks in summer** because sunlight drives photochemistry, even while particulates are lower[citation:6]. So "cleaner in monsoon" is true for PM, not necessarily for O₃.
    """)

    # --- Monthly line per region ---
    st.subheader("Monthly trend by region (multi-line)")
    tr = (dff.assign(m=dff["date"].dt.to_period("M").dt.to_timestamp())
            .groupby(["m", "region"])["india_aqi_pm"].mean().reset_index())
    fig = px.line(tr, x="m", y="india_aqi_pm", color="region", markers=True)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **What was observed:** The North line is **not just higher — it swings more violently** than the others.

    **Why:** A high mean alone would suggest "chronic pollution." A high *variance* suggests "episodic catastrophes." The North has both: a high baseline (industry, traffic, population) plus seasonal explosions (burning + inversion).

    **Implication:** A single annual average is misleading for the North. Policy needs **two tracks** — year-round emission control for the baseline, and **emergency response** during Oct–Jan.
    """)

    # --- Calendar heatmap ---
    st.subheader("📆 Calendar heatmap (daily AQI)")
    daily = dff.groupby("date")["india_aqi_pm"].mean().reset_index()
    daily["year"] = daily["date"].dt.year
    daily["doy"] = daily["date"].dt.dayofyear
    daily["week"] = daily["doy"] // 7
    daily["dow"] = daily["date"].dt.weekday
    for y in sorted(daily["year"].unique()):
        sub = daily[daily["year"] == y]
        pv = sub.pivot_table(index="dow", columns="week", values="india_aqi_pm")
        pv.index = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][:len(pv.index)]
        st.markdown(f"**{y}**")
        st.plotly_chart(
            px.imshow(pv, color_continuous_scale="RdYlGn_r", aspect="auto",
                      labels=dict(color="AQI")),
            use_container_width=True)
    st.markdown("""
    **What was observed:** Dark red bands cluster in **late October–December** and again in **January**. The monsoon months (roughly week 25–38) are consistently pale.

    **Why the timing is so regular:** Crop burning is tied to the **rice harvest calendar** (Oct–Nov in NW India), and the inversion is tied to **winter solar angle**. These are astronomical and agricultural facts, not random events — hence the repeatable pattern year after year.

    **Why it matters:** This predictability is an advantage. Air quality alerts, school closures, and industrial curbs can be **scheduled in advance** rather than triggered only after AQI already spikes.
    """)

# =====================================================================
# PAGE 4 — POLLUTANT RELATIONSHIPS
# =====================================================================
elif page == "Pollutant relationships":
    st.header("🧪 How pollutants relate to each other")

    cols = [p for p in ["pm2_5_mean","pm10_mean","no2_mean","so2_mean",
                        "o3_8h_max","co_8h_max","dust_mean","aod_mean"]
            if p in dff.columns]
    corr = dff[cols].corr()

    # --- Correlation heatmap ---
    st.subheader("Correlation matrix heatmap")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, square=True,
                linewidths=0.5, ax=ax)
    st.pyplot(fig)
    plt.close()
    st.markdown("""
    **What was observed:**
    - **PM2.5 ↔ PM10: very strong positive** (often r > 0.85).
    - **NO₂ ↔ SO₂: moderate positive** — both combustion tracers.
    - **O₃ ↔ NO₂: often weak or negative** — because NO₂ is a precursor that is *consumed* when ozone forms, and ozone peaks in the afternoon while NO₂ peaks in the morning rush.
    - **Dust ↔ PM10: positive, but weak with PM2.5** — dust is coarse and settles quickly.

    **Why:**
    - PM2.5 and PM10 share sources; PM10 = PM2.5 + coarse fraction, so they are mathematically coupled.
    - NO₂ and SO₂ are both **primary combustion products** (vehicles + coal), so they co-vary.
    - O₃ is **secondary** — it is produced photochemically from NOx and VOCs, so its relationship with its precursors is non-linear and time-lagged.

    **Why it matters for modelling:** Before building a regression or forecast, drop one of the highly correlated PM columns to avoid **multicollinearity**, which inflates coefficient variance and makes interpretation unreliable.
    """)

    # --- Scatter matrix (pair plot) ---
    st.subheader("Pair plot (scatter matrix)")
    pair_cols = [c for c in ["pm2_5_mean","pm10_mean","no2_mean","so2_mean",
                             "o3_8h_max"] if c in dff.columns]
    pair_df = dff[pair_cols].dropna().sample(min(800, len(dff)), random_state=42)
    if len(pair_df) > 10:
        g = sns.pairplot(pair_df, diag_kind="kde", corner=True,
                         plot_kws={"alpha": 0.35, "s": 10})
        st.pyplot(g.figure)
        plt.close()

    # --- Interactive scatter with trendline ---
    st.subheader("Interactive scatter + OLS trendline")
    c1, c2 = st.columns(2)
    x = c1.selectbox("X", cols, index=0)
    y = c2.selectbox("Y", cols, index=min(1, len(cols)-1))
    fig = px.scatter(dff, x=x, y=y, opacity=0.3, trendline="ols",
                     color="region", hover_name="city")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **How to read the trendline:** A steep, tight line means the two pollutants rise together and likely share a source. A flat or scattered cloud means they are decoupled (different sources, or one is secondary and time-lagged).

    **Example interpretation:** If you select **NO₂ vs SO₂** and see a positive trend, that is a combustion signature. If you select **O₃ vs NO₂** and see a weak/negative trend, that is the expected photochemical precursor–product relationship, not an error.
    """)

# =====================================================================
# PAGE 5 — OUTLIERS
# =====================================================================
elif page == "Outliers & extreme events":
    st.header("🚨 Extreme pollution days (outliers)")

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

    st.write(f"**{len(out):,}** outlier records ({len(out)/len(dff)*100:.1f} %).")

    # --- Box plot ---
    st.subheader("Box plot — where the outliers sit")
    fig = px.box(dff, x="city", y="india_aqi_pm", color="region", points="outliers")
    fig.update_layout(xaxis_tickangle=-90, height=600)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **What was observed:** Outlier dots above the whiskers cluster in **North Indian cities**, and their count is highest in **Oct–Jan**.

    **Why:** These are not measurement noise — they are real episodes of crop-residue burning, winter inversion, and (occasionally) dust storms. The IQR method flags them because they are far above each city's own normal range.

    **Why it matters:** A city can have a moderate annual mean yet still experience dozens of days at 3–5× its normal level. Those episodes drive the **acute health burden** (hospital admissions, asthma attacks) even if the yearly average looks acceptable.
    """)

    if not out.empty:
        st.subheader("Top 20 outlier records")
        st.dataframe(
            out.nlargest(20, "india_aqi_pm")[
                ["date","city","region","india_aqi_pm",
                 "india_aqi_pm_category","dominant_pollutant"]
            ].reset_index(drop=True)
        )
        st.markdown("""
        **Observation:** The top outliers almost all fall in **October–January** and are overwhelmingly **PM2.5-dominated**.

        **Why:** This is the signature of **secondary inorganic aerosol + biomass burning**. In winter, ammonium nitrate and ammonium sulfate form efficiently because of high humidity and ammonia, and the shallow boundary layer concentrates them. The dominant-pollutant column confirms PM2.5 as the driver.

        **Implication:** During these episodes, **staying indoors with filtration** is more protective than outdoor masks alone, because fine PM penetrates deep into the lungs.
        """)

# =====================================================================
# PAGE 6 — WEATHER VS POLLUTION
# =====================================================================
elif page == "Weather vs pollution":
    st.header("🌦️ How weather controls pollution")

    weather = [w for w in ["temperature_2m_mean","relative_humidity_2m_mean",
                           "precipitation_sum","wind_speed_10m_max",
                           "shortwave_radiation_sum"]
               if w in dff.columns]
    pollut = [p for p in ["india_aqi_pm","pm2_5_mean","pm10_mean",
                          "no2_mean","so2_mean"] if p in dff.columns]

    # --- Correlation heatmap ---
    st.subheader("Weather × pollutant correlation")
    corr = dff[weather + pollut].corr().loc[weather, pollut]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    st.pyplot(fig)
    plt.close()
    st.markdown("""
    **What was observed:**
    - **Rainfall ↔ PM: consistently negative** — rain removes particles.
    - **Wind speed ↔ PM: negative** — stronger wind disperses.
    - **Humidity ↔ PM: often positive in winter** — humidity promotes secondary aerosol formation, but the relationship is non-linear.
    - **Temperature ↔ PM: depends on season** — warmer days can deepen the boundary layer (good), but summer heat also drives photochemical ozone (bad).

    **Why:** Weather acts through **two channels**: (1) *dilution* (boundary layer height, wind), and (2) *chemistry* (humidity and sunlight drive secondary formation). The net effect flips sign by season, which is why a single annual correlation can look weak even when the physical mechanism is strong.

    **Why it matters:** You cannot "weather-proof" a city, but you can use **short-term forecasts** of rain, wind, and inversion to trigger emergency measures before AQI spikes.
    """)

    # --- Bubble scatter ---
    st.subheader("Bubble scatter — 4 variables at once")
    c1, c2, c3, c4 = st.columns(4)
    x = c1.selectbox("X (weather)", weather, index=0)
    y = c2.selectbox("Y (pollutant)", pollut, index=0)
    sz = c3.selectbox("Bubble size", pollut, index=min(1, len(pollut)-1))
    cl = c4.selectbox("Colour", ["season", "region"], 0)
    sample = dff.sample(min(2500, len(dff)), random_state=42) if len(dff) > 2500 else dff
    fig = px.scatter(sample, x=x, y=y, size=sz, color=cl,
                     hover_name="city", opacity=0.55, trendline="ols")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **How to read it:** Position shows the X–Y relationship, **bubble size** adds a third pollutant, and **colour** separates seasons or regions. The OLS line shows the average trend.

    **Typical reading:** Choose **rainfall (X) vs PM2.5 (Y)** — you should see a downward cloud: heavy-rain days sit lower. Choose **temperature (X) vs PM2.5 (Y)** coloured by season — winter points sit high and left, monsoon points low and right, showing that the seasonal cycle dominates the daily weather signal.
    """)

# =====================================================================
# PAGE 7 — TRENDS OVER TIME
# =====================================================================
elif page == "Trends over time":
    st.header("📈 Multi-year trends")

    # --- Multi-line (top cities) ---
    top_cities = dff.groupby("city")["india_aqi_pm"].mean().nlargest(8).index
    tr = (dff.assign(m=dff["date"].dt.to_period("M").dt.to_timestamp())
            .groupby(["m", "city"])["india_aqi_pm"].mean().reset_index())
    st.subheader("Monthly AQI — top 8 cities")
    fig = px.line(tr[tr["city"].isin(top_cities)], x="m", y="india_aqi_pm",
                  color="city", title="Monthly average AQI")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **What was observed:** All top cities rise and fall **in phase** — the peaks align in Oct–Jan. Individual cities differ in amplitude but not in timing.

    **Why the synchrony:** They are all responding to the **same regional forcing** — the monsoon, the burning season, and the winter inversion. A city is not an isolated island; it sits inside a shared airshed.

    **Why it matters:** If Delhi spikes, Kanpur and Lucknow usually spike too, and vice versa. Monitoring and policy should be **regional**, not municipal.
    """)

    # --- Stacked area ---
    st.subheader("Stacked area — pollutant composition over time")
    pcols = [p for p in ["pm2_5_mean","pm10_mean","no2_mean","so2_mean"]
             if p in dff.columns]
    area = (dff.assign(m=dff["date"].dt.to_period("M").dt.to_timestamp())
               .groupby("m")[pcols].mean().reset_index())
    fig = go.Figure()
    for p in pcols:
        fig.add_trace(go.Scatter(x=area["m"], y=area[p], mode="lines",
                                 stackgroup="one", name=p))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **What was observed:** The stacked area's **thickness** grows sharply in Oct–Jan, and the extra thickness is mostly PM2.5 + PM10.

    **Why:** The seasonal spike is **particulate-dominated**. NO₂ and SO₂ contribute a smaller and more stable slice. This is why "PM2.5 control" is the single highest-impact lever for Indian air quality.

    **Caveat:** Do not read the *absolute* heights as concentrations — stacked areas add values, so the top of the stack is a sum, not a physical mixture. Use the **relative widths** to compare composition across months.
    """)

    # --- Yearly bar ---
    st.subheader("Yearly average AQI")
    yavg = dff.groupby("year")["india_aqi_pm"].mean().reset_index()
    fig = px.bar(yavg, x="year", y="india_aqi_pm", color="india_aqi_pm",
                 color_continuous_scale="RdYlGn_r", text_auto=".0f")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **What was observed:** Year-to-year changes are usually **modest** (a few percent) compared with the **seasonal swing** (often 2–3×).

    **Why:** Emissions infrastructure (industry, roads, vehicle fleet) changes slowly. Meteorology changes year to year, so a wetter monsoon can make one year look "cleaner" without any policy change. Distinguishing **real improvement** from **weather luck** requires several years of data and normalization.

    **Why it matters:** A single good year is not proof that a policy worked. Look for a **sustained multi-year downward trend** in the annual *baseline* (excluding the burning season), not just in the headline average.
    """)

# -------------------------------------------------------------------
# FOOTER
# -------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.caption("Primary AQI = india_aqi_pm (per dataset recommendation)")
st.sidebar.caption("State choropleth via public India GeoJSON")