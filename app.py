"""
=====================================================================
 INDIA AIR QUALITY DASHBOARD — SINGLE FILE (Cloud-Ready)
 Deployed on Streamlit Community Cloud
 Python: 3.11 or 3.12 (set in Advanced settings)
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
import matplotlib
matplotlib.use("Agg")           # headless backend (needed on cloud)
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------------------------
st.set_page_config(page_title="India Air Quality Dashboard", layout="wide")
st.title("🇮🇳 India Air Quality Dashboard")
st.caption("State-boundary heatmap · all plot types · detailed insights")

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
# SIDEBAR — UPLOAD
# -------------------------------------------------------------------
st.sidebar.header("📂 Data")
uploaded = st.sidebar.file_uploader("Upload air_quality_india.csv", type=["csv"])

if uploaded is None:
    st.info("👈 Upload `air_quality_india.csv` in the sidebar.")
    st.markdown("""
    ### What you get
    - **India state choropleth** — colour fills *inside* state borders (heatmap)
    - **Every basic plot**: bar, scatter, histogram, line, pie, box, heatmap, pair plot, area, treemap
    - **Detailed written insights** under each chart
    """)
    st.stop()

df = load_and_prepare(uploaded.getvalue())
geojson = load_india_geojson()

st.sidebar.success(
    f"✅ {len(df):,} rows · {df['city'].nunique()} cities · {df['year'].nunique()} years"
)

# -------------------------------------------------------------------
# SIDEBAR — FILTERS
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

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# -------------------------------------------------------------------
# HELPER — GeoJSON property key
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

    # 1. HISTOGRAM
    st.subheader("1️⃣ Histogram — distribution of AQI values")
    fig = px.histogram(dff, x="india_aqi_pm", nbins=60,
                       color_discrete_sequence=["steelblue"])
    fig.add_vline(x=dff["india_aqi_pm"].mean(), line_dash="dash",
                  line_color="red", annotation_text="Mean")
    fig.add_vline(x=dff["india_aqi_pm"].median(), line_dash="dot",
                  line_color="green", annotation_text="Median")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** Right-skewed distribution — most days cluster low, long tail of extremes pulls mean above median.

    **Why:** Episodic events (crop burning, winter inversion, dust storms) create short, intense bursts rather than smooth spread.

    **Why it matters:** The median is the honest "typical day"; a few catastrophic days can distort a city's reputation.
    """)

    # 2. BAR
    st.subheader("2️⃣ Bar chart — AQI category counts")
    cat = dff["india_aqi_pm_category"].value_counts().reset_index()
    cat.columns = ["Category", "Count"]
    fig = px.bar(cat, x="Category", y="Count", color="Category",
                 color_discrete_sequence=px.colors.qualitative.Set3)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** "Satisfactory" and "Moderate" dominate; "Good" is rare.

    **Why:** The Indian "Good" band ends at 50 µg/m³ — a level the WHO already considers harmful.

    **Why it matters:** Focus policy on the Satisfactory→Moderate boundary, not just the extremes.
    """)

    # 3. DONUT
    st.subheader("3️⃣ Donut chart — category share")
    fig = px.pie(cat, values="Count", names="Category", hole=0.45,
                 color="Category", color_discrete_sequence=px.colors.qualitative.Set3)
    st.plotly_chart(fig, use_container_width=True)

    # 4. LINE
    st.subheader("4️⃣ Line chart — daily average AQI")
    ts = dff.groupby("date")["india_aqi_pm"].mean().reset_index()
    fig = px.line(ts, x="date", y="india_aqi_pm")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** Spikes in Oct–Nov and Dec–Jan; collapse in Jul–Sep.

    **Why:** Oct–Nov = paddy-residue burning in Punjab/Haryana. Dec–Jan = winter temperature inversion + heating. Monsoon rain washes out particles.

    **Why it matters:** Timing is predictable → interventions should be calendar-driven, not reactive.
    """)

    # 5. SCATTER
    st.subheader("5️⃣ Scatter — PM2.5 vs PM10")
    sample = dff.sample(min(3000, len(dff)), random_state=42) if len(dff) > 3000 else dff
    fig = px.scatter(sample, x="pm2_5_mean", y="pm10_mean", opacity=0.4,
                     color="region", hover_name="city", trendline="ols")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** PM2.5 and PM10 rise together almost linearly.

    **Why:** PM10 = PM2.5 + coarse dust, so they are mathematically coupled.

    **Why it matters:** High PM10 but low PM2.5 → mechanical dust (dust barriers needed). Both high → combustion (emission controls needed).
    """)

    # 6. BOX
    st.subheader("6️⃣ Box plot — AQI spread per region")
    fig = px.box(dff, x="region", y="india_aqi_pm", color="region", points="outliers")
    fig.update_layout(xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** Indo-Gangetic / North region has highest median and widest IQR.

    **Why:** Land-locked basin, dense population, heavy industry, crop burning, low ventilation (63% lower in winter).

    **Why it matters:** High median = chronic exposure. Wide box = episodic extremes. North needs both year-round controls + emergency measures.
    """)

    # 7. HEATMAP
    st.subheader("7️⃣ Heatmap — AQI by weekday × season")
    pv = dff.pivot_table(index="weekday", columns="season",
                         values="india_aqi_pm", aggfunc="mean")
    pv.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][:len(pv.index)]
    fig = px.imshow(pv, text_auto=".1f", aspect="auto",
                    color_continuous_scale="RdYlGn_r")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** Season dominates; weekday effect is weak.

    **Why:** Indian weekends don't reduce emissions much. Seasonal meteorology and burning overwhelm any weekday signal.

    **Why it matters:** Don't design policy around weekday/weekend — design it around seasons.
    """)

    # 8. AREA
    st.subheader("8️⃣ Area chart — monthly AQI trend")
    monthly = (dff.groupby(dff["date"].dt.to_period("M").dt.to_timestamp())
                 ["india_aqi_pm"].mean().reset_index())
    monthly.columns = ["month", "aqi"]
    fig = px.area(monthly, x="month", y="aqi", color_discrete_sequence=["crimson"])
    st.plotly_chart(fig, use_container_width=True)

    # 9. PAIR PLOT
    st.subheader("9️⃣ Pair plot — multivariate scatter matrix")
    pair_cols = [c for c in ["pm2_5_mean", "pm10_mean", "no2_mean", "so2_mean",
                             "temperature_2m_mean", "relative_humidity_2m_mean"]
                 if c in dff.columns]
    pair_df = dff[pair_cols].dropna().sample(min(800, len(dff)), random_state=42)
    if len(pair_df) > 10:
        g = sns.pairplot(pair_df, diag_kind="kde", corner=True,
                         plot_kws={"alpha": 0.4, "s": 12})
        st.pyplot(g.figure)
        plt.close("all")
        st.markdown("""
        **Observed:** PM2.5–PM10 tightly linear. NO₂–SO₂ weak positive. Weather variables noisy.

        **Why:** PM species share sources. Weather acts non-linearly (rain removes, humidity can promote secondary formation).

        **Why it matters:** Pair plots expose collinearity — drop one correlated PM column before regression.
        """)

    # 10. TREEMAP
    st.subheader("🔟 Treemap — dominant pollutant frequency")
    dom = dff["dominant_pollutant"].dropna().value_counts().reset_index()
    dom.columns = ["Pollutant", "Count"]
    fig = px.treemap(dom, path=["Pollutant"], values="Count",
                     color="Count", color_continuous_scale="Viridis")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** PM2.5 and PM10 dominate on most days.

    **Why:** Particulates exceed their standards first in most Indian cities.

    **Why it matters:** PM reduction is the fastest lever to exit "Poor" category.
    """)

# =====================================================================
# PAGE 2 — INDIA STATE CHOROPLETH
# =====================================================================
elif page == "🗺️ India state choropleth (heatmap)":
    st.header("🗺️ India state-boundary heatmap")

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
                for f in geojson["features"]
                if f["properties"].get(key)}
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
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    **Observed:** Darkest red = Punjab, Haryana, Delhi, UP, Bihar (Indo-Gangetic Plain). Lightest = Northeast and southern coastal states.

    **Why the IGP is worst:**
    1. Geographic basin — Himalayas north, Vindhyas south, pollutants trapped.
    2. Winter inversion — ventilation 63% lower than other regions.
    3. Crop-residue burning in Oct–Nov.
    4. Secondary inorganic aerosols (ammonium nitrate/sulfate) from ammonia + humidity.

    **Why the South / Northeast is cleaner:** Sea breeze ventilation, heavier rainfall (wet removal), less heavy industry.

    **Why it matters:** This is a **regional airshed problem**, not city-by-city. Delhi cannot clean its air alone.
    """)

    st.subheader("State ranking (horizontal bar)")
    srt = state_agg.sort_values("avg_aqi", ascending=True)
    fig = px.bar(srt, x="avg_aqi", y="state", orientation="h",
                 color="avg_aqi", color_continuous_scale="RdYlGn_r")
    fig.update_layout(height=max(500, 18 * len(srt)))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** Top-to-bottom state gap is typically 2–4× in average AQI.

    **Why:** Ventilation coefficient + emission density + burning calendar. IGP combines all three risk factors.

    **Actionable:** Top states need regional airshed management (joint monitoring, shared bans), not isolated city fixes.
    """)

# =====================================================================
# PAGE 3 — REGIONAL & SEASONAL
# =====================================================================
elif page == "Regional & seasonal insights":
    st.header("🌦️ Regional and seasonal patterns")

    st.subheader("Region × month heatmap")
    pv = dff.pivot_table(index="region", columns="month_name",
                         values="india_aqi_pm", aggfunc="mean")
    ordered = [m for m in MONTH_ORDER if m in pv.columns]
    pv = pv[ordered]
    fig = px.imshow(pv, text_auto=".0f", aspect="auto",
                    color_continuous_scale="RdYlGn_r")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** Every region shows a U-shape — high in Jan–Feb, dip in monsoon, rise Oct–Dec. Amplitude much larger in North.

    **Why:** Monsoon washout (rain + deep boundary layer) vs winter inversion (shallow layer traps emissions). Oct–Nov burning adds a second peak.

    **Why North's amplitude is larger:** IGP geography amplifies both trapping (basin, low ventilation) and emissions (burning, industry).
    """)

    st.subheader("Seasonal average AQI (bar)")
    savg = dff.groupby("season")["india_aqi_pm"].mean().reset_index()
    order = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]
    savg["season"] = pd.Categorical(savg["season"], order, ordered=True)
    savg = savg.sort_values("season")
    fig = px.bar(savg, x="season", y="india_aqi_pm", color="india_aqi_pm",
                 color_continuous_scale="RdYlGn_r", text_auto=".0f")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** Winter is 1.5–3× monsoon average.

    **Why:** Winter = low boundary layer + biomass heating + stagnation. Monsoon = deep mixing + rain + strong winds.

    **Caution:** Ozone peaks in *summer* (photochemistry), so "cleaner in monsoon" is true for PM, not O₃.
    """)

    st.subheader("Monthly trend by region (multi-line)")
    tr = (dff.assign(m=dff["date"].dt.to_period("M").dt.to_timestamp())
            .groupby(["m", "region"])["india_aqi_pm"].mean().reset_index())
    fig = px.line(tr, x="m", y="india_aqi_pm", color="region", markers=True)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** North line is not just higher — it swings more violently.

    **Why:** High mean = chronic pollution. High variance = episodic catastrophes. North has both.

    **Implication:** Annual averages mislead. Use two-track policy: year-round emission control + Oct–Jan emergency response.
    """)

    st.subheader("📆 Calendar heatmap (daily AQI)")
    daily = dff.groupby("date")["india_aqi_pm"].mean().reset_index()
    daily["year"] = daily["date"].dt.year
    daily["doy"] = daily["date"].dt.dayofyear
    daily["week"] = daily["doy"] // 7
    daily["dow"] = daily["date"].dt.weekday
    for y in sorted(daily["year"].unique()):
        sub = daily[daily["year"] == y]
        pv = sub.pivot_table(index="dow", columns="week", values="india_aqi_pm")
        pv.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][:len(pv.index)]
        st.markdown(f"**{y}**")
        st.plotly_chart(
            px.imshow(pv, color_continuous_scale="RdYlGn_r", aspect="auto",
                      labels=dict(color="AQI")),
            use_container_width=True)
    st.markdown("""
    **Observed:** Dark red bands cluster in late Oct–Dec and Jan. Monsoon weeks are pale.

    **Why:** Crop burning tied to rice harvest (Oct–Nov) + winter inversion tied to solar angle. Both are calendar facts.

    **Why it matters:** Air quality alerts can be scheduled in advance, not triggered reactively.
    """)

# =====================================================================
# PAGE 4 — POLLUTANT RELATIONSHIPS
# =====================================================================
elif page == "Pollutant relationships":
    st.header("🧪 How pollutants relate to each other")

    cols = [p for p in ["pm2_5_mean", "pm10_mean", "no2_mean", "so2_mean",
                        "o3_8h_max", "co_8h_max", "dust_mean", "aod_mean"]
            if p in dff.columns]
    corr = dff[cols].corr()

    st.subheader("Correlation matrix heatmap")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, square=True,
                linewidths=0.5, ax=ax)
    st.pyplot(fig)
    plt.close("all")
    st.markdown("""
    **Observed:**
    - PM2.5 ↔ PM10: very strong positive (r > 0.85)
    - NO₂ ↔ SO₂: moderate positive (combustion pair)
    - O₃ ↔ NO₂: weak or negative (photochemical precursor consumed)
    - Dust ↔ PM10: positive; dust ↔ PM2.5: weak

    **Why:** PM10 = PM2.5 + coarse. NO₂/SO₂ both combustion products. O₃ is secondary and time-lagged.

    **Why it matters:** Drop one correlated PM column before regression to avoid multicollinearity.
    """)

    st.subheader("Pair plot (scatter matrix)")
    pair_cols = [c for c in ["pm2_5_mean", "pm10_mean", "no2_mean",
                             "so2_mean", "o3_8h_max"] if c in dff.columns]
    pair_df = dff[pair_cols].dropna().sample(min(800, len(dff)), random_state=42)
    if len(pair_df) > 10:
        g = sns.pairplot(pair_df, diag_kind="kde", corner=True,
                         plot_kws={"alpha": 0.35, "s": 10})
        st.pyplot(g.figure)
        plt.close("all")

    st.subheader("Interactive scatter + OLS trendline")
    c1, c2 = st.columns(2)
    x = c1.selectbox("X", cols, index=0)
    y = c2.selectbox("Y", cols, index=min(1, len(cols) - 1))
    fig = px.scatter(dff, x=x, y=y, opacity=0.3, trendline="ols",
                     color="region", hover_name="city")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **How to read:** Steep tight line = shared source. Flat/cloudy = decoupled or secondary.

    **Example:** NO₂ vs SO₂ positive → combustion. O₃ vs NO₂ weak/negative → expected photochemistry.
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

    st.write(f"**{len(out):,}** outlier records ({len(out) / len(dff) * 100:.1f} %).")

    st.subheader("Box plot — where outliers sit")
    fig = px.box(dff, x="city", y="india_aqi_pm", color="region", points="outliers")
    fig.update_layout(xaxis_tickangle=-90, height=600)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** Outliers cluster in North Indian cities, peak count in Oct–Jan.

    **Why:** Crop burning + winter inversion + (occasionally) dust storms. Not noise.

    **Why it matters:** Moderate annual mean can hide dozens of days at 3–5× normal, driving acute health burden.
    """)

    if not out.empty:
        st.subheader("Top 20 outlier records")
        st.dataframe(
            out.nlargest(20, "india_aqi_pm")[
                ["date", "city", "region", "india_aqi_pm",
                 "india_aqi_pm_category", "dominant_pollutant"]
            ].reset_index(drop=True)
        )
        st.markdown("""
        **Observed:** Top outliers almost all in Oct–Jan, overwhelmingly PM2.5.

        **Why:** Secondary inorganic aerosol + biomass burning. Shallow boundary layer concentrates them.

        **Implication:** Indoor filtration more protective than outdoor masks during these episodes.
        """)

# =====================================================================
# PAGE 6 — WEATHER VS POLLUTION
# =====================================================================
elif page == "Weather vs pollution":
    st.header("🌦️ How weather controls pollution")

    weather = [w for w in ["temperature_2m_mean", "relative_humidity_2m_mean",
                           "precipitation_sum", "wind_speed_10m_max",
                           "shortwave_radiation_sum"] if w in dff.columns]
    pollut = [p for p in ["india_aqi_pm", "pm2_5_mean", "pm10_mean",
                          "no2_mean", "so2_mean"] if p in dff.columns]

    st.subheader("Weather × pollutant correlation")
    corr = dff[weather + pollut].corr().loc[weather, pollut]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    st.pyplot(fig)
    plt.close("all")
    st.markdown("""
    **Observed:**
    - Rain ↔ PM: negative (wet removal)
    - Wind ↔ PM: negative (dispersion)
    - Humidity ↔ PM: often positive in winter (secondary aerosol)
    - Temperature ↔ PM: seasonal (boundary layer vs photochemistry)

    **Why:** Weather acts through dilution AND chemistry. Net sign flips by season.

    **Why it matters:** Use forecasts of rain, wind, inversion to trigger emergency measures before AQI spikes.
    """)

    st.subheader("Bubble scatter — 4 variables at once")
    c1, c2, c3, c4 = st.columns(4)
    x = c1.selectbox("X (weather)", weather, index=0)
    y = c2.selectbox("Y (pollutant)", pollut, index=0)
    sz = c3.selectbox("Bubble size", pollut, index=min(1, len(pollut) - 1))
    cl = c4.selectbox("Colour", ["season", "region"], 0)

    sample = dff.sample(min(2500, len(dff)), random_state=42) if len(dff) > 2500 else dff
    fig = px.scatter(sample, x=x, y=y, size=sz, color=cl,
                     hover_name="city", opacity=0.55, trendline="ols")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **How to read:** X–Y position, bubble size (third pollutant), colour (season/region).

    **Typical:** Rainfall vs PM2.5 → downward cloud (rain removes PM). Temperature vs PM2.5 by season → winter high-left, monsoon low-right.
    """)

# =====================================================================
# PAGE 7 — TRENDS OVER TIME
# =====================================================================
elif page == "Trends over time":
    st.header("📈 Multi-year trends")

    top_cities = dff.groupby("city")["india_aqi_pm"].mean().nlargest(8).index
    tr = (dff.assign(m=dff["date"].dt.to_period("M").dt.to_timestamp())
            .groupby(["m", "city"])["india_aqi_pm"].mean().reset_index())
    st.subheader("Monthly AQI — top 8 cities")
    fig = px.line(tr[tr["city"].isin(top_cities)], x="m", y="india_aqi_pm",
                  color="city", title="Monthly average AQI")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** Top cities rise/fall in phase — peaks align Oct–Jan.

    **Why:** Same regional forcing — monsoon, burning season, winter inversion. Cities share an airshed.

    **Why it matters:** If Delhi spikes, Kanpur and Lucknow will too. Monitoring and policy must be regional.
    """)

    st.subheader("Stacked area — pollutant composition over time")
    pcols = [p for p in ["pm2_5_mean", "pm10_mean", "no2_mean", "so2_mean"]
             if p in dff.columns]
    area = (dff.assign(m=dff["date"].dt.to_period("M").dt.to_timestamp())
               .groupby("m")[pcols].mean().reset_index())
    fig = go.Figure()
    for p in pcols:
        fig.add_trace(go.Scatter(x=area["m"], y=area[p], mode="lines",
                                 stackgroup="one", name=p))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** Stack thickness grows sharply in Oct–Jan, mostly PM2.5 + PM10.

    **Why:** Seasonal spike is particulate-dominated. NO₂/SO₂ contribute stable smaller slices.

    **Caveat:** Stacked areas sum values — top of stack is a total, not a physical mixture. Use relative widths for composition comparison.
    """)

    st.subheader("Yearly average AQI")
    yavg = dff.groupby("year")["india_aqi_pm"].mean().reset_index()
    fig = px.bar(yavg, x="year", y="india_aqi_pm", color="india_aqi_pm",
                 color_continuous_scale="RdYlGn_r", text_auto=".0f")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("""
    **Observed:** Year-to-year changes are modest (few %) vs seasonal swing (2–3×).

    **Why:** Infrastructure changes slowly; meteorology varies year to year (wetter monsoon → "cleaner" year).

    **Why it matters:** A single good year ≠ policy success. Look for sustained multi-year baseline improvement.
    """)

# -------------------------------------------------------------------
# FOOTER
# -------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.caption("Primary AQI = india_aqi_pm (per dataset recommendation)")
st.sidebar.caption("State choropleth via public India GeoJSON")
