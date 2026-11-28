"""
=====================================================================
 INDIA AIR QUALITY DASHBOARD — SINGLE FILE STREAMLIT APP
=====================================================================
 Run:
   pip install streamlit pandas numpy plotly matplotlib seaborn \
               scikit-learn statsmodels
   streamlit run app.py
=====================================================================
"""

# ---------- AUTO-INSTALL FALLBACK (optional) ----------
import subprocess, sys, importlib

REQUIRED = ["streamlit","pandas","numpy","plotly","matplotlib",
            "seaborn","sklearn","statsmodels"]

def _ensure(pkg_name, import_name=None):
    import_name = import_name or pkg_name
    try:
        importlib.import_module(import_name)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg_name])

for p in REQUIRED:
    _ensure(p)

# ---------- IMPORTS ----------
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="India Air Quality Dashboard",
                   page_icon="🇮🇳", layout="wide")
st.title("🇮🇳 India Air Quality Dashboard")
st.caption("Interactive exploration of air quality across Indian cities · Plotly + Seaborn + Scikit-learn")

# ---------- SIDEBAR: UPLOAD ----------
st.sidebar.header("📂 Data")
uploaded = st.sidebar.file_uploader("Upload air_quality_india.csv", type=["csv"])

@st.cache_data(show_spinner=False)
def load_and_prepare(raw_bytes):
    import io
    df = pd.read_csv(io.BytesIO(raw_bytes))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "latitude", "longitude"])
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["weekday"] = df["date"].dt.weekday
    def _season(m):
        if m in (12,1,2): return "Winter"
        if m in (3,4,5):  return "Summer"
        if m in (6,7,8,9):return "Monsoon"
        return "Post-Monsoon"
    df["season"] = df["month"].apply(_season)
    df = df.dropna(subset=["india_aqi_pm"])
    return df

if uploaded is None:
    st.info("👈 Upload `air_quality_india.csv` in the sidebar to begin.")
    st.markdown(
        """
        ### What this app contains
        - **Overview KPIs** · distribution · category share
        - **E1** City ranking (horizontal bar)
        - **E2** Dominant pollutants (donut + treemap + sunburst)
        - **M1** Regional heatmap (India bubble map + pivot heatmap)
        - **M2** Seasonal / monthly (line + **calendar heatmaps**)
        - **M3** City similarity (K-Means + clustered heatmap)
        - **M4** Pollutant correlation matrix
        - **H1** Outlier detection (IQR/Z-score + box + bubble map)
        - **H2** Weather vs pollution (bubble scatter + correlation)
        - **H3** Long-term trends (multi-line + stacked area)
        - **H4** Forecasting (Holt-Winters + regression)
        - **🌍 Full India Bubble Map**
        """
    )
    st.stop()

df = load_and_prepare(uploaded.getvalue())
st.sidebar.success(f"✅ {len(df):,} rows · {df['city'].nunique()} cities · {df['year'].nunique()} years")

# ---------- SIDEBAR: FILTERS ----------
st.sidebar.header("🎛️ Filters")
all_years = sorted(df["year"].unique())
default_years = [y for y in (2023,2024,2025) if y in all_years] or all_years
sel_years   = st.sidebar.multiselect("Year", all_years, default=default_years)

all_cities  = sorted(df["city"].unique())
sel_cities  = st.sidebar.multiselect("City", all_cities, default=all_cities)

all_regions = sorted(df["region"].dropna().unique())
sel_regions = st.sidebar.multiselect("Region", all_regions, default=all_regions)

dff = df[(df["year"].isin(sel_years)) &
         (df["city"].isin(sel_cities)) &
         (df["region"].isin(sel_regions))].copy()

if dff.empty:
    st.warning("No data with current filters.")
    st.stop()

# ---------- NAV ----------
st.sidebar.header("🧭 Navigate")
PAGES = [
    "Overview / KPIs",
    "E1 · City AQI ranking",
    "E2 · Dominant pollutants",
    "M1 · Regional heatmap",
    "M2 · Seasonal / monthly",
    "M3 · City similarity clusters",
    "M4 · Pollutant correlations",
    "H1 · Outlier detection",
    "H2 · Weather vs pollution",
    "H3 · Long-term trends",
    "H4 · AQI forecasting",
    "🌍 Full India bubble map",
]
page = st.sidebar.radio("Objective", PAGES)

# ---------- HELPERS ----------
AQI_BINS = [0,50,100,200,300,400,1000]
AQI_COLORS = ["#00e400","#ffff00","#ff7e00","#ff0000","#8f3f97","#7e0023"]
MONTH_ORDER = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

def india_geo(fig, scale=5):
    fig.update_geos(center=dict(lat=22, lon=80),
                    projection_scale=scale,
                    showcountries=True, countrycolor="gray",
                    showcoastlines=True, landcolor="lightgray",
                    oceancolor="lightblue", showocean=True)
    return fig

# =====================================================================
# OVERVIEW
# =====================================================================
if page == "Overview / KPIs":
    st.header("📊 Overview & Key Performance Indicators")

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Avg AQI (PM)", f"{dff['india_aqi_pm'].mean():.0f}")
    c2.metric("Max AQI",      f"{dff['india_aqi_pm'].max():.0f}")
    c3.metric("Cities",       dff["city"].nunique())
    c4.metric("Days covered", dff["date"].nunique())

    col1,col2 = st.columns(2)
    with col1:
        st.subheader("AQI distribution")
        fig = px.histogram(dff, x="india_aqi_pm", nbins=60,
                           color_discrete_sequence=["steelblue"])
        fig.add_vline(x=dff["india_aqi_pm"].mean(),
                      line_dash="dash", line_color="red",
                      annotation_text="Mean")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("AQI category share")
        cat = dff["india_aqi_pm_category"].value_counts().reset_index()
        cat.columns = ["Category","Count"]
        fig = px.pie(cat, values="Count", names="Category", hole=0.45,
                     color="Category",
                     color_discrete_sequence=px.colors.qualitative.Set3)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Daily AQI over time (all filtered cities)")
    ts = dff.groupby("date")["india_aqi_pm"].mean().reset_index()
    fig = px.area(ts, x="date", y="india_aqi_pm", color_discrete_sequence=["crimson"])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("AQI by weekday & season")
    pv = dff.pivot_table(index="weekday", columns="season",
                         values="india_aqi_pm", aggfunc="mean")
    pv.index = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    fig = px.imshow(pv, text_auto=".1f", aspect="auto",
                    color_continuous_scale="RdYlGn_r")
    st.plotly_chart(fig, use_container_width=True)

# =====================================================================
# EASY 1 — CITY RANKING
# =====================================================================
elif page == "E1 · City AQI ranking":
    st.header("🏙️ Which cities are consistently most / least polluted?")
    city_avg = (dff.groupby("city")["india_aqi_pm"].mean()
                  .sort_values(ascending=False).reset_index())
    top_n = st.slider("Show top N cities", 5, min(50, len(city_avg)), 20)
    fig = px.bar(city_avg.head(top_n), x="india_aqi_pm", y="city",
                 orientation="h", color="india_aqi_pm",
                 color_continuous_scale="RdYlGn_r",
                 labels={"india_aqi_pm":"Avg AQI","city":""})
    fig.update_layout(yaxis=dict(autorange="reversed"), height=700)
    st.plotly_chart(fig, use_container_width=True)

    c1,c2 = st.columns(2)
    c1.subheader("✅ Cleanest 10")
    c1.dataframe(city_avg.tail(10).iloc[::-1].reset_index(drop=True))
    c2.subheader("⚠️ Polluted 10")
    c2.dataframe(city_avg.head(10).reset_index(drop=True))

# =====================================================================
# EASY 2 — DOMINANT POLLUTANTS
# =====================================================================
elif page == "E2 · Dominant pollutants":
    st.header("🧪 Which pollutants cause bad air most often?")
    dom = dff["dominant_pollutant"].dropna().value_counts().reset_index()
    dom.columns = ["Pollutant","Count"]
    dom["Share %"] = (dom["Count"]/dom["Count"].sum()*100).round(1)

    c1,c2 = st.columns(2)
    c1.plotly_chart(
        px.pie(dom, values="Count", names="Pollutant", hole=0.5,
               title="Donut chart"), use_container_width=True)
    c2.plotly_chart(
        px.treemap(dom, path=["Pollutant"], values="Count",
                   color="Count", color_continuous_scale="Viridis",
                   title="Treemap"), use_container_width=True)

    st.subheader("Region → pollutant (sunburst)")
    sun = dff.groupby(["region","dominant_pollutant"]).size().reset_index(name="count")
    st.plotly_chart(px.sunburst(sun, path=["region","dominant_pollutant"],
                                values="count"), use_container_width=True)

    st.subheader("Frequency table")
    st.dataframe(dom.reset_index(drop=True))

# =====================================================================
# MEDIUM 1 — REGIONAL HEATMAP
# =====================================================================
elif page == "M1 · Regional heatmap":
    st.header("🗺️ How does pollution vary across Indian regions?")
    reg = (dff.groupby("region")["india_aqi_pm"].mean()
             .reset_index().sort_values("india_aqi_pm", ascending=False))

    c1,c2 = st.columns([1,2])
    with c1:
        fig = px.bar(reg, x="region", y="india_aqi_pm", color="india_aqi_pm",
                     color_continuous_scale="RdYlGn_r")
        fig.update_layout(xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        city_avg = (dff.groupby(["city","region","latitude","longitude"])
                      ["india_aqi_pm"].mean().reset_index())
        fig = px.scatter_geo(city_avg, lat="latitude", lon="longitude",
                             size="india_aqi_pm", color="india_aqi_pm",
                             hover_name="city", size_max=30,
                             color_continuous_scale="RdYlGn_r",
                             scope="asia",
                             title="India bubble heatmap (size=AQI, colour=AQI)")
        india_geo(fig)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Region × Season average AQI")
    pv = dff.pivot_table(index="region", columns="season",
                         values="india_aqi_pm", aggfunc="mean")
    st.plotly_chart(px.imshow(pv, text_auto=".1f", aspect="auto",
                              color_continuous_scale="RdYlGn_r"),
                    use_container_width=True)

# =====================================================================
# MEDIUM 2 — SEASONAL / MONTHLY
# =====================================================================
elif page == "M2 · Seasonal / monthly":
    st.header("📅 Monthly, seasonal and calendar patterns")

    mavg = dff.groupby("month_name")["india_aqi_pm"].mean().reset_index()
    mavg["month_name"] = pd.Categorical(mavg["month_name"], MONTH_ORDER, ordered=True)
    mavg = mavg.sort_values("month_name")
    st.plotly_chart(
        px.line(mavg, x="month_name", y="india_aqi_pm", markers=True,
                title="Monthly average AQI"),
        use_container_width=True)

    savg = dff.groupby("season")["india_aqi_pm"].mean().reset_index()
    st.plotly_chart(
        px.bar(savg, x="season", y="india_aqi_pm", color="india_aqi_pm",
               color_continuous_scale="RdYlGn_r", title="Seasonal average AQI"),
        use_container_width=True)

    st.subheader("📆 Calendar heatmap (daily avg AQI, per year)")
    daily = dff.groupby("date")["india_aqi_pm"].mean().reset_index()
    daily["year"] = daily["date"].dt.year
    daily["doy"]  = daily["date"].dt.dayofyear
    daily["dow"]  = daily["date"].dt.weekday
    daily["week"] = daily["doy"] // 7
    for y in sorted(daily["year"].unique()):
        sub = daily[daily["year"]==y]
        pv = sub.pivot_table(index="dow", columns="week",
                             values="india_aqi_pm")
        pv.index = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][:len(pv.index)]
        st.markdown(f"**{y}**")
        st.plotly_chart(
            px.imshow(pv, color_continuous_scale="RdYlGn_r",
                      aspect="auto", labels=dict(color="AQI")),
            use_container_width=True)

    st.subheader("Trend by region (monthly)")
    tr = (dff.assign(m=dff["date"].dt.to_period("M").dt.to_timestamp())
            .groupby(["m","region"])["india_aqi_pm"].mean().reset_index())
    st.plotly_chart(
        px.line(tr, x="m", y="india_aqi_pm", color="region", markers=True),
        use_container_width=True)

# =====================================================================
# MEDIUM 3 — CITY SIMILARITY
# =====================================================================
elif page == "M3 · City similarity clusters":
    st.header("🔗 Do geographically similar cities share pollutant profiles?")

    pollutants = [p for p in ["pm2_5_mean","pm10_mean","no2_mean",
                              "so2_mean","o3_8h_max","co_8h_max"]
                  if p in dff.columns]
    prof = dff.groupby(["city","region"])[pollutants].mean().reset_index().dropna()

    if len(prof) < 4:
        st.warning("Not enough cities for clustering.")
        st.stop()

    scaler = StandardScaler()
    X = scaler.fit_transform(prof[pollutants])
    k = st.slider("Clusters", 2, min(8, len(prof)-1), 4)
    prof["cluster"] = KMeans(n_clusters=k, random_state=42,
                             n_init=10).fit_predict(X).astype(str)

    c1,c2 = st.columns(2)
    c1.plotly_chart(
        px.scatter(prof, x="pm2_5_mean", y="pm10_mean",
                   color="cluster", hover_name="city", symbol="region",
                   title="PM2.5 vs PM10 by cluster"),
        use_container_width=True)
    with c2:
        mat = prof.set_index("city")[pollutants]
        fig, ax = plt.subplots(figsize=(7, max(4, len(mat)*0.25)))
        sns.heatmap(scaler.fit_transform(mat),
                    yticklabels=mat.index, xticklabels=pollutants,
                    cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Standardized pollutant profiles")
        st.pyplot(fig)

    st.subheader("Cluster → region composition")
    comp = prof.groupby(["cluster","region"]).size().reset_index(name="count")
    st.plotly_chart(
        px.bar(comp, x="cluster", y="count", color="region", barmode="stack"),
        use_container_width=True)

# =====================================================================
# MEDIUM 4 — POLLUTANT CORRELATIONS
# =====================================================================
elif page == "M4 · Pollutant correlations":
    st.header("🧮 How are pollutants correlated with each other?")

    cols = [p for p in ["pm2_5_mean","pm10_mean","no2_mean","so2_mean",
                        "o3_8h_max","co_8h_max","dust_mean","aod_mean"]
            if p in dff.columns]
    corr = dff[cols].corr()

    fig, ax = plt.subplots(figsize=(9,7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, square=True,
                linewidths=0.5, ax=ax)
    st.pyplot(fig)

    st.subheader("Interactive heatmap")
    st.plotly_chart(
        px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                  zmin=-1, zmax=1, aspect="auto"),
        use_container_width=True)

    st.subheader("Pairwise scatter explorer")
    c1,c2 = st.columns(2)
    x = c1.selectbox("X", cols, index=0)
    y = c2.selectbox("Y", cols, index=1)
    fig = px.scatter(dff, x=x, y=y, opacity=0.3, trendline="ols",
                     color="region", hover_name="city")
    st.plotly_chart(fig, use_container_width=True)

# =====================================================================
# HARD 1 — OUTLIER DETECTION
# =====================================================================
elif page == "H1 · Outlier detection":
    st.header("🚨 Unusually high pollution days (outliers)")

    method = st.radio("Method", ["IQR (per city)", "Z-score (per city)"],
                      horizontal=True)
    thr = st.slider("Threshold multiplier", 1.0, 4.0, 1.5, 0.1)

    flagged = []
    for _, g in dff.groupby("city"):
        a = g["india_aqi_pm"]
        if method.startswith("IQR"):
            q1, q3 = a.quantile(0.25), a.quantile(0.75)
            cut = q3 + thr*(q3-q1)
        else:
            cut = a.mean() + thr*a.std()
        flagged.append(g[a > cut])
    out = pd.concat(flagged) if flagged else pd.DataFrame()

    st.write(f"**{len(out):,}** outlier records "
             f"({len(out)/len(dff)*100:.1f}% of filtered data).")

    st.subheader("Box plot by city (outliers highlighted)")
    fig = px.box(dff, x="city", y="india_aqi_pm",
                 color="region", points="outliers")
    fig.update_layout(xaxis_tickangle=-90, height=600)
    st.plotly_chart(fig, use_container_width=True)

    if not out.empty:
        agg = (out.groupby(["city","latitude","longitude"])
                  .agg(n=("india_aqi_pm","size"),
                       max_aqi=("india_aqi_pm","max"),
                       region=("region","first"))
                  .reset_index())
        fig = px.scatter_geo(agg, lat="latitude", lon="longitude",
                             size="n", color="max_aqi", hover_name="city",
                             color_continuous_scale="Reds",
                             scope="asia",
                             title="Outlier bubble map (size=#outliers, colour=max AQI)")
        india_geo(fig)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Top 20 outlier records")
        st.dataframe(out.nlargest(20, "india_aqi_pm")[
            ["date","city","region","india_aqi_pm",
             "india_aqi_pm_category","dominant_pollutant"]
        ].reset_index(drop=True))

# =====================================================================
# HARD 2 — WEATHER VS POLLUTION
# =====================================================================
elif page == "H2 · Weather vs pollution":
    st.header("🌦️ How do weather conditions relate to pollution?")

    weather = [w for w in ["temperature_2m_mean","relative_humidity_2m_mean",
                           "precipitation_sum","wind_speed_10m_max",
                           "shortwave_radiation_sum",
                           "et0_fao_evapotranspiration"]
               if w in dff.columns]
    pollut  = [p for p in ["india_aqi_pm","pm2_5_mean","pm10_mean",
                           "no2_mean","so2_mean"] if p in dff.columns]

    corr = dff[weather + pollut].corr().loc[weather, pollut]
    fig, ax = plt.subplots(figsize=(10,5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax)
    ax.set_title("Weather × Pollutant correlation")
    st.pyplot(fig)

    st.subheader("Bubble scatter explorer")
    c1,c2,c3,c4 = st.columns(4)
    x = c1.selectbox("X (weather)",  weather, index=0)
    y = c2.selectbox("Y (pollutant)",pollut,  index=0)
    sz= c3.selectbox("Bubble size", pollut,  index=min(1,len(pollut)-1))
    cl= c4.selectbox("Colour", ["season","region","india_aqi_pm_category"], 0)

    sample = dff.sample(min(3000, len(dff)), random_state=42) if len(dff)>3000 else dff
    st.plotly_chart(
        px.scatter(sample, x=x, y=y, size=sz, color=cl,
                   hover_name="city", opacity=0.6, trendline="ols",
                   title=f"{y} vs {x}"),
        use_container_width=True)

# =====================================================================
# HARD 3 — LONG-TERM TRENDS
# =====================================================================
elif page == "H3 · Long-term trends":
    st.header("📈 Multi-year pollution trends & recurring seasons")

    top_cities = dff.groupby("city")["india_aqi_pm"].mean().nlargest(8).index
    tr = (dff.assign(m=dff["date"].dt.to_period("M").dt.to_timestamp())
            .groupby(["m","city"])["india_aqi_pm"].mean().reset_index())
    st.plotly_chart(
        px.line(tr[tr["city"].isin(top_cities)],
                x="m", y="india_aqi_pm", color="city",
                title="Monthly AQI — top 8 polluted cities"),
        use_container_width=True)

    st.subheader("Stacked area — monthly pollutant concentration")
    pcols = [p for p in ["pm2_5_mean","pm10_mean","no2_mean","so2_mean"]
             if p in dff.columns]
    area = (dff.assign(m=dff["date"].dt.to_period("M").dt.to_timestamp())
               .groupby("m")[pcols].mean().reset_index())
    fig = go.Figure()
    for p in pcols:
        fig.add_trace(go.Scatter(x=area["m"], y=area[p], mode="lines",
                                 stackgroup="one", name=p))
    fig.update_layout(title="Stacked pollutant contribution over time")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Yearly average AQI")
    yavg = dff.groupby("year")["india_aqi_pm"].mean().reset_index()
    st.plotly_chart(
        px.bar(yavg, x="year", y="india_aqi_pm", color="india_aqi_pm",
               color_continuous_scale="RdYlGn_r"),
        use_container_width=True)

# =====================================================================
# HARD 4 — FORECASTING
# =====================================================================
elif page == "H4 · AQI forecasting":
    st.header("🔮 Predict upcoming AQI")

    city = st.selectbox("City", sorted(dff["city"].unique()))
    horizon = st.slider("Forecast horizon (days)", 7, 90, 30)

    sub = (dff[dff["city"]==city]
             .groupby("date")["india_aqi_pm"].mean().sort_index())
    if len(sub) < 40:
        st.warning("Not enough history for this city.")
        st.stop()

    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        model = ExponentialSmoothing(
            sub, trend="add", seasonal="add", seasonal_periods=7,
            initialization_method="estimated").fit()
        fc = model.forecast(horizon)
        sd = np.std(model.resid)
        upper, lower = fc + 1.96*sd, fc - 1.96*sd

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sub.index, y=sub.values,
                                 name="Actual", line=dict(color="blue")))
        fig.add_trace(go.Scatter(x=fc.index, y=fc.values,
                                 name="Forecast",
                                 line=dict(color="orange", dash="dash")))
        fig.add_trace(go.Scatter(x=fc.index, y=upper.values,
                                 line=dict(width=0), showlegend=False,
                                 name="Upper 95%"))
        fig.add_trace(go.Scatter(x=fc.index, y=lower.values,
                                 line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(255,165,0,0.2)",
                                 showlegend=False, name="Lower 95%"))
        fig.update_layout(title=f"{city} — Actual vs Forecast ({horizon} days)",
                          xaxis_title="Date", yaxis_title="AQI (PM)")
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Forecast failed: {e}")

    st.subheader("Sanity check — regression on weather")
    feats = [f for f in ["temperature_2m_mean","relative_humidity_2m_mean",
                         "wind_speed_10m_max","precipitation_sum"]
             if f in dff.columns]
    mdl = dff[dff["city"]==city][feats + ["india_aqi_pm"]].dropna()
    if len(mdl) > 50:
        Xtr, Xte, ytr, yte = train_test_split(
            mdl[feats], mdl["india_aqi_pm"], test_size=0.2, random_state=42)
        lr = LinearRegression().fit(Xtr, ytr)
        pred = lr.predict(Xte)
        st.write(f"R² = **{r2_score(yte, pred):.3f}** · "
                 f"MAE = **{mean_absolute_error(yte, pred):.1f}**")
        fig = px.scatter(x=yte, y=pred,
                         labels={"x":"Actual AQI","y":"Predicted AQI"},
                         title="Actual vs Predicted (weather regression)")
        mn, mx = float(yte.min()), float(yte.max())
        fig.add_shape(type="line", x0=mn, y0=mn, x1=mx, y1=mx,
                      line=dict(color="red", dash="dash"))
        st.plotly_chart(fig, use_container_width=True)

# =====================================================================
# FULL INDIA BUBBLE MAP
# =====================================================================
elif page == "🌍 Full India bubble map":
    st.header("🌍 India — all cities at a glance")
    agg = (dff.groupby(["city","latitude","longitude"])
              .agg(avg_aqi=("india_aqi_pm","mean"),
                   max_aqi=("india_aqi_pm","max"),
                   region=("region","first"),
                   category=("india_aqi_pm_category",
                             lambda s: s.mode().iat[0] if not s.mode().empty else "Unknown"))
              .reset_index())

    color_col = st.selectbox("Colour by", ["category","region","avg_aqi"])
    fig = px.scatter_geo(agg, lat="latitude", lon="longitude",
                         size="avg_aqi", color=color_col, size_max=35,
                         hover_name="city",
                         hover_data=["avg_aqi","max_aqi"],
                         scope="asia",
                         title="Bubble size = average AQI")
    india_geo(fig)
    st.plotly_chart(fig, use_container_width=True)

# ---------- FOOTER ----------
st.sidebar.markdown("---")
st.sidebar.caption("Data source: air_quality_india.csv")
st.sidebar.caption("Built with Streamlit · Plotly · Seaborn · Scikit-learn")