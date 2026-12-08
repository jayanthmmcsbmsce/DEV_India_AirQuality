import calendar
import difflib
import json
import os
import re
import urllib.request

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# ============================================================
# INDIA AIR QUALITY DASHBOARD
# ============================================================

st.set_page_config(
    page_title="India Air Quality Analysis",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 India Air Quality Analysis Dashboard")
st.caption(
    "Interactive analysis of city, state and regional pollution patterns, "
    "pollutant distributions, AQI trends and prediction."
)

PLOT_CONFIG = {
    "displayModeBar": True,
    "scrollZoom": True,
    "displaylogo": False,
    "responsive": True
}

POLLUTANTS = [
    "pm2_5_mean", "pm10_mean", "no2_mean", "so2_mean",
    "o3_8h_max", "co_8h_max", "dust_mean"
]

POLLUTANT_LABELS = {
    "pm2_5_mean": "PM2.5",
    "pm10_mean": "PM10",
    "no2_mean": "NO2",
    "so2_mean": "SO2",
    "o3_8h_max": "Ozone (O3)",
    "co_8h_max": "Carbon monoxide (CO)",
    "dust_mean": "Dust"
}

MAP_METRICS = {"India AQI": "india_aqi"}
MAP_METRICS.update({POLLUTANT_LABELS[p]: p for p in POLLUTANTS})

CATEGORY_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
CATEGORY_COLORS = {
    "Good": "#2a9d8f",
    "Satisfactory": "#8ab17d",
    "Moderate": "#e9c46a",
    "Poor": "#f4a261",
    "Very Poor": "#e76f51",
    "Severe": "#9b2226",
    "Unknown": "#adb5bd"
}

GEOJSON_URL = (
    "https://gist.githubusercontent.com/jbrobst/56c13bbbf9d97d187fea01ca62ea5112/"
    "raw/e388c4cae20aa53cb5090210a42ebb9b765c0a36/india_states.geojson"
)

# -------------------- HELPERS --------------------


def show_plot(fig, height=480):
    fig.update_layout(
        height=height,
        autosize=True,
        margin=dict(l=35, r=25, t=65, b=45),
        hovermode="closest"
    )
    st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)


def objective(title):
    st.divider()
    st.header(title)


def aq_category(value):
    if pd.isna(value):
        return "Unknown"
    if value <= 50:
        return "Good"
    if value <= 100:
        return "Satisfactory"
    if value <= 200:
        return "Moderate"
    if value <= 300:
        return "Poor"
    if value <= 400:
        return "Very Poor"
    return "Severe"


def fmt_value(value):
    return f"{value:.0f}" if abs(value) >= 20 else f"{value:.1f}"


# -------------------- INDIA MAP SUPPORT --------------------


@st.cache_data(show_spinner=False)
def load_india_geojson():
    """Load India state boundaries (local file first, then online)."""
    local_path = "india_states.geojson"
    try:
        if os.path.exists(local_path):
            with open(local_path, "r", encoding="utf-8") as file:
                return json.load(file)
        with urllib.request.urlopen(GEOJSON_URL, timeout=20) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        return None


INDIA_GEO = load_india_geojson()


def _norm(name):
    return re.sub(r"[^a-z]", "", str(name).lower().replace("&", "and"))


STATE_ALIASES = {
    "orissa": "odisha",
    "nctofdelhi": "delhi",
    "telengana": "telangana",
    "arunachalpradesh": "arunanchalpradesh",
    "andamanandnicobarislands": "andamanandnicobarisland",
    "dadraandnagarhaveli": "dadaraandnagarhaveli",
    "dadraandnagarhavelianddamananddiu": "dadaraandnagarhaveli",
    "damananddiu": "damananddiu",
    "pondicherry": "puducherry",
    "uttaranchal": "uttarakhand",
}

GEO_NAMES = []
if INDIA_GEO:
    GEO_NAMES = [
        feature.get("properties", {}).get("ST_NM")
        for feature in INDIA_GEO.get("features", [])
        if feature.get("properties", {}).get("ST_NM")
    ]
GEO_KEYS = {_norm(name): name for name in GEO_NAMES}


def match_state(name):
    """Match a dataset state name to the boundary file's state name."""
    if not GEO_NAMES:
        return None
    key = _norm(name)
    key = STATE_ALIASES.get(key, key)
    if key in GEO_KEYS:
        return GEO_KEYS[key]
    close = difflib.get_close_matches(key, list(GEO_KEYS), n=1, cutoff=0.85)
    return GEO_KEYS[close[0]] if close else None


def base_india_fig(height=700):
    """Blank India map with state outlines."""
    fig = go.Figure()
    if INDIA_GEO and GEO_NAMES:
        fig.add_trace(go.Choropleth(
            geojson=INDIA_GEO, featureidkey="properties.ST_NM",
            locations=GEO_NAMES, z=[0] * len(GEO_NAMES),
            colorscale=[[0, "#eef0f2"], [1, "#eef0f2"]], showscale=False,
            marker_line_color="#adb5bd", marker_line_width=0.6,
            hoverinfo="skip", showlegend=False
        ))
        fig.update_geos(fitbounds="locations", visible=False)
    else:
        fig.update_geos(
            lonaxis_range=[67, 99], lataxis_range=[6, 38],
            showcountries=True, showland=True, landcolor="#eef0f2",
            countrycolor="#adb5bd"
        )
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=60, b=0),
        geo=dict(bgcolor="rgba(0,0,0,0)")
    )
    return fig


def india_choropleth(shape_df, label_df, colorbar_title, title,
                     scale="YlOrRd", height=720):
    """India map where states are filled by value and labelled with text.

    shape_df: geo_name, value, hover
    label_df: latitude, longitude, value, label
    """
    fig = base_india_fig(height)
    plotted = shape_df.dropna(subset=["geo_name"])
    labels = label_df.dropna(subset=["latitude", "longitude"])

    if not plotted.empty:
        fig.add_trace(go.Choropleth(
            geojson=INDIA_GEO, featureidkey="properties.ST_NM",
            locations=plotted["geo_name"], z=plotted["value"],
            colorscale=scale,
            colorbar=dict(title=colorbar_title, thickness=14, len=0.65),
            marker_line_color="white", marker_line_width=0.8,
            text=plotted["hover"], hovertemplate="%{text}<extra></extra>",
            showlegend=False
        ))
    elif not labels.empty:
        # Fallback when state boundaries cannot be loaded
        fig.add_trace(go.Scattergeo(
            lon=labels["longitude"], lat=labels["latitude"], mode="markers",
            marker=dict(size=20, color=labels["value"], colorscale=scale,
                        colorbar=dict(title=colorbar_title, thickness=14, len=0.65)),
            text=labels["label"], hovertemplate="%{text}<extra></extra>",
            showlegend=False
        ))

    if not labels.empty:
        low, high = labels["value"].min(), labels["value"].max()
        span = (high - low) or 1
        text_colors = np.where((labels["value"] - low) / span > 0.7, "white", "#1b1b1b")
        fig.add_trace(go.Scattergeo(
            lon=labels["longitude"], lat=labels["latitude"],
            text=labels["label"], mode="text",
            textfont=dict(size=9, color=list(text_colors)),
            hoverinfo="skip", showlegend=False
        ))
    fig.update_layout(title=title)
    return fig


def city_map_continuous(frame, title, height=700):
    """Bubble map of cities coloured by average AQI."""
    fig = base_india_fig(height)
    data = frame.dropna(subset=["latitude", "longitude", "average_aqi"])
    low, high = data["average_aqi"].min(), data["average_aqi"].max()
    span = (high - low) or 1
    sizes = 8 + 14 * (data["average_aqi"] - low) / span
    hover = [
        f"<b>{c}</b><br>State: {s}<br>Average AQI: {a:.1f}"
        for c, s, a in zip(data["city"], data["state"], data["average_aqi"])
    ]
    fig.add_trace(go.Scattergeo(
        lon=data["longitude"], lat=data["latitude"], mode="markers",
        text=hover, hovertemplate="%{text}<extra></extra>",
        marker=dict(
            size=sizes, color=data["average_aqi"], colorscale="YlOrRd",
            colorbar=dict(title="Average AQI", thickness=14, len=0.65),
            line=dict(width=0.6, color="#333"), opacity=0.9
        ),
        showlegend=False
    ))
    fig.update_layout(title=title)
    return fig


def city_map_categorical(frame, cat_col, title, color_map=None,
                         size_map=None, height=700):
    """City map with one legend entry per category (clusters, AQI class...)."""
    fig = base_india_fig(height)
    data = frame.dropna(subset=["latitude", "longitude"])
    palette = px.colors.qualitative.Bold
    for index, (name, group) in enumerate(data.groupby(cat_col)):
        color = (color_map or {}).get(name, palette[index % len(palette)])
        size = (size_map or {}).get(name, 10)
        hover = [
            f"<b>{c}</b><br>State: {s}<br>Average AQI: {a:.1f}<br>{name}"
            for c, s, a in zip(group["city"], group["state"], group["average_aqi"])
        ]
        fig.add_trace(go.Scattergeo(
            lon=group["longitude"], lat=group["latitude"], mode="markers",
            name=str(name), text=hover, hovertemplate="%{text}<extra></extra>",
            marker=dict(size=size, color=color, opacity=0.9,
                        line=dict(width=0.6, color="#333"))
        ))
    fig.update_layout(
        title=title,
        legend=dict(orientation="h", yanchor="bottom", y=0.0, xanchor="left", x=0.0)
    )
    return fig


# -------------------- DATA LOADING --------------------

DATA_FILE = "air_quality_india.csv"


@st.cache_data(show_spinner="Loading dataset...")
def load_data(path):
    return pd.read_csv(path)


try:
    df = load_data(DATA_FILE)
except FileNotFoundError:
    st.error(f"Dataset not found. Place {DATA_FILE} in the same folder as this script.")
    st.stop()
except Exception as error:
    st.error(f"Could not read the CSV file: {error}")
    st.stop()

required_columns = [
    "date", "city", "state", "region", "latitude", "longitude",
    "india_aqi", "dominant_pollutant"
] + POLLUTANTS

missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    st.error(f"Required dataset columns are missing: {missing_columns}")
    st.stop()

df = df.copy()
df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
for column in ["latitude", "longitude", "india_aqi"] + POLLUTANTS:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df["city"] = df["city"].astype("string").str.strip()
df["state"] = df["state"].astype("string").str.strip()
df["region"] = df["region"].astype("string").str.strip()
df["dominant_pollutant"] = df["dominant_pollutant"].astype("string").str.strip()

df = df.dropna(subset=["date", "city", "state", "region", "india_aqi"]).copy()
df = df[df["city"].ne("") & df["state"].ne("") & df["region"].ne("")].copy()

if df.empty:
    st.error("No valid records remain after cleaning the required columns.")
    st.stop()

# Global filters
st.sidebar.header("Explore the data")
all_states = sorted(df["state"].dropna().unique().tolist())
selected_states = st.sidebar.multiselect(
    "States", all_states, default=all_states
)
date_min = df["date"].min().date()
date_max = df["date"].max().date()
date_range = st.sidebar.date_input(
    "Date range", value=(date_min, date_max),
    min_value=date_min, max_value=date_max
)

filtered = df[df["state"].isin(selected_states)].copy()
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
    filtered = filtered[
        filtered["date"].dt.date.between(start_date, end_date)
    ].copy()

if filtered.empty:
    st.warning("No records match the selected state and date filters.")
    st.stop()

# -------------------- DATASET DESCRIPTION & EXPLORATION --------------------

st.header("About the Dataset")
st.write(
    "This dashboard analyses daily air-quality observations recorded for cities "
    "across India. Each record links a city, its state and geographical region "
    "with the India AQI, the dominant pollutant and the measured concentration "
    "of seven pollutants. Use the sidebar filters to focus on specific states "
    "or a date range; every chart below updates accordingly."
)

a, b, c, d = st.columns(4)
a.metric("Observations", f"{len(filtered):,}")
b.metric("Cities", f"{filtered['city'].nunique():,}")
c.metric("States", f"{filtered['state'].nunique():,}")
d.metric("Average AQI", f"{filtered['india_aqi'].mean():.1f}")
st.caption(
    f"Date coverage: {filtered['date'].min().date()} to {filtered['date'].max().date()} "
    f"| Regions: {filtered['region'].nunique()}"
)

st.subheader("Explore the Data")
explore_tabs = st.tabs([
    "Data preview", "Summary statistics", "Missing values", "Column guide"
])

with explore_tabs[0]:
    search_city = st.text_input("Search a city", "")
    preview = filtered
    if search_city.strip():
        preview = filtered[
            filtered["city"].str.contains(search_city.strip(), case=False, na=False)
        ]
    st.write(f"Showing {min(len(preview), 500):,} of {len(preview):,} matching records")
    st.dataframe(preview.head(500), use_container_width=True)

with explore_tabs[1]:
    st.dataframe(
        filtered[["india_aqi"] + POLLUTANTS].describe().T.round(2),
        use_container_width=True
    )

with explore_tabs[2]:
    st.dataframe(
        filtered.isna().sum().rename("Missing values").to_frame(),
        use_container_width=True
    )

with explore_tabs[3]:
    column_guide = pd.DataFrame({
        "Column": [
            "date", "city", "state", "region", "latitude", "longitude",
            "india_aqi", "dominant_pollutant", "pm2_5_mean", "pm10_mean",
            "no2_mean", "so2_mean", "o3_8h_max", "co_8h_max", "dust_mean"
        ],
        "Description": [
            "Date of the observation",
            "City where the air quality was recorded",
            "State the city belongs to",
            "Geographical region of India",
            "Latitude of the monitoring location",
            "Longitude of the monitoring location",
            "India Air Quality Index (higher means worse air)",
            "Pollutant that contributed most to the AQI",
            "Mean PM2.5 concentration",
            "Mean PM10 concentration",
            "Mean nitrogen dioxide concentration",
            "Mean sulphur dioxide concentration",
            "Maximum 8-hour ozone concentration",
            "Maximum 8-hour carbon monoxide concentration",
            "Mean dust concentration"
        ]
    })
    st.dataframe(column_guide, use_container_width=True, hide_index=True)

# Common aggregations
city_aqi = filtered.groupby("city", as_index=False).agg(
    average_aqi=("india_aqi", "mean"),
    latitude=("latitude", "mean"),
    longitude=("longitude", "mean"),
    state=("state", "first"),
    region=("region", "first"),
    observations=("india_aqi", "size")
)
state_aqi = filtered.groupby("state", as_index=False).agg(
    average_aqi=("india_aqi", "mean"),
    latitude=("latitude", "mean"),
    longitude=("longitude", "mean"),
    cities=("city", "nunique"),
    observations=("india_aqi", "size")
).sort_values("average_aqi", ascending=False)
region_aqi = filtered.groupby("region", as_index=False).agg(
    average_aqi=("india_aqi", "mean"),
    latitude=("latitude", "mean"),
    longitude=("longitude", "mean"),
    cities=("city", "nunique"),
    observations=("india_aqi", "size")
).sort_values("average_aqi", ascending=False)

if INDIA_GEO is None:
    st.warning(
        "India state boundaries could not be downloaded, so maps fall back to "
        "simple point markers. Save the boundary file as india_states.geojson "
        "next to this script (see the URL in GEOJSON_URL) to enable filled state maps."
    )

# ============================================================
# INDIA STATE HEATMAP MAP
# ============================================================

st.divider()
st.header("India Air Quality Heatmap by State")

metric_label = st.selectbox("Measure shown on the map", list(MAP_METRICS))
metric_col = MAP_METRICS[metric_label]

state_map = filtered.groupby("state", as_index=False).agg(
    value=(metric_col, "mean"),
    latitude=("latitude", "mean"),
    longitude=("longitude", "mean"),
    cities=("city", "nunique"),
    observations=(metric_col, "count")
).dropna(subset=["value"])
state_map["geo_name"] = state_map["state"].map(match_state)
state_map["hover"] = [
    f"<b>{s}</b><br>{metric_label}: {v:.1f}<br>Cities: {n}<br>Observations: {o:,}"
    for s, v, n, o in zip(
        state_map["state"], state_map["value"],
        state_map["cities"], state_map["observations"]
    )
]
state_map["label"] = [
    f"{s}<br><b>{fmt_value(v)}</b>"
    for s, v in zip(state_map["state"], state_map["value"])
]

if GEO_NAMES:
    unmatched = state_map.loc[state_map["geo_name"].isna(), "state"].tolist()
    if unmatched:
        st.caption(
            "No boundary available for: " + ", ".join(map(str, unmatched))
            + " (shown as labels only)."
        )

fig = india_choropleth(
    state_map, state_map, f"Average {metric_label}",
    f"Average {metric_label} across Indian States"
)
st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)

# ============================================================
# EASY OBJECTIVES
# ============================================================

objective("Objective E1: Which cities have the highest and lowest air pollution levels?")
rank_tab1, rank_tab2, rank_tab3 = st.tabs([
    "Highest AQI cities", "Lowest AQI cities", "City map"
])
with rank_tab1:
    highest = city_aqi.nlargest(10, "average_aqi").sort_values("average_aqi")
    fig = px.bar(
        highest, x="average_aqi", y="city", orientation="h",
        color="average_aqi", color_continuous_scale="Reds",
        hover_data=["state", "observations"],
        labels={"average_aqi": "Average India AQI", "city": "City"},
        title="10 Cities with the Highest Average AQI"
    )
    show_plot(fig, 430)
with rank_tab2:
    lowest = city_aqi.nsmallest(10, "average_aqi").sort_values("average_aqi", ascending=False)
    fig = px.bar(
        lowest, x="average_aqi", y="city", orientation="h",
        color="average_aqi", color_continuous_scale="Greens",
        hover_data=["state", "observations"],
        labels={"average_aqi": "Average India AQI", "city": "City"},
        title="10 Cities with the Lowest Average AQI"
    )
    show_plot(fig, 430)
with rank_tab3:
    st.plotly_chart(
        city_map_continuous(city_aqi, "Average AQI of Cities across India"),
        use_container_width=True, config=PLOT_CONFIG
    )

objective("Objective E2: What are the most commonly observed pollutants in urban areas?")
dominant_counts = filtered["dominant_pollutant"].dropna().value_counts().reset_index()
dominant_counts.columns = ["pollutant", "observations"]
p1, p2 = st.columns(2)
with p1:
    fig = px.pie(
        dominant_counts, names="pollutant", values="observations",
        hole=0.35, title="Share of Dominant Pollutants",
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    show_plot(fig, 430)
with p2:
    fig = px.bar(
        dominant_counts.sort_values("observations"),
        x="observations", y="pollutant", orientation="h",
        title="Dominant Pollutant Frequency",
        labels={"observations": "Number of observations", "pollutant": "Pollutant"}
    )
    show_plot(fig, 430)

objective("Objective E3: Are there noticeable differences in air quality between different states?")
state_order = state_aqi.sort_values("average_aqi", ascending=False)
fig = px.bar(
    state_order, x="state", y="average_aqi", color="average_aqi",
    color_continuous_scale="OrRd", hover_data=["cities", "observations"],
    title="Average AQI Across Indian States",
    labels={"state": "State", "average_aqi": "Average India AQI"}
)
fig.update_xaxes(tickangle=-55)
show_plot(fig, 570)

state_month = (
    filtered.assign(month=filtered["date"].dt.month)
    .pivot_table(index="state", columns="month", values="india_aqi", aggfunc="mean")
)
state_month = state_month.reindex(state_order["state"].tolist())
state_month.index = state_month.index.astype(str)
state_month.columns = [calendar.month_abbr[m] for m in state_month.columns]
fig = px.imshow(
    state_month, aspect="auto", color_continuous_scale="YlOrRd",
    labels={"x": "Month", "y": "State", "color": "Average AQI"},
    title="Average AQI by State and Month"
)
show_plot(fig, max(450, 24 * len(state_month) + 150))

# ============================================================
# MEDIUM OBJECTIVES
# ============================================================

objective("Objective M1: Can we identify similar pollution patterns among different cities?")
city_features = filtered.groupby("city")[["india_aqi"] + POLLUTANTS].mean().dropna()
if len(city_features) >= 2:
    cluster_count = st.slider(
        "Number of city clusters (K)", min_value=2,
        max_value=min(8, len(city_features)), value=min(4, len(city_features))
    )
    scaler = StandardScaler()
    scaled = scaler.fit_transform(city_features)
    kmeans = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    city_features = city_features.copy()
    city_features["cluster"] = kmeans.fit_predict(scaled).astype(str)
    cluster_data = city_features.reset_index()
    cluster_data["cluster"] = "Cluster " + cluster_data["cluster"]
    cluster_data = cluster_data.merge(
        city_aqi[["city", "state", "latitude", "longitude"]], on="city", how="left"
    )
    cluster_data["average_aqi"] = cluster_data["india_aqi"]

    cluster_tab1, cluster_tab2 = st.tabs(["Cluster scatter", "Cluster map"])
    with cluster_tab1:
        fig = px.scatter(
            cluster_data, x="pm2_5_mean", y="pm10_mean",
            color="cluster", symbol="cluster", size="india_aqi",
            hover_name="city", hover_data=["india_aqi", "no2_mean", "so2_mean"],
            title="K-Means City Clusters: PM2.5 vs PM10",
            labels={"pm2_5_mean": "Average PM2.5", "pm10_mean": "Average PM10"}
        )
        show_plot(fig, 520)
    with cluster_tab2:
        st.plotly_chart(
            city_map_categorical(
                cluster_data, "cluster", "City Pollution Clusters across India"
            ),
            use_container_width=True, config=PLOT_CONFIG
        )

    st.subheader("Cities in each cluster")
    for cluster_name, group in cluster_data.groupby("cluster"):
        with st.expander(f"{cluster_name} — {len(group)} cities"):
            st.write(", ".join(group["city"].astype(str).tolist()))
            st.write(f"Mean AQI: {group['india_aqi'].mean():.1f}")
else:
    st.warning("At least two cities with complete pollutant data are needed for clustering.")

objective("Objective M2: How do pollution levels compare between different geographical regions?")
fig = px.bar(
    region_aqi.sort_values("average_aqi"),
    x="average_aqi", y="region", orientation="h",
    color="average_aqi", color_continuous_scale="Purples",
    hover_data=["cities", "observations"],
    title="Average AQI by Geographical Region",
    labels={"average_aqi": "Average India AQI", "region": "Region"}
)
show_plot(fig)

region_tab1, region_tab2 = st.tabs(["Regional map", "Seasonal pattern by region"])
with region_tab1:
    state_region = filtered.groupby("state", as_index=False).agg(
        region=("region", lambda x: x.mode().iloc[0])
    ).merge(region_aqi[["region", "average_aqi", "cities"]], on="region", how="left")
    state_region["geo_name"] = state_region["state"].map(match_state)
    region_shape = pd.DataFrame({
        "geo_name": state_region["geo_name"],
        "value": state_region["average_aqi"],
        "hover": [
            f"<b>{s}</b><br>Region: {r}<br>Regional average AQI: {a:.1f}"
            for s, r, a in zip(
                state_region["state"], state_region["region"],
                state_region["average_aqi"]
            )
        ]
    })
    region_labels = pd.DataFrame({
        "latitude": region_aqi["latitude"],
        "longitude": region_aqi["longitude"],
        "value": region_aqi["average_aqi"],
        "label": [
            f"<b>{r}</b><br>AQI {a:.0f}"
            for r, a in zip(region_aqi["region"], region_aqi["average_aqi"])
        ]
    })
    fig = india_choropleth(
        region_shape, region_labels, "Regional average AQI",
        "Average AQI by Geographical Region", scale="Purples"
    )
    st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
with region_tab2:
    region_month = (
        filtered.assign(month=filtered["date"].dt.month)
        .groupby(["region", "month"], as_index=False)["india_aqi"].mean()
    )
    fig = px.line(
        region_month, x="month", y="india_aqi", color="region", markers=True,
        title="Average AQI by Month for Each Region",
        labels={"month": "Month", "india_aqi": "Average AQI", "region": "Region"}
    )
    fig.update_xaxes(
        tickmode="array", tickvals=list(range(1, 13)),
        ticktext=[calendar.month_abbr[m] for m in range(1, 13)]
    )
    show_plot(fig, 500)

objective("Objective M3: Which pollutants show the greatest variation across monitoring stations?")
pollutant_stats = filtered[POLLUTANTS].agg(["mean", "std", "min", "median", "max"]).T
pollutant_stats.index = [POLLUTANT_LABELS[x] for x in pollutant_stats.index]
pollutant_stats.index.name = "Pollutant"
pollutant_stats["cv"] = pollutant_stats["std"] / pollutant_stats["mean"]
v1, v2 = st.columns(2)
with v1:
    fig = px.bar(
        pollutant_stats.reset_index(), x="Pollutant", y="std",
        color="std", color_continuous_scale="Teal",
        title="Pollutant Variation (Standard Deviation)",
        labels={"std": "Standard deviation"}
    )
    show_plot(fig, 460)
with v2:
    fig = px.bar(
        pollutant_stats.reset_index(), x="Pollutant", y="cv",
        color="cv", color_continuous_scale="Sunset",
        title="Relative Variation (Standard Deviation ÷ Mean)",
        labels={"cv": "Coefficient of variation"}
    )
    show_plot(fig, 460)

parallel = filtered.groupby("city")[["india_aqi"] + POLLUTANTS].mean().dropna()
parallel.columns = ["India AQI"] + [POLLUTANT_LABELS[x] for x in POLLUTANTS]
if not parallel.empty:
    fig = px.parallel_coordinates(
        parallel.reset_index(drop=True),
        dimensions=list(parallel.columns),
        color="India AQI", color_continuous_scale="YlOrRd",
        title="City Pollutant Profiles (drag along any axis to filter cities)"
    )
    fig.update_layout(margin=dict(l=60, r=60, t=90, b=40))
    st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG)
st.dataframe(pollutant_stats.round(2), use_container_width=True)

objective("Objective M4: Can cities be grouped according to their AQI levels?")
city_categories = city_aqi.copy()
city_categories["AQI category"] = city_categories["average_aqi"].apply(aq_category)
category_counts = (
    city_categories["AQI category"].value_counts()
    .reindex(CATEGORY_ORDER, fill_value=0).reset_index()
)
category_counts.columns = ["AQI category", "cities"]
q1, q2 = st.columns(2)
with q1:
    fig = px.pie(
        category_counts, names="AQI category", values="cities",
        hole=0.35, title="Share of Cities in Each AQI Category",
        color="AQI category", color_discrete_map=CATEGORY_COLORS,
        category_orders={"AQI category": CATEGORY_ORDER}
    )
    show_plot(fig, 430)
with q2:
    fig = px.bar(
        category_counts, x="AQI category", y="cities",
        color="AQI category", color_discrete_map=CATEGORY_COLORS,
        category_orders={"AQI category": CATEGORY_ORDER},
        title="Number of Cities by AQI Category"
    )
    show_plot(fig, 430)
st.plotly_chart(
    city_map_categorical(
        city_categories, "AQI category", "Cities by AQI Category across India",
        color_map=CATEGORY_COLORS
    ),
    use_container_width=True, config=PLOT_CONFIG
)
st.dataframe(
    city_categories.sort_values("average_aqi", ascending=False),
    use_container_width=True
)

objective("Objective M5: What patterns become visible when pollutant concentrations are represented using heatmaps?")
top_n = st.slider("Number of high-AQI cities in heatmap", 5, 30, 15)
top_cities = city_aqi.nlargest(top_n, "average_aqi")["city"]
heat_data = filtered[filtered["city"].isin(top_cities)].groupby("city")[POLLUTANTS].mean()
heat_norm = (heat_data - heat_data.min()) / (heat_data.max() - heat_data.min()).replace(0, np.nan)
heat_norm = heat_norm.fillna(0)
heat_norm.columns = [POLLUTANT_LABELS[x] for x in heat_norm.columns]
fig = px.imshow(
    heat_norm, aspect="auto", color_continuous_scale="YlOrRd",
    labels={"x": "Pollutant", "y": "City", "color": "Relative level"},
    title=f"Normalized Pollutant Heatmap — {top_n} Highest-AQI Cities"
)
show_plot(fig, max(550, 25 * len(heat_norm) + 180))

# ============================================================
# HARD OBJECTIVES
# ============================================================

objective("Objective H1: Can statistical outlier detection identify cities with unusually high pollution readings?")
city_means = filtered.groupby("city")["india_aqi"].mean()
if len(city_means) > 1 and city_means.std(ddof=1) > 0:
    z_scores = (city_means - city_means.mean()) / city_means.std(ddof=1)
    outliers = z_scores[z_scores > 2].sort_values(ascending=False)
    outlier_table = outliers.rename("Z-score").to_frame()
    st.metric("Unusually high-AQI cities detected", len(outliers))
    if outlier_table.empty:
        st.info("No city exceeded the Z-score threshold of +2.")
    else:
        st.dataframe(outlier_table, use_container_width=True)
    outlier_frame = city_means.rename("average_aqi").reset_index()
    outlier_frame["status"] = np.where(
        outlier_frame["city"].isin(outliers.index), "Potential outlier", "Other cities"
    )
    h1_tab1, h1_tab2 = st.tabs(["Outlier scatter", "Outlier map"])
    with h1_tab1:
        fig = px.scatter(
            outlier_frame, x="city", y="average_aqi", color="status",
            hover_data=["average_aqi"],
            title="City AQI Outlier Detection",
            labels={"city": "City", "average_aqi": "Average AQI"}
        )
        fig.update_xaxes(tickangle=-60)
        show_plot(fig, 540)
    with h1_tab2:
        outlier_map = outlier_frame.merge(
            city_aqi[["city", "state", "latitude", "longitude"]], on="city", how="left"
        )
        st.plotly_chart(
            city_map_categorical(
                outlier_map, "status", "Locations of High-AQI Outlier Cities",
                color_map={"Potential outlier": "#d62728", "Other cities": "#adb5bd"},
                size_map={"Potential outlier": 15, "Other cities": 8}
            ),
            use_container_width=True, config=PLOT_CONFIG
        )
else:
    st.warning("Not enough variation in city AQI values for Z-score analysis.")

objective("Objective H2: To what extent do PM2.5, PM10 and NO2 influence changes in AQI?")
corr_cols = ["pm2_5_mean", "pm10_mean", "no2_mean", "india_aqi"]
corr = filtered[corr_cols].corr(numeric_only=True)
corr_values = corr["india_aqi"].drop("india_aqi").sort_values()
fig = px.bar(
    x=corr_values.values, y=[POLLUTANT_LABELS[x] for x in corr_values.index],
    orientation="h", color=corr_values.values,
    color_continuous_scale="RdBu_r", range_color=[-1, 1],
    text=[f"{v:.2f}" for v in corr_values.values],
    title="Correlation of PM2.5, PM10 and NO2 with AQI",
    labels={"x": "Pearson correlation", "y": "Pollutant"}
)
show_plot(fig, 400)
selected_pollutant = st.selectbox(
    "Explore pollutant against AQI",
    ["pm2_5_mean", "pm10_mean", "no2_mean"],
    format_func=lambda x: POLLUTANT_LABELS[x]
)
scatter = filtered[[selected_pollutant, "india_aqi"]].dropna()
fig = px.scatter(
    scatter, x=selected_pollutant, y="india_aqi",
    opacity=0.35, trendline="ols",
    title=f"{POLLUTANT_LABELS[selected_pollutant]} vs India AQI",
    labels={selected_pollutant: POLLUTANT_LABELS[selected_pollutant],
            "india_aqi": "India AQI"}
)
show_plot(fig)
with st.expander("View correlation matrix"):
    st.dataframe(corr.round(3), use_container_width=True)

objective("Objective H3: How does air quality change over time, and are there any noticeable long-term pollution trends?")
time_data = filtered.copy()
time_data["year"] = time_data["date"].dt.year
time_data["month"] = time_data["date"].dt.month
yearly = time_data.groupby("year", as_index=False)["india_aqi"].mean()
monthly = time_data.groupby("month", as_index=False)["india_aqi"].mean()
daily = time_data.groupby("date", as_index=False)["india_aqi"].mean()
t1, t2 = st.columns(2)
with t1:
    fig = px.line(
        yearly, x="year", y="india_aqi", markers=True,
        title="Yearly Average AQI Trend",
        labels={"year": "Year", "india_aqi": "Average AQI"}
    )
    show_plot(fig, 400)
with t2:
    fig = px.line(
        monthly, x="month", y="india_aqi", markers=True,
        title="Average AQI by Month (Seasonal Pattern)",
        labels={"month": "Month", "india_aqi": "Average AQI"}
    )
    fig.update_xaxes(tickmode="array", tickvals=list(range(1, 13)))
    show_plot(fig, 400)
fig = px.line(
    daily, x="date", y="india_aqi",
    title="Daily Average AQI Over Time",
    labels={"date": "Date", "india_aqi": "Average AQI"}
)
show_plot(fig, 430)

objective("Objective H4: Are there any unusual combinations of pollutants that indicate extremely poor air quality?")
high_data = filtered[filtered["india_aqi"] >= 200].copy()
if high_data.empty:
    st.info("No observations with AQI ≥ 200 were found in the selected data.")
else:
    high_data["dominant_pollutant"] = high_data["dominant_pollutant"].fillna("Unknown")
    high_summary = high_data.groupby("dominant_pollutant").agg(
        observations=("india_aqi", "size"),
        mean_aqi=("india_aqi", "mean"),
        mean_pm25=("pm2_5_mean", "mean"),
        mean_pm10=("pm10_mean", "mean"),
        mean_no2=("no2_mean", "mean")
    ).reset_index().sort_values("observations", ascending=False)
    h4a, h4b = st.columns(2)
    with h4a:
        fig = px.pie(
            high_summary, names="dominant_pollutant", values="observations",
            hole=0.35, title="Dominant Pollutants in High-AQI Records"
        )
        show_plot(fig, 420)
    with h4b:
        fig = px.bar(
            high_summary, x="dominant_pollutant", y="mean_aqi",
            color="mean_aqi", color_continuous_scale="Reds",
            title="Average AQI by Dominant Pollutant"
        )
        show_plot(fig, 420)
    combo_cols = ["pm2_5_mean", "pm10_mean", "no2_mean", "so2_mean", "o3_8h_max"]
    combo_corr = high_data[combo_cols].corr(numeric_only=True)
    combo_corr.index = [POLLUTANT_LABELS[x] for x in combo_corr.index]
    combo_corr.columns = [POLLUTANT_LABELS[x] for x in combo_corr.columns]
    fig = px.imshow(
        combo_corr, text_auto=".2f", zmin=-1, zmax=1,
        color_continuous_scale="RdBu_r",
        title="Pollutant Correlation Heatmap for High-AQI Observations"
    )
    show_plot(fig, 500)
    st.dataframe(high_summary.round(2), use_container_width=True)

objective("Objective H5: How accurately can future AQI levels be predicted using historical air quality measurements?")
model_df = filtered.sort_values(["city", "date"]).copy()
lag_columns = POLLUTANTS + ["india_aqi"]
feature_names = []
for column in lag_columns:
    lag_name = column + "_previous_observation"
    model_df[lag_name] = model_df.groupby("city")[column].shift(1)
    feature_names.append(lag_name)

model_data = model_df.dropna(subset=feature_names + ["india_aqi"]).copy()
unique_dates = np.sort(model_data["date"].unique())

if len(unique_dates) < 2 or len(model_data) < 10:
    st.warning(
        "Not enough historical observations for a reliable chronological "
        "training and testing split. More dated records are required."
    )
else:
    split_index = int(len(unique_dates) * 0.8)
    split_index = min(max(split_index, 1), len(unique_dates) - 1)
    split_date = unique_dates[split_index]
    train = model_data[model_data["date"] < split_date]
    test = model_data[model_data["date"] >= split_date]
    if train.empty or test.empty:
        st.warning("Training or testing partition is empty.")
    else:
        X_train = train[feature_names]
        y_train = train["india_aqi"]
        X_test = test[feature_names]
        y_test = test["india_aqi"]
        model = RandomForestRegressor(
            n_estimators=200, random_state=42,
            min_samples_leaf=2, n_jobs=-1
        )
        with st.spinner("Training Random Forest model..."):
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions) if len(y_test) > 1 else np.nan
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"{mae:.2f}")
        m2.metric("RMSE", f"{rmse:.2f}")
        m3.metric("R² score", f"{r2:.3f}" if pd.notna(r2) else "N/A")
        st.write(f"**Training records:** {len(train):,}")
        st.write(f"**Testing records:** {len(test):,}")
        st.write(f"**Test period starts:** {pd.Timestamp(split_date).date()}")
        actual_pred = pd.DataFrame({
            "Actual AQI": y_test.to_numpy(),
            "Predicted AQI": predictions
        })
        fig = px.scatter(
            actual_pred, x="Actual AQI", y="Predicted AQI",
            opacity=0.4, title="Actual vs Predicted AQI"
        )
        low = min(actual_pred.min())
        high = max(actual_pred.max())
        fig.add_trace(go.Scatter(
            x=[low, high], y=[low, high], mode="lines",
            name="Perfect prediction", line=dict(dash="dash")
        ))
        show_plot(fig, 500)
        importance = pd.DataFrame({
            "Feature": feature_names,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False)
        importance["Feature"] = importance["Feature"].str.replace(
            "_previous_observation", "", regex=False
        ).map(lambda x: POLLUTANT_LABELS.get(x, "India AQI (previous)"))
        fig = px.bar(
            importance, x="Importance", y="Feature",
            orientation="h", title="Random Forest Feature Importance"
        )
        show_plot(fig, 430)
        st.caption(
            "Important limitation: this predicts the next available AQI record "
            "per city, not necessarily exactly the next calendar day."
        )

st.divider()
st.caption(
    "India Air Quality Analysis Dashboard | Results depend on the dataset, "
    "selected filters, measurement units and date coverage."
)
