
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium

from folium.plugins import HeatMap
from streamlit_folium import st_folium

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="India Air Quality Dashboard",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 India Air Quality Analysis Dashboard")
st.caption("Exploring geographical distribution, pollution patterns and AQI trends across India")

PLOT_CONFIG = {
    "displayModeBar": True,
    "scrollZoom": True,
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToAdd": ["resetScale2d"]
}

POLLUTANTS = [
    "pm2_5_mean",
    "pm10_mean",
    "no2_mean",
    "so2_mean",
    "o3_8h_max",
    "co_8h_max",
    "dust_mean"
]


def show_plot(fig, height=500):
    fig.update_layout(
        autosize=True,
        height=height,
        margin=dict(l=40, r=30, t=65, b=50),
        hovermode="closest"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config=PLOT_CONFIG
    )


# ---------------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------------

st.sidebar.header("Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload air_quality_india.csv",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_csv("air_quality_india.csv")

except FileNotFoundError:
    st.error(
        "Dataset not found. Keep air_quality_india.csv "
        "in the same folder as app.py or upload it using the sidebar."
    )
    st.stop()

required_columns = [
    "date", "city", "state", "region",
    "latitude", "longitude", "india_aqi",
    "dominant_pollutant"
] + POLLUTANTS

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(f"Required dataset columns are missing: {missing_columns}")
    st.stop()

df["date"] = pd.to_datetime(
    df["date"],
    dayfirst=True,
    errors="coerce"
)

df = df.dropna(
    subset=["date", "city", "state", "india_aqi"]
).copy()

if df.empty:
    st.error("No valid records are available in the dataset.")
    st.stop()


# ---------------------------------------------------------
# INDIA GEOGRAPHICAL POLLUTION HEATMAP
# ---------------------------------------------------------

st.header("India Geographical Pollution Heatmap")

st.write(
    "**Objective:** Visualize the geographical distribution of air "
    "pollution across India using the actual latitude, longitude, "
    "state, city and India AQI columns from the dataset."
)

st.write(
    "The heatmap identifies geographical pollution hotspots. "
    "Click a city marker to view its AQI and pollution information."
)

map_data = df.dropna(
    subset=["latitude", "longitude", "india_aqi"]
).copy()

map_city_data = (
    map_data.groupby(
        ["city", "state", "region", "latitude", "longitude"],
        as_index=False
    )
    .agg(
        india_aqi=("india_aqi", "mean"),
        observations=("india_aqi", "size"),
        dominant_pollutant=("dominant_pollutant", "first"),
        pm2_5_mean=("pm2_5_mean", "mean"),
        pm10_mean=("pm10_mean", "mean"),
        no2_mean=("no2_mean", "mean")
    )
)

if not map_city_data.empty:

    india_map = folium.Map(
        location=[22.5, 79.0],
        zoom_start=5,
        tiles="OpenStreetMap",
        control_scale=True
    )

    heat_data = [
        [
            row["latitude"],
            row["longitude"],
            float(row["india_aqi"])
        ]
        for _, row in map_city_data.iterrows()
    ]

    HeatMap(
        heat_data,
        radius=28,
        blur=22,
        min_opacity=0.35,
        max_zoom=10,
        gradient={
            0.2: "blue",
            0.4: "cyan",
            0.6: "lime",
            0.8: "yellow",
            1.0: "red"
        }
    ).add_to(india_map)

    marker_group = folium.FeatureGroup(
        name="City AQI Details",
        show=True
    )

    for _, row in map_city_data.iterrows():

        popup_html = f"""
        <div style="width:230px">
            <h4>{row['city']}</h4>
            <b>State:</b> {row['state']}<br>
            <b>Region:</b> {row['region']}<br>
            <b>Average India AQI:</b> {row['india_aqi']:.2f}<br>
            <b>Dominant pollutant:</b> {row['dominant_pollutant']}<br>
            <b>PM2.5 mean:</b> {row['pm2_5_mean']:.2f}<br>
            <b>PM10 mean:</b> {row['pm10_mean']:.2f}<br>
            <b>NO2 mean:</b> {row['no2_mean']:.2f}<br>
            <b>Observations:</b> {int(row['observations'])}
        </div>
        """

        folium.CircleMarker(
            location=[
                row["latitude"],
                row["longitude"]
            ],
            radius=5,
            color="darkred",
            fill=True,
            fill_color="red",
            fill_opacity=0.75,
            weight=1,
            tooltip=f"{row['city']} | AQI: {row['india_aqi']:.1f}",
            popup=folium.Popup(popup_html, max_width=280)
        ).add_to(marker_group)

    marker_group.add_to(india_map)

    folium.LayerControl().add_to(india_map)

    bounds = [
        [
            map_city_data["latitude"].min(),
            map_city_data["longitude"].min()
        ],
        [
            map_city_data["latitude"].max(),
            map_city_data["longitude"].max()
        ]
    ]

    india_map.fit_bounds(bounds)

    st_folium(
        india_map,
        height=650,
        use_container_width=True,
        returned_objects=[]
    )

else:
    st.warning("No valid geographical coordinates are available.")


# ---------------------------------------------------------
# DATASET INFORMATION
# ---------------------------------------------------------

st.header("Dataset Information")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Observations", f"{len(df):,}")
col2.metric("Cities", df["city"].nunique())
col3.metric("States", df["state"].nunique())
col4.metric("Average India AQI", f"{df['india_aqi'].mean():.2f}")

with st.expander("View dataset details"):

    info_col1, info_col2 = st.columns(2)

    with info_col1:
        st.write("**Dataset shape**")
        st.write(df.shape)

        st.write("**Date range**")
        st.write(
            f"{df['date'].min().date()} to "
            f"{df['date'].max().date()}"
        )

    with info_col2:
        st.write("**Original dataset columns**")
        st.write(df.columns.tolist())

    st.write("**Missing values**")
    st.dataframe(
        df.isnull().sum().to_frame("Missing Values"),
        use_container_width=True
    )

    st.write("**Dataset preview**")
    st.dataframe(df.head(20), use_container_width=True)


# ---------------------------------------------------------
# E1
# ---------------------------------------------------------

st.divider()
st.header(
    "Objective-E1- Which cities have the highest and lowest average AQI?"
)

city_aqi = (
    df.groupby("city")["india_aqi"]
    .mean()
    .sort_values()
)

st.subheader("10 Cities with Highest Average AQI")

highest_cities = city_aqi.tail(10).sort_values()

fig = px.bar(
    x=highest_cities.index,
    y=highest_cities.values,
    labels={
        "x": "City",
        "y": "Average India AQI"
    },
    title="10 Cities with Highest Average AQI"
)

fig.update_traces(marker_color="tomato")

show_plot(fig)

st.subheader("10 Cities with Lowest Average AQI")

lowest_cities = city_aqi.head(10).sort_values(
    ascending=False
)

fig = px.bar(
    x=lowest_cities.index,
    y=lowest_cities.values,
    labels={
        "x": "City",
        "y": "Average India AQI"
    },
    title="10 Cities with Lowest Average AQI"
)

fig.update_traces(marker_color="seagreen")

show_plot(fig)


# ---------------------------------------------------------
# E2
# ---------------------------------------------------------

st.divider()
st.header(
    "Objective-E2- Which pollutant is most frequently observed as the dominant pollutant?"
)

pollutant_count = df["dominant_pollutant"].value_counts()

fig = px.bar(
    x=pollutant_count.index,
    y=pollutant_count.values,
    labels={
        "x": "Dominant pollutant",
        "y": "Number of observations"
    },
    title="Frequency of Dominant Pollutants"
)

fig.update_traces(marker_color="cornflowerblue")

show_plot(fig)


# ---------------------------------------------------------
# E3
# ---------------------------------------------------------

st.divider()
st.header(
    "Objective-E3- Which states have the highest average AQI?"
)

state_aqi = (
    df.groupby("state")["india_aqi"]
    .mean()
    .sort_values(ascending=False)
)

fig = px.bar(
    x=state_aqi.index,
    y=state_aqi.values,
    labels={
        "x": "State",
        "y": "Average India AQI"
    },
    title="Average AQI Across States"
)

fig.update_traces(marker_color="darkorange")

fig.update_layout(
    xaxis_tickangle=-60
)

show_plot(fig, height=600)


# ---------------------------------------------------------
# M1
# ---------------------------------------------------------

st.divider()
st.header(
    "Objective-M1- Can cities be grouped into pollution clusters using K-Means?"
)

city_features = df.groupby("city")[
    ["india_aqi"] + POLLUTANTS
].mean()

scaler = StandardScaler()

scaled_city_data = scaler.fit_transform(
    city_features
)

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

city_features["cluster"] = kmeans.fit_predict(
    scaled_city_data
)

st.subheader("City Clusters")

for cluster_no, group in city_features.groupby("cluster"):

    with st.expander(
        f"Cluster {cluster_no} - {len(group)} cities"
    ):
        st.write(", ".join(group.index.tolist()))
        st.write(
            "Average AQI:",
            round(group["india_aqi"].mean(), 2)
        )

cluster_plot_data = city_features.reset_index()

cluster_plot_data["cluster"] = (
    cluster_plot_data["cluster"].astype(str)
)

fig = px.scatter(
    cluster_plot_data,
    x="pm2_5_mean",
    y="india_aqi",
    color="cluster",
    hover_name="city",
    hover_data=POLLUTANTS,
    title="City Pollution Pattern Clusters",
    labels={
        "pm2_5_mean": "Average PM2.5",
        "india_aqi": "Average AQI",
        "cluster": "Cluster"
    },
    color_discrete_sequence=px.colors.qualitative.T10
)

fig.update_traces(marker=dict(size=11))

show_plot(fig)


# ---------------------------------------------------------
# M2
# ---------------------------------------------------------

st.divider()
st.header(
    "Objective-M2- Which geographical region has the highest average AQI?"
)

region_aqi = (
    df.groupby("region")["india_aqi"]
    .mean()
    .sort_values(ascending=False)
)

fig = px.bar(
    x=region_aqi.index,
    y=region_aqi.values,
    labels={
        "x": "Region",
        "y": "Average India AQI"
    },
    title="Average AQI by Geographical Region"
)

fig.update_traces(marker_color="mediumpurple")

show_plot(fig)


# ---------------------------------------------------------
# M3
# ---------------------------------------------------------

st.divider()
st.header(
    "Objective-M3- Which pollutant shows the highest variation in measurements?"
)

pollutant_std = (
    df[POLLUTANTS]
    .std()
    .sort_values(ascending=False)
)

fig = px.bar(
    x=pollutant_std.index,
    y=pollutant_std.values,
    labels={
        "x": "Pollutant",
        "y": "Standard deviation"
    },
    title="Variation in Pollutant Measurements"
)

fig.update_traces(marker_color="teal")

show_plot(fig)


# ---------------------------------------------------------
# M4
# ---------------------------------------------------------

st.divider()
st.header(
    "Objective-M4- How many cities fall into each average AQI category?"
)

city_only = (
    df.groupby("city")["india_aqi"]
    .mean()
    .reset_index()
)

city_only["AQI_Group"] = pd.cut(
    city_only["india_aqi"],
    bins=[
        -np.inf,
        50,
        100,
        200,
        300,
        400,
        np.inf
    ],
    labels=[
        "Good",
        "Satisfactory",
        "Moderate",
        "Poor",
        "Very Poor",
        "Severe"
    ]
)

st.subheader("Cities and Their Average AQI Groups")

st.dataframe(
    city_only.sort_values(
        "india_aqi",
        ascending=False
    ),
    use_container_width=True
)

group_counts = (
    city_only["AQI_Group"]
    .value_counts()
    .reindex(
        [
            "Good",
            "Satisfactory",
            "Moderate",
            "Poor",
            "Very Poor",
            "Severe"
        ],
        fill_value=0
    )
)

fig = px.bar(
    x=group_counts.index.astype(str),
    y=group_counts.values,
    labels={
        "x": "AQI group",
        "y": "Number of cities"
    },
    title="Number of Cities in Each Average AQI Group"
)

fig.update_traces(marker_color="slateblue")

show_plot(fig)


# ---------------------------------------------------------
# M5
# ---------------------------------------------------------

st.divider()
st.header(
    "Objective-M5- What are the pollutant concentration patterns in the 15 cities with the highest AQI?"
)

top_cities = (
    df.groupby("city")["india_aqi"]
    .mean()
    .nlargest(15)
    .index
)

city_pollutant_avg = (
    df[df["city"].isin(top_cities)]
    .groupby("city")[POLLUTANTS]
    .mean()
)

heatmap_data = (
    city_pollutant_avg - city_pollutant_avg.min()
) / (
    city_pollutant_avg.max() - city_pollutant_avg.min()
)

heatmap_data = heatmap_data.fillna(0)

fig = px.imshow(
    heatmap_data,
    color_continuous_scale="YlOrRd",
    aspect="auto",
    labels={
        "x": "Pollutant",
        "y": "City",
        "color": "Normalized value"
    },
    title="Normalized Pollutant Concentrations in 15 High-AQI Cities"
)

show_plot(fig, height=650)


# ---------------------------------------------------------
# H1
# ---------------------------------------------------------

st.divider()
st.header(
    "Objective-H1- Which cities are AQI outliers based on the Z-score method?"
)

city_mean = df.groupby("city")["india_aqi"].mean()

city_zscore = (
    city_mean - city_mean.mean()
) / city_mean.std()

outlier_cities = (
    city_zscore[city_zscore > 2]
    .sort_values(ascending=False)
)

st.subheader("Cities with Unusually High Average AQI")

st.dataframe(
    outlier_cities.to_frame("Z-score"),
    use_container_width=True
)

colors = [
    "red" if city in outlier_cities.index else "steelblue"
    for city in city_mean.index
]

threshold = city_mean.mean() + 2 * city_mean.std()

fig = go.Figure()

fig.add_trace(
    go.Bar(
        x=city_mean.index,
        y=city_mean.values,
        marker_color=colors,
        name="Average AQI",
        hovertemplate=(
            "City: %{x}<br>"
            "Average AQI: %{y:.2f}"
            "<extra></extra>"
        )
    )
)

fig.add_hline(
    y=threshold,
    line_dash="dash",
    line_color="black",
    annotation_text="Mean + 2 standard deviations"
)

fig.update_layout(
    title="City AQI Outlier Detection",
    xaxis_title="City",
    yaxis_title="Average AQI",
    xaxis_tickangle=-60
)

show_plot(fig, height=600)


# ---------------------------------------------------------
# H2
# ---------------------------------------------------------

st.divider()
st.header(
    "Objective-H2- How strongly are different pollutants correlated with India AQI?"
)

selected_columns = [
    "pm2_5_mean",
    "pm10_mean",
    "no2_mean",
    "so2_mean",
    "o3_8h_max",
    "india_aqi"
]

correlation = df[selected_columns].corr()

aqi_correlation = (
    correlation["india_aqi"]
    .drop("india_aqi")
    .sort_values()
)

st.write(
    "This chart shows how strongly each pollutant is linearly "
    "associated with India AQI. Values closer to +1 indicate a "
    "stronger positive relationship; values closer to -1 indicate "
    "a stronger negative relationship. Values near zero indicate "
    "a weaker linear relationship."
)

fig = go.Figure()

fig.add_trace(
    go.Bar(
        x=aqi_correlation.values,
        y=aqi_correlation.index,
        orientation="h",
        marker_color=[
            "seagreen" if value >= 0 else "tomato"
            for value in aqi_correlation.values
        ],
        text=[
            f"{value:.3f}"
            for value in aqi_correlation.values
        ],
        textposition="outside",
        hovertemplate=(
            "Pollutant: %{y}<br>"
            "Correlation with India AQI: %{x:.3f}"
            "<extra></extra>"
        )
    )
)

fig.add_vline(
    x=0,
    line_color="black",
    line_dash="dash"
)

fig.update_layout(
    title="Correlation of Individual Pollutants with India AQI",
    xaxis_title="Pearson Correlation Coefficient",
    yaxis_title="Pollutant",
    xaxis=dict(range=[-1.1, 1.1])
)

show_plot(fig)

st.subheader("Explore Individual Pollutant vs AQI Relationship")

selected_pollutant = st.selectbox(
    "Select a pollutant",
    [
        "pm2_5_mean",
        "pm10_mean",
        "no2_mean",
        "so2_mean",
        "o3_8h_max"
    ]
)

scatter_data = df[
    [selected_pollutant, "india_aqi"]
].dropna()

fig = px.scatter(
    scatter_data,
    x=selected_pollutant,
    y="india_aqi",
    opacity=0.3,
    trendline="ols",
    title=f"{selected_pollutant} vs India AQI",
    labels={
        selected_pollutant: selected_pollutant,
        "india_aqi": "India AQI"
    }
)

show_plot(fig)

with st.expander("View complete correlation matrix"):
    st.dataframe(
        correlation.round(3),
        use_container_width=True
    )


# ---------------------------------------------------------
# H3
# ---------------------------------------------------------

st.divider()
st.header(
    "Objective-H3- How does average AQI vary across years and months?"
)

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

yearly_aqi = df.groupby("year")["india_aqi"].mean()

monthly_aqi = df.groupby("month")["india_aqi"].mean()

st.subheader("Yearly Average AQI Trend")

fig = px.line(
    x=yearly_aqi.index,
    y=yearly_aqi.values,
    markers=True,
    labels={
        "x": "Year",
        "y": "Average AQI"
    },
    title="Yearly Average AQI Trend"
)

fig.update_traces(line=dict(width=3))

show_plot(fig)

st.subheader("Monthly Average AQI Pattern")

fig = px.line(
    x=monthly_aqi.index,
    y=monthly_aqi.values,
    markers=True,
    labels={
        "x": "Month",
        "y": "Average AQI"
    },
    title="Monthly Average AQI Pattern"
)

fig.update_traces(
    line=dict(color="darkorange", width=3)
)

fig.update_xaxes(
    tickmode="array",
    tickvals=list(range(1, 13))
)

show_plot(fig)


# ---------------------------------------------------------
# H4
# ---------------------------------------------------------

st.divider()
st.header(
    "Objective-H4- Which dominant pollutants are associated with high-AQI observations?"
)

high_pollution = df[
    df["india_aqi"] >= 200
]

combination_summary = (
    high_pollution
    .groupby("dominant_pollutant")
    .agg(
        observations=("india_aqi", "size"),
        average_aqi=("india_aqi", "mean"),
        average_pm25=("pm2_5_mean", "mean"),
        average_pm10=("pm10_mean", "mean"),
        average_no2=("no2_mean", "mean")
    )
    .sort_values("observations", ascending=False)
)

st.subheader("High-Pollution Summary")

st.dataframe(
    combination_summary.round(2),
    use_container_width=True
)

fig = px.bar(
    x=combination_summary.index,
    y=combination_summary["observations"],
    labels={
        "x": "Dominant pollutant",
        "y": "Number of observations"
    },
    title="Dominant Pollutants in High-AQI Observations (AQI >= 200)"
)

fig.update_traces(marker_color="firebrick")

show_plot(fig)


# ---------------------------------------------------------
# H5
# ---------------------------------------------------------

st.divider()
st.header(
    "Objective-H5- Can the next-day AQI be predicted using a Random Forest model?"
)

df = df.sort_values(
    ["city", "date"]
).copy()

lag_pollutants = [
    "pm2_5_mean",
    "pm10_mean",
    "no2_mean",
    "so2_mean",
    "o3_8h_max",
    "co_8h_max",
    "dust_mean"
]

lag_features = []

for column in lag_pollutants + ["india_aqi"]:

    new_column = column + "_previous_day"

    df[new_column] = (
        df.groupby("city")[column].shift(1)
    )

    lag_features.append(new_column)

model_data = df.dropna(
    subset=lag_features + ["india_aqi"]
).copy()

unique_dates = np.sort(
    model_data["date"].unique()
)

if len(unique_dates) < 2:

    st.warning(
        "Not enough unique dates are available for chronological "
        "training and testing."
    )

else:

    split_position = int(
        len(unique_dates) * 0.80
    )

    split_position = min(
        max(split_position, 1),
        len(unique_dates) - 1
    )

    split_date = unique_dates[split_position]

    train = model_data[
        model_data["date"] < split_date
    ]

    test = model_data[
        model_data["date"] >= split_date
    ]

    if train.empty or test.empty:

        st.warning(
            "Training or testing data is empty. "
            "Check the available dates in the dataset."
        )

    else:

        X_train = train[lag_features]
        y_train = train["india_aqi"]

        X_test = test[lag_features]
        y_test = test["india_aqi"]

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1
        )

        with st.spinner("Training Random Forest model..."):

            model.fit(
                X_train,
                y_train
            )

            predictions = model.predict(
                X_test
            )

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                predictions
            )
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        st.subheader("Next-Day AQI Prediction Results")

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "MAE",
            f"{mae:.2f}"
        )

        metric2.metric(
            "RMSE",
            f"{rmse:.2f}"
        )

        metric3.metric(
            "R-squared",
            f"{r2:.3f}"
        )

        st.write(f"**Training rows:** {len(train):,}")
        st.write(f"**Testing rows:** {len(test):,}")

        st.write(
            f"**Test period starts:** "
            f"{pd.Timestamp(split_date).date()}"
        )

        fig = px.scatter(
            x=y_test,
            y=predictions,
            opacity=0.25,
            labels={
                "x": "Actual next-day AQI",
                "y": "Predicted next-day AQI"
            },
            title="Actual vs Predicted Next-Day AQI"
        )

        min_value = min(
            float(y_test.min()),
            float(np.min(predictions))
        )

        max_value = max(
            float(y_test.max()),
            float(np.max(predictions))
        )

        fig.add_trace(
            go.Scatter(
                x=[min_value, max_value],
                y=[min_value, max_value],
                mode="lines",
                name="Perfect prediction",
                line=dict(
                    color="red",
                    dash="dash"
                )
            )
        )

        show_plot(fig)

        comparison = pd.DataFrame({
            "Actual_AQI": y_test.values[:15],
            "Predicted_AQI": predictions[:15]
        })

        st.subheader("Sample Actual vs Predicted AQI")

        st.dataframe(
            comparison.round(2),
            use_container_width=True
        )


# ---------------------------------------------------------
# END OF DASHBOARD
# ---------------------------------------------------------

st.divider()
st.caption("India Air Quality Analysis Dashboard")
