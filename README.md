# 🇮🇳 India Air Quality Dashboard

An interactive **Streamlit** dashboard for exploring and analysing air quality across Indian cities and states.  
It combines **state-level choropleth heatmaps**, **all major plot types**, and **written insights** that explain *what* the data shows, *why* it happens, and *why it matters*.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red)
![Plotly](https://img.shields.io/badge/Plotly-5.x-blueviolet)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Table of Contents

1. [Features](#-features)
2. [Project Structure](#-project-structure)
3. [Dataset](#-dataset)
4. [Installation](#️-installation)
5. [Running the App](#️-running-the-app)
6. [How to Use](#-how-to-use)
7. [Dashboard Sections](#-dashboard-sections)
8. [Objectives Covered](#-objectives-covered)
9. [Visualizations Used](#-visualizations-used)
10. [Key Insights](#-key-insights)
11. [Troubleshooting](#-troubleshooting)
12. [Tech Stack](#-tech-stack)
13. [License](#-license)

---

## ✨ Features

- 🗺️ **True India state-boundary choropleth** — colour fills *inside* state borders (not just bubbles)
- 📊 **Every basic plot type** — bar, horizontal bar, scatter, histogram, line, pie/donut, box, heatmap, area, treemap, pair plot
- 🧠 **Written insights** under each chart — what was observed, why it happens (physical / meteorological / emission reasons), and why it matters
- 🎛️ **Interactive filters** — year, city, region
- 🔬 **Advanced analytics** — outlier detection (IQR/Z-score), correlation matrices, K-Means clustering, Holt–Winters forecasting
- 🌦️ **Weather vs pollution** analysis with 4-variable bubble scatter
- 📆 **Calendar heatmaps** per year for daily pollution patterns
- ⚡ **Cached data loading** — instant re-rendering when filters change

---

## 📁 Project Structure

```
india-air-quality-dashboard/
│
├── app.py                      # Main Streamlit application (single file)
├── air_quality_india.csv       # Dataset (city-day air quality records)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── screenshots/                # (optional) place dashboard screenshots here
    ├── overview.png
    ├── choropleth.png
    └── insights.png
```

---

## 📊 Dataset

**File:** `air_quality_india.csv`

The dataset contains **daily air-quality and meteorological records** for multiple Indian cities.

### Key columns

| Column | Description |
|---|---|
| `date` | Observation date |
| `city` | City name |
| `state` | Indian state |
| `region` | Broad region (North, South, East, West, Central, Northeast) |
| `latitude`, `longitude` | City coordinates (used for maps) |
| `pm2_5_mean`, `pm2_5_max` | PM2.5 concentration (µg/m³) |
| `pm10_mean`, `pm10_max` | PM10 concentration (µg/m³) |
| `no2_mean`, `so2_mean` | NO₂ and SO₂ concentrations |
| `o3_8h_max` | Daily max 8-hour ozone |
| `co_8h_max` | Daily max 8-hour CO |
| `india_aqi` | Composite AQI (all pollutants) |
| `india_aqi_pm` | **PM-based AQI** — ⭐ primary AQI used in this dashboard |
| `india_aqi_pm_category` | Category label (Good / Satisfactory / Moderate / Poor / Very Poor / Severe) |
| `dominant_pollutant` | Pollutant driving the AQI that day |
| `temperature_2m_*`, `relative_humidity_2m_mean`, `precipitation_sum`, `wind_speed_10m_max` | Meteorological variables |

> **Important:** This dashboard uses **`india_aqi_pm`** as the primary AQI, not `india_aqi`.  
> The dataset documentation warns that modelled ozone values are unusually high over India and can distort the all-pollutant index. The PM-based index is the recommended choice for most analyses.

### Coverage
- **Cities:** 50+ across all Indian regions
- **Time span:** Aug 2022 – present (partial years depending on the file version)
- **Default dashboard filter:** 2023–2025 (three complete calendar years)

---

## ⚙️ Installation

### Prerequisites
- **Python 3.11 or 3.12** (recommended — Python 3.13/3.14 may lack pre-built wheels for pandas / numpy / statsmodels)
- **pip** (comes with Python)
- Internet connection (only needed for the state-boundary GeoJSON on first load of the choropleth page)

### Step 1 — Clone the repository

```bash
git clone https://github.com/<your-username>/india-air-quality-dashboard.git
cd india-air-quality-dashboard
```

### Step 2 — Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
py -3.11 -m venv venv
venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3.11 -m venv venv
source venv/bin/activate
```

> If PowerShell blocks activation, run once:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

### Step 3 — Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Or install manually:

```bash
pip install streamlit pandas numpy plotly matplotlib seaborn scikit-learn statsmodels
```

---

## ▶️ Running the App

Inside the activated virtual environment, from the project folder:

```bash
streamlit run app.py
```

If `streamlit` is not recognised (common on Windows if PATH isn't set), use the module form — it always works:

```bash
python -m streamlit run app.py
```

Streamlit will print a URL like:

```
  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Open that URL in your browser. The dashboard loads in **pre-upload state** until you provide the CSV.

---

## 🎮 How to Use

### 1. Upload the dataset
In the **left sidebar**, click **"Browse files"** under *📂 Data* and upload `air_quality_india.csv`.

### 2. Apply filters
Use the **🎛️ Filters** section in the sidebar:
- **Year** — multi-select (default: 2023, 2024, 2025)
- **City** — multi-select (default: all cities)
- **Region** — multi-select (default: all regions)

All charts update **instantly** when you change filters.

### 3. Navigate between sections
Use the **🧭 Navigate** radio buttons in the sidebar to switch between pages:

| Section | What it shows |
|---|---|
| **Overview & all basic plots** | KPIs + 10 plot types + written insights |
| **🗺️ India state choropleth (heatmap)** | True state-boundary heatmap + state ranking |
| **Regional & seasonal insights** | Region×month heatmap, seasonal bars, calendar heatmaps |
| **Pollutant relationships** | Correlation heatmap, pair plot, scatter with OLS |
| **Outliers & extreme events** | IQR/Z-score detection + box plot + top-20 table |
| **Weather vs pollution** | Weather×pollutant heatmap + 4-variable bubble scatter |
| **Trends over time** | Multi-line, stacked area, yearly comparison |

### 4. Read the insights
Every chart is followed by a **written insight block** with three parts:
- **What was observed** — the pattern in the data
- **Why** — the physical, meteorological, or emission mechanism
- **Why it matters** — the policy or analytical implication

---

## 🧭 Dashboard Sections

### Page 1 — Overview & all basic plots
Ten classic plot types, each with an insight:
1. Histogram (AQI distribution)
2. Bar chart (AQI category counts)
3. Donut chart (category share)
4. Line chart (daily average AQI)
5. Scatter plot (PM2.5 vs PM10 with OLS)
6. Box plot (AQI spread by region)
7. Heatmap (weekday × season)
8. Area chart (monthly trend)
9. Pair plot (multivariate scatter matrix)
10. Treemap (dominant pollutant frequency)

### Page 2 — India state choropleth (heatmap)
- **True choropleth** using `px.choropleth` + public India GeoJSON — colour fills inside state polygons
- **State ranking horizontal bar**
- **Automatic name-matching diagnostics** — if a state name doesn't match the GeoJSON, it's listed in an expander

### Page 3 — Regional & seasonal insights
- **Region × month heatmap** — reveals the U-shape seasonal cycle
- **Seasonal bar chart** — Winter vs Summer vs Monsoon vs Post-Monsoon
- **Multi-line monthly trend by region** — shows how the North swings far more than the coast
- **Calendar heatmap per year** — daily AQI as a colour grid

### Page 4 — Pollutant relationships
- **Correlation matrix heatmap** — PM2.5↔PM10 strong; NO₂↔SO₂ moderate; O₃↔NO₂ weak/negative
- **Pair plot** — multivariate scatter matrix
- **Interactive scatter with OLS trendline** — select any two pollutants

### Page 5 — Outliers & extreme events
- **IQR or Z-score method** — adjustable threshold
- **Box plot** showing outliers by city
- **Top-20 outlier records table** with interpretation

### Page 6 — Weather vs pollution
- **Weather × pollutant correlation heatmap**
- **4-variable bubble scatter** — X, Y, bubble size, and colour all represent different variables

### Page 7 — Trends over time
- **Multi-line monthly AQI** — top 8 cities, showing synchronised peaks
- **Stacked area** — pollutant composition over time
- **Yearly average bar** — year-to-year comparison

---

## 🎯 Objectives Covered

| # | Objective | Visualization |
|---|---|---|
| 1 | Cities with highest / lowest pollution | Horizontal bar chart |
| 2 | Most frequent dominant pollutants | Donut + treemap |
| 3 | Regional pollution comparison | **India state choropleth** |
| 4 | Seasonal / monthly patterns | Calendar heatmap + line + bar |
| 5 | Cities with similar pollutant profiles | K-Means clustering + scatter + clustered heatmap |
| 6 | Pollutant correlations | Correlation matrix heatmap |
| 7 | Unusual pollution events | IQR/Z-score + box plot + bubble map |
| 8 | Weather ↔ pollution links | Correlation heatmap + bubble scatter |
| 9 | Long-term trends | Multi-line + stacked area + yearly bar |
| 10 | AQI forecasting | Holt–Winters + linear regression |

---

## 📈 Visualizations Used

| Visualization | Data dimensions represented |
|---|---|
| **India state choropleth** | Pollution intensity by state (colour fill inside borders) |
| **Bubble map** | Bubble size = AQI, colour = category / region |
| **Horizontal bar** | City / state AQI comparison |
| **Donut chart** | Dominant pollutant distribution |
| **Treemap** | Pollutant frequency (area = frequency) |
| **Calendar heatmap** | Daily pollution variation across the year |
| **Line chart** | Historical AQI trends |
| **Stacked area** | Pollutant composition over time |
| **Correlation heatmap** | Relationships between pollutants |
| **Scatter plot** | Relationships between two variables |
| **Bubble scatter** | X, Y, bubble size, colour — four variables at once |
| **Box plot** | Distribution and outlier detection |
| **Pair plot** | Multivariate scatter matrix |
| **Clustered heatmap** | Similarity between cities |

---

## 💡 Key Insights

The dashboard's written insights cover these findings in detail:

### 🏭 The Indo-Gangetic Plain is the pollution hotspot
- **Observation:** Punjab, Haryana, Delhi, Uttar Pradesh, and Bihar are consistently the darkest states on the choropleth.
- **Why:** Geographic basin bounded by the Himalayas and Vindhyas; **winter temperature inversions**; **crop-residue burning** in Oct–Nov; **secondary inorganic aerosols** forming from ammonia + humidity. The ventilation coefficient is up to **63 % lower in winter** than in other regions.
- **Why it matters:** Delhi cannot clean its air alone — this is a **regional airshed problem** requiring coordinated policy across states.

### 🌧️ Monsoon is the annual reset
- **Observation:** AQI collapses in July–September, every year.
- **Why:** Rain scavenges particles (wet deposition); deeper boundary layer mixes pollutants into a larger volume; stronger winds disperse them.
- **Caveat:** Ozone often *peaks* in summer even while PM is low — sunlight drives photochemistry.

### 🔥 Oct–Jan is a compounding crisis
- **Observation:** The highest outlier days all fall in this window and are overwhelmingly PM2.5-dominated.
- **Why:** Three stressors overlap — crop burning, winter inversion, and secondary aerosol formation. The shallow boundary layer concentrates everything.
- **Why it matters:** Air quality alerts can be **scheduled in advance**, since the timing is predictable year after year.

### 🔗 PM2.5 and PM10 move together; NO₂ and SO₂ form a combustion pair
- **Observation:** Very strong positive correlation between PM2.5 and PM10; moderate positive between NO₂ and SO₂; weak/negative between O₃ and NO₂.
- **Why:** PM10 includes PM2.5 plus coarse dust, so they're mathematically coupled. NO₂ and SO₂ are both primary combustion products. O₃ is secondary and time-lagged.
- **Why it matters:** Before regression or forecasting, drop one of the correlated PM columns to avoid multicollinearity.

### 📈 Annual averages hide the real story
- **Observation:** Year-to-year changes are a few percent; seasonal swings are 2–3×.
- **Why:** Emissions infrastructure changes slowly; meteorology changes year to year.
- **Why it matters:** A single good year is not proof a policy worked. Look for sustained multi-year improvement in the **baseline**, not just the headline average.

---

## 🔧 Troubleshooting

### `streamlit : The term 'streamlit' is not recognized`
Streamlit isn't installed or isn't on your PATH. Two fixes:
```bash
# Option A — install it
pip install streamlit

# Option B — always works regardless of PATH
python -m streamlit run app.py
```

### `No module named streamlit` (from `python -m streamlit`)
Streamlit isn't installed in the Python interpreter you're using. Check which Python you're using:
```powershell
(Get-Command python).Source
python --version
```
If it shows something like `AppData\Local\Python\pythoncore-3.14-64`, you're on a Windows Store Python 3.14 — install **Python 3.11** from [python.org](https://www.python.org/downloads/release/python-3119/) and recreate the venv:
```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### `Activate.ps1 cannot be loaded` (PowerShell)
Run once:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
Then retry `.\venv\Scripts\Activate.ps1`.

### Choropleth shows an empty map
- **Internet required** — the India GeoJSON is downloaded on first load of the choropleth page. Check your connection.
- **State name mismatches** — the app shows an expander listing states that didn't match the GeoJSON. Common fixes: `Orissa`→`Odisha`, `Uttaranchal`→`Uttarakhand`, `Pondicherry`→`Puducherry`. Apply these in the CSV or add a `.replace()` before aggregation.

### `Could not build wheels for pandas / numpy / statsmodels`
You are on Python 3.13 or 3.14, which many scientific packages don't yet support. Install **Python 3.11 or 3.12** and recreate the venv.

### `ValueError: Cannot convert non-finite values (NA or inf) to integer`
Some rows have missing values. The app already filters with `dropna()` on `india_aqi_pm` and coordinates, but if the error persists, check that `date` is parseable.

---

## 🧱 Tech Stack

| Layer | Library |
|---|---|
| Web framework | [Streamlit](https://streamlit.io/) |
| Data manipulation | [pandas](https://pandas.pydata.org/), [numpy](https://numpy.org/) |
| Interactive charts | [Plotly Express](https://plotly.com/python/plotly-express/) |
| Statistical charts | [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/) |
| Machine learning | [scikit-learn](https://scikit-learn.org/) (K-Means, Linear Regression) |
| Time series | [statsmodels](https://www.statsmodels.org/) (Holt–Winters) |
| GeoJSON source | [jbrobst/india_states.geojson](https://gist.github.com/jbrobst/56c13bbbf9d97d187fea01ca62ea5112) |

---

## 📜 License

This project is released under the **MIT License** — free to use, modify, and share with attribution.

---

## 🙏 Acknowledgements

- Dataset: `air_quality_india.csv` — city-day air quality + weather for Indian cities
- India state boundaries: [jbrobst India GeoJSON](https://gist.github.com/jbrobst/56c13bbbf9d97d187fea01ca62ea5112)
- Built with [Streamlit](https://streamlit.io/), [Plotly](https://plotly.com/python/), [Seaborn](https://seaborn.pydata.org/)

---
## requirements.txt
-streamlit>=1.30.0
-pandas>=2.0.0
-numpy>=1.24.0
-plotly>=5.18.0
-matplotlib>=3.7.0
-seaborn>=0.12.0
-scikit-learn>=1.3.0
-statsmodels>=0.14.0

**Made with ❤️ for cleaner Indian air.**
