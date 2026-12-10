import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="Weather Intelligence | Prediction Dashboard",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

st.markdown("""
<style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(38, 95, 125, .12), rgba(55, 145, 150, .08));
        border: 1px solid rgba(120, 160, 175, .25);
        padding: 16px 18px;
        border-radius: 14px;
    }
    .hero {
        padding: 24px 28px;
        border-radius: 18px;
        background: linear-gradient(115deg, #123047 0%, #176477 55%, #27938d 100%);
        color: white;
        margin-bottom: 18px;
    }
    .hero h1 {margin: 0 0 6px 0; font-size: 2.15rem;}
    .hero p {margin: 0; color: #e2f4f4; font-size: 1rem;}
    .small-note {color: #64748b; font-size: .88rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_csv(filename):
    path = DATA_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return None

country_df = load_csv("country_temperature.csv")
year_df = load_csv("yearly_temperature.csv")
pred_df = load_csv("predictions.csv")

st.markdown("""
<div class="hero">
    <h1>🌦️ Weather Intelligence Dashboard</h1>
    <p>Explore historical weather patterns and evaluate machine-learning temperature predictions.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("Dashboard Controls")
    st.caption("Weather Prediction Project")
    st.divider()
    st.markdown("**Data status**")
    for label, frame in [
        ("Country analysis", country_df),
        ("Yearly analysis", year_df),
        ("Model predictions", pred_df)
    ]:
        st.write(("🟢 " if frame is not None else "🔴 ") + label)
    st.divider()
    st.caption("Dataset: CIS-Weather-807 · Source: NASA POWER")
    st.caption("Model: Random Forest Regressor")

missing = []
if country_df is None: missing.append("data/country_temperature.csv")
if year_df is None: missing.append("data/yearly_temperature.csv")
if pred_df is None: missing.append("data/predictions.csv")

if missing:
    st.warning("Some dashboard data files are missing. Add the exported CSV files to the `data` folder.")
    st.code("\n".join(missing))
    st.info("The dashboard will display all sections once the three CSV files are placed in the data folder.")
    st.stop()

# Normalize column names and types
country_df.columns = [c.strip() for c in country_df.columns]
year_df.columns = [c.strip() for c in year_df.columns]
pred_df.columns = [c.strip() for c in pred_df.columns]

required_country = {"country", "Average Temperature", "Average Humidity"}
required_year = {"Year", "Average Temperature"}
required_pred = {"label", "prediction"}

if not required_country.issubset(country_df.columns):
    st.error(f"Country CSV must contain: {', '.join(sorted(required_country))}")
    st.stop()
if not required_year.issubset(year_df.columns):
    st.error(f"Yearly CSV must contain: {', '.join(sorted(required_year))}")
    st.stop()
if not required_pred.issubset(pred_df.columns):
    st.error(f"Predictions CSV must contain: {', '.join(sorted(required_pred))}")
    st.stop()

country_df["Average Temperature"] = pd.to_numeric(country_df["Average Temperature"], errors="coerce")
country_df["Average Humidity"] = pd.to_numeric(country_df["Average Humidity"], errors="coerce")
year_df["Year"] = pd.to_numeric(year_df["Year"], errors="coerce").astype("Int64")
year_df["Average Temperature"] = pd.to_numeric(year_df["Average Temperature"], errors="coerce")
pred_df["label"] = pd.to_numeric(pred_df["label"], errors="coerce")
pred_df["prediction"] = pd.to_numeric(pred_df["prediction"], errors="coerce")
country_df = country_df.dropna(subset=["country", "Average Temperature", "Average Humidity"])
year_df = year_df.dropna(subset=["Year", "Average Temperature"])
pred_df = pred_df.dropna(subset=["label", "prediction"])
pred_df["Absolute Error"] = (pred_df["label"] - pred_df["prediction"]).abs()

# Filters
with st.sidebar:
    st.subheader("Filters")
    countries = sorted(country_df["country"].astype(str).unique().tolist())
    selected_countries = st.multiselect("Countries", countries, default=countries)
    years = sorted(year_df["Year"].dropna().astype(int).unique().tolist())
    if years:
        selected_years = st.slider("Year range", min_value=min(years), max_value=max(years),
                                   value=(min(years), max(years)))
    else:
        selected_years = None

filtered_country = country_df[country_df["country"].astype(str).isin(selected_countries)]
filtered_year = year_df.copy()
if selected_years:
    filtered_year = filtered_year[
        filtered_year["Year"].between(selected_years[0], selected_years[1])
    ]

# KPI row
avg_temp = filtered_country["Average Temperature"].mean() if not filtered_country.empty else 0
avg_humidity = filtered_country["Average Humidity"].mean() if not filtered_country.empty else 0
best_country = (filtered_country.loc[filtered_country["Average Temperature"].idxmax(), "country"]
                if not filtered_country.empty else "—")
mae = 4.63
rmse = 5.86
r2 = 0.7881

k1, k2, k3, k4 = st.columns(4)
k1.metric("Average temperature", f"{avg_temp:.2f} °C")
k2.metric("Average humidity", f"{avg_humidity:.2f} %")
k3.metric("Warmest country", str(best_country))
k4.metric("Model R²", f"{r2:.2%}")

st.divider()
overview, geography, trends, model = st.tabs([
    "Overview", "Country Insights", "Yearly Trends", "Model Performance"
])

with overview:
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Average temperature by country")
        chart_df = filtered_country.sort_values("Average Temperature", ascending=True)
        fig = px.bar(
            chart_df, x="Average Temperature", y="country", orientation="h",
            color="Average Temperature", color_continuous_scale="Tealgrn",
            labels={"Average Temperature": "Temperature (°C)", "country": "Country"}
        )
        fig.update_layout(height=470, coloraxis_showscale=False, margin=dict(l=5, r=5, t=20, b=5))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Model scorecard")
        score_df = pd.DataFrame({
            "Metric": ["RMSE", "MAE", "R²"],
            "Result": [rmse, mae, r2],
            "Meaning": ["Root mean squared error (°C)", "Mean absolute error (°C)", "Explained variance"]
        })
        st.dataframe(score_df, hide_index=True, use_container_width=True)
        st.markdown("""
        **Selected model:** Random Forest Regressor

        It outperformed the tested Linear Regression model on the held-out test split.
        """)
        st.caption("Linear Regression: RMSE 6.82 · MAE 5.34 · R² 0.7130")

with geography:
    st.subheader("Country-level weather profile")
    if filtered_country.empty:
        st.info("Select at least one country from the sidebar.")
    else:
        fig = px.scatter(
            filtered_country, x="Average Temperature", y="Average Humidity",
            text="country", size="Average Humidity", color="country",
            labels={"Average Temperature": "Average temperature (°C)",
                    "Average Humidity": "Average humidity (%)"}
        )
        fig.update_traces(textposition="top center")
        fig.update_layout(height=520, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(
            filtered_country.sort_values("Average Temperature", ascending=False),
            hide_index=True, use_container_width=True
        )

with trends:
    st.subheader("Annual average temperature")
    if filtered_year.empty:
        st.info("No yearly records in the selected range.")
    else:
        fig = px.line(
            filtered_year.sort_values("Year"), x="Year", y="Average Temperature",
            markers=True, line_shape="linear",
            labels={"Average Temperature": "Temperature (°C)", "Year": "Year"}
        )
        fig.update_traces(line_width=3, marker_size=9)
        fig.update_layout(height=430, xaxis=dict(dtick=1))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(filtered_year.sort_values("Year"), hide_index=True, use_container_width=True)
        st.caption("Important: 2026 contains data only through 29 April 2026, so it is not directly comparable with full years.")

with model:
    st.subheader("Random Forest prediction analysis")
    m1, m2, m3 = st.columns(3)
    m1.metric("RMSE", f"{rmse:.2f} °C")
    m2.metric("MAE", f"{mae:.2f} °C")
    m3.metric("R²", f"{r2:.4f}")
    st.markdown("#### Actual vs. predicted temperature")
    sample = pred_df.sample(min(5000, len(pred_df)), random_state=42) if len(pred_df) > 5000 else pred_df
    fig = px.scatter(
        sample, x="label", y="prediction", opacity=0.45,
        labels={"label": "Actual temperature (°C)", "prediction": "Predicted temperature (°C)"}
    )
    low = min(sample["label"].min(), sample["prediction"].min())
    high = max(sample["label"].max(), sample["prediction"].max())
    fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines",
                             name="Perfect prediction", line=dict(dash="dash")))
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Prediction error distribution")
    err_fig = px.histogram(pred_df, x="Absolute Error", nbins=40,
                           labels={"Absolute Error": "Absolute error (°C)"})
    err_fig.update_layout(height=350)
    st.plotly_chart(err_fig, use_container_width=True)

    st.markdown("#### Sample predictions")
    st.dataframe(sample.head(100), hide_index=True, use_container_width=True)

st.divider()
st.markdown(
    '<p class="small-note">Weather Prediction Project · Built with Streamlit, Plotly and PySpark model evaluation.</p>',
    unsafe_allow_html=True
)
