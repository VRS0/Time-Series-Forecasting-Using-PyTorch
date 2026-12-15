
import json
import urllib.request
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import plotly.graph_objects as go


st.set_page_config(
    page_title="Weather Forecasting",
    page_icon="📺",
    layout="wide"
)


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


cities = {
    "Cairo": (30.0444, 31.2357),
    "Giza": (29.9870, 31.2118),
    "Minya": (28.1099, 30.7503),
    "Abu Dhabi": (24.4539, 54.3773),
    "Dubai": (25.2048, 55.2708),
    "Al Ain": (24.1917, 55.7606)
}

countries = {
    "Egypt": ["Cairo", "Giza", "Minya"],
    "UAE": ["Abu Dhabi", "Dubai", "Al Ain"]
}

city_timezones = {
    "Cairo": "Africa/Cairo",
    "Giza": "Africa/Cairo",
    "Minya": "Africa/Cairo",
    "Abu Dhabi": "Asia/Dubai",
    "Dubai": "Asia/Dubai",
    "Al Ain": "Asia/Dubai"
}

variables = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure"
]

temp_indices = [i * 3 for i in range(len(cities))]

input_length = 96
forecast_length = 72
quantiles = [0.1, 0.5, 0.9]


# -----------------------------
# Model Architectures
# -----------------------------

class Forecaster(nn.Module):
    def __init__(self, n_features, hidden_size=64):
        super().__init__()

        self.embed = nn.Linear(n_features, hidden_size)

        self.pos = nn.Parameter(
            torch.zeros(1, input_length, hidden_size)
        )

        transformer_layer = nn.TransformerEncoderLayer(
            hidden_size,
            nhead=4,
            dim_feedforward=128,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            transformer_layer,
            num_layers=2
        )

        self.head = nn.Linear(
            hidden_size,
            forecast_length * len(cities) * len(quantiles)
        )

    def forward(self, x):
        encoded_features = self.encoder(
            self.embed(x) + self.pos
        )

        predictions = self.head(
            encoded_features[:, -1]
        ).view(
            -1,
            forecast_length,
            len(cities),
            len(quantiles)
        )

        last_temperatures = x[:, -1, temp_indices].view(
            -1, 1, len(cities), 1
        )

        return predictions + last_temperatures


class RNNForecaster(nn.Module):
    def __init__(self, n_features, hidden_size=64):
        super().__init__()

        self.rnn = nn.RNN(
            n_features,
            hidden_size,
            num_layers=2,
            batch_first=True
        )

        self.head = nn.Linear(
            hidden_size,
            forecast_length * len(cities) * len(quantiles)
        )

    def forward(self, x):
        _, hidden_state = self.rnn(x)

        predictions = self.head(
            hidden_state[-1]
        ).view(
            -1,
            forecast_length,
            len(cities),
            len(quantiles)
        )

        last_temperatures = x[:, -1, temp_indices].view(
            -1, 1, len(cities), 1
        )

        return predictions + last_temperatures


class LSTMForecaster(nn.Module):
    def __init__(self, n_features, hidden_size=64):
        super().__init__()

        self.lstm = nn.LSTM(
            n_features,
            hidden_size,
            num_layers=2,
            batch_first=True
        )

        self.head = nn.Linear(
            hidden_size,
            forecast_length * len(cities) * len(quantiles)
        )

    def forward(self, x):
        _, (hidden_state, cell_state) = self.lstm(x)

        predictions = self.head(
            hidden_state[-1]
        ).view(
            -1,
            forecast_length,
            len(cities),
            len(quantiles)
        )

        last_temperatures = x[:, -1, temp_indices].view(
            -1, 1, len(cities), 1
        )

        return predictions + last_temperatures


# -----------------------------
# Weather Data
# -----------------------------

@st.cache_data(ttl=1800)
def get_weather_data():

    city_weather_tables = []
    current_conditions = {}

    for city, (latitude, longitude) in cities.items():

        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={latitude}&longitude={longitude}"
            "&hourly=temperature_2m,relative_humidity_2m,surface_pressure"
            "&current=temperature_2m,relative_humidity_2m,surface_pressure"
            "&past_days=5&forecast_days=1"
            "&timezone=UTC"
        )

        response = urllib.request.urlopen(
            url,
            timeout=60
        )

        weather_response = json.loads(response.read())

        hourly_weather = weather_response["hourly"]

        city_data = pd.DataFrame(
            {
                variable: hourly_weather[variable]
                for variable in variables
            },
            index=pd.to_datetime(
                hourly_weather["time"],
                utc=True
            )
        )

        city_data.columns = [
            f"{city}_{variable}"
            for variable in variables
        ]

        city_weather_tables.append(city_data)

        current_conditions[city] = weather_response.get(
            "current", {}
        )

    weather_data = pd.concat(
        city_weather_tables,
        axis=1
    ).sort_index()

    weather_data = weather_data.dropna()

    current_time = pd.Timestamp.now(tz="UTC")

    weather_data = weather_data[
        weather_data.index <= current_time.floor("h")
    ]

    if len(weather_data) < input_length:
        raise ValueError("Not enough recent weather data.")

    return weather_data.tail(input_length), current_conditions


# -----------------------------
# Load Trained Models
# -----------------------------

@st.cache_resource
def load_model(model_name):

    checkpoint_files = {
        "Transformer": MODELS_DIR / "transformer_model.pt",
        "RNN": MODELS_DIR / "rnn_model.pt",
        "LSTM": MODELS_DIR / "lstm_model.pt"
    }

    checkpoint_path = checkpoint_files[model_name]

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu"
    )

    n_features = len(checkpoint["mean"])

    if model_name == "Transformer":
        model = Forecaster(n_features)

    elif model_name == "RNN":
        model = RNNForecaster(n_features)

    else:
        model = LSTMForecaster(n_features)

    model.load_state_dict(checkpoint["weights"])
    model.eval()

    mean = checkpoint["mean"].numpy()
    std = checkpoint["std"].numpy()

    return model, mean, std


# -----------------------------
# Generate Forecast
# -----------------------------

def generate_forecast(model, mean, std, recent_weather):

    weather_values = recent_weather.values.astype(np.float32)

    normalized_weather = (
        weather_values - mean
    ) / std

    model_input = torch.tensor(
        normalized_weather,
        dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():
        predictions = model(model_input)

    predictions = torch.sort(
        predictions,
        dim=-1
    ).values.squeeze(0).numpy()

    temperature_mean = mean[temp_indices]
    temperature_std = std[temp_indices]

    predictions = (
        predictions * temperature_std[None, :, None]
        + temperature_mean[None, :, None]
    )

    return predictions


# -----------------------------
# Forecast DataFrame
# -----------------------------

def create_forecast_dataframe(
    predictions,
    city,
    recent_weather
):

    city_index = list(cities.keys()).index(city)

    median_forecast = predictions[:, city_index, 1]
    lower_forecast = predictions[:, city_index, 0]
    upper_forecast = predictions[:, city_index, 2]

    last_timestamp = recent_weather.index[-1]

    forecast_times = pd.date_range(
        start=last_timestamp + pd.Timedelta(hours=1),
        periods=forecast_length,
        freq="h"
    )

    forecast_timezone = ZoneInfo(city_timezones[city])

    forecast_times = forecast_times.tz_convert(
        forecast_timezone
    )

    return pd.DataFrame({
        "Date": forecast_times,
        "Lower Temperature": lower_forecast,
        "Predicted Temperature": median_forecast,
        "Upper Temperature": upper_forecast
    })


# -----------------------------
# Sidebar
# -----------------------------

with st.sidebar:

    st.header("Forecast Settings")

    selected_country = st.selectbox(
        "Select Country",
        list(countries.keys())
    )

    selected_city = st.selectbox(
        "Select City",
        countries[selected_country]
    )

    selected_model = st.selectbox(
        "Select Model",
        ["Transformer", "RNN", "LSTM"]
    )

    compare_cities = st.checkbox(
        "Compare cities in selected country",
        value=True
    )


# -----------------------------
# Dashboard
# -----------------------------

st.title("Weather Forecasting Dashboard")

st.write(
    "Explore temperature forecasts."
)

st.divider()


try:

    with st.spinner("Loading recent weather data..."):

        recent_weather, current_conditions = get_weather_data()

    with st.spinner(f"Loading {selected_model} model..."):

        model, mean, std = load_model(selected_model)

    with st.spinner("Generating weather forecast..."):

        predictions = generate_forecast(
            model,
            mean,
            std,
            recent_weather
        )

    forecast_data = create_forecast_dataframe(
        predictions,
        selected_city,
        recent_weather
    )

    city_current_weather = current_conditions[selected_city]

    # -----------------------------
    # Current Weather
    # -----------------------------

    st.subheader(f"{selected_city}, {selected_country}")

    current_timezone = ZoneInfo(
        city_timezones[selected_city]
    )

    current_local_time = datetime.now(
        timezone.utc
    ).astimezone(current_timezone)

    st.caption(
        f"Local time: {current_local_time.strftime('%Y-%m-%d %H:%M')}"
    )

    current_temperature = city_current_weather.get(
        "temperature_2m"
    )

    current_humidity = city_current_weather.get(
        "relative_humidity_2m"
    )

    current_pressure = city_current_weather.get(
        "surface_pressure"
    )

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Current Temperature",
        f"{current_temperature:.1f} °C"
        if current_temperature is not None else "N/A"
    )

    metric2.metric(
        "Humidity",
        f"{current_humidity:.1f}%"
        if current_humidity is not None else "N/A"
    )

    metric3.metric(
        "Surface Pressure",
        f"{current_pressure:.1f} hPa"
        if current_pressure is not None else "N/A"
    )

    st.divider()

    # -----------------------------
    # Forecast Metrics
    # -----------------------------

    st.subheader("Temperature Forecast")

    latest_prediction = forecast_data[
        "Predicted Temperature"
    ].iloc[0]

    maximum_temperature = forecast_data[
        "Predicted Temperature"
    ].max()

    minimum_temperature = forecast_data[
        "Predicted Temperature"
    ].min()

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Next Hour",
        f"{latest_prediction:.1f} °C"
    )

    metric2.metric(
        "Forecast High",
        f"{maximum_temperature:.1f} °C"
    )

    metric3.metric(
        "Forecast Low",
        f"{minimum_temperature:.1f} °C"
    )

    # -----------------------------
    # Interactive Forecast Chart
    # -----------------------------

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=forecast_data["Date"],
        y=forecast_data["Upper Temperature"],
        mode="lines",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip"
    ))

    fig.add_trace(go.Scatter(
        x=forecast_data["Date"],
        y=forecast_data["Lower Temperature"],
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(99, 102, 241, 0.13)",
        name="Prediction Range",
        hoverinfo="skip"
    ))

    fig.add_trace(go.Scatter(
        x=forecast_data["Date"],
        y=forecast_data["Predicted Temperature"],
        mode="lines",
        name="Predicted Temperature",
        line=dict(
            color="#6366F1",
            width=3
        ),
        hovertemplate=(
            "%{x|%a, %d %b - %H:%M}<br>"
            "<b>%{y:.1f} °C</b>"
            "<extra></extra>"
        )
    ))

    fig.update_layout(
        height=430,
        template="plotly_white",
        hovermode="x unified",
        margin=dict(
            l=20,
            r=20,
            t=35,
            b=20
        ),
        xaxis_title="Date and Time",
        yaxis_title="Temperature (°C)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        xaxis=dict(
            showgrid=False,
            rangeslider=dict(visible=True),
            rangeselector=dict(
                buttons=[
                    dict(
                        count=12,
                        label="12H",
                        step="hour",
                        stepmode="backward"
                    ),
                    dict(
                        count=24,
                        label="24H",
                        step="hour",
                        stepmode="backward"
                    ),
                    dict(
                        count=48,
                        label="48H",
                        step="hour",
                        stepmode="backward"
                    ),
                    dict(
                        step="all",
                        label="All"
                    )
                ]
            )
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#E5E7EB"
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displaylogo": False}
    )

    st.caption(
        "The shaded area represents the 10th–90th percentile "
        "prediction range, not a guaranteed confidence interval."
    )

    # -----------------------------
    # Interactive City Comparison
    # -----------------------------

    if compare_cities:

        st.divider()

        st.subheader(
            f"City Comparison — {selected_country}"
        )

        comparison_fig = go.Figure()

        for city in countries[selected_country]:

            city_index = list(cities.keys()).index(city)

            city_median = predictions[:, city_index, 1]

            comparison_fig.add_trace(go.Scatter(
                x=forecast_data["Date"],
                y=city_median,
                mode="lines",
                name=city,
                line=dict(width=2.5),
                hovertemplate=(
                    f"<b>{city}</b><br>"
                    "%{x|%a, %d %b - %H:%M}<br>"
                    "%{y:.1f} °C"
                    "<extra></extra>"
                )
            ))

        comparison_fig.update_layout(
            height=420,
            template="plotly_white",
            hovermode="x unified",
            margin=dict(
                l=20,
                r=20,
                t=30,
                b=20
            ),
            xaxis_title="Date and Time",
            yaxis_title="Temperature (°C)",
            legend_title="City",
            xaxis=dict(showgrid=False),
            yaxis=dict(
                showgrid=True,
                gridcolor="#E5E7EB"
            )
        )

        st.plotly_chart(
            comparison_fig,
            use_container_width=True,
            config={"displaylogo": False}
        )

    # -----------------------------
    # Hourly Forecast Table
    # -----------------------------

    st.divider()

    st.subheader("Hourly Forecast Data")

    st.dataframe(
        forecast_data.style.format({
            "Lower Temperature": "{:.2f} °C",
            "Predicted Temperature": "{:.2f} °C",
            "Upper Temperature": "{:.2f} °C"
        }),
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------
    # Download Forecast
    # -----------------------------

    csv_data = forecast_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Forecast CSV",
        data=csv_data,
        file_name=f"{selected_city}_weather_forecast.csv",
        mime="text/csv"
    )


except FileNotFoundError as error:

    st.error(str(error))

    st.info(
        "Make sure all trained model checkpoints are inside "
        "the project's models folder."
    )


except Exception as error:

    st.error(f"Something went wrong: {error}")