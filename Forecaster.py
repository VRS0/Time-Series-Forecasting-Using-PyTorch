
import json
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Path Handling
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "Data"
MODELS_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


cities = {
    "Cairo": (30.0444, 31.2357),
    "Giza": (29.9870, 31.2118),
    "Minya": (28.1099, 30.7503),
    "Abu Dhabi": (24.4539, 54.3773),
    "Dubai": (25.2048, 55.2708),
    "Al Ain": (24.1917, 55.7606)
}

variables = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure"
]

temp_indices = [i * 3 for i in range(len(cities))]

input_length = 96
forecast_length = 72

quantiles = [.1, .5, .9]


def download():
    cache = DATA_DIR / "weather_6_cities.csv"

    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    city_weather_tables = []

    for city, (latitude, longitude) in cities.items():
        url = (
            "https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={latitude}&longitude={longitude}"
            "&start_date=2021-01-01&end_date=2025-12-31"
            f"&hourly={','.join(variables)}"
            "&timezone=UTC"
        )

        hourly_weather = json.loads(
            urllib.request.urlopen(url, timeout=120).read()
        )["hourly"]

        city_data = pd.DataFrame(
            {variable: hourly_weather[variable] for variable in variables},
            index=pd.to_datetime(hourly_weather["time"])
        )

        city_data.columns = [
            f"{city}_{variable}" for variable in variables
        ]

        city_weather_tables.append(city_data)

        print(f"Downloaded {city}")

    weather_data = pd.concat(
        city_weather_tables,
        axis=1
    ).sort_index().dropna()

    weather_data.to_csv(cache)

    return weather_data


weather_data = download()

weather_values = weather_data.values.astype(np.float32)

total_records = len(weather_values)

train_end = int(0.7 * total_records)
validation_end = int(0.8 * total_records)

mean = weather_values[:train_end].mean(0)
std = weather_values[:train_end].std(0)
std[std == 0] = 1

normalized_data = (weather_values - mean) / std


def make_windows(start, end, step=1):
    input_sequences, target_sequences = [], []

    for i in range(start, end - input_length - forecast_length + 1, step):
        input_sequences.append(
            normalized_data[i:i + input_length]
        )

        target_sequences.append(
            normalized_data[
                i + input_length:
                i + input_length + forecast_length,
                temp_indices
            ]
        )

    return (
        torch.tensor(np.stack(input_sequences)),
        torch.tensor(np.stack(target_sequences))
    )


X_train, y_train = make_windows(0, train_end, step=2)

X_val, y_val = make_windows(
    train_end - input_length,
    validation_end
)

X_test, y_test = make_windows(
    validation_end - input_length,
    total_records
)

print("Windows:", len(X_train), len(X_val), len(X_test))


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

    @staticmethod
    def quantile_loss(predictions, targets):
        loss = 0

        for i, quantile in enumerate(quantiles):
            error = targets - predictions[..., i]

            loss += torch.maximum(
                quantile * error,
                (quantile - 1) * error
            ).mean()

        return loss / len(quantiles)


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


def predict(model, x):
    model.eval()

    with torch.no_grad():
        predictions = torch.cat([
            model(x[i:i + 512])
            for i in range(0, len(x), 512)
        ])

    return torch.sort(predictions, dim=-1).values


def train_model(model, model_name, epochs=15):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    best_validation_loss = float("inf")
    best_model_weights = None

    batch_size = 128

    for epoch in range(epochs):
        model.train()

        shuffled_indices = torch.randperm(len(X_train))

        for start in range(0, len(shuffled_indices), batch_size):
            batch_indices = shuffled_indices[
                start:start + batch_size
            ]

            predictions = model(X_train[batch_indices])

            loss = Forecaster.quantile_loss(
                predictions,
                y_train[batch_indices]
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        validation_predictions = predict(model, X_val)

        validation_loss = Forecaster.quantile_loss(
            validation_predictions,
            y_val
        ).item()

        print(
            f"{model_name} | Epoch {epoch + 1}/{epochs} "
            f"| Validation Loss: {validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            best_model_weights = {
                key: value.clone()
                for key, value in model.state_dict().items()
            }

    model.load_state_dict(best_model_weights)

    return model


models = {
    "Transformer": Forecaster(weather_values.shape[1]),
    "RNN": RNNForecaster(weather_values.shape[1]),
    "LSTM": LSTMForecaster(weather_values.shape[1])
}


for model_name, model in models.items():
    print(f"\nTraining {model_name}")

    if model_name == "Transformer":
        training_epochs = 8
    else:
        training_epochs = 15

    models[model_name] = train_model(
        model,
        model_name,
        epochs=training_epochs
    )


temp_mean = mean[temp_indices]
temp_std = std[temp_indices]

actual_temperatures = (
    y_test.numpy() * temp_std[None, None, :]
    + temp_mean[None, None, :]
)

last_known_temperatures = (
    X_test[:, -1, temp_indices].numpy() * temp_std
    + temp_mean
)

persistence = np.repeat(
    last_known_temperatures[:, None, :],
    forecast_length,
    axis=1
)

yesterday = (
    X_test[
        :,
        input_length - 24 + (np.arange(forecast_length) % 24)[:, None],
        temp_indices
    ].numpy()
    * temp_std[None, None, :]
    + temp_mean[None, None, :]
)


def mae(predictions):
    return np.abs(
        predictions - actual_temperatures
    ).mean(axis=(0, 2))


results = {
    "Persistence": mae(persistence),
    "Yesterday": mae(yesterday)
}


for model_name, model in models.items():
    predictions = predict(model, X_test).numpy()[..., 1]

    predictions = (
        predictions * temp_std[None, None, :]
        + temp_mean[None, None, :]
    )

    results[model_name] = mae(predictions)


results = pd.DataFrame(
    results,
    index=np.arange(1, forecast_length + 1)
)

print("\nMean absolute error (deg C) by forecast horizon:")

print(
    results.loc[[1, 6, 12, 24, 48, 72]].round(2)
)

print(
    "\nAverage over all 72 hours:\n",
    results.mean().round(2)
)


torch.save({
    "weights": {
        key: value.cpu()
        for key, value in models["Transformer"].state_dict().items()
    },
    "mean": torch.tensor(mean),
    "std": torch.tensor(std)
}, MODELS_DIR / "transformer_model.pt")


torch.save({
    "weights": {
        key: value.cpu()
        for key, value in models["RNN"].state_dict().items()
    },
    "mean": torch.tensor(mean),
    "std": torch.tensor(std)
}, MODELS_DIR / "rnn_model.pt")


torch.save({
    "weights": {
        key: value.cpu()
        for key, value in models["LSTM"].state_dict().items()
    },
    "mean": torch.tensor(mean),
    "std": torch.tensor(std)
}, MODELS_DIR / "lstm_model.pt")


print("\nAll models saved successfully!")