
# Time-Series Forecasting Using PyTorch

A deep learning project focused on forecasting weather conditions across six cities in Egypt and the UAE. Using historical weather data, the project explores how different neural network architectures learn temporal patterns and predict upcoming weather conditions.

## Forecasting Overview

<img width="959" height="408" alt="image" src="https://github.com/user-attachments/assets/0f191523-a6ed-4fe2-a258-e6ebab7c79bc" />


The models use the previous 96 hours of weather observations to predict the current hour and the following 72 hours, providing a 73-hour forecasting window.

The project focuses on three weather variables:

- Temperature (`temperature_2m`)
- Relative Humidity (`relative_humidity_2m`)
- Surface Pressure (`surface_pressure`)

## Model Architectures

Three deep learning architectures are implemented and compared:

- **Transformer:** Uses attention mechanisms to capture temporal relationships and patterns in sequential weather data.
- **LSTM:** Learns long-term dependencies through its memory mechanism.
- **RNN:** Provides a recurrent baseline for learning sequential patterns.

## Data Source

Historical weather observations are collected through the [Open-Meteo Archive API](https://archive-api.open-meteo.com/v1/archive).

The dataset covers six cities across Egypt and the United Arab Emirates, providing the historical observations used for model training and evaluation.

## Project Structure

```text
TIME-SERIES-USING-PYTORCH/
├── Data/
│   └── weather_6_cities.csv
├── Interface/
│   └── app.py
├── models/
├── Forecaster.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/USERNAME/Time-Series-Using-PyTorch.git
cd Time-Series-Using-PyTorch
```

Create a virtual environment and install dependencies:

```bash
python -m venv env
```

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python -m streamlit run Interface/app.py
```

## Main Technologies

Python, PyTorch, Pandas, NumPy, Plotly, and Streamlit.

## Notes

Trained model checkpoints are not included in the repository. Run `Forecaster.py` to train the models before launching the application.
