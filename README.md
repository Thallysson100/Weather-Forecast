# Weather Prediction (in-progress)

Short TensorFlow-based time-series project for multi-step weather prediction using local observational data.

**Project purpose:** Train and compare several models (Dense, Conv1D, LSTM, autoregressive LSTM) to forecast multiple weather features.

**Contents**
- `train.ipynb` — main notebook with data preprocessing, windowing, model definitions, training and evaluation.
- `weather_data.csv` — source dataset used for training and evaluation. It was obtained from [Open-Meteo](https://open-meteo.com/) and corresponds of hourly weather data from Alfenas (Brazil) from 01/01/2025 to 04/04/2026.

**Requirements**
- Python 3.9+ recommended
- Key packages: pandas, numpy, matplotlib, seaborn, tensorflow
- Install with: `pip install pandas numpy matplotlib seaborn tensorflow`

**Quick start**
1. Open the notebook: [train.ipynb](train.ipynb)
2. Ensure `weather_data.csv` is in the same folder.
3. Install dependencies (see Requirements).
4. Run cells sequentially: data loading → preprocessing → window generation → model training.

**What the notebook does**
- Loads and preprocesses the dataset (converts wind to vector components, encodes time-of-day/seasonality).
- Standardizes features using train set statistics.
- Builds `WindowGenerator` to create supervised time windows.
- Trains and evaluates multiple models (Dense, Conv1D, LSTM, autoregressive feedback LSTM).
- Plots performance and example predictions for selected features.

**How to train**
- Open `train.ipynb` and run model cells. Training is controlled by `MAX_EPOCHS` and early stopping in the notebook.


