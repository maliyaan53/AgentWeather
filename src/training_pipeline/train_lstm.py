import pandas as pd
import numpy as np
import joblib
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler


TARGET_COLUMNS = [
    "target_temperature_c_24h",
    "target_humidity_pct_24h",
    "target_wind_speed_ms_24h",
    "target_rain_1h_mm_24h",
    "target_aqi_24h",
    "target_uvi_24h",
]

METRIC_NAMES = [
    "temperature",
    "humidity",
    "wind_speed",
    "rain",
    "aqi",
    "uvi",
]

FEATURE_EXCLUDE = ["timestamp", "dominant_pollutant"] + TARGET_COLUMNS
SEQUENCE_LENGTH = 24
EPOCHS = 50
BATCH_SIZE = 32
HIDDEN_SIZE = 64
NUM_LAYERS = 2
LEARNING_RATE = 0.001


class WeatherLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(WeatherLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out


def create_sequences(X, y, seq_length):
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_length):
        X_seq.append(X[i:i + seq_length])
        y_seq.append(y[i + seq_length])
    return np.array(X_seq), np.array(y_seq)


def prepare_features(df):
    feature_cols = [c for c in df.columns if c not in FEATURE_EXCLUDE]
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    X = df[numeric_cols].fillna(df[numeric_cols].median()).values
    return X, numeric_cols


def train_lstm():
    data_path = os.path.join("data", "processed", "features_historical.parquet")
    df = pd.read_parquet(data_path)
    print(f"Loaded {len(df)} rows")

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    print(f"Train: {len(train_df)} rows, Test: {len(test_df)} rows")

    X_train_raw, feature_cols = prepare_features(train_df)
    X_test_raw, _ = prepare_features(test_df)

    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train_raw)
    X_test_scaled = scaler_X.transform(X_test_raw)

    os.makedirs("models", exist_ok=True)
    results = {}

    print(f"\nUsing sequence length: {SEQUENCE_LENGTH}")
    print(f"Features: {len(feature_cols)}")
    print(f"Epochs: {EPOCHS}\n")

    print("--- LSTM Results ---")
    for target, name in zip(TARGET_COLUMNS, METRIC_NAMES):
        y_train = train_df[target].fillna(train_df[target].median()).values
        y_test = test_df[target].fillna(test_df[target].median()).values

        scaler_y = StandardScaler()
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
        y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()

        X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, SEQUENCE_LENGTH)
        X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test_scaled, SEQUENCE_LENGTH)

        X_train_t = torch.FloatTensor(X_train_seq)
        y_train_t = torch.FloatTensor(y_train_seq)
        X_test_t = torch.FloatTensor(X_test_seq)

        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)

        model = WeatherLSTM(
            input_size=len(feature_cols),
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            output_size=1,
        )

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

        model.train()
        for epoch in range(EPOCHS):
            epoch_loss = 0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                output = model(X_batch).squeeze()
                loss = criterion(output, y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

        model.eval()
        with torch.no_grad():
            preds_scaled = model(X_test_t).squeeze().numpy()

        preds = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
        y_actual = scaler_y.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()

        rmse = np.sqrt(np.mean((y_actual - preds) ** 2))
        mae = np.mean(np.abs(y_actual - preds))
        ss_res = np.sum((y_actual - preds) ** 2)
        ss_tot = np.sum((y_actual - np.mean(y_actual)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

        results[name] = {"rmse": rmse, "mae": mae, "r2": r2}
        print(f"{name:>15}: RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}")

        torch.save(model.state_dict(), os.path.join("models", f"lstm_{name}.pth"))
        joblib.dump(scaler_y, os.path.join("models", f"lstm_scaler_y_{name}.pkl"))

    joblib.dump(scaler_X, os.path.join("models", "lstm_scaler_X.pkl"))
    joblib.dump(feature_cols, os.path.join("models", "lstm_feature_cols.pkl"))
    joblib.dump(results, os.path.join("models", "lstm_results.pkl"))
    print(f"\nModels saved to models/ ({len(METRIC_NAMES)} LSTM models)")

    return results


if __name__ == "__main__":
    train_lstm()