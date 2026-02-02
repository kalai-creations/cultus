import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from statsmodels.tsa.arima.model import ARIMA
import shap


data = yf.download("^GSPC", start="2015-01-01", end="2024-01-01")
df = data[['Close']].dropna()
df.head()



scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df)



def create_sequences(data, seq_len=30):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    return np.array(X), np.array(y)

SEQ_LEN = 30
X, y = create_sequences(scaled_data, SEQ_LEN)



train_size = int(0.7 * len(X))
val_size = int(0.15 * len(X))

X_train, y_train = X[:train_size], y[:train_size]
X_val, y_val = X[train_size:train_size+val_size], y[train_size:train_size+val_size]
X_test, y_test = X[train_size+val_size:], y[train_size+val_size:]



class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(TimeSeriesDataset(X_train, y_train), batch_size=32, shuffle=True)
val_loader = DataLoader(TimeSeriesDataset(X_val, y_val), batch_size=32)
test_loader = DataLoader(TimeSeriesDataset(X_test, y_test), batch_size=32)



class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model = LSTMModel()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)



EPOCHS = 20

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0

    for Xb, yb in train_loader:
        optimizer.zero_grad()
        preds = model(Xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss/len(train_loader):.6f}")



model.eval()
preds, actuals = [], []

with torch.no_grad():
    for Xb, yb in test_loader:
        p = model(Xb)
        preds.append(p.numpy())
        actuals.append(yb.numpy())

preds = scaler.inverse_transform(np.vstack(preds))
actuals = scaler.inverse_transform(np.vstack(actuals))

rmse_lstm = np.sqrt(mean_squared_error(actuals, preds))
mae_lstm = mean_absolute_error(actuals, preds)

print("LSTM RMSE:", rmse_lstm)
print("LSTM MAE :", mae_lstm)



train_arima = df.iloc[:train_size+SEQ_LEN]
test_arima = df.iloc[train_size+SEQ_LEN:]

model_arima = ARIMA(train_arima, order=(5,1,0))
arima_fit = model_arima.fit()

forecast = arima_fit.forecast(steps=len(test_arima))

rmse_arima = np.sqrt(mean_squared_error(test_arima, forecast))
mae_arima = mean_absolute_error(test_arima, forecast)

print("ARIMA RMSE:", rmse_arima)
print("ARIMA MAE :", mae_arima)



def model_wrapper(x):
    # SHAP will pass x as (num_samples, SEQ_LEN)
    # Reshape x to (num_samples, SEQ_LEN, 1) for the LSTM model
    x_reshaped = torch.tensor(x, dtype=torch.float32).unsqueeze(-1)
    with torch.no_grad():
        return model(x_reshaped).numpy()

# Reshape background and X_test for SHAP explainer
# Ensure explicit 2D shape using reshape for robustness
background = X_train[:100].reshape(-1, SEQ_LEN)
explainer = shap.KernelExplainer(model_wrapper, background)

shap_values = explainer.shap_values(X_test[:50].reshape(-1, SEQ_LEN))
shap.summary_plot(shap_values, X_test[:50].reshape(-1, SEQ_LEN))



print("MODEL COMPARISON")
print("----------------")
print(f"LSTM  -> RMSE: {rmse_lstm:.2f}, MAE: {mae_lstm:.2f}")
print(f"ARIMA -> RMSE: {rmse_arima:.2f}, MAE: {mae_arima:.2f}")
