import requests
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.linear_model import Lasso

# --- 1. Download Data ---
api_key = "7f9d8f82886e484d8faa589b1d7635bc"
symbol = "NVDA" # using Tesla, JPMorgan, SPY, among others //  havent done DUK yet start there
interval = "1day"
url = f"https://api.twelvedata.com/time_series?symbol={symbol}&interval={interval}&apikey={api_key}&outputsize=5000"

response = requests.get(url)
data = response.json()

if "values" not in data:
    raise Exception("Data fetch failed: " + str(data))
df = pd.DataFrame(data['values'])
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)
for col in ["open","high","low","close","volume"]:
    df[col] = df[col].astype(float)

print(df.head())
#print(df.tail())

# --- 2. Feature Engineering ---
def add_tech_indicators(df):
    df["ma5"] = df["close"].rolling(window=5).mean()
    df["ma10"] = df["close"].rolling(window=10).mean()
    df["rsi14"] = compute_rsi(df["close"], 14)
    df["returns"] = df["close"].pct_change()
    df["vol_ma5"] = df["volume"].rolling(window=5).mean()
    df["high_low_range"] = df["high"] - df["low"]
    df['support'] = df['close'].rolling(window=20).min()
    df['resistance'] = df['close'].rolling(window=20).max()
    return df

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def add_support_resistance(df, n=20):
    df['support'] = df['close'].rolling(window=n).min()
    df['resistance'] = df['close'].rolling(window=n).max()
    return df

df = add_tech_indicators(df)

df['last_close'] = df['close'].shift(1)
df['dist_to_resistance'] = df['close'] - df['resistance']
df['return_5d_mean'] = df['returns'].rolling(window=5).mean()

df['tr0'] = df['high'] - df['low']
df['tr1'] = abs(df['high'] - df['close'].shift(1))
df['tr2'] = abs(df['low'] - df['close'].shift(1))
df['tr'] = df[['tr0', 'tr1', 'tr2']].max(axis=1)

df['atr_5'] = df['tr'].rolling(window=5).mean()
df['atr_14'] = df['tr'].rolling(window=14).mean()
df['atr_21'] = df['tr'].rolling(window=21).mean()
df['atr_30'] = df['tr'].rolling(window=30).mean()

df = df.dropna().reset_index(drop=True)

# --- 3. Create LSTM Windowed Data ---
FEATURE_COLS = [
    'open', 'high', 'low', 'close', 'volume', 'ma5', 'ma10', 'rsi14', 'returns', 'vol_ma5', 'high_low_range', 'support', 'resistance', 'last_close', 'return_5d_mean', 'atr_5', 'atr_14'
]
TARGET_COLS = ['open', 'high', 'low', 'close'] # Predict next candle

def create_lstm_windowed(df, window=15):
    X, y = [], []
    for i in range(len(df) - window):
        features = df.iloc[i:i+window][FEATURE_COLS].values
        # last_close = df.iloc[i+window-1]['close']
        # features[-1, -1] = last_close
        target = df.iloc[i+window][TARGET_COLS].values
        X.append(features)
        y.append(target)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

window_size = 15
X, y = create_lstm_windowed(df, window=window_size)

# --- 4. Train/Test Split (No Shuffle) ---
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# --- 5. Feature Scaling (fit scaler ONLY on train) ---
n_features = X.shape[2]
x_scalers = [StandardScaler() for _ in range(n_features)]
for i in range(n_features):
    X_train[:,:,i] = x_scalers[i].fit_transform(X_train[:,:,i])
    X_test[:,:,i] = x_scalers[i].transform(X_test[:,:,i])

# --- 6. Target Scaling (fit scaler ONLY on train) ---
y_scaler = StandardScaler()
y_train_scaled = y_scaler.fit_transform(y_train)
y_test_scaled = y_scaler.transform(y_test)

# --- 7. Convert to torch tensors ---
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train_scaled, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test_scaled, dtype=torch.float32)

train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)  # NO shuffle for time series

# --- 8. LSTM Model ---
class CandleLSTM(nn.Module):
    def __init__(self, n_features, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # Take output of last time step
        out = self.fc(out)
        return out

model = CandleLSTM(n_features=n_features, hidden_size=64, num_layers=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

# --- 9. Training ---
losses = []
epochs = 60
for epoch in range(epochs):
    model.train()
    batch_losses = []
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        pred = model(batch_X)
        loss = criterion(pred, batch_y)
        loss.backward()
        optimizer.step()
        batch_losses.append(loss.item())
    epoch_loss = np.mean(batch_losses)
    losses.append(epoch_loss)
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.5f}")

plt.figure()
plt.plot(losses)
plt.title("Training Loss (MSE, scaled space)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid()
plt.show()

# --- 10. Evaluation: Inverse transform to real price for comparison ---
model.eval()
with torch.no_grad():
    preds_scaled = model(X_test_t).numpy()
    preds = y_scaler.inverse_transform(preds_scaled)
    y_true = y_scaler.inverse_transform(y_test_t.numpy())

plt.figure(figsize=(14,6))
plt.plot(y_true[:,3], label='Actual Close')
plt.plot(preds[:,3], label='Predicted Close')
plt.legend()
plt.title("LSTM Model: Actual vs Predicted Close Price")
plt.xlabel("Sample")
plt.ylabel("Close Price")
plt.tight_layout()
plt.show()

mse = mean_squared_error(y_true[:,3], preds[:,3])
print(f"LSTM Model MSE (Close): {mse:.4f}")

# --- 11. Baseline (Previous Close) ---
baseline_pred = y_true[:-1,3]
baseline_true = y_true[1:,3]
baseline_mse = mean_squared_error(baseline_true, baseline_pred)
print(f"Baseline MSE (Next=Prev): {baseline_mse:.4f}")

# previous midpoint baseline
prev_open = y_true[:-1, 0]
prev_close = y_true[:-1, 3]
midpoint_pred = (prev_open + prev_close) / 2
midpoint_true = y_true[1:, 3]
midpoint_mse = mean_squared_error(midpoint_true, midpoint_pred)

print(f"Baseline MSE (Next=Prev Midpoint): {midpoint_mse:.4f}")

prev_open_pred = y_true[:-1, 0]
actual_close = y_true[1:, 3]

prev_open_mse = mean_squared_error(actual_close, prev_open_pred)
print(f"Baseline MSE (Next=Prev Open): {prev_open_mse:.4f}")

# Your model
model_up = (preds[1:, 3] > y_true[:-1, 3]).astype(int)
real_up = (y_true[1:, 3] > y_true[:-1, 3]).astype(int)
accuracy = (model_up == real_up).mean()

# Baseline: always guess "up"
baseline_up = np.ones_like(real_up)
baseline_acc = (baseline_up == real_up).mean()

print(f"Model Directional Accuracy: {accuracy:.2%}")
print(f"Baseline (Always Up) Accuracy: {baseline_acc:.2%}")


def permutation_importance(model, X, y_true, y_scaler, feature_names, base_mse=None):
    # X: (n_samples, window, n_features) - in scaled space
    # y_true: (n_samples, n_targets) - real unscaled values
    model.eval()
    n_features = X.shape[2]
    importances = []
    with torch.no_grad():
        preds_scaled = model(torch.tensor(X, dtype=torch.float32)).numpy()
        preds = y_scaler.inverse_transform(preds_scaled)
    if base_mse is None:
        base_mse = mean_squared_error(y_true[:,3], preds[:,3])
    print(f"Base model MSE (Close): {base_mse:.4f}")
    for i in range(n_features):
        X_permuted = X.copy()
        # Shuffle along all windows for each sample
        for t in range(X.shape[1]):
            np.random.shuffle(X_permuted[:, t, i])
        with torch.no_grad():
            preds_p = model(torch.tensor(X_permuted, dtype=torch.float32)).numpy()
            preds_p = y_scaler.inverse_transform(preds_p)
        mse_p = mean_squared_error(y_true[:,3], preds_p[:,3])
        importances.append(mse_p - base_mse)
        print(f"Feature: {feature_names[i]:<15} | ΔMSE: {mse_p - base_mse:8.4f}")
    return importances

importances = permutation_importance(
    model,
    X_test,
    y_true,
    y_scaler,
    FEATURE_COLS
)

plt.figure(figsize=(10,5))
plt.bar(FEATURE_COLS, importances)
plt.title("Permutation Feature Importance (ΔMSE)")
plt.ylabel("Increase in MSE when shuffled")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()





#-------------------------------------------------------- LINEAR REGRESSION ---------------------------------------------------------------------


# Flatten windowed features for LinReg (samples, window*features)
X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat = X_test.reshape(X_test.shape[0], -1)

# Train on scaled data
linreg = LinearRegression()
linreg.fit(X_train_flat, y_train_scaled)

# Predict and inverse transform
preds_scaled = linreg.predict(X_test_flat)
preds = y_scaler.inverse_transform(preds_scaled)
y_true = y_scaler.inverse_transform(y_test_scaled)

# --- Print Metrics (identical to LSTM block) ---

# MSE
mse = mean_squared_error(y_true[:,3], preds[:,3])
print(f"LinReg Model MSE (Close): {mse:.4f}")

# Baselines
baseline_pred = y_true[:-1,3]
baseline_true = y_true[1:,3]
baseline_mse = mean_squared_error(baseline_true, baseline_pred)
print(f"Baseline MSE (Next=Prev): {baseline_mse:.4f}")

prev_open_pred = y_true[:-1, 0]
prev_open_mse = mean_squared_error(baseline_true, prev_open_pred)
print(f"Baseline MSE (Next=Prev Open): {prev_open_mse:.4f}")

midpoint_pred = (y_true[:-1, 0] + y_true[:-1, 3]) / 2
midpoint_mse = mean_squared_error(baseline_true, midpoint_pred)
print(f"Baseline MSE (Next=Prev Midpoint): {midpoint_mse:.4f}")

# Directional Accuracy
model_up = (preds[1:, 3] > y_true[:-1, 3]).astype(int)
real_up = (y_true[1:, 3] > y_true[:-1, 3]).astype(int)
accuracy = (model_up == real_up).mean()
baseline_up = np.ones_like(real_up)
baseline_acc = (baseline_up == real_up).mean()
print(f"Model Directional Accuracy: {accuracy:.2%}")
print(f"Baseline (Always Up) Accuracy: {baseline_acc:.2%}")

# --- Permutation Feature Importance ---
def permutation_importance_sklearn(model, X, y_true, y_scaler, feature_names, base_mse=None):
    n_features = X.shape[2]
    importances = []
    # Predict base
    preds_scaled = model.predict(X.reshape(X.shape[0], -1))
    preds = y_scaler.inverse_transform(preds_scaled)
    if base_mse is None:
        base_mse = mean_squared_error(y_true[:,3], preds[:,3])
    print(f"Base model MSE (Close): {base_mse:.4f}")
    for i in range(n_features):
        X_permuted = X.copy()
        for t in range(X.shape[1]):
            np.random.shuffle(X_permuted[:, t, i])
        preds_p_scaled = model.predict(X_permuted.reshape(X_permuted.shape[0], -1))
        preds_p = y_scaler.inverse_transform(preds_p_scaled)
        mse_p = mean_squared_error(y_true[:,3], preds_p[:,3])
        importances.append(mse_p - base_mse)
        print(f"Feature: {feature_names[i]:<15} | ΔMSE: {mse_p - base_mse:8.4f}")
    return importances

importances_linreg = permutation_importance_sklearn(
    linreg, X_test, y_true, y_scaler, FEATURE_COLS
)

plt.figure(figsize=(10,5))
plt.bar(FEATURE_COLS, importances_linreg)
plt.title("Permutation Feature Importance (ΔMSE) - LinReg")
plt.ylabel("Increase in MSE when shuffled")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(14,6))
plt.plot(y_true[:,3], label='Actual Close')
plt.plot(preds[:,3], label='LinReg Predicted Close')
plt.legend()
plt.title("LinReg Model: Actual vs Predicted Close Price")
plt.xlabel("Sample")
plt.ylabel("Close Price")
plt.tight_layout()
plt.show()




#-----------------------------------------------------RANDOM FOREST REGRESSOR ---------------------------------------------------------------

X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat = X_test.reshape(X_test.shape[0], -1)

# Train Random Forest (on scaled targets for fair comparison)
rf = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
rf.fit(X_train_flat, y_train_scaled)

# Predict and inverse transform
preds_scaled = rf.predict(X_test_flat)
preds = y_scaler.inverse_transform(preds_scaled)
y_true = y_scaler.inverse_transform(y_test_scaled)

# --- Print Metrics (same as LSTM & LinReg) ---

# MSE
mse = mean_squared_error(y_true[:,3], preds[:,3])
print(f"Random Forest Model MSE (Close): {mse:.4f}")

# Baselines
baseline_pred = y_true[:-1,3]
baseline_true = y_true[1:,3]
baseline_mse = mean_squared_error(baseline_true, baseline_pred)
print(f"Baseline MSE (Next=Prev): {baseline_mse:.4f}")

prev_open_pred = y_true[:-1, 0]
prev_open_mse = mean_squared_error(baseline_true, prev_open_pred)
print(f"Baseline MSE (Next=Prev Open): {prev_open_mse:.4f}")

midpoint_pred = (y_true[:-1, 0] + y_true[:-1, 3]) / 2
midpoint_mse = mean_squared_error(baseline_true, midpoint_pred)
print(f"Baseline MSE (Next=Prev Midpoint): {midpoint_mse:.4f}")

# Directional Accuracy
model_up = (preds[1:, 3] > y_true[:-1, 3]).astype(int)
real_up = (y_true[1:, 3] > y_true[:-1, 3]).astype(int)
accuracy = (model_up == real_up).mean()
baseline_up = np.ones_like(real_up)
baseline_acc = (baseline_up == real_up).mean()
print(f"Model Directional Accuracy: {accuracy:.2%}")
print(f"Baseline (Always Up) Accuracy: {baseline_acc:.2%}")

importances_rf = permutation_importance_sklearn(
    rf, X_test, y_true, y_scaler, FEATURE_COLS
)

plt.figure(figsize=(10,5))
plt.bar(FEATURE_COLS, importances_rf)
plt.title("Permutation Feature Importance (ΔMSE) - Random Forest")
plt.ylabel("Increase in MSE when shuffled")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


plt.figure(figsize=(14,6))
plt.plot(y_true[:,3], label='Actual Close')
plt.plot(preds[:,3], label='RandomForest Predicted Close')
plt.legend()
plt.title("RandomForest Model: Actual vs Predicted Close Price")
plt.xlabel("Sample")
plt.ylabel("Close Price")
plt.tight_layout()
plt.show()


# ---------------------------------------------------XGBOOST CLASSIFIER -------------------------------------------------------------------

# Flatten windowed features for XGBoost
X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat = X_test.reshape(X_test.shape[0], -1)

# Train XGBoost (on scaled targets)
xgb_model = xgb.XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.1, random_state=42, tree_method="auto", n_jobs=-1)
xgb_model.fit(X_train_flat, y_train_scaled)

# Predict and inverse transform
preds_scaled = xgb_model.predict(X_test_flat)
# If output is 2D (n_samples, n_targets), great. If 1D, reshape:
if preds_scaled.ndim == 1:
    preds_scaled = preds_scaled.reshape(-1, y_train_scaled.shape[1])
preds = y_scaler.inverse_transform(preds_scaled)
y_true = y_scaler.inverse_transform(y_test_scaled)

# --- Print Metrics (same as LSTM & LinReg & RF) ---

# MSE
mse = mean_squared_error(y_true[:,3], preds[:,3])
print(f"XGBoost Model MSE (Close): {mse:.4f}")

# Baselines
baseline_pred = y_true[:-1,3]
baseline_true = y_true[1:,3]
baseline_mse = mean_squared_error(baseline_true, baseline_pred)
print(f"Baseline MSE (Next=Prev): {baseline_mse:.4f}")

prev_open_pred = y_true[:-1, 0]
prev_open_mse = mean_squared_error(baseline_true, prev_open_pred)
print(f"Baseline MSE (Next=Prev Open): {prev_open_mse:.4f}")

midpoint_pred = (y_true[:-1, 0] + y_true[:-1, 3]) / 2
midpoint_mse = mean_squared_error(baseline_true, midpoint_pred)
print(f"Baseline MSE (Next=Prev Midpoint): {midpoint_mse:.4f}")

# Directional Accuracy
model_up = (preds[1:, 3] > y_true[:-1, 3]).astype(int)
real_up = (y_true[1:, 3] > y_true[:-1, 3]).astype(int)
accuracy = (model_up == real_up).mean()
baseline_up = np.ones_like(real_up)
baseline_acc = (baseline_up == real_up).mean()
print(f"Model Directional Accuracy: {accuracy:.2%}")
print(f"Baseline (Always Up) Accuracy: {baseline_acc:.2%}")

# --- Permutation Feature Importance ---
# (Use the same permutation_importance_sklearn function as RF & LinReg)
importances_xgb = permutation_importance_sklearn(
    xgb_model, X_test, y_true, y_scaler, FEATURE_COLS
)

plt.figure(figsize=(10,5))
plt.bar(FEATURE_COLS, importances_xgb)
plt.title("Permutation Feature Importance (ΔMSE) - XGBoost")
plt.ylabel("Increase in MSE when shuffled")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(14,6))
plt.plot(y_true[:,3], label='Actual Close')
plt.plot(preds[:,3], label='XGBoost Predicted Close')
plt.legend()
plt.title("XGBoost Model: Actual vs Predicted Close Price")
plt.xlabel("Sample")
plt.ylabel("Close Price")
plt.tight_layout()
plt.show()



# ----------------------------------------------------------------LASSO REGRESSION----------------------------------------------------------


X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat = X_test.reshape(X_test.shape[0], -1)

# Train Lasso Regression (on scaled targets)
lasso = Lasso(alpha=0.01, max_iter=5000, random_state=42)
lasso.fit(X_train_flat, y_train_scaled)

# Predict and inverse transform
preds_scaled = lasso.predict(X_test_flat)
# If output is 1D, reshape to (n_samples, n_targets)
if preds_scaled.ndim == 1:
    preds_scaled = preds_scaled.reshape(-1, y_train_scaled.shape[1])
preds = y_scaler.inverse_transform(preds_scaled)
y_true = y_scaler.inverse_transform(y_test_scaled)

# --- Print Metrics (same as all other models) ---

# MSE
mse = mean_squared_error(y_true[:,3], preds[:,3])
print(f"Lasso Regression Model MSE (Close): {mse:.4f}")

# Baselines
baseline_pred = y_true[:-1,3]
baseline_true = y_true[1:,3]
baseline_mse = mean_squared_error(baseline_true, baseline_pred)
print(f"Baseline MSE (Next=Prev): {baseline_mse:.4f}")

prev_open_pred = y_true[:-1, 0]
prev_open_mse = mean_squared_error(baseline_true, prev_open_pred)
print(f"Baseline MSE (Next=Prev Open): {prev_open_mse:.4f}")

midpoint_pred = (y_true[:-1, 0] + y_true[:-1, 3]) / 2
midpoint_mse = mean_squared_error(baseline_true, midpoint_pred)
print(f"Baseline MSE (Next=Prev Midpoint): {midpoint_mse:.4f}")

# Directional Accuracy
model_up = (preds[1:, 3] > y_true[:-1, 3]).astype(int)
real_up = (y_true[1:, 3] > y_true[:-1, 3]).astype(int)
accuracy = (model_up == real_up).mean()
baseline_up = np.ones_like(real_up)
baseline_acc = (baseline_up == real_up).mean()
print(f"Model Directional Accuracy: {accuracy:.2%}")
print(f"Baseline (Always Up) Accuracy: {baseline_acc:.2%}")

# --- Permutation Feature Importance ---
importances_lasso = permutation_importance_sklearn(
    lasso, X_test, y_true, y_scaler, FEATURE_COLS
)

plt.figure(figsize=(10,5))
plt.bar(FEATURE_COLS, importances_lasso)
plt.title("Permutation Feature Importance (ΔMSE) - Lasso Regression")
plt.ylabel("Increase in MSE when shuffled")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(14,6))
plt.plot(y_true[:,3], label='Actual Close')
plt.plot(preds[:,3], label='LassoReg Predicted Close')
plt.legend()
plt.title("LassoReg Model: Actual vs Predicted Close Price")
plt.xlabel("Sample")
plt.ylabel("Close Price")
plt.tight_layout()
plt.show()
