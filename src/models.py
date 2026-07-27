"""Models for battery RUL regression: Random Forest baseline + LSTM sequence model.

The LSTM consumes a short window of consecutive discharge cycles (capacity fade
is a slow trajectory, so recent history is informative) and predicts Remaining
Useful Life. MC-Dropout supplies epistemic uncertainty; it is later calibrated
conformally (see evaluate.py).
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor

WINDOW = 5           # discharge cycles per LSTM input window
LSTM_HIDDEN = 32
LSTM_DROPOUT = 0.2
EPOCHS = 300
LR = 5e-3
SEED = 42


def train_random_forest(X: np.ndarray, y: np.ndarray) -> RandomForestRegressor:
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                               n_jobs=-1, random_state=SEED)
    rf.fit(X, y)
    return rf


def make_windows(X: np.ndarray, y: np.ndarray, window: int = WINDOW):
    """Sliding windows over one cell's ordered cycles -> (n, window, n_feat), (n,)."""
    xs, ys = [], []
    for end in range(window, len(X) + 1):
        xs.append(X[end - window:end])
        ys.append(y[end - 1])
    if not xs:
        return np.empty((0, window, X.shape[1]), np.float32), np.empty((0,), np.float32)
    return np.asarray(xs, np.float32), np.asarray(ys, np.float32)


class LSTMRegressor(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.lstm = nn.LSTM(n_features, LSTM_HIDDEN, batch_first=True)
        self.drop = nn.Dropout(LSTM_DROPOUT)
        self.head = nn.Sequential(nn.Linear(LSTM_HIDDEN, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1, :])).squeeze(-1)


BATCH_SIZE = 64


def train_lstm(x_tr, y_tr, x_val, y_val, y_scale: float):
    """Train with mini-batch SGD and early stopping on validation RMSE.

    Mini-batching matters here: with full-batch updates on a small, low-variance
    target the network collapses to predicting the global mean. Targets are
    divided by `y_scale` so the loss is well-conditioned.
    """
    torch.manual_seed(SEED)
    model = LSTMRegressor(x_tr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    Xt = torch.tensor(x_tr); yt = torch.tensor(y_tr / y_scale)
    Xv = torch.tensor(x_val); yv = torch.tensor(y_val / y_scale)
    n = len(Xt)
    rng = np.random.default_rng(SEED)

    best, best_state, patience = float("inf"), None, 0
    for _ in range(EPOCHS):
        model.train()
        for b in np.array_split(rng.permutation(n), max(1, n // BATCH_SIZE)):
            opt.zero_grad()
            loss_fn(model(Xt[b]), yt[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(loss_fn(model(Xv), yv))
        if v < best - 1e-6:
            best, best_state, patience = v, {k: p.clone() for k, p in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 30:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model


def predict_lstm(model, x, y_scale: float) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return y_scale * model(torch.tensor(x.astype(np.float32))).numpy()


def mc_dropout_predict(model, x, y_scale: float, n: int = 50, seed: int = SEED):
    """Epistemic uncertainty via MC-Dropout: keep dropout on, sample n passes.
    Returns (mean, std) in RUL cycles."""
    torch.manual_seed(seed)
    model.train()          # dropout active; no batch-norm in this model
    xs = torch.tensor(x.astype(np.float32))
    with torch.no_grad():
        samples = np.stack([y_scale * model(xs).numpy() for _ in range(n)])
    model.eval()
    return samples.mean(0), samples.std(0)
