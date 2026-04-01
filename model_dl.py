"""
Deep learning vote model — Colombia 2026 elections.

Unit of analysis: candidate × municipality × week
(one row = one candidate's digital presence in one city during one week)

Formula:
    Vote_support(candidate, municipality, week) =
        f(electoral_characteristics + digital_characteristics + demographic_characteristics)

Feature groups:
    electoral:    avg_sentiment, pct_positive, pct_negative, polarization_index
    digital:      avg_engagement_rate, n_mentions (normalized), narrative_diversity
    demographic:  municipality (label-encoded)

polarization_index = Var(sentiment_score) for all comments mentioning the candidate
    in that municipality × week. High variance means divided opinions (truly polarizing
    figure). Low variance + positive mean = consensus support.

Synthetic target (placeholder until real vote/polling data is available):
    support = sigmoid(2.5*avg_sentiment + 0.4*log(1+n_mentions) − 0.6*polarization + ε)
    ε ~ N(0, 0.1)
    Rationale: positive sentiment drives support; more mentions signal relevance
    (even if noisy); high polarization introduces uncertainty.

Two models:
    1. Autoencoder (8→6→2→6→8): unsupervised compression for visualization
       — lets you see which candidates occupy similar "digital profiles"
    2. VoteNet MLP (8→12→6→1 sigmoid): predicts electoral support score

Usage:
    from model_dl import build_features, train_autoencoder, train_votenet, predict_support
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ── Feature engineering ───────────────────────────────────────────────────────

FEATURE_COLS = [
    "avg_sentiment",       # electoral: direction of opinion
    "pct_positive",        # electoral: share of enthusiastic support
    "pct_negative",        # electoral: share of active opposition
    "polarization_index",  # electoral: variance of opinions (divisiveness)
    "avg_engagement_rate", # digital: reach/propagation of the discourse
    "n_mentions_norm",     # digital: volume of conversation (normalized)
    "narrative_diversity", # digital: breadth of topics associated with candidate
    "municipality_code",   # demographic: structural city-level differences
]


def build_features(
    candidate_model_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Prepare feature matrix X and synthetic vote support target y from the
    candidate × municipality × period model.

    Parameters
    ----------
    candidate_model_df : output of model.build_candidate_model()

    Returns
    -------
    X       : scaled feature array  (n_rows × 8)
    y       : synthetic support score (n_rows,)  — placeholder for real polling data
    scaler  : fitted StandardScaler
    """
    df = candidate_model_df.copy()
    if df.empty:
        raise ValueError("candidate_model_df is empty — no candidate mentions in the data yet.")

    # Demographic: encode municipality
    le = LabelEncoder()
    df["municipality_code"] = le.fit_transform(df["municipality"])

    # Normalize mention count to [0, 1] within the dataset
    max_mentions = df["n_mentions"].max() or 1
    df["n_mentions_norm"] = df["n_mentions"] / max_mentions

    X_raw = df[FEATURE_COLS].fillna(0).values.astype(np.float32)

    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw).astype(np.float32)

    # Synthetic target — to be replaced with actual polling/electoral data
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 0.1, len(df)).astype(np.float32)
    raw_score = (
        2.5  * df["avg_sentiment"].values
        + 0.4  * np.log1p(df["n_mentions"].values)
        - 0.6  * df["polarization_index"].values
        + noise
    )
    y = (1 / (1 + np.exp(-raw_score))).astype(np.float32)   # sigmoid → [0, 1]

    return X, y, scaler


# ── Model 1: Autoencoder ──────────────────────────────────────────────────────

class Autoencoder(nn.Module):
    """
    Small symmetric autoencoder.
    Compresses 8 electoral features into a 2D latent space for visualization.

    Use case: see which candidates have similar digital profiles across municipalities.
    Architecture:  8 → 6 → 2  (encoder)  /  2 → 6 → 8  (decoder)
    Loss: MSE reconstruction error.
    """

    def __init__(self, input_dim: int = 8, latent_dim: int = 2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 6),
            nn.ReLU(),
            nn.Linear(6, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 6),
            nn.ReLU(),
            nn.Linear(6, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def encode(self, x):
        return self.encoder(x)


def train_autoencoder(
    X: np.ndarray,
    epochs: int = 60,
    lr: float = 1e-3,
    batch_size: int = 32,
) -> tuple["Autoencoder", list[float]]:
    model = Autoencoder(input_dim=X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=batch_size, shuffle=True)

    history = []
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        for (batch,) in loader:
            recon = model(batch)
            loss = criterion(recon, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch)
        history.append(epoch_loss / len(X))

    return model, history


# ── Model 2: VoteNet (MLP) ────────────────────────────────────────────────────

class VoteNet(nn.Module):
    """
    MLP vote support predictor.

    Predicts: support score in [0, 1] for a specific candidate in a specific
    municipality during a specific week, given their digital footprint.

    Architecture: 8 → 12 → 6 → 1 (sigmoid)
    Loss: MSE against synthetic (or future real) support target.
    """

    def __init__(self, input_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 12),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(12, 6),
            nn.ReLU(),
            nn.Linear(6, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_votenet(
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 80,
    lr: float = 1e-3,
    batch_size: int = 32,
) -> tuple["VoteNet", list[float]]:
    model = VoteNet(input_dim=X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
        batch_size=batch_size, shuffle=True
    )

    history = []
    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        for xb, yb in loader:
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
        history.append(epoch_loss / len(X))

    return model, history


# ── Inference ─────────────────────────────────────────────────────────────────

def predict_support(model: VoteNet, X: np.ndarray) -> np.ndarray:
    """Return predicted support scores [0, 1] for each row in X."""
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X)).numpy()


def get_latent(ae: Autoencoder, X: np.ndarray) -> np.ndarray:
    """Return 2D latent vectors from the autoencoder encoder."""
    ae.eval()
    with torch.no_grad():
        return ae.encode(torch.from_numpy(X)).numpy()
