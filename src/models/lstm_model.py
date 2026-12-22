"""
LSTM forecasting for EMS incidents.

Sequence-to-one architecture with optional self-attention.
Supports daily-citywide and hourly-by-borough granularities.
Auto-detects MPS/CUDA/CPU.
"""
import argparse
import json

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from config.logging_config import setup_logging
from config.settings import (
    CITY,
    LSTM_BATCH_SIZE_DAILY,
    LSTM_BATCH_SIZE_HOURLY,
    LSTM_DROPOUT,
    LSTM_HIDDEN_SIZE,
    LSTM_LR,
    LSTM_MAX_EPOCHS_DAILY,
    LSTM_MAX_EPOCHS_HOURLY,
    LSTM_NUM_LAYERS,
    LSTM_PATIENCE,
    LSTM_SEQ_LEN_DAILY,
    LSTM_SEQ_LEN_HOURLY,
    RANDOM_SEED,
    city_paths,
)
from src.models.splits import split_daily, split_hourly

logger = setup_logging("models.lstm")

NON_FEATURE_COLS = {
    "date",
    "hour",
    "incident_count",
    "borough",
    "borough_cat",
    "avg_dispatch_seconds",
    "avg_response_seconds",
    "severity_1_count",
    "severity_2_count",
    "severity_3_count",
    "severity_4_count",
    "severity_5_count",
    "severity_6_count",
    "severity_7_count",
    "severity_8_count",
    "severity_9_count",
}


def _get_device() -> torch.device:
    """Auto-detect best available device."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _seed_everything(seed: int) -> None:
    """Set seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Attention(nn.Module):
    """Simple additive attention over LSTM time steps."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, lstm_output: torch.Tensor) -> torch.Tensor:
        # lstm_output: (batch, seq_len, hidden)
        scores = self.attn(lstm_output).squeeze(-1)  # (batch, seq_len)
        weights = torch.softmax(scores, dim=1)  # (batch, seq_len)
        context = torch.bmm(weights.unsqueeze(1), lstm_output).squeeze(1)  # (batch, hidden)
        return context


class EMS_LSTM(nn.Module):
    """LSTM with attention for EMS incident forecasting."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        use_attention: bool = True,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.use_attention = use_attention
        if use_attention:
            self.attention = Attention(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden)
        if self.use_attention:
            context = self.attention(lstm_out)  # (batch, hidden)
        else:
            context = lstm_out[:, -1, :]  # Last time step
        out = self.dropout(context)
        return self.fc(out).squeeze(-1)  # (batch,)


def _create_sequences(
    X: np.ndarray, y: np.ndarray, seq_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding window sequences for LSTM input."""
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len : i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)


def train_daily_lstm(city: str | None = None) -> None:
    """Train LSTM on daily citywide features."""
    city = city or CITY
    paths = city_paths(city)
    model_dir = paths["results_dir"] / "models" / "lstm"
    model_dir.mkdir(parents=True, exist_ok=True)
    _seed_everything(RANDOM_SEED)
    device = _get_device()
    logger.info(f"Training daily LSTM on {device} for city={city}...")

    df = pl.read_parquet(paths["processed_dir"] / "features_daily_citywide.parquet")
    pdf = df.to_pandas()

    feature_cols = [
        c for c in pdf.columns
        if c not in NON_FEATURE_COLS
        and pdf[c].dtype in ["float64", "int64", "bool", "int32", "float32"]
    ]
    target_col = "incident_count"

    # Split
    splits = split_daily(pdf, city=city)
    train_df = splits["train"].copy()
    val_df = splits["val"].copy()
    test_df = splits["test"].copy()

    # Drop rows with NaN target, fill NaN features with training median
    train_mask = train_df[target_col].notna()
    train_df = train_df[train_mask].copy()
    train_medians = train_df[feature_cols].median()
    for split_df in [train_df, val_df, test_df]:
        split_df.drop(split_df[~split_df[target_col].notna()].index, inplace=True)
        split_df[feature_cols] = split_df[feature_cols].fillna(train_medians)

    logger.info(
        f"Samples — Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}"
    )

    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols].values)
    y_train = train_df[target_col].values.astype(np.float32)

    # Scale target too for better LSTM training
    y_mean, y_std = y_train.mean(), y_train.std()
    y_train_scaled = (y_train - y_mean) / y_std

    X_val = scaler.transform(val_df[feature_cols].values)
    y_val = val_df[target_col].values.astype(np.float32)
    y_val_scaled = (y_val - y_mean) / y_std

    X_test = scaler.transform(test_df[feature_cols].values)
    y_test = test_df[target_col].values.astype(np.float32)

    # Create sequences
    seq_len = LSTM_SEQ_LEN_DAILY
    # For train: use all training data as one contiguous series
    X_train_seq, y_train_seq = _create_sequences(X_train, y_train_scaled, seq_len)
    X_val_seq, y_val_seq = _create_sequences(
        np.vstack([X_train[-seq_len:], X_val]),
        np.concatenate([y_train_scaled[-seq_len:], y_val_scaled]),
        seq_len,
    )
    X_test_seq, y_test_seq_scaled = _create_sequences(
        np.vstack([X_val[-seq_len:], X_test]),
        np.concatenate([(y_val - y_mean) / y_std, (y_test - y_mean) / y_std]),
        seq_len,
    )

    logger.info(
        f"Sequences — Train: {len(X_train_seq):,} | "
        f"Val: {len(X_val_seq):,} | Test: {len(X_test_seq):,}"
    )

    # DataLoaders
    train_loader = DataLoader(
        TensorDataset(
            torch.FloatTensor(X_train_seq),
            torch.FloatTensor(y_train_seq),
        ),
        batch_size=LSTM_BATCH_SIZE_DAILY,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.FloatTensor(X_val_seq),
            torch.FloatTensor(y_val_seq),
        ),
        batch_size=LSTM_BATCH_SIZE_DAILY,
        shuffle=False,
    )

    # Model
    model = EMS_LSTM(
        input_size=len(feature_cols),
        hidden_size=LSTM_HIDDEN_SIZE,
        num_layers=LSTM_NUM_LAYERS,
        dropout=LSTM_DROPOUT,
        use_attention=True,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LSTM_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )
    criterion = nn.MSELoss()

    # Training loop
    best_val_loss = float("inf")
    patience_counter = 0
    training_curves = []

    for epoch in tqdm(range(LSTM_MAX_EPOCHS_DAILY), desc="LSTM Daily"):
        # Train
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # Validate
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        scheduler.step(val_loss)

        training_curves.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), model_dir / "daily_model.pt")
        else:
            patience_counter += 1

        if patience_counter >= LSTM_PATIENCE:
            logger.info(f"Early stopping at epoch {epoch + 1}")
            break

        if (epoch + 1) % 20 == 0:
            logger.info(
                f"Epoch {epoch + 1}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}"
            )

    # Save training curves
    with open(model_dir / "daily_training_curves.json", "w") as f:
        json.dump(training_curves, f, indent=2)

    # Load best model and predict on test set
    model.load_state_dict(torch.load(model_dir / "daily_model.pt", weights_only=True))
    model.eval()

    X_test_tensor = torch.FloatTensor(X_test_seq).to(device)
    with torch.no_grad():
        test_pred_scaled = model(X_test_tensor).cpu().numpy()

    # Inverse scale predictions
    test_pred = test_pred_scaled * y_std + y_mean
    y_test_actual = y_test_seq_scaled * y_std + y_mean

    # Align dates (test_df dates offset by seq_len due to val prepend)
    test_dates = test_df["date"].values[: len(test_pred)]

    pd.DataFrame({
        "date": test_dates,
        "y_true": y_test_actual,
        "y_pred": test_pred,
    }).to_csv(model_dir / "daily_test_predictions.csv", index=False)

    # Save config
    config = {
        "hidden_size": LSTM_HIDDEN_SIZE,
        "num_layers": LSTM_NUM_LAYERS,
        "dropout": LSTM_DROPOUT,
        "seq_len": seq_len,
        "n_features": len(feature_cols),
        "use_attention": True,
        "best_epoch": len(training_curves) - patience_counter,
        "best_val_loss": round(best_val_loss, 6),
        "device": str(device),
    }
    with open(model_dir / "daily_config.json", "w") as f:
        json.dump(config, f, indent=2)

    logger.info(f"Daily LSTM saved to {model_dir}")
    logger.info(f"Best val loss: {best_val_loss:.6f} at epoch {config['best_epoch']}")


def train_hourly_lstm(city: str | None = None) -> None:
    """Train global LSTM on hourly by-borough features."""
    city = city or CITY
    paths = city_paths(city)
    model_dir = paths["results_dir"] / "models" / "lstm"
    model_dir.mkdir(parents=True, exist_ok=True)
    _seed_everything(RANDOM_SEED)
    device = _get_device()
    logger.info(f"Training hourly LSTM on {device} for city={city}...")

    df = pl.read_parquet(paths["processed_dir"] / "features_hourly_geo.parquet")
    pdf = df.to_pandas()

    # One-hot encode borough
    borough_dummies = pd.get_dummies(pdf["borough"], prefix="borough", drop_first=False)
    pdf = pd.concat([pdf, borough_dummies], axis=1)

    feature_cols = [
        c for c in pdf.columns
        if c not in NON_FEATURE_COLS
        and pdf[c].dtype in ["float64", "int64", "bool", "int32", "float32", "uint8"]
    ]
    target_col = "incident_count"

    logger.info(f"Features: {len(feature_cols)} columns")

    # Split
    splits = split_hourly(pdf, city=city)

    # Process per-borough sequences then combine
    all_train_X, all_train_y = [], []
    all_val_X, all_val_y = [], []
    all_test_X, all_test_y = [], []
    test_meta = []  # (hour, borough) for output

    seq_len = LSTM_SEQ_LEN_HOURLY
    boroughs = pdf["borough"].unique()

    # Scale features on full training data
    train_all = splits["train"].copy()
    mask = train_all[target_col].notna() & train_all[feature_cols].notna().all(axis=1)
    train_all = train_all[mask]

    scaler = StandardScaler()
    scaler.fit(train_all[feature_cols].values)

    y_mean = train_all[target_col].mean()
    y_std = train_all[target_col].std()

    for borough in boroughs:
        train_b = splits["train"][splits["train"]["borough"] == borough].copy()
        val_b = splits["val"][splits["val"]["borough"] == borough].copy()
        test_b = splits["test"][splits["test"]["borough"] == borough].copy()

        # Drop NaN
        for d in [train_b, val_b, test_b]:
            m = d[target_col].notna() & d[feature_cols].notna().all(axis=1)
            d.drop(d[~m].index, inplace=True)

        X_tr = scaler.transform(train_b[feature_cols].values).astype(np.float32)
        y_tr = ((train_b[target_col].values - y_mean) / y_std).astype(np.float32)
        X_v = scaler.transform(val_b[feature_cols].values).astype(np.float32)
        y_v = ((val_b[target_col].values - y_mean) / y_std).astype(np.float32)
        X_te = scaler.transform(test_b[feature_cols].values).astype(np.float32)
        y_te = ((test_b[target_col].values - y_mean) / y_std).astype(np.float32)

        # Create sequences
        X_seq, y_seq = _create_sequences(X_tr, y_tr, seq_len)
        all_train_X.append(X_seq)
        all_train_y.append(y_seq)

        X_v_seq, y_v_seq = _create_sequences(
            np.vstack([X_tr[-seq_len:], X_v]),
            np.concatenate([y_tr[-seq_len:], y_v]),
            seq_len,
        )
        all_val_X.append(X_v_seq)
        all_val_y.append(y_v_seq)

        X_te_seq, y_te_seq = _create_sequences(
            np.vstack([X_v[-seq_len:], X_te]),
            np.concatenate([y_v[-seq_len:], y_te]),
            seq_len,
        )
        all_test_X.append(X_te_seq)
        all_test_y.append(y_te_seq)

        test_hours = test_b["hour"].values[: len(X_te_seq)]
        for h in test_hours:
            test_meta.append({"hour": h, "borough": borough})

    # Concatenate all boroughs
    X_train_all = np.concatenate(all_train_X)
    y_train_all = np.concatenate(all_train_y)
    X_val_all = np.concatenate(all_val_X)
    y_val_all = np.concatenate(all_val_y)
    X_test_all = np.concatenate(all_test_X)
    y_test_all = np.concatenate(all_test_y)

    logger.info(
        f"Sequences — Train: {len(X_train_all):,} | "
        f"Val: {len(X_val_all):,} | Test: {len(X_test_all):,}"
    )

    # Shuffle training data
    idx = np.random.permutation(len(X_train_all))
    X_train_all = X_train_all[idx]
    y_train_all = y_train_all[idx]

    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train_all), torch.FloatTensor(y_train_all)),
        batch_size=LSTM_BATCH_SIZE_HOURLY,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val_all), torch.FloatTensor(y_val_all)),
        batch_size=LSTM_BATCH_SIZE_HOURLY,
        shuffle=False,
    )

    # Model
    model = EMS_LSTM(
        input_size=len(feature_cols),
        hidden_size=LSTM_HIDDEN_SIZE,
        num_layers=LSTM_NUM_LAYERS,
        dropout=LSTM_DROPOUT,
        use_attention=True,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LSTM_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    patience_counter = 0
    training_curves = []

    for epoch in tqdm(range(LSTM_MAX_EPOCHS_HOURLY), desc="LSTM Hourly"):
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        scheduler.step(val_loss)

        training_curves.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), model_dir / "hourly_model.pt")
        else:
            patience_counter += 1

        if patience_counter >= LSTM_PATIENCE:
            logger.info(f"Early stopping at epoch {epoch + 1}")
            break

        if (epoch + 1) % 10 == 0:
            logger.info(
                f"Epoch {epoch + 1}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}"
            )

    with open(model_dir / "hourly_training_curves.json", "w") as f:
        json.dump(training_curves, f, indent=2)

    # Predict on test
    model.load_state_dict(torch.load(model_dir / "hourly_model.pt", weights_only=True))
    model.eval()

    X_test_tensor = torch.FloatTensor(X_test_all).to(device)
    with torch.no_grad():
        # Predict in batches for memory efficiency
        test_preds = []
        for i in range(0, len(X_test_tensor), LSTM_BATCH_SIZE_HOURLY):
            batch = X_test_tensor[i : i + LSTM_BATCH_SIZE_HOURLY]
            test_preds.append(model(batch).cpu().numpy())
        test_pred_scaled = np.concatenate(test_preds)

    test_pred = test_pred_scaled * y_std + y_mean
    y_test_actual = y_test_all * y_std + y_mean

    meta_df = pd.DataFrame(test_meta[:len(test_pred)])
    pd.DataFrame({
        "hour": meta_df["hour"].values,
        "borough": meta_df["borough"].values,
        "y_true": y_test_actual,
        "y_pred": test_pred,
    }).to_csv(model_dir / "hourly_test_predictions.csv", index=False)

    config = {
        "hidden_size": LSTM_HIDDEN_SIZE,
        "num_layers": LSTM_NUM_LAYERS,
        "dropout": LSTM_DROPOUT,
        "seq_len": seq_len,
        "n_features": len(feature_cols),
        "use_attention": True,
        "best_epoch": len(training_curves) - patience_counter,
        "best_val_loss": round(best_val_loss, 6),
        "device": str(device),
    }
    with open(model_dir / "hourly_config.json", "w") as f:
        json.dump(config, f, indent=2)

    logger.info(f"Hourly LSTM saved to {model_dir}")
    logger.info(f"Best val loss: {best_val_loss:.6f} at epoch {config['best_epoch']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LSTM EMS Forecasting")
    parser.add_argument(
        "--granularity",
        choices=["daily", "hourly"],
        required=True,
    )
    parser.add_argument(
        "--city",
        type=str,
        default=None,
        help="City key (default: CITY from settings / env)",
    )
    args = parser.parse_args()

    if args.granularity == "daily":
        train_daily_lstm(city=args.city)
    else:
        train_hourly_lstm(city=args.city)
