import yfinance as yf
import pandas as pd
import numpy as np


def download_stock(ticker, start="2015-01-01"):
    df = yf.download(ticker, start=start)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    df.reset_index(inplace=True)
    df.columns = [str(c).lower() for c in df.columns]
    return df

def feature_engineering(df, target_type="return"):
    df = df.copy()

    df["return"] = df["close"].pct_change()
    df["volatility"] = df["return"].rolling(10).std()

    df["ret_t1"] = df["return"].shift(1)
    df["ret_t2"] = df["return"].shift(2)
    df["ret_t3"] = df["return"].shift(3)

    df["ma_5"] = df["close"].rolling(5).mean()
    df["ma_10"] = df["close"].rolling(10).mean()

    df["vol_change"] = df["volume"].pct_change()

    if target_type == "return":
        df["target"] = df["return"].shift(-1)
    else:
        df["target"] = df["volatility"].shift(-1)
    
    df.dropna(inplace=True)
    return df

def train_test_split(X, y, test_size=0.2):
    split = int(len(X) * (1-test_size))
    return X[:split], X[split:], y[:split], y[split:]

def normalize(X_train, X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    return (X_train - mean) / std, (X_test - mean) / std


def poison_target(y, fraction=0.02, magnitude=10, seed=42):
    rng = np.random.default_rng(seed)
    y = y.copy()
    n = int(len(y) * fraction)
    idx = rng.choice(len(y), n, replace=False)
    y[idx] *= magnitude
    return y, idx
