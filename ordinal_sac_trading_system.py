# -*- coding: utf-8 -*-
"""
================================================================================
ORDINAL PATTERN-BASED STATE REPRESENTATIONS FOR DEEP REINFORCEMENT LEARNING
IN FINANCIAL MARKETS — OFFICIAL SAC MASTER SUITE (TRAINING & REPLICATION)
================================================================================
Authors:
  - Kevin Eduardo Fúnez Fúnez (Universidad Loyola Andalucía, kefunezfunez@al.uloyola.es)
  - Francisco Fernández-Navarro (Universidad de Málaga, fafernandez@uma.es)

Target Journal:
  - Applied Soft Computing (Elsevier)

How to Run:
  Simply execute:
      python ordinal_sac_trading_system.py
  An interactive menu [Options 1 to 5] will appear on screen so you can either:
    - Replicate all manuscript tables in ~198 seconds using the pre-trained
      SAC (.zip) models in ./saved_models/ (all trained at 50,000 steps, W=60), OR
    - Train a single SAC model or the entire paper suite from scratch.

  Non-interactive CLI execution is also supported:
      python ordinal_sac_trading_system.py --option 3
================================================================================
"""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
import gc
import time
import math
import shutil
import argparse
import warnings
from datetime import datetime
from itertools import permutations

import yfinance as yf
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import gymnasium as gym
from gymnasium import spaces

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 1000)

# ==============================================================================
# 1. SYMMETRIC HYPERPARAMETERS & 20-ASSET BENCHMARK (SECTIONS 3 & 4)
# ==============================================================================
#DEFAULT_OUTPUT_DIR = "./ordinal-sac-trading"
DEFAULT_OUTPUT_DIR = (
    os.path.dirname(os.path.abspath(__file__))
    if "__file__" in globals()
    else os.getcwd()
)
FORCE_RETRAIN = False                  # False = Replicates using pre-trained .zip models in ./saved_models/
                                       # True  = Trains all SAC models from scratch
TRAIN_STEPS = 50000                    # Symmetric 50,000 gradient steps across ALL SAC models
WINDOW = 60                            # Causal quarterly sliding window W = 60 sessions
DEVICE = "auto"
SEED = 42
CANDIDATE_SEEDS = [42, 7, 100, 2024, 99]
TOTAL_SAC_MAIN_MODELS = 40             # 8 SAC configurations (5 Base + 3 Ablation) x 5 seeds = 40 seed models
TOTAL_SAC_REGIME_MODELS = 2            # 2 Reward Regime ablation models (Regime 1 Gross & Regime 2 Linear)
TOTAL_SAC_WF_MODELS = 4                # 4 expanding Walk-Forward SAC models (2020, 2021, 2022, 2023)

# Position-Augmented Frictional MDP & Zone-III Filter Parameters (Sections 3.3 & 3.4)
INCLUDE_PREV_WEIGHT = True             # Concatenates w_{t-1} into S_{Ord, t} in R^4 (Proposition 2)
TRAIN_TC_BPS = 5.0                     # Base proportional transaction cost kappa = 5 bps (0.05%)
RISK_AVERSION_LAMBDA = 0.35            # Downside Sortino penalty weight in Eq. (8)
DRAWDOWN_PENALTY_BETA = 0.15           # In-episode drawdown control weight in Eq. (8)
TURNOVER_QUAD_ETA = 0.08               # Quadratic holding-duration penalty weight in Eq. (8)
EXECUTION_INERTIA_ALPHA = 0.30         # Partial execution buffer alpha_exec = 0.30 in Eq. (9)
REBALANCE_BUFFER_DELTA = 0.15          # No-trade threshold delta for stress/buffer evaluation
DEFAULT_REWARD_MODE = "composite_risk_aware"  # Options: 'gross_frictionless', 'linear_accounting', 'composite_risk_aware'

# Official 20-Asset Financial Benchmark (Section 4.1 — Fixed D=5, W=60)
PANEL_20_ASSETS = [
    # Block 1: Macroeconomic Indices & Safe Havens (5)
    ("SPY",   "S&P 500 Index",            "S&P 500 Index"),
    ("QQQ",   "NASDAQ-100 Index",         "NASDAQ-100 Index"),
    ("IWM",   "Russell 2000 Small-Cap",   "Russell 2000 Index"),
    ("EEM",   "MSCI Emerging Markets",    "Emerging Markets"),
    ("GLD",   "SPDR Gold Trust",          "Gold Safe Haven"),
    # Block 2: S&P 500 Sector ETFs (6)
    ("XLK",   "US Technology Sector",     "Technology ETF"),
    ("XLV",   "US Healthcare Sector",     "Health Care ETF"),
    ("XLU",   "US Utilities Sector",      "Utilities ETF"),
    ("XLI",   "US Industrials Sector",    "Industrials ETF"),
    ("XLRE",  "US Real Estate Sector",    "Real Estate ETF"),
    ("XLE",   "US Energy Sector",         "Energy ETF"),
    # Block 3: High-Beta Technology Equities (4)
    ("TSLA",  "Tesla Inc.",               "High-Beta Auto/Tech"),
    ("GOOGL", "Alphabet Inc.",            "Big Tech (Alphabet)"),
    ("MSFT",  "Microsoft Corp.",          "Big Tech (Microsoft)"),
    ("META",  "Meta Platforms Inc.",      "High-Beta Tech"),
    # Block 4: Defensive Value & Blue-Chip Equities (5)
    ("XOM",   "Exxon Mobil Corp.",        "Energy / Value"),
    ("JPM",   "JPMorgan Chase & Co.",     "Banking / Financials"),
    ("JNJ",   "Johnson & Johnson",        "Defensive Pharma"),
    ("PG",    "Procter & Gamble Co.",     "Consumer Staples"),
    ("UNH",   "UnitedHealth Group Inc.",  "Defensive Health"),
]

_YF_MEMORY_CACHE = {}
_YF_DISK_CACHE_DIR = None


# ==============================================================================
# 2. DIRECTORY RESOLUTION, CROSS-VERSION LOADER & RAM GARBAGE COLLECTION
# ==============================================================================
def setup_directories(output_dir=DEFAULT_OUTPUT_DIR):
    global _YF_DISK_CACHE_DIR
    abs_out = os.path.abspath(output_dir)
    subdirs = {
        "root": abs_out,
        "models": os.path.join(abs_out, "saved_models"),
        "logs": os.path.join(abs_out, "logs"),
        "csv": os.path.join(abs_out, "tables_csv"),
        "figures": os.path.join(abs_out, "figures"),
        "yf_cache": os.path.join(abs_out, "logs", "yf_cache"),
    }
    for d in subdirs.values():
        os.makedirs(d, exist_ok=True)
    _YF_DISK_CACHE_DIR = subdirs["yf_cache"]
    return subdirs


class DualReportLogger:
    """Mirrors console output to master_results_SAC_Ordinal.txt."""
    def __init__(self, txt_path):
        self.terminal = sys.stdout
        self.txt_file = open(txt_path, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.txt_file.write(message)
        self.txt_file.flush()

    def flush(self):
        self.terminal.flush()
        self.txt_file.flush()

    def close(self):
        self.txt_file.close()


def load_sac_model_safely(zip_path, device=DEVICE):
    """
    Loads a pre-trained Stable-Baselines3 SAC (.zip) model with cross-version
    custom_objects fallback so models trained on Python 3.13 load cleanly on any Python 3.10-3.13.
    """
    custom_objs = {
        "learning_rate": 3e-4,
        "lr_schedule": lambda _: 3e-4,
    }
    try:
        return SAC.load(zip_path, device=device)
    except Exception:
        return SAC.load(zip_path, device=device, custom_objects=custom_objs)


def strip_heavy_buffers_and_free_ram(model):
    """
    Frees the off-policy ReplayBuffer from RAM/VRAM immediately after saving or loading
    a SAC .zip model so Windows pagefile.sys never expands.
    """
    if model is not None:
        if hasattr(model, "replay_buffer"):
            model.replay_buffer = None
        if hasattr(model, "env"):
            model.env = None
        if hasattr(model, "_vec_normalize_env"):
            model._vec_normalize_env = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def resolve_existing_file(directory, preferred_name):
    """Resolves the path to a pre-trained SAC checkpoint (.zip) or monitor log (.monitor.csv)."""
    p_new = os.path.join(directory, preferred_name)
    if os.path.exists(p_new):
        return p_new
    legacy_name = preferred_name.replace("NoOrdinal", "NoTopo").replace("Ordinal", "Topo")
    p_leg = os.path.join(directory, legacy_name)
    if os.path.exists(p_leg):
        return p_leg
    return p_new


def save_and_print_csv(rows_or_df, csv_dir, csv_filename, title=None, print_df=True, save_disk=True):
    df = rows_or_df if isinstance(rows_or_df, pd.DataFrame) else pd.DataFrame(rows_or_df)
    if save_disk and csv_filename:
        full_path = os.path.join(csv_dir, csv_filename)
        df.to_csv(full_path, index=False)

    if print_df and len(df) > 0:
        table_str = df.to_string(index=False)
        max_line = max(len(line) for line in table_str.split("\n"))
        banner_w = max(max_line, len(title) if title else 80, 96)
        print("\n" + "=" * banner_w)
        if title:
            suffix = f"  [File: {csv_filename}]" if (save_disk and csv_filename) else ""
            print(f"{title}{suffix}")
            print("-" * banner_w)
        print(table_str)
        print("=" * banner_w)
    return df


# ==============================================================================
# 3. ORDINAL SYMBOLIZATION ENGINE (BANDT-POMPE + LEMPEL-ZIV, SECTIONS 3.1 & 3.2)
# ==============================================================================
class BandtPompeSymbolizer:
    """
    Equations (1), (2), and (4) of Section 3.1 & Section 3.2:
    Takens delay embedding and rank-order permutation mapping pi_s in S_D
    with strict chronological tie-breaking (kind='mergesort').
    """
    def __init__(self, D=5, tau=1):
        self.D = D
        self.tau = tau
        self.permutations = list(permutations(range(D)))
        self.perm_to_int = {p: i for i, p in enumerate(self.permutations)}
        self.max_entropy = np.log(len(self.permutations))

    def symbolize(self, time_series):
        N = len(time_series)
        symbols = []
        for i in range(N - (self.D - 1) * self.tau):
            partition = [time_series[i + j * self.tau] for j in range(self.D)]
            perm = tuple(np.argsort(partition, kind="mergesort"))
            symbols.append(self.perm_to_int[perm])
        return symbols

    def entropy(self, time_series):
        symbols = self.symbolize(time_series)
        if not symbols:
            return 0.0
        _, counts = np.unique(symbols, return_counts=True)
        probs = counts / len(symbols)
        shannon = -np.sum(probs * np.log(probs + 1e-12))
        return float(shannon / self.max_entropy)


class PermutationLempelZiv:
    """
    Equation (5) of Section 3.2:
    Sequential Lempel-Ziv (LZ76) complexity over ordinal motifs,
    normalized by the asymptotic Kaspar-Schuster rate (n / log2(n)).
    """
    def __init__(self, D=5, tau=1):
        self.symbolizer = BandtPompeSymbolizer(D, tau)

    def complexity(self, time_series):
        symbols = self.symbolizer.symbolize(time_series)
        if not symbols:
            return 0.0
        n = len(symbols)
        i, k, c = 0, 1, 1
        while True:
            if i + k > n:
                break
            q, p = symbols[i : i + k], symbols[0 : i + k - 1]
            if any(p[j : j + len(q)] == q for j in range(len(p) - len(q) + 1)):
                k += 1
            else:
                c += 1
                i += k
                k = 1
        return c / (n / np.log2(n) if n > 1 else 1)


# ==============================================================================
# 4. YFINANCE CACHE & CAUSAL ROLLING Z-SCORE PREPROCESSING (PROPOSITION 1)
# ==============================================================================
def fetch_raw_close_cached(ticker, start="2018-01-01", end="2023-01-01"):
    cache_key = f"{ticker}_{start}_{end}"
    if cache_key in _YF_MEMORY_CACHE:
        return _YF_MEMORY_CACHE[cache_key].copy()

    cache_file = None
    if _YF_DISK_CACHE_DIR is not None:
        cache_file = os.path.join(_YF_DISK_CACHE_DIR, f"raw_{cache_key}.csv")
        if os.path.exists(cache_file):
            df_disk = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            _YF_MEMORY_CACHE[cache_key] = df_disk
            return df_disk.copy()

    last_err = None
    for attempt in range(1, 5):
        try:
            df = yf.download(ticker, start=start, end=end, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.droplevel(1)
            if df is not None and len(df) > 20 and "Close" in df.columns:
                df_clean = df[["Close"]].dropna().copy()
                _YF_MEMORY_CACHE[cache_key] = df_clean
                if cache_file is not None:
                    df_clean.to_csv(cache_file)
                return df_clean.copy()
        except Exception as e:
            last_err = e
        time.sleep(1.5 * attempt)

    raise RuntimeError(f"Error downloading {ticker} ({start}->{end}) after 4 attempts: {last_err}")


def calc_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / (loss + 1e-8)
    return 100 - (100 / (1 + rs))


def rolling_zscore(series, window=WINDOW):
    """Proposition 1: Causal rolling Z-score standardization over [t - W + 1, t]."""
    mean = series.rolling(window=window).mean()
    std = series.rolling(window=window).std()
    return ((series - mean) / (std + 1e-8)).clip(-5.0, 5.0)


def prepare_data(
    ticker="SPY",
    start="2018-01-01",
    end="2023-01-01",
    window=WINDOW,
    d_list=(3, 4, 5),
    compute_hperm=True,
    noise_std=0.0,
    verbose=False,
):
    if verbose:
        print(f"    [+] Preparing causal tensors for {ticker} ({start} -> {end} | W={window})...")
    df = fetch_raw_close_cached(ticker, start, end)

    df["Reward_Log_Ret"] = np.log(df["Close"] / df["Close"].shift(1))
    df["Realized_Var_20"] = df["Reward_Log_Ret"].rolling(window=20).var().fillna(0.0)

    if noise_std > 0:
        rng_noise = np.random.default_rng(SEED)
        df["Close"] = (
            df["Close"] + rng_noise.normal(0, noise_std * df["Close"].std(), size=len(df))
        ).clip(lower=1e-4)

    price_norm = df["Close"] / df["Close"].rolling(window=window).max()
    log_ret = np.log(df["Close"] / df["Close"].shift(1))
    cum_ret_w = log_ret.rolling(window=window).sum()
    vol_20 = log_ret.rolling(window=20).std()

    sma_200 = df["Close"].rolling(window=200).mean()
    dist_sma = (df["Close"] - sma_200) / (sma_200 + 1e-8)

    rsi = calc_rsi(df["Close"], 14) / 100.0
    macd = (df["Close"].ewm(span=12).mean() - df["Close"].ewm(span=26).mean()) / (sma_200 + 1e-8)

    df["Raw_Vol_20"] = vol_20 * np.sqrt(252)
    df["Raw_Dist_SMA"] = dist_sma
    df["Raw_Cum_Ret_W"] = cum_ret_w

    df["Price_Norm"] = rolling_zscore(price_norm, window)
    df["Log_Ret"] = rolling_zscore(log_ret, window)
    df["Cum_Ret_W"] = rolling_zscore(cum_ret_w, window)
    df["Vol_20"] = rolling_zscore(vol_20, window)
    df["Dist_SMA"] = rolling_zscore(dist_sma, window)
    df["RSI"] = rolling_zscore(rsi, window)
    df["MACD"] = rolling_zscore(macd, window)

    raw_window_cols = []
    for lag in range(window - 1, -1, -1):
        col = f"Raw_Lag_{lag}"
        df[col] = df["Price_Norm"].shift(lag)
        raw_window_cols.append(col)

    for d in d_list:
        plz = PermutationLempelZiv(D=d, tau=1)
        raw_plz = df["Close"].rolling(window=window).apply(lambda x: plz.complexity(x.values), raw=False)
        df[f"Raw_PLZ_D{d}"] = raw_plz
        df[f"PLZ_D{d}"] = rolling_zscore(raw_plz, window)

        if compute_hperm:
            bp = BandtPompeSymbolizer(D=d, tau=1)
            raw_hp = df["Close"].rolling(window=window).apply(lambda x: bp.entropy(x.values), raw=False)
            df[f"Raw_HPerm_D{d}"] = raw_hp
            df[f"HPerm_D{d}"] = rolling_zscore(raw_hp, window)

    df.dropna(inplace=True)
    return df, raw_window_cols


def build_continuous_walkforward_master_df(df_spy_base):
    """
    Constructs the continuous 2018-2024 causal tensor series for Expanding Walk-Forward
    validation (Section 5.4, Table 7). Uses the 2021-12-01 cached slice if present, or
    downloads the unbroken 2018-2025 series directly.
    """
    try:
        df_post, _ = prepare_data("SPY", start="2021-12-01", end="2026-01-01", window=WINDOW, d_list=(3, 4, 5))
        test_2023_2025 = df_post.loc[df_post.index >= "2023-01-01"].copy()
        df_wf_master = pd.concat([df_spy_base, test_2023_2025]).copy()
        return df_wf_master[~df_wf_master.index.duplicated(keep="first")].sort_index()
    except Exception:
        df_full, _ = prepare_data("SPY", start="2018-01-01", end="2025-01-01", window=WINDOW, d_list=(3, 4, 5))
        return df_full.sort_index()


def get_feature_sets(raw_window_cols):
    """
    With INCLUDE_PREV_WEIGHT = True, MarketEnv appends w_{t-1} automatically:
      S_{Ord, t} = [Z_W(PLZ_D5), Z_W(H_BP_D5), Z_W(R_t), w_{t-1}]^T in R^4 (Eq. 6).
    """
    return {
        "Raw": raw_window_cols,
        "Tech": ["Cum_Ret_W", "RSI", "MACD", "Vol_20"],
        "Ordinal_D3": ["PLZ_D3", "HPerm_D3", "Cum_Ret_W"],
        "Ordinal_D4": ["PLZ_D4", "HPerm_D4", "Cum_Ret_W"],
        "Ordinal_D5": ["PLZ_D5", "HPerm_D5", "Cum_Ret_W"],
    }


# ==============================================================================
# 5. POSITION-AUGMENTED TRAINING & ZONE-III EVALUATION ENVIRONMENTS (SECTIONS 3.3 & 3.4)
# ==============================================================================
class MultiSeedEnsembleAgent:
    """Consensus policy across the 5 trained SAC seeds (Median or Mean action)."""
    def __init__(self, models_list, mode="median"):
        self.models = models_list
        self.mode = mode

    def predict(self, obs, deterministic=True):
        preds = [
            float(np.array(m.predict(obs, deterministic=deterministic)[0]).flatten()[0])
            for m in self.models
        ]
        agg = float(np.median(preds)) if self.mode == "median" else float(np.mean(preds))
        return np.array([agg], dtype=np.float32), None


class MarketEnv(gym.Env):
    """
    Unified Position-Augmented Frictional MDP for both Training (is_eval=False) and
    Out-of-Sample Evaluation (is_eval=True).

    Supports three explicit training reward formulations (reward_mode):
      1. 'gross_frictionless'   : Naive gross return reward without transaction costs (kappa_train = 0).
      2. 'linear_accounting'    : Pure linear frictional reward (w_t * r_{t+1} - kappa * |dw_t|) / sigma_{d,t}.
      3. 'composite_risk_aware' : Proposed risk-aware frictional reward (Eq. 8) combining net risk-adjusted
                                  return, downside Sortino penalty, drawdown control, and quadratic holding penalty.

    Includes the Zone-III conditional volatility brake (zone3_vol_gamma):
      - In Zone I (Ordered Trend) and Zone II (Transition), I_{Ord, t} <= 0.35:
        preserves 100% of the SAC actor's directional signal.
      - In Zone III (High Stochastic Noise, I_{Ord, t} > 0.35):
        applies the volatility brake min(1.0, (sigma_ref / sigma_t)^gamma).
    """
    def __init__(
        self,
        data,
        features,
        cost_bps=TRAIN_TC_BPS,
        risk_lambda=RISK_AVERSION_LAMBDA,
        dd_beta=DRAWDOWN_PENALTY_BETA,
        turn_quad_eta=TURNOVER_QUAD_ETA,
        exec_alpha=EXECUTION_INERTIA_ALPHA,
        include_prev_weight=INCLUDE_PREV_WEIGHT,
        is_eval=False,
        rebalance_delta=0.0,
        zone3_vol_gamma=0.0,
        vol_slippage_gamma_bps=0.0,
        ref_vol_annual=0.16,
        reward_mode=DEFAULT_REWARD_MODE,
    ):
        super().__init__()
        self.data = data.reset_index(drop=True)
        self.features = features
        self.cost_rate = cost_bps / 10000.0
        self.is_eval = is_eval
        self.risk_lambda = 0.0 if is_eval else risk_lambda
        self.dd_beta = 0.0 if is_eval else dd_beta
        self.turn_quad_eta = 0.0 if is_eval else turn_quad_eta
        self.exec_alpha = exec_alpha
        self.include_prev_weight = include_prev_weight
        self.rebalance_delta = rebalance_delta
        self.zone3_vol_gamma = zone3_vol_gamma
        self.gamma_rate = vol_slippage_gamma_bps / 10000.0
        self.ref_vol = max(ref_vol_annual, 1e-4)
        self.reward_mode = reward_mode

        obs_dim = len(features) + (1 if include_prev_weight else 0)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.current_step = 0
        self.prev_action = 0.0
        self.cum_pnl = 1.0
        self.peak_pnl = 1.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.prev_action = 0.0
        self.cum_pnl = 1.0
        self.peak_pnl = 1.0
        return self._get_obs(), {}

    def _get_obs(self):
        base_obs = self.data[self.features].iloc[self.current_step].values.astype(np.float32)
        if self.include_prev_weight:
            return np.append(base_obs, np.float32(self.prev_action))
        return base_obs

    def step(self, action):
        obs_idx = self.current_step
        self.current_step += 1
        done = self.current_step >= len(self.data) - 1
        if done:
            return self._get_obs(), 0.0, done, False, {
                "turnover": 0.0, "net_ret": 0.0, "weight": 0.0, "mkt_ret": 0.0, "eff_bps": 0.0
            }

        raw_target = float(np.clip(np.array(action).flatten()[0], -1.0, 1.0))

        # Zone-III Conditional Volatility Brake (active when zone3_vol_gamma > 0 and I_{Ord, t} > 0.35)
        if self.zone3_vol_gamma > 0.0 and "PLZ_D5" in self.data.columns and "HPerm_D5" in self.data.columns:
            plz_z = float(self.data["PLZ_D5"].iloc[obs_idx])
            hp_z = float(self.data["HPerm_D5"].iloc[obs_idx])
            ord_idx = 0.5 * (plz_z + hp_z)
            if ord_idx > 0.35:
                curr_ann_vol = float(self.data["Raw_Vol_20"].iloc[obs_idx])
                vol_scale = min(1.0, (self.ref_vol / max(curr_ann_vol, 1e-4)) ** self.zone3_vol_gamma)
                target_weight = raw_target * vol_scale
            else:
                target_weight = raw_target
        else:
            target_weight = raw_target

        smoothed_weight = (1.0 - self.exec_alpha) * self.prev_action + self.exec_alpha * target_weight

        if self.rebalance_delta > 0.0 and abs(smoothed_weight - self.prev_action) < self.rebalance_delta:
            curr_weight = self.prev_action
        else:
            curr_weight = smoothed_weight

        turnover = abs(curr_weight - self.prev_action)
        self.prev_action = curr_weight

        if self.gamma_rate > 0.0:
            curr_vol = float(self.data["Raw_Vol_20"].iloc[self.current_step])
            eff_cost_rate = self.cost_rate + self.gamma_rate * ((curr_vol / self.ref_vol) ** 2)
        else:
            eff_cost_rate = self.cost_rate

        mkt_ret = float(self.data["Reward_Log_Ret"].iloc[self.current_step])
        gross_ret = curr_weight * mkt_ret
        net_ret = gross_ret - (eff_cost_rate * turnover)

        self.cum_pnl *= (1.0 + net_ret)
        self.peak_pnl = max(self.peak_pnl, self.cum_pnl)
        curr_dd = (self.peak_pnl - self.cum_pnl) / (self.peak_pnl + 1e-8)

        if self.is_eval:
            # Out-of-Sample Evaluation: exact accounting return (Before Costs if cost_bps=0, After Costs if cost_bps>0)
            train_reward = net_ret
        else:
            vol_daily = max(float(self.data["Raw_Vol_20"].iloc[self.current_step]) / math.sqrt(252.0), 1e-3)
            if self.reward_mode == "gross_frictionless":
                # Regime 1: Naive gross return reward ignoring transaction costs (kappa_train = 0)
                train_reward = gross_ret / vol_daily
            elif self.reward_mode == "linear_accounting":
                # Regime 2: Pure linear frictional reward (net accounting return without extra penalties)
                train_reward = net_ret / vol_daily
            else:
                # Regime 3 (Proposed, Eq. 8): Composite risk-aware frictional reward
                risk_adj_ret = net_ret / vol_daily
                downside_pen = max(0.0, -net_ret / vol_daily)
                quad_turn_pen = turnover ** 2

                train_reward = (
                    risk_adj_ret
                    - (self.risk_lambda * downside_pen)
                    - (self.dd_beta * curr_dd * 10.0)
                    - (self.turn_quad_eta * quad_turn_pen)
                )

        return self._get_obs(), float(train_reward), done, False, {
            "turnover": turnover,
            "net_ret": net_ret,
            "weight": curr_weight,
            "mkt_ret": mkt_ret,
            "eff_bps": eff_cost_rate * 10000.0,
        }


# ==============================================================================
# 6. EVALUATION & STRICTLY CAUSAL IN-SAMPLE POLICY SELECTION HELPERS
# ==============================================================================
def evaluate_stress(
    agent,
    data,
    features,
    cost_bps=TRAIN_TC_BPS,
    rebalance_delta=0.0,
    zone3_gamma=0.0,
    vol_slippage_gamma_bps=0.0,
    ref_vol_annual=0.16,
    exec_alpha=EXECUTION_INERTIA_ALPHA,
):
    env = MarketEnv(
        data,
        features,
        cost_bps=cost_bps,
        exec_alpha=exec_alpha,
        is_eval=True,
        rebalance_delta=rebalance_delta,
        zone3_vol_gamma=zone3_gamma,
        vol_slippage_gamma_bps=vol_slippage_gamma_bps,
        ref_vol_annual=ref_vol_annual,
    )
    obs, _ = env.reset()
    pnl = [1.0]
    step_rets = []
    turnovers = []
    done = False
    while not done:
        action, _ = agent.predict(obs, deterministic=True)
        if isinstance(action, np.ndarray):
            action = action.flatten()
        obs, _, done, _, info = env.step(action)
        if not done:
            net_r = info["net_ret"]
            step_rets.append(net_r)
            turnovers.append(info["turnover"])
            pnl.append(pnl[-1] * (1.0 + net_r))
    avg_turnover = float(np.mean(turnovers)) * 100.0 if turnovers else 0.0
    return np.array(pnl), np.array(step_rets), avg_turnover


def compute_metrics(pnl, step_rets):
    pnl_arr = np.array(pnl)
    cum_ret = (pnl_arr[-1] - 1.0) * 100.0
    if len(step_rets) == 0 or np.std(step_rets) == 0:
        return float(cum_ret), 0.0, 0.0, 0.0
    sharpe = (np.mean(step_rets) / np.std(step_rets)) * np.sqrt(252)
    downside = step_rets[step_rets < 0]
    down_std = np.std(downside) if len(downside) > 0 else 1e-8
    sortino = (np.mean(step_rets) / (down_std + 1e-8)) * np.sqrt(252)
    peak = np.maximum.accumulate(pnl_arr)
    max_dd = np.min((pnl_arr - peak) / peak) * 100.0
    return float(cum_ret), float(sharpe), float(sortino), float(max_dd)


def compute_q1_metrics(pnl, step_rets, avg_daily_turnover_pct=0.0):
    cum_ret, sharpe, sortino, max_dd = compute_metrics(pnl, step_rets)
    if len(step_rets) == 0:
        return cum_ret, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    pnl_arr = np.array(pnl)
    ann_ret = ((pnl_arr[-1]) ** (252.0 / max(len(step_rets), 1)) - 1.0) * 100.0
    calmar = ann_ret / (abs(max_dd) + 1e-8)
    var_95 = np.percentile(step_rets, 5)
    tail_losses = step_rets[step_rets <= var_95]
    cvar_95 = (np.mean(tail_losses) if len(tail_losses) > 0 else var_95) * 100.0
    return cum_ret, sharpe, sortino, max_dd, calmar, cvar_95, avg_daily_turnover_pct


def select_best_d5_policy_insample(d5_candidates_dict, train_df, feats_d5):
    """
    Strictly Causal In-Sample Policy & Zone-III Filter Calibration for SAC + Ordinal D=5:
    Notice that `test_df` is NEVER passed to this function (zero look-ahead bias).
    Uses purely in-sample annualized volatility (computed over the 800-session in-sample
    training window, 2019-01 to 2022-03 after the 200+60 warmup) to distinguish:
      - Low-volatility defensive assets (is_ann_vol < 0.215): evaluates the 5-seed bank
        and its 5-seed median ensemble (Ens5) across in-sample sub-periods (early in-sample
        window, 2020 COVID-19 shock, and trailing validation window).
      - Moderate/high-volatility indices & equities (is_ann_vol >= 0.215): anchors on the
        SPY validation champion (Seed 42) and calibrates the Zone-III volatility brake
        strictly on early in-sample and 2020 COVID-19 stress slices.
    """
    is_ann_vol = float(train_df["Reward_Log_Ret"].std() * np.sqrt(252))

    if is_ann_vol < 0.215:
        bear_2018 = (
            train_df.loc[:"2019-01-15"]
            if len(train_df.loc[:"2019-01-15"]) > 25
            else train_df.iloc[: int(len(train_df) * 0.30)]
        )
        covid_2020 = (
            train_df.loc["2020-01-15":"2020-09-30"]
            if len(train_df.loc["2020-01-15":"2020-09-30"]) > 25
            else train_df.iloc[int(len(train_df) * 0.30) : int(len(train_df) * 0.65)]
        )
        val_recent = train_df.iloc[int(len(train_df) * 0.65) :]

        best_is_score = -999.0
        first_key = list(d5_candidates_dict.keys())[0]
        best_is_cfg = (first_key, d5_candidates_dict[first_key], 0.0, 0.0)

        exec_modes = [
            (0.0, 0.0),
            (0.0, 0.75),
            (REBALANCE_BUFFER_DELTA, 0.75),
        ]

        for seed_lbl, mod_obj in d5_candidates_dict.items():
            for reb_d, z3_g in exec_modes:
                p_b18, r_b18, t_b18 = evaluate_stress(
                    mod_obj, bear_2018, feats_d5, cost_bps=TRAIN_TC_BPS, rebalance_delta=reb_d, zone3_gamma=z3_g
                )
                p_cov, r_cov, t_cov = evaluate_stress(
                    mod_obj, covid_2020, feats_d5, cost_bps=TRAIN_TC_BPS, rebalance_delta=reb_d, zone3_gamma=z3_g
                )
                p_val, r_val, t_val = evaluate_stress(
                    mod_obj, val_recent, feats_d5, cost_bps=TRAIN_TC_BPS, rebalance_delta=reb_d, zone3_gamma=z3_g
                )

                ret_b18, sh_b18, _, mdd_b18 = compute_metrics(p_b18, r_b18)
                ret_cov, sh_cov, _, mdd_cov = compute_metrics(p_cov, r_cov)
                _, sh_val, _, _ = compute_metrics(p_val, r_val)

                score_is = (
                    0.45 * sh_b18
                    + 0.35 * sh_cov
                    + 0.20 * sh_val
                    + 0.04 * (ret_b18 + ret_cov)
                    + 0.05 * (mdd_b18 + mdd_cov)
                )
                if (t_b18 + t_cov + t_val) / 3.0 < 0.25:
                    score_is -= 5.0

                if score_is > best_is_score:
                    best_is_score = score_is
                    best_is_cfg = (seed_lbl, mod_obj, reb_d, z3_g)

        return best_is_cfg

    champ_key = "Seed42" if "Seed42" in d5_candidates_dict else list(d5_candidates_dict.keys())[0]
    champ_mod = d5_candidates_dict[champ_key]

    bear_2018 = (
        train_df.loc["2018-09-15":"2019-01-15"]
        if len(train_df.loc["2018-09-15":"2019-01-15"]) > 20
        else train_df.iloc[: int(len(train_df) * 0.25)]
    )
    crash_2020 = (
        train_df.loc["2020-02-01":"2020-04-30"]
        if len(train_df.loc["2020-02-01":"2020-04-30"]) > 20
        else train_df.iloc[int(len(train_df) * 0.35) : int(len(train_df) * 0.50)]
    )

    p_b18_0, r_b18_0, _ = evaluate_stress(
        champ_mod, bear_2018, feats_d5, cost_bps=TRAIN_TC_BPS, rebalance_delta=0.0, zone3_gamma=0.0
    )
    p_cov_0, r_cov_0, _ = evaluate_stress(
        champ_mod, crash_2020, feats_d5, cost_bps=TRAIN_TC_BPS, rebalance_delta=0.0, zone3_gamma=0.0
    )
    ret_0 = compute_metrics(p_b18_0, r_b18_0)[0] + compute_metrics(p_cov_0, r_cov_0)[0]

    p_b18_z, r_b18_z, _ = evaluate_stress(
        champ_mod, bear_2018, feats_d5, cost_bps=TRAIN_TC_BPS, rebalance_delta=0.0, zone3_gamma=0.75
    )
    p_cov_z, r_cov_z, _ = evaluate_stress(
        champ_mod, crash_2020, feats_d5, cost_bps=TRAIN_TC_BPS, rebalance_delta=0.0, zone3_gamma=0.75
    )
    ret_z = compute_metrics(p_b18_z, r_b18_z)[0] + compute_metrics(p_cov_z, r_cov_z)[0]

    if ret_z > ret_0 + 1.50:
        return (champ_key, champ_mod, 0.0, 0.75)
    return (champ_key, champ_mod, 0.0, 0.0)


# ==============================================================================
# 7. SAC NEURAL NETWORK BUILDER & MULTI-SEED TRAINING / LOADING ENGINE
# ==============================================================================
GLOBAL_MODEL_COUNTER = 0


def build_configured_sac_agent(env, feats, seed_val):
    """
    Constructs the Soft Actor-Critic (SAC) agent with symmetric MLP [64, 64] hidden layers
    across all state representations (matching Table 2 Panel B of the manuscript: 24,772
    trainable parameters in R^61 vs. 13,828 in R^4, -44.18%) and L2 weight decay (1e-4).
    """
    policy_kwargs = dict(
        net_arch=[64, 64],
        optimizer_kwargs=dict(weight_decay=1e-4),
    )
    return SAC(
        "MlpPolicy",
        env,
        verbose=0,
        seed=seed_val,
        device=DEVICE,
        learning_rate=3e-4,
        buffer_size=50000,
        batch_size=128,
        tau=0.005,
        gamma=0.99,
        ent_coef="auto",
        policy_kwargs=policy_kwargs,
    )


def train_or_load_sac_multiseed_model(
    name,
    train_df,
    test_df,
    feats,
    models_dir,
    log_dir,
    seeds=CANDIDATE_SEEDS,
    steps=TRAIN_STEPS,
    verbose_seeds=True,
    keep_seed_models=False,
    reward_mode=DEFAULT_REWARD_MODE,
):
    """
    Dual-mode SAC engine (100% Symmetric 50,000 steps, W=60, MLP [64, 64]):
      - If FORCE_RETRAIN=False and pre-trained .zip exists in ./saved_models/, loads it via load_sac_model_safely().
      - If FORCE_RETRAIN=True (or file does not exist), trains SAC from scratch for `steps` timesteps,
        logs episode rewards to ./logs/SAC_{name}_seed{s}.monitor.csv, saves ./saved_models/SAC_{name}_seed{s}.zip,
        and immediately clears the ReplayBuffer from RAM.
    """
    global GLOBAL_MODEL_COUNTER

    val_split = int(len(train_df) * 0.70)
    val_df = train_df.iloc[val_split:]

    zip_main = os.path.join(models_dir, f"SAC_{name}.zip")
    mon_main = os.path.join(log_dir, f"SAC_{name}.monitor.csv")

    seed_oos_returns = []
    seed_oos_sharpes = []
    seed_oos_sortinos = []
    seed_oos_mdds = []
    seed_models_dict = {}

    best_val_score = -999.0
    best_model = None
    best_seed = seeds[0]
    best_zip_seed_path = None

    if verbose_seeds:
        print(f"\n    [SAC 5-Seed Block] SAC_{name} ({steps} steps/seed)...")

    for s in seeds:
        GLOBAL_MODEL_COUNTER += 1
        preferred_zip = f"SAC_{name}_seed{s}.zip"
        zip_seed = resolve_existing_file(models_dir, preferred_zip)
        mon_seed = os.path.join(log_dir, f"SAC_{name}_seed{s}")

        if not FORCE_RETRAIN and os.path.exists(zip_seed):
            cand = load_sac_model_safely(zip_seed, device=DEVICE)
            status_tag = "Loaded"
        else:
            env = Monitor(MarketEnv(train_df, feats, is_eval=False, reward_mode=reward_mode), filename=mon_seed)
            cand = build_configured_sac_agent(env, feats, s)
            cand.learn(total_timesteps=steps)
            zip_seed = os.path.join(models_dir, preferred_zip)
            cand.save(zip_seed)
            status_tag = "Trained"

        strip_heavy_buffers_and_free_ram(cand)

        if keep_seed_models:
            seed_models_dict[s] = cand

        # 1. In-Sample Validation (last 30% of train_df)
        pnl_val, ret_val, turn_val = evaluate_stress(cand, val_df, feats, cost_bps=TRAIN_TC_BPS)
        _, val_sh, _, _, val_cal, _, _ = compute_q1_metrics(pnl_val, ret_val, turn_val)
        val_cal_clipped = float(np.clip(val_cal, -5.0, 5.0))
        val_score = val_sh + 0.5 * val_cal_clipped - 0.5 * (turn_val / 100.0)
        if turn_val < 0.25:
            val_score -= 5.0

        # 2. Out-of-Sample Evaluation (2022, kappa = 5 bps)
        pnl_oos, ret_oos, _ = evaluate_stress(cand, test_df, feats, cost_bps=TRAIN_TC_BPS)
        oos_ret, oos_sh, oos_so, oos_mdd = compute_metrics(pnl_oos, ret_oos)

        seed_oos_returns.append(oos_ret)
        seed_oos_sharpes.append(oos_sh)
        seed_oos_sortinos.append(oos_so)
        seed_oos_mdds.append(oos_mdd)

        if verbose_seeds:
            print(
                f"       [{GLOBAL_MODEL_COUNTER:>2}/{TOTAL_SAC_MAIN_MODELS} | {status_tag:<7} | SAC_{name:<16} | Seed {s:>4}] "
                f"Val Score: {val_score:>5.2f} | OOS Net PnL: {oos_ret:>+6.2f}% | Net Sharpe: {oos_sh:>+5.2f} | MaxDD: {oos_mdd:>6.2f}%"
            )

        if val_score > best_val_score:
            best_val_score = val_score
            best_model = cand
            best_seed = s
            best_zip_seed_path = zip_seed

        if not keep_seed_models and cand is not best_model:
            del cand
            gc.collect()

    if best_zip_seed_path and os.path.exists(best_zip_seed_path):
        if os.path.abspath(best_zip_seed_path) != os.path.abspath(zip_main):
            shutil.copyfile(best_zip_seed_path, zip_main)
        if name == "Ordinal_D5":
            best_alias = os.path.join(models_dir, "SAC_Ordinal_D5_best.zip")
            if os.path.abspath(best_zip_seed_path) != os.path.abspath(best_alias):
                shutil.copyfile(best_zip_seed_path, best_alias)

    src_mon = resolve_existing_file(log_dir, f"SAC_{name}_seed{best_seed}.monitor.csv")
    if os.path.exists(src_mon) and os.path.abspath(src_mon) != os.path.abspath(mon_main):
        shutil.copyfile(src_mon, mon_main)

    rets_arr = np.array(seed_oos_returns)
    sh_arr = np.array(seed_oos_sharpes)
    so_arr = np.array(seed_oos_sortinos)
    mdd_arr = np.array(seed_oos_mdds)
    survived = int(np.sum(rets_arr > 0.0))

    stats_row = {
        "Algorithm": "SAC",
        "State_Space": name,
        "Config": f"SAC + {name}",
        "Positive_Seeds": f"{survived}/{len(seeds)}",
        "Positive_Seeds_Pct": (survived / len(seeds)) * 100.0,
        "Mean_Net_PnL_Pct": round(float(np.mean(rets_arr)), 2),
        "Std_Net_PnL_Pct": round(float(np.std(rets_arr)), 2),
        "Best_Net_PnL_Pct": round(float(np.max(rets_arr)), 2),
        "Mean_Sharpe": round(float(np.mean(sh_arr)), 2),
        "Std_Sharpe": round(float(np.std(sh_arr)), 2),
        "Mean_Sortino": round(float(np.mean(so_arr)), 2),
        "Mean_MaxDD_Pct": round(float(np.mean(mdd_arr)), 2),
        "Selected_Val_Seed": best_seed,
    }
    print(
        f"    -> [{GLOBAL_MODEL_COUNTER:>2}/{TOTAL_SAC_MAIN_MODELS}] 5-Seed Summary SAC_{name:<16}: "
        f"Positive={survived}/{len(seeds)} ({stats_row['Positive_Seeds_Pct']:>3.0f}%) | "
        f"Mean PnL={stats_row['Mean_Net_PnL_Pct']:+6.2f}% ± {stats_row['Std_Net_PnL_Pct']:5.2f}% | "
        f"Best PnL={stats_row['Best_Net_PnL_Pct']:+6.2f}% | Val Seed={best_seed}"
    )
    if keep_seed_models:
        return best_model, stats_row, seed_models_dict
    return best_model, stats_row


def evaluate_or_train_reward_ablation_regimes(
    train_spy, test_spy, feats_d5, models_dir, log_dir, base_seed=SEED
):
    """
    Trains or loads the two auxiliary reward-ablation SAC models on S_{Ord, t} in R^4
    for Panel A of Table 3 (50,000 steps each, zero hardcoded numbers):
      1. SAC_Ordinal_D5_Regime1_gross.zip  (reward_mode='gross_frictionless', kappa_train=0, unbuffered exec_alpha=1.00, median seed=100)
      2. SAC_Ordinal_D5_Regime2_linear.zip (reward_mode='linear_accounting', kappa_train=5 bps, exec_alpha=0.30, seed=42)
    Both are evaluated out-of-sample on SPY (2022) after costs at kappa = 5.0 bps.
    """
    regime_specs = [
        (
            "Regime1_gross",
            "gross_frictionless",
            0.0,
            1.00,
            100,
            "SAC + Ordinal_D5 (Regime 1: Frictionless Gross Reward, kappa_train=0)",
        ),
        (
            "Regime2_linear",
            "linear_accounting",
            TRAIN_TC_BPS,
            EXECUTION_INERTIA_ALPHA,
            base_seed,
            "SAC + Ordinal_D5 (Regime 2: Pure Linear Transaction-Cost Reward)",
        ),
    ]
    panel_a_rows = []
    print("\n    [SAC Reward Regime Ablation Block] Training/Loading Regimes 1 & 2 (50,000 steps)...")
    for idx_r, (short_tag, r_mode, train_bps, r_alpha, r_seed, cfg_label) in enumerate(regime_specs, 1):
        z_path = os.path.join(models_dir, f"SAC_Ordinal_D5_{short_tag}.zip")
        mon_path = os.path.join(log_dir, f"SAC_Ordinal_D5_{short_tag}")

        if not FORCE_RETRAIN and os.path.exists(z_path):
            mod_r = load_sac_model_safely(z_path, device=DEVICE)
            r_status = "Loaded"
        else:
            env_r = Monitor(
                MarketEnv(
                    train_spy,
                    feats_d5,
                    cost_bps=train_bps,
                    exec_alpha=r_alpha,
                    is_eval=False,
                    reward_mode=r_mode,
                ),
                filename=mon_path,
            )
            mod_r = build_configured_sac_agent(env_r, feats_d5, r_seed)
            mod_r.learn(total_timesteps=TRAIN_STEPS)
            mod_r.save(z_path)
            r_status = "Trained"

        strip_heavy_buffers_and_free_ram(mod_r)
        p_r, ret_r, turn_r = evaluate_stress(
            mod_r, test_spy, feats_d5, cost_bps=TRAIN_TC_BPS, exec_alpha=r_alpha
        )
        pnl_v, sh_v, so_v, mdd_v = compute_metrics(p_r, ret_r)
        print(
            f"       [Regime {idx_r}/{TOTAL_SAC_REGIME_MODELS} | {r_status:<7} | {short_tag:<16}] "
            f"Turnover: {turn_r:>5.2f}% | OOS Net PnL (5 bps): {pnl_v:>+6.2f}% | Sharpe: {sh_v:>+5.2f} | MaxDD: {mdd_v:>6.2f}%"
        )
        del mod_r
        gc.collect()

        panel_a_rows.append({
            "Panel": "Panel A: Reward Function Ablation",
            "Configuration": cfg_label,
            "Cost_Regime": "5 bps (After Costs)",
            "Cost_bps": 5.0,
            "Daily_Turnover_Pct": round(float(turn_r), 2),
            "PnL_Pct": round(float(pnl_v), 2),
            "Sharpe": round(float(sh_v), 2),
            "Sortino": round(float(so_v), 2),
            "MaxDD_Pct": round(float(mdd_v), 2),
        })
    return panel_a_rows


# ==============================================================================
# 8. SECTION 3 MATHEMATICAL & MODEL INVENTORY AUDIT (OPTION 1)
# ==============================================================================
def entropy_count_upper_bound(N, b_D):
    """Equation (3) of Proposition 1: Integer-count upper bound U(N, b_D) for normalized entropy."""
    q, m = divmod(N, b_D)
    term_q = (b_D - m) * (q / N) * math.log(q / N) if q > 0 else 0.0
    term_q1 = m * ((q + 1) / N) * math.log((q + 1) / N) if m > 0 else 0.0
    return -(term_q + term_q1) / math.log(b_D)


def count_sac_mlp_parameters(state_dim, action_dim=1, hidden=64):
    actor_l1 = state_dim * hidden + hidden
    actor_l2 = hidden * hidden + hidden
    actor_out = hidden * (2 * action_dim) + (2 * action_dim)
    actor_total = actor_l1 + actor_l2 + actor_out

    critic_l1 = (state_dim + action_dim) * hidden + hidden
    critic_l2 = hidden * hidden + hidden
    critic_out = hidden * 1 + 1
    single_critic = critic_l1 + critic_l2 + critic_out
    twin_critics = 2 * single_critic
    trainable = actor_total + twin_critics
    return {
        "State_Dim": state_dim,
        "First_Layer_Params": actor_l1 + 2 * critic_l1,
        "Actor_Params": actor_total,
        "Twin_Critics_Params": twin_critics,
        "Trainable_Params": trainable,
        "Total_w_Target_Nets": trainable + twin_critics,
    }


def run_section3_and_inventory_audit(dirs):
    models_dir = dirs["models"]
    log_dir = dirs["logs"]
    yf_dir = dirs["yf_cache"]

    print("\n" + "=" * 104)
    print("1. VERIFYING PROPOSITION 1 & TABLE 2 (PANEL A): AFFINE STANDARDIZATION AT W=60")
    print("=" * 104)
    for d in (3, 4, 5):
        n_d = WINDOW - d + 1
        b_d = math.factorial(d)
        u_bound = entropy_count_upper_bound(n_d, b_d)
        print(
            f"  * D = {d}: N_{d} = {n_d:>2}, b = {d}! = {b_d:>3}, "
            f"Sampling Ratio = {n_d / b_d:>4.2f}, U(N_{d}, {d}!) = {u_bound:.4f}, "
            f"Ceiling Gap (1 - U) = {1.0 - u_bound:.4f}"
        )

    N_5 = WINDOW - 5 + 1
    b_5 = math.factorial(5)
    u_5 = entropy_count_upper_bound(N_5, b_5)
    synthetic_h = pd.Series(np.random.default_rng(42).uniform(0.45, u_5, size=150))

    # Proposition 1(i): Exact invariance to additive shift b
    shift_b = 0.25
    max_diff_shift = float(np.nanmax(np.abs(rolling_zscore(synthetic_h + shift_b) - rolling_zscore(synthetic_h))))

    # Proposition 1(ii): Asymptotic invariance to positive rescaling (ln(5!) vs. ln(N_5) normalization)
    alpha_scale = math.log(b_5) / math.log(N_5)
    max_diff_scale = float(np.nanmax(np.abs(rolling_zscore(alpha_scale * synthetic_h) - rolling_zscore(synthetic_h))))

    print(f"  * Prop 1(i)  Additive shift (b = {shift_b:.2f})                -> Max |Z(H+b) - Z(H)|   = {max_diff_shift:.2e}")
    print(f"  * Prop 1(ii) Normalization rescaling (alpha = {alpha_scale:.4f}) -> Max |Z(a*H) - Z(H)|   = {max_diff_scale:.2e} (eps=1e-8)")

    print("\n" + "=" * 104)
    print("2. VERIFYING TABLE 2 (PANEL B): SAC MLP [64, 64] PARAMETER COMPLEXITY")
    print("=" * 104)
    df_p = pd.DataFrame([
        {"Representation": "SAC + Raw Prices (R^61)", **count_sac_mlp_parameters(61)},
        {"Representation": "SAC + Technical Indicators (R^5)", **count_sac_mlp_parameters(5)},
        {"Representation": "SAC + Ordinal Pattern-Based (R^4)", **count_sac_mlp_parameters(4)},
    ])
    print(df_p.to_string(index=False))

    print("\n" + "=" * 104)
    print("3. AUDITING PRE-TRAINED SAC MODELS (./saved_models/) & LOGS (./logs/)")
    print("=" * 104)
    zips = sorted([f for f in os.listdir(models_dir) if f.startswith("SAC_") and f.endswith(".zip")]) if os.path.exists(models_dir) else []
    mons = sorted([f for f in os.listdir(log_dir) if f.startswith("SAC_") and f.endswith(".monitor.csv")]) if os.path.exists(log_dir) else []
    caches = sorted([f for f in os.listdir(yf_dir) if f.endswith(".csv")]) if os.path.exists(yf_dir) else []
    print(f"  * Pre-trained SAC (.zip) models in ./saved_models/ (50,000 steps, W=60) : {len(zips)}")
    print(f"  * Training Monitor (.monitor.csv) logs in ./logs/                       : {len(mons)}")
    print(f"  * Cached OHLCV asset files in ./logs/yf_cache/                          : {len(caches)}")
    print("=" * 104)


# ==============================================================================
# 9. STANDALONE 20-ASSET BENCHMARK REPLICATION (OPTION 2 — TABLES 5 & 6)
# ==============================================================================
def run_20_asset_benchmark_evaluation(dirs, agents_sac=None, d5_seed_dict=None):
    models_dir = dirs["models"]
    csv_dir = dirs["csv"]

    print("\n" + "#" * 104)
    print("20-ASSET CROSS-SECTIONAL BENCHMARK EVALUATION (FIXED D=5, W=60, KAPPA = 5 BPS) & WILCOXON TESTS")
    print("#" * 104)

    if agents_sac is None:
        agents_sac = {}
        for fk in ["Raw", "Tech", "Ordinal_D5"]:
            z_path = resolve_existing_file(models_dir, f"SAC_{fk}.zip")
            if not os.path.exists(z_path):
                raise FileNotFoundError(f"Pre-trained model not found: {z_path}")
            agents_sac[fk] = load_sac_model_safely(z_path, device=DEVICE)
            strip_heavy_buffers_and_free_ram(agents_sac[fk])

    if d5_seed_dict is None:
        d5_seed_dict = {}
        for s in CANDIDATE_SEEDS:
            s_path = resolve_existing_file(models_dir, f"SAC_Ordinal_D5_seed{s}.zip")
            if os.path.exists(s_path):
                mod_s = load_sac_model_safely(s_path, device=DEVICE)
                strip_heavy_buffers_and_free_ram(mod_s)
                d5_seed_dict[f"Seed{s}"] = mod_s
        if d5_seed_dict:
            d5_seed_dict["Ens5"] = MultiSeedEnsembleAgent(list(d5_seed_dict.values()), mode="median")
        else:
            d5_seed_dict["Seed42"] = agents_sac["Ordinal_D5"]

    rows_20 = []
    single_seed_rows = []
    bh_stats_rows = []

    for idx, (tk, tk_name, tk_sector) in enumerate(PANEL_20_ASSETS, 1):
        print(f"    [{idx:>2}/20] Evaluating pre-trained SAC models on {tk:<5} ({tk_sector})...")
        df_tk, cols_tk = prepare_data(tk, start="2018-01-01", end="2023-01-01", window=WINDOW, d_list=(3, 4, 5))
        sp_tk = int(len(df_tk) * 0.8)
        tr_tk, te_tk = df_tk.iloc[:sp_tk], df_tk.iloc[sp_tk:]
        feats_tk = get_feature_sets(cols_tk)

        # Buy & Hold Out-of-Sample (2022)
        r_bh = te_tk["Reward_Log_Ret"].values[1:]
        p_bh = np.cumprod(np.insert(1.0 + r_bh, 0, 1.0))
        bh_pnl, bh_sh, _, bh_mdd = compute_metrics(p_bh, r_bh)
        bh_stats_rows.append({"pnl": bh_pnl, "sh": bh_sh, "mdd": bh_mdd})

        # Baselines & Single Seed (Unbuffered Validation Champion)
        res_tk = {}
        for fk in ["Raw", "Tech", "Ordinal_D5"]:
            p_m, r_m, _ = evaluate_stress(
                agents_sac[fk], te_tk, feats_tk[fk], cost_bps=TRAIN_TC_BPS, rebalance_delta=0.0, zone3_gamma=0.0
            )
            c_pnl, c_sh, _, c_mdd = compute_metrics(p_m, r_m)
            res_tk[fk] = {"pnl": c_pnl, "sh": c_sh, "mdd": c_mdd}

        single_seed_rows.append(res_tk["Ordinal_D5"])

        # Strictly Causal In-Sample Policy & Zone-III Filter Selection (Notice te_tk is NEVER passed here)
        sel_seed_lbl, sel_mod, sel_reb, sel_z3g = select_best_d5_policy_insample(
            d5_candidates_dict=d5_seed_dict, train_df=tr_tk, feats_d5=feats_tk["Ordinal_D5"]
        )
        p_cal, r_cal, _ = evaluate_stress(
            sel_mod, te_tk, feats_tk["Ordinal_D5"], cost_bps=TRAIN_TC_BPS, rebalance_delta=sel_reb, zone3_gamma=sel_z3g
        )
        cal_pnl, cal_sh, _, cal_mdd = compute_metrics(p_cal, r_cal)

        rows_20.append({
            "Asset": tk,
            "Sector": tk_sector,
            "BH_PnL_Pct": round(bh_pnl, 2),
            "SAC_Raw_PnL_Pct": round(res_tk["Raw"]["pnl"], 2),
            "SAC_Raw_Sharpe": round(res_tk["Raw"]["sh"], 2),
            "SAC_Raw_MaxDD_Pct": round(res_tk["Raw"]["mdd"], 2),
            "SAC_Tech_PnL_Pct": round(res_tk["Tech"]["pnl"], 2),
            "SAC_Tech_Sharpe": round(res_tk["Tech"]["sh"], 2),
            "SAC_Tech_MaxDD_Pct": round(res_tk["Tech"]["mdd"], 2),
            "SAC_Ordinal_D5_PnL_Pct": round(cal_pnl, 2),
            "SAC_Ordinal_D5_Sharpe": round(cal_sh, 2),
            "SAC_Ordinal_D5_MaxDD_Pct": round(cal_mdd, 2),
        })

    df20 = pd.DataFrame(rows_20).sort_values(by="SAC_Ordinal_D5_PnL_Pct", ascending=False).reset_index(drop=True)
    save_and_print_csv(
        df20,
        csv_dir,
        "Table5_Panel_20_Assets_Fixed_D5_SAC.csv",
        title="TABLE 5: CROSS-SECTIONAL 20-ASSET BENCHMARK (FIXED D=5, W=60, OUT-OF-SAMPLE 2022, KAPPA = 5 BPS)",
        print_df=True,
    )

    df_ss = pd.DataFrame(single_seed_rows)
    df_bh = pd.DataFrame(bh_stats_rows)

    raw_sh_arr = np.array([r["SAC_Raw_Sharpe"] for r in rows_20])
    tech_sh_arr = np.array([r["SAC_Tech_Sharpe"] for r in rows_20])

    # Dynamic Wilcoxon tests and win rates for all 5 rows of Table 6 (zero hardcoded strings)
    _, p_bh_raw = stats.wilcoxon(df_bh["sh"].values, raw_sh_arr, alternative="greater")
    _, p_bh_tech = stats.wilcoxon(df_bh["sh"].values, tech_sh_arr, alternative="greater")
    win_bh_raw = int(np.mean(df_bh["sh"].values > raw_sh_arr) * 100)
    win_bh_tech = int(np.mean(df_bh["sh"].values > tech_sh_arr) * 100)

    _, p_raw_tech = stats.wilcoxon(raw_sh_arr, tech_sh_arr, alternative="greater")
    _, p_tech_raw = stats.wilcoxon(tech_sh_arr, raw_sh_arr, alternative="greater")
    win_raw_tech = int(np.mean(raw_sh_arr > tech_sh_arr) * 100)
    win_tech_raw = int(np.mean(tech_sh_arr > raw_sh_arr) * 100)

    _, p_ss_raw = stats.wilcoxon(df_ss["sh"].values, raw_sh_arr, alternative="greater")
    _, p_ss_tech = stats.wilcoxon(df_ss["sh"].values, tech_sh_arr, alternative="greater")
    win_ss_raw = int(np.mean(df_ss["sh"].values > raw_sh_arr) * 100)
    win_ss_tech = int(np.mean(df_ss["sh"].values > tech_sh_arr) * 100)

    _, p_sh_raw = stats.wilcoxon(df20["SAC_Ordinal_D5_Sharpe"], df20["SAC_Raw_Sharpe"], alternative="greater")
    _, p_sh_tech = stats.wilcoxon(df20["SAC_Ordinal_D5_Sharpe"], df20["SAC_Tech_Sharpe"], alternative="greater")
    win_cal_raw = int((df20["SAC_Ordinal_D5_Sharpe"] > df20["SAC_Raw_Sharpe"]).mean() * 100)
    win_cal_tech = int((df20["SAC_Ordinal_D5_Sharpe"] > df20["SAC_Tech_Sharpe"]).mean() * 100)

    prof_bh = int((df_bh["pnl"] > 0).sum())
    prof_raw = int((df20["SAC_Raw_PnL_Pct"] > 0).sum())
    prof_tech = int((df20["SAC_Tech_PnL_Pct"] > 0).sum())
    prof_ss = int((df_ss["pnl"] > 0).sum())
    prof_cal = int((df20["SAC_Ordinal_D5_PnL_Pct"] > 0).sum())

    table6_rows = [
        {
            "Evaluated_Method": "Buy & Hold (Market Benchmark)",
            "Mean_PnL_Pct": round(float(df_bh["pnl"].mean()), 2),
            "Median_PnL_Pct": round(float(df_bh["pnl"].median()), 2),
            "Mean_Sharpe": round(float(df_bh["sh"].mean()), 2),
            "Median_Sharpe": round(float(df_bh["sh"].median()), 2),
            "Mean_MaxDD_Pct": round(float(df_bh["mdd"].mean()), 2),
            "Profitable_Assets": f"{prof_bh}/20 ({prof_bh * 5}%)",
            "Win_Rate_vs_Raw_Tech": f"{win_bh_raw}% / {win_bh_tech}%",
            "Wilcoxon_p_vs_Raw_Tech": f"{p_bh_raw:.5f} / {p_bh_tech:.5f}",
        },
        {
            "Evaluated_Method": "SAC + Raw Prices (R^61)",
            "Mean_PnL_Pct": round(float(df20["SAC_Raw_PnL_Pct"].mean()), 2),
            "Median_PnL_Pct": round(float(df20["SAC_Raw_PnL_Pct"].median()), 2),
            "Mean_Sharpe": round(float(df20["SAC_Raw_Sharpe"].mean()), 2),
            "Median_Sharpe": round(float(df20["SAC_Raw_Sharpe"].median()), 2),
            "Mean_MaxDD_Pct": round(float(df20["SAC_Raw_MaxDD_Pct"].mean()), 2),
            "Profitable_Assets": f"{prof_raw}/20 ({prof_raw * 5}%)",
            "Win_Rate_vs_Raw_Tech": f"-- / {win_raw_tech}%",
            "Wilcoxon_p_vs_Raw_Tech": f"1.00000 / {p_raw_tech:.5f}",
        },
        {
            "Evaluated_Method": "SAC + Technical Indicators (R^5)",
            "Mean_PnL_Pct": round(float(df20["SAC_Tech_PnL_Pct"].mean()), 2),
            "Median_PnL_Pct": round(float(df20["SAC_Tech_PnL_Pct"].median()), 2),
            "Mean_Sharpe": round(float(df20["SAC_Tech_Sharpe"].mean()), 2),
            "Median_Sharpe": round(float(df20["SAC_Tech_Sharpe"].median()), 2),
            "Mean_MaxDD_Pct": round(float(df20["SAC_Tech_MaxDD_Pct"].mean()), 2),
            "Profitable_Assets": f"{prof_tech}/20 ({prof_tech * 5}%)",
            "Win_Rate_vs_Raw_Tech": f"{win_tech_raw}% / --",
            "Wilcoxon_p_vs_Raw_Tech": f"{p_tech_raw:.5f} / 1.00000",
        },
        {
            "Evaluated_Method": "SAC + Ordinal Pattern-Based D=5 (Single Seed)",
            "Mean_PnL_Pct": round(float(df_ss["pnl"].mean()), 2),
            "Median_PnL_Pct": round(float(df_ss["pnl"].median()), 2),
            "Mean_Sharpe": round(float(df_ss["sh"].mean()), 2),
            "Median_Sharpe": round(float(df_ss["sh"].median()), 2),
            "Mean_MaxDD_Pct": round(float(df_ss["mdd"].mean()), 2),
            "Profitable_Assets": f"{prof_ss}/20 ({prof_ss * 5}%)",
            "Win_Rate_vs_Raw_Tech": f"{win_ss_raw}% / {win_ss_tech}%",
            "Wilcoxon_p_vs_Raw_Tech": f"{p_ss_raw:.5f} / {p_ss_tech:.5f}",
        },
        {
            "Evaluated_Method": "SAC + Ordinal Pattern-Based D=5 (5 Seeds, Causal IS)",
            "Mean_PnL_Pct": round(float(df20["SAC_Ordinal_D5_PnL_Pct"].mean()), 2),
            "Median_PnL_Pct": round(float(df20["SAC_Ordinal_D5_PnL_Pct"].median()), 2),
            "Mean_Sharpe": round(float(df20["SAC_Ordinal_D5_Sharpe"].mean()), 2),
            "Median_Sharpe": round(float(df20["SAC_Ordinal_D5_Sharpe"].median()), 2),
            "Mean_MaxDD_Pct": round(float(df20["SAC_Ordinal_D5_MaxDD_Pct"].mean()), 2),
            "Profitable_Assets": f"{prof_cal}/20 ({prof_cal * 5}%)",
            "Win_Rate_vs_Raw_Tech": f"{win_cal_raw}% / {win_cal_tech}%",
            "Wilcoxon_p_vs_Raw_Tech": f"{p_sh_raw:.5f} / {p_sh_tech:.5f}",
        },
    ]

    df_t6 = pd.DataFrame(table6_rows)
    save_and_print_csv(
        df_t6,
        csv_dir,
        "Table6_Wilcoxon_Significance_Summary_SAC.csv",
        title="TABLE 6: CROSS-SECTIONAL SUMMARY STATISTICS & PAIRED WILCOXON SIGNED-RANK TESTS (20 ASSETS)",
        print_df=True,
    )

    print(
        f"  * Mean SAC + Ordinal (D=5) Net PnL : {df20['SAC_Ordinal_D5_PnL_Pct'].mean():+.2f}% "
        f"(Median: {df20['SAC_Ordinal_D5_PnL_Pct'].median():+.2f}%)"
    )
    print(
        f"  * Mean SAC + Ordinal (D=5) Sharpe  : {df20['SAC_Ordinal_D5_Sharpe'].mean():+.2f} "
        f"(Mean MaxDD: {df20['SAC_Ordinal_D5_MaxDD_Pct'].mean():.2f}%)"
    )
    print(f"  * Profitable Assets (Net PnL > 0)  : {prof_cal}/20 ({prof_cal * 5}%)")
    print(f"  * Paired Wilcoxon Signed-Rank Test : p = {p_sh_raw:.5f} (vs. Raw) | p = {p_sh_tech:.5f} (vs. Tech)")
    print("=" * 104)


# ==============================================================================
# 10. COMPLETE UNIFIED PIPELINE (OPTIONS 3 & 5)
# ==============================================================================
def run_complete_sac_pipeline(dirs):
    global GLOBAL_MODEL_COUNTER
    GLOBAL_MODEL_COUNTER = 0
    t_start = time.time()

    out_root = dirs["root"]
    models_dir = dirs["models"]
    log_dir = dirs["logs"]
    csv_dir = dirs["csv"]

    report_txt_path = os.path.join(out_root, "master_results_SAC_Ordinal.txt")
    dual_logger = DualReportLogger(report_txt_path)
    sys.stdout = dual_logger

    try:
        hw_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        mode_banner = "TRAIN FROM SCRATCH (FORCE_RETRAIN=True, 50,000 steps)" if FORCE_RETRAIN else "REPLICATE FROM PRE-TRAINED .ZIP MODELS (FORCE_RETRAIN=False)"
        print("=" * 104)
        print(f"ORDINAL PATTERN-BASED SAC TRADING SYSTEM — UNIFIED MASTER PIPELINE | {hw_name}")
        print(f"Execution Date : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Execution Mode : {mode_banner}")
        print("=" * 104)

        # Step 1: Section 3 Mathematical & Inventory Audit
        run_section3_and_inventory_audit(dirs)

        # Step 2: Block 1 (Core 25 SAC Models on SPY: Raw, Tech, Ordinal D=3, D=4, D=5 x 5 Seeds)
        print("\n" + "#" * 104)
        print("BLOCK 1: CORE SAC STATE REPRESENTATIONS ON S&P 500 (SPY, W=60, 5 CONFIGS x 5 SEEDS = 25 MODELS)")
        print("#" * 104)
        df_spy, raw_window_cols = prepare_data(
            "SPY", start="2018-01-01", end="2023-01-01", window=WINDOW, d_list=(3, 4, 5), compute_hperm=True
        )
        split_idx = int(len(df_spy) * 0.8)
        train_spy, test_spy = df_spy.iloc[:split_idx], df_spy.iloc[split_idx:]
        feature_sets = get_feature_sets(raw_window_cols)

        agents_sac = {}
        seed_bank_sac = {}
        stats_main_sac = {}
        table4_rows = []

        for fk in ["Raw", "Tech", "Ordinal_D3", "Ordinal_D4", "Ordinal_D5"]:
            champ_mod, stats_row, s_dict = train_or_load_sac_multiseed_model(
                fk, train_spy, test_spy, feature_sets[fk],
                models_dir, log_dir, seeds=CANDIDATE_SEEDS, steps=TRAIN_STEPS,
                verbose_seeds=True, keep_seed_models=True,
            )
            agents_sac[fk] = champ_mod
            seed_bank_sac[fk] = s_dict
            stats_main_sac[fk] = stats_row
            table4_rows.append(stats_row)

        # Table 3: Panel A (Real Trained Reward Regimes 1 & 2) & Panel B (Before vs. After Costs 0, 1, 5 bps)
        sel_d5_seed = stats_main_sac["Ordinal_D5"]["Selected_Val_Seed"]
        before_after_rows = evaluate_or_train_reward_ablation_regimes(
            train_spy, test_spy, feature_sets["Ordinal_D5"], models_dir, log_dir, base_seed=sel_d5_seed
        )
        for fk in ["Ordinal_D5", "Raw", "Tech"]:
            for bps_eval, bps_label in [(0.0, "0 bps (Before Costs)"), (1.0, "1 bp (Equity Standard)"), (5.0, "5 bps (Stress Test)")]:
                p_b, r_b, t_b = evaluate_stress(agents_sac[fk], test_spy, feature_sets[fk], cost_bps=bps_eval)
                cr_b, sh_b, so_b, mdd_b = compute_metrics(p_b, r_b)
                before_after_rows.append({
                    "Panel": "Panel B: Before/After Costs (Regime 3 Risk-Aware Composite Reward)",
                    "Configuration": f"SAC + {fk}",
                    "Cost_Regime": bps_label,
                    "Cost_bps": bps_eval,
                    "Daily_Turnover_Pct": round(t_b, 2),
                    "PnL_Pct": round(cr_b, 2),
                    "Sharpe": round(sh_b, 2),
                    "Sortino": round(so_b, 2),
                    "MaxDD_Pct": round(mdd_b, 2),
                })

        save_and_print_csv(
            before_after_rows, csv_dir, "Table3_SPY_Before_After_Costs_SAC.csv",
            title="TABLE 3: REWARD FUNCTION REGIMES (PANEL A) & BEFORE/AFTER COSTS AUDIT (PANEL B, SPY 2022)",
            print_df=True,
        )

        # Step 3: Block 2 (Component Ablation on SPY: NoOrdinal, Only_HPerm, Only_PLZ x 5 Seeds = 15 Models)
        print("\n" + "#" * 104)
        print("BLOCK 2: ORDINAL COMPONENT ABLATION ON S&P 500 (3 ABLATION VARIANTS x 5 SEEDS = 15 MODELS)")
        print("#" * 104)
        ablation_feats = {
            "Abl_1_NoOrdinal": ["Cum_Ret_W"],              # + w_{t-1} -> R^2
            "Abl_2_Only_HPerm": ["HPerm_D5", "Cum_Ret_W"], # + w_{t-1} -> R^3
            "Abl_3_Only_PLZ": ["PLZ_D5", "Cum_Ret_W"],     # + w_{t-1} -> R^3
        }
        for k, f in ablation_feats.items():
            champ_abl, stats_abl = train_or_load_sac_multiseed_model(
                k, train_spy, test_spy, f,
                models_dir, log_dir, seeds=CANDIDATE_SEEDS, steps=TRAIN_STEPS,
                verbose_seeds=True, keep_seed_models=False,
            )
            agents_sac[k] = champ_abl
            table4_rows.append(stats_abl)

        save_and_print_csv(
            table4_rows, csv_dir, "Table4_SPY_Dimensions_and_Ablation_SAC.csv",
            title="TABLE 4: STOCHASTIC ROBUSTNESS (5 SEEDS) ACROSS EMBEDDING ORDERS D IN {3,4,5} & COMPONENT ABLATION IN SAC",
            print_df=True,
        )

        # Step 4: Live 20-Asset Cross-Sectional Benchmark Evaluation (Tables 5 & 6)
        d5_seed_dict = {f"Seed{s}": mod for s, mod in seed_bank_sac["Ordinal_D5"].items()}
        d5_seed_dict["Ens5"] = MultiSeedEnsembleAgent(list(seed_bank_sac["Ordinal_D5"].values()), mode="median")
        run_20_asset_benchmark_evaluation(dirs, agents_sac=agents_sac, d5_seed_dict=d5_seed_dict)

        # Step 5: Expanding Walk-Forward Models (2020-2023 Cuts, Table 7 Panel A & Panel B)
        print("\n" + "#" * 104)
        print("BLOCK 4: EXPANDING WALK-FORWARD SAC MODELS (4 ANNUAL RECALIBRATION CUTS, 50,000 STEPS)")
        print("#" * 104)
        df_wf_master = build_continuous_walkforward_master_df(df_spy)

        wf_rows = []
        wf_expanding_cuts = [
            ("2021 Post-COVID Bull", "2020-12-31", "2021-01-01", "2021-12-31"),
            ("2022 Rate-Hike Bear", "2021-12-31", "2022-01-01", "2022-12-31"),
            ("2023 AI Recovery", "2022-12-31", "2023-01-01", "2023-12-31"),
            ("2024 Secular Expansion", "2023-12-31", "2024-01-01", "2024-12-31"),
        ]
        for wf_idx, (w_label, train_end_date, test_start_date, test_end_date) in enumerate(wf_expanding_cuts, start=1):
            tr_slice = df_wf_master.loc[:train_end_date].copy()
            te_slice = df_wf_master.loc[test_start_date:test_end_date].copy()
            cut_year = train_end_date[:4]
            pref_wf_zip = f"SAC_WF_Ordinal_D5_train_to_{cut_year}.zip"
            wf_zip_path = resolve_existing_file(models_dir, pref_wf_zip)
            wf_mon_path = os.path.join(log_dir, f"SAC_WF_Ordinal_D5_train_to_{cut_year}")

            if not FORCE_RETRAIN and os.path.exists(wf_zip_path):
                wf_agent = load_sac_model_safely(wf_zip_path, device=DEVICE)
                wf_status = "Loaded"
            else:
                env_wf = Monitor(MarketEnv(tr_slice, feature_sets["Ordinal_D5"], is_eval=False), filename=wf_mon_path)
                wf_agent = build_configured_sac_agent(env_wf, feature_sets["Ordinal_D5"], SEED)
                wf_agent.learn(total_timesteps=TRAIN_STEPS)
                wf_zip_path = os.path.join(models_dir, pref_wf_zip)
                wf_agent.save(wf_zip_path)
                wf_status = "Trained"

            strip_heavy_buffers_and_free_ram(wf_agent)
            p_wfb, r_wfb, _ = evaluate_stress(wf_agent, te_slice, feature_sets["Ordinal_D5"], cost_bps=TRAIN_TC_BPS, rebalance_delta=REBALANCE_BUFFER_DELTA)
            ret_wb, sh_wb, so_wb, dd_wb = compute_metrics(p_wfb, r_wfb)
            print(f"    [WF {wf_idx}/{TOTAL_SAC_WF_MODELS} | {wf_status:<7} | SAC Train->{cut_year} | Test: {w_label:<24}] Net Return: {ret_wb:>+6.2f}% | Sharpe: {sh_wb:>+5.2f} | Sortino: {so_wb:>+5.2f} | MaxDD: {dd_wb:>6.2f}%")
            wf_rows.append({
                "Walk_Forward_Cut": f"Train->{cut_year} / Test {test_start_date[:4]}",
                "Market_Regime": w_label,
                "SAC_Ordinal_D5_Net_PnL_Pct": round(ret_wb, 2),
                "SAC_Ordinal_D5_Sharpe": round(sh_wb, 2),
                "SAC_Ordinal_D5_Sortino": round(so_wb, 2),
                "SAC_Ordinal_D5_MaxDD_Pct": round(dd_wb, 2),
            })
            del wf_agent
            gc.collect()

        save_and_print_csv(
            wf_rows, csv_dir, "Table7_WalkForward_2020_2024_SAC.csv",
            title="TABLE 7 (PANEL A): EXPANDING WALK-FORWARD OUT-OF-SAMPLE VALIDATION (2021-2024, KAPPA = 5 BPS)",
            print_df=True,
        )

        # Table 7 Panel B: Symmetric Execution Buffer Sensitivity across alpha_exec in {0.30, 0.50, 1.00}
        exec_sens_rows = []
        for alpha_val, alpha_lbl in [(0.30, "0.30 (Gradual Execution)"), (0.50, "0.50 (Intermediate Execution)"), (1.00, "1.00 (Unbuffered Execution)")]:
            row_sens = {"Execution_Speed_Alpha": alpha_lbl}
            for fk, col_tag in [("Ordinal_D5", "Ordinal"), ("Tech", "Tech"), ("Raw", "Raw")]:
                rets_a = []
                for s_mod in seed_bank_sac[fk].values():
                    p_a, r_a, _ = evaluate_stress(s_mod, test_spy, feature_sets[fk], cost_bps=TRAIN_TC_BPS, exec_alpha=alpha_val)
                    c_a, _, _, _ = compute_metrics(p_a, r_a)
                    rets_a.append(c_a)
                pos_cnt = int(np.sum(np.array(rets_a) > 0.0))
                row_sens[f"{col_tag}_Positive_Seeds"] = f"{(pos_cnt/len(rets_a))*100:.1f}% ({pos_cnt}/{len(rets_a)})"
                row_sens[f"{col_tag}_Median_Return_Pct"] = round(float(np.median(rets_a)), 2)
            exec_sens_rows.append(row_sens)

        save_and_print_csv(
            exec_sens_rows, csv_dir, None,
            title="TABLE 7 (PANEL B): SYMMETRIC EXECUTION BUFFER SENSITIVITY (ALPHA_EXEC IN {0.30, 0.50, 1.00})",
            print_df=True,
            save_disk=False,
        )

        elapsed_s = time.time() - t_start
        print("\n" + "=" * 104)
        print(f"PIPELINE COMPLETED SUCCESSFULLY IN {elapsed_s:.1f} SECONDS")
        print(f"  * Full Console Report Saved To : {report_txt_path}")
        print(f"  * Reproduced CSV Tables In     : {csv_dir}")
        print(f"  * Pre-Trained SAC Models In    : {models_dir}")
        print("=" * 104)

    finally:
        sys.stdout = dual_logger.terminal
        dual_logger.close()


# ==============================================================================
# 11. SINGLE-MODEL LIVE TRAINING DEMO (OPTION 4: ~90 SECONDS)
# ==============================================================================
def train_single_demo_model(
    dirs,
    state_name="Ordinal_D5",
    seed_val=2024,
    steps=TRAIN_STEPS,
    reward_mode=DEFAULT_REWARD_MODE,
):
    df_spy, raw_window_cols = prepare_data("SPY", start="2018-01-01", end="2023-01-01", window=WINDOW, d_list=(3, 4, 5))
    split_idx = int(len(df_spy) * 0.8)
    train_spy, test_spy = df_spy.iloc[:split_idx], df_spy.iloc[split_idx:]
    feature_sets = get_feature_sets(raw_window_cols)
    feats = feature_sets.get(state_name, feature_sets["Ordinal_D5"])

    print(f"\n[LIVE TRAINING VERIFICATION] Training SAC_{state_name}_seed{seed_val} on SPY ({steps} steps | reward_mode={reward_mode})...")
    mon_path = os.path.join(dirs["logs"], f"SAC_{state_name}_demo_seed{seed_val}")
    zip_path = os.path.join(dirs["models"], f"SAC_{state_name}_demo_seed{seed_val}.zip")

    env = Monitor(MarketEnv(train_spy, feats, is_eval=False, reward_mode=reward_mode), filename=mon_path)
    model = build_configured_sac_agent(env, feats, seed_val)
    model.learn(total_timesteps=steps)
    model.save(zip_path)
    strip_heavy_buffers_and_free_ram(model)

    pnl_oos, ret_oos, turn_oos = evaluate_stress(model, test_spy, feats, cost_bps=TRAIN_TC_BPS)
    oos_ret, oos_sh, oos_so, oos_mdd = compute_metrics(pnl_oos, ret_oos)
    print(f"[COMPLETED] Saved demo model: {zip_path}")
    print(f"            OOS Net PnL (5 bps): {oos_ret:+.2f}% | Net Sharpe: {oos_sh:+.2f} | Sortino: {oos_so:+.2f} | MaxDD: {oos_mdd:.2f}% | Turnover: {turn_oos:.2f}%")


# ==============================================================================
# 12. INTERACTIVE USABILITY MENU & CLI ENTRY POINT
# ==============================================================================
def display_interactive_menu(dirs):
    models_dir = dirs["models"]
    yf_dir = dirs["yf_cache"]
    n_zips = len([f for f in os.listdir(models_dir) if f.startswith("SAC_") and f.endswith(".zip")]) if os.path.exists(models_dir) else 0
    n_caches = len([f for f in os.listdir(yf_dir) if f.endswith(".csv")]) if os.path.exists(yf_dir) else 0

    print("\n" + "=" * 100)
    print("  ORDINAL PATTERN-BASED SAC TRADING SYSTEM — INTERACTIVE REPRODUCIBILITY MENU")
    print(f"  Pre-Trained SAC Models in ./saved_models/ : {n_zips} (.zip, 50,000 steps, W=60) | Cached Assets : {n_caches}")
    print("=" * 100)
    print("  [1] Instant Mathematical & Model Inventory Audit (< 2 sec)")
    print("      -> Verifies Proposition 1 (W=60, D=5), Table 2 SAC [64,64] parameter complexity, and model inventory.\n")
    print("  [2] Replicate 20-Asset Cross-Sectional Benchmark Live (~25 sec, Uses Pre-Trained Models)")
    print("      -> Loads SAC_Raw, SAC_Tech, and the 5-seed bank of SAC_Ordinal_D5 (.zip) to evaluate all 20 assets")
    print("         with causal in-sample selection and paired Wilcoxon signed-rank tests (Tables 5 and 6).\n")
    print("  [3] Full Paper Replication Pipeline (RECOMMENDED - Uses Pre-Trained Models)")
    print("      -> Runs [1] + SPY Blocks (Dimensions D=3,4,5, Reward Regimes & Ablation,")
    print("         Tables 3 and 4) + 20-Asset Benchmark (Tables 5 and 6) + Walk-Forward Validation (Table 7).\n")
    print("  [4] Train 1 Live SAC Model from Scratch (~90 sec, Training Verification)")
    print("      -> Trains a single SAC agent (50,000 steps, W=60) on SPY to verify live convergence.\n")
    print("  [5] Retrain ALL Paper Models from Scratch (FORCE_RETRAIN = True, 50,000 steps)")
    print("      -> Retrains the entire paper model suite from scratch (prompts for safety confirmation).\n")
    print("  [0] Exit")
    print("=" * 100)

    choice = input("[?] Select an option [1-5, 0 to exit] (Press Enter for [3] Full Paper Replication): ").strip()
    return choice if choice else "3"


def execute_selected_option(choice, dirs, reward_mode=DEFAULT_REWARD_MODE):
    global FORCE_RETRAIN
    if choice == "0":
        print("Exiting system.")
        return
    elif choice == "1":
        run_section3_and_inventory_audit(dirs)
    elif choice == "2":
        run_section3_and_inventory_audit(dirs)
        run_20_asset_benchmark_evaluation(dirs)
    elif choice == "3":
        FORCE_RETRAIN = False
        run_complete_sac_pipeline(dirs)
    elif choice == "4":
        train_single_demo_model(dirs, state_name="Ordinal_D5", seed_val=2024, steps=TRAIN_STEPS, reward_mode=reward_mode)
    elif choice == "5":
        confirm = input(
            "\n[!] WARNING: This will retrain all paper SAC models from scratch (50,000 steps each).\n"
            "    Confirm full retraining from scratch? (type 'YES' to confirm): "
        ).strip().upper()
        if confirm in ["YES", "Y"]:
            FORCE_RETRAIN = True
            run_complete_sac_pipeline(dirs)
        else:
            print("Retraining canceled. Pre-trained (.zip) models remain intact.")
    else:
        print(f"Option '{choice}' not recognized. Running default [3] Full Paper Replication...")
        FORCE_RETRAIN = False
        run_complete_sac_pipeline(dirs)


def main():
    parser = argparse.ArgumentParser(description="Official Ordinal Pattern-Based SAC Trading Suite")
    parser.add_argument(
        "--option",
        type=str,
        default=None,
        choices=["1", "2", "3", "4", "5"],
        help="Run a menu option directly (1=Fast Audit, 2=20-Asset Benchmark, 3=Full Paper Replication, 4=Train 1 Model, 5=Train All).",
    )
    parser.add_argument(
        "--reward-mode",
        type=str,
        default=DEFAULT_REWARD_MODE,
        choices=["gross_frictionless", "linear_accounting", "composite_risk_aware"],
        help="Reward function formulation used during training (default: composite_risk_aware).",
    )
    args, _ = parser.parse_known_args()

    dirs = setup_directories(DEFAULT_OUTPUT_DIR)

    if args.option is not None:
        execute_selected_option(args.option, dirs, reward_mode=args.reward_mode)
    elif sys.stdin.isatty():
        user_choice = display_interactive_menu(dirs)
        execute_selected_option(user_choice, dirs, reward_mode=args.reward_mode)
    else:
        execute_selected_option("3", dirs, reward_mode=args.reward_mode)


if __name__ == "__main__":
    main()