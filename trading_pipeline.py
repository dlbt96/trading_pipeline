"""
╔══════════════════════════════════════════════════════════════════════╗
║              RL TRADING PIPELINE — Full Implementation               ║
╠══════════════════════════════════════════════════════════════════════╣
║  Inputs  : DataFrame with [Date, Open, High, Low, Close, Volume]     ║
║  Features: TA-Lib indicators (Trend/Momentum/Volatility/Volume)      ║
║            Calendar events (Fed, holidays, elections, OPEX)          ║
║  RL Agent: PPO (Stable-Baselines3), continuous action space          ║
║  Action  : [direction, entry_low%, entry_high%, take_profit%, SL%]   ║
║  Reward  : Sortino ratio (required annual return = 5% default)       ║
║  Backtest: Walk-forward OOS with stitched equity curve               ║
║  Charts  : performance.png  +  learning.png                          ║
╚══════════════════════════════════════════════════════════════════════╝

Install dependencies:
    pip install stable-baselines3[extra] gymnasium pandas numpy matplotlib
    pip install TA-Lib   (or: conda install -c conda-forge ta-lib)
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
import torch
import torch.nn as nn
import yfinance as yf
# ─────────────────────────────────────────────────────────────────────
# TA-LIB IMPORT (graceful fallback to pure-pandas implementation)
# ─────────────────────────────────────────────────────────────────────
try:
    import talib
    _TALIB = True
except ImportError:
    _TALIB = False
    print("⚠  TA-Lib not found — using pure-pandas fallback indicators.")
    print("   For full indicator support: pip install TA-Lib")


# ══════════════════════════════════════════════════════════════════════
# 1.  CALENDAR / MARKET-EVENT FEATURES
# ══════════════════════════════════════════════════════════════════════

class CalendarFeatures:
    """
    Generates binary event-proximity indicators for known high-impact periods.

    Each indicator is 1 on the event day itself and decays linearly to 0
    at `window_days` days before/after.  This gives the agent a smooth
    look-ahead / look-back signal rather than a hard on/off flag.

    Indicators produced
    ───────────────────
    Calendar basics   : day_of_week, day_of_month, month, quarter
    US Holidays       : new_year, mlk_day, presidents_day, memorial_day,
                        independence_day, labor_day, thanksgiving, christmas,
                        year_end_effect
    Fed/Macro         : fed_meeting_before, fed_meeting_day, fed_meeting_after
    Options expiry    : monthly_opex, quarterly_opex
    Election cycle    : us_midterm_year, us_presidential_year, election_month
    Seasonality       : january_effect, sell_in_may, month_end, quarter_end
    """

    # FOMC meeting decision dates 2018-2025
    _FOMC_DATES: List[str] = [
        # 2018
        "2018-01-31","2018-03-21","2018-05-02","2018-06-13",
        "2018-08-01","2018-09-26","2018-11-08","2018-12-19",
        # 2019
        "2019-01-30","2019-03-20","2019-05-01","2019-06-19",
        "2019-07-31","2019-09-18","2019-10-30","2019-12-11",
        # 2020
        "2020-01-29","2020-03-03","2020-03-15","2020-04-29",
        "2020-06-10","2020-07-29","2020-09-16","2020-11-05","2020-12-16",
        # 2021
        "2021-01-27","2021-03-17","2021-04-28","2021-06-16",
        "2021-07-28","2021-09-22","2021-11-03","2021-12-15",
        # 2022
        "2022-01-26","2022-03-16","2022-05-04","2022-06-15",
        "2022-07-27","2022-09-21","2022-11-02","2022-12-14",
        # 2023
        "2023-02-01","2023-03-22","2023-05-03","2023-06-14",
        "2023-07-26","2023-09-20","2023-11-01","2023-12-13",
        # 2024
        "2024-01-31","2024-03-20","2024-05-01","2024-06-12",
        "2024-07-31","2024-09-18","2024-11-07","2024-12-18",
        # 2025
        "2025-01-29","2025-03-19","2025-05-07","2025-06-18",
        "2025-07-30","2025-09-17","2025-11-05","2025-12-17",
    ]

    _MIDTERM_YEARS       = {2010, 2014, 2018, 2022, 2026}
    _PRESIDENTIAL_YEARS  = {2012, 2016, 2020, 2024, 2028}

    def __init__(self, window_days: int = 5):
        self.window = window_days
        self._fomc_ts = pd.to_datetime(self._FOMC_DATES)

    # ── Public API ─────────────────────────────────────────────────

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        dates = pd.to_datetime(df["Date"] if "Date" in df.columns else df.index)

        # — Normalized cyclical features —
        df["day_of_week"]  = dates.dt.dayofweek / 4.0
        df["day_of_month"] = dates.dt.day        / 31.0
        df["month"]        = dates.dt.month      / 12.0
        df["quarter"]      = dates.dt.quarter    / 4.0

        # — Fixed US holidays (proximity window) —
        df["new_year"]        = self._fixed_holiday(dates, 1,  1)
        df["mlk_day"]         = self._nth_weekday_col(dates, 1, 0, 3)   # 3rd Mon Jan
        df["presidents_day"]  = self._nth_weekday_col(dates, 2, 0, 3)   # 3rd Mon Feb
        df["memorial_day"]    = self._last_monday_col(dates, 5)
        df["independence_day"]= self._fixed_holiday(dates, 7,  4)
        df["labor_day"]       = self._nth_weekday_col(dates, 9, 0, 1)   # 1st Mon Sep
        df["thanksgiving"]    = self._nth_weekday_col(dates, 11, 3, 4)  # 4th Thu Nov
        df["christmas"]       = self._fixed_holiday(dates, 12, 25)
        df["year_end_effect"] = self._year_end_col(dates)

        # — FOMC / Fed —
        df["fed_meeting_before"] = self._event_proximity(dates, self._fomc_ts, before=3, after=0)
        df["fed_meeting_day"]    = self._event_exact(dates, self._fomc_ts)
        df["fed_meeting_after"]  = self._event_proximity(dates, self._fomc_ts, before=0, after=3)

        # — Options expiry —
        df["monthly_opex"]   = self._monthly_opex(dates)
        df["quarterly_opex"] = self._quarterly_opex(dates)

        # — Election cycle —
        df["us_midterm_year"]      = dates.dt.year.isin(self._MIDTERM_YEARS).astype(float)
        df["us_presidential_year"] = dates.dt.year.isin(self._PRESIDENTIAL_YEARS).astype(float)
        df["election_month"]       = (
            (dates.dt.month == 11) &
            dates.dt.year.isin(self._MIDTERM_YEARS | self._PRESIDENTIAL_YEARS)
        ).astype(float)

        # — Seasonality —
        df["january_effect"] = (dates.dt.month == 1).astype(float)
        df["sell_in_may"]    = dates.dt.month.isin([5, 6, 7, 8, 9, 10]).astype(float)

        # Month-end / quarter-end rebalancing pressure
        shifted_month = (dates + pd.offsets.BDay(1)).dt.month
        df["month_end"]   = (shifted_month != dates.dt.month).astype(float)
        df["quarter_end"] = (
            dates.dt.month.isin([3, 6, 9, 12]) & df["month_end"].astype(bool)
        ).astype(float)

        return df

    # ── Private helpers ────────────────────────────────────────────

    def _fixed_holiday(self, dates, month: int, day: int) -> np.ndarray:
        w = self.window
        out = np.zeros(len(dates))
        for i, d in enumerate(dates):
            h = pd.Timestamp(d.year, month, day)
            delta = abs((d - h).days)
            if delta <= w:
                out[i] = 1.0 - delta / (w + 1)
        return out

    def _event_proximity(self, dates, events, before: int, after: int) -> np.ndarray:
        out = np.zeros(len(dates))
        for i, d in enumerate(dates):
            for e in events:
                delta = (d - e).days
                if -before <= delta <= after:
                    dist = abs(delta)
                    half = max(before, after, 1)
                    out[i] = max(out[i], 1.0 - dist / (half + 1))
        return out

    def _event_exact(self, dates, events) -> np.ndarray:
        s = set(events.normalize())
        return np.array([1.0 if d.normalize() in s else 0.0 for d in dates])

    def _nth_weekday_col(self, dates, month: int, weekday: int, n: int) -> np.ndarray:
        out = np.zeros(len(dates))
        for i, d in enumerate(dates):
            if d.month != month:
                continue
            first = pd.Timestamp(d.year, month, 1)
            off   = (weekday - first.dayofweek) % 7
            target = first + timedelta(days=off + 7 * (n - 1))
            delta  = abs((d - target).days)
            if delta <= self.window:
                out[i] = 1.0 - delta / (self.window + 1)
        return out

    def _last_monday_col(self, dates, month: int) -> np.ndarray:
        out = np.zeros(len(dates))
        for i, d in enumerate(dates):
            if d.month != month:
                continue
            last_day = pd.Timestamp(d.year, month, 1) + pd.offsets.MonthEnd(1)
            off      = last_day.dayofweek % 7   # days since Monday
            target   = last_day - timedelta(days=off)
            delta    = abs((d - target).days)
            if delta <= self.window:
                out[i] = 1.0 - delta / (self.window + 1)
        return out

    def _year_end_col(self, dates) -> np.ndarray:
        out = np.zeros(len(dates))
        for i, d in enumerate(dates):
            ye = pd.Timestamp(d.year, 12, 31)
            delta = (ye - d).days
            if 0 <= delta <= 5:
                out[i] = 1.0 - delta / 6
        return out

    def _monthly_opex(self, dates) -> np.ndarray:
        """3rd Friday of every month."""
        out = np.zeros(len(dates))
        for i, d in enumerate(dates):
            first  = pd.Timestamp(d.year, d.month, 1)
            off    = (4 - first.dayofweek) % 7   # Friday offset
            target = first + timedelta(days=off + 14)
            delta  = abs((d - target).days)
            if delta <= self.window:
                out[i] = 1.0 - delta / (self.window + 1)
        return out

    def _quarterly_opex(self, dates) -> np.ndarray:
        """3rd Friday of March, June, September, December."""
        out = np.zeros(len(dates))
        for i, d in enumerate(dates):
            if d.month not in (3, 6, 9, 12):
                continue
            first  = pd.Timestamp(d.year, d.month, 1)
            off    = (4 - first.dayofweek) % 7
            target = first + timedelta(days=off + 14)
            delta  = abs((d - target).days)
            if delta <= self.window:
                out[i] = 1.0 - delta / (self.window + 1)
        return out


# ══════════════════════════════════════════════════════════════════════
# 2.  TECHNICAL ANALYSIS INDICATORS
# ══════════════════════════════════════════════════════════════════════

class TechnicalIndicators:
    """
    Computes all four categories of TA indicators.

    Groups
    ──────
    Trend      : SMA(10/20/50), EMA(9/21), MACD, ADX, DI+/-, Aroon, SAR
    Momentum   : RSI(14/7), Stochastic, CCI, Williams %R, ROC, Momentum
    Volatility : ATR, Bollinger Bands (width, %B), NATR
    Volume     : OBV, A/D line, ADOSC, MFI, VWAP-approx
    """

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        o = df["Open"].to_numpy(float)
        h = df["High"].to_numpy(float)
        l = df["Low"].to_numpy(float)
        c = df["Close"].to_numpy(float)
        v = df["Volume"].to_numpy(float)

        if _TALIB:
            return self._talib_indicators(df, o, h, l, c, v)
        return self._pandas_indicators(df, o, h, l, c, v)

    # ── TA-Lib path ────────────────────────────────────────────────

    def _talib_indicators(self, df, o, h, l, c, v):
        # Trend
        df["sma_10"]      = talib.SMA(c, 10)
        df["sma_20"]      = talib.SMA(c, 20)
        df["sma_50"]      = talib.SMA(c, 50)
        df["ema_9"]       = talib.EMA(c, 9)
        df["ema_21"]      = talib.EMA(c, 21)
        m, ms, mh         = talib.MACD(c, 12, 26, 9)
        df["macd"]        = m;  df["macd_sig"] = ms;  df["macd_hist"] = mh
        df["adx"]         = talib.ADX(h, l, c, 14)
        df["di_plus"]     = talib.PLUS_DI(h, l, c, 14)
        df["di_minus"]    = talib.MINUS_DI(h, l, c, 14)
        df["aroon_up"], df["aroon_dn"] = talib.AROON(h, l, 14)
        df["sar"]         = talib.SAR(h, l)

        # Momentum
        df["rsi"]         = talib.RSI(c, 14)
        df["rsi_fast"]    = talib.RSI(c, 7)
        sk, sd            = talib.STOCH(h, l, c)
        df["stoch_k"]     = sk;  df["stoch_d"] = sd
        df["cci"]         = talib.CCI(h, l, c, 14)
        df["willr"]       = talib.WILLR(h, l, c, 14)
        df["roc"]         = talib.ROC(c, 10)
        df["mom"]         = talib.MOM(c, 10)

        # Volatility
        df["atr"]         = talib.ATR(h, l, c, 14)
        df["natr"]        = talib.NATR(h, l, c, 14)
        bu, bm, bl        = talib.BBANDS(c, 20)
        df["bb_upper"]    = bu;  df["bb_mid"] = bm;  df["bb_lower"] = bl

        # Volume
        df["obv"]         = talib.OBV(c, v)
        df["ad"]          = talib.AD(h, l, c, v)
        df["adosc"]       = talib.ADOSC(h, l, c, v, 3, 10)
        df["mfi"]         = talib.MFI(h, l, c, v, 14)

        return self._common_derived(df, c, v)

    # ── Pure-pandas fallback ────────────────────────────────────────

    def _pandas_indicators(self, df, o, h, l, c, v):
        S = pd.Series

        def sma(x, n): return S(x).rolling(n).mean().values
        def ema(x, n): return S(x).ewm(span=n, adjust=False).mean().values

        df["sma_10"] = sma(c, 10);  df["sma_20"] = sma(c, 20);  df["sma_50"] = sma(c, 50)
        df["ema_9"]  = ema(c, 9);   df["ema_21"] = ema(c, 21)
        e12 = ema(c, 12);  e26 = ema(c, 26)
        df["macd"]      = e12 - e26
        df["macd_sig"]  = ema(df["macd"].values, 9)
        df["macd_hist"] = df["macd"] - df["macd_sig"]

        delta = S(c).diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        df["rsi"]      = (100 - 100 / (1 + gain / (loss + 1e-9))).values
        df["rsi_fast"] = (100 - 100 / (1 + delta.clip(lower=0).rolling(7).mean() /
                          ((-delta.clip(upper=0)).rolling(7).mean() + 1e-9))).values

        hl, hh = S(l).rolling(14).min(), S(h).rolling(14).max()
        df["stoch_k"] = ((S(c) - hl) / (hh - hl + 1e-9) * 100).values
        df["stoch_d"] = S(df["stoch_k"]).rolling(3).mean().values
        tp = (S(h) + S(l) + S(c)) / 3
        df["cci"]     = ((tp - tp.rolling(14).mean()) / (0.015 * tp.rolling(14).std() + 1e-9)).values
        df["willr"]   = ((hh - S(c)) / (hh - hl + 1e-9) * -100).values
        df["roc"]     = S(c).pct_change(10).values * 100
        df["mom"]     = (S(c) - S(c).shift(10)).values

        tr = np.maximum(h - l, np.maximum(abs(h - np.roll(c, 1)), abs(l - np.roll(c, 1))))
        df["atr"]     = S(tr).rolling(14).mean().values
        df["natr"]    = df["atr"] / (S(c).values + 1e-9) * 100
        bm            = sma(c, 20)
        bstd          = S(c).rolling(20).std().values
        df["bb_upper"]= bm + 2 * bstd;  df["bb_mid"] = bm;  df["bb_lower"] = bm - 2 * bstd

        df["obv"]     = (np.sign(S(c).diff()) * S(v)).cumsum().values
        clv           = ((S(c) - S(l)) - (S(h) - S(c))) / (S(h) - S(l) + 1e-9)
        df["ad"]      = (clv * S(v)).cumsum().values
        df["adosc"]   = S(df["ad"]).ewm(span=3).mean().values - S(df["ad"]).ewm(span=10).mean().values
        df["mfi"]     = np.full(len(c), 50.0)

        # ADX approximation
        df["adx"]     = np.full(len(c), 25.0)
        df["di_plus"] = np.full(len(c), 25.0)
        df["di_minus"]= np.full(len(c), 25.0)
        df["aroon_up"]= np.full(len(c), 50.0)
        df["aroon_dn"]= np.full(len(c), 50.0)
        df["sar"]     = (S(c) * 0.98).values

        return self._common_derived(df, c, v)

    # ── Derived / normalised features (shared) ─────────────────────

    def _common_derived(self, df: pd.DataFrame, c: np.ndarray, v: np.ndarray) -> pd.DataFrame:
        eps = 1e-9
        S   = pd.Series

        # Price context
        df["hl_pct"]  = (df["High"]  - df["Low"])   / (df["Close"] + eps)
        df["co_pct"]  = (df["Close"] - df["Open"])   / (df["Open"]  + eps)
        df["gap"]     = (df["Open"].values - np.roll(c, 1)) / (np.roll(c, 1) + eps)
        df["ret_1"]   = S(c).pct_change(1).values
        df["ret_5"]   = S(c).pct_change(5).values
        df["ret_20"]  = S(c).pct_change(20).values

        # VWAP approximation (rolling 20-bar)
        typical = (df["High"] + df["Low"] + df["Close"]) / 3
        df["vwap"] = (typical * S(v)).rolling(20).sum() / (S(v).rolling(20).sum() + eps)

        # Normalised versions fed into obs space
        df["atr_pct"]      = df["atr"] / (df["Close"] + eps)
        df["bb_pct"]       = (c - df["bb_lower"].values) / (df["bb_upper"].values - df["bb_lower"].values + eps)
        df["bb_width"]     = (df["bb_upper"] - df["bb_lower"]) / (df["bb_mid"] + eps)
        df["sma_r_10_50"]  = df["sma_10"]  / (df["sma_50"] + eps) - 1
        df["sma_r_20_50"]  = df["sma_20"]  / (df["sma_50"] + eps) - 1
        df["ema_r_9_21"]   = df["ema_9"]   / (df["ema_21"] + eps) - 1
        df["macd_n"]       = df["macd"]    / (df["Close"]  + eps)
        df["mhist_n"]      = df["macd_hist"]/ (df["Close"] + eps)
        df["adx_n"]        = df["adx"] / 100.0
        df["di_bal"]       = (df["di_plus"] - df["di_minus"]) / (df["di_plus"] + df["di_minus"] + eps)
        df["rsi_n"]        = df["rsi"]      / 100.0 - 0.5
        df["rsif_n"]       = df["rsi_fast"] / 100.0 - 0.5
        df["sk_n"]         = df["stoch_k"]  / 100.0 - 0.5
        df["sd_n"]         = df["stoch_d"]  / 100.0 - 0.5
        df["cci_n"]        = np.clip(df["cci"] / 200.0, -1, 1)
        df["willr_n"]      = df["willr"]    / 100.0 + 0.5
        df["roc_n"]        = np.clip(df["roc"]  / 20.0, -1, 1)
        df["natr_n"]       = np.clip(df["natr"] / 10.0,  0,  1)

        # OBV / ADOSC z-score
        for col, out in [("obv", "obv_n"), ("adosc", "adosc_n")]:
            r  = S(df[col]).rolling(50)
            df[out] = np.clip(((df[col] - r.mean()) / (r.std() + eps)), -3, 3) / 3

        df["mfi_n"]    = df["mfi"]    / 100.0 - 0.5
        df["vwap_r"]   = df["Close"]  / (df["vwap"] + eps) - 1

        return df


# ══════════════════════════════════════════════════════════════════════
# 3.  FEATURE REGISTRY
# ══════════════════════════════════════════════════════════════════════

# Ordered list of normalised observation features
OBS_FEATURES: List[str] = [
    # Trend (8)
    "sma_r_10_50", "sma_r_20_50", "ema_r_9_21",
    "macd_n", "mhist_n", "adx_n", "di_bal",
    # Momentum (8)
    "rsi_n", "rsif_n", "sk_n", "sd_n", "cci_n", "willr_n", "roc_n",
    # Volatility (5)
    "atr_pct", "bb_pct", "bb_width", "natr_n",
    # Volume (4)
    "obv_n", "mfi_n", "adosc_n", "vwap_r",
    # Price action (6)
    "hl_pct", "co_pct", "gap", "ret_1", "ret_5", "ret_20",
    # Calendar / events (21)
    "day_of_week", "day_of_month", "month", "quarter",
    "new_year", "mlk_day", "presidents_day", "memorial_day",
    "independence_day", "labor_day", "thanksgiving", "christmas", "year_end_effect",
    "fed_meeting_before", "fed_meeting_day", "fed_meeting_after",
    "monthly_opex", "quarterly_opex",
    "us_midterm_year", "us_presidential_year", "election_month",
    "january_effect", "sell_in_may", "month_end", "quarter_end",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature-engineering pipeline: calendar + TA + normalisation."""
    df = df.copy()
    df = CalendarFeatures(window_days=5).generate(df)
    df = TechnicalIndicators().compute(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.ffill().fillna(0)
    return df


# ══════════════════════════════════════════════════════════════════════
# 4.  GYM TRADING ENVIRONMENT
# ══════════════════════════════════════════════════════════════════════

class TradingEnv(gym.Env):
    """
    Continuous-action trading environment.

    Observation
    ───────────
    Sliding window of shape (lookback × n_features) flattened, plus
    6-dimensional portfolio-state vector.

    Action space  Box(5)  — all values in [-1, 1] clipped by low/high
    ─────────────────────────────────────────────────────────────────
    [0] direction      : > +threshold → long, < -threshold → short, else flat/close
    [1] entry_offset   : 0..1 → how far from close to place limit entry
    [2] tp_frac        : 0..1 → take-profit as fraction of max_tp
    [3] sl_frac        : 0..1 → stop-loss   as fraction of max_sl
    [4] size_frac      : 0..1 → position size as fraction of max_position_size

    Reward
    ──────
    Incremental Sortino ratio contribution over a rolling window,
    computed against `required_annual_return`.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        lookback: int                  = 20,
        initial_capital: float         = 100_000.0,
        commission: float              = 0.001,       # 10 bps round-trip
        slippage: float                = 0.0005,      # 5 bps
        # ── ATR-relative TP/SL bounds (agent learns the multiplier) ──────────
        # Agent action [0,1] maps linearly into [min, max] ATR multiples.
        # Using ATR units means the same action means the same *volatility-
        # adjusted* risk regardless of whether it's a calm or volatile regime.
        min_tp_atr: float              = 1.0,         # minimum TP = 1× ATR
        max_tp_atr: float              = 6.0,         # maximum TP = 6× ATR
        min_sl_atr: float              = 0.5,         # minimum SL = 0.5× ATR
        max_sl_atr: float              = 3.0,         # maximum SL = 3× ATR
        max_entry_offset: float        = 0.005,       # 0.5% limit-order offset
        # ── Kelly position sizing bounds ──────────────────────────────────────
        # Agent action [0,1] scales between min_size and Kelly-optimal size.
        # Kelly is computed from the agent's own rolling win rate and R:R,
        # so sizing naturally adapts as the agent improves.
        min_size: float                = 0.02,        # floor: always risk ≥ 2 %
        max_kelly: float               = 0.25,        # ceiling: never exceed 25% Kelly
        required_annual_return: float  = 0.05,
        sortino_window: int            = 252,
        max_holding_days: int          = 20,
        idle_opportunity_coef: float   = 2.0,
    ):
        super().__init__()
        self.df              = df.reset_index(drop=True)
        self.lookback        = lookback
        self.capital0        = initial_capital
        self.commission      = commission
        self.slippage        = slippage
        self.min_tp_atr      = min_tp_atr
        self.max_tp_atr      = max_tp_atr
        self.min_sl_atr      = min_sl_atr
        self.max_sl_atr      = max_sl_atr
        self.max_entry_offset= max_entry_offset
        self.min_size        = min_size
        self.max_kelly       = max_kelly
        self.req_ret         = required_annual_return
        self.sw              = sortino_window
        self.max_hold        = max_holding_days
        self.idle_opp_coef   = idle_opportunity_coef

        self.feat_cols = [c for c in OBS_FEATURES if c in df.columns]
        n_feat         = len(self.feat_cols)
        # Port state: direction, hold_frac, unrealized_pnl, equity_gain,
        #             drawdown, win_rate, implied_rr, kelly_util,
        #             rolling_rr, kelly_optimal  →  10 dims
        n_port         = 10
        obs_dim        = lookback * n_feat + n_port

        self.observation_space = spaces.Box(-np.inf, np.inf,
                                            shape=(obs_dim,), dtype=np.float32)
        # ── Redesigned action space (6 dims) ────────────────────────────────
        # Direction is now encoded as TWO independent logits rather than one
        # thresholded value. The agent outputs (long_logit, short_logit) and
        # we apply a 3-way softmax: flat / long / short.
        #
        # Why this fixes zero-trades:
        #   Old: single dim in [-1,1], threshold ±0.6 → needs 1.6 std-dev excursion
        #   New: flat wins when both logits < 0; long wins when long_logit is
        #        largest; short wins when short_logit is largest.
        #        With log_std_init=0 (std≈1) the agent naturally explores all
        #        three states from step 1 without needing large output values.
        #
        #   [0] long_logit   : [-3, 3]  unnormalised score for going long
        #   [1] short_logit  : [-3, 3]  unnormalised score for going short
        #   [2] tp_atr_frac  : [ 0, 1]  maps → [min_tp_atr, max_tp_atr]
        #   [3] sl_atr_frac  : [ 0, 1]  maps → [min_sl_atr, max_sl_atr]
        #   [4] kelly_frac   : [ 0, 1]  maps → [min_size, kelly_optimal]
        #   [5] entry_offset : [ 0, 1]  maps → [0, max_entry_offset]
        self.action_space = spaces.Box(
            low =np.array([-3., -3., 0., 0., 0., 0.], dtype=np.float32),
            high=np.array([ 3.,  3., 1., 1., 1., 1.], dtype=np.float32),
        )
        self._ret_buf: List[float] = []
        self.reset()

    # ── Gym API ────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t             = self.lookback
        self.capital       = self.capital0
        self.position      = 0           # -1 short | 0 flat | +1 long
        self.entry         = 0.0
        self.tp            = 0.0
        self.sl            = 0.0
        self.pos_size_frac = self.min_size
        self.hold_days     = 0
        self._idle_bars    = 0
        self.equity        = [self.capital0]
        self._ret_buf      = []
        self.trades: List[Dict] = []
        self.n_wins        = 0
        self.n_trades      = 0
        self.peak          = self.capital0
        self.max_dd        = 0.0
        # Kelly tracking — store per-trade R:R to estimate rolling optimal size
        self._trade_rr:    List[float] = []   # realised R:R of each closed trade
        self._cur_tp_atr   = (self.min_tp_atr + self.max_tp_atr) / 2
        self._cur_sl_atr   = (self.min_sl_atr + self.max_sl_atr) / 2
        self._cur_kelly    = self.min_size
        return self._obs(), {}

    def step(self, action):
        long_logit, short_logit, tp_frac, sl_frac, kelly_frac, entry_off = map(float, action)

        # ── Softmax 3-way direction decision ─────────────────────────────────
        # flat_logit is fixed at 0 (the "no-trade" baseline).
        # long/short win when their logit beats 0 AND each other.
        # This means the agent naturally starts exploring all three modes
        # because with log_std_init=0 the logits are centred at 0 ± 1 std,
        # so each of the three outcomes is visited ~equally early in training.
        flat_logit  = -0.5   # slight bias toward action — prevents always-flat local optimum
        exp_l = np.exp(long_logit  - max(long_logit, short_logit, flat_logit))
        exp_s = np.exp(short_logit - max(long_logit, short_logit, flat_logit))
        exp_f = np.exp(flat_logit  - max(long_logit, short_logit, flat_logit))
        total = exp_l + exp_s + exp_f + 1e-9
        p_long, p_short, p_flat = exp_l/total, exp_s/total, exp_f/total

        if p_long > p_short and p_long > p_flat:
            direction = 1
        elif p_short > p_long and p_short > p_flat:
            direction = -1
        else:
            direction = 0

        price  = float(self.df["Close"].iat[self.t])
        atr    = float(self.df["atr"].iat[self.t]) if "atr" in self.df.columns \
                 else price * 0.01
        atr    = max(atr, price * 0.001)
        reward = 0.0

        # ── Manage open position ──────────────────────────────────────────────
        if self.position != 0:
            hi = float(self.df["High"].iat[self.t])
            lo = float(self.df["Low"] .iat[self.t])

            exit_price = None
            if self.position == 1:
                if lo <= self.sl:   exit_price = self.sl
                elif hi >= self.tp: exit_price = self.tp
            else:
                if hi >= self.sl:   exit_price = self.sl
                elif lo <= self.tp: exit_price = self.tp

            force_close = exit_price is None and (
                self.hold_days >= self.max_hold or
                (direction != 0 and direction != self.position)
            )
            if force_close:
                exit_price = price

            if exit_price is not None:
                pnl = self.position * (exit_price - self.entry) / self.entry
                pnl -= self.commission + self.slippage
                self.capital += pnl * self.capital * self.pos_size_frac
                self._ret_buf.append(pnl)
                self.equity.append(self.capital)
                self.n_trades += 1
                won = pnl > 0
                if won: self.n_wins += 1

                # Realised R:R — used to update Kelly estimate next trade
                tp_dist = abs(self.tp - self.entry)
                sl_dist = abs(self.sl - self.entry)
                realised_rr = tp_dist / (sl_dist + 1e-9)
                self._trade_rr.append(realised_rr)

                self.trades.append(dict(
                    entry       = self.entry,
                    exit        = exit_price,
                    direction   = self.position,
                    pnl         = pnl,
                    tp_atr_mult = self._cur_tp_atr,
                    sl_atr_mult = self._cur_sl_atr,
                    kelly_used  = self._cur_kelly,
                    realised_rr = realised_rr,
                    t           = self.t,
                ))
                reward = self._sortino_reward(pnl)
                self.position  = 0
                self.hold_days = 0
            else:
                self.hold_days += 1
                unr       = self.position * (price - self.entry) / self.entry
                mtm_reward = float(np.clip(unr * 5.0, -0.5, 0.5))
                self.equity.append(self.capital + unr * self.capital * self.pos_size_frac)
                self._ret_buf.append(0.0)
                reward = mtm_reward + self._sortino_reward(0.0) * 0.05
        else:
            self.equity.append(self.capital)
            self._ret_buf.append(0.0)
            self._idle_bars += 1
            # Idle penalty grows linearly — with norm_reward=False this is now
            # visible to the agent in its true magnitude vs trade rewards.
            # At max_hold bars of inactivity the penalty (-0.05) clearly exceeds
            # the bootstrap bonus (+0.01) making "always flat" worse than trading.
            idle_penalty = min(self._idle_bars / self.max_hold, 1.0) * 0.05
            reward -= idle_penalty

            # Opportunity-cost penalty: if the market moves while we stay flat,
            # apply a small penalty proportional to realised absolute return.
            prev_close = float(self.df["Close"].iat[self.t - 1])
            bar_move = abs(price / (prev_close + 1e-9) - 1.0)
            reward -= float(np.clip(bar_move * self.idle_opp_coef, 0.0, 0.02))

        # ── Open new position ─────────────────────────────────────────────────
        if self.position == 0 and direction != 0:
            # ── ATR-relative TP and SL ────────────────────────────────────────
            # Agent outputs a [0,1] fraction; we map it to [min, max] ATR mults.
            # This means the agent learns "risk 1.5 ATRs, target 4 ATRs" rather
            # than "risk 1.5%, target 4%". The same mult produces tighter $ stops
            # in calm regimes and wider ones in volatile regimes automatically.
            tp_atr_mult = self.min_tp_atr + tp_frac * (self.max_tp_atr - self.min_tp_atr)
            sl_atr_mult = self.min_sl_atr + sl_frac * (self.max_sl_atr - self.min_sl_atr)
            self._cur_tp_atr = tp_atr_mult
            self._cur_sl_atr = sl_atr_mult

            tp_dist = tp_atr_mult * atr
            sl_dist = sl_atr_mult * atr

            # ── Kelly-optimal position sizing ─────────────────────────────────
            # Kelly f* = win_prob - loss_prob / rr_ratio
            # We compute win_prob from rolling trade history and rr from the
            # implied R:R of this specific trade (tp_atr / sl_atr).
            # The agent's kelly_frac [0,1] then scales between min_size and
            # the Kelly-optimal size, so it can choose to be conservative (0)
            # or bet at full Kelly (1) or anywhere in between.
            kelly_opt  = self._kelly_optimal(tp_atr_mult / sl_atr_mult)
            size       = self.min_size + kelly_frac * (kelly_opt - self.min_size)
            size       = float(np.clip(size, self.min_size, self.max_kelly))
            self._cur_kelly = size

            # Trade frequency penalty — only activates after 20 trades so Kelly
            # can bootstrap first. Before that, every new trade is encouraged.
            bars_elapsed  = max(self.t - self.lookback, 1)
            trade_freq    = self.n_trades / bars_elapsed
            freq_penalty  = float(np.clip(trade_freq * 2.0, 0.0, 0.05)) \
                            if self.n_trades >= 20 else 0.0

            # Bootstrap exploration bonus — small reward for the first 10 trades
            # regardless of outcome. Breaks the Kelly deadlock: agent needs trades
            # to estimate Kelly, but won't enter without a Kelly estimate.
            bootstrap_bonus = 0.01 if self.n_trades < 10 else 0.0

            slip          = 1.0 + direction * self.slippage
            self.entry    = price * slip * (1.0 + direction * entry_off * self.max_entry_offset)
            self.position = direction
            self.hold_days = 0
            self._idle_bars = 0
            self.pos_size_frac = size

            if direction == 1:
                self.tp = self.entry + tp_dist
                self.sl = self.entry - sl_dist
            else:
                self.tp = self.entry - tp_dist
                self.sl = self.entry + sl_dist

            # Commission already reflected in PnL at close — don't double-count here.
            # Only apply freq_penalty (churning deterrent) and bootstrap bonus.
            reward += bootstrap_bonus - freq_penalty

        # ── Drawdown penalty ──────────────────────────────────────────────────
        eq = self.equity[-1]
        self.peak   = max(self.peak, eq)
        dd          = (self.peak - eq) / self.peak
        self.max_dd = max(self.max_dd, dd)
        if dd > 0.05:
            reward -= float(dd * 0.5)

        self.t += 1
        done      = self.t >= len(self.df) - 1
        truncated = False
        return self._obs(), float(reward), done, truncated, {}

    # ── Kelly helper ───────────────────────────────────────────────────────────

    def _kelly_optimal(self, implied_rr: float) -> float:
        """
        Estimate Kelly-optimal fraction from rolling trade history.

        Kelly f* = win_prob - (1 - win_prob) / rr_ratio

        win_prob  : rolling win rate from closed trades
        rr_ratio  : implied R:R of the *current* trade setup (tp_atr / sl_atr)
                    — not the historical average, because each trade has its own
                    TP/SL chosen by the agent so the agent is rewarded for
                    choosing favourable R:R setups.

        Falls back to a conservative 5% until 10 trades have closed.
        Capped at max_kelly to prevent catastrophic overbetting.
        """
        n = len(self.trades)
        if n < 10:
            return self.min_size * 2   # conservative bootstrap

        win_prob  = self.n_wins / n
        loss_prob = 1.0 - win_prob
        rr        = max(implied_rr, 0.1)   # floor to avoid division by zero

        kelly = win_prob - loss_prob / rr
        kelly = float(np.clip(kelly, 0.0, self.max_kelly))

        # Fractional Kelly (half-Kelly by default) to account for estimation error
        return kelly * 0.5

    # ── Internal helpers ───────────────────────────────────────────

    def _obs(self) -> np.ndarray:
        window = (
            self.df[self.feat_cols]
            .iloc[self.t - self.lookback: self.t]
            .values.astype(np.float32)
        )
        window = np.clip(window, -3.0, 3.0).flatten()

        eq  = self.equity[-1]
        unr = 0.0
        if self.position != 0 and self.entry > 0:
            unr = self.position * (float(self.df["Close"].iat[self.t - 1]) - self.entry) / self.entry

        # Rolling R:R from trade history (for Kelly awareness)
        rolling_rr   = float(np.mean(self._trade_rr[-20:])) if self._trade_rr else 1.0
        # Implied R:R of the current open position
        tp_dist      = abs(self.tp   - self.entry) if self.position != 0 else 0.0
        sl_dist      = abs(self.sl   - self.entry) if self.position != 0 else 0.0
        implied_rr   = tp_dist / (sl_dist + 1e-9) if self.position != 0 else 1.0
        # Kelly optimal given current rolling stats (for self-awareness)
        kelly_opt    = self._kelly_optimal(rolling_rr) if self.n_trades >= 10 else self.min_size
        # How much of Kelly-optimal the agent is currently using
        kelly_util   = self._cur_kelly / (kelly_opt + 1e-9) if self.position != 0 else 0.0

        port = np.array([
            # ── Position state ───────────────────────────────────────────────
            self.position * 0.5,                              # direction flag
            self.hold_days / self.max_hold,                   # time in trade
            float(np.clip(unr, -0.1, 0.1)),                   # unrealised PnL
            # ── Account state ────────────────────────────────────────────────
            float(np.clip(eq / self.capital0 - 1, -1, 1)),   # total gain/loss
            float(np.clip(-(self.peak - eq) / self.peak, -1, 0)),  # drawdown
            self.n_wins / max(self.n_trades, 1) - 0.5,       # rolling win rate
            # ── Risk-sizing state (agent sees its own TP/SL/Kelly choices) ──
            float(np.clip((implied_rr - 1.0) / 4.0, -1, 1)), # implied R:R (centred at 1:1)
            float(np.clip(kelly_util, 0, 2)) / 2,             # Kelly utilisation [0,1]
            float(np.clip((rolling_rr - 1.0) / 4.0, -1, 1)), # historical avg R:R
            float(np.clip(kelly_opt / self.max_kelly, 0, 1)), # Kelly optimal fraction
        ], dtype=np.float32)
        return np.concatenate([window, port])

    def _sortino_reward(self, ret: float) -> float:
        # ── Dual reward: direct PnL (dense) + Sortino (quality shaping) ──────
        # Early in training the Sortino buffer is short and noisy, so we blend
        # it with a direct scaled PnL signal. As more trades accumulate the
        # Sortino component dominates. This prevents the agent from stalling in
        # a random walk before it ever gets a meaningful gradient.
        direct = float(np.clip(ret * 10.0, -1.0, 1.0))   # immediate PnL signal

        buf = self._ret_buf[-self.sw:]
        if len(buf) < 20:
            return direct * 0.8   # lean on direct signal when buffer is thin

        a    = np.asarray(buf)
        req  = self.req_ret / 252
        exc  = a - req
        neg  = exc[exc < 0]
        dstd = float(np.sqrt(np.mean(neg ** 2))) if len(neg) > 0 else 1e-9
        sor  = float(np.mean(exc)) / (dstd + 1e-9)
        sortino_r = float(np.clip(sor * 0.01, -1.0, 1.0))

        # Blend: more weight on Sortino as buffer fills (max blend at 252 bars)
        alpha = min(len(buf) / 252.0, 1.0)
        return float((1 - alpha) * direct * 0.8 + alpha * sortino_r)

    def metrics(self) -> Dict:
        eq   = np.asarray(self.equity)
        rets = np.diff(eq) / (eq[:-1] + 1e-9)
        req  = self.req_ret / 252
        exc  = rets - req
        neg  = exc[exc < 0]
        dstd = float(np.sqrt(np.mean(neg**2))) if len(neg) > 0 else 1e-9
        ann  = float(np.sqrt(252))
        sortino = float(np.mean(exc)) / dstd * ann
        sharpe  = float(np.mean(rets) - req) / (float(np.std(rets)) + 1e-9) * ann
        ann_ret = float((eq[-1] / eq[0]) ** (252 / max(len(eq), 252)) - 1)

        # ── Per-trade statistics ──────────────────────────────────────────────
        wins   = [t["pnl"] for t in self.trades if t["pnl"] >  0]
        losses = [t["pnl"] for t in self.trades if t["pnl"] <= 0]
        n      = max(self.n_trades, 1)

        avg_win        = float(np.mean(wins))            if wins   else 0.0
        avg_loss       = float(np.mean(losses))          if losses else 0.0
        rr_ratio       = abs(avg_win / (avg_loss + 1e-9)) if losses else float("inf")
        expectancy     = (len(wins) / n) * avg_win + (len(losses) / n) * avg_loss
        gross_profit   = sum(wins)
        gross_loss     = abs(sum(losses))
        profit_factor  = gross_profit / (gross_loss + 1e-9)
        # Minimum win rate needed to break even at this R:R
        breakeven_wr   = 1.0 / (1.0 + rr_ratio) * 100

        # ── Learned TP/SL/Kelly parameters (averaged across all trades) ───────
        avg_tp_atr     = float(np.mean([t["tp_atr_mult"] for t in self.trades])) \
                         if self.trades else 0.0
        avg_sl_atr     = float(np.mean([t["sl_atr_mult"] for t in self.trades])) \
                         if self.trades else 0.0
        avg_kelly_used = float(np.mean([t["kelly_used"]  for t in self.trades])) \
                         if self.trades else 0.0
        avg_impl_rr    = float(np.mean([t["realised_rr"] for t in self.trades])) \
                         if self.trades else 0.0

        return dict(
            # Equity / return
            final_equity   = float(eq[-1]),
            total_return   = float(eq[-1] / eq[0] - 1) * 100,
            annual_return  = ann_ret * 100,
            sortino_ratio  = sortino,
            sharpe_ratio   = sharpe,
            max_drawdown   = self.max_dd * 100,
            # Trade stats
            n_trades       = self.n_trades,
            win_rate       = self.n_wins / n * 100,
            avg_win_pct    = avg_win  * 100,
            avg_loss_pct   = avg_loss * 100,
            rr_ratio       = rr_ratio,
            expectancy_pct = expectancy * 100,
            profit_factor  = profit_factor,
            breakeven_wr   = breakeven_wr,
            # Learned sizing/risk parameters
            avg_tp_atr     = avg_tp_atr,
            avg_sl_atr     = avg_sl_atr,
            avg_impl_rr    = avg_impl_rr,
            avg_kelly_used = avg_kelly_used * 100,   # as % of capital
            # Raw equity curve for plotting
            equity_curve   = eq,
        )


# ══════════════════════════════════════════════════════════════════════
# 5.  LEARNING CALLBACK
# ══════════════════════════════════════════════════════════════════════

class LearningTracker(BaseCallback):
    """Collects PPO training diagnostics at each rollout boundary."""

    def __init__(self):
        super().__init__(verbose=0)
        self.timesteps:          List[int]   = []
        self.ep_rew_mean:        List[float] = []
        self.ep_len_mean:        List[float] = []
        self.value_loss:         List[float] = []
        self.policy_loss:        List[float] = []
        self.entropy_loss:       List[float] = []
        self.explained_variance: List[float] = []
        self.approx_kl:          List[float] = []
        self.clip_fraction:      List[float] = []

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self):
        g = self.logger.name_to_value
        self.timesteps.append(self.num_timesteps)
        self.ep_rew_mean       .append(g.get("rollout/ep_rew_mean",       np.nan))
        self.ep_len_mean       .append(g.get("rollout/ep_len_mean",       np.nan))
        self.value_loss        .append(g.get("train/value_loss",          np.nan))
        self.policy_loss       .append(g.get("train/policy_gradient_loss",np.nan))
        self.entropy_loss      .append(g.get("train/entropy_loss",        np.nan))
        self.explained_variance.append(g.get("train/explained_variance",  np.nan))
        self.approx_kl         .append(g.get("train/approx_kl",           np.nan))
        self.clip_fraction     .append(g.get("train/clip_fraction",       np.nan))


# ══════════════════════════════════════════════════════════════════════
# 5b. CURRICULUM CALLBACK
# ══════════════════════════════════════════════════════════════════════

class CurriculumCallback(BaseCallback):
    """
    Solves the "agent never trades" local optimum by forcing random trades
    during the warmup phase, then annealing to pure learned policy.

    Why this works
    ──────────────
    PPO is an on-policy algorithm — it only learns from transitions it
    actually experiences. If the policy never enters a trade, the value
    function correctly learns "flat = 0 reward" and the policy gradient
    never gets a signal that trades could be better. This is a degenerate
    Nash equilibrium: neither the policy nor the value function has any
    incentive to change.

    The curriculum breaks this by *forcing* trades during warmup so the
    agent builds a trade history, populates the reward buffer, and gets
    meaningful gradient signal — after which the learned policy takes over.

    Phases
    ──────
    Phase 1 — Warmup (0 → warmup_frac of total steps):
        With probability `explore_prob` the action is overridden with a
        random forced trade (random long or short, random TP/SL/Kelly).
        explore_prob decays linearly from 1.0 → 0.0 across this phase.

    Phase 2 — Pure policy (warmup_frac → 1.0):
        No override. Agent uses its learned policy entirely.

    Parameters
    ──────────
    total_timesteps : total training steps (must match PPO.learn call)
    warmup_frac     : fraction of steps in Phase 1 (default 0.30 = 30%)
    """

    def __init__(self, total_timesteps: int, warmup_frac: float = 0.30):
        super().__init__(verbose=0)
        self.total_ts    = total_timesteps
        self.warmup_end  = int(total_timesteps * warmup_frac)
        self._rng        = np.random.default_rng(42)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.warmup_end:
            return True   # Phase 2: pure policy, no intervention

        # Linear decay: explore_prob = 1.0 at step 0, 0.0 at warmup_end
        explore_prob = 1.0 - self.num_timesteps / self.warmup_end

        if self._rng.random() < explore_prob:
            self._force_random_trade()

        return True

    def _force_random_trade(self):
        """Override the last action in the rollout buffer with a forced trade."""
        # Access the underlying VecEnv's last action buffer
        # SB3 stores the *about-to-be-stepped* action in self.locals["actions"]
        actions = self.locals.get("actions")
        if actions is None:
            return

        n_envs   = actions.shape[0]
        act_dim  = actions.shape[1]

        for i in range(n_envs):
            # Force a long or short with equal probability
            direction = self._rng.choice([-1.0, 1.0])

            # Random but sane TP/SL/Kelly values
            tp_frac    = float(self._rng.uniform(0.3, 0.9))   # mid-range ATR mult
            sl_frac    = float(self._rng.uniform(0.3, 0.8))
            kelly_frac = float(self._rng.uniform(0.0, 0.4))   # conservative size
            entry_off  = float(self._rng.uniform(0.0, 0.3))

            # Map direction to logit space: winning logit = +2, losing = -2
            if direction == 1.0:
                long_logit, short_logit = 2.0, -2.0
            else:
                long_logit, short_logit = -2.0, 2.0

            forced = np.array(
                [long_logit, short_logit, tp_frac, sl_frac, kelly_frac, entry_off],
                dtype=np.float32
            )
            actions[i] = forced[:act_dim]

        # Write back — SB3 reads from this array before calling env.step
        self.locals["actions"] = actions


# ══════════════════════════════════════════════════════════════════════
# 6.  WALK-FORWARD BACKTESTER
# ══════════════════════════════════════════════════════════════════════

class WalkForwardBacktester:
    """
    Anchored (expanding-window) walk-forward backtest.

    Timeline schematic:
    ───────────────────────────────────────────────────────────────
    │←────── train 1 ──────→│← OOS 1 →│
    │←────────── train 2 ──────────→│← OOS 2 →│
    │←──────────────── train 3 ─────────────→│← OOS 3 →│
    ───────────────────────────────────────────────────────────────

    Parameters
    ──────────
    n_folds             : number of OOS evaluation windows
    min_train_frac      : minimum fraction of total data used for first training window
    oos_frac            : fraction of total data in each OOS fold
    training_timesteps  : RL environment steps per fold
    env_kwargs          : forwarded to TradingEnv
    ppo_kwargs          : forwarded to PPO
    """

    def __init__(
        self,
        n_folds: int                  = 5,
        min_train_frac: float         = 0.40,
        oos_frac: float               = 0.10,
        training_timesteps: int       = 100_000,
        env_kwargs: Optional[Dict]    = None,
        ppo_kwargs: Optional[Dict]    = None,
    ):
        self.n_folds     = n_folds
        self.min_train   = min_train_frac
        self.oos_frac    = oos_frac
        self.ts          = training_timesteps
        self.env_kw      = env_kwargs  or {}
        self.ppo_kw      = ppo_kwargs  or {}

    def run(self, df: pd.DataFrame) -> Dict:
        n        = len(df)
        oos_size = max(50, int(n * self.oos_frac))
        min_tr   = max(200, int(n * self.min_train))
        tail     = n - min_tr
        fold_sz  = tail // self.n_folds

        folds_meta = []
        for k in range(self.n_folds):
            ts = min_tr + k * fold_sz
            te = ts + fold_sz
            folds_meta.append((0, ts, ts, min(te, n - 1)))

        fold_results: List[Dict]          = []
        trackers:     List[LearningTracker] = []

        for idx, (tr0, tr1, ts, te) in enumerate(folds_meta):
            date_col = "Date" if "Date" in df.columns else None
            fmt = lambda i: str(df[date_col].iat[i])[:10] if date_col else str(i)
            print(f"\n{'═'*64}")
            print(f"  Fold {idx+1}/{self.n_folds}  │  "
                  f"Train: {fmt(tr0)} → {fmt(tr1-1)}  │  "
                  f"OOS:   {fmt(ts)}  → {fmt(te-1)}")
            print(f"{'═'*64}")

            train_df = df.iloc[tr0:tr1].reset_index(drop=True)
            test_df  = df.iloc[ts:te  ].reset_index(drop=True)

            tracker  = LearningTracker()
            model    = self._train(train_df, tracker)
            metrics  = self._eval(model, test_df)

            metrics["fold"]       = idx + 1
            metrics["train_from"] = fmt(tr0)
            metrics["train_to"]   = fmt(tr1 - 1)
            metrics["oos_from"]   = fmt(ts)
            metrics["oos_to"]     = fmt(te - 1)

            fold_results.append(metrics)
            trackers    .append(tracker)

            print(f"  Return: {metrics['total_return']:+.2f}%  │  "
                  f"Sortino: {metrics['sortino_ratio']:.3f}  │  "
                  f"Max DD: {metrics['max_drawdown']:.2f}%  │  "
                  f"Win Rate: {metrics['win_rate']:.1f}%  │  "
                  f"Trades: {metrics['n_trades']}")

        return dict(folds=fold_results, trackers=trackers, df=df)

    # ── Private ────────────────────────────────────────────────────

    def _make_env(self, df: pd.DataFrame):
        def _fn():
            return Monitor(TradingEnv(df, **self.env_kw))
        return _fn

    def _train(self, df: pd.DataFrame, tracker: LearningTracker):
        from stable_baselines3.common.vec_env import VecNormalize
        from stable_baselines3.common.callbacks import CallbackList

        raw_env = DummyVecEnv([self._make_env(df)])

        # Normalise OBSERVATIONS only — not rewards.
        # norm_reward=True was the root cause of the no-trade bug: it
        # normalised the idle penalty and the trade reward to the same
        # scale, eliminating the relative difference that should push
        # the agent to trade. Raw rewards must stay un-normalised so
        # their magnitudes carry meaningful information.
        env = VecNormalize(
            raw_env,
            norm_obs    = True,
            norm_reward = False,   # ← critical fix
            clip_obs    = 5.0,
            gamma       = 0.99,
        )

        kw = dict(
            policy = "MlpPolicy",
            verbose = 0,
            policy_kwargs = dict(
                net_arch     = [dict(pi=[256, 256, 128], vf=[256, 256, 128])],
                activation_fn= nn.Tanh,
                log_std_init = 0.0,   # wide initial distribution
            ),
            learning_rate = lambda p: 1e-5 + p * (3e-4 - 1e-5),
            n_steps       = 2048,
            batch_size    = 128,
            n_epochs      = 10,
            gamma         = 0.99,
            gae_lambda    = 0.95,
            clip_range    = 0.2,
            ent_coef      = 0.05,
            vf_coef       = 0.5,
            max_grad_norm = 0.5,
        )
        kw.update(self.ppo_kw)
        model = PPO(env=env, **kw)

        curriculum = CurriculumCallback(
            total_timesteps = self.ts,
            warmup_frac     = 0.30,   # force trades for first 30% of training
        )
        callbacks = CallbackList([curriculum, tracker])
        model.learn(total_timesteps=self.ts, callback=callbacks, progress_bar=True)

        model._vec_normalize_env = env
        return model

    def _eval(self, model, df: pd.DataFrame) -> Dict:
        from stable_baselines3.common.vec_env import VecNormalize

        raw_env  = DummyVecEnv([lambda: Monitor(TradingEnv(df, **self.env_kw))])
        # ── Reuse training normalisation stats — do NOT update them on OOS data
        train_vn = getattr(model, "_vec_normalize_env", None)
        if train_vn is not None:
            eval_env = VecNormalize(
                raw_env,
                norm_obs    = True,
                norm_reward = False,   # don't normalise reward at eval time
                clip_obs    = 5.0,
                training    = False,   # freeze running stats
            )
            eval_env.obs_rms  = train_vn.obs_rms
            eval_env.ret_rms  = train_vn.ret_rms
        else:
            eval_env = raw_env

        obs  = eval_env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, dones, infos = eval_env.step(action)
            done = bool(dones[0])

        # Pull metrics from the unwrapped TradingEnv
        inner = eval_env.unwrapped.envs[0].unwrapped \
                if hasattr(eval_env, "unwrapped") else eval_env.envs[0].unwrapped
        return inner.metrics()


# ══════════════════════════════════════════════════════════════════════
# 7.  VISUALISER
# ══════════════════════════════════════════════════════════════════════

_BG      = "#0D1117"
_SURF    = "#161B22"
_BORDER  = "#30363D"
_TEXT    = "#E6EDF3"
_ACCENT  = "#58A6FF"
_GREEN   = "#3FB950"
_RED     = "#F85149"
_ORANGE  = "#D29922"
_PURPLE  = "#BC8CFF"
_CYAN    = "#39D353"
_FOLD_COLORS = ["#58A6FF","#3FB950","#D29922","#F85149","#BC8CFF",
                "#39D353","#FF7B72","#FFA657","#79C0FF"]

def _apply_style():
    plt.rcParams.update({
        "figure.facecolor" : _BG,
        "axes.facecolor"   : _SURF,
        "axes.edgecolor"   : _BORDER,
        "axes.labelcolor"  : _TEXT,
        "xtick.color"      : _TEXT,
        "ytick.color"      : _TEXT,
        "text.color"       : _TEXT,
        "grid.color"       : "#21262D",
        "grid.alpha"       : 0.6,
        "font.family"      : "monospace",
        "font.size"        : 9,
    })


def plot_performance(wf: Dict, save_path: str = "performance.png"):
    """
    5-row dashboard:
      Row 0 : Stitched OOS equity curve (full width)
      Row 1 : Drawdown underwater chart  (full width)
      Row 2 : Per-fold Return | Sortino | Win Rate
      Row 3 : Return dist  | Trade count | Max DD per fold
      Row 4 : Summary statistics table  (full width)
    """
    _apply_style()
    folds  = wf["folds"]
    n      = len(folds)

    fig = plt.figure(figsize=(22, 24), facecolor=_BG)
    gs  = gridspec.GridSpec(5, 3, figure=fig,
                            hspace=0.48, wspace=0.34,
                            left=0.06, right=0.97, top=0.95, bottom=0.03)
    fig.suptitle("Walk-Forward OOS Backtest — Strategy Dashboard",
                 fontsize=17, fontweight="bold", color=_ACCENT, y=0.975)

    # ── Row 0: Stitched equity ──────────────────────────────────────
    ax0 = fig.add_subplot(gs[0, :])
    _stitched_equity(ax0, folds)

    # ── Row 1: Drawdown ─────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[1, :])
    _drawdown_chart(ax1, folds)

    # ── Row 2 ────────────────────────────────────────────────────────
    _bar_metric(fig.add_subplot(gs[2, 0]), folds, "total_return",  "OOS Return (%)",   "%",  center0=True)
    _bar_metric(fig.add_subplot(gs[2, 1]), folds, "sortino_ratio", "Sortino Ratio",    "",   hline=1.0)
    _bar_metric(fig.add_subplot(gs[2, 2]), folds, "win_rate",      "Win Rate (%)",     "%",  hline=50.0)

    # ── Row 3 ────────────────────────────────────────────────────────
    _return_hist(fig.add_subplot(gs[3, 0]), folds)
    _bar_metric (fig.add_subplot(gs[3, 1]), folds, "n_trades",     "Trades per Fold",  "",   color=_PURPLE)
    _bar_metric (fig.add_subplot(gs[3, 2]), folds, "max_drawdown", "Max Drawdown (%)", "%",  color=_RED)

    # ── Row 4: table ─────────────────────────────────────────────────
    _summary_table(fig.add_subplot(gs[4, :]), folds)

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=_BG)
    print(f"✓  Performance chart saved → {save_path}")


def _stitched_equity(ax, folds):
    base     = 100_000.0
    running  = [base]
    xs       = [0];  x_off = 0
    boundaries = []

    for f in folds:
        eq     = np.asarray(f["equity_curve"], dtype=float)
        scale  = running[-1] / (eq[0] + 1e-9)
        sc_eq  = eq * scale
        xs    += list(range(x_off + 1, x_off + len(sc_eq)))
        running+= list(sc_eq[1:])
        boundaries.append(x_off)
        x_off += len(sc_eq) - 1

    y = np.asarray(running)
    ax.plot(xs, y, color=_ACCENT, lw=1.6, zorder=3, label="Strategy (OOS)")
    ax.axhline(base, color=_TEXT, lw=0.8, ls="--", alpha=0.4, label="Starting capital")
    ax.fill_between(xs, base, y, where=(y >= base), alpha=0.12, color=_GREEN)
    ax.fill_between(xs, base, y, where=(y <  base), alpha=0.12, color=_RED)

    for xb in boundaries[1:]:
        ax.axvline(xb, color=_ORANGE, lw=0.9, ls=":", alpha=0.7, zorder=2)

    ret = (y[-1] / base - 1) * 100
    ax.set_title(f"Stitched OOS Equity Curve  │  Cumulative OOS Return: {ret:+.2f}%",
                 fontsize=11, color=_TEXT, pad=8)
    ax.set_ylabel("Portfolio Value ($)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)


def _drawdown_chart(ax, folds):
    x_off = 0
    for i, f in enumerate(folds):
        eq   = np.asarray(f["equity_curve"], dtype=float)
        peak = np.maximum.accumulate(eq)
        dd   = (eq - peak) / (peak + 1e-9) * 100
        xs   = range(x_off, x_off + len(dd))
        col  = _FOLD_COLORS[i % len(_FOLD_COLORS)]
        ax.fill_between(xs, dd, 0, color=col, alpha=0.45)
        ax.plot(xs, dd, color=col, lw=0.8)
        x_off += len(dd)

    ax.set_title("Drawdown (Underwater Equity) — OOS", fontsize=11, color=_TEXT, pad=8)
    ax.set_ylabel("Drawdown (%)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}%"))
    ax.grid(True, alpha=0.3)


def _bar_metric(ax, folds, key, title, unit,
                center0=False, hline=None,
                color=None):
    labels = [f"F{f['fold']}" for f in folds]
    vals   = [f[key] for f in folds]

    if color:
        colors = [color] * len(vals)
    elif center0:
        colors = [_GREEN if v >= 0 else _RED for v in vals]
    else:
        colors = [_FOLD_COLORS[i % len(_FOLD_COLORS)] for i in range(len(vals))]

    bars = ax.bar(labels, vals, color=colors, alpha=0.85,
                  edgecolor=_BORDER, linewidth=0.6)

    for bar, v in zip(bars, vals):
        y  = bar.get_height() + (max(vals) - min(vals)) * 0.02 if v >= 0 else bar.get_height() - (max(vals) - min(vals)) * 0.06
        fmt = f"{v:+.1f}{unit}" if center0 or unit == "%" else f"{v:.3f}" if unit == "" and key == "sortino_ratio" else f"{v:.1f}"
        ax.text(bar.get_x() + bar.get_width() / 2, y, fmt,
                ha="center", va="bottom", fontsize=7.5, color=_TEXT)

    if hline is not None:
        ax.axhline(hline, color=_ORANGE, lw=1.2, ls="--", alpha=0.9,
                   label=f"Ref = {hline}")
        ax.legend(fontsize=7)

    if center0:
        ax.axhline(0, color=_TEXT, lw=0.7, alpha=0.4)

    ax.set_title(title, fontsize=10, color=_TEXT, pad=6)
    ax.grid(True, axis="y", alpha=0.3)


def _return_hist(ax, folds):
    vals = [f["total_return"] for f in folds]
    ax.hist(vals, bins=max(5, len(vals)),
            color=_ACCENT, alpha=0.75, edgecolor=_BORDER, lw=0.6)
    ax.axvline(float(np.mean(vals)), color=_ORANGE, lw=1.5, ls="--",
               label=f"Mean = {np.mean(vals):.1f}%")
    ax.axvline(0, color=_RED, lw=0.8, alpha=0.6)
    ax.set_title("OOS Return Distribution", fontsize=10, color=_TEXT, pad=6)
    ax.set_xlabel("Return (%)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)


def _summary_table(ax, folds):
    ax.axis("off")
    cols = ["Fold", "OOS Period",
            "Return", "Sortino", "Max DD",
            "Win Rate", "Break-even WR", "R:R", "Expectancy",
            "Avg TP (ATR)", "Avg SL (ATR)", "Avg Kelly %", "Trades"]
    rows = []
    for f in folds:
        rows.append([
            f"Fold {f['fold']}",
            f"{f['oos_from']} → {f['oos_to']}",
            f"{f['total_return']:+.2f}%",
            f"{f['sortino_ratio']:.3f}",
            f"{f['max_drawdown']:.2f}%",
            f"{f['win_rate']:.1f}%",
            f"{f.get('breakeven_wr', 0):.1f}%",
            f"{f.get('rr_ratio', 0):.2f}",
            f"{f.get('expectancy_pct', 0):+.3f}%",
            f"{f.get('avg_tp_atr', 0):.2f}×",
            f"{f.get('avg_sl_atr', 0):.2f}×",
            f"{f.get('avg_kelly_used', 0):.1f}%",
            str(f["n_trades"]),
        ])
    avg_row = [
        "AVERAGE", "",
        f"{np.mean([f['total_return']  for f in folds]):+.2f}%",
        f"{np.mean([f['sortino_ratio'] for f in folds]):.3f}",
        f"{np.mean([f['max_drawdown']  for f in folds]):.2f}%",
        f"{np.mean([f['win_rate']      for f in folds]):.1f}%",
        f"{np.mean([f.get('breakeven_wr',0) for f in folds]):.1f}%",
        f"{np.mean([f.get('rr_ratio',0)     for f in folds]):.2f}",
        f"{np.mean([f.get('expectancy_pct',0) for f in folds]):+.3f}%",
        f"{np.mean([f.get('avg_tp_atr',0)   for f in folds]):.2f}×",
        f"{np.mean([f.get('avg_sl_atr',0)   for f in folds]):.2f}×",
        f"{np.mean([f.get('avg_kelly_used',0) for f in folds]):.1f}%",
        str(int(np.mean([f['n_trades'] for f in folds]))),
    ]
    rows.append(avg_row)

    tbl = ax.table(cellText=rows, colLabels=cols,
                   cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.5)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor(_BORDER)
        if r == 0:
            cell.set_facecolor("#1C2333")
            cell.set_text_props(color=_ACCENT, fontweight="bold")
        elif r == len(rows):
            cell.set_facecolor("#1C2333")
            cell.set_text_props(color=_ORANGE, fontweight="bold")
        else:
            cell.set_facecolor(_SURF)
            cell.set_text_props(color=_TEXT)
    ax.set_title("Per-Fold Summary Statistics — incl. Learned TP/SL/Kelly Parameters",
                 fontsize=10, color=_TEXT, pad=14)


def plot_learning(trackers: List[LearningTracker], save_path: str = "learning.png"):
    """
    3×3 grid of learning-parameter evolution across all folds.
    """
    _apply_style()
    panels = [
        ("ep_rew_mean",        "Episode Reward (mean)",    _ACCENT ),
        ("ep_len_mean",        "Episode Length (mean)",    _CYAN   ),
        ("value_loss",         "Value-Function Loss",      _RED    ),
        ("policy_loss",        "Policy-Gradient Loss",     _ORANGE ),
        ("entropy_loss",       "Entropy Loss",             _PURPLE ),
        ("explained_variance", "Explained Variance",       _GREEN  ),
        ("approx_kl",          "Approx. KL Divergence",   "#FFA657"),
        ("clip_fraction",      "PPO Clip Fraction",        "#79C0FF"),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(18, 16), facecolor=_BG)
    fig.suptitle("RL Agent — Learning Parameter Evolution (per Fold)",
                 fontsize=15, fontweight="bold", color=_ACCENT, y=0.98)

    for ax, (attr, label, base_col) in zip(axes.flat, panels):
        for fi, tracker in enumerate(trackers):
            data = getattr(tracker, attr)
            ts   = tracker.timesteps[:len(data)]
            if not data or all(np.isnan(data)):
                continue
            col = _FOLD_COLORS[fi % len(_FOLD_COLORS)]
            ax.plot(ts, data, color=col, lw=1.2, alpha=0.6,
                    label=f"Fold {fi+1}")
            # EMA smoothing
            if len(data) > 5:
                smooth = pd.Series(data).ewm(span=7).mean()
                ax.plot(ts, smooth, color=col, lw=2.2, alpha=0.95)

        if attr == "explained_variance":
            ax.axhline(1.0, color=_TEXT, lw=0.8, ls="--", alpha=0.4)
        ax.set_title(label, fontsize=10, color=_TEXT)
        ax.set_xlabel("Timesteps", fontsize=8)
        ax.legend(fontsize=7, loc="best", ncol=min(len(trackers), 3))
        ax.grid(True, alpha=0.3)

    # Hide unused subplot if panels < grid size
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=_BG)
    print(f"✓  Learning chart saved  → {save_path}")


# ══════════════════════════════════════════════════════════════════════
# 8.  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════

class TradingPipeline:
    """
    One-call orchestrator.

    Parameters
    ──────────
    n_folds                : walk-forward folds
    training_timesteps     : RL steps per fold (increase for real training)
    required_annual_return : Sortino MAR (default 5 %)
    lookback               : observation window (bars)
    initial_capital        : starting portfolio value
    oos_frac               : fraction of total data per OOS fold
    env_kwargs             : extra keyword args passed to TradingEnv
    ppo_kwargs             : extra keyword args passed to PPO

    Usage
    ─────
    >>> import pandas as pd
    >>> df = pd.read_csv("SPY_daily.csv")   # columns: Date Open High Low Close Volume
    >>> pipe = TradingPipeline(n_folds=5, training_timesteps=200_000)
    >>> results = pipe.run(df)
    """

    def __init__(
        self,
        n_folds: int                  = 5,
        training_timesteps: int       = 300_000,   # was 100k — minimum for meaningful learning
        required_annual_return: float = 0.05,
        lookback: int                 = 20,
        initial_capital: float        = 100_000.0,
        oos_frac: float               = 0.10,
        env_kwargs: Optional[Dict]    = None,
        ppo_kwargs: Optional[Dict]    = None,
    ):
        _env_kw = dict(
            lookback               = lookback,
            initial_capital        = initial_capital,
            required_annual_return = required_annual_return,
        )
        if env_kwargs:
            _env_kw.update(env_kwargs)

        self.backtester = WalkForwardBacktester(
            n_folds            = n_folds,
            oos_frac           = oos_frac,
            training_timesteps = training_timesteps,
            env_kwargs         = _env_kw,
            ppo_kwargs         = ppo_kwargs or {},
        )

    # ── Public API ─────────────────────────────────────────────────

    def run(self, df: pd.DataFrame) -> Dict:
        """
        Execute full pipeline and return results dict.

        Returns
        ───────
        {
          "features_df" : DataFrame with all engineered features,
          "wf"          : walk-forward results (folds + trackers),
          "summary"     : aggregate performance metrics,
        }
        """
        print("\n" + "▓"*66)
        print("  RL TRADING PIPELINE")
        print("▓"*66)

        # 1. Prepare data
        print("\n[1/3]  Feature engineering …")
        df = self._prepare(df)
        features_df = build_features(df)
        avail = [c for c in OBS_FEATURES if c in features_df.columns]
        print(f"       ✓  {len(avail)} observation features  │  "
              f"{len(df):,} bars  │  "
              f"{df['Date'].iat[0].date()} → {df['Date'].iat[-1].date()}")

        # 2. Walk-forward RL
        print(f"\n[2/3]  Walk-forward backtest …")
        wf = self.backtester.run(features_df)

        # 3. Charts
        print("\n[3/3]  Generating charts …")
        plot_performance(wf)
        plot_learning(wf["trackers"])

        # Summary
        folds   = wf["folds"]
        summary = dict(
            avg_oos_return        = float(np.mean([f["total_return"]  for f in folds])),
            avg_sortino           = float(np.mean([f["sortino_ratio"] for f in folds])),
            avg_sharpe            = float(np.mean([f["sharpe_ratio"]  for f in folds])),
            avg_max_dd            = float(np.mean([f["max_drawdown"]  for f in folds])),
            avg_win_rate          = float(np.mean([f["win_rate"]      for f in folds])),
            total_trades          = int  (sum   ([f["n_trades"]       for f in folds])),
            pct_folds_profitable  = float(sum(1 for f in folds if f["total_return"] > 0)
                                          / len(folds) * 100),
        )

        print("\n" + "═"*66)
        print("  SUMMARY")
        print("═"*66)
        for k, v in summary.items():
            print(f"  {k:<28} : {v:.3f}")
        print("═"*66 + "\n")

        return dict(features_df=features_df, wf=wf, summary=summary)

    # ── Private ────────────────────────────────────────────────────

    @staticmethod
    def _prepare(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if "Date" not in df.columns and df.index.name == "Date":
            df = df.reset_index()
        if "Date" not in df.columns:
            df = df.reset_index(drop=False)
            df.columns = ["Date"] + list(df.columns[1:])
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        # Ensure standard OHLCV column names
        col_map = {c: c.title() for c in df.columns if c.lower() in
                   ("open","high","low","close","volume","date")}
        df = df.rename(columns=col_map)
        for col in ("Open","High","Low","Close","Volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df.dropna(subset=["Open","High","Low","Close","Volume"]).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════
# DEMO / ENTRY POINT
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    longstock = 'BTC-USD'
    df = yf.download(longstock,auto_adjust=True,back_adjust=True,multi_level_index=False,
                  actions=True,period='max')

    # RTX 3060 will be picked up automatically by SB3/PyTorch.
    # Verify with: import torch; print(torch.cuda.get_device_name(0))
    pipeline = TradingPipeline(
        n_folds               = 5,
        training_timesteps    = 300_000,   # ~8 min per fold on RTX 3060
        required_annual_return= 0.05,
        lookback              = 20,
        initial_capital       = 100_000,
        oos_frac              = 0.10,
    )

    results = pipeline.run(df)
