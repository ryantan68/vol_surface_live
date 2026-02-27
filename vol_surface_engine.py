"""
Vol surface computation engine.
Replicates the logic from create_vol_surface_*.ipynb and refine_vol_surface.ipynb
but operates on live IBKR data instead of Databento CSVs.
"""
import math
import warnings
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from typing import Optional, Dict, List


# ---------------------------------------------------------------------------
# Black-Scholes pricing (r=0 convention, matching the notebooks)
# ---------------------------------------------------------------------------

def black_scholes_price(S: float, K: float, T: float, r: float,
                        sigma: float, option_type: str = "call") -> float:
    S, K, T, r, sigma = float(S), float(K), float(T), float(r), float(sigma)
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if option_type == "call" else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == "call":
        return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def implied_volatility(S: float, K: float, T: float, r: float,
                       price: float, option_type: str = "call") -> float:
    S, K, T, r, price = float(S), float(K), float(T), float(r), float(price)
    lo = max(0.0, S - K) if option_type == "call" else max(0.0, K - S)
    hi = S if option_type == "call" else K * math.exp(-r * T)
    tol = 1e-12
    if price < lo - tol or price > hi + tol:
        return np.nan
    def obj(sig):
        return black_scholes_price(S, K, T, r, sig, option_type) - price
    try:
        fa, fb = obj(1e-8), obj(5.0)
        if fa * fb > 0:
            return np.nan
        return float(brentq(obj, 1e-8, 5.0, xtol=1e-12, rtol=1e-12, maxiter=200))
    except Exception:
        return np.nan


# ---------------------------------------------------------------------------
# Core vol surface computation
# ---------------------------------------------------------------------------

def compute_vol_params(strikes: np.ndarray, mid_calls: np.ndarray,
                       mid_puts: np.ndarray, dte: int) -> Optional[Dict]:
    """
    Given a set of strikes and their call/put mid prices for one expiry,
    returns curve parameters (base_val, atm_vol, d0-d2, u0-u2) and smile data.

    Mirrors the per-expiry logic inside create_vol_surface_*.ipynb.
    Returns None if the chain is too thin to fit.
    """
    T = max(dte, 1) / 365.0

    # --- 1. Base via put-call parity ---
    synth = mid_calls - mid_puts
    rough_base = float(np.nanmean(strikes + synth))
    if rough_base <= 0:
        return None

    # Rough ATM vol from the ATM straddle
    atm_idx = int(np.argmin(np.abs(strikes - rough_base)))
    straddle = mid_calls[atm_idx] + mid_puts[atm_idx]
    rough_vol = straddle / (0.8 * rough_base * math.sqrt(T))
    if rough_vol <= 0 or not np.isfinite(rough_vol):
        rough_vol = 0.25

    # --- 2. Strike range filter: ±2.5σ ---
    sigma_d = rough_base * rough_vol * math.sqrt(T)
    mask = (strikes >= rough_base - 2.5 * sigma_d) & (strikes <= rough_base + 2.5 * sigma_d)
    if mask.sum() < 5:
        return None

    sk = strikes[mask]
    mc = mid_calls[mask]
    mp = mid_puts[mask]
    base_val = float(np.nanmean(sk + (mc - mp)))

    # --- 3. Implied volatilities ---
    iv_thresh = 0.2 * base_val * rough_vol * math.sqrt(T)
    ivs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for K, c, p in zip(sk, mc, mp):
            dist = K - base_val
            if dist < -iv_thresh:
                iv = implied_volatility(base_val, K, T, 0, p, "put")
            elif dist > iv_thresh:
                iv = implied_volatility(base_val, K, T, 0, c, "call")
            else:
                civ = implied_volatility(base_val, K, T, 0, c, "call")
                piv = implied_volatility(base_val, K, T, 0, p, "put")
                valid = [v for v in (civ, piv) if np.isfinite(v)]
                iv = float(np.mean(valid)) if valid else np.nan
            ivs.append(iv)

    ivs = np.array(ivs)
    valid = np.isfinite(ivs)
    if valid.sum() < 5:
        return None

    x, y = sk[valid], ivs[valid]

    # --- 4. 5th-degree polynomial fit ---
    try:
        coeffs = np.polyfit(x, y, deg=5)
    except Exception:
        return None

    poly = np.poly1d(coeffs)
    atm_vol = float(poly(base_val))
    if atm_vol <= 0 or not np.isfinite(atm_vol):
        return None

    # --- 5. Evaluate at ±0.5/1/2σ wings (same as create_vol_surface notebooks) ---
    sigma_d2 = base_val * atm_vol * math.sqrt(T)
    d0 = float(poly(base_val - 0.5 * sigma_d2))
    d1 = float(poly(base_val - 1.0 * sigma_d2))
    d2 = float(poly(base_val - 2.0 * sigma_d2))
    u0 = float(poly(base_val + 0.5 * sigma_d2))
    u1 = float(poly(base_val + 1.0 * sigma_d2))
    u2 = float(poly(base_val + 2.0 * sigma_d2))

    # Store as vol-point differences from ATM (same scaling as notebooks)
    result = {
        "base_val":  round(base_val, 2),
        "atm_vol":   round(100 * atm_vol, 4),          # %
        "d2":        round(100 * (d2 - atm_vol), 4),   # pp
        "d1":        round(100 * (d1 - atm_vol), 4),
        "d0":        round(100 * (d0 - atm_vol), 4),
        "u0":        round(100 * (u0 - atm_vol), 4),
        "u1":        round(100 * (u1 - atm_vol), 4),
        "u2":        round(100 * (u2 - atm_vol), 4),
    }

    # --- 6. Smile data for plotting ---
    lo_k = base_val - 2.5 * sigma_d2
    hi_k = base_val + 2.5 * sigma_d2
    plot_strikes = np.linspace(lo_k, hi_k, 120)
    plot_ivs = poly(plot_strikes)

    result["smile"] = {
        "moneyness": [round(float(k / base_val), 5) for k in plot_strikes],
        "iv_pct":    [round(float(iv) * 100, 4) for iv in plot_ivs],
        "strikes":   [round(float(k), 2) for k in plot_strikes],
    }
    result["raw_points"] = {
        "moneyness": [round(float(k / base_val), 5) for k in x],
        "iv_pct":    [round(float(iv) * 100, 4) for iv in y],
    }

    return result


# ---------------------------------------------------------------------------
# Skew and kurtosis  (identical to refine_vol_surface.ipynb)
# ---------------------------------------------------------------------------

def compute_skew(base: float, dte: int, atm_vol: float,
                 downside_param: float, upside_param: float,
                 factor: float) -> float:
    """
    Normalised market skew at a given moneyness factor.
    atm_vol, downside_param, upside_param are in percentage points (%).
    """
    sd = atm_vol * ((dte / 365) ** 0.5) / 100
    ds = base * (1 - factor * sd)
    us = base * (1 + factor * sd)
    T  = dte / 365

    real_put  = black_scholes_price(base, ds, T, 0, (atm_vol + downside_param) / 100, "put")
    real_call = black_scholes_price(base, us, T, 0, (atm_vol + upside_param)   / 100, "call")
    flat_put  = black_scholes_price(base, ds, T, 0, atm_vol / 100, "put")
    flat_call = black_scholes_price(base, us, T, 0, atm_vol / 100, "call")

    theta_excess = (real_call - real_put) - (flat_call - flat_put)

    x = factor
    m = (-0.01572933 * x**5 + 0.10580400 * x**4 - 0.21962478 * x**3
         + 0.08008275 * x**2 + 0.13803354 * x + 0.00115333)

    denom = sd * base * m
    return round(float(theta_excess / denom) if denom != 0 else 0.0, 4)


def compute_kurt(base: float, dte: int, atm_vol: float,
                 downside_param: float, upside_param: float,
                 factor: float) -> float:
    """
    Kurtosis excess premium (real strangle / flat strangle ratio).
    atm_vol, downside_param, upside_param are in percentage points (%).
    """
    sd = atm_vol * ((dte / 365) ** 0.5) / 100
    ds = base * (1 - factor * sd)
    us = base * (1 + factor * sd)
    T  = dte / 365

    real_put  = black_scholes_price(base, ds, T, 0, (atm_vol + downside_param) / 100, "put")
    real_call = black_scholes_price(base, us, T, 0, (atm_vol + upside_param)   / 100, "call")
    flat_put  = black_scholes_price(base, ds, T, 0, atm_vol / 100, "put")
    flat_call = black_scholes_price(base, us, T, 0, atm_vol / 100, "call")

    flat_strangle = flat_put + flat_call
    real_strangle = real_put + real_call
    return round(float(real_strangle / flat_strangle) if flat_strangle != 0 else 1.0, 4)


def enrich_with_skew_kurt(params: Dict, dte: int) -> Dict:
    """Add skew_0/1/2 and kurt_0/1/2 to a params dict in-place."""
    b = params["base_val"]
    v = params["atm_vol"]
    d0, d1, d2 = params["d0"], params["d1"], params["d2"]
    u0, u1, u2 = params["u0"], params["u1"], params["u2"]

    params["skew_0"] = compute_skew(b, dte, v, d0, u0, 0.5)
    params["skew_1"] = compute_skew(b, dte, v, d1, u1, 1.0)
    params["skew_2"] = compute_skew(b, dte, v, d2, u2, 2.0)
    params["kurt_0"] = compute_kurt(b, dte, v, d0, u0, 0.5)
    params["kurt_1"] = compute_kurt(b, dte, v, d1, u1, 1.0)
    params["kurt_2"] = compute_kurt(b, dte, v, d2, u2, 2.0)
    return params


# ---------------------------------------------------------------------------
# Historical comparison helpers
# ---------------------------------------------------------------------------

def percentile_rank(value: float, series: List[float]) -> Optional[float]:
    """Return the percentile rank of value within series (0–100)."""
    if not series:
        return None
    below = sum(1 for v in series if v <= value)
    return round(100 * below / len(series), 1)
