"""
IBKR data fetcher for the live vol surface dashboard.
Connects to TWS, pulls live option chain quotes, and returns structured data
ready for vol_surface_engine.compute_vol_params().
"""
import math
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Tuple

import numpy as np
import pandas as pd
from ib_insync import IB, Stock, Option, Future, FuturesOption

from asset_config import Asset, ASSETS, get_asset
from vol_surface_engine import compute_vol_params, enrich_with_skew_kurt


def _valid(v) -> bool:
    """True if v is a finite positive number (not None / nan / 0)."""
    return v is not None and not math.isnan(v) and v > 0


def _mid_from_ticker(t) -> Optional[float]:
    """
    Extract a usable mid price from a ticker.

    Priority:
      1. Bid/ask mid    — live or delayed quote during market hours
      2. Last trade     — works when spread is unavailable
      3. Close price    — previous-session settlement; always populated in
                          delayed-frozen mode (reqMarketDataType=4), so this
                          is the primary after-hours fallback.
    """
    if _valid(t.bid) and _valid(t.ask):
        return (t.bid + t.ask) / 2
    if _valid(t.last):
        return t.last
    if _valid(t.close):
        return t.close
    return None


class IBKRVolFetcher:
    """
    Manages a single persistent TWS connection and exposes high-level
    methods to fetch option chain data and compute vol surface parameters.

    Uses client_id=3 by default to avoid clashing with greeks_live (id=1).
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 7497,
                 client_id: int = 3):
        self.ib = IB()
        self.host = host
        self.port = port
        self.client_id = client_id
        self.connected = False
        self._chains_cache: Dict[str, list] = {}   # asset_key -> reqSecDefOptParams result

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        try:
            self.ib.connect(self.host, self.port, clientId=self.client_id)
            # Type 4 = delayed frozen: returns the last known delayed price even
            # after market close.  Type 3 (live delayed) stops updating after
            # hours, causing all option snapshot requests to return empty tickers.
            self.ib.reqMarketDataType(4)
            self.connected = True
            return True
        except Exception as e:
            self.connected = False
            raise ConnectionError(f"Cannot connect to TWS on port {self.port}: {e}")

    def disconnect(self):
        if self.connected:
            try:
                self.ib.disconnect()
            except Exception:
                pass
            self.connected = False

    def is_connected(self) -> bool:
        return self.connected and self.ib.isConnected()

    def ensure_connected(self):
        if not self.is_connected():
            self.connect()

    # ------------------------------------------------------------------
    # Underlying spot price
    # ------------------------------------------------------------------

    def get_underlying_price(self, asset: Asset,
                             futures_expiry: str = "") -> Optional[float]:
        """Fetch the current underlying price (stock or front-month future)."""
        try:
            if asset.asset_type == "equity":
                contract = Stock(asset.symbol, asset.exchange, asset.currency)
            else:
                fe = futures_expiry or self._nearest_futures_expiry(asset)
                if not fe:
                    return None
                contract = Future(asset.symbol, fe, asset.exchange)

            self.ib.qualifyContracts(contract)
            # snapshot=True avoids error 10091 and the 100-line streaming limit.
            ticker = self.ib.reqMktData(contract, "", True, False)
            self.ib.sleep(2)
            price = _mid_from_ticker(ticker)
            return round(price, 4) if price else None

        except Exception as e:
            print(f"  ✗ Error fetching spot for {asset.display_name}: {e}")
            return None

    def _nearest_futures_expiry(self, asset: Asset) -> str:
        """Return the YYYYMM expiry for the nearest qualifying futures contract."""
        today = datetime.now()
        for months_ahead in range(1, 8):
            dt = today + timedelta(days=30 * months_ahead)
            expiry = dt.strftime("%Y%m")
            try:
                f = Future(asset.symbol, expiry, asset.exchange)
                self.ib.qualifyContracts(f)
                if f.conId and f.conId > 0:
                    return expiry
            except Exception:
                continue
        return ""

    # ------------------------------------------------------------------
    # Option chain metadata (strikes + expirations)
    # ------------------------------------------------------------------

    def _get_chains(self, asset: Asset) -> list:
        """Fetch (and cache) option chain metadata via reqSecDefOptParams."""
        if asset.key in self._chains_cache:
            return self._chains_cache[asset.key]

        und_type = "STK" if asset.asset_type == "equity" else "FUT"
        fop_exchange = "" if asset.asset_type == "equity" else asset.exchange

        # Some TWS versions reject underlyingConId=0 with error 321.
        # Qualify the underlying first to obtain its real conId.
        if asset.asset_type == "equity":
            und_contract = Stock(asset.symbol, asset.exchange, asset.currency)
        else:
            fe = self._nearest_futures_expiry(asset)
            und_contract = Future(asset.symbol, fe, asset.exchange) if fe else None

        und_con_id = 0
        if und_contract is not None:
            try:
                self.ib.qualifyContracts(und_contract)
                und_con_id = und_contract.conId if und_contract.conId else 0
            except Exception:
                pass

        chains = self.ib.reqSecDefOptParams(
            underlyingSymbol=asset.symbol,
            futFopExchange=fop_exchange,
            underlyingSecType=und_type,
            underlyingConId=und_con_id,
        )
        self._chains_cache[asset.key] = chains
        return chains

    def get_monthly_expiries(self, asset: Asset,
                             min_dte: int = 7,
                             max_dte: int = 730,
                             max_expiries: int = 24) -> List[str]:
        """
        Return up to max_expiries monthly option expiry strings (YYYYMMDD)
        within [min_dte, max_dte] days, sorted nearest-first.

        Equities: filtered to 3rd Friday/Thursday only.
        Futures:  one per calendar month (already monthly).
        """
        chains = self._get_chains(asset)
        if not chains:
            return []

        today = datetime.now()

        # Collect all expirations across chains (pick chain with most strikes)
        best_chain = max(chains, key=lambda c: len(c.strikes))
        raw_exps = best_chain.expirations

        # Normalise to YYYYMMDD
        normalised: List[Tuple[int, str, datetime]] = []
        for e in raw_exps:
            try:
                if len(e) == 6:
                    dt = datetime.strptime(e + "15", "%Y%m%d")  # mid-month approx
                else:
                    dt = datetime.strptime(e, "%Y%m%d")
                dte = (dt - today).days
                if min_dte <= dte <= max_dte:
                    e8 = dt.strftime("%Y%m%d")
                    normalised.append((dte, e8, dt))
            except ValueError:
                continue

        normalised.sort()

        if asset.asset_type == "equity":
            # Keep only 3rd Thursday or 3rd Friday per month
            monthly, seen = [], set()
            for dte, e8, dt in normalised:
                ym = (dt.year, dt.month)
                if ym in seen:
                    continue
                if self._is_third_fri_or_thu(dt):
                    monthly.append(e8)
                    seen.add(ym)
        else:
            # One per calendar month
            monthly, seen = [], set()
            for dte, e8, dt in normalised:
                ym = (dt.year, dt.month)
                if ym not in seen:
                    monthly.append(e8)
                    seen.add(ym)

        return monthly[:max_expiries]

    @staticmethod
    def _is_third_fri_or_thu(dt: datetime) -> bool:
        """True if dt is the 3rd Friday (4) or 3rd Thursday (3) of its month."""
        for weekday in (4, 3):
            count = 0
            for day in range(1, 32):
                try:
                    candidate = dt.replace(day=day)
                except ValueError:
                    break
                if candidate.weekday() == weekday:
                    count += 1
                    if count == 3:
                        if candidate.date() == dt.date():
                            return True
                        break
        return False

    def _best_chain_for_expiry(self, asset: Asset, expiry8: str):
        """
        Return the OptionChain with the most strikes that covers expiry8.
        The returned object carries exchange, multiplier, and tradingClass —
        the fields TWS needs to resolve an option contract unambiguously
        without qualifyContracts.
        """
        chains = self._get_chains(asset)
        prefix = expiry8[:6]
        best = None
        for chain in chains:
            if any(e.startswith(prefix) or e == expiry8
                   for e in chain.expirations):
                if best is None or len(chain.strikes) > len(best.strikes):
                    best = chain
        return best

    def get_strikes_for_expiry(self, asset: Asset, expiry8: str) -> List[float]:
        """Return the sorted strike list for a given YYYYMMDD expiry."""
        chain = self._best_chain_for_expiry(asset, expiry8)
        return sorted(chain.strikes) if chain else []

    # ------------------------------------------------------------------
    # Option chain price fetch (single expiry — used for standalone calls)
    # ------------------------------------------------------------------

    def _build_strike_contracts(self, asset: Asset,
                                expiry8: str) -> Tuple[List[float], list]:
        """
        Return (filtered_strikes, contracts) for one expiry without any
        IBKR network calls.  Used by both the single and batched fetch paths.

        Strike selection: all strikes within ±35% of the median strike (ATM
        proxy).  This covers approximately ±3σ for typical vol/maturity
        combinations, matching the full-chain approach of the Databento
        notebooks while avoiding requests for hundreds of deep-OTM contracts.

        Contract construction: uses the exchange, multiplier, and tradingClass
        from the OptionChain returned by reqSecDefOptParams.  Without these
        fields TWS sends error 200 (no security definition) for every request.
        """
        chain = self._best_chain_for_expiry(asset, expiry8)
        if chain is None:
            return [], []

        all_strikes = sorted(chain.strikes)
        if not all_strikes:
            return [], []

        # ±35% of ATM proxy (median strike)
        atm = float(np.median(all_strikes))
        strikes = [K for K in all_strikes if atm * 0.65 <= K <= atm * 1.35]
        if len(strikes) < 5:
            strikes = all_strikes  # fallback: use full list if filter too tight

        if len(strikes) < 5:
            return [], []

        # Pull exchange / multiplier / tradingClass from the chain so TWS can
        # uniquely identify each contract without qualifyContracts.
        exch = chain.exchange or ("SMART" if asset.asset_type == "equity"
                                  else asset.exchange)
        mult = chain.multiplier or ""
        tc   = chain.tradingClass or ""

        contracts = []
        for K in strikes:
            if asset.asset_type == "equity":
                contracts.append(Option(
                    asset.symbol, expiry8, K, "C", exch,
                    multiplier=mult, currency=asset.currency, tradingClass=tc,
                ))
                contracts.append(Option(
                    asset.symbol, expiry8, K, "P", exch,
                    multiplier=mult, currency=asset.currency, tradingClass=tc,
                ))
            else:
                contracts.append(FuturesOption(
                    asset.symbol, expiry8, K, "C", asset.exchange,
                    multiplier=mult, currency=asset.currency,
                ))
                contracts.append(FuturesOption(
                    asset.symbol, expiry8, K, "P", asset.exchange,
                    multiplier=mult, currency=asset.currency,
                ))
        return strikes, contracts

    def fetch_option_chain(self, asset: Asset, expiry8: str) -> Optional[pd.DataFrame]:
        """
        Fetch live call/put mid prices for a centred sample of strikes.
        Returns DataFrame with columns: strike, mid_call, mid_put.
        Returns None if the chain is too thin or all quotes are stale.
        """
        try:
            strikes, contracts = self._build_strike_contracts(asset, expiry8)
            if not strikes:
                print(f"  ✗ No usable strikes for {asset.display_name} {expiry8}")
                return None

            dte = (datetime.strptime(expiry8, "%Y%m%d") - datetime.now()).days
            print(f"    Fetching {len(strikes)} strikes × 2 legs "
                  f"for {asset.display_name} {expiry8} (DTE={dte})")

            # snapshot=True: one-time delivery, no streaming subscription,
            # does not count against the 100-line market-data limit.
            ticker_map = {(round(c.strike, 4), c.right): self.ib.reqMktData(c, "", True, False)
                          for c in contracts}
            self.ib.sleep(2)   # wait for snapshot responses

            price_map: Dict[Tuple[float, str], float] = {}
            for c in contracts:
                key = (round(c.strike, 4), c.right)
                t = ticker_map.get(key)
                if t is None:
                    continue
                mid = _mid_from_ticker(t)
                if mid is not None:
                    price_map[key] = mid

            rows = []
            for K in strikes:
                Kr = round(K, 4)
                call_mid = price_map.get((Kr, "C"))
                put_mid  = price_map.get((Kr, "P"))
                if call_mid is not None and put_mid is not None:
                    rows.append({"strike": Kr,
                                 "mid_call": call_mid,
                                 "mid_put":  put_mid})

            if len(rows) < 5:
                print(f"  ✗ Too few quoted pairs ({len(rows)})")
                return None

            return pd.DataFrame(rows)

        except Exception as e:
            print(f"  ✗ Error in fetch_option_chain ({asset.key} {expiry8}): {e}")
            return None

    # ------------------------------------------------------------------
    # Full surface pipeline  (full chain — all strikes, all monthly expiries)
    # ------------------------------------------------------------------

    def fetch_full_surface(self, asset_key: str,
                           max_dte: int = 365,
                           progress_cb=None) -> List[Dict]:
        """
        Full-chain vol surface pipeline.

        Downloads all strikes (±35% of ATM proxy) for every monthly expiry
        within max_dte days.  Requests are issued in batches of 300 contracts
        with a 5 s snapshot wait between batches — matching the full-chain
        approach of the Databento notebooks.

        Typical timings (SPY, delayed-frozen data):
          ~25–35 s for 12 expiries (~1 500 contracts, 5 batches)
          ~50–65 s for 24 expiries (~3 000 contracts, 10 batches)

        progress_cb(step, total, message) is called after each batch.
        """
        self.ensure_connected()
        asset = get_asset(asset_key)

        # ── 1. Resolve all monthly expiries up to max_dte ─────────────────
        if progress_cb:
            progress_cb(0, 1, f"Resolving expiries for {asset.display_name}…")

        expiries = self.get_monthly_expiries(
            asset, min_dte=7, max_dte=max_dte, max_expiries=24
        )
        if not expiries:
            raise ValueError(f"No monthly expiries found for {asset.display_name}.")
        print(f"  {len(expiries)} expiries (max_dte={max_dte}): {expiries}")

        # ── 2. Build ALL contracts for ALL expiries (no network calls yet) ──
        exp_meta: List[Dict] = []
        all_contracts: list  = []
        today = datetime.now()

        for idx, expiry8 in enumerate(expiries):
            dte = (datetime.strptime(expiry8, "%Y%m%d") - today).days
            label = f"M{idx + 1} ({expiry8}, DTE={dte})"
            strikes, contracts = self._build_strike_contracts(asset, expiry8)
            if not strikes:
                print(f"  ⚠ Skipping {label} — no usable strikes")
                continue
            print(f"    {label}: {len(strikes)} strikes × 2 legs")
            exp_meta.append({"expiry8": expiry8, "dte": dte, "label": label,
                              "strikes": strikes, "contracts": contracts})
            all_contracts.extend(contracts)

        if not all_contracts:
            raise ValueError(
                f"No option contracts could be built for {asset.display_name}.")

        print(f"  Total: {len(all_contracts)} contracts across {len(exp_meta)} expiries")

        # ── 3. Batch market-data requests (300 per batch, 5 s wait each) ──
        # snapshot=True: one-time delivery, not counted against the 100-line
        # simultaneous streaming limit.  Batching avoids overwhelming TWS.
        BATCH = 300
        n_batches  = math.ceil(len(all_contracts) / BATCH)
        n_steps    = n_batches + 1          # +1 for the fitting step
        ticker_map: Dict[Tuple, object] = {}

        for b in range(n_batches):
            batch = all_contracts[b * BATCH:(b + 1) * BATCH]
            for c in batch:
                key = (round(c.strike, 4), c.right,
                       c.lastTradeDateOrContractMonth)
                ticker_map[key] = self.ib.reqMktData(c, "", True, False)

            done = min((b + 1) * BATCH, len(all_contracts))
            if progress_cb:
                progress_cb(
                    b + 1, n_steps,
                    f"Batch {b+1}/{n_batches}: {done}/{len(all_contracts)} "
                    f"contracts requested — waiting for quotes…"
                )
            self.ib.sleep(5)   # wait for snapshot responses

        # ── 4. Read prices ─────────────────────────────────────────────────
        price_map: Dict[Tuple, float] = {}
        for c in all_contracts:
            key = (round(c.strike, 4), c.right,
                   c.lastTradeDateOrContractMonth)
            t = ticker_map.get(key)
            if t is None:
                continue
            mid = _mid_from_ticker(t)
            if mid is not None:
                price_map[key] = mid

        n_quoted = len(price_map)
        print(f"  {n_quoted}/{len(all_contracts)} contracts returned a price")

        # ── 5. Compute vol params per expiry ──────────────────────────────
        if progress_cb:
            progress_cb(n_steps, n_steps, "Fitting vol surface…")

        results: List[Dict] = []
        for meta in exp_meta:
            expiry8 = meta["expiry8"]
            dte     = meta["dte"]
            label   = meta["label"]
            strikes = meta["strikes"]

            rows = []
            for K in strikes:
                Kr = round(K, 4)
                call_mid = price_map.get((Kr, "C", expiry8))
                put_mid  = price_map.get((Kr, "P", expiry8))
                if call_mid is not None and put_mid is not None:
                    rows.append({"strike": Kr,
                                 "mid_call": call_mid,
                                 "mid_put":  put_mid})

            if len(rows) < 5:
                print(f"  ⚠ Skipping {label} — only {len(rows)} quoted pairs")
                continue

            chain_df = pd.DataFrame(rows)
            params   = compute_vol_params(
                chain_df["strike"].values,
                chain_df["mid_call"].values,
                chain_df["mid_put"].values,
                dte,
            )
            if params is None:
                print(f"  ⚠ Skipping {label} — vol fit failed")
                continue

            params = enrich_with_skew_kurt(params, dte)
            params["expiry"]      = expiry8
            params["dte"]         = dte
            params["month_label"] = label
            results.append(params)
            print(f"  ✓ {label}: ATM={params['atm_vol']:.2f}%  "
                  f"skew1={params['skew_1']:.2f}  kurt1={params['kurt_1']:.3f}")

        if progress_cb:
            progress_cb(n_steps, n_steps,
                        f"Done — {len(results)}/{len(exp_meta)} expiries computed.")

        if not results:
            raise ValueError(
                f"Vol surface computation yielded no valid expiries for "
                f"{asset.display_name}. Check market data permissions.")

        return results
