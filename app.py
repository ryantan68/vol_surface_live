"""
Live Vol Surface Dashboard — Streamlit app.
Launch with:  streamlit run app.py

Connects to IBKR TWS, fetches live option chains, fits the vol surface,
and displays the same curve parameters (atm_vol, d0–d2, u0–u2, skew, kurt)
as the historical refined Excel files.
"""
# ib_insync (via eventkit) requires an asyncio event loop at import time.
# Streamlit runs in a non-main thread that has none — create one first.
import asyncio
try:
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.colors as pc
from plotly.subplots import make_subplots
from datetime import datetime

from asset_config import ASSETS, ASSET_KEYS, get_asset
from ibkr_fetcher import IBKRVolFetcher

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Vol Surface Live",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Plotly dark theme defaults
# ---------------------------------------------------------------------------
PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#0e1117",
    plot_bgcolor="#0e1117",
    font=dict(family="monospace", color="#e0e0e0", size=12),
    margin=dict(l=50, r=20, t=40, b=40),
)

def _expiry_colors(n: int):
    """Generate n visually distinct colours for up to 24 expiries."""
    if n <= 1:
        return ["#58a6ff"]
    return pc.sample_colorscale("Turbo", [i / (n - 1) for i in range(n)])

# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------

def _init_state():
    if "fetcher" not in st.session_state:
        st.session_state.fetcher = None
    if "surface_cache" not in st.session_state:
        st.session_state.surface_cache = {}   # asset_key -> {data, fetched_at}
    if "chains_cache" not in st.session_state:
        st.session_state.chains_cache = {}    # asset_key -> chains_list (persists across reconnects)
    if "ibkr_port" not in st.session_state:
        st.session_state.ibkr_port = 7497
    if "ibkr_client_id" not in st.session_state:
        st.session_state.ibkr_client_id = 3
    if "max_dte" not in st.session_state:
        st.session_state.max_dte = 365
    if "selected_asset_key" not in st.session_state:
        st.session_state.selected_asset_key = ASSET_KEYS[0]


def get_fetcher() -> IBKRVolFetcher:
    f = st.session_state.fetcher
    if f is None or not f.is_connected():
        f = IBKRVolFetcher(
            port=st.session_state.ibkr_port,
            client_id=st.session_state.ibkr_client_id,
        )
        f.connect()
        # Restore chain metadata from session state so reqSecDefOptParams is
        # not repeated after a reconnect.
        f._chains_cache = st.session_state.chains_cache
        st.session_state.fetcher = f
    return f


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def build_smile_chart(expiry_list):
    """Vol smile: IV% vs moneyness (K/F) for each expiry."""
    fig = go.Figure()
    colors = _expiry_colors(len(expiry_list))

    for i, exp in enumerate(expiry_list):
        color = colors[i]
        smile = exp.get("smile", {})
        raw   = exp.get("raw_points", {})
        label = exp["month_label"]

        if smile:
            fig.add_trace(go.Scatter(
                x=smile["moneyness"], y=smile["iv_pct"],
                mode="lines", name=label,
                line=dict(color=color, width=2),
            ))
        if raw:
            fig.add_trace(go.Scatter(
                x=raw["moneyness"], y=raw["iv_pct"],
                mode="markers", name=f"{label} (raw)",
                marker=dict(color=color, size=5, opacity=0.6),
                showlegend=False,
            ))

    # ATM line
    fig.add_vline(x=1.0, line_dash="dash", line_color="#8b949e", line_width=1)

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="Vol Smile — IV% vs Moneyness (K/F)",
        xaxis_title="Moneyness (K / Forward)",
        yaxis_title="Implied Vol (%)",
        xaxis=dict(tickformat=".3f"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=420,
    )
    return fig


def build_term_structure_chart(expiry_list):
    """ATM vol term structure: ATM vol% vs DTE."""
    dtes    = [e["dte"] for e in expiry_list]
    vols    = [e["atm_vol"] for e in expiry_list]
    labels  = [e["month_label"] for e in expiry_list]
    colors  = [EXPIRY_COLORS[i % len(EXPIRY_COLORS)] for i in range(len(expiry_list))]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dtes, y=vols, mode="lines+markers+text",
        text=labels, textposition="top center",
        line=dict(color="#58a6ff", width=2),
        marker=dict(color=colors, size=10),
        name="ATM Vol",
    ))

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="ATM Vol Term Structure",
        xaxis_title="DTE (days)",
        yaxis_title="ATM Implied Vol (%)",
        height=320,
    )
    return fig


def build_skew_kurt_chart(expiry_list):
    """Skew and kurtosis at the 1σ level vs DTE."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Skew (1σ) vs DTE", "Kurtosis Premium (1σ) vs DTE"),
    )
    dtes   = [e["dte"]    for e in expiry_list]
    skews  = [e["skew_1"] for e in expiry_list]
    kurts  = [e["kurt_1"] for e in expiry_list]
    colors = [EXPIRY_COLORS[i % len(EXPIRY_COLORS)] for i in range(len(expiry_list))]

    fig.add_trace(go.Scatter(
        x=dtes, y=skews, mode="lines+markers",
        marker=dict(color=colors, size=9),
        line=dict(color="#f0883e", width=2),
        name="Skew 1σ",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=dtes, y=kurts, mode="lines+markers",
        marker=dict(color=colors, size=9),
        line=dict(color="#bc8cff", width=2),
        name="Kurt 1σ",
    ), row=1, col=2)

    # Zero skew reference
    fig.add_hline(y=0, line_dash="dash", line_color="#8b949e",
                  line_width=1, row=1, col=1)
    # Flat kurtosis reference
    fig.add_hline(y=1, line_dash="dash", line_color="#8b949e",
                  line_width=1, row=1, col=2)

    fig.update_layout(
        **PLOTLY_LAYOUT,
        showlegend=False,
        height=300,
    )
    fig.update_xaxes(title_text="DTE (days)")
    return fig


def build_wing_chart(expiry_list):
    """Downside/upside wing vol-point differences vs DTE for all three levels."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Downside Wings (vol pts above ATM)", "Upside Wings (vol pts vs ATM)"),
    )
    dtes = [e["dte"] for e in expiry_list]

    for level, (d_key, u_key, dash) in enumerate(
        [("d0", "u0", "solid"), ("d1", "u1", "dash"), ("d2", "u2", "dot")]
    ):
        label = ["0.5σ", "1σ", "2σ"][level]
        color = ["#58a6ff", "#3fb950", "#f0883e"][level]

        fig.add_trace(go.Scatter(
            x=dtes, y=[e[d_key] for e in expiry_list],
            mode="lines+markers", name=f"d{label}",
            line=dict(color=color, width=2, dash=dash),
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=dtes, y=[e[u_key] for e in expiry_list],
            mode="lines+markers", name=f"u{label}",
            line=dict(color=color, width=2, dash=dash),
        ), row=1, col=2)

    fig.add_hline(y=0, line_dash="dash", line_color="#8b949e", line_width=1,
                  row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color="#8b949e", line_width=1,
                  row=1, col=2)

    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=320,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(title_text="DTE (days)")
    fig.update_yaxes(title_text="Vol points (pp)", row=1, col=1)
    fig.update_yaxes(title_text="Vol points (pp)", row=1, col=2)
    return fig


# ---------------------------------------------------------------------------
# Parameter table
# ---------------------------------------------------------------------------

def build_param_table(expiry_list):
    rows = []
    for e in expiry_list:
        rows.append({
            "Expiry":     e["expiry"],
            "DTE":        e["dte"],
            "Spot/Fwd":   f"{e['base_val']:.2f}",
            "ATM Vol":    f"{e['atm_vol']:.2f}%",
            "d2":         f"{e['d2']:+.2f}",
            "d1":         f"{e['d1']:+.2f}",
            "d0":         f"{e['d0']:+.2f}",
            "u0":         f"{e['u0']:+.2f}",
            "u1":         f"{e['u1']:+.2f}",
            "u2":         f"{e['u2']:+.2f}",
            "Skew 0.5σ":  f"{e['skew_0']:+.2f}",
            "Skew 1σ":    f"{e['skew_1']:+.2f}",
            "Skew 2σ":    f"{e['skew_2']:+.2f}",
            "Kurt 0.5σ":  f"{e['kurt_0']:.3f}",
            "Kurt 1σ":    f"{e['kurt_1']:.3f}",
            "Kurt 2σ":    f"{e['kurt_2']:.3f}",
        })
    return pd.DataFrame(rows)


def style_param_table(df: pd.DataFrame):
    """Colour-code wing cols (d/u) and skew cols."""
    def color_signed(val):
        try:
            v = float(val.replace("%", "").replace("+", ""))
            if v > 0:
                return "color: #3fb950"
            if v < 0:
                return "color: #f85149"
        except Exception:
            pass
        return ""

    signed_cols = [c for c in df.columns
                   if any(c.startswith(p) for p in ("d", "u", "Skew"))]
    styles = df.style.applymap(color_signed, subset=signed_cols)
    return styles


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar():
    st.sidebar.title("⚙️ Settings")

    st.sidebar.subheader("IBKR Connection")
    st.sidebar.number_input("TWS Port", value=7497, step=1, key="ibkr_port")
    st.sidebar.number_input("Client ID", value=3, step=1, key="ibkr_client_id")

    # Asset picker — placed before Connect so we can pre-fetch its chain on connect
    st.sidebar.subheader("Asset")
    selected = st.sidebar.selectbox(
        "Select asset",
        ASSET_KEYS,
        format_func=lambda k: ASSETS[k].display_name,
        key="selected_asset_key",
    )

    f = st.session_state.fetcher
    connected = f is not None and f.is_connected()
    status_color = "🟢" if connected else "🔴"
    st.sidebar.markdown(f"**Status:** {status_color} {'Connected' if connected else 'Disconnected'}")

    if st.sidebar.button("🔌 Connect / Reconnect"):
        with st.sidebar:
            new_fetcher = None
            with st.spinner("Connecting to TWS..."):
                try:
                    if f and f.is_connected():
                        f.disconnect()
                    st.session_state.fetcher = None
                    new_fetcher = get_fetcher()
                    st.success("Connected!")
                except Exception as e:
                    st.error(f"Connection failed: {e}")

            # Pre-fetch chain metadata for the selected asset so the first
            # Fetch Live Surface call skips the slow reqSecDefOptParams call.
            if new_fetcher is not None:
                with st.spinner(
                    f"Pre-fetching chain metadata for "
                    f"{ASSETS[selected].display_name}…"
                ):
                    try:
                        new_fetcher._get_chains(get_asset(selected))
                        st.session_state.chains_cache = new_fetcher._chains_cache
                        st.success("Chain metadata ready — first fetch will be faster.")
                    except Exception as e:
                        st.warning(f"Pre-fetch skipped ({e}); will retry on Fetch.")

    st.sidebar.divider()

    st.sidebar.subheader("Options")
    st.sidebar.slider("Max DTE (days)", 30, 730, 365, step=30, key="max_dte",
                      help="Fetch all monthly expiries within this many days.")

    st.sidebar.divider()

    # Cached data summary
    cache = st.session_state.surface_cache
    if cache:
        st.sidebar.subheader("Cached surfaces")
        for key, entry in cache.items():
            ts = entry.get("fetched_at", "")
            n  = len(entry.get("data", []))
            st.sidebar.caption(f"• {ASSETS[key].display_name}: {n} expiries @ {ts}")

    return selected


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    _init_state()

    selected_key = render_sidebar()
    asset = get_asset(selected_key)

    # ---- Header ----
    st.title(f"📈 Vol Surface Live — {asset.display_name}")

    cache     = st.session_state.surface_cache
    cached    = cache.get(selected_key)
    has_data  = cached is not None and cached.get("data")

    col_fetch, col_ts = st.columns([2, 3])
    with col_fetch:
        fetch_btn = st.button("🔄 Fetch Live Surface", type="primary",
                              use_container_width=True)
    with col_ts:
        if has_data:
            st.caption(f"Last fetched: {cached['fetched_at']}")
        else:
            st.caption("No data yet — press Fetch to connect and compute.")

    # ---- Fetch flow ----
    if fetch_btn:
        progress_bar = st.progress(0)
        status_text  = st.empty()

        def progress_cb(step, total, msg):
            pct = int(step / max(total, 1) * 100)
            progress_bar.progress(pct, text=msg)
            status_text.text(msg)

        try:
            fetcher = get_fetcher()
        except Exception as e:
            st.error(f"❌ Cannot connect to TWS: {e}\n\n"
                     f"Make sure Trader Workstation is running on port "
                     f"{st.session_state.ibkr_port} and API access is enabled.")
            return

        max_dte = st.session_state.max_dte
        with st.spinner(f"Fetching {asset.display_name} full chain "
                        f"(max DTE={max_dte})…"):
            try:
                data = fetcher.fetch_full_surface(
                    selected_key,
                    max_dte=max_dte,
                    progress_cb=progress_cb,
                )
                cache[selected_key] = {
                    "data":       data,
                    "fetched_at": datetime.now().strftime("%H:%M:%S"),
                }
                st.session_state.surface_cache = cache
                # Persist chain metadata so future fetches (and reconnects) skip
                # the slow reqSecDefOptParams call.
                st.session_state.chains_cache = fetcher._chains_cache
                progress_bar.progress(100, text="Done!")
                st.success(f"✓ {len(data)} expiries computed for {asset.display_name}")
                st.rerun()
            except Exception as e:
                st.error(f"❌ Fetch failed: {e}")
                return

    # ---- Display cached data ----
    if not has_data:
        st.info("Press **Fetch Live Surface** to load live data from IBKR TWS.")
        return

    expiry_list = cached["data"]

    # -- Vol smile (full width) --
    st.plotly_chart(build_smile_chart(expiry_list),
                    use_container_width=True)

    # -- Term structure  +  Skew/Kurt side by side --
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(build_term_structure_chart(expiry_list),
                        use_container_width=True)
    with col2:
        st.plotly_chart(build_skew_kurt_chart(expiry_list),
                        use_container_width=True)

    # -- Wing chart (full width) --
    st.plotly_chart(build_wing_chart(expiry_list), use_container_width=True)

    # -- Parameter table --
    st.subheader("Curve Parameters")
    st.caption(
        "ATM Vol in %. Wing values (d/u) and Skew in vol points (pp) relative to ATM. "
        "Kurt = real strangle / flat strangle ratio (>1 = wings richer than flat vol)."
    )
    df = build_param_table(expiry_list)
    st.dataframe(
        style_param_table(df),
        use_container_width=True,
        hide_index=True,
    )

    # -- Download button --
    csv = df.to_csv(index=False).encode()
    st.download_button(
        label="⬇ Download CSV",
        data=csv,
        file_name=f"{selected_key}_vol_surface_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
