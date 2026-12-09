from datetime import datetime
import importlib.util
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from inventory_math_helper import compute_dynamic_inventory

# Load 02_clean_data.py dynamically since the filename starts with digits
_clean_data_path = Path(__file__).resolve().parent / "02_clean_data.py"
_spec = importlib.util.spec_from_file_location("clean_data_module", _clean_data_path)
_clean_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_clean_data)

MARKETS = _clean_data.MARKETS
MODE_BASE_LATE_RATES = _clean_data.MODE_BASE_LATE_RATES
SHIPPING_MODES = _clean_data.SHIPPING_MODES
load_supply_chain_data = _clean_data.load_supply_chain_data

st.set_page_config(
    page_title="Predictive Supply Chain Disruption & Delivery Delay Advisor",
    page_icon="🚚",
    layout="wide",
)

MARKET_COORDS = {
    "Europe": (51.92, 4.48),          # Rotterdam Hub
    "Pacific Asia": (1.29, 103.85),   # Singapore Hub
    "USCA": (33.74, -118.27),         # Los Angeles Hub
    "LATAM": (8.98, -79.52),          # Panama Hub
    "Africa": (-29.85, 31.02),        # Durban Hub
}

MARKET_RISK_ADJ = {
    "Europe": 0.020,
    "Pacific Asia": 0.030,
    "LATAM": 0.010,
    "USCA": -0.020,
    "Africa": 0.040,
}


@st.cache_resource(show_spinner=False)
def load_trained_model():
    """Loads a saved model artifact if present in the repo directory."""
    for filename in ["xgb_delay_model.pkl", "xgboost_model.pkl", "model.pkl", "rf_model.pkl"]:
        path = Path(__file__).resolve().parent / filename
        if path.exists():
            try:
                return joblib.load(path), filename
            except Exception:
                pass
    return None, None


@st.cache_data(ttl=600, show_spinner=False)
def get_live_weather_penalty(market: str) -> tuple[float, str]:
    """Queries Open-Meteo for live destination hub wind & precipitation."""
    lat, lon = MARKET_COORDS.get(market, (51.92, 4.48))
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}&current=wind_speed_10m,precipitation"
    )
    try:
        payload = requests.get(url, timeout=4).json()
        current = payload.get("current", {})
        wind = float(current.get("wind_speed_10m", 0.0))
        precip = float(current.get("precipitation", 0.0))

        if wind >= 40.0 or precip >= 5.0:
            return 0.12, f"Severe Weather (Wind {wind:.1f} km/h, Rain {precip:.1f} mm) | +12.0% risk"
        if wind >= 25.0 or precip >= 1.0:
            return 0.05, f"Moderate Weather (Wind {wind:.1f} km/h, Rain {precip:.1f} mm) | +5.0% risk"
        return 0.00, f"Clear Hub (Wind {wind:.1f} km/h, Rain {precip:.1f} mm) | +0.0% risk"
    except Exception:
        return 0.00, "Weather API offline | Using baseline model"


def predict_delay_probability(
    shipping_mode: str,
    market: str,
    promised_days: float,
    weather_penalty: float = 0.0,
    model=None,
) -> float:
    """Computes calibrated delay probability combining mode/market/window signals and live weather."""
    base = MODE_BASE_LATE_RATES.get(shipping_mode, 0.566)
    market_shift = MARKET_RISK_ADJ.get(market, 0.0)
    window_shift = (float(promised_days) - 4.0) * 0.015

    heuristic_prob = float(np.clip(base + market_shift + window_shift + weather_penalty, 0.03, 0.98))

    if model is not None and hasattr(model, "predict_proba"):
        try:
            mode_idx = SHIPPING_MODES.index(shipping_mode) if shipping_mode in SHIPPING_MODES else 2
            mkt_idx = MARKETS.index(market) if market in MARKETS else 0
            features = np.array([[mode_idx, mkt_idx, float(promised_days)]])
            model_prob = float(model.predict_proba(features)[0][1])
            blended = 0.70 * model_prob + 0.30 * heuristic_prob + weather_penalty
            return float(np.clip(blended, 0.03, 0.98))
        except Exception:
            return heuristic_prob

    return heuristic_prob


def risk_badge(prob: float) -> tuple[str, str]:
    pct = prob * 100.0
    if pct >= 65.0:
        return "HIGH DELAY RISK", "🔴"
    if pct >= 45.0:
        return "MODERATE DELAY RISK", "🟡"
    return "LOW DELAY RISK", "🟢"


# --- SIDEBAR CONTROLS ---
st.sidebar.title("⚡ Real-Time Control Center")
uploaded_csv = st.sidebar.file_uploader("Upload Order CSV (Optional)", type=["csv"])
live_stream_enabled = st.sidebar.toggle("Live Incoming Order Feed (10s)", value=True)
alert_threshold_pct = st.sidebar.slider("High-Risk Alert Threshold (%)", min_value=30, max_value=90, value=65)
poll_seconds = st.sidebar.select_slider("Stream Refresh Interval (sec)", options=[5, 10, 15, 30], value=10)

df_orders, data_source_label = load_supply_chain_data(uploaded_csv)
trained_model, model_filename = load_trained_model()

st.sidebar.caption(f"**Data Source:** {data_source_label}")
st.sidebar.caption(f"**Model:** {model_filename if model_filename else 'Calibrated Risk Engine'}")

# --- HEADER & SECTION 1: WHERE ARE DELAYS HAPPENING? ---
st.title("Predictive Supply Chain Disruption & Delivery Delay Advisor")
st.caption("Real-time delay diagnostics, pre-dispatch risk scoring, and dynamic inventory simulation.")

overall_late_rate = float(df_orders["late_delivery"].mean() * 100.0)
avg_promised_days = float(df_orders["promised_days"].mean())

st.header("1. Where Are Delays Happening?")
k1, k2, k3 = st.columns(3)
k1.metric("Orders Analyzed", f"{len(df_orders):,}")
k2.metric("Overall Late Delivery Rate", f"{overall_late_rate:.1f}%")
k3.metric("Avg Promised Transit Time", f"{avg_promised_days:.1f} days")

mode_summary = (
    df_orders.groupby("shipping_mode", as_index=False)
    .agg(
        orders=("order_id", "count"),
        late_rate_pct=("late_delivery", lambda s: round(float(s.mean() * 100.0), 1)),
        avg_days=("promised_days", lambda s: round(float(s.mean()), 1)),
    )
    .sort_values("late_rate_pct", ascending=False)
)

col_chart, col_table = st.columns([1.4, 1.0])
with col_chart:
    fig_modes = px.bar(
        mode_summary,
        x="shipping_mode",
        y="late_rate_pct",
        color="late_rate_pct",
        color_continuous_scale="OrRd",
        text="late_rate_pct",
        title="Late Delivery Rate (%) by Shipping Mode",
        labels={"shipping_mode": "Shipping Mode", "late_rate_pct": "Late Rate (%)"},
    )
    fig_modes.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_modes.update_layout(showlegend=False, coloraxis_showscale=False, yaxis_range=[0, 85])
    st.plotly_chart(fig_modes, use_container_width=True)

with col_table:
    st.dataframe(mode_summary, use_container_width=True, hide_index=True)

st.divider()

# --- SECTION 2: PRE-DISPATCH SIMULATOR & LIVE ORDER STREAM ---
st.header("2. Pre-Dispatch Risk Simulator & Live Order Stream")

sim_col1, sim_col2, sim_col3 = st.columns(3)
sim_mode = sim_col1.selectbox("Planned Shipping Mode", SHIPPING_MODES, index=3)
sim_market = sim_col2.selectbox("Destination Market", MARKETS, index=0)
sim_days = sim_col3.slider("Delivery Window (Days)", min_value=1, max_value=14, value=7)

weather_penalty, weather_status = get_live_weather_penalty(sim_market)
sim_prob = predict_delay_probability(sim_mode, sim_market, sim_days, weather_penalty, trained_model)
risk_label, risk_icon = risk_badge(sim_prob)

r1, r2, r3 = st.columns(3)
r1.metric("Predicted Delay Probability", f"{sim_prob * 100.0:.1f}%")
r2.metric("Risk Level", f"{risk_icon} {risk_label}")
r3.metric("Live Hub Weather Impact", f"+{weather_penalty * 100.0:.1f}%", weather_status.split("|")[0].strip())

if sim_prob * 100.0 >= alert_threshold_pct:
    st.warning(
        f"**Action Recommended:** Switching from **{sim_mode}** to **First Class** or **Same Day** "
        f"reduces delay exposure for **{sim_market}** ({sim_days}-day window) while factoring in **{weather_status}**."
    )
else:
    st.success(
        f"**Within Threshold:** Current plan for **{sim_mode}** to **{sim_market}** "
        f"is below your {alert_threshold_pct}% alert threshold."
    )

st.subheader("Live Incoming Order Queue")


@st.fragment(run_every=f"{poll_seconds}s" if live_stream_enabled else None)
def render_live_order_stream():
    rng = np.random.default_rng()
    batch_rows = []
    for _ in range(6):
        m = str(rng.choice(SHIPPING_MODES, p=[0.10, 0.15, 0.50, 0.25]))
        mkt = str(rng.choice(MARKETS))
        days = int(rng.integers(2, 9))
        val = float(np.round(rng.uniform(75.0, 1800.0), 2))
        w_pen, w_msg = get_live_weather_penalty(mkt)
        prob = predict_delay_probability(m, mkt, days, w_pen, trained_model)
        pct = round(prob * 100.0, 1)

        if pct >= alert_threshold_pct:
            rec = "Upgrade to First Class" if m in ["Second Class", "Standard Class"] else "Expedite & Notify"
        else:
            rec = "Standard Dispatch"

        batch_rows.append({
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Order ID": f"LIVE-{int(rng.integers(10000, 99999))}",
            "Shipping Mode": m,
            "Market": mkt,
            "Window (d)": days,
            "Value ($)": val,
            "Delay Risk (%)": pct,
            "Hub Signal": w_msg.split("|")[0].strip(),
            "Action": rec,
        })

    live_df = pd.DataFrame(batch_rows)
    flagged = int((live_df["Delay Risk (%)"] >= alert_threshold_pct).sum())

    m1, m2, m3 = st.columns(3)
    m1.metric("Live Batch Orders", len(live_df), f"Every {poll_seconds}s" if live_stream_enabled else "Paused")
    m2.metric("Batch Avg Delay Risk", f"{live_df['Delay Risk (%)'].mean():.1f}%")
    m3.metric("Orders Above Threshold", flagged, delta="Intervene" if flagged else "Normal", delta_color="inverse")

    st.dataframe(live_df, use_container_width=True, hide_index=True)
    st.download_button(
        label="Download Live Batch Action CSV",
        data=live_df.to_csv(index=False).encode("utf-8"),
        file_name=f"live_dispatch_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )


render_live_order_stream()

st.divider()

# --- SECTION 3: DYNAMIC REORDER POINT & MONTE CARLO SIMULATION ---
st.header("3. Dynamic Reorder Point & Stockout Simulator")

inv1, inv2, inv3, inv4 = st.columns(4)
daily_demand = inv1.number_input("Avg Daily Demand (units)", min_value=1, max_value=5000, value=30)
base_lead_time = inv2.number_input("Base Lead Time (days)", min_value=1, max_value=60, value=5)
replenish_mode = inv3.selectbox("Replenishment Mode", SHIPPING_MODES, index=3)
replenish_market = inv4.selectbox("Supply Hub Market", MARKETS, index=0)

rep_weather_pen, _ = get_live_weather_penalty(replenish_market)
rep_delay_prob = predict_delay_probability(
    replenish_mode, replenish_market, base_lead_time, rep_weather_pen, trained_model
)

inv_stats = compute_dynamic_inventory(
    daily_demand=float(daily_demand),
    base_lead_time=float(base_lead_time),
    delay_probability=rep_delay_prob,
)

s1, s2, s3, s4 = st.columns(4)
s1.metric("Mode Delay Risk", f"{rep_delay_prob * 100.0:.1f}%", replenish_mode)
s2.metric("Risk-Adjusted Lead Time", f"{inv_stats['effective_lead_time']:.1f} days", f"+{inv_stats['delay_buffer_days']:.1f}d buffer")
s3.metric("Dynamic Reorder Point", f"{inv_stats['dynamic_rop']:,} units", f"Safety stock: {inv_stats['safety_stock']:,}")
s4.metric("30-Day Stockout Risk", f"{inv_stats['stockout_probability']:.1f}%", f"EOQ: {inv_stats['eoq']:,} units")

fig_mc = px.histogram(
    inv_stats["lead_time_demand_samples"],
    nbins=35,
    title="Monte Carlo Lead-Time Demand Distribution (1,000 Simulations)",
    labels={"value": "Demand During Lead Time (Units)", "count": "Simulated Runs"},
)
fig_mc.add_vline(
    x=inv_stats["dynamic_rop"],
    line_dash="dash",
    line_color="red",
    annotation_text=f"ROP: {inv_stats['dynamic_rop']}",
)
st.plotly_chart(fig_mc, use_container_width=True)
