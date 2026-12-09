from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st

SHIPPING_MODES = ["Same Day", "First Class", "Standard Class", "Second Class"]
MARKETS = ["Europe", "LATAM", "Pacific Asia", "USCA", "Africa"]

MODE_BASE_LATE_RATES = {
    "Same Day": 0.315,
    "First Class": 0.459,
    "Standard Class": 0.594,
    "Second Class": 0.697,
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardizes uploaded CSV column names and fills missing operational fields."""
    cleaned = df.copy()
    cleaned.columns = [str(col).strip().lower().replace(" ", "_") for col in cleaned.columns]

    rename_map = {
        "shipping_mode_name": "shipping_mode",
        "mode": "shipping_mode",
        "market_name": "market",
        "region": "market",
        "promised_delivery_days": "promised_days",
        "days_for_shipping_(scheduled)": "promised_days",
        "late_delivery_risk": "late_delivery",
        "is_late": "late_delivery",
        "sales": "order_value",
        "revenue": "order_value",
    }
    cleaned = cleaned.rename(columns={k: v for k, v in rename_map.items() if k in cleaned.columns})

    if "order_id" not in cleaned.columns:
        cleaned["order_id"] = [f"ORD-{10000 + i}" for i in range(len(cleaned))]

    if "timestamp" not in cleaned.columns:
        cleaned["timestamp"] = pd.date_range(end=datetime.now(), periods=len(cleaned), freq="15min")
    else:
        cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], errors="coerce").fillna(datetime.now())

    if "shipping_mode" not in cleaned.columns:
        cleaned["shipping_mode"] = np.random.choice(SHIPPING_MODES, len(cleaned), p=[0.10, 0.15, 0.50, 0.25])
    else:
        cleaned["shipping_mode"] = cleaned["shipping_mode"].astype(str).str.strip()

    if "market" not in cleaned.columns:
        cleaned["market"] = np.random.choice(MARKETS, len(cleaned))
    else:
        cleaned["market"] = cleaned["market"].astype(str).str.strip()

    if "promised_days" not in cleaned.columns:
        cleaned["promised_days"] = np.random.randint(2, 8, len(cleaned))
    else:
        cleaned["promised_days"] = pd.to_numeric(cleaned["promised_days"], errors="coerce").fillna(4).clip(1, 30)

    if "order_value" not in cleaned.columns:
        cleaned["order_value"] = np.round(np.random.uniform(50.0, 1500.0, len(cleaned)), 2)
    else:
        cleaned["order_value"] = pd.to_numeric(cleaned["order_value"], errors="coerce").fillna(250.0)

    if "late_delivery" not in cleaned.columns:
        probs = cleaned["shipping_mode"].map(MODE_BASE_LATE_RATES).fillna(0.566)
        cleaned["late_delivery"] = np.random.binomial(1, np.clip(probs, 0.05, 0.95))
    else:
        cleaned["late_delivery"] = pd.to_numeric(cleaned["late_delivery"], errors="coerce").fillna(0).clip(0, 1).astype(int)

    return cleaned


@st.cache_data(ttl=60, show_spinner=False)
def load_supply_chain_data(uploaded_file=None, sample_size: int = 2000) -> tuple[pd.DataFrame, str]:
    """Loads uploaded CSV data or generates a realistic 2,000-order supply chain dataset."""
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        return normalize_columns(raw_df), f"Live Upload ({len(raw_df):,} rows)"

    rng = np.random.default_rng(42)
    modes = rng.choice(SHIPPING_MODES, size=sample_size, p=[0.10, 0.15, 0.50, 0.25])
    markets = rng.choice(MARKETS, size=sample_size)
    promised_days = np.full(sample_size, 3.3) + rng.normal(0, 1.1, size=sample_size)
    promised_days = np.clip(np.round(promised_days, 1), 1.0, 10.0)
    order_value = np.round(rng.uniform(50.0, 1500.0, size=sample_size), 2)

    late_probs = pd.Series(modes).map(MODE_BASE_LATE_RATES).to_numpy()
    late_delivery = rng.binomial(1, np.clip(late_probs, 0.05, 0.95))

    df = pd.DataFrame({
        "order_id": [f"ORD-{10000 + i}" for i in range(sample_size)],
        "timestamp": pd.date_range(end=datetime.now(), periods=sample_size, freq="15min"),
        "shipping_mode": modes,
        "market": markets,
        "promised_days": promised_days,
        "order_value": order_value,
        "late_delivery": late_delivery,
    })
    return df, "Simulated Real-Time Stream (2,000 orders)"
