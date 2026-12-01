import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from inventory_math_helper import calculate_eoq, calculate_safety_stock, calculate_reorder_point

st.set_page_config(page_title='Supply Chain Disruption & Delay Advisor', layout='wide')
st.title('Predictive Supply Chain Disruption & Delivery Delay Advisor')
st.caption('Actionable pre-dispatch delay risk alerts and inventory buffer recommendations.')

def load_dataset():
    if os.path.exists('processed/dataco_cleaned.csv'):
        return pd.read_csv('processed/dataco_cleaned.csv'), True
    rng = np.random.default_rng(42)
    modes = ['Standard Class', 'Second Class', 'First Class', 'Same Day']
    markets = ['LATAM', 'Europe', 'Pacific Asia', 'USCA', 'Africa']
    rows = 2000
    sched = rng.choice([1, 2, 4, 5], size=rows, p=[0.1, 0.25, 0.55, 0.1])
    mode_col = rng.choice(modes, size=rows, p=[0.55, 0.2, 0.15, 0.1])
    market_col = rng.choice(markets, size=rows)
    base_prob = np.where(mode_col == 'Standard Class', 0.58, np.where(mode_col == 'Second Class', 0.72, np.where(mode_col == 'First Class', 0.45, 0.30)))
    is_late = (rng.random(rows) < base_prob).astype(int)
    return pd.DataFrame({
        'shipping_mode': mode_col,
        'market': market_col,
        'days_for_shipment_scheduled': sched,
        'is_late': is_late,
    }), False

df, is_real_data = load_dataset()
if not is_real_data:
    st.info('Running in cloud demo mode with simulated sample orders because local CSV files are excluded by `.gitignore`.')

c1, c2, c3 = st.columns(3)
c1.metric('Total Orders Analyzed', f"{len(df):,}")
c2.metric('Overall Late Delivery Rate', f"{df['is_late'].mean() * 100:.1f}%")
c3.metric('Avg Promised Transit Time', f"{df['days_for_shipment_scheduled'].mean():.1f} days")

st.divider()

st.subheader('1. Where Are Delays Happening?')
mode_df = df.groupby('shipping_mode', as_index=False)['is_late'].mean()
mode_df['late_pct'] = (mode_df['is_late'] * 100).round(1)
worst_mode = mode_df.sort_values('late_pct', ascending=False).iloc[0]

st.write(f"**Key Finding:** `{worst_mode['shipping_mode']}` has the highest delay rate at **{worst_mode['late_pct']}%**.")
fig = px.bar(mode_df, x='shipping_mode', y='late_pct', text='late_pct', labels={'shipping_mode': 'Shipping Mode', 'late_pct': 'Late Delivery Rate (%)'})
fig.update_traces(texttemplate='%{text}%', textposition='outside')
st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader('2. Pre-Dispatch Order Risk & Actionable Suggestions')
col_a, col_b, col_c = st.columns(3)
ship_mode = col_a.selectbox('Planned Shipping Mode', sorted(df['shipping_mode'].dropna().unique()))
market = col_b.selectbox('Destination Market', sorted(df['market'].dropna().unique()))
sched_days = col_c.number_input('Promised Delivery Window (Days)', min_value=0, max_value=30, value=4)

if os.path.exists('models/delay_risk_model.joblib'):
    bundle = joblib.load('models/delay_risk_model.joblib')
    model = bundle['model'] if isinstance(bundle, dict) else bundle
    cols = bundle['columns'] if isinstance(bundle, dict) else None
    sample = pd.DataFrame([{'shipping_mode': ship_mode, 'market': market, 'days_for_shipment_scheduled': sched_days}])
    encoded = pd.get_dummies(sample)
    if cols is not None:
        encoded = encoded.reindex(columns=cols, fill_value=0)
    risk_pct = float(model.predict_proba(encoded)[:, 1][0]) * 100
else:
    mode_rate = float(mode_df.loc[mode_df['shipping_mode'] == ship_mode, 'late_pct'].iloc[0])
    day_adjust = 8.0 if sched_days <= 2 else (-5.0 if sched_days >= 5 else 0.0)
    risk_pct = max(5.0, min(95.0, mode_rate + day_adjust))

if risk_pct >= 65:
    st.error(f'HIGH DELAY RISK ({risk_pct:.1f}% chance of late delivery)')
    st.markdown('**Recommended Actions:**\n- Upgrade from `' + ship_mode + '` to a faster shipping tier if order margin allows.\n- Add **+2 buffer days** to customer delivery estimates and flag the order for early warehouse picking.')
elif risk_pct >= 40:
    st.warning(f'MODERATE DELAY RISK ({risk_pct:.1f}% chance of late delivery)')
    st.markdown('**Recommended Actions:**\n- Check carrier capacity on the **' + market + '** route before dispatch.\n- Add **+1 buffer day** and monitor transit scans closely.')
else:
    st.success(f'LOW DELAY RISK ({risk_pct:.1f}% chance of late delivery — On-Time Expected)')
    st.markdown('**Recommended Actions:**\n- Proceed with standard `' + ship_mode + '` fulfillment without extra expediting cost.')

st.divider()

st.subheader('3. Smart Inventory & Reorder Advisor')
i1, i2, i3 = st.columns(3)
annual_d = i1.number_input('Annual Demand (units)', min_value=1, value=12000)
order_c = i2.number_input('Cost per Purchase Order ($)', min_value=1.0, value=50.0)
hold_c = i3.number_input('Annual Holding Cost per Unit ($)', min_value=0.1, value=4.0)

i4, i5, i6 = st.columns(3)
avg_d = i4.number_input('Average Daily Sales (units)', min_value=0.1, value=40.0)
std_d = i5.number_input('Daily Sales Fluctuation (Std Dev)', min_value=0.0, value=12.0)
lt_days = i6.number_input('Supplier Lead Time (days)', min_value=1.0, value=5.0)

eoq = calculate_eoq(annual_d, order_c, hold_c)
ss = calculate_safety_stock(std_d, lt_days)
rop = calculate_reorder_point(avg_d, lt_days, ss)

r1, r2, r3 = st.columns(3)
r1.metric('Optimal Order Size (EOQ)', f'{eoq:,.0f} units')
r2.metric('Safety Stock Cushion', f'{ss:,.0f} units')
r3.metric('Trigger Reorder At (ROP)', f'{rop:,.0f} units')

st.info(f'**Plain-English Action Plan:** Order **{eoq:,.0f} units** whenever stock drops to **{rop:,.0f} units**, and keep **{ss:,.0f} units** as safety stock.')
