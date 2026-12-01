import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from inventory_math_helper import calculate_eoq, calculate_safety_stock, calculate_reorder_point

st.set_page_config(page_title='Supply Chain Disruption & Delay Analytics', layout='wide')
st.title('Predictive Supply Chain Disruption & Delivery Delay Analytics')

if not os.path.exists('processed/dataco_cleaned.csv'):
    st.error('Missing processed/dataco_cleaned.csv. Run 02_clean_data.py first.')
    st.stop()

df = pd.read_csv('processed/dataco_cleaned.csv')

c1, c2, c3 = st.columns(3)
c1.metric('Total Shipments', f"{len(df):,}")
c2.metric('Historical Late Rate', f"{df['is_late'].mean() * 100:.2f}%")
c3.metric('Avg Scheduled Days', f"{df['days_for_shipment_scheduled'].mean():.2f}")

st.subheader('Delay Rate by Shipping Mode')
mode_df = df.groupby('shipping_mode', as_index=False)['is_late'].mean()
mode_df['late_pct'] = mode_df['is_late'] * 100
fig = px.bar(mode_df, x='shipping_mode', y='late_pct', labels={'late_pct': 'Late Delivery (%)'})
st.plotly_chart(fig, use_container_width=True)

st.subheader('Pre-Dispatch Delay Risk Predictor')
if os.path.exists('models/delay_risk_model.joblib'):
    bundle = joblib.load('models/delay_risk_model.joblib')
    model = bundle['model'] if isinstance(bundle, dict) else bundle
    cols = bundle['columns'] if isinstance(bundle, dict) else None

    col_a, col_b, col_c = st.columns(3)
    ship_mode = col_a.selectbox('Shipping Mode', sorted(df['shipping_mode'].dropna().unique()))
    market = col_b.selectbox('Market', sorted(df['market'].dropna().unique()))
    sched_days = col_c.number_input('Scheduled Shipment Days', min_value=0, max_value=30, value=4)

    sample = pd.DataFrame([{'shipping_mode': ship_mode, 'market': market, 'days_for_shipment_scheduled': sched_days}])
    encoded = pd.get_dummies(sample)
    if cols is not None:
        encoded = encoded.reindex(columns=cols, fill_value=0)
    risk_prob = float(model.predict_proba(encoded)[:, 1][0])
    st.info(f'Estimated Delay Risk Probability: {risk_prob * 100:.1f}%')
else:
    st.warning('Run 04_train_models.py to generate models/delay_risk_model.joblib.')

st.subheader('Inventory Buffer & Order Planning (EOQ, Safety Stock, ROP)')
i1, i2, i3 = st.columns(3)
annual_d = i1.number_input('Annual Demand (units)', min_value=1, value=12000)
order_c = i2.number_input('Order Cost ($)', min_value=1.0, value=50.0)
hold_c = i3.number_input('Annual Holding Cost / Unit ($)', min_value=0.1, value=4.0)

i4, i5, i6 = st.columns(3)
avg_d = i4.number_input('Avg Daily Demand', min_value=0.1, value=40.0)
std_d = i5.number_input('Daily Demand Std Dev', min_value=0.0, value=12.0)
lt_days = i6.number_input('Lead Time (days)', min_value=1.0, value=5.0)

eoq = calculate_eoq(annual_d, order_c, hold_c)
ss = calculate_safety_stock(std_d, lt_days)
rop = calculate_reorder_point(avg_d, lt_days, ss)

r1, r2, r3 = st.columns(3)
r1.metric('EOQ (units)', f'{eoq:,.2f}')
r2.metric('Safety Stock (units)', f'{ss:,.2f}')
r3.metric('Reorder Point (units)', f'{rop:,.2f}')
