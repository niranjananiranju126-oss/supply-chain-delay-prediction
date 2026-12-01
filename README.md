# Predictive Supply Chain Disruption & Delivery Delay Analytics

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Place `DataCoSupplyChainDataset.csv` in the project root (ignored by Git via `.gitignore`).
3. Run `python 02_clean_data.py` to generate `processed/dataco_cleaned.csv`.
4. Run `python 04_train_models.py` to train XGBoost and save `models/delay_risk_model.joblib`.
5. Launch the dashboard: `python -m streamlit run 06_app.py`
