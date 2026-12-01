import os
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

os.makedirs('models', exist_ok=True)
df = pd.read_csv('processed/dataco_cleaned.csv')

X = pd.get_dummies(df.drop(columns=['is_late']), drop_first=False)
y = df['is_late'].astype(int)

rng = np.random.default_rng(42)
idx = rng.permutation(len(df))
split = int(0.8 * len(df))
train_idx, test_idx = idx[:split], idx[split:]

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

xgb = XGBClassifier(
    n_estimators=150,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss',
    n_jobs=-1,
)
xgb.fit(X_train, y_train)

probs = xgb.predict_proba(X_test)[:, 1]
preds = (probs >= 0.5).astype(int)
acc = float((preds == y_test.to_numpy()).mean())

pos_scores = probs[y_test.to_numpy() == 1]
neg_scores = probs[y_test.to_numpy() == 0]
auc = float((pos_scores[:, None] > neg_scores[None, :]).mean())

print(f'XGBoost ROC-AUC: {auc:.4f} | Acc: {acc:.4f}')
joblib.dump({'model': xgb, 'columns': X.columns.tolist()}, 'models/delay_risk_model.joblib')
print('Saved best model to models/delay_risk_model.joblib')
