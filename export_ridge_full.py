"""
Export full and partial Poly2 + Ridge models for browser use.
- Partial: Volume, Gender, VCI Suprarenal only (R2 ~0.75)
- Full: Volume, Gender, Age, VCI Suprarenal, VCI Venoatrial + engineered (R2 ~0.79)
"""

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import cross_val_score

np.random.seed(42)

df = pd.read_csv('liver_weight_dataset.csv')
eps = 1e-6

# --- Partial model (3 features) ---
partial_feats = ['Preoperation Volume (CC)', 'Gender', 'VCI Area Suprarenal (cm²)']
X_partial = df[partial_feats]
y = df['Intraoperation (GR)']

Xp_train, Xp_test, yp_train, yp_test = train_test_split(
    X_partial, y, test_size=0.2, random_state=42
)

pipe_partial = Pipeline([
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('scale', StandardScaler()),
    ('model', Ridge(alpha=10)),
])
pipe_partial.fit(Xp_train, yp_train)

ppred = pipe_partial.predict(Xp_test)
pr2 = r2_score(yp_test, ppred)
pmae = mean_absolute_error(yp_test, ppred)
pcv = cross_val_score(pipe_partial, X_partial, y, cv=5, scoring='r2').mean()
print(f"Partial R2: {pr2:.4f}, MAE: {pmae:.2f}g")

poly_p = pipe_partial.named_steps['poly']
scaler_p = pipe_partial.named_steps['scale']
ridge_p = pipe_partial.named_steps['model']

partial_out = {
    'feature_names': poly_p.get_feature_names_out(partial_feats).tolist(),
    'input_features': partial_feats,
    'scaler_mean': scaler_p.mean_.tolist(),
    'scaler_scale': scaler_p.scale_.tolist(),
    'ridge_intercept': float(ridge_p.intercept_),
    'ridge_coefs': ridge_p.coef_.tolist(),
    'metrics': {'r2': round(pr2, 4), 'mae_grams': round(pmae, 2), 'r2_cv_mean': round(pcv, 4)},
}

# --- Full model (10 features + engineered) ---
df['VCI Total (cm²)'] = df['VCI Area Suprarenal (cm²)'] + df['VCI Area Venoatrial (cm²)']
df['VCI Difference (cm²)'] = df['VCI Area Venoatrial (cm²)'] - df['VCI Area Suprarenal (cm²)']
df['Volume / VCI Total'] = df['Preoperation Volume (CC)'] / (df['VCI Total (cm²)'] + eps)
df['Volume x Age'] = df['Preoperation Volume (CC)'] * df['Age']
df['Volume x Gender'] = df['Preoperation Volume (CC)'] * df['Gender']

full_feats = [
    'Preoperation Volume (CC)', 'Gender', 'Age',
    'VCI Area Suprarenal (cm²)', 'VCI Area Venoatrial (cm²)',
    'VCI Total (cm²)', 'VCI Difference (cm²)',
    'Volume / VCI Total', 'Volume x Age', 'Volume x Gender',
]

X_full = df[full_feats]

Xf_train, Xf_test, yf_train, yf_test = train_test_split(
    X_full, y, test_size=0.2, random_state=42
)

pipe_full = Pipeline([
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('scale', StandardScaler()),
    ('model', Ridge(alpha=10)),
])
pipe_full.fit(Xf_train, yf_train)

fpred = pipe_full.predict(Xf_test)
fr2 = r2_score(yf_test, fpred)
fmae = mean_absolute_error(yf_test, fpred)
fcv = cross_val_score(pipe_full, X_full, y, cv=5, scoring='r2').mean()
print(f"Full R2: {fr2:.4f}, MAE: {fmae:.2f}g")

poly_f = pipe_full.named_steps['poly']
scaler_f = pipe_full.named_steps['scale']
ridge_f = pipe_full.named_steps['model']

full_out = {
    'feature_names': poly_f.get_feature_names_out(full_feats).tolist(),
    'input_features': full_feats,
    'scaler_mean': scaler_f.mean_.tolist(),
    'scaler_scale': scaler_f.scale_.tolist(),
    'ridge_intercept': float(ridge_f.intercept_),
    'ridge_coefs': ridge_f.coef_.tolist(),
    'metrics': {'r2': round(fr2, 4), 'mae_grams': round(fmae, 2), 'r2_cv_mean': round(fcv, 4)},
}

# --- Single JSON with both ---
output = {'partial': partial_out, 'full': full_out}
out_path = 'tfjs_model/poly2_ridge_params.json'
with open(out_path, 'w') as f:
    json.dump(output, f, indent=2)

print(f"\nSaved to {out_path}")
print("Copy to livery-one/public/models/")
