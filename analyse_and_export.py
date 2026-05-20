"""
Updated model training for liver weight prediction.
Incorporates height and weight features from updated.csv.
Exports ridge model variants and reports findings.
"""

import json
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.base import clone

warnings.filterwarnings('ignore')
np.random.seed(42)

# ============================================================
# 1. PARSE updated.csv → liver_weight_dataset.csv
# ============================================================

raw = pd.read_csv('updated.csv', header=0)
raw.columns = [
    'Patient', 'ID',
    'Intraoperation (GR)',
    'Preoperation Volume (CC)',
    'Gender',
    'Age',
    'Height (cm)',
    'Weight (kg)',
    'VCI Area Suprarenal (cm²)',
    'VCI Area Venoatrial (cm²)',
]

def fix_decimal(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, str):
        return float(val.replace(',', '.'))
    return float(val)

raw['VCI Area Suprarenal (cm²)'] = raw['VCI Area Suprarenal (cm²)'].apply(fix_decimal)
raw['VCI Area Venoatrial (cm²)'] = raw['VCI Area Venoatrial (cm²)'].apply(fix_decimal)
raw['Height (cm)'] = pd.to_numeric(raw['Height (cm)'], errors='coerce')
raw['Weight (kg)'] = pd.to_numeric(raw['Weight (kg)'], errors='coerce')

# BMI as derived feature
raw['BMI'] = raw['Weight (kg)'] / (raw['Height (cm)'] / 100) ** 2

df = raw.drop(columns=['Patient', 'ID'])
df.to_csv('liver_weight_dataset.csv', index=False)

print("=" * 60)
print(f"Dataset saved: {len(df)} rows")
print("\nMissing values:")
print(df.isnull().sum())
print("\nSummary statistics:")
print(df.describe().round(2))

# ============================================================
# 2. MODEL EVALUATION HELPERS
# ============================================================

def evaluate(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        'R2': round(r2_score(y_true, y_pred), 4),
        'RMSE': round(float(np.sqrt(mse)), 2),
        'MAE': round(mean_absolute_error(y_true, y_pred), 2),
    }

y = df['Intraoperation (GR)']
EPS = 1e-6

# ============================================================
# 3. LINEAR REGRESSION FEATURE COMPARISON
# ============================================================

feature_sets = {
    'Baseline (Vol + Gender)':          ['Preoperation Volume (CC)', 'Gender'],
    'Vol + Gender + Age':               ['Preoperation Volume (CC)', 'Gender', 'Age'],
    'Vol + Gender + BMI':               ['Preoperation Volume (CC)', 'Gender', 'BMI'],
    'Vol + Gender + Height + Weight':   ['Preoperation Volume (CC)', 'Gender', 'Height (cm)', 'Weight (kg)'],
    'Vol + Gender + Age + BMI':         ['Preoperation Volume (CC)', 'Gender', 'Age', 'BMI'],
    'Vol + Gender + Age + H + W':       ['Preoperation Volume (CC)', 'Gender', 'Age', 'Height (cm)', 'Weight (kg)'],
    'Vol + Gender + VCI Supra':         ['Preoperation Volume (CC)', 'Gender', 'VCI Area Suprarenal (cm²)'],
    'All (no BMI)':                     ['Preoperation Volume (CC)', 'Gender', 'Age', 'Height (cm)', 'Weight (kg)',
                                          'VCI Area Suprarenal (cm²)', 'VCI Area Venoatrial (cm²)'],
    'All + BMI':                        ['Preoperation Volume (CC)', 'Gender', 'Age', 'Height (cm)', 'Weight (kg)', 'BMI',
                                          'VCI Area Suprarenal (cm²)', 'VCI Area Venoatrial (cm²)'],
}

print("\n" + "=" * 60)
print("LINEAR REGRESSION COMPARISON")
print("=" * 60)

lr_rows = []
for name, feats in feature_sets.items():
    X = df[feats]
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(Xt, yt)
    pred = model.predict(Xe)
    met = evaluate(ye, pred)
    cv = cross_val_score(LinearRegression(), X, y, cv=5, scoring='r2').mean()
    lr_rows.append({'Features': name, 'R2 Test': met['R2'], 'R2 CV': round(cv, 4), 'MAE (g)': met['MAE']})

lr_df = pd.DataFrame(lr_rows).sort_values('R2 Test', ascending=False)
print(lr_df.to_string(index=False))

# ============================================================
# 4. POLY2 + RIDGE COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("POLY2 + RIDGE COMPARISON")
print("=" * 60)

ridge_rows = []
for name, feats in feature_sets.items():
    X = df[feats]
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('scale', StandardScaler()),
        ('model', Ridge(alpha=10)),
    ])
    pipe.fit(Xt, yt)
    pred = pipe.predict(Xe)
    met = evaluate(ye, pred)
    cv = cross_val_score(clone(pipe), X, y, cv=5, scoring='r2').mean()
    ridge_rows.append({'Features': name, 'R2 Test': met['R2'], 'R2 CV': round(cv, 4), 'MAE (g)': met['MAE']})

ridge_df = pd.DataFrame(ridge_rows).sort_values('R2 Test', ascending=False)
print(ridge_df.to_string(index=False))

# ============================================================
# 5. TUNE BEST MODELS WITH ENGINEERED FEATURES
# ============================================================

print("\n" + "=" * 60)
print("TUNED MODELS WITH ENGINEERED FEATURES")
print("=" * 60)

# Body-aware engineered features
fe = df.copy()
fe['VCI Total (cm²)'] = fe['VCI Area Suprarenal (cm²)'] + fe['VCI Area Venoatrial (cm²)']
fe['VCI Diff (cm²)'] = fe['VCI Area Venoatrial (cm²)'] - fe['VCI Area Suprarenal (cm²)']
fe['Vol / VCI Total'] = fe['Preoperation Volume (CC)'] / (fe['VCI Total (cm²)'] + EPS)
fe['Vol x Age'] = fe['Preoperation Volume (CC)'] * fe['Age']
fe['Vol x Gender'] = fe['Preoperation Volume (CC)'] * fe['Gender']
fe['Vol x BMI'] = fe['Preoperation Volume (CC)'] * fe['BMI']
fe['Vol x Weight'] = fe['Preoperation Volume (CC)'] * fe['Weight (kg)']

# Model A: Original full features (benchmark - old best)
old_full_feats = [
    'Preoperation Volume (CC)', 'Gender', 'Age',
    'VCI Area Suprarenal (cm²)', 'VCI Area Venoatrial (cm²)',
    'VCI Total (cm²)', 'VCI Diff (cm²)', 'Vol / VCI Total', 'Vol x Age', 'Vol x Gender',
]

# Model B: Full features + body measurements
new_full_feats = [
    'Preoperation Volume (CC)', 'Gender', 'Age',
    'Height (cm)', 'Weight (kg)', 'BMI',
    'VCI Area Suprarenal (cm²)', 'VCI Area Venoatrial (cm²)',
    'VCI Total (cm²)', 'VCI Diff (cm²)', 'Vol / VCI Total', 'Vol x Age', 'Vol x Gender',
    'Vol x BMI', 'Vol x Weight',
]

# Model C: Body-only (no VCI required) with engineering
body_only_feats = [
    'Preoperation Volume (CC)', 'Gender', 'Age',
    'Height (cm)', 'Weight (kg)', 'BMI',
    'Vol x Age', 'Vol x Gender', 'Vol x BMI', 'Vol x Weight',
]

# Model D: Minimal body (Volume + Gender + Height + Weight)
minimal_body_feats = [
    'Preoperation Volume (CC)', 'Gender',
    'Height (cm)', 'Weight (kg)', 'BMI',
]

tuned_scenarios = {
    'Old Full (no body)':     old_full_feats,
    'New Full (+ body)':      new_full_feats,
    'Body-only enhanced':     body_only_feats,
    'Minimal body':           minimal_body_feats,
}

tuned_rows = []
for name, feats in tuned_scenarios.items():
    X = fe[feats]
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=0.2, random_state=42)
    gs = GridSearchCV(
        Pipeline([
            ('poly', PolynomialFeatures(degree=2, include_bias=False)),
            ('scale', StandardScaler()),
            ('model', Ridge()),
        ]),
        {'model__alpha': [0.1, 1, 10, 50, 100]},
        cv=5, scoring='r2', n_jobs=-1,
    )
    gs.fit(Xt, yt)
    pred = gs.predict(Xe)
    met = evaluate(ye, pred)
    cv = cross_val_score(clone(gs.best_estimator_), X, y, cv=5, scoring='r2').mean()
    tuned_rows.append({
        'Model': name,
        'Alpha': gs.best_params_['model__alpha'],
        'R2 Test': met['R2'],
        'R2 CV': round(cv, 4),
        'MAE (g)': met['MAE'],
    })

tuned_df = pd.DataFrame(tuned_rows).sort_values('R2 Test', ascending=False)
print(tuned_df.to_string(index=False))

# ============================================================
# 6. EXPORT MODEL PARAMETERS (4 variants for website)
# ============================================================

print("\n" + "=" * 60)
print("EXPORTING MODEL PARAMETERS")
print("=" * 60)

def export_poly2_ridge(feats, raw_df, alpha, label):
    X = raw_df[feats]
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('scale', StandardScaler()),
        ('model', Ridge(alpha=alpha)),
    ])
    pipe.fit(Xt, yt)
    pred = pipe.predict(Xe)
    met = evaluate(ye, pred)
    cv = cross_val_score(clone(pipe), X, y, cv=5, scoring='r2').mean()
    print(f"  {label}: R2={met['R2']}, MAE={met['MAE']}g, CV={round(cv,4)}")

    poly = pipe.named_steps['poly']
    scaler = pipe.named_steps['scale']
    ridge = pipe.named_steps['model']

    return {
        'input_features': feats,
        'feature_names': poly.get_feature_names_out(feats).tolist(),
        'scaler_mean': scaler.mean_.tolist(),
        'scaler_scale': scaler.scale_.tolist(),
        'ridge_intercept': float(ridge.intercept_),
        'ridge_coefs': ridge.coef_.tolist(),
        'metrics': {
            'r2': met['R2'],
            'mae_grams': met['MAE'],
            'rmse_grams': met['RMSE'],
            'r2_cv_mean': round(cv, 4),
        },
    }

# Variant 1: partial (Vol + Gender + VCI Supra) — existing baseline for MLP companion
partial_feats = ['Preoperation Volume (CC)', 'Gender', 'VCI Area Suprarenal (cm²)']

# Variant 2: full VCI (Vol + Gender + Age + VCI Supra + VCI Veno + engineered)
full_vci_feats = [
    'Preoperation Volume (CC)', 'Gender', 'Age',
    'VCI Area Suprarenal (cm²)', 'VCI Area Venoatrial (cm²)',
    'VCI Total (cm²)', 'VCI Diff (cm²)', 'Vol / VCI Total', 'Vol x Age', 'Vol x Gender',
]

# Variant 3: body_simple (Vol + Gender + Height + Weight + BMI, no Age, no VCI)
body_simple_feats = [
    'Preoperation Volume (CC)', 'Gender',
    'Height (cm)', 'Weight (kg)', 'BMI',
]

# Variant 4: body_full (Vol + Gender + Age + Height + Weight + BMI + interactions, no VCI)
body_full_feats = [
    'Preoperation Volume (CC)', 'Gender', 'Age',
    'Height (cm)', 'Weight (kg)', 'BMI',
    'Vol x Age', 'Vol x Gender', 'Vol x BMI', 'Vol x Weight',
]

# Variant 5: everything (Vol + Gender + Age + Body + VCI + engineered)
all_feats = [
    'Preoperation Volume (CC)', 'Gender', 'Age',
    'Height (cm)', 'Weight (kg)', 'BMI',
    'VCI Area Suprarenal (cm²)', 'VCI Area Venoatrial (cm²)',
    'VCI Total (cm²)', 'VCI Diff (cm²)', 'Vol / VCI Total', 'Vol x Age', 'Vol x Gender',
    'Vol x BMI', 'Vol x Weight',
]

output = {
    'partial': export_poly2_ridge(partial_feats, df, alpha=10, label='partial'),
    'full': export_poly2_ridge(full_vci_feats, fe, alpha=10, label='full VCI'),
    'body_simple': export_poly2_ridge(body_simple_feats, fe, alpha=1, label='body simple (no age)'),
    'body_full': export_poly2_ridge(body_full_feats, fe, alpha=1, label='body full (with age)'),
    'all': export_poly2_ridge(all_feats, fe, alpha=10, label='all features'),
}

import os
os.makedirs('tfjs_model', exist_ok=True)
out_path = 'tfjs_model/poly2_ridge_params.json'
with open(out_path, 'w') as f:
    json.dump(output, f, indent=2)
print(f"\nSaved to {out_path}")

# ============================================================
# 7. LINEAR BASELINE COEFFICIENTS (updated)
# ============================================================

print("\n" + "=" * 60)
print("UPDATED LINEAR BASELINE COEFFICIENTS")
print("=" * 60)

X_base = df[['Preoperation Volume (CC)', 'Gender']]
Xt, Xe, yt, ye = train_test_split(X_base, y, test_size=0.2, random_state=42)
lr = LinearRegression().fit(Xt, yt)
base_pred = lr.predict(Xe)
base_met = evaluate(ye, base_pred)
base_cv = cross_val_score(LinearRegression(), X_base, y, cv=5, scoring='r2').mean()

print(f"Intercept:  {lr.intercept_:.4f}")
print(f"Volume coef: {lr.coef_[0]:.6f}")
print(f"Gender coef: {lr.coef_[1]:.6f}")
print(f"R2 Test: {base_met['R2']}, MAE: {base_met['MAE']}g, CV: {round(base_cv,4)}")

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
