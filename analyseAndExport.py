"""Model training and export for liver weight prediction with ridge regression."""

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
from constants import TEST_SIZE, RANDOM_STATE, CV_FOLDS, POLY_DEGREE, DEFAULT_ALPHA, ALPHA_GRID, EPS

warnings.filterwarnings('ignore')
np.random.seed(RANDOM_STATE)

# Load preprocessed dataset: columns parsed, decimals handled, BMI calculated.
df = pd.read_csv('liverWeightDataset.csv')

def evaluate(y_true, y_pred):
    """Compute R², RMSE, and MAE metrics."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        'R2': round(r2_score(y_true, y_pred), 4),
        'RMSE': round(float(np.sqrt(mse)), 2),
        'MAE': round(mean_absolute_error(y_true, y_pred), 2),
    }

y = df['Intraoperation (GR)']

# Test multiple feature combinations with linear regression.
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
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    model = LinearRegression().fit(Xt, yt)
    pred = model.predict(Xe)
    met = evaluate(ye, pred)
    cv = cross_val_score(LinearRegression(), X, y, cv=CV_FOLDS, scoring='r2').mean()
    lr_rows.append({'Features': name, 'R2 Test': met['R2'], 'R2 CV': round(cv, 4), 'MAE (g)': met['MAE']})

lr_df = pd.DataFrame(lr_rows).sort_values('R2 Test', ascending=False)
print(lr_df.to_string(index=False))

print("\n" + "=" * 60)
print("POLY2 + RIDGE COMPARISON")
print("=" * 60)

# Test same features with polynomial expansion and ridge regularization.
ridge_rows = []
for name, feats in feature_sets.items():
    X = df[feats]
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    pipe = Pipeline([
        ('poly', PolynomialFeatures(degree=POLY_DEGREE, include_bias=False)),
        ('scale', StandardScaler()),
        ('model', Ridge(alpha=DEFAULT_ALPHA)),
    ])
    pipe.fit(Xt, yt)
    pred = pipe.predict(Xe)
    met = evaluate(ye, pred)
    cv = cross_val_score(clone(pipe), X, y, cv=CV_FOLDS, scoring='r2').mean()
    ridge_rows.append({'Features': name, 'R2 Test': met['R2'], 'R2 CV': round(cv, 4), 'MAE (g)': met['MAE']})

ridge_df = pd.DataFrame(ridge_rows).sort_values('R2 Test', ascending=False)
print(ridge_df.to_string(index=False))

print("\n" + "=" * 60)
print("TUNED MODELS WITH ENGINEERED FEATURES")
print("=" * 60)

# Create engineered features: vascular ratios and interaction terms.
fe = df.copy()
fe['VCI Total (cm²)'] = fe['VCI Area Suprarenal (cm²)'] + fe['VCI Area Venoatrial (cm²)']
fe['VCI Diff (cm²)'] = fe['VCI Area Venoatrial (cm²)'] - fe['VCI Area Suprarenal (cm²)']
fe['Vol / VCI Total'] = fe['Preoperation Volume (CC)'] / (fe['VCI Total (cm²)'] + EPS)
fe['Vol x Age'] = fe['Preoperation Volume (CC)'] * fe['Age']
fe['Vol x Gender'] = fe['Preoperation Volume (CC)'] * fe['Gender']
fe['Vol x BMI'] = fe['Preoperation Volume (CC)'] * fe['BMI']
fe['Vol x Weight'] = fe['Preoperation Volume (CC)'] * fe['Weight (kg)']

# Define four model configurations: VCI-only (old), VCI+body (new), body-only, and minimal.
old_full_feats = [
    'Preoperation Volume (CC)', 'Gender', 'Age',
    'VCI Area Suprarenal (cm²)', 'VCI Area Venoatrial (cm²)',
    'VCI Total (cm²)', 'VCI Diff (cm²)', 'Vol / VCI Total', 'Vol x Age', 'Vol x Gender',
]

new_full_feats = [
    'Preoperation Volume (CC)', 'Gender', 'Age',
    'Height (cm)', 'Weight (kg)', 'BMI',
    'VCI Area Suprarenal (cm²)', 'VCI Area Venoatrial (cm²)',
    'VCI Total (cm²)', 'VCI Diff (cm²)', 'Vol / VCI Total', 'Vol x Age', 'Vol x Gender',
    'Vol x BMI', 'Vol x Weight',
]

body_only_feats = [
    'Preoperation Volume (CC)', 'Gender', 'Age',
    'Height (cm)', 'Weight (kg)', 'BMI',
    'Vol x Age', 'Vol x Gender', 'Vol x BMI', 'Vol x Weight',
]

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
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    # Grid search for best alpha value across CV folds.
    gs = GridSearchCV(
        Pipeline([
            ('poly', PolynomialFeatures(degree=POLY_DEGREE, include_bias=False)),
            ('scale', StandardScaler()),
            ('model', Ridge()),
        ]),
        {'model__alpha': ALPHA_GRID},
        cv=CV_FOLDS, scoring='r2', n_jobs=-1,
    )
    gs.fit(Xt, yt)
    pred = gs.predict(Xe)
    met = evaluate(ye, pred)
    cv = cross_val_score(clone(gs.best_estimator_), X, y, cv=CV_FOLDS, scoring='r2').mean()
    tuned_rows.append({
        'Model': name,
        'Alpha': gs.best_params_['model__alpha'],
        'R2 Test': met['R2'],
        'R2 CV': round(cv, 4),
        'MAE (g)': met['MAE'],
    })

tuned_df = pd.DataFrame(tuned_rows).sort_values('R2 Test', ascending=False)
print(tuned_df.to_string(index=False))

print("\n" + "=" * 60)
print("EXPORTING MODEL PARAMETERS")
print("=" * 60)

def export_poly2_ridge(feats, raw_df, alpha, label):
    """Train Poly2+Ridge and export params for browser-side prediction."""
    X = raw_df[feats]
    Xt, Xe, yt, ye = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    # Build pipeline: polynomial expansion → normalization → ridge regression.
    pipe = Pipeline([
        ('poly', PolynomialFeatures(degree=POLY_DEGREE, include_bias=False)),
        ('scale', StandardScaler()),
        ('model', Ridge(alpha=alpha)),
    ])
    pipe.fit(Xt, yt)
    pred = pipe.predict(Xe)
    met = evaluate(ye, pred)
    cv = cross_val_score(clone(pipe), X, y, cv=CV_FOLDS, scoring='r2').mean()
    print(f"  {label}: R2={met['R2']}, MAE={met['MAE']}g, CV={round(cv,4)}")

    poly = pipe.named_steps['poly']
    scaler = pipe.named_steps['scale']
    ridge = pipe.named_steps['model']

    # Export scaler and model coefficients as JSON for TypeScript inference.
    return {
        'inputFeatures': feats,
        'featureNames': poly.get_feature_names_out(feats).tolist(),
        'scalerMean': scaler.mean_.tolist(),
        'scalerScale': scaler.scale_.tolist(),
        'ridgeIntercept': float(ridge.intercept_),
        'ridgeCoefs': ridge.coef_.tolist(),
        'metrics': {
            'r2': met['R2'],
            'maeGrams': met['MAE'],
            'rmseGrams': met['RMSE'],
            'r2CvMean': round(cv, 4),
        },
    }

# Export five model variants: minimal, VCI-only, body-only, body-full, and combined.
partial_feats = ['Preoperation Volume (CC)', 'Gender', 'VCI Area Suprarenal (cm²)']

full_vci_feats = [
    'Preoperation Volume (CC)', 'Gender', 'Age',
    'VCI Area Suprarenal (cm²)', 'VCI Area Venoatrial (cm²)',
    'VCI Total (cm²)', 'VCI Diff (cm²)', 'Vol / VCI Total', 'Vol x Age', 'Vol x Gender',
]

body_simple_feats = [
    'Preoperation Volume (CC)', 'Gender',
    'Height (cm)', 'Weight (kg)', 'BMI',
]

body_full_feats = [
    'Preoperation Volume (CC)', 'Gender', 'Age',
    'Height (cm)', 'Weight (kg)', 'BMI',
    'Vol x Age', 'Vol x Gender', 'Vol x BMI', 'Vol x Weight',
]

all_feats = [
    'Preoperation Volume (CC)', 'Gender', 'Age',
    'Height (cm)', 'Weight (kg)', 'BMI',
    'VCI Area Suprarenal (cm²)', 'VCI Area Venoatrial (cm²)',
    'VCI Total (cm²)', 'VCI Diff (cm²)', 'Vol / VCI Total', 'Vol x Age', 'Vol x Gender',
    'Vol x BMI', 'Vol x Weight',
]

output = {
    'partial': export_poly2_ridge(partial_feats, df, alpha=DEFAULT_ALPHA, label='partial'),
    'full': export_poly2_ridge(full_vci_feats, fe, alpha=DEFAULT_ALPHA, label='full VCI'),
    'body_simple': export_poly2_ridge(body_simple_feats, fe, alpha=1, label='body simple (no age)'),
    'body_full': export_poly2_ridge(body_full_feats, fe, alpha=1, label='body full (with age)'),
    'all': export_poly2_ridge(all_feats, fe, alpha=DEFAULT_ALPHA, label='all features'),
}

import os
os.makedirs('tfjs_model', exist_ok=True)
out_path = 'tfjs_model/poly2_ridge_params.json'
with open(out_path, 'w') as f:
    json.dump(output, f, indent=2)
print(f"\nSaved to {out_path}")

print("\n" + "=" * 60)
print("BASELINE LINEAR REGRESSION (VOL + GENDER)")
print("=" * 60)

# Fit baseline model with volume and gender only for reference.
X_base = df[['Preoperation Volume (CC)', 'Gender']]
Xt, Xe, yt, ye = train_test_split(X_base, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
lr = LinearRegression().fit(Xt, yt)
base_pred = lr.predict(Xe)
base_met = evaluate(ye, base_pred)
base_cv = cross_val_score(LinearRegression(), X_base, y, cv=CV_FOLDS, scoring='r2').mean()

print(f"Intercept:  {lr.intercept_:.4f}")
print(f"Volume coef: {lr.coef_[0]:.6f}")
print(f"Gender coef: {lr.coef_[1]:.6f}")
print(f"R2 Test: {base_met['R2']}, MAE: {base_met['MAE']}g, CV: {round(base_cv,4)}")

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
