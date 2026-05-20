"""
Train an MLP model for liver weight prediction and export to TensorFlow.js format.

Features: Preoperation Volume (CC), Gender, VCI Area Suprarenal (cm²)
Target: Intraoperation (GR)

The script:
1. Loads the dataset and trains an MLP using Keras
2. Saves scaler parameters (mean/std) as JSON for browser-side normalization
3. Exports the model in TensorFlow.js LayersModel format
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras


DATASET_PATH = os.path.join(os.path.dirname(__file__), 'liver_weight_dataset.csv')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'tfjs_model')

FEATURE_COLS = ['Preoperation Volume (CC)', 'Gender', 'VCI Area Suprarenal (cm²)']
TARGET_COL = 'Intraoperation (GR)'


def main():
    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])
    print(f'Loaded {len(df)} rows')

    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.float32)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled, test_size=0.2, random_state=42
    )

    model = keras.Sequential([
        keras.layers.Input(shape=(3,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(1),
    ])

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss='mse', metrics=['mae'])

    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=500,
        batch_size=16,
        verbose=1,
        callbacks=[
            keras.callbacks.EarlyStopping(patience=50, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=20, min_lr=1e-6),
        ],
    )

    y_pred_scaled = model.predict(X_test).ravel()
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    y_true = scaler_y.inverse_transform(y_test.reshape(-1, 1)).ravel()

    mae = np.mean(np.abs(y_true - y_pred))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot

    print(f'\nTest R²: {r2:.4f}')
    print(f'Test MAE: {mae:.2f} grams')

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    saved_model_path = os.path.join(OUTPUT_DIR, 'saved_model')
    model.export(saved_model_path)
    print(f'\nSaved Keras model to {saved_model_path}')

    scaler_params = {
        'input_mean': scaler_X.mean_.tolist(),
        'input_std': scaler_X.scale_.tolist(),
        'output_mean': float(scaler_y.mean_[0]),
        'output_std': float(scaler_y.scale_[0]),
        'feature_names': FEATURE_COLS,
        'metrics': {
            'r2': round(float(r2), 4),
            'mae_grams': round(float(mae), 2),
        },
    }

    scaler_path = os.path.join(OUTPUT_DIR, 'scaler_params.json')
    with open(scaler_path, 'w') as f:
        json.dump(scaler_params, f, indent=2)
    print(f'Saved scaler params to {scaler_path}')

    tfjs_output = os.path.join(OUTPUT_DIR, 'tfjs')
    os.system(
        f'tensorflowjs_converter --input_format=tf_saved_model '
        f'--output_format=tfjs_graph_model '
        f'{saved_model_path} {tfjs_output}'
    )
    print(f'\nTF.js model exported to {tfjs_output}')
    print('Copy the contents of tfjs/ and scaler_params.json to livery-one/public/models/')


if __name__ == '__main__':
    main()
