<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/logo-dark.svg">
    <img alt="Livery.estimator" src=".github/logo-light.svg" height="44">
  </picture>
</p>

<h1 align="center">livery-estimator</h1>

<p align="center">
  Machine learning pipeline for predicting liver weight from preoperative measurements.<br>
  Trains and exports the models served by <a href="https://livery.one">livery.one</a>.
</p>

---

## Dataset

- **File**: `liverWeightDataset.csv` — 102 right lobe living liver donors with complete records
- **Target**: intraoperative liver weight (grams)
- **Features**: preoperative volume (CC), gender, age, height (cm), weight (kg), BMI, VCI area suprarenal (cm²), VCI area venoatrial (cm²)
- **Gender encoding**: 0 = female, 1 = male
- **Split**: 80/20 train/test (`random_state=42`), 5-fold cross-validation

Training and export constants (split sizes, ridge alpha grid, MLP architecture) live in `constants.py`.

## Models

### Linear regression (baseline)

Uses only Volume + Gender. Exported as hardcoded coefficients for the frontend.

```
Weight = 169.817 + 0.6444 × Volume (CC) − 0.6907 × Gender
```

| Metric | Value |
|--------|-------|
| R² | 0.77 |
| MAE | 32.2g |

### Polynomial ridge regression (Poly2 + Ridge)

Five variants, each `PolynomialFeatures(degree=2)` + `StandardScaler` + `Ridge`. The frontend auto-selects the best variant for the inputs it has.

| Variant | Input features | R² (test) | R² (CV) | MAE |
|---------|---------------|-----------|---------|-----|
| `partial` | Volume, Gender, VCI Suprarenal | 0.739 | 0.670 | 35.2g |
| `full` | Volume, Gender, Age, VCI Suprarenal, VCI Venoatrial + engineered | 0.796 | 0.698 | 32.3g |
| `body_simple` | Volume, Gender, Height, Weight, BMI | **0.859** | 0.741 | 30.3g |
| `body_full` | Volume, Gender, Age, Height, Weight, BMI + interactions | 0.833 | 0.753 | 32.5g |
| `all` | All 15 features | 0.849 | 0.719 | 30.7g |

Body measurements (Height, Weight → BMI) are the single biggest optional improvement over the baseline, about +9 R² points on the test set.

### MLP / neural network

Feed-forward network (`64 → 32 → 16`) trained with TensorFlow on Volume, Gender, VCI Suprarenal.

| Metric | Value |
|--------|-------|
| R² | 0.80 |
| MAE | ~33g |

## Results

<p align="center">
  <img src=".github/figure_1_model_performance.png" alt="Model performance comparison" width="640">
</p>

Figures (model performance, feature importance, accuracy by quartile) are regenerated into `figures/` with:

```bash
python3 generate_article_figures.py
```

## Repository layout

```
livery-estimator/
├── liverWeightDataset.csv      # Source dataset (102 patients)
├── constants.py                # Training / export configuration
├── analyseAndExport.py         # Trains the Poly2 + Ridge variants, exports JSON params
├── exportMLPModel.py           # Trains the MLP, exports to TensorFlow.js format
├── generate_article_figures.py # Builds the publication figures
├── liverWeightAnalysis.ipynb   # Full exploratory analysis and model comparison
├── final_results.ipynb         # Final reported results
├── figures/                    # Generated figures (svg / pdf / png)
└── tfjs_model/                 # Exported artefacts (params JSON + TF.js model)
```

## Usage

```bash
pip install -r requirements.txt
```

Train and export the Poly2 + Ridge variants:

```bash
python3 analyseAndExport.py        # -> tfjs_model/poly2_ridge_params.json
```

Train and export the MLP:

```bash
python3 exportMLPModel.py          # -> tfjs_model/tfjs/ + tfjs_model/scaler_params.json
```

Copy the exports into the frontend:

```bash
cp tfjs_model/poly2_ridge_params.json ../livery-one/public/models/
cp tfjs_model/tfjs/* ../livery-one/public/models/
cp tfjs_model/scaler_params.json ../livery-one/public/models/
```

## Key findings

- Volume is the dominant predictor (Pearson r ≈ 0.89 with liver weight).
- BMI, derived from Height + Weight, gives the strongest optional boost (about +9 R² points).
- VCI measurements help most when body measurements are unavailable.
- Poly2 + Ridge consistently beats plain linear regression across every feature set.
- Test R² runs above CV R² for all models, expected with only ~20 test samples; the CV scores are the more reliable estimate.

## Tech stack

- Python 3.12
- pandas, numpy — data manipulation
- scikit-learn — linear/ridge regression, polynomial features, cross-validation
- TensorFlow + `tensorflowjs_converter` — neural network training and export
- matplotlib, seaborn — visualization

## Related repositories

- **[livery-one](https://github.com/kdraslan/livery.one)** — the web app that serves these models.
- **[livery-article](https://github.com/kdraslan/livery.article)** — the research paper behind the method.

## Authors

Kadir Aslan, supervised by Prof. Dr. R. Sarper Ökten.
