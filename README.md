# Intraoperation Weight Prediction Model

A machine learning model for predicting intraoperation weight based on preoperation volume and patient gender.

## Overview

This project develops a linear regression model to predict the weight of tissue removed during surgery based on:
- **Preoperation Volume (CC)**: Volume measured before surgery
- **Gender**: Patient's biological sex (0 = Female, 1 = Male)

## Dataset

- **Total Observations**: 102 patients
- **Features**: Preoperation Volume, Gender
- **Target Variable**: Intraoperation Weight (GR)
- **Gender Distribution**: 47 Female (46.1%), 55 Male (53.9%)

## Final Prediction Formula

```
Intraoperation Weight (GR) = 163.014 + 0.657807 × Volume (CC) - 4.584 × Gender
```

Where:
- **Volume (CC)**: Preoperation volume in cubic centimeters
- **Gender**: 0 for Female, 1 for Male

## Model Performance

| Metric | Training Set | Testing Set |
|--------|-------------|-------------|
| R² Score | 0.8088 | 0.7500 |
| RMSE (GR) | 32.883 | 41.189 |
| MAE (GR) | 25.991 | 32.146 |

The model explains **75%** of the variance in intraoperation weight on unseen data, with an average prediction error of **32.1 grams**.

## Repository Contents

- `data.csv` - Clean dataset (102 observations)
- `intraoperation_prediction.ipynb` - Complete analysis and model development
- `intraoperation_model.pkl` - Trained model (serialized)
- `requirements.txt` - Python dependencies

## Usage

### Training and Analysis

Open and run the Jupyter Notebook:

```bash
jupyter notebook intraoperation_prediction.ipynb
```

### Making Predictions

Load the trained model and make predictions:

```python
import pickle
import numpy as np

# Load the model
with open('intraoperation_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Make a prediction
# Example: 800 CC volume, Female patient
preoperation_volume = 800
gender = 0  # 0 = Female, 1 = Male

prediction = model.predict([[preoperation_volume, gender]])
print(f"Predicted Intraoperation Weight: {prediction[0]:.2f} GR")
```

## Installation

Install required dependencies:

```bash
pip install -r requirements.txt
```

## Methodology

1. **Data Cleaning**: Removed empty columns, formatted names, imputed missing gender values
2. **Exploratory Analysis**: Statistical summaries, distributions, correlations
3. **Model Training**: Linear regression with 80/20 train-test split
4. **Validation**: Performance evaluation on independent test set
5. **Model Comparison**: Linear, Polynomial, and Ridge regression models tested

## Key Findings

- Strong positive correlation (r = 0.897) between preoperation volume and intraoperation weight
- Gender has minimal effect on the outcome (coefficient = -4.584)
- Model performance is consistent across training and testing sets
- Average prediction error: 32.1 grams (approximately 4.3% of mean intraoperation weight)

## Clinical Applications

- Surgical planning and preparation
- Resource allocation optimization
- Evidence-based patient counseling
- Risk stratification support

## Technical Stack

- Python 3.12
- pandas, numpy: Data manipulation
- scikit-learn: Machine learning
- matplotlib, seaborn: Visualization
- jupyter: Interactive analysis

## License

This project is for research and educational purposes.

## Author

Kadir Aslan
