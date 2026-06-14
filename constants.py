"""Model training and export configuration constants."""

# Data splitting
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Cross-validation
CV_FOLDS = 5

# Polynomial features
POLY_DEGREE = 2

# Ridge regression
DEFAULT_ALPHA = 10
ALPHA_GRID = [0.1, 1, 10, 50, 100]

# Neural network (MLP)
MLP_LAYERS = [64, 32, 16]
MLP_EPOCHS = 500
MLP_BATCH_SIZE = 16
MLP_LEARNING_RATE = 0.001
MLP_PATIENCE = 50
MLP_LR_PATIENCE = 20
MLP_MIN_LR = 1e-6

# Small epsilon to avoid division by zero
EPS = 1e-6
