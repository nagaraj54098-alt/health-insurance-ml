
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load data
path = "C:/Users/Ayyanar.R/OneDrive/Desktop/health_project/clean_data/project_clean_data.xlsx"

project_data = pd.read_excel(path)

# Check invalid values
for col in ['age', 'bmi', 'children']:
    project_data.loc[project_data[col] < 0, col] = np.nan

# Features and target
X = project_data[
    ['age', 'sex', 'bmi', 'children', 'smoker', 'region']
]

y = project_data['charges']

# Separate numerical and categorical columns
num_cols = ['age', 'bmi', 'children']
cat_cols = ['sex', 'smoker', 'region']

# Preprocessing
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median'))
])

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols)
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    ),
    'Gradient Boosting': GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        random_state=42
    )
}

results = []

best_model = None
best_mae = float('inf')

for name, algorithm in models.items():

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    results.append({
        'Model': name,
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2': r2
    })

    if mae < best_mae:
        best_mae = mae
        best_model = pipeline

# Model comparison
results_df = pd.DataFrame(results)
print(results_df.round(2))

# Save best model
joblib.dump(best_model, 'insurance_model.pkl')

print("Best model saved successfully!")
