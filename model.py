# ================================
# Calories Burn Prediction Pipeline
# ================================

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import pickle


def full_calorie_model_pipeline(calories_path, exercise_path, save_model=True):
    """
    Complete End-to-End ML Pipeline:
    - Data reading
    - Preprocessing
    - Model comparison
    - Cross-validation
    - Best model selection
    - Final training
    - Model saving
    """

    # ================================
    # 1. Data Reading & Merging
    # ================================
    c = pd.read_csv(calories_path)
    e = pd.read_csv(exercise_path)
    data = pd.merge(c, e, on="User_ID")

    # ================================
    # 2. Feature / Target Split
    # ================================
    X = data.drop(columns=["Calories", "User_ID"])
    y = data["Calories"]

    # ================================
    # 3. Train Test Split
    # ================================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # ================================
    # 4. Preprocessor
    # ================================
    preprocessor = ColumnTransformer(
        transformers=[
            ("ordinal", OrdinalEncoder(), ["Gender"]),
            ("num", StandardScaler(),
             ["Age", "Height", "Weight", "Duration",
              "Heart_Rate", "Body_Temp"])
        ],
        remainder="passthrough"
    )

    # ================================
    # 5. Model Comparison
    # ================================
    model_dict = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(),
        "XGBRegressor": XGBRegressor(verbosity=0)
    }

    results = []

    for name, model in model_dict.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)

        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_score = cross_val_score(
            pipeline, X, y, cv=kfold, scoring="r2"
        ).mean()

        results.append((name, r2, mae, cv_score))

    # ================================
    # 6. Best Model Selection
    # ================================
    best_model_name = max(results, key=lambda x: x[3])[0]
    best_model = model_dict[best_model_name]

    final_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", best_model)
    ])

    final_pipeline.fit(X, y)

    # ================================
    # 7. Save Model
    # ================================
    if save_model:
        with open("pipeline.pkl", "wb") as f:
            pickle.dump(final_pipeline, f)

    return {
        "model_comparison": results,
        "best_model": best_model_name
    }


def load_model():
    with open("pipeline.pkl", "rb") as f:
        return pickle.load(f)
