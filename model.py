import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from cols import cat, num


def make_prep():
    cat_prep = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="не указано")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", cat_prep, cat),
    ])


def make_reg():
    reg = HistGradientBoostingRegressor(max_iter=180, learning_rate=0.08, random_state=42)
    return TransformedTargetRegressor(regressor=reg, func=np.log1p, inverse_func=np.expm1)


def show_scores(y, pred):
    print(f"MAE = {mean_absolute_error(y, pred):.2f}")
    print(f"RMSE = {root_mean_squared_error(y, pred):.2f}")
    print(f"R² = {r2_score(y, pred):.3f}")
