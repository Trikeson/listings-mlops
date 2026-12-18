import numpy as np
import pandas as pd
import pytest

from cols import cat, cols
from data import split_data
from model import make_pipe


@pytest.fixture
def df():
    rows = []
    for i in range(10):
        for day in ("2026-03-21", "2026-06-19"):
            rows.append({
                "listing_id": i + 1,
                "snapshot_date": day,
                "latitude": 51.4 + i * 0.01,
                "longitude": -0.2 + i * 0.01,
                "accommodates": i % 4 + 1,
                "bathrooms": 1.0,
                "bedrooms": float(i % 3 + 1),
                "beds": float(i % 3 + 1),
                "minimum_nights": 2.0,
                "neighbourhood_cleansed": "Westminster" if i % 2 else "Camden",
                "property_type": "Entire rental unit",
                "room_type": "Entire home/apt" if i % 2 else "Private room",
                "price": float(60 + i * 20),
            })
    data = pd.DataFrame(rows)
    data.loc[0, "bedrooms"] = np.nan
    data.loc[3, "room_type"] = np.nan
    return data


@pytest.fixture
def pipe(df):
    tr, _ = split_data(df)
    p = make_pipe()
    p.set_params(reg__regressor__max_iter=5, reg__regressor__min_samples_leaf=2)
    p.fit(tr[cols], tr["price"])
    return p


@pytest.fixture
def x(df):
    return df[cols].iloc[:4].copy().astype({c: object for c in cat})
