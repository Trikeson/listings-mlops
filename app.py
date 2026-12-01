import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from cols import cat, cols


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: int | None = Field(default=None, ge=0)
    beds: int | None = Field(default=None, ge=0)
    minimum_nights: int | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str | None = None
    property_type: str | None = None
    room_type: str | None = None


@asynccontextmanager
async def lifespan(app):
    path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    with path.open("rb") as f:
        app.state.pipe = pickle.load(f)
    yield


app = FastAPI(title="Прогноз цены аренды", lifespan=lifespan)


@app.post("/predict")
def predict(item: Listing, request: Request):
    row = {k: v if v is not None else np.nan for k, v in item.model_dump().items()}
    x = pd.DataFrame([row], columns=cols).astype({k: object for k in cat})
    price = request.app.state.pipe.predict(x)[0]
    return {"price": round(float(price), 2)}
