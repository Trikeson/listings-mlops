import pickle

import numpy as np

from model import save_pipe


def test_transform_and_predict(pipe, x):
    x.loc[x.index[0], "bedrooms"] = np.nan
    x.loc[x.index[1], "room_type"] = "Новая категория"
    x.loc[x.index[2], "room_type"] = np.nan

    res = pipe.named_steps["prep"].transform(x)
    pred = pipe.predict(x)

    assert res.shape[0] == len(x)
    assert res.shape[1] > x.shape[1]
    assert np.isfinite(res).all()
    assert pred.shape == (len(x),)
    assert np.isfinite(pred).all()


def test_save_and_load(pipe, x, tmp_path):
    path = tmp_path / "model.pkl"
    pred = pipe.predict(x)
    save_pipe(pipe, path)

    with path.open("rb") as f:
        p2 = pickle.load(f)

    np.testing.assert_allclose(pred, p2.predict(x))
