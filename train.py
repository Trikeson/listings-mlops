import os

import numpy as np
from sklearn.metrics import mean_absolute_error

from cols import cols
from data import read_data, split_data
from model import make_pipe, save_pipe, show_scores


def main():
    df = read_data()
    tr, te = split_data(df)
    print(f"Прочитано строк из S3: {len(df)}")
    print(f"Обучение: {len(tr)} строк. Проверка: {len(te)} строк")

    x_tr, y_tr = tr[cols], tr["price"]
    x_te, y_te = te[cols], te["price"]
    pipe = make_pipe()
    pipe.fit(x_tr, y_tr)
    pred = pipe.predict(x_te)

    base = np.full(len(te), y_tr.median())
    print(f"MAE прогноза по медиане: {mean_absolute_error(y_te, base):.2f}")
    show_scores(y_te, pred)

    path = os.getenv("MODEL_PATH", "artifacts/model.pkl")
    save_pipe(pipe, path)
    print(f"Модель сохранена в {path}")


if __name__ == "__main__":
    main()
