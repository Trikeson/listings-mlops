ДЗ1 по ML/DLOps

Предсказываем цену аренды за ночь в Лондоне. Данные читаем через boto3 из s3://mlops26-course-bucket/prepared/listings.csv. Используем координаты, район, тип жилья и параметры объявления. Делим данные по listing_id, чтобы все снимки одного объявления остались в одной выборке.

В 01_training.ipynb обучаем модель и считаем метрики. В 02_pipeline.ipynb собираем Pipeline, сохраняем model.pkl и проверяем прогноз после загрузки. В data.py, cols.py и model.py лежит код для загрузки данных, признаков и модели. За обучение отвечает train.py, за API — app.py. Контейнеры собираются по Dockerfile.train и Dockerfile.api, а запускаются через compose.yaml.

Для доступа к S3 скопируйте .env.example в .env. В AWS_ACCESS_KEY_ID укажите KEY_ID, а в AWS_SECRET_ACCESS_KEY — ACCESS_KEY из учебного secretkeys.py. Остальные настройки уже есть в шаблоне. Храните .env локально.

Из папки проекта выполните команду docker compose up --build. Сначала обучится модель, затем запустится API. После сообщения Application startup complete откройте http://localhost:8000/docs и отправьте POST /predict с содержимым request.json.

Для ноутбуков используйте Python 3.12. Установите зависимости командой python -m pip install -r requirements-notebook.txt и запустите JupyterLab командой python -m jupyterlab. Выполните ячейки каждого ноутбука сверху вниз.

ДЗ2 по ML/DLOps

В 03_mlflow.ipynb проводим два эксперимента с разными параметрами модели. Сохраняем гиперпараметры, метрики MAE, RMSE и R² и обученный Pipeline в MLflow. Сравниваем результаты в ноутбуке.

Для MLflow и Streamlit установите зависимости командой python -m pip install -r requirements-dz2.txt. MLflow работает локально при выполнении ноутбука.

Тесты находятся в папке tests. Установите зависимости командой python -m pip install -r requirements-test.txt и выполните pytest. В GitHub Actions тесты запускаются при push и pull request.

Для сравнения прогнозов выполните streamlit run streamlit_app.py. Загрузите два CSV с предсказаниями или используйте примеры из папки examples. В приложении выводятся статистики, распределения и квантили прогнозов для базовой и новой выборок.
