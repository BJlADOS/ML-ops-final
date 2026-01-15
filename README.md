# MLOps-проект: Airflow + MLflow + MinIO + Flask API + Evidently

Проект поднимает локальный MLOps-стек в Docker: обучение и регистрация модели в MLflow, мониторинг дрейфа данных через Evidently, триггер автоматического переобучения в Airflow и A/B роутинг запросов к модели через API.

## Состав сервисов (Docker Compose)

Запуск поднимает следующие контейнеры:

- **`api`** - Flask API (Swagger доступен по `/api/docs`), умеет:
  - генерировать/портить (drift) текущий датасет Titanic;
  - делать A/B inference через MLflow Model Registry и логировать события инференса в MLflow.
- **`airflow-*`** - Apache Airflow (webserver, scheduler, worker, triggerer) на CeleryExecutor.
- **`postgres`** - база Airflow.
- **`redis`** - брокер/очередь для CeleryExecutor.
- **`mlflow-server`** - MLflow Tracking Server + Model Registry.
- **`mlflow-db`** - PostgreSQL для backend store MLflow.
- **`minio`** - S3-совместимое хранилище артефактов MLflow.
- **`create-bucket`** - одноразовый контейнер, создаёт bucket `mlflow-bucket` в MinIO.
- **`flower`** (опционально) - UI для Celery.

Проброс портов:
- Airflow: `http://localhost:8080`
- Swagger API: `http://localhost:5000/api/docs`
- MLflow UI: `http://localhost:5001`
- MinIO: `http://localhost:9000` (S3) и `http://localhost:9001` (console)

## Используемые библиотеки и компоненты

Python-библиотеки (ключевые):
- **Flask**, **flask-restx** - REST API и Swagger.
- **pandas**, **numpy** - обработка данных и генерация дрейфа.
- **pycaret** - обучение/сравнение моделей (classification) и интеграция логирования.
- **mlflow** - трекинг экспериментов, логирование артефактов/метрик, Model Registry, загрузка моделей в API.
- **evidently** - расчёт метрик дрейфа и HTML-отчёт.
- **apache\-airflow** - оркестрация пайплайнов (DAG-и).
- **requests** - A/B тестирование из retraining DAG через вызовы API.

Инфраструктура:
- **PostgreSQL** (2 экземпляра): для Airflow и для MLflow.
- **Redis**: брокер Celery.
- **MinIO**: S3\-артефакты MLflow.

## Что происходит в проекте (логика)

### 1\) API: симуляция дрейфа и отчёт
Файл `final-2/mlops-final/app/api.py`:
- При старте создаёт `dataset/` и файлы:
  - `dataset/titanic_reference.csv` (из `pycaret.datasets.get_data("titanic")`),
  - `dataset/titanic_current.csv` (копия reference при первом запуске).
- `POST /api/drift/simulate`:
  - берёт reference;
  - портит часть строк (или все) с параметрами `severity` и `sample_size` (сейчас дрейф идёт по колонке `Age`);
  - сохраняет `titanic_current.csv`.
- `POST /api/drift/report`:
  - строит Evidently DataDriftPreset между reference и current;
  - сохраняет HTML-отчёт в `reports/evidently_report.html`.

### 2\) Airflow: мониторинг дрейфа и триггер retrain
Файл `final-2/mlops-final/dags/data_drift_check.py`:
- DAG `data_drift_monitoring` запускается `@daily`.
- Читает reference и current CSV.
- Считает дрейф через Evidently DataDriftPreset.
- Достаёт метрики (в т.ч. PSI и K-S p-value), сравнивает с порогами:
  - `PSI_THRESHOLD = 0.2`
  - `KS_PVALUE_THRESHOLD = 0.05`
- Если дрейф превышает пороги - триггерит DAG `model_retraining`.

### 3\) Airflow: базовое обучение (reference) и регистрация в MLflow
Файл `final-2/mlops-final/dags/base_model_dag.py`:
- DAG `base_model_training` (ручной запуск).
- Обучает модель на `titanic_reference.csv` через PyCaret:
  - `setup(...)`,
  - `compare_models(...)` по метрике (по умолчанию Accuracy),
  - `finalize_model(...)`.
- Проверяет accuracy на train и применяет gate `MIN_TRAIN_ACCURACY`.
- Логирует модель в MLflow и регистрирует в Model Registry как `titanic_survival_model` (по умолчанию).
- Переводит версию в stage `Production` (по умолчанию).

### 4\) Airflow: переобучение на current и A/B\-\-решение
Файл `final-2/mlops-final/dags/model_retraining.py`:
- DAG `model_retraining` (триггерится мониторингом или вручную).
- Обучает модель на `titanic_current.csv`, регистрирует в MLflow и переводит в `Staging`.
- Затем делает A/B тест:
  - читает тестовый датасет `AB_TEST_CSV` (по умолчанию `dataset/test.csv` внутри Airflow контейнера);
  - отправляет N запросов в API `POST /api/ab/predict`;
  - сравнивает accuracy A (Production) vs B (Staging).
- Если B лучше A -- продвигает staging--версию в `Production`, иначе - демотирует в stage `None`.

### 5\) API: A/B роутинг и инференс через MLflow Registry
Файл `final-2/mlops-final/app/api.py`:
- `POST /api/ab/predict`:
  - выбирает вариант A или B,
  - A => stage `Production`, B => stage `Staging`,
  - загружает модель из MLflow registry (`models:/<name>/<stage>`),
  - делает `predict`,
  - логирует событие инференса в MLflow (features, prediction, latency, tags).
- `GET /api/ab/config` и `POST /api/ab/config` -- просмотр/установка процента трафика B (`TRAFFIC_B_PERCENT`).

## Быстрый старт (Docker)

1\) Перейти в папку проекта:
- `final-2/mlops-final/`

2\) Поднять стек:
- `docker compose up --build`

3\) Доступные UI/эндпоинты:
- Airflow: `http://localhost:8080` (логин/пароль по умолчанию: airflow/airflow)
- API Swagger: `http://localhost:5000/api/docs`
- MLflow: `http://localhost:5001`
- MinIO Console: `http://localhost:9001` (логин/пароль: `minio_user` / `minio_password`)

## Важные переменные окружения (по умолчанию из compose)
- `MLFLOW_TRACKING_URI = http://mlflow-server:5000`
- `MLFLOW_S3_ENDPOINT_URL = http://minio:9000`
- `AWS_ACCESS_KEY_ID = minio_user`
- `AWS_SECRET_ACCESS_KEY = minio_password`
- `AB_API_BASE_URL = http://api:5000`

## Данные и артефакты (тома/папки)
- `dataset/` - reference/current CSV (монтируется в Airflow и используется API).
- `logs/` - Логи работы DAG'ов.
- Docker volumes:
  - `postgres-db-volume` - Airflow Postgres,
  - `mlflow-db-volume` - MLflow Postgres,
  - `minio-data-volume` - хранилище MinIO.