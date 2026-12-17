# Application code

Assignment implementation belongs under this directory. The project uses
Python; A5 specifies a FastAPI endpoint. Keep A3 limited to research and
decisions—do not add model code or train models during A3.

Choose the Python package layout, dependencies, and real test commands when the
accepted A4 implementation plan needs them. Do not add placeholder code,
dependency configuration, provider settings, or example secrets.

## A4 commands

```sh
python -m pip install -r app/requirements.txt
python app/pipeline.py
python app/experiments.py --config app/configs/00_dummy.json
python app/experiments.py --config app/configs/01_logistic_baseline.json
python app/experiments.py --config app/configs/02_logistic_tuned.json
python app/experiments.py --config app/configs/03_random_forest_baseline.json
python app/experiments.py --config app/configs/04_random_forest_tuned.json
python app/experiments.py --config app/configs/05_random_forest_300_trees.json
python app/experiments.py --holdout-config 02_logistic_tuned
python -m pytest -q app/test_a4.py
```

## A5 data import

```sh
python app/import_data.py
python -m pytest -q app/test_a4.py
```

- The import writes `app/output/serving_pluto.csv` and
  `app/output/pluto_rejects.csv`.
- Reruns replace both outputs rather than appending; clean BBLs are unique.

## A5 inference

```sh
python -m pytest -q app/test_a4.py
```

- `app/inference.py` loads only `app/output/serving_pluto.csv`.
- It reuses `app/features.py` for lookup and A4 feature construction.
- It loads the saved A4 model and metadata for prediction.

## A5 FastAPI

```sh
python -m pip install -r app/requirements.txt
# Download pluto_24v2.csv using the source link in the project brief first.
python app/import_data.py
python app/main.py
uvicorn app.main:app --host 127.0.0.1 --port 8000
python -m pytest -q app/test_a4.py
```

- `python app/main.py` starts the local server and opens interactive docs at
  `http://127.0.0.1:8000/docs`.
- Alternatively, run Uvicorn with the module command shown above.
- `/predict` accepts `address` and `proposed_sale_date`.
- `409` is returned for ambiguous lots, `404` for no lot, and `422` for
  invalid requests.

## A5 tests

```sh
# Ensure pluto_24v2.csv is at the repository root and import it first.
python app/import_data.py
python -m pytest -q app/test_a5.py
```

- Tests cover saved-example feature parity, `/predict` acceptance and problem
  responses, rejected import records, and rerun idempotency.
