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
