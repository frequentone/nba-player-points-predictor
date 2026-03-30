.PHONY: install train tune backtest explain test api app docker-build

install:
	pip install -r requirements.txt
	pip install -e .

train:
	python -m nba_props.train

tune:
	python -m nba_props.tune

backtest:
	python -m nba_props.backtest

explain:
	python -m nba_props.explain

test:
	pytest -q

api:
	uvicorn api:app --reload

app:
	streamlit run app.py

docker-build:
	docker build -t nba-points-predictor .
