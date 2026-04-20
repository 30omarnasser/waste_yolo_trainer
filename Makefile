.PHONY: run mlflow install lint

## Install all dependencies
install:
	pip install -r requirements.txt

## Start the Streamlit app
run:
	streamlit run app.py

## Start the MLflow tracking server (run ONCE; both teammates point to this machine's IP)
mlflow:
	mlflow server \
	  --backend-store-uri sqlite:///mlflow.db \
	  --default-artifact-root ./mlruns \
	  --host 0.0.0.0 \
	  --port 5000

## Lint with ruff (optional)
lint:
	ruff check app/ config/
