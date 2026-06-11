.PHONY: install train train-fast train-tune test lint api app docker-build docker-run mlflow-ui help

# ---------------------------------------------------------------------------
# Default target
# ---------------------------------------------------------------------------
help:
	@echo ""
	@echo "SuperKart Revenue Forecasting - available commands:"
	@echo ""
	@echo "  make install       Install all Python dependencies"
	@echo "  make train         Rebuild the committed Optuna-tuned model artifacts"
	@echo "  make train-fast    Train models with default XGBoost params"
	@echo "  make train-tune    Alias for make train"
	@echo "  make test          Run the pytest test suite"
	@echo "  make lint          Run ruff linter on src/, tests/, app/"
	@echo "  make api           Start the FastAPI server at http://localhost:8000"
	@echo "  make app           Start the Streamlit UI at http://localhost:8501"
	@echo "  make docker-build  Build the Docker image (requires make train first)"
	@echo "  make docker-run    Run the Docker container"
	@echo "  make mlflow-ui     Open the MLflow experiment tracking UI"
	@echo ""

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
install:
	pip install -r requirements.txt

# ---------------------------------------------------------------------------
# Training
# NOTE: Place data/raw/SuperKart.csv before running.
# ---------------------------------------------------------------------------
train:
	python -m src.train --data data/raw/SuperKart.csv --out models/ --tune

train-fast:
	python -m src.train --data data/raw/SuperKart.csv --out models/

train-tune:
	$(MAKE) train

# ---------------------------------------------------------------------------
# Quality
# ---------------------------------------------------------------------------
test:
	python -m pytest tests/ -v --tb=short

lint:
	ruff check .

# ---------------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------------
api:
	uvicorn src.api:app --reload --host 0.0.0.0 --port 8000

app:
	streamlit run app/streamlit_app.py

# ---------------------------------------------------------------------------
# Docker
# IMPORTANT: Run `make train` before `make docker-build`.
# The Dockerfile copies models/ - model files must exist first.
# ---------------------------------------------------------------------------
docker-build:
	docker build -t superkart-streamlit .

docker-run:
	docker run -p 8501:8501 --rm superkart-streamlit

# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
mlflow-ui:
	mlflow ui --host 0.0.0.0 --port 5000
