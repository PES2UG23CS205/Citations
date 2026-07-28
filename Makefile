.PHONY: setup test run-api run-ui eval clean

setup:
	python -m pip install --upgrade pip
	pip install -r requirements.txt

test:
	python -m pytest tests/ -v

run-api:
	uvicorn src.api.app:app --reload --port 8000

run-ui:
	streamlit run src/ui/app.py

eval:
	python evaluation/run_eval.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
