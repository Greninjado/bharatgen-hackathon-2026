.PHONY: help install test corpus eval demo clean

help:
	@echo "BharatGen Hackathon — Quick Commands"
	@echo "  make install    — Install dependencies"
	@echo "  make corpus     — Generate 35 synthetic invoices"
	@echo "  make test       — Run unit tests"
	@echo "  make eval       — Run full evaluation"
	@echo "  make demo       — Launch Streamlit demo UI"
	@echo "  make clean      — Remove generated files"

install:
	pip install -r requirements.txt

corpus:
	python scripts/generate_corpus.py

test:
	python -m unittest tests.test_eval -v

eval:
	python scripts/run_eval.py --track all

demo:
	streamlit run src/demo/app.py

clean:
	rm -f data/synthetic/invoice_*.png data/synthetic/invoice_*.json
	rm -f data/evaluation_report.txt data/evaluation_report.json
