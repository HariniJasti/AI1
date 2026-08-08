.PHONY: demo test repro clean corpus

demo:            ## run the full demonstration (the graded command)
	python run_demo.py

test:            ## unit + integration tests (run `make demo` first)
	python -m pytest tests -q

repro:           ## run the demo twice and diff the results
	python scripts/verify_reproducibility.py

corpus:          ## refresh the vendored corpus from its public sources
	python scripts/fetch_corpus.py

clean:
	rm -rf submission_artifacts work .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
