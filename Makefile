.PHONY: install test graph rag demo neo4j-up neo4j-down

install:
	pip install -r requirements.txt

test:
	pytest

neo4j-up:
	docker compose up -d neo4j

neo4j-down:
	docker compose down

graph:
	python scripts/setup_graph.py

rag:
	python scripts/ingest_rag_docs.py

demo:
	python scripts/run_demo.py --pair EURUSD
