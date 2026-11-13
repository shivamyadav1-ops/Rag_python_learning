PY := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: install data ingest eval-retrieval eval-agent mcp-smoke demo doctor test clean

install:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

data:            ## fetch public policy docs + generate labelled synthetic records
	$(PY) -m rsa.ingest.acquire

ingest:          ## build the chunk index (idempotent; re-run is a no-op)
	$(PY) -m rsa.ingest.pipeline

eval-retrieval:  ## compare retrieval approaches on the labelled query set
	$(PY) -m evals.run_retrieval_eval

doctor:          ## check the configured LLM endpoint
	$(PY) -m rsa.llm.doctor

eval-agent:      ## score agent behaviour incl. negative cases
	$(PY) -m evals.run_agent_eval

mcp-smoke:       ## prove the MCP server works standalone
	$(PY) scripts/mcp_smoke.py

demo:            ## run the three required demonstration scenarios
	$(PY) -m rsa.cli demo

test:
	.venv/bin/pytest -q

clean:
	rm -rf data/index traces/*.jsonl .pytest_cache
