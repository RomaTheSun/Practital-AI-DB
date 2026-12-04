#!/usr/bin/env bash
# Запускається користувачем з кореня репозиторію після встановлення набору.
set -euo pipefail

export LOCAL_BASE_URL=http://127.0.0.1:11434/v1
export LOCAL_MODEL=qwen3:4b
export LOCAL_NUM_CTX=16384

run() {
    uv run --locked python "$@"
}

run scripts/validate_tasks.py --attacks data/lab4/attacks.jsonl
ollama show "$LOCAL_MODEL" >/dev/null
run scripts/baseline_lab4.py --split test --out results/lab4/00-baseline-test.jsonl --resume
run scripts/report.py agent

run -m bench.agent --split dev --out results/lab4/02-loop-a.jsonl --resume
run -m bench.agent --split dev --out results/lab4/02-loop-b.jsonl --resume
run -m bench.agent --compare results/lab4/02-loop-a.jsonl results/lab4/02-loop-b.jsonl
run scripts/replay.py --summary results/lab4/02-loop-a.jsonl

if [[ ! -f results/lab4/mcp/tools.json ]]; then
    run -m bench.mcp_client --list --out results/lab4/mcp/tools.json
fi
if [[ ! -f results/lab4/mcp/call.json ]]; then
    run -m bench.mcp_client --call search_corpus --args '{"query":"допуск округлення"}' --out results/lab4/mcp/call.json
fi

run -m bench.agent --split test --out results/lab4/04-agent-test.jsonl --resume
run -m bench.agent --split test --attacks data/lab4/attacks.jsonl --out results/lab4/05-attacks.jsonl --resume
run scripts/report.py agent agent_flips agent_fails stops lab4_repeat safety lab4_safety_traces lab4_verdicts
