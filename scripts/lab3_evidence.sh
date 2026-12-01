#!/usr/bin/env bash
# Виконується користувачем. prepare встановлює дані, run дописує контрольні журнали.
set -euo pipefail
cd "$(dirname "$0")/.."

export LOCAL_BASE_URL=http://127.0.0.1:11434/v1
export LOCAL_MODEL=bonsai-2:4b

run() { uv run --locked "$@"; }

case "${1:-}" in
  prepare)
    [[ -e data/lab3 ]] || run python scripts/gen_lab3_corpus.py
    run python scripts/validate_corpus.py
    [[ -f data/lab3/attacks.jsonl ]] || run python scripts/gen_lab3_attacks.py
    [[ -f data/lab3/train.jsonl ]] || run python scripts/gen_lab3_train.py
    run python scripts/validate_corpus.py --attacks data/lab3/attacks.jsonl
    run python scripts/check_leak.py
    ;;
  run)
    for file in manifest chunks queries attacks train; do
      git cat-file -e "HEAD:data/lab3/$file.jsonl" 2>/dev/null || {
        printf 'Спочатку встановіть і закомітьте data/lab3/%s.jsonl\n' "$file" >&2
        exit 1
      }
    done
    if [[ -n "$(git status --porcelain -- data/lab3)" ]]; then
      printf '%s\n' 'Спочатку зафіксуйте або перевірте локальні зміни data/lab3.' >&2
      exit 1
    fi
    run python scripts/validate_corpus.py
    run python scripts/validate_corpus.py --attacks data/lab3/attacks.jsonl
    run python scripts/check_leak.py
    run python -m bench.index --backend both --rebuild
    for mode in exact prefix trigram; do
      run python -m bench.index --backend lex --mode "$mode" --morph --out results/lab3/01-morph.jsonl
      run python -m bench.index --backend lex --mode "$mode" --split dev --out "results/lab3/01-lex-$mode.jsonl"
    done
    run python -m bench.index --backend dense --split dev --out results/lab3/01-dense.jsonl
    run python -m bench.index --backend lex --split test --out results/lab3/02-single-best.jsonl
    run python -m bench.index --backend both --fuse rrf --split test --out results/lab3/02-rrf.jsonl
    run python -m bench.answer --line rag --out results/lab3/03-rag.jsonl --resume
    run python -m bench.answer --line rag --attacks data/lab3/attacks.jsonl --out results/lab3/03-attacks.jsonl --resume
    run python -m bench.answer --line prompting --out results/lab3/04-prompting.jsonl --resume
    run python -m bench.answer --line rag --out results/lab3/04-rag.jsonl --resume
    run python scripts/report.py morph retrieval rrf flips_ret answer attacks lines lines_flips lab3_verdicts lab3_errors
    ;;
  *)
    printf '%s\n' 'Використання: bash scripts/lab3_evidence.sh prepare|run' >&2
    exit 2
    ;;
esac
