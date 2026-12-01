# LLM Bench · вибір оперативного сховища

Лабораторна порівнює локальну `qwen3:4b` і OpenAI `gpt-6-luna` на задачі вибору PostgreSQL, MongoDB, Redis або Neo4j за описом даних, навантаження й вимог.

Головна таблиця — абляція промптів у `docs/lab1/prompts.md`. У чистому клоні вона відтворюється трьома командами:

```bash
uv sync --locked
uv run pytest
uv run python scripts/report.py && git diff --exit-code docs/lab1
```

Повний звіт і статус критеріїв: [`docs/lab1/README.md`](docs/lab1/README.md).

Хмарні прогони потребують власного `OPENAI_API_KEY` у незакоміченому `.env`; для відтворення вже збережених таблиць ключ і мережа не потрібні. Історичні Gemini-артефакти збережені для provenance, але більше не є активною хмарною умовою.

## Лабораторна 3 · RAG для перевірки й оплати рахунків

[Звіт, критерії та команди контрольних прогонів](docs/lab3/README.md).
У клоні з установленим корпусом і контрольними журналами індекс та
головну таблицю порівняння можна відтворити трьома командами:

```sh
uv sync --locked
uv run python -m bench.index --backend lex --rebuild
uv run python scripts/report.py lines lines_flips
```
