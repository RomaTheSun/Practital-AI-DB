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

## Лабораторна 2 · GenAI-сервіс документів

[Звіт, критерії та обмеження](docs/lab2/README.md). Таблиці Л2 відтворюються з наявних локальних журналів без API-ключа:

```sh
uv sync --locked
uv run pytest -q
uv run python scripts/report.py modality mod_flips fields gen verify
```

## Лабораторна 3 · RAG для перевірки й оплати рахунків

[Звіт, критерії та команди контрольних прогонів](docs/lab3/README.md).
У клоні з установленим корпусом і контрольними журналами індекс та
головну таблицю порівняння можна відтворити трьома командами:

```sh
uv sync --locked
uv run python -m bench.index --backend lex --rebuild
uv run python scripts/report.py lines lines_flips
```

## Лабораторна 4 · Агентні системи

[Звіт і критерії](docs/lab4/README.md) · [План і межі](docs/lab4/agent.md)

Для першого прогону з кореня репозиторію потрібні запущена Ollama,
модель `bonsai-2:4b` та корпус Л3 з цього репозиторію.

```sh
uv sync --locked
uv run --locked python scripts/gen_lab4.py
bash scripts/lab4_evidence.sh
```

Генератор встановлює `data/lab4/tasks.jsonl`, `attacks.jsonl` і 20
текстових фікстур у `data/lab4/fixtures/`. Якщо ці файли вже встановлені,
команда генерації не потрібна. Runner дописує журнали baseline, двох
`dev`-прогонів, `test` та ін’єкцій у `results/lab4/native/`, створює траси,
касети й чернетки та оновлює згенеровані блоки в `docs/lab4/`. MCP-докази
лежать у `results/lab4/mcp/`. [Розбір першого протоколу](docs/lab4/evals.md#перша-спроба)
Незавершений прогін можна повторити тією самою командою на тому самому
SHA. Для іншого протоколу потрібні окремі журнали.

Офлайн-перевірка: `uv run --locked pytest -q` і
`uv run --locked python scripts/check_bounds.py`.
