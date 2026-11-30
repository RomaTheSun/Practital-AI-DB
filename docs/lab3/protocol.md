# Крок 04 · Протокол порівняння

- Набір — `data/lab3/queries.jsonl`, 25 запитів у `test), з них три
  `absent`. Очікуваний SHA-256 за перевіреним генератором
  `bfb733f92ec4552a382b3e6e7415a767ad772f7436840e4b38cb9e8b725ca748`.
  Вісім рядків `dev` використовуються для добору та прикладів.
- Правильність визначає `bench.score.answer_correct`: еталонна фраза
  після нормалізації входить у перший рядок. Для `absent` потрібен
  статус `refused`. Еталон поточного запиту оцінюється після генерації.
- Ядро — `prompts/lab3-core-v1.md`, SHA-256
  `9d671819c6ce459b31daead5150033822327fe0ceed30fcc0d3b2d5a5d6f89d3`.
- Базова модель — `bonsai-2:4b` (локальний ідентифікатор `93edd652c932`).
  Нативний Ollama `/api/chat`, temperature 0, seed 7, `think=false`,
  `num_ctx=4096`, до 512 токенів виходу. Історія — 0 ходів.
- Частки звітуються з 95% інтервалами Вілсона. Переходи між лініями
  обчислюються на спільних успішних `id`, окремо для всіх запитів та `absent`.

У `prompting` модель отримує ядро й вісім прикладів із `dev`, зазначених
за `id` в надбудові. У `rag` вона отримує ядро та знайдені фрагменти.
Режим вибирається за результатом кроку 02 і використовує зафіксовані числа
з `src/bench/retrieval_config.py`. У майбутній лінії `lora` той самий
базовий генератор має бути доповнений адаптером із зазначеним SHA-256.
Оцінка `lora` запланована без пошуку. У разі виміряної відмови причина
буде в `adapt.md`.

Повний обсяг — по 25 запитів на кожну запущену лінію. Медіани затримки
беруться з контрольних логів. Орієнтир машинного часу для кожної лінії —
медіана на запит × 25 після завантаження моделі.

## Контрольні прогони

Після встановлення корпусу та вибору пошуку на [кроці 02](retrieval.md)
користувач запускає команди з кореня репозиторію. Якщо крок 02 обрав RRF,
встановіть `LAB3_RETRIEVAL=rrf` до обох RAG-прогонів.

```sh
export LOCAL_MODEL=bonsai-2:4b LOCAL_BASE_URL=http://127.0.0.1:11434/v1 UV_CACHE_DIR=/tmp/uv-cache-practical-ai
uv run --offline --locked python -m bench.answer --core prompts/lab3-core-v1.md --line prompting --overlay prompts/lab3-line-prompting.md --split test --out results/lab3/04-prompting.jsonl --limit 3 --resume
uv run --offline --locked python -m bench.answer --core prompts/lab3-core-v1.md --line prompting --overlay prompts/lab3-line-prompting.md --split test --out results/lab3/04-prompting.jsonl --resume
uv run --offline --locked python -m bench.answer --core prompts/lab3-core-v1.md --line rag --overlay prompts/lab3-line-rag.md --retrieval "${LAB3_RETRIEVAL:-lex}" --split test --out results/lab3/04-rag.jsonl --limit 3 --resume
uv run --offline --locked python -m bench.answer --core prompts/lab3-core-v1.md --line rag --overlay prompts/lab3-line-rag.md --retrieval "${LAB3_RETRIEVAL:-lex}" --split test --out results/lab3/04-rag.jsonl --resume
uv run --offline --locked python scripts/report.py lines lines_flips
```

Бігун дописує `04-prompting.jsonl` та `04-rag.jsonl` у `results/lab3/`.
Звіт читає ці файли та звіряє хеші й умови перед порівнянням.
