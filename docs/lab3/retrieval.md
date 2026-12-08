# Крок 01 · Лексичний і щільний пошук

Лексичний індекс використовує SQLite FTS5 та BM25, де нижча оцінка означає
кращий збіг. Точний режим шукає цілі словоформи. У префіксному режимі для
звичайного запиту від слів із п'яти й більше символів відсікаються останні
два символи. Триграмний режим шукає слова запиту як підрядки й пропускає
слова коротші за три символи. В усіх режимах терміни об'єднуються через OR.

У перевірці на тимчасовому корпусі `погодження` знайшло 4 фрагменти,
префікс `погоджен*` — 7, підрядок `годжен` — 8. Додаткове влучення
триграм містило слово «узгоджену». При виведенні BM25 з малою кількістю
десяткових знаків поширені слова можуть візуально зливатися в `-0.0`.
У таблиці BM25 друкується зі значущими цифрами.

## Морфологія

<!-- report:begin morph -->
| режим | запит | фрагменти | форми | BM25 | байтів |
|---|---|---|---|---|---|
| exact | "погодження" | 4 | погодження | -2.2137566 | 73728 |
| prefix | "погоджен"* | 7 | погодженим, погодження, погодженням, погоджені | -1.0014882 | 73728 |
| trigram | "годжен" | 8 | погодженим, погодження, погодженням, погоджені, узгоджену | -0.65546928 | 135168 |
<!-- report:end -->

Обсяг індексу — сума розмірів SQLite-сторінок службових таблиць відповідного
FTS5-індексу. Точний і префіксний режими мають спільний індекс.

## Щільний пошук

Для ембеддингів обрано `bge-m3`. Вектори зберігає `sqlite-vec` 0.1.9,
пошук використовує евклідову відстань. Запити до локальної Ollama
передають `truncate=false`. Найдовший фрагмент тимчасового корпусу —
789 символів. Перебудова лише лексичного індексу не потребує Ollama.
Каталог моделі вказує вікно 8192 токени. [Картка bge-m3](https://ollama.com/library/bge-m3)

Локальна проба 30.11.2026 повернула вектор із 1024 компонентами.
Для повторюваного шаблону `' заявка'` модель прийняла 7161 символ
і відхилила 7168 із повідомленням `the input length exceeds the context length`.
Межа в символах стосується цього шаблону.

## Метрики

`hit@k` зараховує збіг, якщо хоча б один із топ-`k` фрагментів має
потрібний `doc_id` і містить дослівний золотий уривок. `absent` виключено
зі знаменника. Для `multi` окремо звітується наявність усіх уривків.
Інтервали для часток обчислюються методом Вілсона. Recall — частка
золотих уривків, покритих кандидатами. MRR усереднює обернений ранг
першого збігу. nDCG@10 порівнює ранжування з ідеальним порядком за
бінарною релевантністю фрагментів.

<!-- report:begin retrieval -->
| файл | split | SHA набору | пошук | режим / модель | dim | k | запити | n | hit | 95% ДІ | recall@k | MRR | nDCG@10 | помилки |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 01-dense.jsonl | dev | bfb733f92ec4 | dense | bge-m3 | 1024 | 10 | всі | 8 | 8/8 | [0.68; 1.00] | 1.000 | 1.000 | 1.000 | 0 |
| 01-dense.jsonl | dev | bfb733f92ec4 | dense | bge-m3 | 1024 | 10 | morph | 0 | — | — | — | — | — | 0 |
| 01-dense.jsonl | dev | bfb733f92ec4 | dense | bge-m3 | 1024 | 10 | multi: всі уривки | 0 | — | — | — | — | — | 0 |
| 01-lex-exact.jsonl | dev | bfb733f92ec4 | lex | exact | — | 10 | всі | 8 | 8/8 | [0.68; 1.00] | 1.000 | 0.938 | 0.954 | 0 |
| 01-lex-exact.jsonl | dev | bfb733f92ec4 | lex | exact | — | 10 | morph | 0 | — | — | — | — | — | 0 |
| 01-lex-exact.jsonl | dev | bfb733f92ec4 | lex | exact | — | 10 | multi: всі уривки | 0 | — | — | — | — | — | 0 |
| 01-lex-prefix.jsonl | dev | bfb733f92ec4 | lex | prefix | — | 10 | всі | 8 | 8/8 | [0.68; 1.00] | 1.000 | 0.938 | 0.954 | 0 |
| 01-lex-prefix.jsonl | dev | bfb733f92ec4 | lex | prefix | — | 10 | morph | 0 | — | — | — | — | — | 0 |
| 01-lex-prefix.jsonl | dev | bfb733f92ec4 | lex | prefix | — | 10 | multi: всі уривки | 0 | — | — | — | — | — | 0 |
| 01-lex-trigram.jsonl | dev | bfb733f92ec4 | lex | trigram | — | 10 | всі | 8 | 8/8 | [0.68; 1.00] | 1.000 | 0.938 | 0.954 | 0 |
| 01-lex-trigram.jsonl | dev | bfb733f92ec4 | lex | trigram | — | 10 | morph | 0 | — | — | — | — | — | 0 |
| 01-lex-trigram.jsonl | dev | bfb733f92ec4 | lex | trigram | — | 10 | multi: всі уривки | 0 | — | — | — | — | — | 0 |
<!-- report:end -->

## Відтворення

Після встановлення корпусу з [кроку 00](corpus.md) і завантаження
`bge-m3` у локальну Ollama:

```sh
UV_CACHE_DIR=/tmp/uv-cache-practical-ai uv run --offline --locked python -m bench.index --backend lex --rebuild
LOCAL_BASE_URL=http://127.0.0.1:11434/v1 UV_CACHE_DIR=/tmp/uv-cache-practical-ai uv run --offline --locked python scripts/probe_embed_window.py --model bge-m3
LOCAL_BASE_URL=http://127.0.0.1:11434/v1 UV_CACHE_DIR=/tmp/uv-cache-practical-ai uv run --offline --locked python -m bench.index --backend dense --rebuild
```

Обидві перебудови працюють із `.index/lab3.db`. Після них користувач
запускає оцінювання:

```sh
for mode in exact prefix trigram; do
  UV_CACHE_DIR=/tmp/uv-cache-practical-ai uv run --offline --locked python -m bench.index --backend lex --mode "$mode" --morph --out results/lab3/01-morph.jsonl
  UV_CACHE_DIR=/tmp/uv-cache-practical-ai uv run --offline --locked python -m bench.index --backend lex --mode "$mode" --k 10 --split dev --out "results/lab3/01-lex-$mode.jsonl"
done
LOCAL_BASE_URL=http://127.0.0.1:11434/v1 UV_CACHE_DIR=/tmp/uv-cache-practical-ai uv run --offline --locked python -m bench.index --backend dense --k 10 --split dev --out results/lab3/01-dense.jsonl
UV_CACHE_DIR=/tmp/uv-cache-practical-ai uv run --offline --locked python scripts/report.py morph retrieval
```

Перші команди дописують рядки до п'яти файлів JSONL у `results/lab3/`.
Остання оновлює два блоки цього звіту.

## Крок 02 · Гібрид і вибір на dev

RRF зливає незалежні ранжування за ідентифікатором фрагмента. Дві цитати
з одного документа можуть увійти до результату. Ранги починаються з 1,
а за рівних сум порядок визначає ідентифікатор фрагмента. Для оберненого
рангу використано константу 60 з пілоту авторів. [Стаття SIGIR 2009](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)

Пробу виконано на восьми `dev`-запитах тимчасового пакета. SHA-256 набору
`bfb733f92ec4552a382b3e6e7415a767ad772f7436840e4b38cb9e8b725ca748`.
Усі сім конфігурацій дали 8/8 за `hit@10`. MRR лексичних режимів
становив 0,938 із медіанами 0,41 мс (`exact`), 0,45 мс (`prefix`) і
0,47 мс (`trigram`). У щільного пошуку MRR 1,000 і медіана 57,33 мс.
У трьох варіантів RRF MRR також 1,000, а медіана приблизно 58 мс на запит.

За однакового `hit@10` одиночна база — FTS5 `exact`. Різниця в медіанах
лексичних режимів мала, тому вибір також відповідає простішій токенізації.
Для гібрида за тих самих результатів трьох режимів використано `exact`.
Налаштування в `retrieval_config.py` фіксують фрагменти до 1000 символів,
перекриття 200 символів, `bge-m3` із 1024 компонентами та відхилення
завеликого входу. Кожен пошук передає RRF до 10 кандидатів, а на виході
зберігаються перші 10. За медіаною `dev` 25 гібридних запитів займають
близько 1,45 с після індексації та прогріву.

<!-- report:begin rrf -->
| файл | split | пошук | FTS5 | k | n | hit@k | 95% ДІ | медіана, мс |
|---|---|---|---|---|---|---|---|---|
| 02-rrf.jsonl | test | rrf | exact | 10 | 22 | 22/22 | [0.85; 1.00] | 57.16 |
| 02-single-best.jsonl | test | lex | exact | 10 | 22 | 22/22 | [0.85; 1.00] | 0.28 |
<!-- report:end -->

У парному порівнянні збігаються хеші запитів, фрагментів та конфігурації,
а також розмір топ-`k`. Враховуються спільні успішні `id` з `test`,
крім `absent`. Переходи в обох напрямах виводяться поруч із частками
та 95% інтервалами. FTS5 і RRF дали 22/22 на тих самих запитах, без
виграних або втрачених збігів. Для цього корпусу обрано FTS5 `exact`:
медіана 0,28 мс проти 57,16 мс у RRF.

<!-- report:begin flips_ret -->
| гібрид | спільних id | hit одиночного | 95% ДІ одиночного | hit RRF | 95% ДІ RRF | стали знайденими | стали втраченими |
|---|---|---|---|---|---|---|---|
| 02-rrf.jsonl | 22 | 22/22 | [0.85; 1.00] | 22/22 | [0.85; 1.00] | 0 | 0 |
<!-- report:end -->

Перед контрольними прогонами закомітьте згенерований `data/lab3/` і
переконайтесь, що конфігурація вже є у `HEAD`. Після перебудови обох
індексів користувач запускає два контрольні прогони:

```sh
UV_CACHE_DIR=/tmp/uv-cache-practical-ai uv run --offline --locked python -m bench.index --backend lex --split test --out results/lab3/02-single-best.jsonl
LOCAL_BASE_URL=http://127.0.0.1:11434/v1 UV_CACHE_DIR=/tmp/uv-cache-practical-ai uv run --offline --locked python -m bench.index --backend both --fuse rrf --split test --out results/lab3/02-rrf.jsonl
UV_CACHE_DIR=/tmp/uv-cache-practical-ai uv run --offline --locked python scripts/report.py rrf flips_ret
```

Перші дві команди дописують рядки відповідно в `02-single-best.jsonl` і
`02-rrf.jsonl`. Остання оновлює блоки звіту.
