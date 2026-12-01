# Крок 05 · Донавчання: виміряна відмова

**Лінія `lora` на `test` не запускалася.** Проба з тими самими вагами,
що у `prompting` і `rag`, зупинилася до першого кроку оптимізації.
Токенізатор завантажився. Читач GGUF у Transformers відхилив тип тензора 42.

## Машина й базова модель

- MacBookPro17,1, Apple Silicon arm64. `nvidia-smi` повернула код 127:
  `zsh:1: command not found: nvidia-smi`.
- На початку проби `psutil.virtual_memory()` повернув 17 179 869 184 байти
  загальної пам'яті, 3 960 225 792 доступних і 274 481 152 вільних.
- Окреме середовище CPython 3.13.16 arm64. Запуск під Rosetta спочатку
  не знайшов колеса PyTorch для macOS x86_64. У нативному середовищі
  встановилися PyTorch 2.15.0, PEFT 0.22.0, Transformers 5.24.1 та GGUF 0.19.0.
  PyTorch підтвердив `MPS=True`, `CUDA=None`, `cuda.is_available=False`,
  `cuda.device_count=0`.
- База — локальний тег `bonsai-2:4b` (`93edd652c932`). `ollama show`
  повідомила архітектуру `qwen35`, 4,2 млрд параметрів, квантування
  `Q2_0`. Проба прочитала мовний файл із цього тега,
  `sha256-64a5183b44921bdb5ac4a6f5f92007821d6ebe5c66997d3c147fd214ab9433d4`.
  Опублікований варіант описано в картці PrismML. У пробі використано
  саме локальний файл з Ollama. [Картка Ternary Bonsai 2 4B GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf)

## Дані та перевірка витоку

Підготовлено 28 пар: усі 8 запитів `dev` і 20 запитів за документами
корпусу. Для кожної корпусної пари генератор перевіряє, що відповідь є
в зазначеному документі. Походження зберігається у `src_split`,
`src_query_id` та `src_doc_ids`.

`check_leak.py` нормалізує запити через NFC, casefold, уніфікацію
апострофів і виділення слів без пунктуації. Він перевіряє дослівну
нормалізовану послідовність, а близькість міряє Жаккаром на множинах
слів із порогом **0,80 включно**. Окремо перевіряються нормалізована
канонічна відповідь з `test` та заявлене походження. Збіги доказових
фраз у документах допустимі. Перевірка не гарантує виявлення всіх
перефразувань.

Пробний набір пройшов перевірку на тимчасовій копії. Після встановлення
основного корпусу користувач створює `data/lab3/train.jsonl`:

```sh
UV_CACHE_DIR=/tmp/uv-cache-practical-ai uv run --offline --locked python scripts/gen_lab3_train.py
UV_CACHE_DIR=/tmp/uv-cache-practical-ai uv run --offline --locked python scripts/check_leak.py --train data/lab3/train.jsonl --queries data/lab3/queries.jsonl
```

## Виміряна відмова

Ранг 8, alpha 8, цільові матриці `q_proj` і `v_proj`, AdamW із
`lr=2e-4`, заплановано три кроки. Маска loss виключає службову інструкцію
і запит. Команда використовує вже встановлену групу `tune` у нативному
тимчасовому оточенні та створює тільки тимчасовий набір і лог у `/tmp`.

Підготовка окремого arm64-середовища на macOS:

```sh
export UV_CACHE_DIR=/tmp/uv-cache-practical-ai UV_PYTHON_INSTALL_DIR=/tmp/uv-python-practical-ai
uv python install cpython-3.13-macos-aarch64-none
UV_PROJECT_ENVIRONMENT=/tmp/practical-ai-tune-venv uv sync --locked --extra tune --python cpython-3.13-macos-aarch64-none
```

```sh
set -o pipefail
gguf="$(OLLAMA_HOST=127.0.0.1:11434 ollama show --modelfile bonsai-2:4b | sed -n 's/^FROM //p' | head -n 1)"
{ /tmp/practical-ai-tune-venv/bin/python -c 'import psutil; m=psutil.virtual_memory(); print(f"total={m.total} available={m.available} free={m.free}")'
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /tmp/practical-ai-tune-venv/bin/python scripts/train_lora.py --gguf "$gguf" --probe --max-steps 3
} 2>&1 | tee /tmp/practical-ai-lab3-adapt-run.txt
```

Час спроби — **20,839 с**, виконано **0 із 3 кроків**. Час на крок
невимірний, тому екстраполяції на повний прогін немає. Код виходу 1.
Кінцевий рядок помилки:

```text
ValueError: /var/folders/gd/y82vwx8j6yx38mwljjm22_b80000gp/T/lab3-gguf-thssqx5f/model.gguf holds tensors of ggml type 42, which is not supported yet. Supported quantized types: Q4_0 (2), Q4_1 (3), Q8_0 (8), Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19), IQ4_NL (20), IQ3_S (21), IQ2_S (22), IQ4_XS (23), IQ1_M (29).
```

Висновок стосується завантаження цих ваг через перевірений стек
Transformers. Для повторної проби потрібен завантажувач з підтримкою
GGML 42 або підтверджене представлення тих самих ваг. Умовою переходу
до оцінювання є щонайменше три завершені кроки оптимізації та адаптер,
який запускається локально на підтвердженій базі.
