"""Спроба LoRA на локальних GGUF-вагах із поетапним виміром."""

import argparse
import statistics
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.data import read_rows
from gen_lab3_corpus import generate
from gen_lab3_train import prepare

RANK = 8
TARGETS = ("q_proj", "v_proj")


def encode_example(tokenizer, messages: list[dict]) -> tuple[list[int], list[int]]:
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
    )
    complete = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, enable_thinking=False, return_dict=False,
    )
    if complete[:len(prompt)] != prompt or len(complete) <= len(prompt):
        raise ValueError("чат-шаблон не відокремив цільову відповідь від промпту")
    if len(complete) > 1024:
        raise ValueError("навчальний приклад довший за 1024 токени")
    return complete, [-100] * len(prompt) + complete[len(prompt):]


def train(gguf: Path, dataset: Path, output: Path, steps: int) -> None:
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, GgufConfig

    if output.exists():
        raise ValueError(f"каталог адаптера вже існує: {output}")
    rows = read_rows(dataset)
    if not rows or any(row.get("src_split") not in {"dev", "corpus"} for row in rows):
        raise ValueError("потрібен непорожній навчальний набір із dev та корпусу")
    cuda = torch.cuda.is_available()
    mps = torch.backends.mps.is_available()
    device = "cuda" if cuda else "mps" if mps else "cpu"
    print(
        f"torch={torch.__version__} · CUDA={torch.version.cuda} · cuda.is_available={cuda} · "
        f"cuda.device_count={torch.cuda.device_count()} · MPS={mps} · device={device}",
        flush=True,
    )
    print(" · ".join(f"{package}={version(package)}" for package in ("peft", "transformers", "gguf")), flush=True)
    print(f"rank={RANK} · alpha={RANK} · target={','.join(TARGETS)} · кроків={steps}", flush=True)
    torch.manual_seed(7)
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(0.65)
    with TemporaryDirectory(prefix="lab3-gguf-") as directory:
        root = Path(directory)
        name = "model.gguf"
        (root / name).symlink_to(gguf.resolve(strict=True))
        print("етап: завантаження токенізатора GGUF", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(root, gguf_file=name, local_files_only=True)
        print("етап: завантаження базових ваг GGUF", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            root, gguf_file=name, local_files_only=True,
            quantization_config=GgufConfig(dequantize=True),
            dtype=torch.bfloat16 if device != "mps" else torch.float16,
        ).to(device)
        cfg = LoraConfig(r=RANK, lora_alpha=RANK, target_modules=list(TARGETS), bias="none", task_type=TaskType.CAUSAL_LM)
        model = get_peft_model(model, cfg)
        model.config.use_cache = False
        model.train()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
        timings = []
        for step in range(steps):
            start = time.perf_counter()
            ids, labels = encode_example(tokenizer, rows[step % len(rows)]["messages"])
            optimizer.zero_grad()
            loss = model(
                input_ids=torch.tensor([ids], device=device),
                labels=torch.tensor([labels], device=device),
            ).loss
            loss.backward()
            optimizer.step()
            value = float(loss.detach().item())
            elapsed = time.perf_counter() - start
            timings.append(elapsed)
            print(f"крок {step + 1}/{steps} · loss={value:.4f} · {elapsed:.3f} с", flush=True)
        print(f"медіана кроку: {statistics.median(timings):.3f} с", flush=True)
        model.save_pretrained(output, safe_serialization=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/lab3/train.jsonl"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps має бути додатним")
    if not args.probe and not args.out:
        parser.error("--out потрібен для збереження адаптера")
    start = time.perf_counter()
    try:
        if args.probe:
            with TemporaryDirectory(prefix="lab3-train-probe-") as directory:
                root = Path(directory)
                package = root / "lab3"
                generate(package)
                dataset = root / "train.jsonl"
                prepare(package, dataset)
                train(args.gguf, dataset, root / "adapter", args.max_steps)
        else:
            train(args.gguf, args.data, args.out, args.max_steps)
    finally:
        print(f"час спроби: {time.perf_counter() - start:.3f} с", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
