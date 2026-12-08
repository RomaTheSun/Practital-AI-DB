"""Створює окремий набір text/clean/scan без перезапису наявних даних."""
import argparse
import hashlib
import json
import random
from io import BytesIO
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def scan_bytes(image: Image.Image, seed: int) -> bytes:
    """Фіксований нахил, слабкий зернистий шум і JPEG-артефакти."""
    clean = image.convert("RGB")
    rotated = clean.rotate(1.2, resample=Image.Resampling.BICUBIC, expand=False, fillcolor="white")
    rng = random.Random(seed)
    noise = Image.frombytes("L", (64, 64), bytes(rng.randrange(170, 256) for _ in range(64 * 64)))
    noise = noise.resize(rotated.size, Image.Resampling.BILINEAR).convert("RGB")
    scanned = Image.blend(rotated, noise, 0.04)
    output = BytesIO()
    scanned.save(output, format="JPEG", quality=75, optimize=False)
    return output.getvalue()


def build(source: Path, out: Path, media_dir: Path, seed: int) -> int:
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    clean = [row for row in rows if row.get("channel") == "clean"]
    if not clean or len({row["src_id"] for row in clean}) != len(clean):
        raise ValueError("потрібні унікальні clean-записи")
    if any(not str(row["src_id"]).isalnum() for row in clean):
        raise ValueError("небезпечний src_id")
    targets = [media_dir / f"{row['src_id']}.scan.jpg" for row in clean]
    if out.exists() or any(path.exists() for path in targets):
        raise FileExistsError("вихід уже існує; задайте інші шляхи")
    outputs = []
    for index, (row, target) in enumerate(zip(clean, targets, strict=True)):
        original = (ROOT / row["input_file"]).resolve()
        if not original.is_relative_to(ROOT) or hashlib.sha256(original.read_bytes()).hexdigest() != row["input_sha256"]:
            raise ValueError(f"{row['src_id']}: неправильний шлях або SHA")
        with Image.open(original) as image:
            payload = scan_bytes(image, seed + index)
        if len(payload) > 2 * 1024 * 1024:
            raise ValueError(f"{row['src_id']}: scan перевищує 2 МБ")
        relative = target.resolve().relative_to(ROOT).as_posix()
        record = {**row, "id": f"{row['src_id']}-scan", "channel": "scan", "input_file": relative, "input_sha256": hashlib.sha256(payload).hexdigest()}
        outputs.append((target, payload, record))
    media_dir.mkdir(parents=True, exist_ok=True)
    for target, payload, _ in outputs:
        with target.open("xb") as file:
            file.write(payload)
    with out.open("x", encoding="utf-8", newline="\n") as file:
        for row in [*rows, *(entry[2] for entry in outputs)]:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(outputs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "data/lab2/docs.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "data/lab2/docs-with-scan.jsonl")
    parser.add_argument("--media", type=Path, default=ROOT / "data/lab2/media/scan")
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    print(f"створено scan: {build(args.source, args.out, args.media, args.seed)}")


if __name__ == "__main__":
    main()
