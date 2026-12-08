"""Створює парні gen-варіанти синтетичних документів локально.

Потребує тимчасового Python 3.11 imagegen-оточення. Генеративна модель створює
лише абстрактний паперовий фон: текст і значення завжди рендеряться програмно.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
MODEL = "google/ddpm-cifar10-32"
PROMPT = None  # DDPMPipeline — безумовна модель, текстовий промпт не приймає


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_document_variant(clean: Path, background: Image.Image, output: Path) -> None:
    """Замінює лише майже білий папір; темний програмний текст лишається точним."""
    document = Image.open(clean).convert("RGB")
    texture = background.convert("RGB").resize(document.size, Image.Resampling.BICUBIC).filter(
        ImageFilter.GaussianBlur(12)
    )
    texture = Image.blend(Image.new("RGB", document.size, "white"), texture, 0.12)
    pixels = document.convert("L")
    mask = pixels.point(lambda value: 255 if value < 245 else 0)
    result = Image.composite(document, texture, mask)
    result.save(output, "PNG", optimize=True)


def paired_rows(source_rows: list[dict], generated: list[dict]) -> list[dict]:
    """Створити маніфест пар для тих самих тестових записів."""
    sources = {row["id"]: row for row in source_rows if row.get("split") == "test"}
    pairs = []
    for entry in generated:
        record_id = entry["record_id"]
        if record_id not in sources:
            raise ValueError(f"{record_id}: не є test-записом")
        source = sources[record_id]
        for variant, path, digest in (("plain", source["input_file"], source["input_sha256"]), ("gen", entry["file"], entry["sha256"])):
            pairs.append({**source, "id": f"{record_id}-{variant}", "src_id": record_id, "channel": "clean", "variant": variant, "input_file": path, "input_sha256": digest})
    return pairs


def generate(count: int, seed: int, output: Path, clean_dir: Path, manifest: Path, ids: list[str] | None = None, dataset: Path | None = None, variants_out: Path | None = None) -> None:
    import torch
    from diffusers import DDPMPipeline

    rows = []
    source_rows = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()] if dataset else []
    if ids and dataset:
        selected = {row["id"]: row for row in source_rows if row.get("split") == "test"}
        if len(set(ids)) != count or any(identifier not in selected for identifier in ids):
            raise ValueError("потрібні унікальні ID test-записів")
        sources = [ROOT / selected[identifier]["input_file"] for identifier in ids]
    else:
        sources = sorted(clean_dir.glob("s*.clean.png"))[:count]
    if len(sources) != count:
        raise SystemExit(f"потрібно {count} clean-файлів у {clean_dir}, знайдено {len(sources)}")
    targets = [output / source.name.replace(".clean.png", ".gen.png") for source in sources]
    if manifest.exists() or (variants_out and variants_out.exists()) or any(path.exists() for path in targets):
        raise FileExistsError("вихідний файл уже існує; виберіть нове місце")
    if any(not path.is_file() for path in sources):
        raise FileNotFoundError("не знайдено один із clean-файлів")
    output.mkdir(parents=True, exist_ok=True)
    pipeline = DDPMPipeline.from_pretrained(MODEL, use_safetensors=True)
    for offset, source in enumerate(sources):
        started = time.perf_counter()
        image = pipeline(num_inference_steps=20, generator=torch.Generator("cpu").manual_seed(seed + offset)).images[0]
        target = output / source.name.replace(".clean.png", ".gen.png")
        make_document_variant(source, image, target)
        rows.append({
            "file": str(target.resolve().relative_to(ROOT)), "record_id": source.stem.removesuffix(".clean"),
            "variant": "gen", "tool": "diffusers.DDPMPipeline", "tool_version": __import__("diffusers").__version__,
            "model": MODEL, "seed": seed + offset, "guidance_scale": None, "prompt": PROMPT, "description": "Безумовна генерація зображення; освітлена текстура під рендером документа.",
            "size": list(Image.open(target).size), "seconds": round(time.perf_counter() - started, 3),
            "license": "Apache-2.0", "license_url": "https://huggingface.co/google/ddpm-cifar10-32",
            "not_determined": ["doc_no", "total", "issued_on", "items", "note", "label"],
            "sha256": sha256(target),
        })
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    if variants_out:
        variants_out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in paired_rows(source_rows, rows)), encoding="utf-8")
    print(f"створено {len(rows)} gen-варіантів; manifest: {manifest}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=5, choices=range(3, 9))
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--media", type=Path, default=ROOT / "data/lab2/media")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/lab2/generated.jsonl")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--ids", help="список ID test-записів через кому")
    parser.add_argument("--variants-out", type=Path)
    args = parser.parse_args(argv)
    if bool(args.ids) != bool(args.dataset) or (args.variants_out and not args.dataset):
        parser.error("--ids і --dataset задаються разом; --variants-out потребує --dataset")
    generate(args.count, args.seed, args.media, args.media, args.manifest, args.ids.split(",") if args.ids else None, args.dataset, args.variants_out)


if __name__ == "__main__":
    main()
