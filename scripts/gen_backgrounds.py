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
PROMPT = "unconditional abstract pastel paper texture; no text, letters, numbers, logos, people"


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


def generate(count: int, seed: int, output: Path, clean_dir: Path, manifest: Path) -> None:
    import torch
    from diffusers import DDPMPipeline

    pipeline = DDPMPipeline.from_pretrained(MODEL, use_safetensors=True)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    sources = sorted(clean_dir.glob("s*.clean.png"))[:count]
    if len(sources) != count:
        raise SystemExit(f"потрібно {count} clean-файлів у {clean_dir}, знайдено {len(sources)}")
    for offset, source in enumerate(sources):
        started = time.perf_counter()
        image = pipeline(num_inference_steps=20, generator=torch.Generator("cpu").manual_seed(seed + offset)).images[0]
        target = output / source.name.replace(".clean.png", ".gen.png")
        make_document_variant(source, image, target)
        rows.append({
            "file": str(target.resolve().relative_to(ROOT)), "record_id": source.stem.removesuffix(".clean"),
            "variant": "gen", "tool": "diffusers.DDPMPipeline", "tool_version": __import__("diffusers").__version__,
            "model": MODEL, "seed": seed + offset, "guidance_scale": None, "prompt": PROMPT,
            "size": list(Image.open(target).size), "seconds": round(time.perf_counter() - started, 3),
            "license": "Apache-2.0", "license_url": "https://huggingface.co/google/ddpm-cifar10-32",
            "not_determined": ["doc_no", "total", "issued_on", "items", "note", "label"],
            "sha256": sha256(target),
        })
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(f"створено {len(rows)} gen-варіантів; manifest: {manifest}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=5, choices=range(3, 9))
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--media", type=Path, default=ROOT / "data/lab2/media")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/lab2/generated.jsonl")
    args = parser.parse_args(argv)
    generate(args.count, args.seed, args.media, args.media, args.manifest)


if __name__ == "__main__":
    main()
