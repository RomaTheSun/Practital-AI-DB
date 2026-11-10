"""Безпечна підготовка зображень і PDF для мультимодальних клієнтів."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageOps

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_LONG_SIDE = 1280
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class PreparedMedia:
    """Очищена сторінка, готова до inline-передавання в API."""

    data: bytes
    mime_type: str
    width: int
    height: int
    source_name: str
    page: int


def _clean_pixels(image: Image.Image, max_long_side: int) -> Image.Image:
    """Застосувати EXIF-орієнтацію і перенести лише пікселі в нове зображення."""
    source = ImageOps.exif_transpose(image)
    source.load()
    has_alpha = source.mode in {"RGBA", "LA"} or "transparency" in source.info
    converted = source.convert("RGBA" if has_alpha else "RGB")
    clean = Image.new(converted.mode, converted.size)
    clean.paste(converted)
    longest = max(clean.size)
    if longest > max_long_side:
        ratio = max_long_side / longest
        clean = clean.resize(
            (max(1, round(clean.width * ratio)), max(1, round(clean.height * ratio))),
            Image.Resampling.LANCZOS,
        )
    return clean


def _prepared(image: Image.Image, source_name: str, page: int, max_long_side: int) -> PreparedMedia:
    clean = _clean_pixels(image, max_long_side)
    output = BytesIO()
    clean.save(output, format="PNG", optimize=True)
    return PreparedMedia(
        data=output.getvalue(),
        mime_type="image/png",
        width=clean.width,
        height=clean.height,
        source_name=source_name,
        page=page,
    )


def _render_pdf(path: Path, max_long_side: int) -> list[PreparedMedia]:
    document = pdfium.PdfDocument(path)
    pages: list[PreparedMedia] = []
    try:
        for index in range(len(document)):
            page = document[index]
            bitmap = None
            try:
                bitmap = page.render(scale=2, maybe_alpha=True, rev_byteorder=True)
                image = bitmap.to_pil().copy()
                pages.append(_prepared(image, path.name, index + 1, max_long_side))
            finally:
                if bitmap is not None:
                    bitmap.close()
                page.close()
    finally:
        document.close()
    return pages


def prepare_media(
    path: str | Path,
    *,
    max_bytes: int = MAX_FILE_BYTES,
    max_long_side: int = MAX_LONG_SIDE,
) -> list[PreparedMedia]:
    """Перевірити файл, зняти метадані й повернути PNG на кожну сторінку."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"медіафайла немає: {source}")
    size = source.stat().st_size
    if size > max_bytes:
        raise ValueError(f"медіафайл завеликий: {size} байтів, межа {max_bytes}")
    if max_long_side < 1:
        raise ValueError("max_long_side має бути додатним")
    suffix = source.suffix.casefold()
    if suffix == ".pdf":
        return _render_pdf(source, max_long_side)
    if suffix not in IMAGE_SUFFIXES:
        raise ValueError(f"непідтримуваний формат медіа: {suffix or 'без розширення'}")
    with Image.open(source) as image:
        return [_prepared(image, source.name, 1, max_long_side)]
