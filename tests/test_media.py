from io import BytesIO

import pytest
from PIL import Image

from bench import media


def test_oversized_file_is_rejected_before_decode(tmp_path):
    path = tmp_path / "too-large.png"
    path.write_bytes(b"x" * 9)

    with pytest.raises(ValueError, match="завеликий"):
        media.prepare_media(path, max_bytes=8)


def test_rasterizes_every_pdf_page(tmp_path):
    path = tmp_path / "two-pages.pdf"
    first = Image.new("RGB", (40, 30), "white")
    second = Image.new("RGB", (30, 40), "black")
    first.save(path, "PDF", save_all=True, append_images=[second])

    prepared = media.prepare_media(path, max_long_side=64)

    assert [item.page for item in prepared] == [1, 2]
    assert all(item.mime_type == "image/png" for item in prepared)
    assert all(max(item.width, item.height) <= 64 for item in prepared)


def test_strips_exif_by_rebuilding_pixels(tmp_path):
    path = tmp_path / "with-exif.jpg"
    image = Image.new("RGB", (24, 16), "red")
    exif = Image.Exif()
    exif[270] = "private metadata"
    image.save(path, "JPEG", exif=exif)
    assert Image.open(path).getexif()

    [prepared] = media.prepare_media(path)
    clean = Image.open(BytesIO(prepared.data))

    assert not clean.getexif()
    assert "exif" not in clean.info
    assert clean.size == (24, 16)
