"""Zeki IDS kalkan simgesi (masaüstü kısayolu ve bildirimler için) — Pillow ile çizilir."""
from __future__ import annotations

from pathlib import Path

from .config import resolve


def draw(size: int = 256):
    from PIL import Image, ImageDraw
    s = 256
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([8, 8, s - 8, s - 8], radius=56, fill=(7, 11, 29, 255))
    d.polygon([(128, 34), (210, 66), (204, 150), (128, 222), (52, 150), (46, 66)], fill=(56, 189, 248, 255))
    d.polygon([(128, 58), (188, 82), (183, 146), (128, 198), (73, 146), (68, 82)], fill=(99, 102, 241, 255))
    d.line([(96, 128), (120, 152), (166, 104)], fill=(255, 255, 255, 255), width=18, joint="curve")
    return img if size == s else img.resize((size, size))


def ensure_png(path: str | Path | None = None) -> Path | None:
    """data/zeki-ids.png yoksa üretir; Pillow yoksa None döner."""
    p = Path(path) if path else resolve("data/zeki-ids.png")
    if p.exists():
        return p
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        draw(256).save(p)
        return p
    except Exception:
        return None
