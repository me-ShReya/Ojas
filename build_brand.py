"""
Build the Ojas brand lockup image.

Ojas — Machine Failure & Anomaly Prediction System

Combines the serpent emblem (frontend/assets/ojas_logo.png) with the Ojas
wordmark and subtitle into a single transparent PNG used by the start window
and documentation.

Run:
  .venv\\Scripts\\python.exe build_brand.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
ASSETS = BASE_DIR / "frontend" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

CYAN = (34, 211, 238)
WHITE = (240, 250, 255)
MUTED = (148, 163, 184)

SNAKE_PATH = ASSETS / "ojas_logo.png"
OUT_PATH = ASSETS / "ojas_logo_full.png"


def _font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    names = ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "calibri.ttf"]
    for name in names:
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size)
            except Exception:
                continue
    return ImageFont.load_default()


def main() -> None:
    if not SNAKE_PATH.exists():
        raise SystemExit(f"Missing emblem: {SNAKE_PATH}")

    snake = Image.open(SNAKE_PATH).convert("RGBA")
    bbox = snake.getbbox()
    if bbox:
        snake = snake.crop(bbox)

    target_h = 430
    ratio = target_h / snake.height
    snake = snake.resize((max(1, int(snake.width * ratio)), target_h), Image.LANCZOS)

    pad_x, pad_y = 56, 40
    gap = 54
    title_font = _font(172)
    sub_font = _font(38, bold=False)

    title = "OJAS"
    sub1 = "Machine Failure & Anomaly"
    sub2 = "Prediction System"

    probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    tw = probe.textbbox((0, 0), title, font=title_font)[2]
    sw = max(probe.textbbox((0, 0), s, font=sub_font)[2] for s in (sub1, sub2))

    text_w = max(tw, sw)
    width = pad_x * 2 + snake.width + gap + text_w
    height = pad_y * 2 + max(snake.height, 430)

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    canvas.alpha_composite(snake, (pad_x, pad_y + (height - pad_y * 2 - snake.height) // 2))

    draw = ImageDraw.Draw(canvas)
    tx = pad_x + snake.width + gap
    title_y = pad_y + 56
    draw.text((tx, title_y), title, font=title_font, fill=WHITE)

    line_y = title_y + 205
    draw.line([(tx, line_y), (tx + min(text_w, 620), line_y)], fill=CYAN, width=5)

    draw.text((tx, line_y + 42), sub1, font=sub_font, fill=CYAN)
    draw.text((tx, line_y + 96), sub2, font=sub_font, fill=CYAN)

    meta_font = _font(24, bold=False)
    draw.text((tx, line_y + 168), "LOCAL INTELLIGENCE  ·  V1.0", font=meta_font, fill=MUTED)

    canvas.save(OUT_PATH)
    print(f"Created {OUT_PATH} ({canvas.width}x{canvas.height})")


if __name__ == "__main__":
    main()
