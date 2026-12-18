"""
Generate the Ojas logo and splash screen.

Creates:
  assets/ojas_logo.png       - main logo (transparent background, square)
  assets/ojas_logo_dark.png  - logo on dark background
  assets/ojas_splash.png     - startup splash banner

Run:
  .venv\\Scripts\\python.exe generate_logo.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageFilter

BASE_DIR = Path(__file__).resolve().parent
ASSETS = BASE_DIR / "assets"
ASSETS.mkdir(exist_ok=True)

CYAN = (0, 229, 255)
BLUE = (0, 120, 255)
DARK_BLUE = (4, 12, 32)
WHITE = (240, 250, 255)


def _font(size: int, bold: bool = True):
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
    ]
    for c in candidates:
        try:
            return ImageFont.truetype(c, size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_serpent(draw: ImageDraw.ImageDraw, scale: float, offset=(0, 0), color=WHITE):
    """Stylized serpent mark with sweeping curves, head, crest, and tail."""
    ox, oy = offset

    def p(x, y):
        return (ox + x * scale, oy + y * scale)

    # Smooth body: use many small line segments for a cleaner curve.
    body = [
        (110, 120), (150, 90), (200, 85), (240, 110),
        (260, 150), (255, 195), (230, 230), (195, 255),
        (175, 285), (180, 320), (205, 345), (245, 355),
        (290, 350), (325, 330), (350, 300),
    ]
    pts = [p(x, y) for x, y in body]
    draw.line(pts, fill=color, width=max(2, int(14 * scale)), joint="curve")

    # Tail tip
    draw.line([p(350, 300), p(375, 280), p(390, 250)], fill=color, width=max(2, int(9 * scale)), joint="curve")

    # Head
    hx, hy = p(100, 125)
    r = 30 * scale
    draw.ellipse([hx - r, hy - r, hx + r, hy + r], fill=color)

    # Snout / jaw
    draw.polygon([p(70, 130), p(95, 112), p(95, 148)], fill=color)

    # Crest / horns
    draw.polygon([p(95, 95), p(70, 55), p(125, 85)], fill=color)
    draw.polygon([p(120, 85), p(120, 40), p(155, 78)], fill=color)

    # Eye
    ex, ey = p(90, 122)
    er = 7 * scale
    draw.ellipse([ex - er, ey - er, ex + er, ey + er], fill=DARK_BLUE)

    # Back spikes
    spikes = [
        ((185, 88), (195, 55), (215, 90)),
        ((230, 110), (255, 85), (255, 120)),
        ((250, 155), (278, 145), (262, 175)),
        ((245, 200), (270, 210), (248, 225)),
    ]
    for a, b, c in spikes:
        draw.polygon([p(*a), p(*b), p(*c)], fill=color)

    # Belly accent (thin cyan line following part of body)
    accent = [(175, 285), (180, 320), (205, 345), (245, 355), (290, 350), (325, 330)]
    draw.line([p(x, y) for x, y in accent], fill=CYAN, width=max(2, int(3 * scale)), joint="curve")


def make_logo(size=(1024, 1024)) -> Image.Image:
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Soft glow behind mark
    glow = Image.new("RGBA", size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([180, 120, 760, 700], outline=(*CYAN, 55), width=6)
    gd.ellipse([220, 160, 720, 660], outline=(*BLUE, 35), width=3)
    glow = glow.filter(ImageFilter.GaussianBlur(14))
    img.alpha_composite(glow)

    # Serpent mark (upper area)
    draw_serpent(draw, scale=1.55, offset=(170, 140), color=WHITE)

    # Name
    title_font = _font(180)
    title = "OJAS"
    tb = draw.textbbox((0, 0), title, font=title_font)
    tw = tb[2] - tb[0]
    draw.text(((size[0] - tw) / 2, 690), title, font=title_font, fill=WHITE)

    # Tagline
    sub_font = _font(34, bold=False)
    sub1 = "Machine Failure & Anomaly"
    sub2 = "Prediction System"
    for i, s in enumerate([sub1, sub2]):
        sb = draw.textbbox((0, 0), s, font=sub_font)
        sw = sb[2] - sb[0]
        draw.text(((size[0] - sw) / 2, 900 + i * 46), s, font=sub_font, fill=CYAN)

    # Accent line
    draw.line([(size[0] // 2 - 220, 880), (size[0] // 2 + 220, 880)], fill=CYAN, width=4)

    return img


def make_splash(size=(1600, 600)) -> Image.Image:
    img = Image.new("RGBA", size, DARK_BLUE)
    draw = ImageDraw.Draw(img)

    # Gradient background
    for y in range(size[1]):
        t = y / size[1]
        draw.line(
            [(0, y), (size[0], y)],
            fill=(int(4 + 10 * t), int(12 + 45 * t), int(32 + 70 * t), 255),
        )

    # Light beam
    beam = Image.new("RGBA", size, (0, 0, 0, 0))
    bd = ImageDraw.Draw(beam)
    bd.polygon(
        [(size[0] * 0.55, 0), (size[0], 0), (size[0], size[1]), (size[0] * 0.4, size[1])],
        fill=(*BLUE, 30),
    )
    beam = beam.filter(ImageFilter.GaussianBlur(60))
    img.alpha_composite(beam)

    # Mark on left
    draw_serpent(draw, scale=1.15, offset=(95, 105), color=WHITE)

    # Text on right
    title_font = _font(140)
    sub_font = _font(38, bold=False)
    small_font = _font(24, bold=False)

    draw.text((740, 150), "OJAS", font=title_font, fill=WHITE)
    draw.text((744, 310), "Machine Failure & Anomaly", font=sub_font, fill=CYAN)
    draw.text((744, 360), "Prediction System", font=sub_font, fill=CYAN)
    draw.line([(744, 440), (1340, 440)], fill=CYAN, width=4)
    draw.text((744, 470), "Local predictive maintenance intelligence", font=small_font, fill=(200, 220, 240))

    return img


def main():
    logo = make_logo()
    logo.save(ASSETS / "ojas_logo.png")

    dark = Image.new("RGBA", logo.size, DARK_BLUE)
    dark.alpha_composite(logo)
    dark.convert("RGB").save(ASSETS / "ojas_logo_dark.png")

    splash = make_splash()
    splash.convert("RGB").save(ASSETS / "ojas_splash.png")

    print("Created:")
    print(" -", ASSETS / "ojas_logo.png")
    print(" -", ASSETS / "ojas_logo_dark.png")
    print(" -", ASSETS / "ojas_splash.png")


if __name__ == "__main__":
    main()
