#!/usr/bin/env python3
"""Generate dependency-free SVG figures for the reconciled v6 manuscript."""

from __future__ import annotations

from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT = Path(__file__).resolve().parent / "figures"
WIDTH = 1200
HEIGHT = 680
PLOT_LEFT = 120
PLOT_TOP = 110
PLOT_WIDTH = 1000
PLOT_HEIGHT = 430
FONT_REGULAR = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def svg_header(title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{WIDTH / 2}" y="46" text-anchor="middle" font-family="Arial, sans-serif" font-size="28" font-weight="700" fill="#172033">{escape(title)}</text>',
        f'<text x="{WIDTH / 2}" y="77" text-anchor="middle" font-family="Arial, sans-serif" font-size="16" fill="#526079">{escape(subtitle)}</text>',
    ]


def axes(lines: list[str]) -> None:
    for value in range(0, 101, 20):
        y = PLOT_TOP + PLOT_HEIGHT - value / 100 * PLOT_HEIGHT
        lines.append(f'<line x1="{PLOT_LEFT}" y1="{y:.1f}" x2="{PLOT_LEFT + PLOT_WIDTH}" y2="{y:.1f}" stroke="#d9deea" stroke-width="1"/>')
        lines.append(f'<text x="{PLOT_LEFT - 18}" y="{y + 5:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="15" fill="#526079">{value}%</text>')
    lines.append(f'<line x1="{PLOT_LEFT}" y1="{PLOT_TOP}" x2="{PLOT_LEFT}" y2="{PLOT_TOP + PLOT_HEIGHT}" stroke="#526079" stroke-width="1.5"/>')


def bar(lines: list[str], x: float, width: float, value: float, color: str, label: str | None = None) -> None:
    height = value / 100 * PLOT_HEIGHT
    y = PLOT_TOP + PLOT_HEIGHT - height
    lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" rx="4" fill="{color}"/>')
    lines.append(f'<text x="{x + width / 2:.1f}" y="{y - 10:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="16" font-weight="700" fill="#172033">{value:.1f}%</text>')
    if label:
        lines.append(f'<text x="{x + width / 2:.1f}" y="{PLOT_TOP + PLOT_HEIGHT + 30}" text-anchor="middle" font-family="Arial, sans-serif" font-size="15" fill="#25314a">{escape(label)}</text>')


def finish(lines: list[str], filename: str, footnote: str) -> None:
    lines.append(f'<text x="{PLOT_LEFT}" y="640" font-family="Arial, sans-serif" font-size="14" fill="#526079">{escape(footnote)}</text>')
    lines.append('</svg>')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)


def centered(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, size: int, fill: str, bold: bool = False) -> None:
    draw.text(xy, text, font=font(size, bold), fill=fill, anchor="mm")


def png_canvas(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    centered(draw, (WIDTH / 2, 42), title, 28, "#172033", True)
    centered(draw, (WIDTH / 2, 75), subtitle, 16, "#526079")
    for value in range(0, 101, 20):
        y = PLOT_TOP + PLOT_HEIGHT - value / 100 * PLOT_HEIGHT
        draw.line((PLOT_LEFT, y, PLOT_LEFT + PLOT_WIDTH, y), fill="#d9deea", width=1)
        draw.text((PLOT_LEFT - 18, y), f"{value}%", font=font(15), fill="#526079", anchor="rm")
    draw.line((PLOT_LEFT, PLOT_TOP, PLOT_LEFT, PLOT_TOP + PLOT_HEIGHT), fill="#526079", width=2)
    return image, draw


def png_bar(draw: ImageDraw.ImageDraw, x: float, width: float, value: float, color: str, label: str | None = None) -> None:
    height = value / 100 * PLOT_HEIGHT
    y = PLOT_TOP + PLOT_HEIGHT - height
    draw.rounded_rectangle((x, y, x + width, PLOT_TOP + PLOT_HEIGHT), radius=4, fill=color)
    centered(draw, (x + width / 2, y - 13), f"{value:.1f}%", 16, "#172033", True)
    if label:
        centered(draw, (x + width / 2, PLOT_TOP + PLOT_HEIGHT + 28), label, 15, "#25314a")


def png_finish(image: Image.Image, draw: ImageDraw.ImageDraw, filename: str, footnote: str) -> None:
    draw.text((PLOT_LEFT, 628), footnote, font=font(14), fill="#526079")
    OUT.mkdir(parents=True, exist_ok=True)
    image.save(OUT / filename, format="PNG", optimize=True)


def primary_panels_png() -> None:
    image, draw = png_canvas(
        "Primary comprehensive panel means",
        "Ties and assigned prompts retained; 2025 coverage differs by architecture",
    )
    labels = ["Qwen 0.5B", "Qwen 3B", "Llama 3B", "Qwen 7B"]
    values_2025 = [67.8, 88.9, 80.1, 93.0]
    values_2026 = [None, 78.9, 64.5, 85.5]
    group = PLOT_WIDTH / len(labels)
    for index, label in enumerate(labels):
        center = PLOT_LEFT + group * (index + 0.5)
        png_bar(draw, center - 72, 62, values_2025[index], "#3858a8")
        if values_2026[index] is not None:
            png_bar(draw, center + 10, 62, values_2026[index], "#d2764a")
        else:
            centered(draw, (center + 41, PLOT_TOP + PLOT_HEIGHT - 12), "not run", 14, "#7c879d")
        centered(draw, (center, PLOT_TOP + PLOT_HEIGHT + 28), label, 15, "#25314a")
    draw.rectangle((770, 91, 788, 109), fill="#3858a8")
    draw.text((797, 100), "2025 primary", font=font(15), fill="#25314a", anchor="lm")
    draw.rectangle((930, 91, 948, 109), fill="#d2764a")
    draw.text((957, 100), "2026 primary", font=font(15), fill="#25314a", anchor="lm")
    png_finish(image, draw, "figure_v6_primary_panels.png", "Llama 2025 is an unequal-coverage expanded panel; Qwen 7B 2025 has two judge models.")


def qwen_7b_2026_png() -> None:
    image, draw = png_canvas("Qwen 2.5 7B — 2026 judge models", "Per-model ties-in Brie preference; n=57 assigned prompts each")
    labels = ["Haiku 4.5", "Sonnet 4.5", "GPT-5", "Gemini 3.1"]
    values = [87.7, 80.7, 84.2, 89.5]
    group = PLOT_WIDTH / len(labels)
    for index, (label, value) in enumerate(zip(labels, values, strict=True)):
        center = PLOT_LEFT + group * (index + 0.5)
        png_bar(draw, center - 42, 84, value, "#3858a8", label)
    mean_y = PLOT_TOP + PLOT_HEIGHT - 85.5 / 100 * PLOT_HEIGHT
    draw.line((PLOT_LEFT, mean_y, PLOT_LEFT + PLOT_WIDTH, mean_y), fill="#c23a46", width=3)
    draw.text((PLOT_LEFT + PLOT_WIDTH - 5, mean_y - 9), "primary mean 85.5%", font=font(15, True), fill="#c23a46", anchor="rs")
    png_finish(image, draw, "figure_v6_7b_2026.png", "Decisive-verdict sensitivity: 86.3%. GPT-5 has two ties; other judge models have none.")


def qwen_3b_judges_png() -> None:
    image, draw = png_canvas("Qwen 2.5 3B — per-model preference", "2025 Sonnet covers n=42; every other displayed pass covers n=57")
    labels = ["Sonnet 3.5*", "Opus 4", "GPT-4o", "Gemini 2.5", "Haiku 4.5", "Sonnet 4.5", "GPT-5", "Gemini 3"]
    values = [95.2, 78.9, 93.0, 94.7, 80.7, 71.9, 87.7, 75.4]
    group = PLOT_WIDTH / len(labels)
    for index, (label, value) in enumerate(zip(labels, values, strict=True)):
        center = PLOT_LEFT + group * (index + 0.5)
        png_bar(draw, center - 35, 70, value, "#3858a8" if index < 4 else "#d2764a", label)
    draw.rectangle((770, 91, 788, 109), fill="#3858a8")
    draw.text((797, 100), "2025", font=font(15), fill="#25314a", anchor="lm")
    draw.rectangle((900, 91, 918, 109), fill="#d2764a")
    draw.text((927, 100), "2026", font=font(15), fill="#25314a", anchor="lm")
    png_finish(image, draw, "figure_v6_qwen3_judges.png", "2025 primary mean: 88.9% (Opus/GPT/Gemini); expanded sensitivity with Sonnet*: 90.5%.")


def primary_panels() -> None:
    lines = svg_header(
        "Primary comprehensive panel means",
        "Ties and assigned prompts retained; 2025 coverage differs by architecture",
    )
    axes(lines)
    labels = ["Qwen 0.5B", "Qwen 3B", "Llama 3B", "Qwen 7B"]
    values_2025 = [67.8, 88.9, 80.1, 93.0]
    values_2026 = [None, 78.9, 64.5, 85.5]
    group = PLOT_WIDTH / len(labels)
    for index, label in enumerate(labels):
        center = PLOT_LEFT + group * (index + 0.5)
        bar(lines, center - 72, 62, values_2025[index], "#3858a8")
        if values_2026[index] is not None:
            bar(lines, center + 10, 62, values_2026[index], "#d2764a")
        else:
            lines.append(f'<text x="{center + 41:.1f}" y="{PLOT_TOP + PLOT_HEIGHT - 12}" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" fill="#7c879d">not run</text>')
        lines.append(f'<text x="{center:.1f}" y="{PLOT_TOP + PLOT_HEIGHT + 30}" text-anchor="middle" font-family="Arial, sans-serif" font-size="15" fill="#25314a">{label}</text>')
    lines.extend(
        [
            '<rect x="770" y="91" width="18" height="18" fill="#3858a8"/><text x="797" y="105" font-family="Arial, sans-serif" font-size="15" fill="#25314a">2025 primary</text>',
            '<rect x="930" y="91" width="18" height="18" fill="#d2764a"/><text x="957" y="105" font-family="Arial, sans-serif" font-size="15" fill="#25314a">2026 primary</text>',
        ]
    )
    finish(lines, "figure_v6_primary_panels.svg", "Llama 2025 is an unequal-coverage expanded panel; Qwen 7B 2025 has two judge models.")


def qwen_7b_2026() -> None:
    lines = svg_header("Qwen 2.5 7B — 2026 judge models", "Per-model ties-in Brie preference; n=57 assigned prompts each")
    axes(lines)
    labels = ["Haiku 4.5", "Sonnet 4.5", "GPT-5", "Gemini 3.1"]
    values = [87.7, 80.7, 84.2, 89.5]
    group = PLOT_WIDTH / len(labels)
    for index, (label, value) in enumerate(zip(labels, values, strict=True)):
        center = PLOT_LEFT + group * (index + 0.5)
        bar(lines, center - 42, 84, value, "#3858a8", label)
    mean_y = PLOT_TOP + PLOT_HEIGHT - 85.5 / 100 * PLOT_HEIGHT
    lines.append(f'<line x1="{PLOT_LEFT}" y1="{mean_y:.1f}" x2="{PLOT_LEFT + PLOT_WIDTH}" y2="{mean_y:.1f}" stroke="#c23a46" stroke-width="3" stroke-dasharray="10 8"/>')
    lines.append(f'<text x="{PLOT_LEFT + PLOT_WIDTH - 5}" y="{mean_y - 9:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="15" font-weight="700" fill="#c23a46">primary mean 85.5%</text>')
    finish(lines, "figure_v6_7b_2026.svg", "Decisive-verdict sensitivity: 86.3%. GPT-5 has two ties; other judge models have none.")


def qwen_3b_judges() -> None:
    lines = svg_header("Qwen 2.5 3B — per-model preference", "2025 Sonnet covers n=42; every other displayed pass covers n=57")
    axes(lines)
    labels = ["Sonnet 3.5*", "Opus 4", "GPT-4o", "Gemini 2.5", "Haiku 4.5", "Sonnet 4.5", "GPT-5", "Gemini 3"]
    values = [95.2, 78.9, 93.0, 94.7, 80.7, 71.9, 87.7, 75.4]
    group = PLOT_WIDTH / len(labels)
    for index, (label, value) in enumerate(zip(labels, values, strict=True)):
        center = PLOT_LEFT + group * (index + 0.5)
        color = "#3858a8" if index < 4 else "#d2764a"
        bar(lines, center - 35, 70, value, color, label)
    lines.extend(
        [
            '<rect x="770" y="91" width="18" height="18" fill="#3858a8"/><text x="797" y="105" font-family="Arial, sans-serif" font-size="15" fill="#25314a">2025</text>',
            '<rect x="900" y="91" width="18" height="18" fill="#d2764a"/><text x="927" y="105" font-family="Arial, sans-serif" font-size="15" fill="#25314a">2026</text>',
        ]
    )
    finish(lines, "figure_v6_qwen3_judges.svg", "2025 primary mean: 88.9% (Opus/GPT/Gemini); expanded sensitivity with Sonnet*: 90.5%.")


def main() -> None:
    primary_panels()
    qwen_7b_2026()
    qwen_3b_judges()
    primary_panels_png()
    qwen_7b_2026_png()
    qwen_3b_judges_png()
    print("Generated 3 v6 figures in SVG and PNG")


if __name__ == "__main__":
    main()
