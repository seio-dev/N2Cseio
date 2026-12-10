"""Stage 4: Pure-CPU Comic Page Composition, Speech Bubbles & Traditional Chinese Typesetting.

Runs locally in Antigravity (or Colab CPU) using Pillow — editing dialogue text
in `storyboard.json` requires zero re-rendering of Stage 3 artwork.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.config import ComposerConfig, ProjectConfig, REPO_ROOT, load_config, resolve_project_paths
from src.schemas import DialogueItem, PageSpec, Storyboard
from src.utils.checkpoint import atomic_save_image

Rect = tuple[int, int, int, int]  # (x0, y0, x1, y1)


def resolve_cjk_font(
    cfg: ComposerConfig,
    size: int,
    font_override: str | Path | None = None,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Resolve the first available Traditional Chinese TrueType/OpenType font."""
    candidates: list[Path] = []
    if font_override:
        candidates.append(Path(font_override))
    for item in cfg.font_candidates:
        p = Path(item)
        if not p.is_absolute():
            p = REPO_ROOT / p
        candidates.append(p)

    for font_path in candidates:
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                continue

    return ImageFont.load_default()


def compute_panel_slots(
    layout_template: str,
    panel_count: int,
    canvas_w: int,
    canvas_h: int,
    margin: int,
    gutter: int,
) -> list[Rect]:
    """Compute `(x0, y0, x1, y1)` pixel bounding boxes for each panel on a page."""
    inner_x0 = margin
    inner_y0 = margin
    inner_w = canvas_w - 2 * margin
    inner_h = canvas_h - 2 * margin

    def split_rows(ratios: list[float]) -> list[tuple[int, int]]:
        total_gutter = gutter * (len(ratios) - 1)
        avail_h = inner_h - total_gutter
        rows: list[tuple[int, int]] = []
        y = inner_y0
        for idx, ratio in enumerate(ratios):
            h = (
                inner_y0 + inner_h - y
                if idx == len(ratios) - 1
                else int(round(avail_h * ratio))
            )
            rows.append((y, y + h))
            y += h + gutter
        return rows

    def split_cols(y0: int, y1: int, ratios: list[float]) -> list[Rect]:
        total_gutter = gutter * (len(ratios) - 1)
        avail_w = inner_w - total_gutter
        rects: list[Rect] = []
        x = inner_x0
        for idx, ratio in enumerate(ratios):
            w = (
                inner_x0 + inner_w - x
                if idx == len(ratios) - 1
                else int(round(avail_w * ratio))
            )
            rects.append((x, y0, x + w, y1))
            x += w + gutter
        return rects

    if layout_template == "splash_full" and panel_count == 1:
        return [(inner_x0, inner_y0, inner_x0 + inner_w, inner_y0 + inner_h)]

    if layout_template == "3_row_standard" and panel_count == 3:
        rows = split_rows([0.32, 0.34, 0.34])
        return [(inner_x0, y0, inner_x0 + inner_w, y1) for y0, y1 in rows]

    if layout_template == "2_row_even" and panel_count == 2:
        rows = split_rows([0.5, 0.5])
        return [(inner_x0, y0, inner_x0 + inner_w, y1) for y0, y1 in rows]

    if layout_template == "2_top_1_bottom" and panel_count == 3:
        r0, r1 = split_rows([0.48, 0.52])
        return [*split_cols(r0[0], r0[1], [0.5, 0.5]), (inner_x0, r1[0], inner_x0 + inner_w, r1[1])]

    if layout_template == "1_top_2_bottom" and panel_count == 3:
        r0, r1 = split_rows([0.48, 0.52])
        return [(inner_x0, r0[0], inner_x0 + inner_w, r0[1]), *split_cols(r1[0], r1[1], [0.5, 0.5])]

    if layout_template == "4_panel_grid" and panel_count == 4:
        r0, r1 = split_rows([0.5, 0.5])
        return [*split_cols(r0[0], r0[1], [0.5, 0.5]), *split_cols(r1[0], r1[1], [0.5, 0.5])]

    # Smart fallback: evenly stacked horizontal strips for arbitrary panel counts
    rows = split_rows([1.0 / panel_count] * panel_count)
    return [(inner_x0, y0, inner_x0 + inner_w, y1) for y0, y1 in rows]


def _wrap_cjk_text(
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    draw: ImageDraw.ImageDraw,
) -> list[str]:
    """Wrap Traditional Chinese / mixed text cleanly by character width."""
    lines: list[str] = []
    for paragraph in text.splitlines():
        if not paragraph:
            lines.append("")
            continue
        current = ""
        for ch in paragraph:
            candidate = current + ch
            bbox = draw.textbbox((0, 0), candidate, font=font)
            width = bbox[2] - bbox[0]
            if current and width > max_width:
                lines.append(current)
                current = ch
            else:
                current = candidate
        if current:
            lines.append(current)
    return lines or [text]


def _draw_dialogue_overlay(
    canvas: Image.Image,
    panel_rect: Rect,
    dialogue: DialogueItem,
    cfg: ComposerConfig,
    font_override: str | Path | None = None,
    slot_offset_y: int = 0,
) -> int:
    """Draw a speech bubble or narration caption box inside `panel_rect`.

    Returns the height occupied (for stacking multiple dialogues in the same corner).
    """
    draw = ImageDraw.Draw(canvas, "RGBA")
    x0, y0, x1, y1 = panel_rect
    panel_w = x1 - x0
    panel_h = y1 - y0

    style = dialogue.style or ("narration" if dialogue.speaker == "narration" else "speech")
    font_size = cfg.narration_font_size if style == "narration" else cfg.font_size
    font = resolve_cjk_font(cfg, size=font_size, font_override=font_override)

    pad_x = cfg.bubble_padding_x
    pad_y = cfg.bubble_padding_y
    inset = 18
    max_text_w = max(120, int(panel_w * 0.48) - 2 * pad_x)

    lines = _wrap_cjk_text(dialogue.text, font, max_text_w, draw)
    line_metrics = [draw.textbbox((0, 0), ln, font=font) for ln in lines]
    text_w = max((m[2] - m[0] for m in line_metrics), default=80)
    line_heights = [max(font_size, m[3] - m[1]) for m in line_metrics]
    text_h = sum(line_heights) + cfg.line_spacing * max(0, len(lines) - 1)

    box_w = min(panel_w - 2 * inset, text_w + 2 * pad_x)
    box_h = min(panel_h - 2 * inset, text_h + 2 * pad_y)

    pos = dialogue.position
    if pos.endswith("_left"):
        bx0 = x0 + inset
    elif pos.endswith("_right"):
        bx0 = x1 - inset - box_w
    else:
        bx0 = x0 + (panel_w - box_w) // 2

    if pos.startswith("top_"):
        by0 = y0 + inset + slot_offset_y
    else:
        by0 = y1 - inset - box_h - slot_offset_y

    # Clamp inside panel bounds
    bx0 = max(x0 + 8, min(bx0, x1 - box_w - 8))
    by0 = max(y0 + 8, min(by0, y1 - box_h - 8))
    bx1 = bx0 + box_w
    by1 = by0 + box_h

    if style == "narration":
        # Clean rectangular manga narration box
        draw.rectangle(
            [bx0, by0, bx1, by1],
            fill=(255, 255, 250, 238),
            outline=(25, 25, 25, 255),
            width=2,
        )
    elif style == "shout":
        # High-emphasis double-bordered rounded bubble
        draw.rounded_rectangle(
            [bx0 - 3, by0 - 3, bx1 + 3, by1 + 3],
            radius=18,
            fill=(255, 255, 255, 248),
            outline=(15, 15, 15, 255),
            width=4,
        )
        draw.rounded_rectangle(
            [bx0 + 3, by0 + 3, bx1 - 3, by1 - 3],
            radius=14,
            outline=(15, 15, 15, 255),
            width=2,
        )
    elif style == "thought":
        draw.rounded_rectangle(
            [bx0, by0, bx1, by1],
            radius=min(box_h // 2, 28),
            fill=(250, 252, 255, 238),
            outline=(60, 65, 80, 255),
            width=2,
        )
        # Small thought dots beneath bubble
        dot_x = bx0 + box_w // 2
        dot_y = min(y1 - 8, by1 + 6)
        draw.ellipse([dot_x - 5, dot_y - 5, dot_x + 5, dot_y + 5], fill=(250, 252, 255, 240), outline=(60, 65, 80, 255), width=2)
    else:
        # Standard manga speech bubble + subtle pointer tail
        radius = min(box_h // 2, 26)
        draw.rounded_rectangle(
            [bx0, by0, bx1, by1],
            radius=radius,
            fill=(255, 255, 255, 245),
            outline=(20, 20, 20, 255),
            width=3,
        )
        tail_x = bx0 + int(box_w * (0.28 if pos.endswith("_right") else 0.72))
        if pos.startswith("top_") and by1 + 14 < y1:
            tail = [(tail_x - 8, by1 - 2), (tail_x + 8, by1 - 2), (tail_x, by1 + 13)]
            draw.polygon(tail, fill=(255, 255, 255, 245))
            draw.line([tail[0], tail[2], tail[1]], fill=(20, 20, 20, 255), width=3)

    # Render wrapped lines centered inside box
    ty = by0 + pad_y
    for ln, lh in zip(lines, line_heights):
        bbox = draw.textbbox((0, 0), ln, font=font)
        lw = bbox[2] - bbox[0]
        tx = bx0 + max(pad_x, (box_w - lw) // 2)
        draw.text((tx, ty - bbox[1]), ln, fill=(18, 18, 22, 255), font=font)
        ty += lh + cfg.line_spacing

    return box_h + 10


def compose_page(
    page: PageSpec,
    panels_dir: Path,
    cfg: ComposerConfig,
    font_override: str | Path | None = None,
) -> Image.Image:
    """Compose a single manga page image with panel borders and dialogue overlays."""
    canvas = Image.new("RGB", (cfg.page_width, cfg.page_height), cfg.background_color)
    draw = ImageDraw.Draw(canvas)

    slots = compute_panel_slots(
        layout_template=page.layout_template,
        panel_count=len(page.panels),
        canvas_w=cfg.page_width,
        canvas_h=cfg.page_height,
        margin=cfg.margin_px,
        gutter=cfg.gutter_px,
    )

    for panel, rect in zip(page.panels, slots):
        x0, y0, x1, y1 = rect
        slot_w = x1 - x0
        slot_h = y1 - y0
        panel_path = panels_dir / f"{panel.panel_id}.png"
        if not panel_path.exists():
            raise FileNotFoundError(
                f"Rendered panel image missing for '{panel.panel_id}': {panel_path}. "
                "Run stage3_render first."
            )

        with Image.open(panel_path) as panel_img:
            fitted = ImageOps.fit(
                panel_img.convert("RGB"),
                (slot_w, slot_h),
                method=Image.Resampling.LANCZOS,
            )
            canvas.paste(fitted, (x0, y0))

        # Crisp manga panel border
        draw.rectangle(
            [x0, y0, x1, y1],
            outline=cfg.border_color,
            width=cfg.border_width_px,
        )

        # Stack multiple dialogues cleanly if they share the same position corner
        offsets_by_pos: dict[str, int] = {}
        for dlg in panel.dialogues:
            offset = offsets_by_pos.get(dlg.position, 0)
            used_h = _draw_dialogue_overlay(
                canvas=canvas,
                panel_rect=rect,
                dialogue=dlg,
                cfg=cfg,
                font_override=font_override,
                slot_offset_y=offset,
            )
            offsets_by_pos[dlg.position] = offset + used_h

    return canvas


def run_stage4(
    project: str,
    workspace: str | Path | None = None,
    config_path: str | Path | None = None,
    font_override: str | Path | None = None,
    no_pdf: bool = False,
) -> list[Path]:
    """Compose all pages from `storyboard.json` and `panels/` into `pages/` (+ optional PDF)."""
    cfg: ProjectConfig = load_config(config_path)
    paths = resolve_project_paths(project, cfg, workspace)
    paths.ensure_dirs()

    if not paths.storyboard_path.exists():
        raise FileNotFoundError(
            f"storyboard.json not found at {paths.storyboard_path}. Run stage1_script first."
        )

    storyboard = Storyboard.model_validate(
        json.loads(paths.storyboard_path.read_text(encoding="utf-8"))
    )

    page_paths: list[Path] = []
    rendered_pages: list[Image.Image] = []

    for page in sorted(storyboard.pages, key=lambda p: p.page_num):
        page_img = compose_page(
            page=page,
            panels_dir=paths.panels_dir,
            cfg=cfg.composer,
            font_override=font_override,
        )
        out_path = paths.pages_dir / f"page_{page.page_num:03d}.png"
        atomic_save_image(out_path, page_img)
        page_paths.append(out_path)
        rendered_pages.append(page_img)
        print(f"[stage4] Composed page {page.page_num} -> {out_path}")

    if cfg.composer.export_pdf and not no_pdf and rendered_pages:
        pdf_path = paths.pages_dir / f"{storyboard.project_id}.pdf"
        tmp_pdf = pdf_path.with_suffix(".tmp.pdf")
        rendered_pages[0].save(
            tmp_pdf,
            format="PDF",
            save_all=True,
            append_images=rendered_pages[1:],
        )
        tmp_pdf.replace(pdf_path)
        print(f"[stage4] Exported comic PDF -> {pdf_path}")

    return page_paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4: Comic Page Composition & CJK Typesetting")
    parser.add_argument("--project", required=True, help="Project/chapter folder name, e.g. ch01")
    parser.add_argument("--workspace", default=None, help="Override workspace root directory")
    parser.add_argument("--config", default=None, help="Path to project.yaml")
    parser.add_argument("--font", default=None, help="Override path to a CJK .ttf/.ttc font file")
    parser.add_argument("--no-pdf", action="store_true", help="Skip multi-page PDF export")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_stage4(
        project=args.project,
        workspace=args.workspace,
        config_path=args.config,
        font_override=args.font,
        no_pdf=args.no_pdf,
    )


if __name__ == "__main__":
    main()
