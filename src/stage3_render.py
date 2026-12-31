"""Stage 3: Core Consistency Rendering Engine with Checkpoint Resume & Timeout Guard.

Designed for Colab Pro L4 / A100 GPU execution (and `--mock` CPU mode for Antigravity testing):
- Dispatches per panel mode:
  - `scene_only`: text-to-image (or optional global style reference image)
  - `single_char_edit`: single character anchor -> FluxKontext / QwenImageEdit
  - `multi_char_edit`: side-by-side stitched character anchors -> FluxKontext / QwenImageEdit
- Uses SHA-256 content hashing (`CheckpointManager`) for idempotent skipping.
- Uses atomic PNG + manifest writes for Google Drive FUSE safety.
- Isolates per-panel exceptions and enforces `--max-minutes` runtime budget.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from PIL import Image, ImageDraw, ImageFont

from src.config import ProjectConfig, load_config, resolve_project_paths
from src.schemas import PanelSpec, Storyboard
from src.utils.checkpoint import CheckpointManager, atomic_save_image, compute_panel_hash
from src.utils.prompt_builder import build_panel_prompt
from src.utils.ref_stitcher import stitch_references


class PanelRenderer(Protocol):
    def render_panel(
        self,
        prompt: str,
        negative_prompt: str,
        ref_image: Image.Image | None,
        width: int,
        height: int,
        seed: int,
        panel_meta: dict[str, Any] | None = None,
    ) -> Image.Image: ...


@dataclass
class RenderStats:
    rendered: int = 0
    skipped: int = 0
    failed: int = 0
    timed_out: bool = False
    graceful_stopped: bool = False


class MockPanelRenderer:
    """Zero-GPU Pillow panel renderer for local end-to-end verification in Antigravity."""

    MODE_PALETTES = {
        "scene_only": ((38, 46, 62), (165, 195, 230)),
        "single_char_edit": ((52, 44, 66), (225, 185, 210)),
        "multi_char_edit": ((42, 60, 56), (185, 230, 210)),
    }

    def render_panel(
        self,
        prompt: str,
        negative_prompt: str,
        ref_image: Image.Image | None,
        width: int,
        height: int,
        seed: int,
        panel_meta: dict[str, Any] | None = None,
    ) -> Image.Image:
        meta = panel_meta or {}
        panel_id = str(meta.get("panel_id", "panel"))
        mode = str(meta.get("mode", "scene_only"))
        shot_type = str(meta.get("shot_type", ""))
        chars = meta.get("characters_present", [])

        bg_base, accent = self.MODE_PALETTES.get(mode, ((48, 48, 54), (210, 210, 220)))
        digest = hashlib.sha256(f"{panel_id}:{seed}:{prompt}".encode("utf-8")).digest()
        bg = (
            min(255, bg_base[0] + digest[0] % 24),
            min(255, bg_base[1] + digest[1] % 24),
            min(255, bg_base[2] + digest[2] % 24),
        )

        img = Image.new("RGB", (width, height), bg)
        draw = ImageDraw.Draw(img)

        # Manga halftone-like subtle grid lines
        step = 48
        grid_color = (bg[0] + 14, bg[1] + 14, bg[2] + 14)
        for x in range(0, width, step):
            draw.line([(x, 0), (x, height)], fill=grid_color, width=1)
        for y in range(0, height, step):
            draw.line([(0, y), (width, y)], fill=grid_color, width=1)

        # If a reference image was supplied (single or stitched multi-char), paste a thumbnail preview
        if ref_image is not None:
            thumb = ref_image.copy()
            thumb.thumbnail((width // 3, height // 3), Image.Resampling.LANCZOS)
            tx = width - thumb.width - 28
            ty = height - thumb.height - 28
            draw.rectangle(
                [tx - 4, ty - 4, tx + thumb.width + 4, ty + thumb.height + 4],
                outline=accent,
                width=3,
            )
            img.paste(thumb, (tx, ty))

        # Inner frame and debug metadata overlay
        draw.rectangle([14, 14, width - 14, height - 14], outline=accent, width=4)
        font = ImageFont.load_default()
        header = f"[MOCK] {panel_id} | {mode} | seed={seed} | {width}x{height}"
        lines = [
            header,
            f"Shot: {shot_type}",
            f"Chars: {', '.join(chars) if chars else '(none)'}",
            "",
            *textwrap.wrap(prompt, width=max(32, width // 14))[:6],
        ]
        y = 32
        for idx, line in enumerate(lines):
            color = accent if idx == 0 else (235, 238, 245)
            draw.text((30, y), line, fill=color, font=font)
            y += 22

        return img


class ConsistencyRenderer:
    """Pure `diffusers` GPU renderer supporting FLUX.1-Kontext and Qwen-Image-Edit."""

    def __init__(
        self,
        model_id: str = "black-forest-labs/FLUX.1-Kontext-dev",
        backend: str = "flux_kontext",
        vram_gb: float | None = None,
        direct_cuda_vram_gb: int = 40,
        guidance_scale: float = 2.5,
        num_inference_steps: int = 28,
    ) -> None:
        import torch

        self.torch = torch
        self.backend = backend
        self.guidance_scale = guidance_scale
        self.num_inference_steps = num_inference_steps

        if vram_gb is None:
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            else:
                vram_gb = 0.0

        self.use_nf4 = 0.0 < vram_gb < direct_cuda_vram_gb
        if self.use_nf4:
            # L4 (22.5GB, native BF16) or <40GB GPUs: full BF16 transformer alone is ~22.2GB and OOMs by ~74MiB.
            # Using 4-bit NF4 weights with native bfloat16 compute on >=20GB GPUs fits in ~10GB with zero NaN.
            from diffusers import BitsAndBytesConfig as DiffusersBitsAndBytesConfig
            from diffusers.quantizers import PipelineQuantizationConfig
            from transformers import BitsAndBytesConfig as TransformersBitsAndBytesConfig

            compute_dtype = torch.bfloat16 if vram_gb >= 20.0 else torch.float16
            dtype_label = "bf16" if compute_dtype == torch.bfloat16 else "fp16"
            if backend == "qwen_image_edit":
                from diffusers import QwenImageEditPipeline

                quant_config = PipelineQuantizationConfig(
                    quant_mapping={
                        "transformer": DiffusersBitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=compute_dtype,
                        ),
                    }
                )
                print(f"[stage3] NF4-quantized mode ({vram_gb:.1f} GB): loading {model_id} in 4-bit NF4 ({dtype_label})...", flush=True)
                self.pipe = QwenImageEditPipeline.from_pretrained(
                    model_id,
                    quantization_config=quant_config,
                    torch_dtype=compute_dtype,
                )
            else:
                from diffusers import FluxKontextPipeline

                quant_config = PipelineQuantizationConfig(
                    quant_mapping={
                        "transformer": DiffusersBitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=compute_dtype,
                        ),
                        "text_encoder_2": TransformersBitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=compute_dtype,
                        ),
                    }
                )
                print(f"[stage3] NF4-quantized mode ({vram_gb:.1f} GB): loading {model_id} in 4-bit NF4 ({dtype_label})...", flush=True)
                self.pipe = FluxKontextPipeline.from_pretrained(
                    model_id,
                    quantization_config=quant_config,
                    torch_dtype=compute_dtype,
                )
            self.pipe.enable_model_cpu_offload()
            if hasattr(self.pipe, "vae") and self.pipe.vae is not None:
                if hasattr(self.pipe.vae, "enable_tiling"):
                    self.pipe.vae.enable_tiling()
                if hasattr(self.pipe.vae, "enable_slicing"):
                    self.pipe.vae.enable_slicing()
        else:
            if backend == "qwen_image_edit":
                from diffusers import QwenImageEditPipeline

                self.pipe = QwenImageEditPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)
            else:
                from diffusers import FluxKontextPipeline

                self.pipe = FluxKontextPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)

            self.pipe.to("cuda")

    def render_panel(
        self,
        prompt: str,
        negative_prompt: str,
        ref_image: Image.Image | None,
        width: int,
        height: int,
        seed: int,
        panel_meta: dict[str, Any] | None = None,
    ) -> Image.Image:
        generator = self.torch.Generator(device="cpu").manual_seed(seed)
        if self.backend == "qwen_image_edit":
            edit_img = ref_image if ref_image is not None else Image.new("RGB", (width, height), (255, 255, 255))
            kwargs: dict[str, Any] = {
                "image": edit_img,
                "prompt": prompt,
                "negative_prompt": negative_prompt or " ",
                "width": width,
                "height": height,
                "true_cfg_scale": max(3.5, self.guidance_scale),
                "num_inference_steps": self.num_inference_steps,
                "generator": generator,
            }
        else:
            kwargs = {
                "prompt": prompt,
                "width": width,
                "height": height,
                "guidance_scale": self.guidance_scale if ref_image is not None else max(3.5, self.guidance_scale),
                "num_inference_steps": self.num_inference_steps,
                "generator": generator,
            }
            if ref_image is not None:
                kwargs["image"] = ref_image

        with self.torch.inference_mode():
            out = self.pipe(**kwargs).images[0]

        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        return out


def _resolve_reference_inputs(
    panel: PanelSpec,
    storyboard: Storyboard,
    project_dir: Path,
    cfg: ProjectConfig,
) -> tuple[list[Path], Image.Image | None]:
    """Return `(hash_dependency_paths, reference_image_or_None)` for a panel."""
    if panel.mode == "scene_only":
        style_ref = storyboard.style_bible.style_reference_image
        if style_ref:
            ref_path = project_dir / style_ref
            if not ref_path.exists():
                raise FileNotFoundError(f"Style reference image not found: {ref_path}")
            with Image.open(ref_path) as im:
                return [ref_path], im.convert("RGB")
        return [], None

    anchor_paths: list[Path] = []
    for cid in panel.characters_present:
        char = storyboard.characters[cid]
        rel_anchor = (
            char.anchor_overrides.get(panel.style_override, char.anchor_image)
            if panel.style_override
            else char.anchor_image
        )
        anchor_paths.append(project_dir / rel_anchor)
    for path in anchor_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing character anchor image for panel '{panel.panel_id}': {path}. "
                "Run stage2_anchors first."
            )

    if panel.mode == "single_char_edit":
        with Image.open(anchor_paths[0]) as im:
            return anchor_paths, im.convert("RGB")

    # multi_char_edit: stitch anchors horizontally in memory
    stitched = stitch_references(
        anchor_paths,
        target_h=cfg.renderer.ref_stitch_target_h,
        gap=cfg.renderer.ref_stitch_gap_px,
    )
    return anchor_paths, stitched


def _reload_checkpoint_safe(
    manifest_path: Path,
    project_id: str,
    retries: int = 5,
) -> CheckpointManager:
    """Reload manifest with brief retry in case an orchestrator is uploading concurrently."""
    for attempt in range(retries):
        try:
            return CheckpointManager(manifest_path, project_id=project_id)
        except (json.JSONDecodeError, OSError):
            if attempt == retries - 1:
                raise
            time.sleep(0.25)
    return CheckpointManager(manifest_path, project_id=project_id)


def run_stage3(
    project: str,
    workspace: str | Path | None = None,
    config_path: str | Path | None = None,
    mock: bool = False,
    panels_filter: list[str] | None = None,
    retry_failed: bool = False,
    max_minutes: float | None = None,
    allow_unlocked: bool = False,
    renderer_override: PanelRenderer | None = None,
    order: Literal["forward", "reverse"] = "forward",
    stop_sentinel: str | Path | None = None,
    emit_events: bool = False,
) -> RenderStats:
    """Run Stage 3 panel rendering with idempotent checkpointing and runtime safety limit."""
    cfg = load_config(config_path)
    paths = resolve_project_paths(project, cfg, workspace)
    paths.ensure_dirs()

    if not paths.storyboard_path.exists():
        raise FileNotFoundError(
            f"storyboard.json not found at {paths.storyboard_path}. Run stage1_script first."
        )

    storyboard = Storyboard.model_validate(
        json.loads(paths.storyboard_path.read_text(encoding="utf-8"))
    )

    # Human approval gate check: ensure referenced characters are locked unless explicitly bypassed
    if cfg.renderer.require_locked_anchors and not allow_unlocked:
        referenced_chars = {
            cid for _, panel in storyboard.iter_panels() for cid in panel.characters_present
        }
        unlocked = [
            cid for cid in sorted(referenced_chars) if not storyboard.characters[cid].locked
        ]
        if unlocked:
            raise RuntimeError(
                f"Unlocked characters detected: {unlocked}. Approve anchors in Stage 2 "
                "(`python -m src.stage2_anchors --project <id> --lock-all`) or pass --allow-unlocked."
            )

    checkpoint = _reload_checkpoint_safe(paths.manifest_path, project_id=storyboard.project_id)
    target_ids: set[str] | None = None
    if panels_filter:
        target_ids = set(panels_filter)
    elif retry_failed:
        target_ids = set(checkpoint.failed_panel_ids())

    budget_minutes = max_minutes if max_minutes is not None else float(cfg.renderer.max_runtime_minutes)
    sentinel_path = Path(stop_sentinel) if stop_sentinel else None
    start_time = time.monotonic()
    stats = RenderStats()

    # Lazy-init renderer only when at least one panel actually requires rendering
    renderer: PanelRenderer | None = renderer_override

    ordered_panels = list(storyboard.iter_panels())
    if order == "reverse":
        ordered_panels.reverse()

    for _, panel in ordered_panels:
        if target_ids is not None and panel.panel_id not in target_ids:
            continue

        if sentinel_path is not None and sentinel_path.exists():
            print(f"[stage3] GRACEFUL_STOP sentinel detected before {panel.panel_id}.", flush=True)
            stats.graceful_stopped = True
            break

        elapsed_min = (time.monotonic() - start_time) / 60.0
        if budget_minutes > 0 and elapsed_min >= budget_minutes:
            print(
                f"[stage3] Runtime budget reached ({elapsed_min:.1f} >= {budget_minutes:.1f} min). "
                "Stopping gracefully so progress is preserved.",
                flush=True,
            )
            stats.timed_out = True
            break

        # Re-read manifest so concurrent orchestrator handoff updates are respected
        if paths.manifest_path.exists():
            checkpoint = _reload_checkpoint_safe(paths.manifest_path, project_id=storyboard.project_id)

        output_path = paths.panels_dir / f"{panel.panel_id}.png"
        width, height = storyboard.get_panel_size(panel)
        pos_prompt, neg_prompt = build_panel_prompt(panel, storyboard)

        try:
            anchor_paths, ref_image = _resolve_reference_inputs(
                panel, storyboard, paths.project_dir, cfg
            )
            hash_payload = {
                "backend": "mock" if mock else cfg.renderer.backend,
                "model_id": "mock" if mock else cfg.renderer.model_id,
                "mode": panel.mode,
                "prompt": pos_prompt,
                "negative_prompt": neg_prompt,
                "width": width,
                "height": height,
                "seed": panel.seed,
                "characters_present": panel.characters_present,
            }
            content_hash = compute_panel_hash(hash_payload, anchor_paths)

            # In distributed Colab CLI mode, local orchestrator may mark a panel done in manifest
            # even when the remote VM doesn't have the previously downloaded PNG locally.
            rec = checkpoint.state["panels"].get(panel.panel_id)
            remote_skip = (
                emit_events
                and rec is not None
                and rec.get("status") == "done"
                and rec.get("hash") == content_hash
            )
            if remote_skip or checkpoint.should_skip(panel.panel_id, content_hash, output_path):
                print(f"[stage3] SKIP {panel.panel_id} (unchanged hash={content_hash})", flush=True)
                stats.skipped += 1
                continue

            if renderer is None:
                if mock:
                    renderer = MockPanelRenderer()
                else:
                    renderer = ConsistencyRenderer(
                        model_id=cfg.renderer.model_id,
                        backend=cfg.renderer.backend,
                        direct_cuda_vram_gb=cfg.renderer.direct_cuda_vram_gb,
                        guidance_scale=cfg.renderer.guidance_scale,
                        num_inference_steps=cfg.renderer.num_inference_steps,
                    )

            print(
                f"[stage3] RENDER {panel.panel_id} ({panel.mode}, {width}x{height}, "
                f"seed={panel.seed}, hash={content_hash})...",
                flush=True,
            )
            image = renderer.render_panel(
                prompt=pos_prompt,
                negative_prompt=neg_prompt,
                ref_image=ref_image,
                width=width,
                height=height,
                seed=panel.seed,
                panel_meta={
                    "panel_id": panel.panel_id,
                    "mode": panel.mode,
                    "shot_type": panel.shot_type,
                    "characters_present": panel.characters_present,
                },
            )
            if not mock:
                extrema = image.convert("L").getextrema()
                if extrema[1] - extrema[0] < 4:
                    raise RuntimeError(
                        f"Rendered image is blank/solid (luminance extrema={extrema}); likely fp16 NaN overflow."
                    )
            atomic_save_image(output_path, image)
            checkpoint.mark_done(panel.panel_id, content_hash, output_path)
            stats.rendered += 1
            print(f"[stage3] DONE {panel.panel_id} -> {output_path.name}", flush=True)

            if emit_events:
                event = {
                    "panel_id": panel.panel_id,
                    "hash": content_hash,
                    "remote_path": str(output_path),
                    "file": output_path.name,
                }
                print(f"@@PANEL_DONE@@ {json.dumps(event, ensure_ascii=False)}", flush=True)

            if sentinel_path is not None and sentinel_path.exists():
                print(f"[stage3] GRACEFUL_STOP sentinel detected after {panel.panel_id}.", flush=True)
                stats.graceful_stopped = True
                break

        except Exception as exc:
            print(f"[stage3] FAILED {panel.panel_id}: {exc}", flush=True)
            checkpoint.mark_failed(panel.panel_id, str(exc))
            stats.failed += 1
            gc.collect()

    print(
        f"[stage3] Summary: rendered={stats.rendered}, skipped={stats.skipped}, "
        f"failed={stats.failed}, timed_out={stats.timed_out}, "
        f"graceful_stopped={stats.graceful_stopped}",
        flush=True,
    )
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3: Consistency Panel Rendering Engine")
    parser.add_argument("--project", required=True, help="Project/chapter folder name, e.g. ch01")
    parser.add_argument("--workspace", default=None, help="Override workspace root directory")
    parser.add_argument("--config", default=None, help="Path to project.yaml")
    parser.add_argument("--mock", action="store_true", help="Use CPU Pillow mock renderer")
    parser.add_argument("--panels", nargs="+", default=None, help="Render only specific panel IDs")
    parser.add_argument("--retry-failed", action="store_true", help="Retry only panels marked failed in manifest")
    parser.add_argument("--max-minutes", type=float, default=None, help="Runtime budget in minutes")
    parser.add_argument(
        "--allow-unlocked",
        action="store_true",
        help="Allow rendering even if some characters still have locked=false",
    )
    parser.add_argument(
        "--order",
        choices=("forward", "reverse"),
        default="forward",
        help="Panel iteration order (used for zero-collision L4->A100/G4 handoff)",
    )
    parser.add_argument(
        "--stop-sentinel",
        default=None,
        help="File path that signals graceful exit after the current panel finishes",
    )
    parser.add_argument(
        "--emit-events",
        action="store_true",
        help="Emit structured @@PANEL_DONE@@ JSON lines for live Colab CLI streaming",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_stage3(
        project=args.project,
        workspace=args.workspace,
        config_path=args.config,
        mock=args.mock,
        panels_filter=args.panels,
        retry_failed=args.retry_failed,
        max_minutes=args.max_minutes,
        allow_unlocked=args.allow_unlocked,
        order=args.order,
        stop_sentinel=args.stop_sentinel,
        emit_events=args.emit_events,
    )


if __name__ == "__main__":
    main()
