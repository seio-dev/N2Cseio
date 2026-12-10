"""Stage 2: Generate and lock Character Reference Sheets (anchors/<char_id>.png).

Human-in-the-loop quality gate:
- Generates front/upper-body character sheets for unlocked characters.
- Supports single-character re-rolling via `--character <id> --seed <int>`.
- Supports locking approved anchors via `--lock <id>` or `--lock-all`.
- Supports `--mock` mode on local CPU using Pillow for zero-GPU pipeline testing.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import textwrap
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageDraw, ImageFont

from src.config import ProjectConfig, load_config, resolve_project_paths
from src.schemas import CharacterSpec, Storyboard
from src.utils.checkpoint import atomic_save_image, atomic_save_json
from src.utils.prompt_builder import build_anchor_prompt


class AnchorGenerator(Protocol):
    def generate(
        self,
        char_id: str,
        character: CharacterSpec,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        seed: int,
    ) -> Image.Image: ...


class MockAnchorGenerator:
    """CPU-only placeholder character sheet renderer for local verification."""

    def generate(
        self,
        char_id: str,
        character: CharacterSpec,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        seed: int,
    ) -> Image.Image:
        digest = hashlib.sha256(f"{char_id}:{seed}:{character.visual_tags}".encode("utf-8")).digest()
        accent = (70 + digest[0] % 120, 70 + digest[1] % 120, 90 + digest[2] % 120)

        img = Image.new("RGB", (width, height), (248, 248, 250))
        draw = ImageDraw.Draw(img)

        # Clean studio border & silhouette placeholder
        draw.rectangle([16, 16, width - 16, height - 16], outline=accent, width=6)
        cx = width // 2
        head_r = min(width, height) // 7
        head_cy = int(height * 0.30)
        draw.ellipse(
            [cx - head_r, head_cy - head_r, cx + head_r, head_cy + head_r],
            fill=accent,
            outline=(30, 30, 35),
            width=4,
        )
        # Shoulders / torso block
        torso_top = head_cy + head_r + 12
        torso_w = int(width * 0.52)
        draw.rounded_rectangle(
            [cx - torso_w // 2, torso_top, cx + torso_w // 2, int(height * 0.72)],
            radius=48,
            fill=(accent[0] // 2 + 40, accent[1] // 2 + 40, accent[2] // 2 + 40),
            outline=(30, 30, 35),
            width=4,
        )

        font = ImageFont.load_default()
        label_lines = [
            f"ANCHOR SHEET: {char_id}",
            f"Seed: {seed}",
            "-" * 34,
            *textwrap.wrap(character.visual_tags, width=42)[:4],
        ]
        y = int(height * 0.76)
        for line in label_lines:
            draw.text((36, y), line, fill=(25, 25, 30), font=font)
            y += 22

        return img


class DiffusersAnchorGenerator:
    """Real GPU anchor generator supporting FLUX.1-Kontext or Qwen-Image-Edit."""

    def __init__(self, cfg: ProjectConfig) -> None:
        import torch

        self.cfg = cfg
        self.torch = torch
        vram_gb = 0.0
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)

        backend = cfg.renderer.backend
        model_id = cfg.renderer.anchor_model_id or cfg.renderer.model_id

        if backend == "qwen_image_edit":
            from diffusers import QwenImageEditPipeline

            self.pipe = QwenImageEditPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)
        else:
            from diffusers import FluxKontextPipeline

            self.pipe = FluxKontextPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)

        if vram_gb >= cfg.renderer.direct_cuda_vram_gb:
            self.pipe.to("cuda")
        else:
            self.pipe.enable_model_cpu_offload()

    def generate(
        self,
        char_id: str,
        character: CharacterSpec,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        seed: int,
    ) -> Image.Image:
        generator = self.torch.Generator(device="cpu").manual_seed(seed)
        kwargs = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "guidance_scale": self.cfg.renderer.guidance_scale,
            "num_inference_steps": self.cfg.renderer.num_inference_steps,
            "generator": generator,
        }
        if self.cfg.renderer.backend == "qwen_image_edit":
            kwargs["negative_prompt"] = negative_prompt

        with self.torch.inference_mode():
            out = self.pipe(**kwargs).images[0]

        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        return out


def run_stage2(
    project: str,
    workspace: str | Path | None = None,
    config_path: str | Path | None = None,
    mock: bool = False,
    character: str | None = None,
    seed_override: int | None = None,
    lock_ids: list[str] | None = None,
    lock_all: bool = False,
    force: bool = False,
) -> dict[str, Path]:
    """Generate character anchor images and optionally lock them in storyboard.json."""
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
    storyboard_modified = False

    if character and character not in storyboard.characters:
        raise ValueError(
            f"Unknown character '{character}'. Available: {sorted(storyboard.characters.keys())}"
        )

    if seed_override is not None:
        if not character:
            raise ValueError("--seed requires --character to specify which character to re-roll.")
        storyboard.characters[character].seed = seed_override
        storyboard.characters[character].locked = False
        storyboard_modified = True

    targets = [character] if character else list(storyboard.characters.keys())

    # Identify which targets actually need generation before loading heavy GPU weights
    to_generate: list[str] = []
    for cid in targets:
        spec = storyboard.characters[cid]
        out_path = paths.project_dir / spec.anchor_image
        if spec.locked and out_path.exists() and not force:
            print(f"[stage2] Skipping locked character '{cid}' ({out_path.name}).")
            continue
        if out_path.exists() and not force and seed_override is None and character is None:
            print(
                f"[stage2] Anchor already exists for unlocked character '{cid}' ({out_path.name}); "
                "pass --force or --seed to regenerate, or --lock to approve."
            )
            continue
        to_generate.append(cid)

    generated: dict[str, Path] = {}
    if to_generate:
        generator: AnchorGenerator = (
            MockAnchorGenerator() if mock else DiffusersAnchorGenerator(cfg)
        )
        for cid in to_generate:
            spec = storyboard.characters[cid]
            out_path = paths.project_dir / spec.anchor_image
            pos_prompt, neg_prompt = build_anchor_prompt(spec, storyboard)
            print(
                f"[stage2] Generating anchor '{cid}' (seed={spec.seed}, "
                f"{cfg.renderer.anchor_width}x{cfg.renderer.anchor_height}, mock={mock})..."
            )
            img = generator.generate(
                char_id=cid,
                character=spec,
                prompt=pos_prompt,
                negative_prompt=neg_prompt,
                width=cfg.renderer.anchor_width,
                height=cfg.renderer.anchor_height,
                seed=spec.seed,
            )
            atomic_save_image(out_path, img)
            generated[cid] = out_path
            print(f"[stage2] Saved anchor -> {out_path}")

    # Apply lock flags after generation succeeds
    if lock_all:
        for cid, spec in storyboard.characters.items():
            out_path = paths.project_dir / spec.anchor_image
            if not out_path.exists():
                raise FileNotFoundError(
                    f"Cannot lock '{cid}' because anchor image does not exist: {out_path}"
                )
            spec.locked = True
            storyboard_modified = True
    elif lock_ids:
        for cid in lock_ids:
            if cid not in storyboard.characters:
                raise ValueError(f"Cannot lock unknown character '{cid}'")
            out_path = paths.project_dir / storyboard.characters[cid].anchor_image
            if not out_path.exists():
                raise FileNotFoundError(
                    f"Cannot lock '{cid}' because anchor image does not exist: {out_path}"
                )
            storyboard.characters[cid].locked = True
            storyboard_modified = True

    if storyboard_modified:
        atomic_save_json(paths.storyboard_path, storyboard.model_dump(mode="json"))
        print(f"[stage2] Updated storyboard metadata -> {paths.storyboard_path}")

    return generated


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2: Character Anchor Sheet Generation")
    parser.add_argument("--project", required=True, help="Project/chapter folder name, e.g. ch01")
    parser.add_argument("--workspace", default=None, help="Override workspace root directory")
    parser.add_argument("--config", default=None, help="Path to project.yaml")
    parser.add_argument("--mock", action="store_true", help="Generate CPU placeholder anchor sheets")
    parser.add_argument("--character", default=None, help="Target a single character ID")
    parser.add_argument("--seed", type=int, default=None, help="Override seed for --character")
    parser.add_argument("--lock", nargs="+", default=None, help="Lock one or more approved character IDs")
    parser.add_argument("--lock-all", action="store_true", help="Lock all characters whose anchors exist")
    parser.add_argument("--force", action="store_true", help="Regenerate even if anchor already exists")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_stage2(
        project=args.project,
        workspace=args.workspace,
        config_path=args.config,
        mock=args.mock,
        character=args.character,
        seed_override=args.seed,
        lock_ids=args.lock,
        lock_all=args.lock_all,
        force=args.force,
    )


if __name__ == "__main__":
    main()
