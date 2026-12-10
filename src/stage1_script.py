"""Stage 1: Convert a novel chapter into a strictly Pydantic-validated storyboard.json.

Runs on local CPU (Antigravity) — zero Colab GPU usage.
Supports `--mock` mode for local pipeline verification without LLM API calls,
`--validate-only` to validate a hand-edited storyboard.json, and live LLM providers
(`gemini` via `google-genai`, `openai` via OpenAI-compatible SDK).
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.config import ProjectConfig, REPO_ROOT, load_config, resolve_project_paths
from src.schemas import Storyboard
from src.utils.checkpoint import atomic_save_json


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*\n(.*?)\n```\s*$", text, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def build_mock_storyboard(project_id: str, novel_text: str | None = None) -> Storyboard:
    """Create a realistic, schema-valid storyboard matching the Taipei rainy night spec."""
    opening_line = "那場雨從傍晚一路下到凌晨。"
    if novel_text:
        first_non_empty = next((ln.strip() for ln in novel_text.splitlines() if ln.strip()), "")
        if first_non_empty:
            opening_line = first_non_empty[:36]

    payload: dict[str, Any] = {
        "project_id": project_id,
        "style_bible": {
            "global_style_prompt": (
                "Japanese seinen manga style, clean ink lineart, cel shading, "
                "muted atmospheric palette, consistent screen tone"
            ),
            "negative_prompt": (
                "3d render, photorealistic, blurry, deformed hands, "
                "watermark, speech bubble, text"
            ),
            "aspect_ratios": {
                "wide": [1280, 768],
                "square": [1024, 1024],
                "tall": [768, 1280],
            },
        },
        "characters": {
            "lin_chen": {
                "name": "林辰",
                "visual_tags": (
                    "25-year-old East Asian man, messy black short hair, sharp eyes, "
                    "worn dark navy trench coat over grey hoodie"
                ),
                "anchor_image": "anchors/lin_chen.png",
                "seed": 4201,
                "locked": False,
            },
            "su_yan": {
                "name": "蘇言",
                "visual_tags": (
                    "22-year-old East Asian woman, shoulder-length chestnut hair, "
                    "silver rimless glasses, beige knit sweater"
                ),
                "anchor_image": "anchors/su_yan.png",
                "seed": 8832,
                "locked": False,
            },
        },
        "pages": [
            {
                "page_num": 1,
                "layout_template": "3_row_standard",
                "panels": [
                    {
                        "panel_id": "p001_01",
                        "aspect": "wide",
                        "mode": "scene_only",
                        "characters_present": [],
                        "shot_type": "establishing wide shot, high angle",
                        "prompt": (
                            "Rainy night street in Taipei, glowing neon convenience store sign "
                            "reflected on wet asphalt, empty crosswalk"
                        ),
                        "seed": 100101,
                        "dialogues": [
                            {
                                "speaker": "narration",
                                "text": opening_line,
                                "position": "top_left",
                                "style": "narration",
                            }
                        ],
                    },
                    {
                        "panel_id": "p001_02",
                        "aspect": "square",
                        "mode": "single_char_edit",
                        "characters_present": ["lin_chen"],
                        "shot_type": "medium close-up, eye level",
                        "prompt": (
                            "Keep the exact character identity and clothing from the reference image. "
                            "He is standing under a convenience store awning, shaking water off a "
                            "transparent umbrella, tired expression, rainy night background"
                        ),
                        "seed": 100102,
                        "dialogues": [
                            {
                                "speaker": "lin_chen",
                                "text": "又趕不上末班車了嗎……",
                                "position": "top_right",
                                "style": "speech",
                            }
                        ],
                    },
                    {
                        "panel_id": "p001_03",
                        "aspect": "wide",
                        "mode": "multi_char_edit",
                        "characters_present": ["lin_chen", "su_yan"],
                        "shot_type": "over-the-shoulder two-shot",
                        "prompt": (
                            "Keep both characters' exact faces and outfits from the side-by-side "
                            "reference image. The man on the left turns around in surprise as the "
                            "woman on the right hands him a warm canned coffee under fluorescent "
                            "convenience store light"
                        ),
                        "seed": 100103,
                        "dialogues": [
                            {
                                "speaker": "su_yan",
                                "text": "喝點熱的吧。",
                                "position": "top_right",
                                "style": "speech",
                            }
                        ],
                    },
                ],
            }
        ],
    }
    return Storyboard.model_validate(payload)


def _load_system_prompt(cfg: ProjectConfig) -> str:
    prompt_path = REPO_ROOT / cfg.llm.storyboard_prompt_path
    style_path = REPO_ROOT / cfg.llm.style_guidelines_path
    parts: list[str] = []
    if prompt_path.exists():
        parts.append(prompt_path.read_text(encoding="utf-8"))
    if style_path.exists():
        parts.append(style_path.read_text(encoding="utf-8"))
    schema_json = json.dumps(Storyboard.model_json_schema(), ensure_ascii=False, indent=2)
    parts.append(f"# Target Pydantic JSON Schema\n```json\n{schema_json}\n```")
    return "\n\n".join(parts)


def _call_llm_gemini(system_prompt: str, user_prompt: str, cfg: ProjectConfig) -> str:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "google-genai is not installed. Run `pip install google-genai` or use `--mock`."
        ) from exc

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable.")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=cfg.llm.model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=cfg.llm.temperature,
            response_mime_type="application/json",
        ),
    )
    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")
    return response.text


def _call_llm_openai(system_prompt: str, user_prompt: str, cfg: ProjectConfig) -> str:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "openai is not installed. Run `pip install openai` or use `--mock`."
        ) from exc

    client = OpenAI()
    response = client.chat.completions.create(
        model=cfg.llm.model,
        temperature=cfg.llm.temperature,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("OpenAI-compatible endpoint returned an empty response.")
    return content


def generate_storyboard_via_llm(
    project_id: str,
    novel_text: str,
    cfg: ProjectConfig,
) -> Storyboard:
    """Invoke configured LLM with automatic Pydantic validation & error-feedback retries."""
    system_prompt = _load_system_prompt(cfg)
    base_user_prompt = (
        f"project_id: {project_id}\n\n"
        "請將以下小說章節轉換為符合 JSON Schema 的完整分鏡腳本：\n\n"
        f"{novel_text}"
    )

    caller = _call_llm_gemini if cfg.llm.provider == "gemini" else _call_llm_openai
    user_prompt = base_user_prompt
    last_error: Exception | None = None

    for attempt in range(1, cfg.llm.max_retries + 1):
        raw_output = caller(system_prompt, user_prompt, cfg)
        cleaned = _strip_json_fences(raw_output)
        try:
            data = json.loads(cleaned)
            return Storyboard.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as err:
            last_error = err
            print(f"[stage1] Attempt {attempt}/{cfg.llm.max_retries} failed validation: {err}")
            user_prompt = (
                f"{base_user_prompt}\n\n"
                "前一次輸出的 JSON 未通過 Pydantic 驗證，請修正以下錯誤並重新輸出完整合法 JSON：\n"
                f"{err}\n\n前一次輸出：\n{cleaned[:4000]}"
            )

    raise RuntimeError(f"Storyboard generation failed after {cfg.llm.max_retries} retries: {last_error}")


def run_stage1(
    project: str,
    workspace: str | Path | None = None,
    config_path: str | Path | None = None,
    novel_file: str | Path | None = None,
    mock: bool = False,
    validate_only: bool = False,
) -> Storyboard:
    """Execute Stage 1 script breakdown or validation and atomically save storyboard.json."""
    cfg = load_config(config_path)
    paths = resolve_project_paths(project, cfg, workspace)
    paths.ensure_dirs()

    if validate_only:
        if not paths.storyboard_path.exists():
            raise FileNotFoundError(f"storyboard.json not found at {paths.storyboard_path}")
        raw = json.loads(paths.storyboard_path.read_text(encoding="utf-8"))
        sb = Storyboard.model_validate(raw)
        panel_count = sum(len(p.panels) for p in sb.pages)
        print(
            f"[stage1] Validated {paths.storyboard_path}: "
            f"{len(sb.characters)} characters, {len(sb.pages)} pages, {panel_count} panels."
        )
        return sb

    src_novel = Path(novel_file) if novel_file else paths.novel_path
    novel_text: str | None = None
    if src_novel.exists():
        novel_text = src_novel.read_text(encoding="utf-8")
        # Keep a copy inside the workspace project dir for reproducibility
        if src_novel.resolve() != paths.novel_path.resolve():
            paths.novel_path.write_text(novel_text, encoding="utf-8")
    elif not mock:
        raise FileNotFoundError(
            f"Novel file not found: {src_novel}. Place your chapter text there or pass --novel."
        )

    project_id = f"novel_{project}" if not project.startswith("novel_") else project
    if mock:
        storyboard = build_mock_storyboard(project_id=project_id, novel_text=novel_text)
    else:
        assert novel_text is not None
        storyboard = generate_storyboard_via_llm(project_id=project_id, novel_text=novel_text, cfg=cfg)

    atomic_save_json(paths.storyboard_path, storyboard.model_dump(mode="json"))
    panel_count = sum(len(p.panels) for p in storyboard.pages)
    print(
        f"[stage1] Saved validated storyboard to {paths.storyboard_path} "
        f"({len(storyboard.characters)} characters, {len(storyboard.pages)} pages, {panel_count} panels)."
    )
    return storyboard


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1: Novel -> Storyboard JSON")
    parser.add_argument("--project", required=True, help="Project/chapter folder name, e.g. ch01")
    parser.add_argument("--workspace", default=None, help="Override workspace root directory")
    parser.add_argument("--config", default=None, help="Path to project.yaml")
    parser.add_argument("--novel", default=None, help="Path to source novel .txt file")
    parser.add_argument("--mock", action="store_true", help="Generate deterministic mock storyboard locally")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate existing storyboard.json with Pydantic without calling LLM",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_stage1(
        project=args.project,
        workspace=args.workspace,
        config_path=args.config,
        novel_file=args.novel,
        mock=args.mock,
        validate_only=args.validate_only,
    )


if __name__ == "__main__":
    main()
