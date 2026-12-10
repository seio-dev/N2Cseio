"""Configuration loading and workspace path management."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "project.yaml"


@dataclass
class WorkspaceConfig:
    local_root: str = "workspace"
    colab_root: str = "/content/drive/MyDrive/novel2comic_workspace"
    hf_cache_subdir: str = "hf_cache"
    projects_subdir: str = "projects"


@dataclass
class LLMConfig:
    provider: str = "gemini"
    model: str = "gemini-2.5-pro"
    temperature: float = 0.4
    max_retries: int = 3
    storyboard_prompt_path: str = "configs/prompts/stage1_storyboard.md"
    style_guidelines_path: str = "configs/prompts/style_guidelines.md"


@dataclass
class RendererConfig:
    backend: str = "flux_kontext"
    model_id: str = "black-forest-labs/FLUX.1-Kontext-dev"
    anchor_model_id: str = "black-forest-labs/FLUX.1-Kontext-dev"
    direct_cuda_vram_gb: int = 40
    guidance_scale: float = 2.5
    num_inference_steps: int = 28
    anchor_width: int = 768
    anchor_height: int = 1024
    ref_stitch_target_h: int = 768
    ref_stitch_gap_px: int = 16
    max_runtime_minutes: int = 90
    require_locked_anchors: bool = True


@dataclass
class ComposerConfig:
    page_width: int = 1400
    page_height: int = 2000
    margin_px: int = 48
    gutter_px: int = 24
    border_width_px: int = 4
    background_color: tuple[int, int, int] = (255, 255, 255)
    border_color: tuple[int, int, int] = (20, 20, 20)
    font_size: int = 26
    narration_font_size: int = 24
    line_spacing: int = 8
    bubble_padding_x: int = 18
    bubble_padding_y: int = 12
    font_candidates: list[str] = field(default_factory=list)
    export_pdf: bool = True


@dataclass
class ProjectConfig:
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    renderer: RendererConfig = field(default_factory=RendererConfig)
    composer: ComposerConfig = field(default_factory=ComposerConfig)


@dataclass
class ProjectPaths:
    """Resolved workspace and chapter asset paths (local or Google Drive)."""

    workspace_root: Path
    project_name: str
    hf_cache_dir: Path
    project_dir: Path
    novel_path: Path
    storyboard_path: Path
    manifest_path: Path
    anchors_dir: Path
    panels_dir: Path
    pages_dir: Path

    def ensure_dirs(self) -> None:
        for directory in (
            self.workspace_root,
            self.hf_cache_dir,
            self.project_dir,
            self.anchors_dir,
            self.panels_dir,
            self.pages_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def _merge_dataclass(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
    filtered = {}
    for key, val in raw.items():
        if key in valid_keys:
            if key in ("background_color", "border_color") and isinstance(val, list):
                filtered[key] = tuple(val)
            else:
                filtered[key] = val
    return cls(**filtered)


def load_config(config_path: str | Path | None = None) -> ProjectConfig:
    """Load `configs/project.yaml` into a typed `ProjectConfig`."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return ProjectConfig()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ProjectConfig(
        workspace=_merge_dataclass(WorkspaceConfig, raw.get("workspace")),
        llm=_merge_dataclass(LLMConfig, raw.get("llm")),
        renderer=_merge_dataclass(RendererConfig, raw.get("renderer")),
        composer=_merge_dataclass(ComposerConfig, raw.get("composer")),
    )


def resolve_workspace_root(
    config: ProjectConfig,
    workspace_override: str | Path | None = None,
) -> Path:
    """Determine workspace root: CLI arg > env var > Colab Drive (if mounted) > local_root."""
    if workspace_override:
        return Path(workspace_override).expanduser().resolve()

    env_ws = os.environ.get("NOVEL2COMIC_WORKSPACE")
    if env_ws:
        return Path(env_ws).expanduser().resolve()

    colab_drive = Path("/content/drive/MyDrive")
    if colab_drive.exists():
        return Path(config.workspace.colab_root)

    local_root = Path(config.workspace.local_root)
    if not local_root.is_absolute():
        local_root = (REPO_ROOT / local_root).resolve()
    return local_root


def resolve_project_paths(
    project_name: str,
    config: ProjectConfig | None = None,
    workspace_override: str | Path | None = None,
) -> ProjectPaths:
    """Build standard Drive/local directory layout for a chapter project (e.g. `ch01`)."""
    cfg = config or load_config()
    ws_root = resolve_workspace_root(cfg, workspace_override)
    hf_cache_dir = ws_root / cfg.workspace.hf_cache_subdir
    project_dir = ws_root / cfg.workspace.projects_subdir / project_name
    return ProjectPaths(
        workspace_root=ws_root,
        project_name=project_name,
        hf_cache_dir=hf_cache_dir,
        project_dir=project_dir,
        novel_path=project_dir / f"novel_{project_name}.txt",
        storyboard_path=project_dir / "storyboard.json",
        manifest_path=project_dir / "manifest.json",
        anchors_dir=project_dir / "anchors",
        panels_dir=project_dir / "panels",
        pages_dir=project_dir / "pages",
    )
