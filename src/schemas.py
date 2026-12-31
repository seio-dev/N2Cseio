"""Pydantic v2 schemas for storyboard validation and checkpoint manifest state."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PanelMode = Literal["scene_only", "single_char_edit", "multi_char_edit"]
DialoguePosition = Literal[
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
    "top_center",
    "bottom_center",
]
DialogueStyle = Literal["speech", "narration", "thought", "shout"]
LayoutTemplate = Literal[
    "3_row_standard",
    "2_row_even",
    "4_panel_grid",
    "2_top_1_bottom",
    "1_top_2_bottom",
    "splash_full",
]
PanelStatus = Literal["done", "failed"]

SPECIAL_SPEAKERS = frozenset({"narration", "sfx"})


class DialogueItem(BaseModel):
    """Single dialogue bubble or narration caption rendered during Stage 4."""

    model_config = ConfigDict(extra="forbid")

    speaker: str = Field(..., min_length=1, description="Character ID, 'narration', or 'sfx'")
    text: str = Field(..., min_length=1, description="Dialogue text (e.g. Traditional Chinese)")
    position: DialoguePosition = Field(default="top_right")
    style: DialogueStyle | None = Field(
        default=None,
        description="Visual bubble style; defaults to 'narration' if speaker=='narration', else 'speech'",
    )

    @model_validator(mode="after")
    def infer_default_style(self) -> DialogueItem:
        if self.style is None:
            self.style = "narration" if self.speaker == "narration" else "speech"
        return self


class PanelSpec(BaseModel):
    """Single comic panel specification inside a page."""

    model_config = ConfigDict(extra="forbid")

    panel_id: str = Field(..., min_length=1, pattern=r"^[a-zA-Z0-9_-]+$")
    aspect: str = Field(..., min_length=1, description="Key inside style_bible.aspect_ratios")
    mode: PanelMode
    characters_present: list[str] = Field(default_factory=list)
    shot_type: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    seed: int = Field(..., ge=0)
    style_override: str | None = Field(
        default=None,
        description="Optional preset key in style_bible.style_presets (or literal style prompt) overriding global_style_prompt for this panel",
    )
    dialogues: list[DialogueItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_mode_matches_characters(self) -> PanelSpec:
        count = len(self.characters_present)
        if self.mode == "scene_only" and count != 0:
            raise ValueError(
                f"Panel '{self.panel_id}' has mode='scene_only' but characters_present={self.characters_present}"
            )
        if self.mode == "single_char_edit" and count != 1:
            raise ValueError(
                f"Panel '{self.panel_id}' has mode='single_char_edit' but requires exactly 1 character, got {count}"
            )
        if self.mode == "multi_char_edit" and count < 2:
            raise ValueError(
                f"Panel '{self.panel_id}' has mode='multi_char_edit' but requires >= 2 characters, got {count}"
            )
        if len(set(self.characters_present)) != count:
            raise ValueError(
                f"Panel '{self.panel_id}' contains duplicate character IDs: {self.characters_present}"
            )
        return self


class PageSpec(BaseModel):
    """Comic page containing ordered panels and a layout template."""

    model_config = ConfigDict(extra="forbid")

    page_num: int = Field(..., ge=1)
    layout_template: LayoutTemplate = Field(default="3_row_standard")
    panels: list[PanelSpec] = Field(..., min_length=1)


class CharacterSpec(BaseModel):
    """Fixed character identity and reference anchor metadata."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    visual_tags: str = Field(..., min_length=1)
    anchor_image: str = Field(..., min_length=1, description="Path relative to project directory")
    anchor_overrides: dict[str, str] = Field(
        default_factory=dict,
        description="Optional map of style_override key -> alternate anchor image path (e.g. {'gekiga_gag': 'anchors/leeway_gekiga.png'})",
    )
    seed: int = Field(..., ge=0)
    locked: bool = Field(default=False)


class StyleBible(BaseModel):
    """Global art style constants shared across every anchor and panel."""

    model_config = ConfigDict(extra="forbid")

    global_style_prompt: str = Field(..., min_length=1)
    style_presets: dict[str, str] = Field(
        default_factory=dict,
        description="Named per-panel style overrides (e.g. 'gekiga_gag' for dramatic comedy close-ups)",
    )
    negative_prompt: str = Field(
        default="3d render, photorealistic, blurry, deformed hands, watermark, speech bubble, text"
    )
    aspect_ratios: dict[str, tuple[int, int]] = Field(
        default_factory=lambda: {
            "wide": (1280, 768),
            "square": (1024, 1024),
            "tall": (768, 1280),
        }
    )
    style_reference_image: str | None = Field(
        default=None,
        description="Optional relative path to a style palette reference image for scene_only panels",
    )

    @field_validator("aspect_ratios")
    @classmethod
    def validate_aspect_ratios(cls, value: dict[str, tuple[int, int]]) -> dict[str, tuple[int, int]]:
        if not value:
            raise ValueError("aspect_ratios must define at least one aspect key")
        for key, (w, h) in value.items():
            if w < 64 or h < 64:
                raise ValueError(f"Aspect '{key}' has invalid dimensions ({w}, {h}); both must be >= 64")
        return value


class Storyboard(BaseModel):
    """Root validated storyboard document (`storyboard.json`)."""

    model_config = ConfigDict(extra="forbid")

    project_id: str = Field(..., min_length=1)
    style_bible: StyleBible
    characters: dict[str, CharacterSpec] = Field(default_factory=dict)
    pages: list[PageSpec] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_cross_references(self) -> Storyboard:
        seen_panel_ids: set[str] = set()
        seen_page_nums: set[int] = set()
        valid_chars = set(self.characters.keys())
        valid_aspects = set(self.style_bible.aspect_ratios.keys())

        for page in self.pages:
            if page.page_num in seen_page_nums:
                raise ValueError(f"Duplicate page_num: {page.page_num}")
            seen_page_nums.add(page.page_num)

            for panel in page.panels:
                if panel.panel_id in seen_panel_ids:
                    raise ValueError(f"Duplicate panel_id: '{panel.panel_id}'")
                seen_panel_ids.add(panel.panel_id)

                if panel.aspect not in valid_aspects:
                    raise ValueError(
                        f"Panel '{panel.panel_id}' references unknown aspect '{panel.aspect}'. "
                        f"Defined aspects: {sorted(valid_aspects)}"
                    )

                for char_id in panel.characters_present:
                    if char_id not in valid_chars:
                        raise ValueError(
                            f"Panel '{panel.panel_id}' references undefined character '{char_id}'. "
                            f"Defined characters: {sorted(valid_chars)}"
                        )

                for dlg in panel.dialogues:
                    if dlg.speaker not in SPECIAL_SPEAKERS and dlg.speaker not in valid_chars:
                        raise ValueError(
                            f"Panel '{panel.panel_id}' dialogue references undefined speaker '{dlg.speaker}'"
                        )

        return self

    def iter_panels(self) -> Iterator[tuple[PageSpec, PanelSpec]]:
        """Yield `(page, panel)` pairs in reading order."""
        for page in sorted(self.pages, key=lambda p: p.page_num):
            for panel in page.panels:
                yield page, panel

    def get_panel_size(self, panel: PanelSpec) -> tuple[int, int]:
        """Return `(width, height)` for a panel from `style_bible.aspect_ratios`."""
        return self.style_bible.aspect_ratios[panel.aspect]


class ManifestPanelRecord(BaseModel):
    """Per-panel status record stored inside `manifest.json`."""

    model_config = ConfigDict(extra="allow")

    status: PanelStatus
    hash: str | None = None
    file: str | None = None
    retries: int = 0
    error: str | None = None
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ManifestState(BaseModel):
    """Checkpoint ledger (`manifest.json`) for resumable rendering."""

    model_config = ConfigDict(extra="allow")

    version: int = 1
    project_id: str | None = None
    panels: dict[str, ManifestPanelRecord] = Field(default_factory=dict)
