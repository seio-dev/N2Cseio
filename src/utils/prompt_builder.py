"""Deterministic prompt assembly for character anchors and storyboard panels."""

from __future__ import annotations

from src.schemas import CharacterSpec, PanelSpec, Storyboard

REQUIRED_NEGATIVE_TOKENS = ("speech bubble", "text")


def ensure_safe_negative_prompt(negative_prompt: str) -> str:
    """Guarantee that speech bubbles and garbled text remain suppressed in negative prompt."""
    lower = negative_prompt.lower()
    missing = [tok for tok in REQUIRED_NEGATIVE_TOKENS if tok not in lower]
    if not missing:
        return negative_prompt.strip()
    base = negative_prompt.strip().rstrip(",")
    suffix = ", ".join(missing)
    return f"{base}, {suffix}" if base else suffix


def build_anchor_prompt(character: CharacterSpec, storyboard: Storyboard) -> tuple[str, str]:
    """Build positive and negative prompts for Stage 2 character anchor generation."""
    positive = (
        "Character reference sheet, front three-quarter upper body portrait, "
        "clean neutral white background, crisp studio lighting, neutral expressive pose, "
        f"{character.visual_tags}, {storyboard.style_bible.global_style_prompt}"
    )
    negative = ensure_safe_negative_prompt(storyboard.style_bible.negative_prompt)
    return positive, negative


def build_panel_prompt(panel: PanelSpec, storyboard: Storyboard) -> tuple[str, str]:
    """Assemble final panel prompt from global style bible, character visual tags, and shot spec."""
    parts: list[str] = [
        storyboard.style_bible.global_style_prompt,
        panel.shot_type,
        panel.prompt,
    ]

    if panel.mode == "single_char_edit":
        char_id = panel.characters_present[0]
        char = storyboard.characters[char_id]
        parts.append(f"Character details: {char.visual_tags}")
    elif panel.mode == "multi_char_edit":
        positions = ["left", "right"] + [f"slot_{i + 1}" for i in range(2, len(panel.characters_present))]
        descriptions = []
        for pos, char_id in zip(positions, panel.characters_present):
            char = storyboard.characters[char_id]
            descriptions.append(f"character on the {pos}: {char.visual_tags}")
        parts.append("Reference mapping: " + "; ".join(descriptions))

    positive = ". ".join(p.strip().rstrip(".") for p in parts if p and p.strip())
    negative = ensure_safe_negative_prompt(storyboard.style_bible.negative_prompt)
    return positive, negative
