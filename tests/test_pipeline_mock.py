"""End-to-end zero-GPU mock tests for the novel2comic 4-stage pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from src.schemas import Storyboard
from src.stage1_script import build_mock_storyboard, run_stage1
from src.stage2_anchors import run_stage2
from src.stage3_render import MockPanelRenderer, run_stage3
from src.stage4_compose import compute_panel_slots, run_stage4
from src.utils.checkpoint import CheckpointManager, atomic_save_json
from src.utils.ref_stitcher import stitch_references


def test_storyboard_schema_rejects_inconsistent_modes() -> None:
    sb = build_mock_storyboard("novel_ch01").model_dump(mode="json")

    # 1) single_char_edit with 0 characters -> ValidationError
    bad_mode = json.loads(json.dumps(sb))
    bad_mode["pages"][0]["panels"][1]["characters_present"] = []
    with pytest.raises(ValidationError, match="single_char_edit"):
        Storyboard.model_validate(bad_mode)

    # 2) undefined character reference -> ValidationError
    bad_char = json.loads(json.dumps(sb))
    bad_char["pages"][0]["panels"][1]["characters_present"] = ["ghost_char"]
    with pytest.raises(ValidationError, match="undefined character"):
        Storyboard.model_validate(bad_char)

    # 3) duplicate panel_id -> ValidationError
    dup_panel = json.loads(json.dumps(sb))
    dup_panel["pages"][0]["panels"][1]["panel_id"] = "p001_01"
    with pytest.raises(ValidationError, match="Duplicate panel_id"):
        Storyboard.model_validate(dup_panel)


def test_ref_stitcher_preserves_target_height_and_gap(tmp_path: Path) -> None:
    img_a = tmp_path / "a.png"
    img_b = tmp_path / "b.png"
    Image.new("RGB", (400, 800), (200, 40, 40)).save(img_a)
    Image.new("RGB", (600, 600), (40, 80, 200)).save(img_b)

    stitched = stitch_references([img_a, img_b], target_h=768, gap=16)
    # 400*(768/800)=384, 600*(768/600)=768, plus 16px gap => 1168
    assert stitched.size == (384 + 768 + 16, 768)
    # Check gap center is white background
    assert stitched.getpixel((384 + 8, 100)) == (255, 255, 255)


def test_full_mock_pipeline_and_idempotent_checkpoint(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    novel_src = tmp_path / "novel_ch01.txt"
    novel_src.write_text("那場雨從傍晚一路下到凌晨。\n林辰與蘇言在便利商店外相遇。", encoding="utf-8")

    # Stage 1: Novel -> Storyboard JSON
    storyboard = run_stage1(
        project="ch01",
        workspace=workspace,
        novel_file=novel_src,
        mock=True,
    )
    sb_path = workspace / "projects" / "ch01" / "storyboard.json"
    assert sb_path.exists()
    assert len(storyboard.characters) == 2

    # Stage 3 MUST refuse to run while characters are unlocked
    with pytest.raises(RuntimeError, match="Unlocked characters"):
        run_stage3(project="ch01", workspace=workspace, mock=True)

    # Stage 2: Generate mock character anchors and lock all
    generated = run_stage2(project="ch01", workspace=workspace, mock=True, lock_all=True)
    assert set(generated.keys()) == {"lin_chen", "su_yan"}
    for anchor_path in generated.values():
        assert anchor_path.exists() and anchor_path.stat().st_size > 0

    # Stage 3 (1st run): renders all 3 panels
    stats1 = run_stage3(project="ch01", workspace=workspace, mock=True)
    assert stats1.rendered == 3
    assert stats1.skipped == 0
    assert stats1.failed == 0

    # Stage 3 (2nd run): identical inputs -> 100% skipped via SHA-256 checkpoint
    stats2 = run_stage3(project="ch01", workspace=workspace, mock=True)
    assert stats2.rendered == 0
    assert stats2.skipped == 3
    assert stats2.failed == 0

    # Edit ONLY panel p001_01 prompt -> ONLY p001_01 should re-render
    raw_sb = json.loads(sb_path.read_text(encoding="utf-8"))
    raw_sb["pages"][0]["panels"][0]["prompt"] += ", dramatic thunder clouds overhead"
    atomic_save_json(sb_path, raw_sb)

    stats3 = run_stage3(project="ch01", workspace=workspace, mock=True)
    assert stats3.rendered == 1
    assert stats3.skipped == 2
    assert stats3.failed == 0

    # Re-roll ONLY su_yan's anchor with a new seed -> ONLY multi_char panel p001_03 (which uses su_yan) re-renders
    run_stage2(
        project="ch01",
        workspace=workspace,
        mock=True,
        character="su_yan",
        seed_override=9999,
        lock_ids=["su_yan"],
    )
    stats4 = run_stage3(project="ch01", workspace=workspace, mock=True)
    assert stats4.rendered == 1
    assert stats4.skipped == 2
    assert stats4.failed == 0

    # Stage 4: Compose manga page PNG + PDF
    pages = run_stage4(project="ch01", workspace=workspace)
    assert len(pages) == 1
    assert pages[0].exists() and pages[0].stat().st_size > 0
    with Image.open(pages[0]) as composed:
        assert composed.size == (1400, 2000)

    pdf_path = workspace / "projects" / "ch01" / "pages" / "novel_ch01.pdf"
    assert pdf_path.exists() and pdf_path.stat().st_size > 0


def test_single_panel_failure_isolation_and_retry(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    run_stage1(project="ch01", workspace=workspace, mock=True)
    run_stage2(project="ch01", workspace=workspace, mock=True, lock_all=True)

    class FlakyRenderer(MockPanelRenderer):
        def __init__(self, fail_id: str | None) -> None:
            self.fail_id = fail_id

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
            if panel_meta and panel_meta.get("panel_id") == self.fail_id:
                raise RuntimeError("Simulated CUDA OOM on single panel")
            return super().render_panel(
                prompt, negative_prompt, ref_image, width, height, seed, panel_meta
            )

    # First run: p001_02 fails, p001_01 and p001_03 still succeed
    stats = run_stage3(
        project="ch01",
        workspace=workspace,
        mock=True,
        renderer_override=FlakyRenderer(fail_id="p001_02"),
    )
    assert stats.rendered == 2
    assert stats.failed == 1

    manifest_path = workspace / "projects" / "ch01" / "manifest.json"
    cm = CheckpointManager(manifest_path)
    assert cm.failed_panel_ids() == ["p001_02"]
    assert cm.summary()["done"] == 2
    assert cm.summary()["failed"] == 1

    # Retry only failed panels -> p001_02 succeeds now
    retry_stats = run_stage3(
        project="ch01",
        workspace=workspace,
        mock=True,
        retry_failed=True,
        renderer_override=FlakyRenderer(fail_id=None),
    )
    assert retry_stats.rendered == 1
    assert retry_stats.failed == 0

    cm_after = CheckpointManager(manifest_path)
    assert cm_after.failed_panel_ids() == []
    assert cm_after.summary()["done"] == 3


def test_layout_slot_templates() -> None:
    for template, count in [
        ("splash_full", 1),
        ("2_row_even", 2),
        ("3_row_standard", 3),
        ("2_top_1_bottom", 3),
        ("1_top_2_bottom", 3),
        ("4_panel_grid", 4),
    ]:
        slots = compute_panel_slots(template, count, 1400, 2000, margin=48, gutter=24)
        assert len(slots) == count
        for x0, y0, x1, y1 in slots:
            assert x1 > x0 and y1 > y0
            assert x0 >= 48 and y0 >= 48 and x1 <= 1352 and y1 <= 1952


def test_per_panel_style_override_and_anchor_override(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    run_stage1(project="ch01", workspace=workspace, mock=True)
    run_stage2(project="ch01", workspace=workspace, mock=True, lock_all=True)

    proj_dir = workspace / "projects" / "ch01"
    sb_path = proj_dir / "storyboard.json"
    gekiga_anchor = proj_dir / "anchors" / "lin_chen_gekiga.png"
    Image.new("RGB", (768, 1024), (20, 20, 25)).save(gekiga_anchor)

    raw_sb = json.loads(sb_path.read_text(encoding="utf-8"))
    raw_sb["style_bible"]["style_presets"] = {
        "gekiga_gag": "Dramatic Japanese gekiga manga style, heavy bold ink hatching"
    }
    raw_sb["characters"]["lin_chen"]["anchor_overrides"] = {
        "gekiga_gag": "anchors/lin_chen_gekiga.png"
    }
    raw_sb["pages"][0]["panels"][1]["style_override"] = "gekiga_gag"
    atomic_save_json(sb_path, raw_sb)

    seen_prompts: dict[str, str] = {}
    seen_ref_pixels: dict[str, tuple[int, int, int]] = {}

    class SpyRenderer(MockPanelRenderer):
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
            pid = str((panel_meta or {}).get("panel_id"))
            seen_prompts[pid] = prompt
            if ref_image is not None:
                seen_ref_pixels[pid] = ref_image.getpixel((10, 10))
            return super().render_panel(
                prompt, negative_prompt, ref_image, width, height, seed, panel_meta
            )

    stats = run_stage3(project="ch01", workspace=workspace, mock=True, renderer_override=SpyRenderer())
    assert stats.rendered == 3
    assert "Dramatic Japanese gekiga manga style" in seen_prompts["p001_02"]
    assert "Japanese seinen manga style" in seen_prompts["p001_01"]
    assert seen_ref_pixels["p001_02"] == (20, 20, 25)

    # Modifying ONLY the gekiga anchor invalidates ONLY p001_02
    Image.new("RGB", (768, 1024), (210, 30, 30)).save(gekiga_anchor)
    stats_after = run_stage3(project="ch01", workspace=workspace, mock=True)
    assert stats_after.rendered == 1
    assert stats_after.skipped == 2


def test_stage3_reverse_order_sentinel_and_events(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    workspace = tmp_path / "ws"
    run_stage1(project="ch01", workspace=workspace, mock=True)
    run_stage2(project="ch01", workspace=workspace, mock=True, lock_all=True)

    sentinel = tmp_path / "STOP_AFTER_PANEL"

    class SentinelTriggerRenderer(MockPanelRenderer):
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
            sentinel.write_text("stop\n", encoding="utf-8")
            return super().render_panel(
                prompt, negative_prompt, ref_image, width, height, seed, panel_meta
            )

    stats = run_stage3(
        project="ch01",
        workspace=workspace,
        mock=True,
        order="reverse",
        stop_sentinel=sentinel,
        emit_events=True,
        renderer_override=SentinelTriggerRenderer(),
    )
    out = capsys.readouterr().out
    assert stats.rendered == 1
    assert stats.graceful_stopped is True
    assert "@@PANEL_DONE@@" in out
    assert '"panel_id": "p001_03"' in out


