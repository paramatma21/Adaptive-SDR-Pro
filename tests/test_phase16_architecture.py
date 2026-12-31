from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURE_DOC = ROOT / "docs" / "phase16_unified_desktop_application.md"


def test_phase16_architecture_document_exists_and_defines_single_shell():
    text = ARCHITECTURE_DOC.read_text(encoding="utf-8")
    assert "## Architecture principles" in text
    assert "One application shell" in text
    assert "single process / single window" in text


def test_phase16_architecture_defines_threading_and_resource_lifecycle():
    text = ARCHITECTURE_DOC.read_text(encoding="utf-8")
    assert "## Threading and event flow" in text
    assert "bounded queue" in text
    assert "Shutdown order" in text


def test_phase16_architecture_defines_feedback_gated_ai_and_milestone_scope():
    text = ARCHITECTURE_DOC.read_text(encoding="utf-8")
    assert "Feedback-gated adaptation" in text
    for milestone in range(1, 17):
        assert f"16.{milestone}" in text
