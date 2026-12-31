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
    for milestone_group in (
        "16.1", "16.2", "16.3–16.4", "16.5–16.7",
        "16.8–16.10", "16.11–16.13", "16.14–16.15", "16.16",
    ):
        assert milestone_group in text
