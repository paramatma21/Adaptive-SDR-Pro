import pytest

from adaptive_sdr.desktop.services.modulation import (
    ModulationConfig,
    ModulationConfigService,
    SUPPORTED_MODULATIONS,
)


def test_default_modulation_configuration_is_manual_qpsk():
    service = ModulationConfigService()
    assert service.snapshot == ModulationConfig("QPSK", "manual")


@pytest.mark.parametrize("modulation", SUPPORTED_MODULATIONS)
def test_configure_accepts_supported_modulations(modulation):
    service = ModulationConfigService()
    result = service.configure(modulation=modulation)
    assert result.modulation == modulation


def test_configure_rejects_unknown_modulation_without_changing_state():
    service = ModulationConfigService()
    with pytest.raises(ValueError, match="unsupported modulation"):
        service.configure(modulation="UNKNOWN")
    assert service.snapshot.modulation == "QPSK"


def test_adaptive_mode_requires_accepted_receiver_feedback():
    service = ModulationConfigService()
    service.configure(selection_mode="feedback_adaptive")
    with pytest.raises(PermissionError, match="receiver feedback"):
        service.apply_ai_decision("16QAM", receiver_feedback_accepted=False)
    assert service.snapshot.modulation == "QPSK"


def test_adaptive_mode_applies_ai_decision_after_accepted_feedback():
    service = ModulationConfigService()
    service.configure(selection_mode="feedback_adaptive")
    result = service.apply_ai_decision("BPSK", receiver_feedback_accepted=True)
    assert result.modulation == "BPSK"
    assert result.selection_mode == "feedback_adaptive"


def test_manual_mode_rejects_ai_decision():
    service = ModulationConfigService()
    with pytest.raises(RuntimeError, match="not enabled"):
        service.apply_ai_decision("BPSK", receiver_feedback_accepted=True)
