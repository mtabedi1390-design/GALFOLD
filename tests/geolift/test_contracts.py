"""A. Contracts: modality separation and capability states."""
import pytest

from galfold.geolift.contracts import (
    CapabilityError, CapabilityState, Modality, ModalityError,
    OperatorContract, ReasonerMode, StudentInput, TeacherStatus,
    assert_same_modality,
)


def test_modality_distinctness():
    assert Modality.STELLAR_MASS_DENSITY_3D != Modality.SKIRT_RT_INTENSITY_2D
    assert Modality.PROJECTED_SURFACE_MASS_2D.value == "intrinsic_projected_surface_mass_2d"


def test_modality_mismatch_raises():
    with pytest.raises(ModalityError):
        assert_same_modality(Modality.STELLAR_MASS_DENSITY_3D,
                              Modality.SKIRT_RT_INTENSITY_2D, "unit test")
    # equal modalities pass
    assert_same_modality(Modality.PROJECTED_SURFACE_MASS_2D,
                          Modality.PROJECTED_SURFACE_MASS_2D, "ok")


def test_student_input_requires_mass_modality():
    inp = StudentInput(modality=Modality.TELESCOPE_IMAGE_2D)
    with pytest.raises(ModalityError):
        inp.validate()


def test_teacher_status_training_only():
    st = TeacherStatus(enabled=True, student_inference_uses_teacher=True)
    with pytest.raises(ModalityError):
        st.assert_training_only()


def test_reasoner_modes():
    assert ReasonerMode.STUDENT != ReasonerMode.TEACHER_ASSISTED


def test_operator_contract_records_validation_state():
    c = OperatorContract(name="x", input_modality=Modality.STELLAR_MASS_DENSITY_3D,
                          output_modality=Modality.PROJECTED_SURFACE_MASS_2D,
                          state=CapabilityState.UNSUPPORTED, differentiable=False)
    assert c.state is CapabilityState.UNSUPPORTED
    assert CapabilityState.SUPPORTED_VALIDATED.value == "supported_validated"


def test_capability_error_is_runtime():
    assert issubclass(CapabilityError, RuntimeError)
