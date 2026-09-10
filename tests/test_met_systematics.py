import awkward as ak
import numpy as np
import pytest

from higgs_dna.systematics import MET_systematics as met
from higgs_dna.systematics.registry import object_corrections, object_systematics


def test_object_propagation_and_vector_transfer():
    original = ak.Array([{"pt": 100.0, "phi": 0.0}])
    objects = ak.Array([[{"pt": 30.0, "pt_nano": 20.0, "phi": np.pi / 2}]])
    corrected = met.propagate_object_corrections_to_met(original, (objects,))
    np.testing.assert_allclose(corrected.pt, [np.hypot(100, -10)])
    np.testing.assert_allclose(corrected.phi, [np.arctan2(-10, 100)])
    varied = met.add_met_vector_shift(original, 2, 3)
    transferred = met.apply_met_variation_to_type1(corrected, original, varied)
    np.testing.assert_allclose(transferred.pt, [np.hypot(102, -7)])
    np.testing.assert_allclose(transferred.phi, [np.arctan2(-7, 102)])


@pytest.mark.parametrize("year,epoch", [
    ("2022preEE", "2022"), ("2022postEE", "2022EE"),
    ("2023preBPix", "2023"), ("2023postBPix", "2023BPix"),
])
def test_xy_epoch(year, epoch):
    correction, actual = met._get_xy_correction(year)
    assert correction.name == "met_xy_corrections"
    assert actual == epoch


def test_xy_registry_and_identity():
    assert object_corrections["MET_XY"] is met.MET_XY
    definition = object_systematics["MET_XY"]
    assert definition["object"] == "MET"
    assert definition["args"]["what"] == ["pt", "phi"]
    ptphi = ak.Array([{"pt": 40.0, "phi": 0.5}, {"pt": 20.0, "phi": -0.5}])
    variation = definition["args"]["varying_function"](ptphi)
    for field in ("pt", "phi"):
        np.testing.assert_array_equal(variation[field], np.repeat(ptphi[field][:, None], 2, axis=1))
    with pytest.raises(ValueError):
        met._get_xy_correction("2018")


def test_jec_splitting():
    assert met._jec_splitting(["jec_jet_regrouped_syst"]) == "regrouped"
    assert met._jec_splitting(["jec_jet_full_syst"]) == "full"
    assert met._jec_splitting(["jec_jet_syst"]) is None
    with pytest.raises(ValueError, match="Conflicting"):
        met._jec_splitting(["jec_jet_full_syst", "jec_jet_regrouped_syst"])
