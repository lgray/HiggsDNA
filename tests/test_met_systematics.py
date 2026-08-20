import awkward as ak
import numpy as np

from higgs_dna.systematics.MET_systematics import (
    propagate_object_corrections_to_met,
)


def test_object_correction_propagation():
    met = ak.Array([{"pt": 100.0, "phi": 0.0}])
    objects = ak.Array([[{"pt": 30.0, "pt_nano": 20.0, "phi": 0.0}]])
    corrected = propagate_object_corrections_to_met(met, (objects,))
    assert np.isclose(corrected.pt[0], 90.0)
    assert np.isclose(corrected.phi[0], 0.0)
