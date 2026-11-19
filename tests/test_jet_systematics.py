import awkward as ak
import numpy as np
import pytest

from higgs_dna.systematics.jet_systematics import jet_pt_scale_dummy


def test_jet_pt_scale_dummy_deferred_matches_eager():
    pytest.importorskip("graphed")
    import graphed.awkward
    pt = ak.unflatten(np.array([30.5, 41.25, 17.0, 99.5, 12.75], np.float32), [2, 0, 3])
    events = ak.zip({"Jet": ak.zip({"pt": pt})}, depth_limit=1)
    deferred = graphed.awkward.from_awkward("events", events, session=graphed.new_session())
    got = graphed.materialize(jet_pt_scale_dummy(None, deferred, None, is_correction=False))
    want = ak.Array(1.1 * np.ones((5, 1)) * np.asarray(ak.flatten(pt))[:, None]).to_numpy()
    want = np.concatenate((want, ak.to_numpy(0.9 * np.ones((5, 1)) * np.asarray(ak.flatten(pt))[:, None])), axis=1)
    got = ak.to_numpy(got)
    assert ak.to_numpy(jet_pt_scale_dummy(None, events, None, is_correction=False)).tobytes() == want.tobytes()
    assert got.dtype == np.float64 and got.shape == (5, 2) and got.tobytes() == want.tobytes()
