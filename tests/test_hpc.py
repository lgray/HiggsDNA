import os
from types import SimpleNamespace

import awkward as ak
import graphed
import graphed.awkward
import numpy as np
import pytest

from higgs_dna.metaconditions import hpc_bdt
from higgs_dna.tools.FW_momenta import compute_fw_momenta, fw_momenta
from higgs_dna.tools.hpc_mva import calculate_ggh_vs_hb_mva
from higgs_dna.tools.xgb_loader import load_bdt, xgboost
from higgs_dna.utils.misc_utils import zero_type
from higgs_dna.workflows.hpc_processor import _hadron_masks

N = 300


def deferred(array):
    return graphed.awkward.from_awkward("events", array, session=graphed.new_session())


def _jets(rng):
    counts = rng.integers(0, 6, N)
    counts[0] = 5  # the chunk's widest event sets the padded width
    n = int(counts.sum())
    return ak.unflatten(ak.zip({
        "pt": rng.uniform(20, 200, n), "eta": rng.uniform(-2.5, 2.5, n),
        "phi": rng.uniform(-np.pi, np.pi, n), "mass": rng.uniform(0, 20, n),
    }), counts)


@pytest.mark.parametrize("scheme", ["W_T", "W_p", "W_s", "W_z"])
def test_fw_momenta_deferred_equals_compute_fw_momenta(scheme):
    # a kernel that mixed up the four leaves, or dropped the jet counts, changes the moments
    jets = _jets(np.random.default_rng(2))
    H, R = compute_fw_momenta(None, jets, l_max=11, scheme=scheme)
    got_H, got_R = graphed.materialize(fw_momenta(deferred(ak.zip({"jets": jets}, depth_limit=1)).jets, l_max=11, scheme=scheme))
    assert ak.to_numpy(got_H).tobytes() == H.tobytes() and ak.to_numpy(got_R).tobytes() == R.tobytes()
    assert str(got_H.type) == f"{N} * 12 * float64"


def test_hadron_masks_select_by_pdgid_and_status():
    # the masks read |pdgId|'s leading digit as a string; swapped operands or a lost abs() select other particles
    pdg = ak.Array([[411, -521, 4, 21], [-2, 5, 421, 13]])
    status = ak.Array([[1, 2, 23, 21], [23, 21, 1, 1]])
    pt = ak.Array([[10.0, 10.0, 50.0, 50.0], [30.0, 30.0, 3.0, 10.0]])
    eta = ak.Array([[1.0, -3.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    want = {
        "c_mask": [[True, False, False, False], [False, False, False, False]],  # 421 fails pt > 5
        "b_mask": [[False, True, False, False], [False, False, False, False]],
        "ME_out_c_mask": [[False, False, True, False], [False, False, False, False]],
        "ME_out_l_mask": [[False, False, False, False], [True, False, False, False]],
        "ME_in_g_mask": [[False, False, False, True], [False, False, False, False]],
        "ME_in_b_mask": [[False, False, False, False], [False, True, False, False]],
    }
    eager = _hadron_masks(pdg, status, pt, eta)
    src = deferred(ak.zip({"pdgId": pdg, "status": status, "pt": pt, "eta": eta}))
    got = graphed.materialize(graphed.apply(_hadron_masks, src.pdgId, src.status, src.pt, src.eta, output_type=zero_type(_hadron_masks, src.pdgId, src.status, src.pt, src.eta)))
    for name, mask in want.items():
        assert eager[name].to_list() == mask
        assert got[name].to_list() == mask


def test_ggh_vs_hb_mva_deferred_equals_xgboost():
    # the deferred scores must be the boosters' float32 predictions, even/odd split by event number
    d = os.path.dirname(hpc_bdt.__file__)
    boosters = tuple(load_bdt(os.path.join(d, f"weights_260326_2022_postEE_{part}.xgb")) for part in ("even", "odd"))
    names = list(boosters[0].feature_names)
    rng = np.random.default_rng(4)
    columns = {name: rng.normal(0, 1, N) for name in names}
    columns["event"] = np.arange(N)
    columns["mass"] = rng.uniform(100, 180, N)
    events = ak.zip(columns)
    # upstream: one structured-array DMatrix with the feature names
    features = ak.values_astype(events[names], np.float64).to_numpy()
    matrix = xgboost.DMatrix(features.view((float, len(features.dtype.names))), feature_names=names)
    scores = [bdt.predict(matrix) for bdt in boosters]
    src = deferred(events)
    got = graphed.materialize(calculate_ggh_vs_hb_mva(None, (boosters, names), ak.zip({"mass": src.mass}), src, "2022postEE"))
    for column, key in enumerate(("sig", "tth", "vbf", "vh")):
        want = ak.where(events.event % 4 < 2, scores[0][:, column], scores[1][:, column])
        field = f"ggh_vs_hb_bdt_{key}_score"
        assert str(got[field].type) == str(want.type) == f"{N} * float32"
        assert ak.to_numpy(got[field]).tobytes() == ak.to_numpy(want).tobytes()


def test_hpc_prelude_keeps_ecalbad_events(monkeypatch):
    # upstream hpc never removes EcalBadCalibCrystal events; the stock prelude does on Run-3 data
    from higgs_dna.workflows import hpc_processor
    calls = []
    sc_eta = lambda p, pv: calls.append("sceta") or p  # noqa: E731
    monkeypatch.setattr(hpc_processor, "add_photon_SC_eta", sc_eta)
    monkeypatch.setattr("higgs_dna.workflows.pipeline.add_photon_SC_eta", sc_eta)
    proc = SimpleNamespace(data_kind="data", year={"d": ["2022postEE"]}, dataset_name="d",
                           add_zero_photon_mass_and_charge=lambda p: calls.append("mass") or p)
    monkeypatch.setattr("higgs_dna.workflows.pipeline.remove_EcalBadCalibCrystal_events", lambda e: calls.append("ecalbad") or e)
    hpc_processor.HplusCharmProcessor.prepare_photons(proc, ak.Array({"Photon": [[{"pt": 30.0}]], "PV": [{"z": 0.0}]}))
    assert calls == ["mass", "sceta"]
