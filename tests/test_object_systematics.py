import os

import awkward as ak
import graphed
import numpy as np
import pytest
import uproot
from coffea.nanoevents import NanoAODSchema, NanoEventsFactory
from graphed.core import SequentialRunner

from higgs_dna.systematics.photon_systematics import PhotonIDMVAShape, energyErrShift, photon_pt_scale_dummy
from higgs_dna.utils.misc_utils import pad_jagged_to_length

GGH = os.path.join(os.path.dirname(__file__), "samples", "skimmed_nano", "ggH_M125_amcatnlo_v13.root")
STEPS = [[0, 50], [50, 100]]


def _events(path, steps, mode):
    if mode == "graphed":
        return NanoEventsFactory.from_root({path: {"object_path": "Events", "steps": steps}},
                                           schemaclass=NanoAODSchema, mode="graphed").events()
    return [NanoEventsFactory.from_root({path: "Events"}, entry_start=a, entry_stop=b, schemaclass=NanoAODSchema,
                                        mode="eager").events() for a, b in steps]


def _run(array):
    """Per partition, as the driver runs a plan (graphed.materialize evaluates the dataset as one partition)."""
    plan = graphed.aggregate_plan(array, reduce=lambda values: values[0], combine=lambda a, b: b if a is None else ak.concatenate([a, b]),
                                  empty=lambda: None)
    return SequentialRunner().run(plan).value


def _per_chunk_eager(fn, path, steps):
    return ak.concatenate([fn(ev) for ev in _events(path, steps, "eager")])


def test_pad_jagged_to_length_decides_per_chunk(tmp_path):
    path = str(tmp_path / "lhe.root")
    # chunk 0 already reaches 3 entries (left as is, its short list too); chunk 1 does not (padded with 1.0)
    weights = ak.values_astype(ak.Array([[0.5, 0.6, 0.7], [0.8], [0.1, 0.2], [0.3]]), np.float32)
    with uproot.recreate(path) as f:
        f["Events"] = {"LHEPdfWeight": weights, "run": np.ones(4, np.uint32), "event": np.arange(4, dtype=np.uint64),
                       "luminosityBlock": np.ones(4, np.uint32)}
    steps = [[0, 2], [2, 4]]
    deferred = _run(pad_jagged_to_length(_events(path, steps, "graphed").LHEPdfWeight, 3))
    expected = [[0.5, 0.6, 0.7], [0.8], [0.1, 0.2, 1.0], [0.3, 1.0, 1.0]]
    assert deferred.tolist() == [[float(np.float32(x)) for x in row] for row in expected]
    assert deferred.tolist() == _per_chunk_eager(lambda ev: pad_jagged_to_length(ev.LHEPdfWeight, 3), path, steps).tolist()


def _flat(ev, field):
    return ak.flatten(ev.Photon[field])


@pytest.mark.parametrize("call", [
    lambda ev: photon_pt_scale_dummy(_flat(ev, "pt")),
    lambda ev: energyErrShift(_flat(ev, "energyErr"), ev, is_correction=False),
    lambda ev: energyErrShift(_flat(ev, "energyErr"), ev, is_correction=False, workflow="lowmass"),
    lambda ev: PhotonIDMVAShape(_flat(ev, "mvaID") * 0.97, ev, is_correction=False),
    lambda ev: PhotonIDMVAShape(_flat(ev, "mvaID") * 0.97, ev, is_correction=False, workflow="lowmass"),
], ids=["pt_scale_dummy", "energyErrShift", "energyErrShift_lowmass", "PhotonIDMVAShape", "PhotonIDMVAShape_lowmass"])
def test_photon_systematics_deferred_equal_eager(call):
    deferred = _run(call(_events(GGH, STEPS, "graphed")))
    eager = ak.Array(_per_chunk_eager(lambda ev: ak.Array(call(ev)), GGH, STEPS))
    assert deferred.type == eager.type
    assert deferred.tolist() == eager.tolist()


@pytest.mark.parametrize("workflow", ["base", "lowmass"])
def test_photonid_mva_shape_refuses_nano_mvaID_when_run(workflow):
    events = _events(GGH, STEPS, "graphed")
    varied = PhotonIDMVAShape(_flat(events, "mvaID"), events, is_correction=False, workflow=workflow)
    with pytest.raises(Exception, match="identical to those in the original NanoAOD"):
        _run(varied)


def test_photon_factor_systematics_keep_upstream_arithmetic():
    # upstream's numpy expressions on one eager chunk: np.ones(len) is float64, the dummy's factors are float32
    events = _events(GGH, STEPS, "graphed")
    eager = _events(GGH, STEPS[:1], "eager")[0]
    pt, err = ak.to_numpy(_flat(eager, "pt")), ak.to_numpy(_flat(eager, "energyErr"))
    expected = {
        "dummy": (1.0 + np.array([0.05, -0.05], dtype=np.float32)) * pt[:, None],
        "energyErrShift": np.concatenate(((np.ones(len(err)) * 1.02)[:, None], (np.ones(len(err)) * 0.98)[:, None]), axis=1) * err[:, None],
    }
    got = {
        "dummy": _run(photon_pt_scale_dummy(_flat(events, "pt"))),
        "energyErrShift": _run(energyErrShift(_flat(events, "energyErr"), events, is_correction=False)),
    }
    for name, want in expected.items():
        have = ak.to_numpy(got[name][: len(want)])
        assert have.dtype == want.dtype, name
        assert have.tobytes() == want.tobytes(), name
