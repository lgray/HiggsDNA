import os

import awkward as ak
import graphed
import numpy as np
import pytest
import uproot
from coffea.nanoevents import NanoAODSchema, NanoEventsFactory
from graphed.awkward import gak, gnano
from graphed.core import SequentialRunner
from graphed.systematics import universe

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


def _vary(events, collections):
    return graphed.vary(gnano.events(events, is_data=False), "Shift", collections=collections, composes_as_union=True)


def _equal(deferred, eager):
    assert str(deferred.type) == str(eager.type)
    assert deferred.tolist() == eager.tolist()


def _per_chunk_eager(fn, path, steps):
    return ak.concatenate([fn(ev) for ev in _events(path, steps, "eager")])


def _lhe(tmp_path, rows):
    path = str(tmp_path / "lhe.root")
    with uproot.recreate(path) as f:
        f["Events"] = {"LHEPdfWeight": ak.values_astype(ak.Array(rows), np.float32), "run": np.ones(len(rows), np.uint32),
                       "event": np.arange(len(rows), dtype=np.uint64), "luminosityBlock": np.ones(len(rows), np.uint32)}
    return path


def _same_bytes(deferred, eager):
    # coffea's eager and graphed modes attach different nano parameters (not this code's), so they are compared bare
    assert str(ak.without_parameters(deferred).type) == str(ak.without_parameters(eager).type)
    for a, b in zip(ak.to_buffers(ak.to_packed(deferred))[2].values(), ak.to_buffers(ak.to_packed(eager))[2].values()):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


PAD_STEPS = [[0, 2], [2, 4]]


@pytest.mark.filterwarnings("error:could not infer the type")
@pytest.mark.parametrize("rows,dtype", [
    ([[0.5, 0.6, 0.7], [0.8, 0.9, 1.0, 1.1], [0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], np.float32),  # already 3 long: as is
    ([[0.5, 0.6], [0.8], [0.1, 0.2], []], np.float64),  # padded with 1.0: awkward promotes
], ids=["as_is", "padded"])
def test_pad_jagged_to_length_dtype_matches_upstream(tmp_path, rows, dtype):
    path = _lhe(tmp_path, rows)
    deferred = _run(pad_jagged_to_length(_events(path, PAD_STEPS, "graphed").LHEPdfWeight, 3))
    eager = _per_chunk_eager(lambda ev: pad_jagged_to_length(ev.LHEPdfWeight, 3), path, PAD_STEPS)
    assert ak.flatten(deferred).layout.dtype == dtype
    _same_bytes(deferred, eager)


@pytest.mark.filterwarnings("error:could not infer the type")
@pytest.mark.parametrize("rows,keep", [
    ([[0.5, 0.6, 0.7]] * 4, True),  # stxs's 103-wide LHEPdfWeight: as is
    ([[0.5, 0.6]] * 4, True),  # narrower: padded
    ([[0.5, 0.6, 0.7]] * 4, False),  # no row survives: every chunk is empty
], ids=["as_is", "padded", "empty"])
def test_pad_jagged_to_length_regular_operand_matches_upstream(tmp_path, rows, keep):
    # stxs regularizes LHEPdfWeight before padding; its regular size is unknown until the data is read
    path = _lhe(tmp_path, rows)
    ev = _events(path, PAD_STEPS, "graphed")
    deferred = _run(pad_jagged_to_length(gak.to_regular(ev.LHEPdfWeight[(ev.run == 1) == keep], axis=1), 3, fill_value=-999.0))
    eager = _per_chunk_eager(lambda e: pad_jagged_to_length(ak.to_regular(e.LHEPdfWeight[(e.run == 1) == keep], axis=1), 3,
                                                            fill_value=-999.0), path, PAD_STEPS)
    assert isinstance(eager.layout, ak.contents.RegularArray) and len(deferred) == (4 if keep else 0)
    _same_bytes(deferred, eager)


@pytest.mark.filterwarnings("error:could not infer the type")
def test_pad_jagged_to_length_refuses_a_regular_width_the_head_did_not_show(tmp_path):
    # chunk 0 is 3 wide, chunk 1 is 2 wide: both reach 2, so only the regular size disagrees
    ev = _events(_lhe(tmp_path, [[0.5, 0.6, 0.7]] * 2 + [[0.1, 0.2]] * 2), PAD_STEPS, "graphed")
    with pytest.raises(Exception, match="declares output_type"):
        _run(pad_jagged_to_length(gak.to_regular(ev.LHEPdfWeight, axis=1), 2))


@pytest.mark.filterwarnings("error:could not infer the type")
def test_pad_jagged_to_length_refuses_chunks_that_disagree(tmp_path):
    # chunk 0 reaches 3 (upstream leaves it float32), chunk 1 does not (upstream pads it to float64)
    path = _lhe(tmp_path, [[0.5, 0.6, 0.7], [0.8], [0.1, 0.2], [0.3]])
    with pytest.raises(Exception, match="declares output_type"):
        _run(pad_jagged_to_length(_events(path, PAD_STEPS, "graphed").LHEPdfWeight, 3))


@pytest.mark.filterwarnings("error:could not infer the type")
def test_pad_jagged_to_length_masked_operand_matches_upstream(tmp_path):
    # base pads LHEPdfWeight[selection_mask], a ListArray, whose padded content awkward leaves without the list's parameters
    path = _lhe(tmp_path, [[0.5, 0.6], [0.8], [0.1, 0.2], []])
    ev = _events(path, PAD_STEPS, "graphed")
    deferred = _run(pad_jagged_to_length(ev.LHEPdfWeight[ev.run == 1], 3))
    eager = _per_chunk_eager(lambda e: pad_jagged_to_length(e.LHEPdfWeight[e.run == 1], 3), path, PAD_STEPS)
    _same_bytes(deferred, eager)


@pytest.mark.filterwarnings("error:could not infer the type")
def test_pad_jagged_to_length_varied_operand(tmp_path):
    # the pipeline pads LHEPdfWeight of events selected on varied photons
    path = _lhe(tmp_path, [[0.5, 0.6], [0.8], [0.1, 0.2], []])
    events = _events(path, PAD_STEPS, "graphed")
    shifted = {"up": events.LHEPdfWeight * 0 + 1, "down": events.LHEPdfWeight * 0}
    varied = _vary(events, {"LHEPdfWeight": shifted})
    padded = pad_jagged_to_length(varied.LHEPdfWeight, 3)
    eager = _per_chunk_eager(lambda ev: pad_jagged_to_length(ev.LHEPdfWeight * 0 + 1, 3), path, PAD_STEPS)
    _same_bytes(_run(universe(padded, "Shift_up")), eager)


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
    _equal(deferred, _per_chunk_eager(lambda ev: ak.Array(call(ev)), GGH, STEPS))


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
