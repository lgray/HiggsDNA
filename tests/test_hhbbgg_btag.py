import os
import pickle
from types import SimpleNamespace

import awkward as ak
import graphed
import numpy as np
import pytest
import vector

from higgs_dna.selections.HHbbgg_selections import getCosThetaStar_CS, getCosThetaStar_gg, min_of
from higgs_dna.tools import onnx_loader
from higgs_dna.tools.HHbbgg_bpairing import Compute_DNN_bpairing
from higgs_dna.workflows import HHbbgg as hhbbgg
from higgs_dna.workflows import btagging
from higgs_dna.workflows.btagging import _write_pickle

vector.register_awkward()
N = 300
TOOLS = os.path.dirname(onnx_loader.__file__)


def deferred(array):
    return graphed.awkward.from_awkward("events", array, session=graphed.new_session())


def test_min_of_is_the_python_list_minimum():
    # upstream: ak.min(ak.Array([a, b, c]), axis=0); a NaN-propagating minimum (np.minimum chain) fails the NaN rows
    a = ak.Array([1.0, np.nan, 3.0, None, 2.0])
    b = ak.Array(np.array([2.0, 1.0, np.nan, 4.0, 2.5], dtype=np.float32))
    c = ak.Array([0.5, 5.0, 6.0, 1.0, None])
    want = ak.min(ak.Array([a, b, c]), axis=0)
    got = min_of([a, b, c])
    assert got.to_list() == want.to_list()
    assert str(got.type) == str(want.type)


@pytest.mark.parametrize("name, n_inputs, width", [("mjj_model_2022", 17, None), ("HHbbgg_vbfpairing_Run3", 18, 3)])
def test_onnx_predict_deferred_equals_onnxruntime(name, n_inputs, width):
    # a deferred path that fed the float64 columns uncast, or kept the plugin's float64 output, differs here
    model = os.path.join(TOOLS, f"{name}.onnx")
    rng = np.random.default_rng(3)
    columns = {f"f{i}": rng.uniform(-2, 2, N) for i in range(n_inputs)}
    eager = onnx_loader.predict(model, [ak.Array(v) for v in columns.values()])
    src = deferred(ak.zip(columns))
    got = ak.to_numpy(graphed.materialize(onnx_loader.predict(model, [src[k] for k in columns], width=width)))
    assert got.dtype == np.float32
    assert got.shape == np.asarray(eager).shape
    assert got.tobytes() == np.asarray(eager).tobytes()


@pytest.mark.parametrize("n_events", [0, 2])
def test_dnn_bpairing_without_dijets_is_the_declared_float64(n_events):
    # an empty chunk, or one with no dijet, must neither return float32 (refused by the deferred map) nor crash
    pt = ak.values_astype(ak.Array([[1.0], [1.0]])[:n_events, :0], np.float32)
    events = ak.zip({"dijets": ak.zip({"pt": pt}), "dp": ak.values_astype(ak.num(pt), np.float64)}, depth_limit=1)
    src = deferred(events)
    got = graphed.materialize(Compute_DNN_bpairing(src.dijets, src.dp, os.path.join(TOOLS, "HHbbgg_DNN_bpairing_allyears.onnx"), 12))
    assert str(got.type) == f"{n_events} * var * float64"
    assert got.to_list() == [[]] * n_events


def _cs_upstream(HHbbgg, ebeam):
    p1 = ak.zip({"px": 0, "py": 0, "pz": ebeam, "E": ebeam}, with_name="Momentum4D")
    p2 = ak.zip({"px": 0, "py": 0, "pz": -ebeam, "E": ebeam}, with_name="Momentum4D")
    diphoton = ak.with_name(HHbbgg.obj_diphoton, "Momentum4D")
    HH = ak.with_name(HHbbgg.obj_HHbbgg, "Momentum4D")
    hhforboost = ak.with_name(ak.zip({"px": -HH.px, "py": -HH.py, "pz": -HH.pz, "E": HH.E}), "Momentum4D")
    CSaxis = p1.boost(hhforboost) - p2.boost(hhforboost)
    return np.cos(CSaxis.deltaangle(diphoton.boost(hhforboost)))


def test_cos_theta_star_cs_deferred_equals_upstream_scalar_beams():
    # upstream's scalar beam records cannot be boosted by a deferred vector; the array beams must keep its bytes
    rng = np.random.default_rng(5)

    def p4(scale):
        px, py, pz = (rng.normal(0, scale, N) for _ in range(3))
        return ak.zip({"px": px, "py": py, "pz": pz, "E": np.sqrt(px**2 + py**2 + pz**2 + 125.0**2)})

    gg, hh = p4(40), p4(80)
    hh["E"] = hh["E"] + gg["E"]
    events = ak.zip({"obj_diphoton": gg, "obj_HHbbgg": hh}, depth_limit=1)
    want = _cs_upstream(events, 6800)
    got = graphed.materialize(getCosThetaStar_CS(deferred(events), 6800))
    assert ak.to_numpy(got).tobytes() == ak.to_numpy(want).tobytes()


def test_cos_theta_star_gg_deferred_equals_eager():
    # upstream zips a python scalar photon mass; a deferred zip that refused or retyped it fails here
    rng = np.random.default_rng(7)
    px, py, pz = (rng.normal(0, 40, N) for _ in range(3))
    lead = ak.zip({"px": px, "py": py, "pz": pz, "E": np.sqrt(px**2 + py**2 + pz**2)}, with_name="Momentum4D")
    events = ak.zip({"obj_diphoton": ak.zip({"px": px, "py": py, "pz": pz, "E": np.sqrt(px**2 + py**2 + pz**2 + 125.0**2)}),
                     "pho_lead": lead}, depth_limit=1)
    want = getCosThetaStar_gg(events)
    got = graphed.materialize(getCosThetaStar_gg(deferred(events)))
    assert ak.to_numpy(got).tobytes() == ak.to_numpy(want).tobytes()


def test_hhbbgg_takes_upstreams_lhe_and_rho_output_from_the_pipeline():
    # upstream HHbbgg writes per-index LHE sums, an unpadded LHEPdf and no per-photon rho
    flags = ("lhe_index_sums", "lhe_pdf_length", "drop_lead_rho")
    assert [getattr(hhbbgg.HHbbggProcessor, f) for f in flags] == [True, None, True]


def test_write_part_drops_unreached_guard_fields(monkeypatch, tmp_path):
    # without the guard pass the "0"-flagged block's fields are written and the flags leak into the metadata
    written = {}
    monkeypatch.setattr(hhbbgg, "write_parquet", lambda a, d, m: written.update(fields=a.fields, metadata=m))
    part = ak.Array({"x": [1.0, 2.0], "g0": [3.0, 4.0], "g1": [5.0, 6.0], "weight_LHEScale": [[1.0, 2.0], [3.0, 5.0]]})
    meta = {"_chunk_guard_0": "0", "_chunk_guard_1": "2", "sum_genw_presel": "7"}
    hhbbgg._write_part(part, str(tmp_path / "p.parquet"), meta, guards=[["g0"], ["g1"]])
    assert written["fields"] == ["x", "g1", "weight_LHEScale"]
    assert written["metadata"] == {"sum_genw_presel": "7"}
    assert "_chunk_guard_0" in meta  # the caller's metadata is not consumed


def test_write_part_refuses_a_partial_hbb_chunk(monkeypatch, tmp_path):
    # without the refusal the chunk writes jet*_genMatched_Hbb matched against non-Higgs b's
    monkeypatch.setattr(hhbbgg, "write_parquet", lambda a, d, m: None)
    part = ak.Array({"x": [1.0, 2.0]})
    for counts in (("3", "0"), ("0", "3"), ()):  # () is data, where the block records nothing
        hhbbgg._write_part(part, str(tmp_path / "p.parquet"), dict(zip(hhbbgg.PARTIAL_HBB, counts)), guards=[])
    with pytest.raises(ValueError, match="only some events have a b from a Higgs"):
        hhbbgg._write_part(part, str(tmp_path / "p.parquet"), dict(zip(hhbbgg.PARTIAL_HBB, ("1", "2"))), guards=[])


def test_chunk_guard_records_flag_and_the_block_fields():
    # a guard that recorded nothing, or every field, would drop the wrong columns in the codec
    proc = object.__new__(hhbbgg.HHbbggProcessor)
    proc.metadata, proc._guards = {}, []
    diphotons = ak.Array({"a": [1, 2]})
    with proc.chunk_guard(ak.Array([[True, False], []]), diphotons):
        diphotons["b"] = diphotons.a
        diphotons["c"] = diphotons.a
    assert proc._guards == [["b", "c"]]
    assert list(proc.metadata) == ["_chunk_guard_0"] and proc.metadata["_chunk_guard_0"] == 1


def test_truth_info_refuses_files_naming_different_parameters():
    # upstream reads each chunk's own file; the port records one value per dataset, so files that disagree are refused
    proc = object.__new__(hhbbgg.HHbbggProcessor)
    proc.dataset_name = "d"
    same = "/store/mc/GluGlutoHHto2B2G_kl-1p00_kt-1p00_c2-0p00_TuneCP5/NANOAODSIM/{}.root"
    proc.part_uuids = {same.format("a"): "u", same.format("b"): "v"}
    assert proc.truth_info() == hhbbgg.get_truth_info_dict(same.format("a"))
    proc.part_uuids = {same.format("a"): "u", same.replace("kl-1p00", "kl-0p00").format("b"): "v"}
    with pytest.raises(ValueError, match="name different signal parameters"):
        proc.truth_info()


def test_write_pickle_is_upstreams_python_list_flatten(tmp_path):
    # ak.flatten without the list round trip keeps float32 (and an empty list's type), so the pickle differs
    value = ak.Array({
        "full": ak.values_astype(ak.Array([[1.5, 2.25], [], [3.0]]), np.float32),
        "empty": ak.values_astype(ak.Array([[], [], []]), np.float32),
    })
    path = tmp_path / "p.pkl"
    _write_pickle(value, str(path), {"sum_genw_presel": "1"})
    got = pickle.loads(path.read_bytes())
    assert list(got) == ["full", "empty"]
    for key in got:
        want = ak.flatten(value[key].to_list())
        assert str(got[key].type) == str(want.type)
        assert got[key].to_list() == want.to_list()
    assert str(got["full"].type) == "3 * float64"


@pytest.mark.parametrize("cls, first", [
    (btagging.BTaggingEfficienciesProcessor, "uuid-1"),
    (btagging.BTaggingEfficienciesHHbbggProcessor, "uuid-1"),
    (btagging.BTaggingEfficienciesTopProcessor, "f"),
])
def test_pickle_name(cls, first):
    # btagging parts end in .pkl; top follows its DAS naming convention, the others the ROOT uuid whatever theirs
    proc = object.__new__(cls)
    proc.part_uuids, proc.name_convention = {"/x/f.root": "uuid-1"}, "DAS"
    partition = SimpleNamespace(uri="/x/f.root", tree="Events", entry_start=0, entry_stop=5)
    assert proc.part_name()(partition) == f"{first}_Events_0-5.pkl"
