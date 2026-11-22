import glob
import logging
import operator
import os
import weakref
from functools import partial
from types import SimpleNamespace

import awkward as ak
import graphed
import graphed.systematics as gs
import numpy as np
import pyarrow.parquet as pq
import pytest
import uproot
from coffea.analysis_tools import Weights as CoffeaWeights
from coffea.nanoevents import NanoAODSchema, NanoEventsFactory
from graphed.awkward import gak
from graphed.core import SequentialRunner

from higgs_dna.workflows import pipeline
from higgs_dna.workflows.pipeline import Pipeline, Weights

N = 400


@pytest.fixture(scope="module")
def columns():
    rng = np.random.default_rng(7)
    a = rng.uniform(0.5, 1.5, N)
    a[::40] = 0.0  # coffea leaves the variation undivided where the weight is zero
    b = rng.uniform(0.5, 1.5, N)
    m = rng.uniform(0.8, 1.2, N)
    c = ak.Array([None if i % 7 == 0 else float(x) for i, x in enumerate(rng.uniform(0.9, 1.1, N))])
    return {
        "gw": rng.normal(1.0, 1.0, N).astype(np.float32),
        "a": a, "au": a * rng.uniform(1.0, 1.1, N), "ad": a / 1.05,
        "b": b, "bu32": (b * rng.uniform(1.0, 1.1, N)).astype(np.float32),
        "c": c,
        "m": m, "mxu": m * 1.01, "mxd": m * 0.99, "myu": m * 1.02, "myd": m * 0.98,
    }


def _filled(name, col):
    return ak.to_numpy(ak.fill_none(col, 1.0)) if name == "c" else np.array(col)


def _coffea(cols):
    w = CoffeaWeights(N, storeIndividual=True)
    w._weight = cols["gw"].copy()  # HiggsDNA starts the product from genWeight
    get = {k: (v if k == "c" else np.array(v)) for k, v in cols.items()}  # coffea divides in place
    w.add("a", get["a"], get["au"], get["ad"])
    w.add("b", get["b"], weightUp=get["bu32"])  # no Down: weight / ratio_up
    w.add("c", get["c"])  # option type: missing entries count as 1
    w.add_multivariation("m", get["m"], ["x", "y"], [get["mxu"], get["myu"]], [get["mxd"], get["myd"]])
    return w


def _graphed(cols):
    src = graphed.awkward.from_awkward("events", ak.zip(cols, depth_limit=1), session=graphed.new_session())
    w = Weights(src.gw, storeIndividual=True)
    w.add("a", src.a, src.au, src.ad)
    w.add("b", src.b, weightUp=src.bu32)
    w.add("c", src.c)
    w.add_multivariation("m", src.m, ["x", "y"], [src.mxu, src.myu], [src.mxd, src.myd])
    return w


def _bits(x):
    a = np.asarray(graphed.materialize(x) if isinstance(x, graphed.Array) else x)
    return a.dtype, a.tobytes()


def test_weights_match_coffea_bitwise(columns):
    eager, deferred = _coffea(columns), _graphed(columns)
    assert deferred.variations == eager.variations
    assert len(eager.variations) == 8
    assert _bits(deferred.weight()) == _bits(eager.weight())
    for modifier in sorted(eager.variations):
        assert _bits(deferred.weight(modifier)) == _bits(eager.weight(modifier)), modifier
    for kwargs in ({"include": ["a", "m"]}, {"exclude": ["b"]}, {"include": ["a", "m"], "modifier": "m_xUp"},
                   {"exclude": ["c"], "modifier": "bDown"}):
        assert _bits(deferred.partial_weight(**kwargs)) == _bits(eager.partial_weight(**kwargs)), kwargs
    with pytest.raises(ValueError, match="not in the list of included weights"):
        deferred.partial_weight(include=["a"], modifier="bUp")


def test_weight_modifiers_are_vary_families(columns):
    varied = _graphed(columns).varied()
    assert set(gs.labels(varied)) == {"nominal", "a_up", "a_down", "b_up", "b_down", "m_x_up", "m_x_down",
                                      "m_y_up", "m_y_down"}


def _objects(pt):
    pt = ak.Array(pt)
    return ak.zip({"pt": pt, "eta": pt * 0, "phi": pt * 0, "mass": pt * 0, "charge": ak.values_astype(pt * 0, np.int32)})


def _jets(pt):
    jets = _objects(pt)
    for field, factor in (("pt_X_up", 1.2), ("pt_X_down", 0.8), ("mass_X_up", 1.3), ("mass_X_down", 0.7)):
        jets[field] = jets[field.split("_")[0]] * factor + (factor if field.startswith("mass") else 0.0)
    return jets


def _events(tmp_path, steps=((0, 3), (3, 6)), **extra):
    path = str(tmp_path / "events.root")
    with uproot.recreate(path) as f:
        f["Events"] = {
            "Jet": _objects([[35.0], [], [], [], [], []]), **extra,
            "run": np.ones(6, np.uint32), "luminosityBlock": np.ones(6, np.uint32), "event": np.arange(6, dtype=np.uint64),
            "genWeight": np.array([1.5, -2.0, 3.0, 1.0, 0.5, 2.0], np.float32),
            "Photon": _objects([[40.0, 30.0], [55.0], [], [20.0, 10.0], [70.0], []]),
            "Electron": _objects([[10.0], [], [12.0, 5.0], [], [], [9.0]]),
        }
    with uproot.open(path) as f:
        uuid = str(f.file.uuid)
    events = NanoEventsFactory.from_root(
        {path: {"object_path": "Events", "steps": [list(s) for s in steps]}},
        schemaclass=NanoAODSchema, mode="graphed", metadata={"dataset": "ds"},
    ).events()
    return events, path, uuid


class _Bare(Pipeline):
    """A Pipeline with only the attributes a test sets (no constructor work)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def process(self, events):
        raise NotImplementedError

    def postprocess(self, accumulator):
        return accumulator


class _Begin(_Bare):
    """A _Bare whose begin skips the nano version and the triggers."""

    def resolve_nano_version(self, events):
        pass

    def apply_filters_and_triggers(self, events):
        return events


def _processor(names, **kw):
    return _Bare(systematic_names=names, year_tag="2022postEE", data_kind="mc", **kw)


def _stacked(pt, factor_up, factor_down):
    return np.concatenate(((pt * factor_up)[:, None], (pt * factor_down)[:, None]), axis=1)


def _scale(factor_up, factor_down):
    return {"object": "Photon", "args": {"what": "pt", "varying_function": lambda pt, events, year: _stacked(pt, factor_up, factor_down)}}


def test_object_systematics_one_at_a_time(tmp_path, monkeypatch):
    events, _, _ = _events(tmp_path)
    monkeypatch.setattr(pipeline, "available_object_systematics", {"A": _scale(1.1, 0.9), "B": _scale(1.5, 0.5)})
    varied = Pipeline.vary_objects(_processor(["A", "B"]), events, {"Photon": events.Photon})
    lead = gak.firsts(varied.Photon.pt)
    assert set(gs.labels(lead)) == {"nominal", "A_up", "A_down", "B_up", "B_down"}
    nominal = graphed.materialize(gs.universe(lead, "nominal")).tolist()
    assert nominal == [40.0, 55.0, None, 20.0, 70.0, None]
    for label, factor in (("A_up", 1.1), ("A_down", 0.9), ("B_up", 1.5), ("B_down", 0.5)):
        expected = [None if x is None else x * factor for x in nominal]
        assert graphed.materialize(gs.universe(lead, label)).tolist() == expected, label


def test_object_systematics_read_the_events_before_the_collections(tmp_path, monkeypatch):
    events, _, _ = _events(tmp_path)
    from_events = {"object": "Photon", "args": {"what": "pt", "varying_function": lambda pt, events, year: _stacked(gak.flatten(events.Photon.pt), 1.1, 0.9)}}
    monkeypatch.setattr(pipeline, "available_object_systematics", {"A": from_events})
    raw = events.Photon
    varied = Pipeline.vary_objects(_processor(["A"]), events, {"Photon": gak.with_field(raw, raw.pt * 2, "pt")})
    lead = gak.firsts(varied.Photon.pt)
    assert graphed.materialize(gs.universe(lead, "nominal")).tolist() == [80.0, 110.0, None, 40.0, 140.0, None]
    assert graphed.materialize(gs.universe(lead, "A_up")).tolist() == [None if x is None else x * 1.1 for x in [40.0, 55.0, None, 20.0, 70.0, None]]


def _run_writes(out):
    plan = graphed.aggregate_plan(*out["counters"].values(), writes=out["writes"], reduce=list,
                                  combine=operator.add, empty=list)
    return SequentialRunner().run(plan).value


def _table(path):
    t = pq.read_table(path)
    return {n: t.column(n).to_pylist() for n in t.column_names}, {k.decode(): v.decode() for k, v in t.schema.metadata.items()}


def test_writer_labels(tmp_path, monkeypatch):
    events, path, uuid = _events(tmp_path)
    electron_scale = {"object": "Electron", "args": {"what": "pt", "varying_function": lambda pt, events, year: _stacked(pt, 1.2, 0.8)}}
    monkeypatch.setattr(pipeline, "available_object_systematics", {"A": _scale(1.1, 0.9), "E": electron_scale})
    proc = _processor(["A", "E"], output_location=str(tmp_path / "dump"), output_format="parquet",
                      part_uuids={path: uuid}, dataset_name="ds",
                      metadata={"sum_genw_presel": gak.sum(events.genWeight)},
                      counters={"nTot": gak.num(events.genWeight, axis=0)})
    ctx = Pipeline.vary_objects(proc, events, {"Photon": events.Photon, "Electron": events.Electron})
    lead = gak.firsts(ctx.Photon.pt)
    sel = ~gak.is_none(lead)
    weights = Weights(ctx.genWeight[sel])
    weights.add("sf", gak.ones_like(lead[sel], dtype="float64"), lead[sel] / 50.0, lead[sel] / 60.0)
    record = gak.zip({"pt": lead[sel], "lead_fixedGridRhoAll": lead[sel], "weight": weights.weight()}, depth_limit=1)
    value = _run_writes(Pipeline.finish(proc, record, weights, {"extra": lead[sel] * 0}, context=ctx))
    assert [int(v) for v in value if not isinstance(v, str)] == [3, 3]

    dump = tmp_path / "dump" / "ds"
    assert sorted(os.listdir(dump)) == ["A_down", "A_up", "E_down", "E_up", "nominal"]  # no weight-label directory
    for start, stop in ((0, 3), (3, 6)):
        part = f"{uuid}_Events_{start}-{stop}.parquet"
        nominal, nominal_meta = _table(dump / "nominal" / part)
        assert sorted(nominal) == ["extra", "lead_fixedGridRhoAll", "pt", "weight", "weight_sfDown", "weight_sfUp"]
        assert sorted(nominal_meta) == ["sum_genw_presel", "sum_weight_central", "sum_weight_sfDown", "sum_weight_sfUp"]
        assert nominal["weight_sfUp"] == [w * (p / 50.0) for w, p in zip(nominal["weight"], nominal["pt"])]
        assert nominal_meta["sum_weight_sfUp"] == str(np.float64(sum(nominal["weight_sfUp"])))
        for label in ("A_up", "A_down", "E_up", "E_down"):
            shifted, meta = _table(dump / label / part)
            assert sorted(shifted) == ["lead_fixedGridRhoAll", "pt", "weight"] and sorted(meta) == ["sum_genw_presel", "sum_weight_central"]
            assert meta["sum_genw_presel"] == nominal_meta["sum_genw_presel"]
        # the record does not read electrons: their labels are copies of nominal
        assert _table(dump / "E_up" / part)[0] == {k: nominal[k] for k in ("pt", "lead_fixedGridRhoAll", "weight")}
        assert _table(dump / "A_up" / part)[0]["pt"] == [p * 1.1 for p in nominal["pt"]]
    assert len(glob.glob(str(dump / "*" / "*.parquet"))) == 10


def test_weight_systematics_reach_the_nominal_part_only(tmp_path, monkeypatch):
    events, path, uuid = _events(tmp_path, steps=((0, 6),))
    monkeypatch.setattr(pipeline, "available_object_systematics", {"A": _scale(1.1, 0.9)})
    proc = _processor(["A"], output_location=str(tmp_path / "dump"), output_format="parquet",
                      part_uuids={path: uuid}, dataset_name="ds", metadata={}, counters={})
    ctx = Pipeline.vary_objects(proc, events, {"Photon": events.Photon})
    lead = gak.firsts(ctx.Photon.pt)
    sel = ~gak.is_none(lead)
    weights = Weights(ctx.genWeight[sel])
    weights.end_corrections()
    two = gak.ones_like(lead[sel], dtype="float64") * 2.0  # a systematic whose nominal factor is not 1
    weights.add("syst", two, two * 1.5, two * 0.5)
    record = gak.zip({"pt": lead[sel], "weight": weights.weight(),
                      "weight_central": weights.weight() / ctx.genWeight[sel]}, depth_limit=1)
    _run_writes(Pipeline.finish(proc, record, weights, context=ctx))

    # released HiggsDNA: coffea Weights from float32 genWeight, the systematic added on the nominal pass only
    gw = np.array([1.5, -2.0, 1.0, 0.5], np.float32)
    shifted = CoffeaWeights(len(gw), storeIndividual=True)
    shifted._weight = gw.copy()
    nominal = CoffeaWeights(len(gw), storeIndividual=True)
    nominal._weight = gw.copy()
    nominal.add("syst", np.full(len(gw), 2.0), np.full(len(gw), 3.0), np.full(len(gw), 1.0))
    part = f"{uuid}_Events_0-6.parquet"
    for label, eager in (("nominal", nominal), ("A_up", shifted), ("A_down", shifted)):
        t = pq.read_table(tmp_path / "dump" / "ds" / label / part)
        meta = {k.decode(): v.decode() for k, v in t.schema.metadata.items()}
        assert _bits(t.column("weight").to_numpy()) == _bits(eager.weight()), label
        assert _bits(t.column("weight_central").to_numpy()) == _bits(eager.weight() / gw), label
        assert meta["sum_weight_central"] == str(ak.sum(eager.weight())), label


def test_root_nominal_part_orders_columns_as_higgsdna_assigns_them(tmp_path, monkeypatch):
    # HiggsDNA assigns the LHE columns just before weight and weight_<modifier> just after weight_central
    events, path, uuid = _events(tmp_path, steps=((0, 6),))
    proc = _processor([], output_location=str(tmp_path / "dump"), output_format="root",
                      part_uuids={path: uuid}, dataset_name="ds", metadata={}, counters={})
    lead = gak.firsts(events.Photon.pt)
    sel = ~gak.is_none(lead)
    weights = Weights(events.genWeight[sel])
    weights.end_corrections()
    one = gak.ones_like(lead[sel], dtype="float64")
    weights.add("a", one, one * 1.5, one * 0.5)
    weights.add("b", one, one * 1.2, one * 0.8)
    record = gak.zip({"pt": lead[sel], "weight": weights.weight(), "weight_central": weights.weight(),
                      "after": lead[sel] * 2}, depth_limit=1)
    _run_writes(Pipeline.finish(proc, record, weights, {"nweight_LHEScale": gak.num(events.Photon.pt[sel], axis=1)}))
    keys = uproot.open(tmp_path / "dump" / "ds" / "nominal" / f"{uuid}_Events_0-6.root")["Event"].keys()
    assert [k for k in keys if k != "index"] == ["pt", "nweight_LHEScale", "weight", "weight_central",
                                                 *["weight_" + m for m in weights.variations], "after"]


def test_set_order_puts_the_weight_columns_in_this_process_coffea_order():
    coffea = CoffeaWeights(1)
    for i in range(12):
        coffea.add(f"w{i}", np.ones(1), np.ones(1), np.ones(1))
    order = pipeline.SetOrder("variations", tuple(coffea._modifiers), ("weight_",), metadata_prefixes=("sum_weight_",))
    recorded = [f"w{i}{t}" for i in range(12) for t in ("Up", "Down")]
    assert list(coffea.variations) != recorded
    fields = ["weight", "weight_central", *("weight_" + m for m in recorded), "x"]
    assert order.permute(fields) == ["weight", "weight_central", *("weight_" + m for m in coffea.variations), "x"]
    sums = ["sum_weight_central", *("sum_weight_" + m for m in recorded)]
    assert order.permute(sums, order.metadata_prefixes) == ["sum_weight_central", *("sum_weight_" + m for m in coffea.variations)]


def test_set_order_puts_a_group_in_its_unwritten_member_place():
    from higgs_dna.utils.dumping_utils import syst_nominal_fields

    names = (*"abcdefgh", "subIdx", "pt_up")

    def keys(i, props):  # HHbbgg writes subIdx's block, never its own key
        return [k for p in props for k in ([f"f{i}_sub_c1", f"f{i}_sub_c2"] if p == "subIdx" else [f"f{i}_{p}"])]

    nominal = syst_nominal_fields(names)
    recorded = [*"abcdefgh", "subIdx", "charge"]  # charge: added after the set, so it keeps its place
    assert nominal != recorded[:-1]
    order = pipeline.SetOrder("nominal_fields", names, ("f1_", "f2_"), groups=(("sub_", "subIdx"),))
    assert order.permute(["x", *keys(1, recorded), *keys(2, recorded), "y"]) == [
        "x", *keys(1, [*nominal, "charge"]), *keys(2, [*nominal, "charge"]), "y"]


def test_partial_weight_is_one_node_per_subset_until_a_weight_is_added(tmp_path):
    events, _, _ = _events(tmp_path)
    weights = pipeline.Weights(events.genWeight, storeIndividual=True)
    weights.add("a", gak.ones_like(events.genWeight) * 2.0)
    first = weights.partial_weight(include=["a"])
    assert weights.partial_weight(include=["a"]).node_id == first.node_id
    weights.add("b", gak.ones_like(events.genWeight) * 3.0)
    assert weights.partial_weight(include=["a"]).node_id != first.node_id


def test_recorded_plan_is_the_same_at_every_hash_seed(tmp_path):
    import json
    import pathlib
    import subprocess
    import sys

    import shutil

    runs = []
    for seed in ("0", "2"):  # one directory: the source path is part of the plan
        shutil.rmtree(tmp_path / "dump", ignore_errors=True)
        proc = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "_seed_finish.py"), str(tmp_path)],
                              env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(pathlib.Path(pipeline.__file__).parents[2])},  # the tree under test
                              capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr[-2000:]
        runs.append(json.loads(proc.stdout.strip().splitlines()[-1]))
    assert runs[0]["digests"] and runs[0]["digests"] == runs[1]["digests"]
    assert all(run["metadata"] and run["partial"] for run in runs)


def test_jet_variation_fields_are_vary_families(tmp_path):
    events, _, _ = _events(tmp_path, Jet=_jets([[50.0, 20.0], [], [30.0], [45.0], [], [25.0, 15.0]]))
    ctx = Pipeline.vary_objects(_processor([]), events, {"Photon": events.Photon})
    pt, mass = gak.firsts(ctx.Jet.pt), gak.firsts(ctx.Jet.mass)
    assert set(gs.labels(pt)) == set(gs.labels(mass)) == {"nominal", "X_up", "X_down"}
    nominal = [50.0, None, 30.0, 45.0, None, 25.0]
    assert graphed.materialize(gs.universe(pt, "nominal")).tolist() == nominal
    for label, factor in (("X_up", 1.2), ("X_down", 0.8)):
        assert graphed.materialize(gs.universe(pt, label)).tolist() == [None if x is None else x * factor for x in nominal]
    assert graphed.materialize(gs.universe(mass, "X_up")).tolist() == [None if x is None else 1.3 for x in nominal]
    assert "pt_X_up" in ctx.Jet.fields


def test_event_weights_forward_extra_arguments(tmp_path, monkeypatch):
    events, _, _ = _events(tmp_path)
    seen = {}

    def record(kind):
        def function(weights, **kwargs):
            seen[kind] = sorted(kwargs)
            weights.add(kind, gak.ones_like(weights._weight, dtype="float64"))
            return weights
        return function

    monkeypatch.setattr(pipeline, "available_weight_corrections", {"C": record("C")})
    monkeypatch.setattr(pipeline, "available_weight_systematics", {"S": record("S")})
    proc = _processor(["S"], correction_names=["C"], dataset_name="ds")
    Pipeline.event_weights(proc, events, events.Photon, jets=events.Jet, meta={})
    expected = ["dataset_name", "events", "jets", "meta", "photons", "source_psweight", "year"]
    assert seen == {"C": expected, "S": expected}


def _met_shift(met, events, year):
    pt = np.concatenate(((met.pt * 1.1)[:, None], (met.pt * 0.9)[:, None]), axis=1)
    phi = np.concatenate(((met.phi + 0.1)[:, None], (met.phi - 0.1)[:, None]), axis=1)
    return ak.zip({"pt": pt, "phi": phi}, depth_limit=1) if isinstance(met, ak.Array) else gak.zip({"pt": pt, "phi": phi}, depth_limit=1)


def test_flat_multi_field_object_systematic_matches_coffea(tmp_path, monkeypatch):
    met = ak.zip({"pt": [20.0, 35.0, 50.0, 5.0, 12.0, 70.0], "phi": [0.1, -1.0, 2.0, 3.0, -2.5, 0.5]})
    events, path, _ = _events(tmp_path, MET=met)
    spec = {"object": "MET", "args": {"kind": "UpDownMultiSystematic", "what": ["pt", "phi"], "varying_function": _met_shift}}
    monkeypatch.setattr(pipeline, "available_object_systematics", {"U": spec})
    ctx = Pipeline.vary_objects(_processor(["U"]), events, {"Photon": events.Photon, "MET": events.MET})

    eager = NanoEventsFactory.from_root({path: "Events"}, schemaclass=NanoAODSchema, mode="eager").events()
    eager_met = eager.MET
    eager_met.add_systematic("U", "UpDownMultiSystematic", ["pt", "phi"], partial(_met_shift, events=None, year=None))
    for label, tag in (("U_up", "up"), ("U_down", "down")):
        expected = eager_met.systematics.U[tag]
        for field in ("pt", "phi"):
            got = graphed.materialize(gs.universe(ctx.MET[field], label))
            assert _bits(ak.to_numpy(got)) == _bits(ak.to_numpy(expected[field])), (label, field)


class _FirstUse(Pipeline):
    def __init__(self):
        self.used = False

    def process(self, events):
        n = gak.num(events.run, axis=0)
        counters = {"nTot": n * 0 if self.used else n}
        self.used = True
        return {"counters": counters, "writes": []}

    def postprocess(self, accumulator):
        return accumulator


class _Doubles(Pipeline):
    def __init__(self):
        pass

    def process(self, events):
        events["genWeight"] = events.genWeight * 2  # before begin, as stxs's NNLOPS
        return {"counters": {"nTot": gak.sum(events.genWeight)}, "writes": []}

    def postprocess(self, accumulator):
        return accumulator


def test_driver_gives_each_dataset_its_own_events(tmp_path):
    from coffea import processor, util

    from higgs_dna.scripts.run_analysis import run_executor

    _, path, _ = _events(tmp_path)
    args = SimpleNamespace(schema="nano", chunk=3, max=None, timeout=60, save=str(tmp_path / "out.coffea"),
                           format="root", skipbadfiles=False)
    run_executor(args, processor.IterativeExecutor(), {"A": [path], "B": [path]}, _Doubles())
    saved = util.load(str(tmp_path / "out.coffea"))
    assert {k: float(saved[k]["nTot"]) for k in saved} == {"A": 12.0, "B": 12.0}


def test_driver_records_each_dataset_on_a_fresh_processor(tmp_path):
    from coffea import processor, util

    from higgs_dna.scripts.run_analysis import run_executor

    _, path, _ = _events(tmp_path)
    args = SimpleNamespace(schema="nano", chunk=3, max=None, timeout=60, save=str(tmp_path / "out.coffea"),
                           format="root", skipbadfiles=False)
    run_executor(args, processor.IterativeExecutor(), {"A": [path], "B": [path]}, _FirstUse())
    saved = util.load(str(tmp_path / "out.coffea"))
    assert {k: saved[k]["nTot"] for k in saved} == {"A": 6, "B": 6}


def test_driver_names_its_path(tmp_path, capsys, caplog):
    import logging

    from coffea import processor

    from higgs_dna.scripts.run_analysis import run_executor

    class _Eager(processor.ProcessorABC):
        def process(self, events):
            return {"n": len(events)}

        def postprocess(self, accumulator):
            return accumulator

    _, path, _ = _events(tmp_path)
    args = SimpleNamespace(schema="nano", chunk=3, max=None, timeout=60, save=None, format="root", skipbadfiles=False)
    caplog.set_level(logging.INFO, logger="higgs_dna")
    run_executor(args, processor.IterativeExecutor(), {"A": [path]}, _FirstUse())
    run_executor(args, processor.IterativeExecutor(), {"A": [path]}, _Eager())
    lines = ["driver: graphed plan (_FirstUse)", "driver: coffea Runner (_Eager is not on the pipeline)"]
    assert [x for x in capsys.readouterr().err.splitlines() if x.startswith("driver:")] == lines
    assert [r.getMessage() for r in caplog.records if r.getMessage().startswith("driver:")] == lines


@pytest.mark.parametrize("missing", [False, True])
def test_option_weights_take_coffeas_masked_layout(missing):
    rng = np.random.default_rng(3)
    gw = ak.Array([None if missing and i % 9 == 0 else float(x) for i, x in enumerate(rng.normal(1.0, 1.0, N).astype(np.float32))])
    gw = ak.mask(ak.values_astype(gw, np.float32), ~ak.is_none(gw))  # option-typed even when nothing is missing
    assert isinstance(ak.type(gw).content, ak.types.OptionType)
    sf = rng.uniform(0.9, 1.1, N)
    eager = CoffeaWeights(N, storeIndividual=True)
    eager._weight = ak.to_numpy(gw)  # HiggsDNA: masked when genWeight is option-typed
    eager.add("sf", sf.copy(), sf * 1.05, sf * 0.95)
    src = graphed.awkward.from_awkward("events", ak.zip({"gw": gw, "sf": sf}, depth_limit=1), session=graphed.new_session())
    deferred = Weights(src.gw, storeIndividual=True)
    deferred.add("sf", src.sf, src.sf * 1.05, src.sf * 0.95)
    for modifier in (None, "sfUp", "sfDown"):
        got, want = graphed.materialize(deferred.weight(modifier)), ak.Array(eager.weight(modifier))
        assert got.layout.form == want.layout.form, modifier
        assert ak.to_list(got) == ak.to_list(want), modifier


def _double(x):
    return ak.Array(np.asarray(x) * 2.0)  # forces values: deferred input must go through graphed.apply


def test_per_chunk_runs_varied_operands_per_universe():
    from higgs_dna.utils.misc_utils import per_chunk

    src = graphed.awkward.from_awkward("events", ak.zip({"a": [1.0, 2.0]}), session=graphed.new_session())
    varied = graphed.vary(src.a, "F", up=src.a * 10, down=src.a / 10)
    out = per_chunk(_double, varied, output_type="float64")
    assert {label: graphed.materialize(gs.universe(out, label)).tolist() for label in gs.labels(out)} == {
        "nominal": [2.0, 4.0], "F_up": [20.0, 40.0], "F_down": [0.2, 0.4]}
    assert per_chunk(_double, ak.Array([3.0]), output_type="float64").tolist() == [6.0]


def test_weights_carry_no_parameters_like_coffea():
    gw = ak.with_parameter(ak.Array(np.array([1.5, -2.0, 0.5], np.float32)), "__doc__", "generator weight")
    ps = ak.with_parameter(ak.Array([1.1, 0.9, 1.2]), "__doc__", "PS weights")
    src = graphed.awkward.from_awkward("events", ak.zip({"gw": gw, "ps": ps}, depth_limit=1), session=graphed.new_session())
    deferred = Weights(src.gw, storeIndividual=True)
    deferred.add("PS_ISR", gak.ones_like(src.gw, dtype="float64"), src.ps, src.ps * 0.5)  # a unit factor shares genWeight's parameters
    eager = CoffeaWeights(3, storeIndividual=True)
    eager._weight = ak.to_numpy(gw)
    eager.add("PS_ISR", np.ones(3), ps, ps * 0.5)
    for modifier in (None, "PS_ISRUp", "PS_ISRDown"):
        got = graphed.materialize(deferred.weight(modifier)).layout.parameters
        assert got == ak.Array(eager.weight(modifier)).layout.parameters == {}, modifier
    assert graphed.materialize(deferred.partial_weight(include=["PS_ISR"])).layout.parameters == {}


def test_part_names_follow_the_naming_convention():
    part = SimpleNamespace(uri="root://x//store/data/ABC-123.root", tree="/Events;1", entry_start=0, entry_stop=60)
    assert pipeline.PartName({part.uri: "u-1"})(part) == "u-1_Events_0-60.parquet"
    assert pipeline.PartName({part.uri: "u-1"}, "DAS")(part) == "ABC-123_Events_0-60.parquet"
    assert pipeline.PartName({part.uri: "u-1"}, suffix="pkl")(part) == "u-1_Events_0-60.pkl"
    with pytest.raises(ValueError, match="naming convention"):
        pipeline.PartName({}, "uuid")(part)


def test_finish_hooks_shape_each_part(tmp_path, monkeypatch):
    events, path, uuid = _events(tmp_path, steps=((0, 6),))
    monkeypatch.setattr(pipeline, "available_object_systematics", {"A": _scale(1.1, 0.9)})
    paths = []

    def codec(value, destination, metadata):
        paths.append(destination)
        pipeline.write_parquet(value, destination, metadata)

    proc = _processor(["A"], output_location=str(tmp_path / "dump"), output_format="parquet", part_uuids={path: uuid},
                      dataset_name="ds", counters={}, name_convention="DAS", part_codec=codec,
                      sum_modifiers_matching="bTagSF", wo_btag_weights=("bTagSF", "absent"), lhe_index_sums=True, drop_lead_rho=True)
    ctx = Pipeline.vary_objects(proc, events, {"Photon": events.Photon})
    lead = gak.firsts(ctx.Photon.pt)
    sel = ~gak.is_none(lead)
    pt = lead[sel]
    weights = Weights(ctx.genWeight[sel], storeIndividual=True)
    weights.detached = ("D",)
    weights.add("D", gak.ones_like(pt, dtype="float64") * 4.0)
    weights.add("bTagSF", pt / 50.0, pt / 40.0, pt / 60.0)
    weights.end_corrections()
    two = gak.ones_like(pt, dtype="float64") * 2.0
    weights.add("other", two, two * 1.5, two * 0.5)
    proc.metadata = {"cut": gak.sum(pt)}
    record = gak.zip({"pt": pt, "lead_fixedGridRhoAll": pt, **weights.part_columns()}, depth_limit=1)
    lhe = {"weight_LHEScale": ctx.Photon.pt[sel]}
    _run_writes(Pipeline.finish(proc, record, weights, lhe, context=ctx, keep=pt > 45.0))

    assert sorted(os.path.relpath(p, tmp_path / "dump" / "ds") for p in paths) == [
        f"{label}/events_Events_0-6.parquet" for label in ("A_down", "A_up", "nominal")]
    gw = np.array([1.5, -2.0, 1.0, 0.5])
    for label, scale, other in (("nominal", 1.0, 2.0), ("A_up", 1.1, 1.0), ("A_down", 0.9, 1.0)):
        p = np.array([40.0, 55.0, 20.0, 70.0]) * scale
        weight = gw * 4.0 * (p / 50.0) * other / 4.0
        columns, meta = _table(tmp_path / "dump" / "ds" / label / "events_Events_0-6.parquet")
        sums = ["cut", "sum_weight_central", "sum_weight_central_wo_bTagSF"]
        nominal = ["sum_weight_LHEScale_0", "sum_weight_bTagSFDown", "sum_weight_bTagSFUp"]
        # the modifier sums follow coffea's set order
        assert list(meta)[:3] == sums and sorted(list(meta)[3:]) == (nominal if label == "nominal" else []), label
        assert float(meta["cut"]) == pytest.approx(p.sum()), label
        if label == "nominal":  # the written part: after keep
            assert meta["sum_weight_LHEScale_0"] == "125.0"
        assert float(meta["sum_weight_central"]) == pytest.approx(weight.sum()), label
        assert float(meta["sum_weight_central_wo_bTagSF"]) == pytest.approx((weight / (p / 50.0)).sum()), label
        kept = p > 45.0
        assert "lead_fixedGridRhoAll" not in columns, label
        assert columns["pt"] == pytest.approx(p[kept].tolist()), label
        assert columns["weight"] == pytest.approx(weight[kept].tolist()), label
        assert columns["weight_central"] == pytest.approx((weight / gw)[kept].tolist()), label
        assert columns["weight_D"] == pytest.approx([4.0] * int(kept.sum())), label


def test_own_systematics_and_weight_hooks(tmp_path, monkeypatch):
    events, _, _ = _events(tmp_path)
    seen = {}

    def record(kind):
        def function(weights, **kwargs):
            seen[kind] = sorted(kwargs)
            return weights
        return function

    monkeypatch.setattr(pipeline, "available_object_systematics", {"A": _scale(1.1, 0.9)})
    monkeypatch.setattr(pipeline, "available_weight_corrections", {"C": record("C"), "D": record("D")})
    monkeypatch.setattr(pipeline, "available_weight_systematics", {"S": record("S"), "T": record("T"), "LHEScale": None})

    class Own(_Bare):
        own_systematics = frozenset({"A", "T", "C"})

        def weight_arguments(self, events, photons, **extra):
            return {"events": events, "dataset": self.dataset_name}

        def lhe_columns(self, events, name):
            return {"lhe_" + name: events.genWeight}

    proc = Own(systematic_names=["A", "S", "T", "LHEScale"], year_tag=None, data_kind="mc", correction_names=["C", "D"],
               dataset_name="ds")
    ctx = Pipeline.vary_objects(proc, events, {"Photon": events.Photon})
    assert not isinstance(gak.firsts(ctx.Photon.pt), graphed.Varied)
    _, columns = Pipeline.event_weights(proc, events, events.Photon)
    assert seen == {"D": ["dataset", "events"], "S": ["dataset", "events"]} and list(columns) == ["lhe_LHEScale"]
    monkeypatch.setattr(pipeline, "available_object_corrections", {"A": lambda events, year: 1 / 0, "B": lambda events, year: "B"})
    proc.correction_names = ["A", "B"]
    assert Pipeline.apply_object_corrections(proc, events) == "B"


def test_modifier_weight_follows_the_object_universe(tmp_path, monkeypatch):
    events, _, _ = _events(tmp_path, steps=((0, 6),))
    monkeypatch.setattr(pipeline, "available_object_systematics", {"A": _scale(1.1, 0.9)})
    ctx = Pipeline.vary_objects(_processor(["A"]), events, {"Photon": events.Photon})
    pt = gak.sum(ctx.Photon.pt, axis=1)
    weights = Weights(ctx.genWeight, storeIndividual=True)
    weights.add("sf", gak.ones_like(pt, dtype="float64"), pt / 50.0)
    gw = np.array([1.5, -2.0, 3.0, 1.0, 0.5, 2.0])
    total = np.array([70.0, 55.0, 0.0, 30.0, 70.0, 0.0])
    for label, scale in (("nominal", 1.0), ("A_up", 1.1), ("A_down", 0.9)):
        up = graphed.materialize(gs.member_of(weights.weight("sfUp"), label)).tolist()
        down = graphed.materialize(gs.member_of(weights.weight("sfDown"), label)).tolist()
        assert up == pytest.approx((gw * total * scale / 50.0).tolist()), label
        assert down == pytest.approx([g / (t * scale / 50.0) if t else float("inf") * np.sign(g) for g, t in zip(gw, total)]), label


def test_fatjet_variation_fields_are_vary_families(tmp_path):
    events, _, _ = _events(tmp_path, FatJet=_jets([[250.0], [], [300.0], [], [], [410.0]]))
    assert not isinstance(gak.firsts(Pipeline.vary_objects(_processor([]), events, {}).FatJet.pt), graphed.Varied)
    ctx = Pipeline.vary_objects(_processor([], jerc_collections=("Jet", "FatJet")), events, {"Photon": events.Photon})
    pt = gak.firsts(ctx.FatJet.pt)
    assert set(gs.labels(pt)) == {"nominal", "X_up", "X_down"}
    assert graphed.materialize(gs.universe(pt, "X_up")).tolist() == [300.0, None, 360.0, None, None, 492.0]


def test_driver_saves_the_workflow_output(tmp_path):
    from coffea import processor, util

    from higgs_dna.scripts.run_analysis import run_executor

    class Nothing(_FirstUse):
        def output(self, values):
            return {"seen": sorted(values)}

    _, path, _ = _events(tmp_path)
    args = SimpleNamespace(schema="nano", chunk=3, max=None, timeout=60, save=str(tmp_path / "out.coffea"),
                           format="root", skipbadfiles=False)
    run_executor(args, processor.IterativeExecutor(), {"A": [path]}, Nothing())
    assert util.load(str(tmp_path / "out.coffea")) == {"seen": ["A"]}


@pytest.mark.parametrize("listed", ["correction", "systematic"])
def test_detached_weight_is_found_by_its_registry_prefix(tmp_path, monkeypatch, listed):
    events, _, _ = _events(tmp_path)

    def btag(weights, events, **kwargs):
        weights.add("bTagFixedWP", gak.ones_like(weights._weight, dtype="float64") * 4.0)
        return weights

    key = "bTagFixedWP_PNetTight"
    monkeypatch.setattr(pipeline, "available_weight_corrections", {key: btag})
    monkeypatch.setattr(pipeline, "available_weight_systematics", {key: lambda weights, **kwargs: weights})
    proc = _processor([key] if listed == "systematic" else [], correction_names=[key] if listed == "correction" else [],
                      dataset_name="ds", detached_weights=("bTagFixedWP",), nano_version=12, bTagEffFileName=None)
    weights, _ = Pipeline.event_weights(proc, events, events.Photon)
    columns = weights.part_columns()
    gw = [1.5, -2.0, 3.0, 1.0, 0.5, 2.0]
    factor = 4.0 if listed == "correction" else 1.0
    assert weights.detached == ("bTagFixedWP",)
    assert graphed.materialize(columns["weight_bTagFixedWP"]).tolist() == [factor] * 6
    assert graphed.materialize(columns["weight"]).tolist() == pytest.approx(gw)


@pytest.mark.parametrize("year", [{}, {"ds": ["2026"]}], ids=["no_year", "no_golden_json"])
def test_data_without_a_golden_json_skips_the_lumi_mask(tmp_path, caplog, year):
    import logging

    events, _, _ = _events(tmp_path)

    proc = _Begin(year=year, corrections={}, systematics={})
    with caplog.at_level(logging.WARNING):
        out = Pipeline.begin(proc, events)
    assert int(graphed.materialize(gak.num(out.run, axis=0))) == 6
    assert any("[ lumimask ] Skip now!" in r.getMessage() for r in caplog.records)
    proc.lumi_mask_optional = False
    with pytest.raises(KeyError):
        Pipeline.begin(proc, events)


def _histogram():
    import hist

    return hist.Hist(hist.axis.StrCategory([], growth=True, name="dataset"), hist.axis.Regular(7, 0.0, 1.0, name="x"),
                     storage=hist.storage.Weight())


class _Filled(Pipeline):
    """Fills one histogram and counts the rows, deferred."""

    def __init__(self):
        pass

    def process(self, events):
        import hist.graphed as hg

        h = hg.Hist(*_histogram().axes, storage=_histogram().storage_type())
        h.fill(dataset=events.metadata["dataset"], x=events.x, weight=events.w)
        return {"counters": {"nTot": gak.num(events.x, axis=0)}, "writes": [], "hists": {"h": h}}

    def postprocess(self, accumulator):
        return accumulator


def test_driver_reads_parquet_and_accumulates_histograms_per_chunk(tmp_path):
    from coffea import processor, util

    from higgs_dna.scripts.run_analysis import run_executor

    class Eager(processor.ProcessorABC):
        def process(self, events):
            h = _histogram().fill(dataset=events.metadata["dataset"], x=events.x, weight=events.w)
            n = len(events)
            return {"h": h, events.metadata["dataset"]: {"nTot": n, "nPos": n, "nNeg": 0, "nEff": n, "genWeightSum": float(n)}}

        def postprocess(self, accumulator):
            return accumulator

    rng = np.random.default_rng(3)
    files = []
    for i, n in enumerate((5, 7)):
        files.append(str(tmp_path / f"part{i}.parquet"))
        ak.to_parquet(ak.Array({"x": rng.uniform(0, 1, n), "w": rng.normal(1.0, 0.3, n)}), files[-1])
    saved = {}
    for kind, proc in (("deferred", _Filled()), ("eager", Eager())):
        args = SimpleNamespace(schema="base", chunk=3, max=None, timeout=60, save=str(tmp_path / f"{kind}.coffea"),
                               format="parquet", skipbadfiles=False)
        run_executor(args, processor.IterativeExecutor(), {"A": files[:1], "B": files}, proc)
        saved[kind] = util.load(str(tmp_path / f"{kind}.coffea"))
    deferred, eager = saved["deferred"], saved["eager"]
    assert sorted(deferred) == sorted(eager) == ["A", "B", "h"]
    assert {k: deferred[k] for k in "AB"} == {k: eager[k] for k in "AB"}
    assert {k: eager[k]["nTot"] for k in "AB"} == {"A": 5, "B": 12}
    assert list(deferred["h"].axes[0]) == list(eager["h"].axes[0]) == ["A", "B"]
    assert deferred["h"].view().tobytes() == eager["h"].view().tobytes()


@pytest.mark.parametrize("listed", ["correction", "systematic"])
def test_btag_eff_file_reaches_the_list_that_names_bTagFixedWP(tmp_path, monkeypatch, listed):
    events, _, _ = _events(tmp_path)
    seen = {}

    def record(kind):
        def function(weights, **kwargs):
            seen[kind] = kwargs.get("bTagEffFileName")
            return weights
        return function

    key = "bTagFixedWP_deepJetTight"
    monkeypatch.setattr(pipeline, "available_weight_corrections", {key: record("C"), "Other": record("C")})
    monkeypatch.setattr(pipeline, "available_weight_systematics", {key: record("S"), "Other": record("S")})
    names = {"correction": ([key], ["Other"]), "systematic": (["Other"], [key])}[listed]
    kw = dict(correction_names=names[0], dataset_name="ds", bTagEffFileName="eff.json", nano_version=12)
    Pipeline.event_weights(_processor(names[1], detached_weights=("bTagFixedWP",), **kw), events, events.Photon)
    assert seen == ({"C": "eff.json", "S": None} if listed == "correction" else {"C": None, "S": "eff.json"})
    seen.clear()
    Pipeline.event_weights(_processor(names[1], **kw), events, events.Photon)
    assert seen == {"C": None, "S": None}
    with pytest.raises(SystemExit):
        kw.update(nano_version=11, correction_names=["bTagFixedWP_PNetTight"])
        Pipeline.event_weights(_processor([], detached_weights=("bTagFixedWP",), **kw), events, events.Photon)


@pytest.mark.parametrize("length", [7, None])
def test_lhe_pdf_pads_to_its_length_and_absent_lhe_weights_are_logged(tmp_path, monkeypatch, caplog, length):
    pdf = [[float(i + j) for j in range(n)] for i, n in enumerate((5, 4, 5, 3, 5, 4))]
    events, _, _ = _events(tmp_path, steps=((0, 6),), LHEPdfWeight=ak.Array(pdf))
    monkeypatch.setattr(pipeline, "available_weight_corrections", {})
    monkeypatch.setattr(pipeline, "available_weight_systematics", {"LHEScale": None, "LHEPdf": None})
    proc = _processor(["LHEScale", "LHEPdf"], correction_names=[], dataset_name="ds", lhe_pdf_length=length)
    with caplog.at_level(logging.INFO, logger=pipeline.logger.name):
        _, columns = Pipeline.event_weights(proc, events, events.Photon)
    assert list(columns) == ["nweight_LHEPdf", "weight_LHEPdf"]
    assert [r.getMessage() for r in caplog.records if "Weights in dataset" in r.getMessage()] == ["No LHEScale Weights in dataset ds"]
    plan = graphed.aggregate_plan(*columns.values(), reduce=list, combine=operator.add, empty=list)
    nweight, weight = SequentialRunner().run(plan).value
    full = [row + [1.0] * (7 - len(row)) for row in pdf] if length else pdf
    assert nweight.tolist() == [len(row) - 2 for row in full]
    assert ak.to_list(weight) == [row[:-2] for row in full]


def test_part_writer_logs_empty_parts_and_inserts_the_lhe_index_sums(caplog):
    seen = []
    part = ak.Array({"weight": [1.0, 2.0], "weight_LHEScale": [[1.0, 2.0], [3.0, 4.0]], "weight_LHEPdf": [[0.5], [0.25]]})
    meta = {"cut": "1", "sum_weight_central": "3", "sum_weight_central_wo_bTagSF": "2", "sum_weight_bTagSFUp": "4"}
    rows = {pipeline._ROWS: "2"}
    pipeline._write_part(part, "d", {**rows, **meta}, lambda a, d, m: seen.append(m), lhe_index_sums=True)
    assert list(seen[0].items()) == [*list(meta.items())[:3], ("sum_weight_LHEScale_0", "4.0"), ("sum_weight_LHEScale_1", "6.0"),
                                     ("sum_weight_LHEPdf_0", "0.75"), ("sum_weight_bTagSFUp", "4")]
    pipeline._write_part(part, "d", {**rows, "cut": "1"}, lambda a, d, m: seen.append(m), lhe_index_sums=True)
    assert list(seen[1]) == ["cut", "sum_weight_LHEScale_0", "sum_weight_LHEScale_1", "sum_weight_LHEPdf_0"]
    with caplog.at_level(logging.INFO, logger=pipeline.logger.name):
        pipeline._write_part(part[:0], "d", {pipeline._ROWS: "0", **meta}, lambda a, d, m: seen.append(m), lhe_index_sums=False)
        pipeline._write_part(part[:0], "d", {**rows, **meta}, lambda a, d, m: seen.append(m), lhe_index_sums=False)
        pipeline._write_part(part, "d", {**rows, **meta}, lambda a, d, m: seen.append(m), lhe_index_sums=False)
    assert seen[2] == seen[3] == seen[4] == meta
    assert [r.getMessage() for r in caplog.records if r.name == pipeline.logger.name] == ["No surviving events in this run!"]


def test_empty_part_log_counts_the_rows_before_keep(tmp_path, caplog):
    events, path, uuid = _events(tmp_path, steps=((0, 6),))
    proc = _processor([], output_location=str(tmp_path / "dump"), output_format="parquet", part_uuids={path: uuid},
                      dataset_name="ds", counters={}, metadata={})
    n = gak.num(events.Photon.pt, axis=1)
    record = gak.zip({"n": n}, depth_limit=1)
    with caplog.at_level(logging.INFO, logger=pipeline.logger.name):
        _run_writes(Pipeline.finish(proc, record, keep=n > 10))
        assert not [r for r in caplog.records if r.name == pipeline.logger.name]
        _run_writes(Pipeline.finish(proc, record[n > 10]))
    assert [r.getMessage() for r in caplog.records if r.name == pipeline.logger.name] == ["No surviving events in this run!"]


@pytest.mark.parametrize("kind, year, removed", [("data", "2022postEE", True), ("data", "2018", False), ("mc", "2022postEE", False)])
def test_prepare_photons_runs_the_photon_prelude_in_order(tmp_path, monkeypatch, kind, year, removed):
    events, _, _ = _events(tmp_path, **{f"PV_{c}": np.zeros(6, np.float32) for c in "xyz"})
    calls = []
    monkeypatch.setattr(pipeline, "remove_EcalBadCalibCrystal_events", lambda e: calls.append("ecal") or e[gak.num(e.Photon.pt, axis=1) > 0])
    monkeypatch.setattr(pipeline, "add_photon_SC_eta", lambda photons, pv: calls.append("sc") or photons)

    class Prelude(_Bare):
        def add_zero_photon_mass_and_charge(self, photons):
            calls.append("zero")
            return photons

    out = Pipeline.prepare_photons(Prelude(data_kind=kind, dataset_name="ds", year={"ds": [year]}), events)
    assert calls == (["ecal"] if removed else []) + ["zero", "sc"]
    assert int(graphed.materialize(gak.num(out.run, axis=0))) == (4 if removed else 6)


def test_part_directory_hook_places_the_parts(tmp_path):
    events, path, uuid = _events(tmp_path, steps=((0, 6),))

    class Flat(_Bare):
        def part_directory(self, label):
            return os.path.join(self.output_location, self.dataset_name)

    proc = Flat(output_location=str(tmp_path / "dump"), output_format="parquet", part_uuids={path: uuid},
                dataset_name="ds", data_kind="mc", counters={}, metadata={})
    _run_writes(Pipeline.finish(proc, gak.zip({"n": gak.num(events.Photon.pt, axis=1)}, depth_limit=1)))
    assert os.listdir(tmp_path / "dump" / "ds") == [f"{uuid}_Events_0-6.parquet"]


def test_no_systematics_when_the_workflow_applies_none(tmp_path):
    events, _, _ = _events(tmp_path)

    proc = _Begin(year={}, corrections={}, systematics={"ds": ["NotASystematic"]})
    with pytest.raises(ValueError, match="NotASystematic"):
        Pipeline.begin(proc, events)
    proc.apply_systematics = False
    Pipeline.begin(proc, events)
    assert proc.systematic_names == []


_recorded = []


class _Records(Pipeline):
    def __init__(self):
        pass

    def process(self, events):
        n = gak.num(events.run, axis=0)
        _recorded.append(weakref.ref(n.session))
        return {"counters": {"nTot": n}, "writes": []}

    def postprocess(self, accumulator):
        return accumulator


@pytest.mark.parametrize("fmt", ["root", "parquet"])  # parquet records into the default Session
def test_driver_runs_the_plans_without_the_recording(tmp_path, monkeypatch, fmt):
    from coffea import processor, util

    from higgs_dna.scripts.run_analysis import run_executor

    alive, run = [], SequentialRunner.run

    def spy(self, *args, **kwargs):
        alive.append([ref() is not None for ref in _recorded])
        return run(self, *args, **kwargs)

    monkeypatch.setattr(SequentialRunner, "run", spy)
    _recorded.clear()
    if fmt == "root":
        _, path, _ = _events(tmp_path)
    else:
        path = str(tmp_path / "events.parquet")
        ak.to_parquet(ak.Array({"run": np.ones(6, np.uint32)}), path)
    args = SimpleNamespace(schema="nano" if fmt == "root" else "base", chunk=3, max=None, timeout=60,
                           save=str(tmp_path / "out.coffea"), format=fmt, skipbadfiles=False)
    run_executor(args, processor.IterativeExecutor(), {"A": [path]}, _Records())
    assert alive == [[False]]
    assert int(util.load(args.save)["A"]["nTot"]) == 6


def test_weights_iterate_in_coffeas_set_order():
    # set(dict) presizes its table where coffea's set(dict.keys()) grows it: same names, another order
    rng = np.random.default_rng(3)
    cols = {f"w{i}": rng.uniform(0.5, 1.5, 64) for i in range(22)}
    src = graphed.awkward.from_awkward("events", ak.zip(cols), session=graphed.new_session())
    port, coffea = Weights(src.w0, storeIndividual=True), CoffeaWeights(64, storeIndividual=True)
    for name, col in cols.items():
        port.add(name, src[name], src[name], src[name])
        coffea.add(name, col.copy(), col.copy(), col.copy())
    assert list(port.variations) == list(coffea.variations)
    assert _bits(port.partial_weight(exclude=["w0"])) == _bits(coffea.partial_weight(exclude=["w0"]))


@pytest.mark.parametrize("extra, expected", [({}, None), ({"PSWeight": ak.Array([[1.0] * 4] * 6)}, [[1.0] * 4] * 6)],
                         ids=["no_psweight", "psweight"])
def test_begin_hands_parton_shower_the_source_psweight(tmp_path, extra, expected):
    events, _, _ = _events(tmp_path, **extra)

    proc = _Begin(year={}, corrections={}, systematics={})
    Pipeline.begin(proc, events)
    source = Pipeline.weight_arguments(proc, events, None)["source_psweight"]
    assert (source if source is None else graphed.materialize(source).tolist()) == expected
