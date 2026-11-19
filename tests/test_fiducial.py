import logging

import awkward as ak
import graphed
import graphed.systematics as gs
import numpy as np
import pyarrow.parquet as pq
import pytest
from coffea.analysis_tools import Weights
from graphed.awkward import gak

from higgs_dna.workflows import fiducial
from higgs_dna.workflows.pipeline import Weights as PipelineWeights


def deferred(array):
    return graphed.awkward.from_awkward("events", array, session=graphed.new_session())


COUNTS = np.random.default_rng(0).integers(0, 3, 200)


def _jet_values(dtype, seed):
    rng = np.random.default_rng(seed)
    counts = COUNTS
    values = rng.normal(0, 50, counts.sum()).astype(dtype)
    values[rng.random(values.size) < 0.2] = np.nan
    values[rng.random(values.size) < 0.1] = 0.0
    return ak.unflatten(values, counts)


def _upstream_tau_jc(tau_jc_list):
    tau_jc_array = ak.Array(tau_jc_list)
    tau_jc = ak.max(tau_jc_array, axis=0)
    tau_jc = ak.where(tau_jc == 0, -999, tau_jc)
    return ak.fill_none(tau_jc, -999.0)


def _finish(tau_jc):
    return ak.fill_none(ak.where(tau_jc == 0, -999, tau_jc), -999.0)


def _same(a, b):
    fa, fb = ak.to_buffers(ak.to_packed(a)), ak.to_buffers(ak.to_packed(b))
    return fa[0] == fb[0] and fa[2].keys() == fb[2].keys() and all(fa[2][k].tobytes() == fb[2][k].tobytes() for k in fa[2])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_max_over_jets_is_upstream_max_eager_and_deferred(dtype):
    # all-NaN entries in the first array make a fold that starts from it (not -inf) disagree
    lists = [_jet_values(dtype, seed) for seed in range(10)]
    lists[0] = ak.where(np.isnan(lists[1]), np.nan, lists[0])
    want = _upstream_tau_jc(lists)
    assert _same(_finish(fiducial._max_over_jets(lists)), want)
    src = deferred(ak.zip({f"t{i}": v for i, v in enumerate(lists)}, depth_limit=1))
    got = graphed.materialize(_finish(fiducial._max_over_jets([src[f"t{i}"] for i in range(10)])))
    assert _same(got, want)


def test_write_part_lhe_sums_per_index_and_empty_message(tmp_path, caplog):
    # upstream: metadata[f"sum_weight_{name}_{index}"] = str(elem) over ak.sum(column, axis=0), nominal part only
    scale = ak.Array(np.arange(12, dtype=np.float32).reshape(4, 3) / 7)
    part = ak.zip({"weight": np.ones(4), "weight_LHEScale": scale}, depth_limit=1)
    fiducial._write_part(part, str(tmp_path / "a.parquet"), {"sum_genw_presel": "1"})
    metadata = {k.decode(): v.decode() for k, v in pq.read_schema(tmp_path / "a.parquet").metadata.items()}
    assert {k: v for k, v in metadata.items() if k.startswith("sum_weight_LHE")} == {
        f"sum_weight_LHEScale_{i}": str(elem) for i, elem in enumerate(ak.sum(scale, axis=0))
    }
    assert metadata["sum_genw_presel"] == "1"
    with caplog.at_level(logging.INFO, logger=fiducial.logger.name):
        fiducial._write_part(part[:0], str(tmp_path / "b.parquet"), {})
        fiducial._write_part(part, str(tmp_path / "c.parquet"), {})
    assert [r.message for r in caplog.records] == ["No surviving events in this run!"]


@pytest.mark.parametrize("btag_sf", [False, True])
def test_wo_btag_sum_divides_by_the_btag_partial(btag_sf):
    # upstream: sum(weight() / partial_weight(include=["bTagSF"])); float32 genWeight alone shows the float64 ones division
    rng = np.random.default_rng(5)
    gen = rng.uniform(0.5, 2, 50).astype(np.float32)
    sf = rng.uniform(0.8, 1.2, 50)
    coffea = Weights(50, storeIndividual=True)
    coffea._weight = gen.copy()
    if btag_sf:
        coffea.add("bTagSF", sf)
    want = ak.sum(coffea.weight() / coffea.partial_weight(include=["bTagSF"]))

    src = deferred(ak.zip({"genWeight": gen, "sf": sf}))
    weights = PipelineWeights(src.genWeight, storeIndividual=True)
    if btag_sf:
        weights.add("bTagSF", src.sf)
    processor = object.__new__(fiducial.HggFiducialProcessor)
    processor.data_kind, processor.btag_partial = "mc", weights.partial_weight(include=["bTagSF"])
    part = gak.zip({"weight": weights.weight()})
    metadata = processor.part_metadata(part, "nominal", [])
    got = graphed.materialize(metadata["sum_weight_central_wo_bTagSF"])
    assert type(got) is type(want) and str(got) == str(want)
    if not btag_sf:
        assert str(graphed.materialize(metadata["sum_weight_central"])) != str(want)


def test_wo_btag_sum_takes_the_labels_member_of_a_varied_partial():
    rng = np.random.default_rng(1)
    gen = rng.uniform(0.5, 2, 20).astype(np.float32)
    sf, sf_up = rng.uniform(0.8, 1.2, 20), rng.uniform(0.8, 1.2, 20)
    src = deferred(ak.zip({"gen": gen, "sf": sf, "sf_up": sf_up}))
    weights = PipelineWeights(src.gen, storeIndividual=True)
    weights.add("bTagSF", graphed.vary(src.sf, "jer", composes_as_union=True, up=src.sf_up, down=src.sf * 0.9))
    weights.end_corrections()
    processor = object.__new__(fiducial.HggFiducialProcessor)
    processor.data_kind, processor.btag_partial = "mc", weights.partial_weight(include=["bTagSF"])
    for label, member_sf in (("nominal", sf), ("jer_up", sf_up)):
        part = gs.member_of(gak.zip({"weight": weights.part_columns(label)["weight"]}), label)
        got = graphed.materialize(processor.part_metadata(part, label, [])["sum_weight_central_wo_bTagSF"])
        assert str(got) == str(ak.sum(gen * member_sf / member_sf)), label
