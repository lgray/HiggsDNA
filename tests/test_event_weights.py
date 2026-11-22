import json
import os
from importlib import resources

import awkward as ak
import correctionlib
import graphed
import numpy as np
import pytest
from coffea.analysis_tools import Weights as CoffeaWeights
from coffea.nanoevents import NanoAODSchema, NanoEventsFactory
from graphed.awkward import from_awkward, gnano

from higgs_dna.systematics import event_weight_systematics as ews
from higgs_dna.utils.misc_utils import choose_jet, evaluate_ctag_wp

SAMPLES = os.path.join(os.path.dirname(__file__), "samples", "skimmed_nano")


def _nano(name, deferred):
    path = os.path.join(SAMPLES, name)
    if deferred:
        events = NanoEventsFactory.from_root({path: {"object_path": "Events", "steps": [[0, 100]]}},
                                             schemaclass=NanoAODSchema, mode="graphed", metadata={"dataset": "ds"}).events()
        return gnano.events(events, is_data=False)
    return NanoEventsFactory.from_root({path: "Events"}, schemaclass=NanoAODSchema, mode="virtual").events()


def _bits(x):
    x = np.asarray(x)
    return x.dtype, x.tobytes()


@pytest.mark.parametrize("calculate", [
    lambda ev: ews.calculate_NNLOPS_sf(ev, "GluGluHToGG_M125", "mcatnlo"),
    lambda ev: ews.calculate_NNLOPS_sf(ev, "GluGluHToGG_M125", "powheg"),
    lambda ev: ews.calculate_minnlops_lightquarks_sf(ev, "ddH_M125"),
], ids=["nnlops_mcatnlo", "nnlops_powheg", "minnlops_ddH"])
def test_per_chunk_kernels_match_the_eager_path(calculate):
    eager = calculate(_nano("ggH_M125_amcatnlo_v13.root", deferred=False))
    deferred = calculate(_nano("ggH_M125_amcatnlo_v13.root", deferred=True))
    assert isinstance(deferred, graphed.Array)
    assert _bits(graphed.materialize(deferred)) == _bits(eager)
    assert np.any(np.asarray(eager) != 1.0)


@pytest.mark.parametrize("sample, message", [
    ("ttH_M125_2017.root", "Expected 1 or 2 outgoing partons per event"),
    ("DYJetsToLL--UL17_v6-v2_109_Skim.root", "Expected exactly one Higgs boson per event"),
])
def test_minlo_nnlops_checks_still_raise_per_chunk(sample, message):
    with pytest.raises(ValueError, match=message):
        ews.calculate_MiNLO_NNLOPS_sf(_nano(sample, deferred=False), "GluGluHToGG", "powheg")
    deferred = ews.calculate_MiNLO_NNLOPS_sf(_nano(sample, deferred=True), "GluGluHToGG", "powheg")
    with pytest.raises(Exception, match=message):
        graphed.materialize(deferred)


def test_masked_assign_is_numpy_masked_assignment():
    rng = np.random.default_rng(3)
    pt = rng.uniform(5.0, 100.0, 200)
    pt[[3, 17]] = np.nan
    base = np.ones_like(pt)
    expected = base.copy()
    for mask in (pt < 20, (pt >= 20) & (pt < 75), pt >= 75, pt > 1e9):
        values = rng.uniform(0.9, 1.1, int(mask.sum()))
        expected[mask] = values
        base = ews._masked_assign(ak.Array(base), ak.Array(mask), ak.Array(values))
    assert _bits(base) == _bits(expected)

    deferred = from_awkward("pt", ak.Array(pt))
    masks = (deferred < 20, (deferred >= 20) & (deferred < 75))
    got = ews._masked_assign(ews._masked_assign(ak.ones_like(deferred, dtype=np.float64), masks[0], deferred[masks[0]] * 2.0),
                             masks[1], deferred[masks[1]] * 3.0)
    want = np.ones_like(pt)
    want[pt < 20] = pt[pt < 20] * 2.0
    want[(pt >= 20) & (pt < 75)] = pt[(pt >= 20) & (pt < 75)] * 3.0
    assert _bits(graphed.materialize(got)) == _bits(want)


def test_ctag_wps_cuts_compare_as_the_per_jet_index_loop():
    # pn_b_vs_c = float32(0.09) sits above the 0.09 cut in float64 and on it in float32: WP 42 vs 43
    with resources.open_text("higgs_dna.metaconditions", "Era2022_v1.json") as f:
        meta = json.load(f)
    year = "2022postEE"
    f32 = np.float32
    jets = ak.zip({
        "hFlav": [[4, 5, 0], [], [4]],
        "eta": ak.values_astype(ak.Array([[0.5, -1.2, 2.0], [], [0.3]]), f32),
        "pt": ak.values_astype(ak.Array([[45.0, 60.0, 30.0], [], [80.0]]), f32),
        "pn_b_plus_c": ak.values_astype(ak.Array([[0.8, 0.95, 0.1], [], [0.9]]), f32),
        "pn_b_vs_c": ak.values_astype(ak.Array([[0.09, 0.5, 0.2], [], [0.09]]), f32),
    })
    events = ak.zip({"event": np.arange(3, dtype=np.uint64), "sel_jets": jets}, depth_limit=1)
    weights = CoffeaWeights(size=3, storeIndividual=True)
    weights._weight = np.ones(3)
    got = ews.cTagSF_WPs(events, weights, meta, is_correction=True, year=year).weight()

    file = os.path.join(os.path.dirname(ews.__file__), "JSONs/cTagSF/2022_Summer22EE/flavTaggingSF_2022postEE.json.gz")
    evaluator = correctionlib.CorrectionSet.from_file(file)["ParticleNetAK4_pseudocontinuous"]
    n_jets = ak.num(jets)
    sf = ak.ones_like(events.event)
    for i in range(int(ak.max(n_jets))):
        wp = evaluate_ctag_wp(meta["HPC_ctag_WPs"][year]["wps"], choose_jet(jets.pn_b_plus_c, i, -1),
                              choose_jet(jets.pn_b_vs_c, i, -1))
        nth = evaluator.evaluate("central", choose_jet(jets.hFlav, i, 0), ak.where(wp != -1, wp, 0),
                                 choose_jet(abs(jets.eta), i, -999.), choose_jet(jets.pt, i, -999.))
        sf = sf * ak.where((n_jets > i) & (wp != -1), nth, ak.ones_like(events.event))
    assert _bits(got) == _bits(ak.to_numpy(sf))


@pytest.mark.parametrize("sample", ["ttH_M125_2017.root", "ggH_M125_amcatnlo_v13.root"])
def test_associated_decay_labels_deferred_match_eager(sample):
    from higgs_dna.tools.gen_helpers import label_associated_decay
    from higgs_dna.workflows import workflows

    with resources.open_text("higgs_dna.metaconditions", "Era2022_v1.json") as f:
        meta = json.load(f)
    p = workflows["stxs"](metaconditions=meta, year={"x": ["2022postEE"]}, nano_version=13, apply_trigger=True,
                          output_location=None)
    kw = {"default_label": "unclassified", "raise_on_overlap": True, "particle_type_map": p.associated_decay_particle_map}
    eager, eager_masks = label_associated_decay(_nano(sample, deferred=False), p.associated_decay_config, **kw)
    labels, masks = label_associated_decay(_nano(sample, deferred=True), p.associated_decay_config, **kw)
    assert ak.to_list(graphed.materialize(labels)) == ak.to_list(eager)
    for name, mask in masks.items():
        assert ak.to_list(graphed.materialize(mask)) == ak.to_list(eager_masks.get(name, ak.zeros_like(eager, dtype=bool)))
    if sample.startswith("ttH"):
        assert set(ak.to_list(eager)) - {"unclassified"}


def test_count_decay_products_is_isin():
    from higgs_dna.tools.gen_helpers import _count_decay_products

    gen = _nano("ttH_M125_2017.root", deferred=False).GenPart
    pdg_ids = tuple(range(1, 9))
    expected = np.isin(ak.to_numpy(ak.flatten(np.abs(gen.pdgId))), pdg_ids).sum()
    assert int(ak.sum(_count_decay_products(gen, "n_q", {"n_q": pdg_ids}))) == expected > 0
    assert int(ak.sum(_count_decay_products(gen, "n_none", {"n_none": ()}))) == 0


def test_associated_decay_overlap_check_raises_per_chunk():
    from higgs_dna.tools.gen_helpers import label_associated_decay

    config = [{
        "associate": {"pdgId": 6, "multiplicity": 2},
        "decay": {"pdgId": 24, "relationship_to_associate": "child"},
        "categories": {"any_a": {}, "any_b": {}},  # both match every valid event
        "orthogonal_categories": True,
    }]
    with pytest.raises(ValueError, match="Orthogonal categories requested but overlap found"):
        label_associated_decay(_nano("ttH_M125_2017.root", deferred=False), config)
    labels, _ = label_associated_decay(_nano("ttH_M125_2017.root", deferred=True), config)
    with pytest.raises(Exception, match="Orthogonal categories requested but overlap found"):
        graphed.materialize(labels)


def test_associated_decay_deferred_validates_and_names_its_arguments():
    from higgs_dna.tools.gen_helpers import label_associated_decay

    config = [{"associate": {"pdgId": 6, "multiplicity": 2}, "decay": {"pdgId": 24, "relationship_to_associate": "child"},
               "categories": {"ttH_lep": {"n_lep": 2, "n_nu": 2}}}]
    with pytest.raises(ValueError, match="n_higgs must be at least 1"):
        label_associated_decay(_nano("ttH_M125_2017.root", deferred=True), [dict(config[0], n_higgs=0)])
    events = _nano("ttH_M125_2017.root", deferred=True)
    label_associated_decay(events, config)
    labels, _ = label_associated_decay(events, config, default_label="other")
    eager, _ = label_associated_decay(_nano("ttH_M125_2017.root", deferred=False), config, default_label="other")
    assert ak.to_list(graphed.materialize(labels)) == ak.to_list(eager)
    assert {"other", "ttH_lep"} <= set(ak.to_list(eager))


@pytest.mark.parametrize("sample, counted", [("ggH_M125_amcatnlo_v13.root", False), ("ttH_M125_2017.root", True)])
def test_eager_classification_skips_mask_work_on_chunks_it_drops(monkeypatch, sample, counted):
    from higgs_dna.tools import gen_helpers

    calls = []
    real = gen_helpers._count_decay_products
    monkeypatch.setattr(gen_helpers, "_count_decay_products", lambda *a: calls.append(1) or real(*a))
    config = {"associate": {"pdgId": 6, "multiplicity": 2},
              "decay": {"pdgId": 24, "relationship_to_associate": "child"}, "categories": {"had": {"n_q": 4}}}
    gen_helpers.classify_associated_decay(_nano(sample, deferred=False), **config)
    assert bool(calls) is counted


class _AddedNames:
    def __init__(self, n):
        self._weight = np.ones(n)
        self.names = []

    def add(self, name, weight, weightUp, weightDown):
        self.names.append(name)


@pytest.mark.parametrize("width, added", [(1, []), (3, ["PS_ISR"]), (4, ["PS_ISR", "PS_FSR"])])
@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("deferred", [False, True])
def test_parton_shower_skips_where_upstreams_subscript_raises(width, added, rows, deferred):
    events = ak.Array({"PSWeight": [[1.0] * width] * max(rows, 1)})[:rows]
    if deferred:
        events = from_awkward(f"ps_{width}_{rows}", events)
    weights = ews.PartonShower(None, events, _AddedNames(rows), "ds")
    assert weights.names == (["PS_ISR", "PS_FSR"] if rows == 0 else added)


@pytest.mark.parametrize("width, added", [(1, []), (3, ["PS_ISR"]), (4, ["PS_ISR", "PS_FSR"])])
def test_parton_shower_heads_once(monkeypatch, width, added):
    events = from_awkward(f"ps_once_{width}", ak.Array({"PSWeight": [[1.0] * width] * 3}))
    heads, head = [], ews.graphed.head
    monkeypatch.setattr(ews.graphed, "head", lambda array, n: heads.append(n) or head(array, n))
    weights = ews.PartonShower(None, events, _AddedNames(3), "ds")
    assert weights.names == added and heads == [1]


@pytest.mark.parametrize("width, rows, added, heads", [(4, 0, ["PS_ISR", "PS_FSR"], [1]), (1, 3, [], [1, 1]), (1, 0, ["PS_ISR", "PS_FSR"], [1, 0]),
                                                       (3, 3, ["PS_ISR"], [1, 1]), (3, 0, ["PS_ISR", "PS_FSR"], [1, 0])])
def test_parton_shower_heads_the_selection_only_for_a_short_source(monkeypatch, width, rows, added, heads):
    # heads: the rows each head returns; the source shows 1, the selection 0 when it keeps nothing
    source = from_awkward(f"ps_src_{width}_{rows}", ak.Array({"PSWeight": [[1.0] * width] * 3}))
    selected = source[source.PSWeight[:, 0] > (0.0 if rows else 2.0)]
    seen, head = [], ews.graphed.head
    monkeypatch.setattr(ews.graphed, "head", lambda array, n: seen.append(head(array, n)) or seen[-1])
    weights = ews.PartonShower(None, selected, _AddedNames(rows), "ds", source_psweight=source.PSWeight)
    assert weights.names == added and [len(h) for h in seen] == heads
