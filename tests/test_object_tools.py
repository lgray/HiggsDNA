import json
import os
import tempfile
from importlib import resources

import awkward as ak
import numpy as np
import pytest
import xgboost
from graphed.awkward.projection import project_buffers

from higgs_dna.tools.flow_corrections import calculate_flow_corrections
from higgs_dna.tools.Frixione_helper import pass_approximate_frixione_isolation
from higgs_dna.tools.photonid_mva import load_photonid_mva_run3
from higgs_dna.tools.SC_eta import add_photon_SC_eta
from higgs_dna.tools.xgb_loader import load_bdt, predict
from tests.test_object_systematics import GGH, STEPS, _equal, _events, _per_chunk_eager, _run, _vary

# NanoAOD without Photon.superclusterEta, with gen-matched photons
TTH = os.path.join(os.path.dirname(__file__), "samples", "skimmed_nano", "ttH_M125_2017.root")


def _ak(x):
    return ak.Array(x) if isinstance(x, np.ndarray) else x


def _meta(name):
    return json.load(resources.open_text("higgs_dna.metaconditions", name))


FLASHGG_2022 = _meta("Era2022_v1.json")["flashggPhotons"]
CQR_2017 = _meta("Era2017_legacy_xgb_v1.json")["PhoIdInputCorrections"]
BDT_NAMES = ["pt", "eta", "r9"]
# removed at interpreter exit; a deferred predict reads the model file after _bdt returns
_MODELS = tempfile.TemporaryDirectory()


def _bdt(params={"objective": "binary:logistic"}):
    """A booster with feature names, trained on chunk 0's photons and loaded from its model file."""
    train = ak.flatten(_events(GGH, STEPS[:1], "eager")[0].Photon)
    x = np.column_stack([ak.to_numpy(train[n]) for n in BDT_NAMES])
    label = np.arange(len(x)) % params.get("num_class", 2)
    path = os.path.join(tempfile.mkdtemp(dir=_MODELS.name), "bdt.json")
    xgboost.train({**params, "max_depth": 2}, xgboost.DMatrix(x, label=label, feature_names=BDT_NAMES), 3).save_model(path)
    return load_bdt(path)


@pytest.mark.parametrize("photons,zmmy", [(lambda ev: ev.Photon, False), (lambda ev: ak.firsts(ev.Photon), True)],
                         ids=["jagged", "zmmy_per_event"])
def test_sc_eta_from_pv_per_chunk(photons, zmmy):
    field = "photon_ScEta_mmy" if zmmy else "ScEta"

    def call(ev):
        return add_photon_SC_eta(photons(ev), ev.PV, IsZmmySCEta=zmmy)[field]
    _equal(_run(call(_events(TTH, STEPS, "graphed"))), _per_chunk_eager(call, TTH, STEPS))


def test_frixione_isolation_per_chunk():
    def call(ev):
        return pass_approximate_frixione_isolation(ev.GenPart, ak.firsts(ev.Photon).matched_gen, frix_cone=0.4)
    flag = call(_events(TTH, STEPS, "graphed"))
    deferred = _run(flag)
    _equal(deferred, _per_chunk_eager(call, TTH, STEPS))
    assert 0 < ak.sum(deferred) < len(deferred)
    needs = project_buffers(flag, on_fail="pass").buffers_for("Events")
    assert sorted(p for p, n in needs.items() if p.startswith("GenPart.") and n.value == "data") == [
        "GenPart.eta", "GenPart.mass", "GenPart.pdgId", "GenPart.phi", "GenPart.pt", "GenPart.status", "GenPart.statusFlags"]


def test_flow_corrections_seed_per_chunk():
    def call(ev):
        photons = add_photon_SC_eta(ev.Photon, ev.PV)
        return _ak(calculate_flow_corrections(photons, ev, FLASHGG_2022["flow_inputs"],
                                              FLASHGG_2022["Isolation_transform_order"])[0])
    per_chunk = _per_chunk_eager(call, GGH, STEPS)
    _equal(_run(call(_events(GGH, STEPS, "graphed"))), per_chunk)
    # the smoothing seed depends on the chunk: one 100-event chunk gives other values
    assert per_chunk.tolist() != call(_events(GGH, [[0, 100]], "eager")[0]).tolist()


@pytest.mark.parametrize("params,empty", [({"objective": "binary:logistic"}, (0,)),
                                          ({"objective": "multi:softprob", "num_class": 3}, (0, 3))],
                         ids=["binary", "multiclass"])
def test_predict_named_booster_deferred_equal_eager(params, empty):
    bdt = _bdt(params)

    def call(ev):
        photons = ak.flatten(ev.Photon)
        return _ak(predict(bdt, [photons[n] for n in BDT_NAMES], BDT_NAMES, empty=empty))
    eager = _per_chunk_eager(call, GGH, STEPS)
    deferred = _run(call(_events(GGH, STEPS, "graphed")))
    assert ak.to_numpy(eager).dtype == np.float32
    assert ak.to_numpy(deferred).tobytes() == ak.to_numpy(eager).tobytes()
    assert ak.to_numpy(deferred).shape == ak.to_numpy(eager).shape


def _muons(name, **kw):
    from higgs_dna.systematics import object_corrections, object_systematics
    if name == "MuonScaRe":
        return lambda ev: object_corrections[name](events=ev, year="2022postEE").Muon.pt
    spec = object_systematics[name]["args"]

    def call(ev):
        ev = object_corrections["MuonScaRe"](events=ev, year="2022postEE")
        return _ak(spec["varying_function"](ak.flatten(ev.Muon.pt), events=ev, year="2022postEE"))
    return call


@pytest.mark.filterwarnings("error:could not infer the type")
@pytest.mark.parametrize("name", ["MuonScaRe", "MuonScale", "MuonResolution"])
def test_muon_scare_per_chunk(name):
    call = _muons(name)
    per_chunk = _per_chunk_eager(call, TTH, STEPS)
    _equal(_run(call(_events(TTH, STEPS, "graphed"))), per_chunk)
    if name == "MuonScaRe":
        # the resolution draw seeds from the chunk's first muon
        assert per_chunk.tolist() != call(_events(TTH, [[0, 100]], "eager")[0]).tolist()


@pytest.mark.filterwarnings("error:could not infer the type")
def test_tau_energy_scale_keeps_upstream_arithmetic():
    from higgs_dna.systematics.tau_systematics import Tau_EnergyScale

    def call(ev):
        return Tau_EnergyScale(ak.flatten(ev.Tau)[["pt", "mass"]], events=ev, year="2022postEE", is_correction=False)
    deferred = _run(call(_events(TTH, STEPS, "graphed")))
    _equal(deferred, _per_chunk_eager(call, TTH, STEPS))
    # upstream's unvaried mass: np.ones(len) is float64
    taus = ak.flatten(_events(TTH, STEPS[:1], "eager")[0].Tau)
    ones = np.ones(len(taus))[:, None]
    unvaried = ak.concatenate((ones, ones), axis=1) * taus.mass[:, None]
    dm0 = ak.to_numpy(taus.decayMode == 0)
    have = ak.to_numpy(deferred.mass[: len(taus)])[dm0]
    want = ak.to_numpy(unvaried)[dm0]
    assert dm0.any() and have.dtype == want.dtype and have.tobytes() == want.tobytes()


@pytest.mark.filterwarnings("error:could not infer the type")
def test_trigger_match_sc_eta_metric():
    from higgs_dna.utils.misc_utils import delta_r_with_ScEta, trigger_match

    def call(ev):
        ele = ev.Electron
        ele["ScEta"] = ele.eta + ele.deltaEtaSC
        return trigger_match(ele, ev.TrigObj, pdgid=11, pt=10, filterbit=1, metric=delta_r_with_ScEta, dr=0.1)
    deferred = _run(call(_events(TTH, STEPS, "graphed")))
    _equal(deferred, _per_chunk_eager(call, TTH, STEPS))
    assert 0 < ak.sum(deferred) < ak.count(deferred)


def test_predict_deferred_refuses_misordered_feature_names():
    photons = ak.flatten(_events(GGH, STEPS, "graphed").Photon)
    with pytest.raises(ValueError, match="feature_names mismatch"):
        predict(_bdt(), [photons[n] for n in BDT_NAMES[::-1]], BDT_NAMES[::-1])


@pytest.mark.filterwarnings("error:could not infer the type")
def test_sc_eta_and_cqr_accept_varied_photons():
    from graphed.systematics import universe

    from higgs_dna.tools.chained_quantile import ChainedQuantileRegression

    events = _events(GGH, STEPS, "graphed")
    varied = _vary(events, {"Photon": {"up": events.Photon, "down": events.Photon}})
    cqr = ChainedQuantileRegression(**CQR_2017)
    photons = cqr.apply(add_photon_SC_eta(varied.Photon, varied.PV), events)
    assert ak.count(_run(universe(photons.ScEta, "Shift_up"))) == ak.count(_run(universe(photons.r9, "Shift_up"))) > 0


def test_cqr_per_chunk(monkeypatch):
    from higgs_dna.tools.chained_quantile import ChainedQuantileRegression

    cqr = ChainedQuantileRegression(**CQR_2017)
    chain = cqr._apply_flat

    def seeded(photons, rho):
        np.random.seed(1)
        return chain(photons, rho)
    monkeypatch.setattr(cqr, "_apply_flat", seeded)

    def call(ev):
        return cqr.apply(ev.Photon, ev)
    deferred, eager = _run(call(_events(GGH, STEPS, "graphed"))), _per_chunk_eager(call, GGH, STEPS)
    assert deferred.fields == eager.fields
    for name in cqr._written_fields():
        _equal(deferred[name], eager[name])
    raw = ak.concatenate([ev.Photon for ev in _events(GGH, STEPS, "eager")])
    assert all(eager[name].tolist() != raw[name].tolist() for name in ("r9", "pfPhoIso03", "pfChargedIsoPFPV"))


def test_mass_decorrelation_and_other_pv_dz_per_chunk():
    from higgs_dna.tools.diphoton_mva import _other_pv_dz
    from higgs_dna.tools.mass_decorrelator import decorrelate_mass_resolution

    def decorrelated(ev):
        lead = ev.Photon[ak.num(ev.Photon) > 0][:, 0]
        diphotons = ak.zip({"sigma_m_over_m": lead.energyErr / lead.pt * 0.5, "mass": 100 + lead.pt % 80,
                            "weight": lead.pt * 0 + 1.0}, depth_limit=1)
        return _ak(decorrelate_mass_resolution(diphotons, type="nominal", year="2022postEE"))
    for call in (decorrelated, _other_pv_dz):
        deferred, eager = _run(call(_events(GGH, STEPS, "graphed"))), _per_chunk_eager(call, GGH, STEPS)
        _equal(deferred, eager)
        assert len(eager) > 0


def test_mass_decorrelation_makes_no_call_at_record(monkeypatch):
    import higgs_dna.tools.mass_decorrelator as md

    calls = []
    real = md._decorrelate_mass_resolution
    monkeypatch.setattr(md, "_decorrelate_mass_resolution", lambda *a, **k: calls.append(len(a[0])) or real(*a, **k))
    ev = _events(GGH, STEPS, "graphed")
    lead = ev.Photon[ak.num(ev.Photon) > 0][:, 0]
    fields = {"sigma_m_over_m": lead.energyErr / lead.pt * 0.5, "mass": 100 + lead.pt % 80, "weight": lead.pt * 0 + 1.0}
    diphotons = ak.zip(fields, depth_limit=1)
    decorrelated = md.decorrelate_mass_resolution(diphotons, type="nominal", year="2022postEE")
    assert calls == []
    _run(decorrelated)
    assert len(calls) == len(STEPS) and all(calls)


@pytest.mark.filterwarnings("error:could not infer the type")
def test_predict_and_flows_accept_varied_photons():
    from graphed.systematics import universe

    bdt = _bdt()

    def mva(ev, photons):
        flat = ak.flatten(photons)
        return _ak(predict(bdt, [flat[n] for n in BDT_NAMES], BDT_NAMES))

    def flows(ev, photons):
        corrected = calculate_flow_corrections(add_photon_SC_eta(photons, ev.PV), ev, FLASHGG_2022["flow_inputs"],
                                               FLASHGG_2022["Isolation_transform_order"])[0]
        return _ak(corrected)
    events = _events(GGH, STEPS, "graphed")
    varied = _vary(events, {"Photon": {"up": ak.with_field(events.Photon, events.Photon.pt * 1.1, "pt"), "down": events.Photon}})
    for fn in (mva, flows):
        eager = _per_chunk_eager(lambda ev: fn(ev, ak.with_field(ev.Photon, ev.Photon.pt * 1.1, "pt")), GGH, STEPS)
        _equal(_run(universe(fn(varied, varied.Photon), "Shift_up")), eager)


def _spy_externals(monkeypatch, module):
    """``module.record_external``'s calls, as (plugin kind, recorded array) pairs."""
    calls = []
    real = module.record_external

    def spy(*args, **kwargs):
        calls.append((args[1].kind, real(*args, **kwargs)))
        return calls[-1][1]
    monkeypatch.setattr(module, "record_external", spy)
    return calls


RUN3_MVAID = os.path.join(os.path.dirname(__file__), os.pardir, "higgs_dna", "tools", "flows", "run3_mvaID_models") + "/"


@pytest.mark.parametrize("load,path", [
    (load_bdt, os.path.join(os.path.dirname(__file__), "models", "PhoID_barrel_UL2017.json.gz")),
    (lambda _: load_photonid_mva_run3(RUN3_MVAID)[0], RUN3_MVAID + "Egamma_Run3_photonIDMVA_EB.json"),
    (load_bdt, os.path.join(os.path.dirname(__file__), os.pardir, "higgs_dna", "metaconditions", "diphoton",
                            "weights_DiphotonID_2022_250903_even.xgb")),
], ids=["gz_json", "run3_json", "ubjson"])
def test_predict_hashes_the_shipped_model_file(monkeypatch, load, path):
    import graphed
    from graphed.preserve.externals.xgboost_external import xgboost_content_hash

    from higgs_dna.tools import xgb_loader

    booster = load(path)
    calls = _spy_externals(monkeypatch, xgb_loader)
    matrix = np.linspace(-1, 1, 5 * booster.num_features()).reshape(5, -1)
    src = graphed.awkward.from_awkward("events", ak.zip({f"x{i}": matrix[:, i] for i in range(matrix.shape[1])}),
                                       session=graphed.new_session())
    got = predict(booster, [src[f"x{i}"] for i in range(matrix.shape[1])], None)
    assert np.array_equal(graphed.materialize(got).to_numpy(), booster.predict(xgboost.DMatrix(matrix, feature_names=booster.feature_names)))
    [(_, raw)] = calls
    node = next(n for n in raw.session._store.nodes() if n["id"] == raw.node_id)
    with open(path, "rb") as f:
        assert node["descriptor"]["content_hash"] == xgboost_content_hash(f.read())
    assert node["descriptor"]["content_hash"] != xgboost_content_hash(bytes(booster.save_raw("ubj")))


@pytest.mark.filterwarnings("error:could not infer the type")
@pytest.mark.parametrize("params,empty", [({"objective": "binary:logistic"}, (0,)),
                                          ({"objective": "multi:softprob", "num_class": 3}, (0, 3))],
                         ids=["binary", "multiclass"])
def test_predict_empty_partition(params, empty):
    bdt = _bdt(params)

    def call(ev):
        photons = ak.flatten(ev.Photon)
        photons = photons[photons.pt > 1e9]
        return _ak(predict(bdt, [photons[n] for n in BDT_NAMES], BDT_NAMES, empty=empty))
    _equal(_run(call(_events(GGH, STEPS, "graphed"))), _per_chunk_eager(call, GGH, STEPS))


def test_lowmass_diphoton_bdt_deferred_equal_eager(monkeypatch):
    from higgs_dna.tools import xgb_loader
    from higgs_dna.tools.diphoton_mva_lowmass import eval_diphoton_mva_for_lowmass

    def call(ev):
        two = ev.Photon[ak.num(ev.Photon) >= 2]
        lead, sub = two[:, 0], two[:, 1]
        dipho = ak.zip({"pho_lead": lead, "pho_sublead": sub}, depth_limit=1)
        dipho["pho_lead", "ptom"] = lead.pt / (lead.pt + sub.pt)
        dipho["pho_sublead", "ptom"] = sub.pt / (lead.pt + sub.pt)
        dipho["sigma_wv"] = lead.energyErr / lead.pt
        dipho["cos_dphi"] = np.cos(lead.phi - sub.phi)
        dipho = eval_diphoton_mva_for_lowmass(dipho, year="2022postEE")
        return ak.zip({"raw": dipho.diphoton_BDT_raw, "bdt": dipho.diphoton_BDT})
    eager = _per_chunk_eager(call, GGH, STEPS)
    calls = _spy_externals(monkeypatch, xgb_loader)
    _equal(_run(call(_events(GGH, STEPS, "graphed"))), eager)
    assert [kind for kind, _ in calls] == ["xgboost_model"]
    assert len(set(eager.bdt.tolist())) > 10


def test_lowmass_dykiller_deferred_equal_eager(monkeypatch):
    from higgs_dna.tools import dykiller_lowmass
    from higgs_dna.tools.dykiller_lowmass import eval_dykiller_for_lowmass

    def call(ev):
        two = ev.Photon[ak.num(ev.Photon) >= 2]
        dipho = ak.zip({"pho_lead": two[:, 0], "pho_sublead": two[:, 1]}, depth_limit=1)
        for p in ("pho_lead", "pho_sublead"):
            dipho[p, "ptom"] = dipho[p].pt / 60.0
        dipho["ptom"] = (dipho.pho_lead.pt + dipho.pho_sublead.pt) / 60.0
        dipho["PV_score"] = ev.PV.score[ak.num(ev.Photon) >= 2]
        dipho["nTrigEle"] = ak.sum(np.abs(ev.TrigObj.id[ak.num(ev.Photon) >= 2]) == 11, axis=1)
        dipho = eval_dykiller_for_lowmass(dipho, year="2022postEE")
        return ak.zip({k: dipho[k] for k in ("PV_log_score", "dykiller_Baseline", "dykiller_Minimal", "dykiller_nTrigEle")})
    # partitions of a few diphotons: torch rounds such small batches by input layout (graphed#258)
    steps = [[i, i + 10] for i in range(0, 100, 10)]
    eager = _per_chunk_eager(call, GGH, steps)
    calls = _spy_externals(monkeypatch, dykiller_lowmass)
    _equal(_run(call(_events(GGH, steps, "graphed"))), eager)
    assert [kind for kind, _ in calls] == ["onnx_model", "pytorch_model", "pytorch_model"]
    assert len(set(eager.dykiller_Baseline.tolist())) > 10
