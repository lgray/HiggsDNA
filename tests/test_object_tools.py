import json
import os
from importlib import resources

import awkward as ak
import numpy as np
import pytest
import xgboost

from higgs_dna.tools.flow_corrections import calculate_flow_corrections
from higgs_dna.tools.Frixione_helper import pass_approximate_frixione_isolation
from higgs_dna.tools.SC_eta import add_photon_SC_eta
from higgs_dna.tools.xgb_loader import predict
from tests.test_object_systematics import GGH, STEPS, _events, _per_chunk_eager, _run

# NanoAOD without Photon.superclusterEta, with gen-matched photons
TTH = os.path.join(os.path.dirname(__file__), "samples", "skimmed_nano", "ttH_M125_2017.root")


def _ak(x):
    return ak.Array(x) if isinstance(x, np.ndarray) else x


def _equal(deferred, eager):
    assert str(deferred.type) == str(eager.type)
    assert deferred.tolist() == eager.tolist()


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
    deferred = _run(call(_events(TTH, STEPS, "graphed")))
    _equal(deferred, _per_chunk_eager(call, TTH, STEPS))
    assert 0 < ak.sum(deferred) < len(deferred)


def test_flow_corrections_seed_per_chunk():
    flashgg = json.load(resources.open_text("higgs_dna.metaconditions", "Era2022_v1.json"))["flashggPhotons"]

    def call(ev):
        photons = add_photon_SC_eta(ev.Photon, ev.PV)
        return _ak(calculate_flow_corrections(photons, ev, flashgg["flow_inputs"], flashgg["Isolation_transform_order"])[0])
    per_chunk = _per_chunk_eager(call, GGH, STEPS)
    _equal(_run(call(_events(GGH, STEPS, "graphed"))), per_chunk)
    # the smoothing seed depends on the chunk: one 100-event chunk gives other values
    assert per_chunk.tolist() != call(_events(GGH, [[0, 100]], "eager")[0]).tolist()


@pytest.mark.parametrize("params,empty", [({"objective": "binary:logistic"}, (0,)),
                                          ({"objective": "multi:softprob", "num_class": 3}, (0, 3))],
                         ids=["binary", "multiclass"])
def test_predict_named_booster_deferred_equal_eager(params, empty):
    names = ["pt", "eta", "r9"]
    train = ak.flatten(_events(GGH, STEPS[:1], "eager")[0].Photon)
    x = np.column_stack([ak.to_numpy(train[n]) for n in names])
    label = np.arange(len(x)) % params.get("num_class", 2)
    bdt = xgboost.train({**params, "max_depth": 2}, xgboost.DMatrix(x, label=label, feature_names=names), 3)

    def call(ev):
        photons = ak.flatten(ev.Photon)
        return _ak(predict(bdt, [photons[n] for n in names], names, empty=empty))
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
