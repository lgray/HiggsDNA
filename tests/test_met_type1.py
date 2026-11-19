from types import SimpleNamespace

import awkward as ak
import numpy as np
import pytest
from coffea.jetmet_tools import CorrectedMETFactory

from higgs_dna.systematics import MET_systematics as met
from higgs_dna.systematics.jet_systematics_json import (
    get_jer_tag,
    jer_unmatched_eta_mask,
    jerc_jet,
)


class ConstantCorrection:
    signature = ["JetPt"]

    def __init__(self, value):
        self.value = value

    def getCorrection(self, **inputs):
        return ak.ones_like(inputs["JetPt"]) * self.value


@pytest.fixture
def inputs():
    jets = ak.Array([[{
        "pt": 25.0, "rawFactor": 0.2, "eta": 0.0, "phi": 0.0,
        "area": 0.5, "muonSubtrFactor": 0.0, "chEmEF": 0.0, "neEmEF": 0.0,
    }]])
    jets = ak.values_astype(jets, np.float32)
    events = ak.Array([{
        "event": 1, "run": 1, "Rho": {"fixedGridRhoFastjetAll": 20.0},
        "RawPuppiMET": {"pt": 100.0, "phi": 0.0},
        "PuppiMET": {
            "pt": 80.0, "phi": 0.0,
            "ptUnclusteredUp": np.hypot(83.0, 4.0),
            "phiUnclusteredUp": np.arctan2(4.0, 83.0),
            # Deliberately asymmetric: legacy callers must keep the stored down.
            "ptUnclusteredDown": 71.0, "phiUnclusteredDown": -0.2,
        },
        "CorrT1METJet": [{
            "rawPt": 10.0, "phi": 0.0, "eta": 0.0,
            "area": 0.5, "muonSubtrFactor": 0.0,
        }],
    }])
    corrected = ak.with_field(jets, ak.ones_like(jets.pt) * 40.0, "pt")
    corrected = ak.with_field(corrected, corrected.pt, "pt_jec")
    return events, jets, corrected


@pytest.fixture
def constant_factory(monkeypatch):
    def factory(year, kind, sources, smeared, splitting):
        return CorrectedMETFactory(
            met._type1_name_map(), jec_L1=ConstantCorrection(1.0),
            jec_L1L2L3=ConstantCorrection(2.0), is_t1_smeared_met=smeared,
            jes_uncertainties={
                met._factory_uncertainty_name(source): ConstantCorrection(0.1)
                for source in sources if source.startswith("jec_")
            },
        )
    monkeypatch.setattr(met, "_get_type1_met_factory", factory)


def assert_vector(value, x, y):
    np.testing.assert_allclose(value.pt, [np.hypot(x, y)], rtol=1e-6)
    np.testing.assert_allclose(value.phi, [np.arctan2(y, x)], atol=1e-7)


def test_unsmeared_factory_and_legacy_unclustered(inputs, constant_factory, monkeypatch):
    events, nano, jets = inputs
    def unexpected(*args, **kwargs):
        pytest.fail("JEC-only jets must not trigger CorrT1 smearing")
    monkeypatch.setattr(met, "_attach_corrt1_jer", unexpected)
    out, names = met.build_type1_puppimet(events, jets, nano, {}, (), "2023preBPix", "mc")
    assert names == {}
    # Raw MET 100 - ordinary (40 - 20) - CorrT1 (20 - 10).
    assert_vector(out, 70.0, 0.0)
    assert_vector(out.MET_UnclusteredEnergy.up, 73.0, 4.0)
    assert_vector(out.MET_UnclusteredEnergy.down, 67.0, -4.0)
    old = met.MET_syst_Unclustered(events.PuppiMET, events=events)
    assert old.pt[0, 1] == 71.0
    assert old.phi[0, 1] == -0.2


def test_preparation_preserves_raw_dtype_and_missing_fields(inputs):
    events, nano, jets = inputs
    prepared, _ = met._prepare_type1_jets(events, jets, nano, {}, ())
    assert ak.to_numpy(ak.flatten(prepared.pt_type1_raw)).dtype == np.float32
    np.testing.assert_array_equal(ak.flatten(prepared.pt_type1_raw), [20.0])
    assert ak.to_list(prepared.muonSubtrDeltaPhi) == [[0.0]]
    corrt1 = met._prepare_corrt1_jets(events)
    assert ak.to_list(corrt1.EmEF) == [[0.0]]
    assert ak.to_list(corrt1.muonSubtrDeltaPhi) == [[0.0]]
    assert met._prepare_corrt1_jets(ak.without_field(events, "CorrT1METJet")) is None
    # PuppiMET carries the variation as absolute pt/phi, so the displacement is
    # the difference against the nominal
    puppi = events.PuppiMET
    dx, dy = met._unclustered_displacement(puppi)
    expected_dx = puppi.ptUnclusteredUp * np.cos(puppi.phiUnclusteredUp) - puppi.pt * np.cos(puppi.phi)
    expected_dy = puppi.ptUnclusteredUp * np.sin(puppi.phiUnclusteredUp) - puppi.pt * np.sin(puppi.phi)
    np.testing.assert_allclose(ak.to_numpy(dx), ak.to_numpy(expected_dx))
    np.testing.assert_allclose(ak.to_numpy(dy), ak.to_numpy(expected_dy))


@pytest.mark.parametrize("smeared", [False, True])
def test_jer_and_direct_jes(inputs, constant_factory, monkeypatch, smeared):
    events, nano, jets = inputs
    if smeared:
        jets = ak.with_field(jets, jets.pt_jec * 1.1, "pt_jer")
        jets = ak.with_field(jets, jets.pt_jer, "pt")
    variations = {
        f"{source}_{direction}": ak.with_field(jets, jets.pt_jec * factor, "pt")
        for source, factors in (("jer_syst", (1.2, 1.0)), ("jec_syst_Total", (9.0, 0.1)))
        for direction, factor in zip(("up", "down"), factors)
    }
    nominal = 64.0 if smeared else 70.0
    expected_smeared = smeared
    def attach(events, corrt1, year, full, systematic, smeared):
        assert smeared == expected_smeared
        factor = 1.1 if smeared else 1.0
        corrt1 = ak.with_field(corrt1, ak.ones_like(corrt1.rawPt) * factor, "jerSmearFactor")
        return ak.with_field(corrt1, ak.zip({
            direction: ak.zip({"jerSmearFactor": ak.ones_like(corrt1.rawPt) * factor})
            for direction, factor in (("up", 1.2), ("down", 1.0))
        }), "JER_jer_syst")
    monkeypatch.setattr(met, "_attach_corrt1_jer", attach)
    out, names = met.build_type1_puppimet(
        events, jets, nano, variations, ("jer_syst", "jec_syst_Total"), "2023preBPix", "mc",
    )
    assert names == {"jer_syst": "JER_jer_syst", "jec_syst_Total": "JES_jec_syst_Total"}
    assert set(out.JER_jer_syst.fields) == {"up", "down"}
    assert_vector(out, nominal, 0.0)
    assert_vector(out.JER_jer_syst.up, 58.0, 0.0)
    assert_vector(out.JER_jer_syst.down, 70.0, 0.0)
    # Direct JES: 10% of (40 + 20), ignoring the deliberately wrong varied pT.
    assert_vector(out.JES_jec_syst_Total.up, nominal - 6, 0.0)
    assert_vector(out.JES_jec_syst_Total.down, nominal + 6, 0.0)
    assert_vector(out.MET_UnclusteredEnergy.up, nominal + 3, 4.0)


def test_jer_requires_jec_reference(inputs, constant_factory):
    events, nano, jets = inputs
    jets = ak.with_field(ak.without_field(jets, "pt_jec"), jets.pt, "pt_jer")
    with pytest.raises(ValueError, match="JEC-only pt_jec"):
        met.build_type1_puppimet(events, jets, nano, {}, (), "2023preBPix", "mc")


@pytest.mark.parametrize("year", ["2022preEE", "2022postEE", "2023preBPix", "2023postBPix", "2024", "2025"])
def test_unmatched_eta_mask(year):
    eta = ak.Array([2.4, 2.5, 2.7, 3.0, 3.1, -2.5, -2.7, -3.0, 2.7])
    gen = ak.Array([-1.0] * 8 + [20.0])
    expected = [False, False, True, False, False, False, True, False, False]
    if year == "2025":
        expected = [False] * len(expected)
    assert ak.to_list(jer_unmatched_eta_mask(year, eta, gen)) == expected


def test_corrt1_workaround_keeps_jec_and_jes(inputs, constant_factory, monkeypatch):
    events, nano, jets = inputs
    events = ak.with_field(events, ak.with_field(events.CorrT1METJet, [[2.7]], "eta"), "CorrT1METJet")
    tag = get_jer_tag("2023preBPix")
    resolution = SimpleNamespace(inputs=[], evaluate=lambda: 0.1)
    monkeypatch.setattr(met, "get_jer_correction_set", lambda *args: {
        f"{tag}_PtResolution_AK4PFPuppi": resolution,
    })
    seen = []
    def smear(values, ceval, sf_tag, direction, unc_tag):
        assert sf_tag == f"{tag}_ScaleFactor_AK4PFPuppi"
        seen.append(direction)
        factors = {"nom": 1.1, "up": 1.2, "down": 1.0}
        return values, ak.where(values["GenPt"] == values["JetPt"], 1.0, factors[direction])
    monkeypatch.setattr(met, "get_jersmear", smear)
    for eta in (2.5, 2.7, 3.0, -2.7):
        corrt1 = ak.with_field(met._prepare_corrt1_jets(events), [[eta]], "eta")
        result = met._attach_corrt1_jer(events, corrt1, "2023preBPix", ConstantCorrection(2), "jer_syst")
        inside = 2.5 < abs(eta) < 3.0
        assert result.jerSmearFactor[0, 0] == (1.0 if inside else 1.1)
        assert result.JER_jer_syst.up.jerSmearFactor[0, 0] == (1.0 if inside else 1.2)
        assert result.JER_jer_syst.down.jerSmearFactor[0, 0] == 1.0
    assert seen == ["nom", "up", "down"] * 4
    # Isolate the CorrT1 jet inside the workaround region.
    jets, nano = jets[:, :0], nano[:, :0]
    jets = ak.with_field(jets, jets.pt, "pt_jer")
    variants = {f"{source}_{d}": jets for source in ("jer_syst", "jec_syst_Total") for d in ("up", "down")}
    out, _ = met.build_type1_puppimet(events, jets, nano, variants, ("jer_syst", "jec_syst_Total"), "2023preBPix", "mc")
    assert_vector(out, 90.0, 0.0)
    assert_vector(out.JER_jer_syst.up, 90.0, 0.0)
    assert_vector(out.JER_jer_syst.down, 90.0, 0.0)
    assert_vector(out.JES_jec_syst_Total.up, 88.0, 0.0)
    assert_vector(out.JES_jec_syst_Total.down, 92.0, 0.0)


def test_real_jer_ordinary_and_corrt1(inputs):
    events, nano, _ = inputs
    # Unmatched interior/boundary jets, followed by a matched interior jet.
    jets = ak.concatenate([nano] * 5, axis=1)
    jets = ak.with_field(jets, [[2.7, -2.7, 2.5, 3.0, 2.7]], "eta")
    jets = ak.with_field(jets, [[-1.0, -1.0, -1.0, -1.0, 10.0]], "pt_gen")
    jets = ak.with_field(jets, ak.ones_like(jets.pt) * 2.0, "mass")
    events = ak.with_field(events, jets, "Jet")
    events = ak.with_field(events, ak.Array([[]]), "GenPart")
    corrected = jerc_jet(
        None, events, year="2023preBPix", apply_jec=True, apply_jer=True, jer_syst=True,
    ).Jet
    for field in ("pt_jer", "pt_jer_syst_up", "pt_jer_syst_down"):
        np.testing.assert_array_equal(corrected[field][:, :2], corrected.pt_jec[:, :2])
        assert np.isfinite(ak.to_numpy(ak.flatten(corrected[field]))).all()
    assert ak.any(corrected.pt_jer[:, 2:] != corrected.pt_jec[:, 2:])
    np.testing.assert_array_equal(corrected.pt_gen, jets.pt_gen)
    factory = met._get_type1_met_factory("2023preBPix", "mc", (), True)
    corrt1 = ak.concatenate([met._prepare_corrt1_jets(events)] * 4, axis=1)
    corrt1 = ak.with_field(corrt1, [[2.7, -2.7, 2.5, 3.0]], "eta")
    first = met._attach_corrt1_jer(events, corrt1, "2023preBPix", factory.jec_L1L2L3, "jer_syst")
    second = met._attach_corrt1_jer(events, corrt1, "2023preBPix", factory.jec_L1L2L3, "jer_syst")
    for value, repeated in (
        (first, second),
        (first.JER_jer_syst.up, second.JER_jer_syst.up),
        (first.JER_jer_syst.down, second.JER_jer_syst.down),
    ):
        np.testing.assert_array_equal(value.jerSmearFactor[:, :2], [[1.0, 1.0]])
        np.testing.assert_array_equal(value.jerSmearFactor, repeated.jerSmearFactor)
    assert ak.any(first.jerSmearFactor[:, 2:] != 1.0)



@pytest.mark.parametrize("variation,expected", [
    ("nominal", (70.0, 0.0)), ("jec_syst_Total_up", (60.0, 0.1)),
    ("jer_syst_down", (80.0, -0.1)), ("MET_unclusteredEnergy_up", (75.0, 0.2)),
    ("photon_scale_up", (70.0, 0.0)), ("dummy_met_up", (73.0, 0.0)),
])
def test_met_branch_selection(variation, expected):
    type1 = ak.Array([{
        "pt": 70.0, "phi": 0.0,
        "JES_source": {"up": {"pt": 60.0, "phi": 0.1}},
        "JER_source": {"down": {"pt": 80.0, "phi": -0.1}},
        "MET_UnclusteredEnergy": {"up": {"pt": 75.0, "phi": 0.2}},
    }])
    met_variations = {
        "nominal": ak.Array([{"pt": 100.0, "phi": 0.0}]),
        "dummy_met_up": ak.Array([{"pt": 103.0, "phi": 0.0}]),
    }
    result = met.get_type1_met_variation(
        type1, variation, {"jec_syst_Total": "JES_source", "jer_syst": "JER_source"}, met_variations,
    )
    np.testing.assert_allclose([result.pt[0], result.phi[0]], expected)


@pytest.mark.parametrize("smeared", [False, True])
def test_type1_deferred_matches_eager(smeared):
    pytest.importorskip("graphed")
    import graphed
    from coffea.nanoevents import NanoAODSchema, NanoEventsFactory

    path = "tests/samples/skimmed_nano/ggH_M125_amcatnlo_v13.root"
    year = "2022postEE"

    def type1(events):
        nano = events.Jet
        events = jerc_jet(None, events, year=year, apply_jec=True, apply_jer=smeared)
        assert ("pt_jer" in events.Jet.fields) == smeared
        out, _ = met.build_type1_puppimet(events, events.Jet, nano, {}, (), year, "mc")
        return out

    events = NanoEventsFactory.from_root({path: "Events"}, schemaclass=NanoAODSchema, mode="eager").events()
    eager = type1(events)
    assert ak.any(eager.pt != events.PuppiMET.pt)
    deferred = type1(NanoEventsFactory.from_root(
        {path: {"object_path": "Events", "steps": [[0, len(events)]]}}, schemaclass=NanoAODSchema, mode="graphed",
    ).events())
    assert isinstance(deferred.pt, graphed.Array)
    for field in ("pt", "phi"):
        got, want = ak.to_numpy(graphed.materialize(deferred[field])), ak.to_numpy(eager[field])
        assert got.dtype == want.dtype and got.tobytes() == want.tobytes()
