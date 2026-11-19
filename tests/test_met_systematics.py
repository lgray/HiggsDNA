from types import SimpleNamespace

import awkward as ak
import numpy as np
import pytest

from higgs_dna.systematics import MET_systematics as met
from higgs_dna.systematics.registry import object_corrections, object_systematics


def test_object_propagation_and_vector_transfer():
    original = ak.Array([{"pt": 100.0, "phi": 0.0}])
    objects = ak.Array([[{"pt": 30.0, "pt_nano": 20.0, "phi": np.pi / 2}]])
    corrected = met.propagate_object_corrections_to_met(original, (objects,))
    np.testing.assert_allclose(corrected.pt, [np.hypot(100, -10)])
    np.testing.assert_allclose(corrected.phi, [np.arctan2(-10, 100)])
    varied = met.add_met_vector_shift(original, 2, 3)
    transferred = met.apply_met_variation_to_type1(corrected, original, varied)
    np.testing.assert_allclose(transferred.pt, [np.hypot(102, -7)])
    np.testing.assert_allclose(transferred.phi, [np.arctan2(-7, 102)])


def cartesian(value):
    return np.column_stack((ak.to_numpy(value.pt * np.cos(value.phi)), ak.to_numpy(value.pt * np.sin(value.phi))))


@pytest.fixture
def xy_inputs(monkeypatch):
    calls = []
    def evaluate(pt_phi, dtmc, met_pt, met_phi, npvGood):
        calls.append((dtmc, pt_phi))
        field, _, variation = pt_phi.partition("_")
        x = met_pt * np.cos(met_phi) - {"MC": 10, "DATA": 40}[dtmc]
        y = met_pt * np.sin(met_phi) + {"MC": 2, "DATA": -7}[dtmc]
        dx, dy = {
            "": (0, 0), "stat_xup": (1, 0), "stat_xdn": (-1, 0),
            "stat_yup": (0, 1), "stat_ydn": (0, -1),
        }[variation]
        x = x + dx * {"MC": 3, "DATA": 4}[dtmc] * npvGood / 10
        y = y + dy * {"MC": 6, "DATA": 8}[dtmc] * npvGood / 10
        return {"pt": np.hypot(x, y), "phi": np.arctan2(y, x)}[field]
    correction = SimpleNamespace(
        inputs=[SimpleNamespace(name=name) for name in ("pt_phi", "dtmc", "met_pt", "met_phi", "npvGood")],
        evaluate=evaluate,
    )
    monkeypatch.setattr(met, "_get_xy_correction", lambda year: correction)
    events = ak.Array([{"PV": {"npvsGood": n}, "GenPart": []} for n in (10, 20)])
    original = ak.Array([{"pt": np.hypot(100, 20), "phi": np.arctan2(20, 100)}] * 2)
    return events, original, calls


def test_xy_quadrature(xy_inputs):
    events, original, calls = xy_inputs
    result = met.MET_XY_syst(original, events=events, year="2023preBPix")
    np.testing.assert_allclose(cartesian(result), [[90, 22], [90, 22]])
    expected = {
        "MET_XY_stat_x": {"up": [[95, 22], [100, 22]], "down": [[85, 22], [80, 22]]},
        "MET_XY_stat_y": {"up": [[90, 32], [90, 42]], "down": [[90, 12], [90, 2]]},
    }
    for source, directions in expected.items():
        for direction, value in directions.items():
            np.testing.assert_allclose(cartesian(result[source][direction]), value)
    assert sorted(calls) == sorted(
        (kind, field + suffix)
        for kind in ("MC", "DATA") for field in ("pt", "phi")
        for suffix in ("", "_stat_xup", "_stat_xdn", "_stat_yup", "_stat_ydn")
    )
    assert object_corrections["MET_XY"] is met.MET_XY
    assert "MET_XY" not in object_systematics


def test_puppimet_variations(xy_inputs):
    events, original, calls = xy_inputs
    factory_names = {"jec_arbitrary": "JES_arbitrary", "jer_arbitrary": "JER_arbitrary"}
    type1 = original
    for field in (*factory_names.values(), "MET_UnclusteredEnergy"):
        type1 = ak.with_field(type1, ak.zip({
            "up": met.add_met_vector_shift(original, 1, 2),
            "down": met.add_met_vector_shift(original, -1, -2),
        }, depth_limit=1), field)
    args = dict(
        events=events, year="2023preBPix", data_kind="mc", factory_names=factory_names,
        nano_met_variations={"nominal": original, "native_up": met.add_met_vector_shift(original, 2, 3)},
        correction_names=["MET_XY"], systematic_names=["MET_XY", "MET_unclusteredEnergy"],
    )
    result = met.build_puppimet_variations(type1, **args)
    expected_names = {"nominal", "native_up"} | {
        f"{source}_{direction}"
        for source in (*factory_names, "MET_unclusteredEnergy", "MET_XY_stat_x", "MET_XY_stat_y")
        for direction in ("up", "down")
    }
    assert set(result) == expected_names
    np.testing.assert_allclose(cartesian(result["nominal"]), [[90, 22]] * 2)
    np.testing.assert_allclose(cartesian(result["native_up"]), [[92, 25]] * 2)
    for source in (*factory_names, "MET_unclusteredEnergy"):
        np.testing.assert_allclose(cartesian(result[f"{source}_up"]), [[91, 24]] * 2)
        np.testing.assert_allclose(cartesian(result[f"{source}_down"]), [[89, 20]] * 2)
    np.testing.assert_allclose(cartesian(result["MET_XY_stat_x_up"]), [[95, 22], [100, 22]])
    assert calls.count(("DATA", "pt_stat_xup")) == 1
    data = met.build_puppimet_variations(type1, **{
        **args, "events": ak.without_field(events, "GenPart"), "data_kind": "data", "factory_names": {},
    })
    assert not any(name.startswith("MET_XY_stat_") for name in data)
    np.testing.assert_allclose(cartesian(data["nominal"]), [[60, 13]] * 2)
    with pytest.raises(ValueError, match="require MET_XY"):
        met.build_puppimet_variations(type1, **{**args, "correction_names": []})
    unchanged = met.build_puppimet_variations(type1, **{**args, "correction_names": [], "systematic_names": []})
    np.testing.assert_allclose(cartesian(unchanged["jec_arbitrary_up"]), [[101, 22]] * 2)


@pytest.mark.parametrize("year", ["2022preEE", "2022postEE", "2023preBPix", "2023postBPix"])
def test_xy_payload(year):
    events = ak.Array([{"PV": {"npvsGood": n}, "GenPart": []} for n in (10, 50)])
    original = ak.Array([{"pt": 50.0, "phi": 0.4}] * 2)
    result = met.MET_XY_syst(original, events=events, year=year)
    nominal = cartesian(result)
    for i, axis in enumerate(("x", "y")):
        up = cartesian(result[f"MET_XY_stat_{axis}"].up) - nominal
        down = cartesian(result[f"MET_XY_stat_{axis}"].down) - nominal
        assert np.isfinite(up).all() and np.isfinite(down).all()
        assert np.all(up[:, i] > 0)
        assert not np.isclose(up[0, i], up[1, i])
        np.testing.assert_allclose(up, -down, atol=1e-12)
        np.testing.assert_allclose(up[:, 1 - i], 0, atol=1e-12)


def test_jec_splitting():
    assert met._jec_splitting(["jec_jet_regrouped_syst"]) == "regrouped"
    assert met._jec_splitting(["jec_jet_full_syst"]) == "full"
    assert met._jec_splitting(["jec_jet_syst"]) is None
    with pytest.raises(ValueError, match="Conflicting"):
        met._jec_splitting(["jec_jet_full_syst", "jec_jet_regrouped_syst"])


def test_met_xy_deferred_matches_eager():
    pytest.importorskip("graphed")
    import graphed.awkward
    rng = np.random.default_rng(3)
    n = 50
    events = ak.zip({
        "PuppiMET": ak.zip({"pt": rng.uniform(5, 200, n).astype(np.float32),
                            "phi": rng.uniform(-np.pi, np.pi, n).astype(np.float32)}),
        "PV": ak.zip({"npvsGood": rng.integers(5, 60, n).astype(np.uint8)}),
        "GenPart": ak.zip({"pdgId": ak.unflatten(np.ones(n, np.int32), np.ones(n, np.int64))}),
    }, depth_limit=1)
    deferred = graphed.awkward.from_awkward("events", events, session=graphed.new_session())
    for year in ("2022postEE", "2023preBPix"):
        want = met.MET_XY(events, year=year).PuppiMET
        got = met.MET_XY(deferred, year=year).PuppiMET
        for field in ("pt", "phi"):
            g, w = ak.to_numpy(graphed.materialize(got[field])), ak.to_numpy(want[field])
            assert g.dtype == w.dtype == np.float64 and g.tobytes() == w.tobytes()
        assert ak.all(want.pt != events.PuppiMET.pt)
