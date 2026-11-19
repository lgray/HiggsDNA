import graphed.systematics as gs

from higgs_dna.workflows import diphoton_training, pipeline
from higgs_dna.workflows.diphoton_training import DiphoTrainingProcessor
from tests.test_pipeline import _events, _objects, _scale


def _processor(systematics):
    proc = DiphoTrainingProcessor.__new__(DiphoTrainingProcessor)
    proc.__dict__.update(nano_version=13, year={}, corrections={}, systematics={"ds": systematics})
    proc.apply_filters_and_triggers = lambda events: events
    return proc


def test_only_photon_object_systematics_vary_like_upstream(tmp_path, monkeypatch):
    events, _, _ = _events(tmp_path, GenPart=_objects([[1.0]] * 6))
    muon = {"object": "Muon", "args": {"what": "pt", "varying_function": lambda pt, events, year: 1 / 0}}
    registry = {"A": _scale(1.1, 0.9), "M": muon}
    monkeypatch.setattr(pipeline, "available_object_systematics", registry)
    monkeypatch.setattr(diphoton_training, "available_object_systematics", registry)
    proc = _processor(["A", "M"])
    events = proc.begin(events)
    ctx = proc.vary_objects(events, {"Photon": events.Photon})
    assert set(gs.variations(ctx)) == {"A"}
