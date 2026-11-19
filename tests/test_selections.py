from higgs_dna.selections.object_selections import delta_r_mask
import awkward as ak
from coffea import nanoevents


def test_delta_r_mask():
    """
    Check that delta_r_mask returns an array with the correct shape.
    """
    events = nanoevents.NanoEventsFactory.from_root(
        {"tests/samples/skimmed_nano/ttH_M125_2017.root": "Events"},
    ).events()
    photons = events.Photon
    electrons = events.Electron
    mask = delta_r_mask(photons, electrons, 0.2)

    assert ak.all(ak.num(mask) == ak.num(photons))


def test_hhbbgg_deltas_deferred_match_eager():
    import numpy as np
    import pytest
    from higgs_dna.selections.HHbbgg_selections import DeltaPhi, DeltaR

    pytest.importorskip("graphed")
    import graphed.awkward
    rng = np.random.default_rng(5)
    n = 40

    def p4():
        return ak.zip({f: rng.uniform(lo, hi, n).astype(np.float32)
                       for f, lo, hi in (("pt", 20, 100), ("eta", -2.5, 2.5), ("phi", -3.1, 3.1), ("mass", 0, 10))})

    events = ak.zip({"a": p4(), "b": p4()}, depth_limit=1)
    deferred = graphed.awkward.from_awkward("events", events, session=graphed.new_session())
    for fn in (DeltaR, DeltaPhi):
        want = ak.to_numpy(fn(events.a, events.b))
        got = ak.to_numpy(graphed.materialize(fn(deferred.a, deferred.b)))
        assert got.dtype == want.dtype and got.tobytes() == want.tobytes()
