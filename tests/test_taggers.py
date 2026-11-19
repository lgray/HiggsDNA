import itertools

import awkward as ak
import graphed
import numpy as np
import pytest
from graphed.awkward import from_awkward

from higgs_dna.workflows.taggers import taggers

NAMES = itertools.count()


def deferred(events):
    return from_awkward(f"events{next(NAMES)}", events)


def both(tagger, events):
    """The tagger's column on eager arrays and through graphed, which must agree."""
    eager = tagger(events, events.diphotons)[0].tolist()
    source = deferred(events)
    assert graphed.materialize(tagger(source, source.diphotons)[0]).tolist() == eager
    return eager


def diphotons(**fields):
    return ak.Array({"diphotons": ak.zip(fields)})


def test_pt_tagger_categorises_every_diphoton_by_its_events_first():
    events = diphotons(pt=[[5.0, 1.0], [], [4.99, 500.0], [450.0], [np.nan]])
    assert both(taggers["ptTagger"](), events) == [[21, 21], [], [20, 20], [38], [38]]


def test_y_tagger_categorises_every_diphoton_by_its_events_first():
    # 0.09966799462495583 is the float whose arctanh is exactly the 0.1 demarcation
    events = diphotons(
        pz=[[np.tanh(0.05), np.tanh(2.0)], [], [np.tanh(1.0)], [0.09966799462495583]], energy=[[1.0, 1.0], [], [1.0], [1.0]]
    )
    assert both(taggers["yTagger"](), events) == [[20, 20], [], [27], [21]]


@pytest.mark.parametrize("y", [3.0, np.nan])
def test_y_tagger_raises_where_upstream_has_no_category(y):
    events = diphotons(pz=[[np.tanh(0.05)], [np.tanh(y)]], energy=[[1.0], [1.0]])
    with pytest.raises(KeyError):
        taggers["yTagger"]()(events, events.diphotons)
    source = deferred(events)
    with pytest.raises(Exception, match="KeyError"):
        graphed.materialize(taggers["yTagger"]()(source, source.diphotons)[0])


def test_hhwwgg_tagger_categorises_by_lepton_and_jet_counts():
    def objects(pts):
        return [[{"pt": pt, "eta": 0.0} for pt in row] for row in pts]

    events = ak.Array({
        "Electron": objects([[20.0], [], [20.0], [], [5.0]]),
        "Muon": objects([[5.0], [], [20.0], [], []]),
        "Jet": objects([[], [40.0] * 4, [], [40.0] * 3, [40.0] * 4]),
        "diphotons": ak.zip({"pt": [[50.0, 40.0], [50.0], [50.0], [50.0], []]}),
    })
    assert both(taggers["HHWWggTagger"](), events) == [[40, 40], [41], [42], [43], []]


def test_dummy_tagger2_draws_once_from_the_global_generator():
    counts = [2, 0, 3]
    events = diphotons(pt=[[1.0] * n for n in counts])
    np.random.seed(7)
    expected = (10 * (np.random.exponential(size=sum(counts)) > 2)).tolist()
    state = np.random.get_state()
    after = (state[1].tolist(), state[2])
    source = deferred(events)
    np.random.seed(7)
    tags = graphed.materialize(taggers["DummyTagger2"]()(source, source.diphotons)[0])
    assert ak.flatten(tags).tolist() == expected and ak.num(tags).tolist() == counts
    state = np.random.get_state()
    assert (state[1].tolist(), state[2]) == after


@pytest.mark.parametrize(
    "name, fields", [("ptTagger", {"pt": [[], []]}), ("yTagger", {"pz": [[], []], "energy": [[], []]})]
)
def test_a_chunk_without_diphotons_keeps_int64_categories(name, fields):
    # upstream's ak.Array(map(...)) over no diphotons is float64 there (rf_tagger_empty patches the reference)
    events = ak.Array({"diphotons": ak.zip({k: ak.values_astype(ak.Array(v), np.float64) for k, v in fields.items()})})
    tagger = taggers[name]()
    assert str(ak.type(tagger(events, events.diphotons)[0])) == "2 * var * int64"
    source = deferred(events)
    assert str(ak.type(graphed.materialize(tagger(source, source.diphotons)[0]))) == "2 * var * int64"
