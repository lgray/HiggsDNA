from types import SimpleNamespace

import awkward as ak
import graphed
import numpy
from graphed.awkward import from_awkward

from higgs_dna.workflows.base import arbitrate_tags

TAGGERS = [SimpleNamespace(name="A", priority=20), SimpleNamespace(name="B", priority=10)]
# per event: 0..3 diphotons; an empty event; a diphoton no tagger fired for; int32 next to int64 like DummyTagger1
COLUMNS = {"A_20": ak.values_astype(ak.Array([[20, 0], [], [20], [20, 20, 0], [0]]), numpy.int32),
           "B_10": ak.Array([[0, 10], [], [0], [0, 0, 10], [0]])}


def _upstream(diphotons, taggers, pick=ak.min):
    # upstream's stack/unflatten form, its generator made a list (numpy 2 refuses the generator)
    counts = ak.num(diphotons["A_20"], axis=1)
    flat = numpy.stack([ak.flatten(diphotons["_".join([t.name, str(t.priority)])]) for t in taggers], axis=1)
    tags = ak.from_regular(ak.unflatten(flat, counts), axis=2)
    return pick(tags[tags != 0], axis=2)


def _bytes(a):
    return str(a.type), [numpy.asarray(b).tobytes() for b in ak.to_buffers(ak.to_packed(a))[2].values()]


def test_arbitrate_tags_is_upstreams_arbitration():
    eager = ak.zip(COLUMNS, depth_limit=1)
    want = _upstream(eager, TAGGERS)
    assert want.tolist() == [[20, 10], [], [20], [20, 20, 10], [None]]
    assert _bytes(arbitrate_tags(eager, TAGGERS)) == _bytes(want)
    deferred = arbitrate_tags(from_awkward("diphotons", eager, session=graphed.new_session()), TAGGERS)
    assert _bytes(graphed.materialize(deferred)) == _bytes(want)


def test_the_arbitration_comparison_discriminates():
    eager = ak.zip(COLUMNS, depth_limit=1)
    assert _bytes(arbitrate_tags(eager, TAGGERS)) != _bytes(_upstream(eager, TAGGERS, pick=ak.max))
