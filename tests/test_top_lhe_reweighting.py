import operator

import awkward as ak
import graphed
import numpy as np
import pytest
import uproot
from coffea.nanoevents import NanoAODSchema, NanoEventsFactory
from graphed.awkward import gak
from graphed.core import SequentialRunner
from graphed.errors import StageError

from higgs_dna.workflows.top import _lhe_reweighting


def _checked_sum(tmp_path, counts):
    path = str(tmp_path / "events.root")
    with uproot.recreate(path) as f:
        f["Events"] = {
            "run": np.ones(len(counts), np.uint32), "luminosityBlock": np.ones(len(counts), np.uint32),
            "event": np.arange(len(counts), dtype=np.uint64),
            "LHEReweightingWeight": ak.zip({"w": ak.unflatten(np.ones(sum(counts), np.float32), counts)}),
        }
    events = NanoEventsFactory.from_root(
        {path: {"object_path": "Events", "steps": [[0, 2], [2, 4]]}}, schemaclass=NanoAODSchema, mode="graphed",
    ).events()
    live, event = _lhe_reweighting(events)
    plan = graphed.aggregate_plan(gak.sum(event), reduce=list, combine=operator.add, empty=list)
    return live, SequentialRunner().run(plan).value


def test_agreeing_chunks_pass_the_event_through(tmp_path):
    live, sums = _checked_sum(tmp_path, [2, 0, 1, 0])
    assert live is True and [int(x) for x in sums] == [1, 5]
    live, sums = _checked_sum(tmp_path, [0, 1, 0, 0])
    assert live is False and [int(x) for x in sums] == [1, 5]


def test_a_chunk_whose_first_event_disagrees_raises(tmp_path):
    with pytest.raises(StageError, match="has no LHEReweightingWeight entries"):
        _checked_sum(tmp_path, [2, 0, 0, 1])
    with pytest.raises(StageError, match="has LHEReweightingWeight entries"):
        _checked_sum(tmp_path, [0, 0, 3, 1])
