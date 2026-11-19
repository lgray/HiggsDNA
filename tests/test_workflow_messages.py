import logging
import operator
from functools import partial

import awkward as ak
import graphed
import numpy as np
import uproot
from coffea.nanoevents import NanoAODSchema, NanoEventsFactory
from graphed.awkward import gak
from graphed.core import SequentialRunner

from higgs_dna.utils.misc_utils import per_chunk
from higgs_dna.workflows.stxs import STXSProcessor, _lhepdf_counts
from higgs_dna.workflows.top import TopProcessor, _note_if_empty

NO_EVENTS = "No surviving events in this run!"
FEW_PDF = "Dataset ds has fewer than 103 LHEPdf variations, check the pdf set"


def _events(tmp_path, n_pdf):
    """Two chunks of two events; event i carries n_pdf[i] LHEPdf weights."""
    path = str(tmp_path / "events.root")
    with uproot.recreate(path) as f:
        f["Events"] = {
            "run": np.ones(4, np.uint32), "luminosityBlock": np.ones(4, np.uint32), "event": np.arange(4, dtype=np.uint64),
            "LHEPdfWeight": ak.zip({"w": ak.unflatten(np.ones(sum(n_pdf), np.float32), n_pdf)}),
        }
    return NanoEventsFactory.from_root(
        {path: {"object_path": "Events", "steps": [[0, 2], [2, 4]]}}, schemaclass=NanoAODSchema, mode="graphed",
    ).events()


def _run(x):
    return SequentialRunner().run(graphed.aggregate_plan(gak.sum(x), reduce=list, combine=operator.add, empty=list)).value


def _messages(caplog, text):
    return [r for r in caplog.records if r.getMessage() == text]


def test_top_notes_a_chunk_without_candidates(tmp_path, caplog):
    events = _events(tmp_path, [103, 103, 103, 103])
    selected = events[events.event >= 2]  # the first chunk keeps nothing
    keep = per_chunk(_note_if_empty, selected.event > 0, output_type="bool")
    with caplog.at_level(logging.INFO, logger="higgs_dna.workflows.top"):
        _run(keep)
    assert [r.levelno for r in _messages(caplog, NO_EVENTS)] == [logging.INFO]


def test_top_keeps_unpadded_pdf_weights_and_notes_missing_scale_weights(tmp_path, caplog):
    top = TopProcessor.__new__(TopProcessor)
    top.dataset_name = "ds"
    events = _events(tmp_path, [33, 33, 33, 33])
    with caplog.at_level(logging.INFO, logger="higgs_dna.workflows.top"):
        assert top.lhe_columns(events, "LHEScale") == {}
        assert [int(x) for x in _run(top.lhe_columns(events, "LHEPdf")["nweight_LHEPdf"])] == [62, 62]
    assert [r.levelno for r in _messages(caplog, "No LHEScale Weights in dataset ds")] == [logging.INFO]


def test_stxs_warns_for_a_chunk_with_fewer_pdf_weights(tmp_path, caplog):
    events = _events(tmp_path, [101, 103, 103, 101])  # only the first chunk's first event is short
    counts = per_chunk(partial(_lhepdf_counts, "ds"), events.LHEPdfWeight, output_type="int64")
    with caplog.at_level(logging.WARNING, logger="higgs_dna.workflows.stxs"):
        assert [int(x) for x in _run(counts)] == [204, 204]
    assert [r.levelno for r in _messages(caplog, FEW_PDF)] == [logging.WARNING]


def test_stxs_notes_an_empty_part(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="higgs_dna.workflows.stxs"):
        STXSProcessor.part_codec(ak.Array({"x": [1.0]}), str(tmp_path / "full.parquet"), None)
        assert not _messages(caplog, NO_EVENTS)
        STXSProcessor.part_codec(ak.Array({"x": np.zeros(0)}), str(tmp_path / "empty.parquet"), None)
    assert [r.levelno for r in _messages(caplog, NO_EVENTS)] == [logging.INFO]
    assert (tmp_path / "empty.parquet").exists()


def test_stxs_notes_missing_scale_weights(tmp_path, caplog):
    stxs = STXSProcessor.__new__(STXSProcessor)
    stxs.dataset_name = "ds"
    events = _events(tmp_path, [103, 103, 103, 103])
    with caplog.at_level(logging.INFO, logger="higgs_dna.workflows.stxs"):
        assert stxs.lhe_columns(events, "LHEScale") == {}
        assert not _messages(caplog, "No LHEPdf Weights in dataset ds")
        assert set(stxs.lhe_columns(events, "LHEPdf")) == {"nweight_LHEPdf_original", "nweight_LHEPdf", "weight_LHEPdf"}
    assert [r.levelno for r in _messages(caplog, "No LHEScale Weights in dataset ds")] == [logging.INFO]
