import logging
from functools import partial

import awkward as ak
import numpy as np
import pytest
import uproot
from graphed.errors import StageError

from higgs_dna.utils.misc_utils import per_chunk
from higgs_dna.workflows.stxs import STXSProcessor, _lhepdf_counts
from higgs_dna.workflows.top import TopProcessor, _lhe_reweighting, _note_if_empty
from tests.test_object_systematics import PAD_STEPS, _events, _lhe, _run

NO_EVENTS = "No surviving events in this run!"
FEW_PDF = "Dataset ds has fewer than 103 LHEPdf variations, check the pdf set"


def _pdf_events(tmp_path, n_pdf):
    """Two chunks of two events; event i carries n_pdf[i] LHEPdf weights."""
    return _events(_lhe(tmp_path, [[1.0] * n for n in n_pdf]), PAD_STEPS, "graphed")


def _reweighting_events(tmp_path, counts):
    path = str(tmp_path / "events.root")
    with uproot.recreate(path) as f:
        f["Events"] = {
            "run": np.ones(len(counts), np.uint32), "luminosityBlock": np.ones(len(counts), np.uint32),
            "event": np.arange(len(counts), dtype=np.uint64),
            "LHEReweightingWeight": ak.unflatten(np.ones(sum(counts), np.float32), counts),
        }
    return _events(path, PAD_STEPS, "graphed")


def _messages(caplog, text):
    return [r for r in caplog.records if r.getMessage() == text]


def test_top_notes_a_chunk_without_candidates(tmp_path, caplog):
    events = _pdf_events(tmp_path, [103, 103, 103, 103])
    selected = events[events.event >= 2]  # the first chunk keeps nothing
    keep = per_chunk(_note_if_empty, selected.event > 0, output_type="bool")
    with caplog.at_level(logging.INFO, logger="higgs_dna.workflows.top"):
        _run(keep)
    assert [r.levelno for r in _messages(caplog, NO_EVENTS)] == [logging.INFO]


def test_top_keeps_unpadded_pdf_weights_and_notes_missing_scale_weights(tmp_path, caplog):
    top = TopProcessor.__new__(TopProcessor)
    top.dataset_name = "ds"
    events = _pdf_events(tmp_path, [33, 33, 33, 33])
    with caplog.at_level(logging.INFO, logger="higgs_dna.workflows.top"):
        assert top.lhe_columns(events, "LHEScale") == {}
        assert [int(x) for x in _run(top.lhe_columns(events, "LHEPdf")["nweight_LHEPdf"])] == [31] * 4
    assert [r.levelno for r in _messages(caplog, "No LHEScale Weights in dataset ds")] == [logging.INFO]


def test_stxs_warns_for_a_chunk_with_fewer_pdf_weights(tmp_path, caplog):
    events = _pdf_events(tmp_path, [101, 103, 103, 101])  # only the first chunk's first event is short
    counts = per_chunk(partial(_lhepdf_counts, "ds"), events.LHEPdfWeight, output_type="int64")
    with caplog.at_level(logging.WARNING, logger="higgs_dna.workflows.stxs"):
        assert [int(x) for x in _run(counts)] == [101, 103, 103, 101]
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
    events = _pdf_events(tmp_path, [103, 103, 103, 103])
    with caplog.at_level(logging.INFO, logger="higgs_dna.workflows.stxs"):
        assert stxs.lhe_columns(events, "LHEScale") == {}
        assert not _messages(caplog, "No LHEPdf Weights in dataset ds")
        assert set(stxs.lhe_columns(events, "LHEPdf")) == {"nweight_LHEPdf_original", "nweight_LHEPdf", "weight_LHEPdf"}
    assert [r.levelno for r in _messages(caplog, "No LHEScale Weights in dataset ds")] == [logging.INFO]


@pytest.mark.parametrize("counts,live", [([2, 0, 1, 0], True), ([0, 1, 0, 0], False)])
def test_top_lhe_reweighting_agreeing_chunks_pass_the_event_through(tmp_path, counts, live):
    decided, event = _lhe_reweighting(_reweighting_events(tmp_path, counts))
    assert decided is live and [int(x) for x in _run(event)] == [0, 1, 2, 3]


@pytest.mark.parametrize("counts,text", [([2, 0, 0, 1], "has no"), ([0, 0, 3, 1], "has")])
def test_top_lhe_reweighting_disagreeing_chunk_raises(tmp_path, counts, text):
    _, event = _lhe_reweighting(_reweighting_events(tmp_path, counts))
    with pytest.raises(StageError, match=f"first event {text} LHEReweightingWeight entries"):
        _run(event)
