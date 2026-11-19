import awkward as ak
import graphed
import pytest

from higgs_dna.workflows.lowmass import LowMassProcessor


def deferred(array):
    return graphed.awkward.from_awkward("events", array, session=graphed.new_session())


def _processor(data_kind):
    processor = object.__new__(LowMassProcessor)
    processor.data_kind, processor.apply_trigger = data_kind, True
    processor.trigger_group, processor.analysis = "g", "lowMassAnalysis"
    processor.corrections = {}
    processor.meta = {"flashggMetFilters": {data_kind: ["Flag_goodVertices"]},
                      "TriggerPaths": {"g": {"lowMassAnalysis": ["HLT_Diphoton*"]}}}
    return processor


@pytest.mark.parametrize("data_kind, kept", [("mc", [1, 2]), ("data", [1])])
def test_filters_and_triggers_never_trigger_mc(data_kind, kept):
    # lowmass never triggers MC, even with apply_trigger set
    events = ak.zip({"event": [1, 2, 3],
                     "Flag": ak.zip({"goodVertices": [True, True, False]}),
                     "HLT": ak.zip({"Diphoton30": [True, False, True]})}, depth_limit=1)
    got = graphed.materialize(_processor(data_kind).apply_filters_and_triggers(deferred(events)))
    assert got.event.to_list() == kept


def test_lhe_pdf_unpadded_minus_the_two_alphas_weights():
    # upstream lowmass drops the two AlphaS weights at LHEPdfWeight's own length, unpadded
    pdf = ak.Array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])
    src = deferred(ak.zip({"LHEPdfWeight": pdf}, depth_limit=1))
    processor = object.__new__(LowMassProcessor)
    got = {k: graphed.materialize(v).to_list() for k, v in processor.lhe_columns(src, "LHEPdf").items()}
    assert got == {"nweight_LHEPdf": [2, 1], "weight_LHEPdf": [[1.0, 2.0], [5.0]]}
