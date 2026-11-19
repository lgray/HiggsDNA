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
def test_begin_filters_with_lowmass_triggers_never_on_mc(data_kind, kept):
    # skeleton's apply_filters_and_triggers triggers MC listed without TriggerSF; lowmass never triggers MC
    events = ak.zip({"event": [1, 2, 3],
                     "Flag": ak.zip({"goodVertices": [True, True, False]}),
                     "HLT": ak.zip({"Diphoton30": [True, False, True]})}, depth_limit=1)
    got = graphed.materialize(_processor(data_kind).apply_filters_and_triggers(deferred(events)))
    assert got.event.to_list() == kept


def test_lhe_pdf_unpadded_minus_the_two_alphas_weights():
    # upstream lowmass: LHEPdfWeight[:, :-2] at its own length; the pipeline default pads to 103 first
    pdf = ak.Array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])
    src = deferred(ak.zip({"LHEPdfWeight": pdf}, depth_limit=1))
    processor = object.__new__(LowMassProcessor)
    got = {k: graphed.materialize(v).to_list() for k, v in processor.lhe_columns(src, "LHEPdf").items()}
    assert got == {"nweight_LHEPdf": [2, 1], "weight_LHEPdf": [[1.0, 2.0], [5.0]]}
