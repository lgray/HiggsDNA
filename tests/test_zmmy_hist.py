import json
import os

import pytest

import higgs_dna
from higgs_dna.workflows import workflows


def run_analysis_kwargs():
    """The constructor arguments run_analysis.py passes every workflow."""
    with open(os.path.join(os.path.dirname(higgs_dna.__file__), "metaconditions", "Era2022_v1.json")) as f:
        meta = json.load(f)
    return dict(
        metaconditions=meta, systematics={}, corrections={}, nano_version=13, bTagEffFileName=None,
        apply_trigger=False, output_location=None, analysis="mainAnalysis", trigger_group=".*DoubleEG.*",
        taggers=[], applyCQR=False, skipJetVetoMap=False, year={"DYto2L_EE": ["2022postEE"]},
        fiducialCuts="classical", doDeco=False, Smear_sigma_m=True, doFlow_corrections=True,
        validate_with_electrons=False, output_format="parquet",
    )


@pytest.mark.parametrize("name, analysis", [("zmmyHist", "ZmmyHist"), ("zmmyZptHist", "ZmmyZptHist")])
def test_zmmy_hist_workflows_take_run_analysis_arguments(name, analysis):
    processor = workflows[name](**run_analysis_kwargs())
    assert (processor.Smear_sigma_m, processor.doFlow_corrections, processor.validate_with_electrons) == (True, True, False)
    assert processor.analysis == analysis
