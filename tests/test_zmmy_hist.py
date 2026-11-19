import json
import os
from types import SimpleNamespace

import awkward as ak
import hist
import numpy as np
import pytest

import higgs_dna
from higgs_dna.workflows import workflows

ZMMY_HIST_FIELDS = (
    "PV_npvs", "Rho_fixedGridRhoAll", "mmy_mass", "mmy_pt", "muon_far_pt", "muon_near_pt", "muon_far_eta",
    "muon_near_eta", "dimuon_mass", "photon_muon_near_dR", "photon_pt", "photon_eta", "photon_phi", "photon_r9",
    "photon_s4", "photon_sieie", "photon_sieip", "photon_sipip", "photon_hoe", "photon_etaWidth", "photon_phiWidth",
    "photon_esEffSigmaRR", "photon_esEnergyOverRawE", "photon_pfPhoIso03", "photon_pfChargedIsoPFPV",
    "photon_pfChargedIsoWorstVtx", "photon_mvaID",
)


def run_analysis_kwargs():
    """The constructor arguments run_analysis.py passes every workflow."""
    with open(os.path.join(os.path.dirname(higgs_dna.__file__), "metaconditions", "Era2022_v1.json")) as f:
        meta = json.load(f)
    return dict(
        metaconditions=meta, systematics={}, corrections={}, nano_version=13, bTagEffFileName=None,
        apply_trigger=False, output_location=None, analysis="mainAnalysis", trigger_group=".*DoubleEG.*",
        taggers=[], applyCQR=False, skipJetVetoMap=True, year={"DYto2L_EE": ["2022postEE"]},
        fiducialCuts="classical", doDeco=False, Smear_sigma_m=True, doFlow_corrections=True,
        validate_with_electrons=True, output_format="parquet",
    )


@pytest.mark.parametrize("name, analysis", [("zmmyHist", "ZmmyHist"), ("zmmyZptHist", "ZmmyZptHist")])
def test_zmmy_hist_workflows_take_run_analysis_arguments(name, analysis):
    processor = workflows[name](**run_analysis_kwargs())
    flags = (processor.Smear_sigma_m, processor.doFlow_corrections, processor.validate_with_electrons)
    assert flags == (True, True, True)
    assert processor.analysis == analysis


@pytest.mark.parametrize("name, key, column, axis, barrel", [
    ("zmmyHist", "h_y_pt_EB", "photon_pt", hist.axis.Regular(300, 20, 110, name="x"), True),
    ("zmmyZptHist", "h_mmy_pt", "mmy_pt", hist.axis.Regular(100, 0, 100, name="x"), False),
])
def test_zmmy_hist_workflows_save_their_histograms_through_the_driver(tmp_path, name, key, column, axis, barrel):
    from coffea import processor, util

    from higgs_dna.scripts.run_analysis import run_executor

    class Eager(processor.ProcessorABC):
        def process(self, events):
            w = events.genWeight * events.weight_central if "genWeight" in events.fields else np.ones(len(events))
            keep = np.abs(events.photon_ScEta) < 1.4442 if barrel else np.ones(len(events), dtype=bool)
            h = hist.Hist(hist.axis.StrCategory([], growth=True, name="dataset"), axis, storage="weight")
            return {key: h.fill(dataset=events.metadata["dataset"], x=events[column][keep], weight=w[keep])}

        def postprocess(self, accumulator):
            return accumulator

    rng = np.random.default_rng(5)
    files = {}
    for dataset, n in (("MC", 7), ("Data", 5)):
        columns = {f: rng.uniform(0, 120, n) for f in ZMMY_HIST_FIELDS}
        columns.update(event=np.arange(n, dtype=np.uint64), photon_ScEta=rng.uniform(-2.5, 2.5, n))
        if dataset == "MC":
            columns.update(genWeight=rng.normal(1.0, 0.3, n), weight_central=rng.normal(1.0, 0.1, n))
        files[dataset] = [str(tmp_path / f"{dataset}.parquet")]
        ak.to_parquet(ak.Array(columns), files[dataset][0])
    saved = {}
    for kind, proc in (("deferred", workflows[name](**run_analysis_kwargs())), ("eager", Eager())):
        args = SimpleNamespace(schema="base", chunk=3, max=None, timeout=60, save=str(tmp_path / f"{kind}.coffea"),
                               format="parquet", skipbadfiles=False)
        run_executor(args, processor.IterativeExecutor(), files, proc)
        saved[kind] = util.load(args.save)[key]
    deferred, eager = saved["deferred"], saved["eager"]
    assert list(deferred.axes[0]) == list(eager.axes[0]) == ["MC", "Data"]
    assert deferred.view().tobytes() == eager.view().tobytes()
