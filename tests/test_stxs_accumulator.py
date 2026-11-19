import json

import awkward as ak
import graphed
import numpy as np
from graphed.awkward import from_awkward

from higgs_dna.workflows.stxs import _custom_accumulator, _presel_sums

GENW = np.array([1.0, 2.0, 4.0, 8.0, 16.0], np.float32)
SCALE = np.array([[1.0, 0.5], [1.0, 0.5], [2.0, 1.0], [1.0, 3.0], [1.0, 1.0]], np.float32)


def _inputs(rows):
    return ak.zip({
        "HTXS_stage1_2_cat_pTjet30GeV": np.array([600, 600, 601, 602, 602])[rows],
        "HTXS_stage1_2_fine_cat_pTjet30GeV": np.array([1, 2, 1, 3, 3])[rows],
        "genWeight": GENW[rows],
        "LHEScaleWeight": ak.to_regular(ak.Array(SCALE[rows])),
    }, depth_limit=1)


def test_postsel_sums_cover_the_presel_bins():
    out = json.loads(_custom_accumulator(_presel_sums(_inputs(slice(None))), _inputs([0, 2])))
    assert list(out) == [
        "sum_genw_presel_HTXS_stage1_2_cat_pTjet30GeV", "sum_genw_presel_HTXS_stage1_2_fine_cat_pTjet30GeV",
        "sum_lhescalew_presel_HTXS_stage1_2_cat_pTjet30GeV", "sum_lhescalew_presel_HTXS_stage1_2_fine_cat_pTjet30GeV",
        "sum_genw_postsel_HTXS_stage1_2_cat_pTjet30GeV", "sum_genw_postsel_HTXS_stage1_2_fine_cat_pTjet30GeV",
        "sum_lhescalew_postsel_HTXS_stage1_2_cat_pTjet30GeV", "sum_lhescalew_postsel_HTXS_stage1_2_fine_cat_pTjet30GeV",
    ]
    assert out["sum_genw_presel_HTXS_stage1_2_cat_pTjet30GeV"] == {"600": 3.0, "601": 4.0, "602": 24.0}
    assert out["sum_genw_postsel_HTXS_stage1_2_cat_pTjet30GeV"] == {"600": 1.0, "601": 4.0, "602": 0.0}
    assert out["sum_genw_postsel_HTXS_stage1_2_fine_cat_pTjet30GeV"] == {"1": 5.0, "2": 0.0, "3": 0.0}
    assert out["sum_lhescalew_presel_HTXS_stage1_2_cat_pTjet30GeV"]["602"] == {"LHEScaleWeight_0": 24.0, "LHEScaleWeight_1": 40.0}


def test_deferred_accumulator_is_the_eager_one():
    presel = from_awkward("presel", _inputs(slice(None)))
    postsel = presel[presel.genWeight < 5]
    sums = graphed.apply(_presel_sums, presel, output_type="scalar string")
    deferred = graphed.materialize(graphed.apply(_custom_accumulator, sums, postsel, output_type="scalar string"))
    assert deferred == _custom_accumulator(_presel_sums(_inputs(slice(None))), _inputs([0, 1, 2]))
