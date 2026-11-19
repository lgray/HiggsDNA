import logging

import awkward as ak
import graphed
import numpy as np
from graphed.awkward import from_awkward

from higgs_dna.utils.misc_utils import debug_tau_jc, max_over_jets

JETS = [[1.0, np.nan, np.nan, -np.inf], [2.0, 1.0, np.nan, -np.inf]]


def test_max_over_jets_is_upstreams_max_over_the_jet_list():
    upstream = ak.max(ak.Array(JETS), axis=0).tolist()
    assert upstream == [2.0, 1.0, -np.inf, -np.inf]
    assert max_over_jets([ak.Array(j) for j in JETS]).tolist() == upstream
    source = from_awkward("jets", ak.Array({f"j{i}": j for i, j in enumerate(JETS)}))
    assert graphed.materialize(max_over_jets([source.j0, source.j1])).tolist() == upstream


def test_debug_tau_jc_logs_the_chunk_values_only_at_debug(caplog):
    logger = logging.getLogger("higgs_dna.test_tau_jc")
    source = from_awkward("taujc", ak.Array({"e": [3.0, 4.0], "pz": [1.0, 2.0], "tau": [0.5, 0.25]}))
    tau = source.tau
    logger.setLevel(logging.INFO)
    assert debug_tau_jc(logger, "TauJC", 0, source.e, source.pz, tau) is tau
    logger.setLevel(logging.DEBUG)
    with caplog.at_level(logging.DEBUG, logger=logger.name):
        assert graphed.materialize(debug_tau_jc(logger, "TauJC", 0, source.e, source.pz, tau)).tolist() == [0.5, 0.25]
    assert [r.getMessage() for r in caplog.records if r.name == logger.name] == [
        "TauJC: Jet 0: Energy=[3, 4], Pz=[1, 2], TauJC=[0.5, 0.25]"]
