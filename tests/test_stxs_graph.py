import json
import os
from importlib import resources

import graphed
import pytest
from coffea.nanoevents import NanoAODSchema, NanoEventsFactory
from graphed import systematics as gs

from higgs_dna.workflows import STXSProcessor

PHOTON_LABELS = ("nominal", "FNUF_up", "FNUF_down", "Material_up", "Material_down")


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    with resources.open_text("higgs_dna.metaconditions", "Era2022_v1.json") as f:
        metaconditions = json.load(f)
    stxs = STXSProcessor(
        year={"ggH": ["2022postEE"]}, metaconditions=metaconditions, nano_version=13, apply_trigger=True, skipJetVetoMap=True,
        corrections={"ggH": ["jerc_jet_syst"]}, systematics={"ggH": ["FNUF", "Material"]},
        output_location=str(tmp_path_factory.mktemp("out")),
    )
    events = NanoEventsFactory.from_root(
        {"tests/samples/skimmed_nano/ggH_M125_amcatnlo_v13.root": {"object_path": "Events", "steps": [[0, 100], [100, 200]]}},
        schemaclass=NanoAODSchema, mode="graphed", metadata={"dataset": "ggH"},
    ).events()
    return stxs, stxs.process(events)


def test_htxs_sums_split_only_by_the_photon_families(recorded):
    stxs, out = recorded
    assert {"jec_syst_Total_up", "jer_syst_down"} <= {os.path.basename(w.destination) for w in out["writes"]}
    assert gs.labels(stxs.custom_accumulator) == PHOTON_LABELS


def test_presel_sums_are_one_node_for_every_universe(recorded):
    stxs, _ = recorded
    members = [gs.member_of(stxs.custom_accumulator, label) for label in PHOTON_LABELS]
    ir = graphed.compile_ir(members[0].session, *members).ir
    assert (ir.count(b"opaque:_presel_sums"), ir.count(b"opaque:_custom_accumulator")) == (1, len(PHOTON_LABELS))
