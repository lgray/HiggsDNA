from higgs_dna.workflows.pipeline import Pipeline

from higgs_dna.tools.SC_eta import add_photon_SC_eta
from higgs_dna.tools.EELeak_region import veto_EEleak_flag
from higgs_dna.tools.EcalBadCalibCrystal_events import remove_EcalBadCalibCrystal_events
from higgs_dna.selections.photon_selections import photon_preselection
from higgs_dna.tools.jetID import add_jetId
from higgs_dna.selections.diphoton_selections import build_diphoton_candidates, apply_fiducial_cut_det_level
from higgs_dna.selections.lepton_selections import select_electrons, select_muons
from higgs_dna.selections.jet_selections import select_jets, jetvetomap, getBTagMVACut
from higgs_dna.utils.dumping_utils import diphoton_ak_array
from higgs_dna.utils.misc_utils import as_nominal, choose_jet, per_chunk
from higgs_dna.tools.flow_corrections import apply_flow_corrections_to_photons
from higgs_dna.tools.gen_helpers import get_fiducial_flag, get_genJets
from higgs_dna.tools.Frixione_helper import attach_frixione_isolation_flag_to_diphotons, attach_geninfo_to_photons

from higgs_dna.systematics.MET_systematics import propagate_object_corrections_to_met


from typing import Any, Dict, List, Optional
import awkward as ak
import numpy as np
import vector
import graphed
from functools import partial
import copy

import logging

logger = logging.getLogger(__name__)

vector.register_awkward()


def _note_if_empty(keep):
    """Pass the cut mask through, with upstream's message for a chunk where no event has a diphoton candidate."""
    if len(keep) == 0:
        logger.info("No surviving events in this run!")
    return keep


def _lhe_reweighting(events):
    """Whether the LHE-reweighting columns are written (None without the branch), and the event column that checks it per chunk.

    The dataset's first row decides; the event column raises for a chunk whose first event disagrees.
    """
    if "LHEReweightingWeight" not in events.fields:
        return None, events.event
    n_reweighting = ak.num(events.LHEReweightingWeight)
    first = graphed.head(n_reweighting, 1)
    live = len(first) > 0 and bool(first[0] > 0)
    event = per_chunk(partial(_first_event_agrees, live), n_reweighting, events.event,
                      output_type=str(events.event.type.content))
    return live, event


def _first_event_agrees(live, n_reweighting, event):
    """Pass ``event`` through, raising when the chunk's first event disagrees with the dataset's LHE-reweighting schema."""
    if len(n_reweighting) > 0 and bool(n_reweighting[0] > 0) != live:
        raise ValueError(
            f"this chunk's first event {'has no' if live else 'has'} LHEReweightingWeight entries, unlike the dataset's first rows"
        )
    return event


class TopProcessor(Pipeline):  # type: ignore
    wo_btag_column = "bTagWeight"
    sum_modifiers_matching = "bTagSF"

    def __init__(
        self,
        metaconditions: Dict[str, Any],
        systematics: Dict[str, List[Any]] = None,
        corrections: Dict[str, List[Any]] = None,
        apply_trigger: bool = False,
        nano_version: int = None,
        bTagEffFileName: Optional[str] = None,
        output_location: Optional[str] = None,
        taggers: Optional[List[Any]] = None,
        trigger_group=".*DoubleEG.*",
        analysis="mainAnalysis",
        applyCQR: bool = False,
        skipJetVetoMap: bool = False,
        year: Dict[str, List[str]] = None,
        fiducialCuts: str = "classical",
        doDeco: bool = False,
        Smear_sigma_m: bool = False,
        doFlow_corrections: bool = False,
        validate_with_electrons: bool = False,
        output_format: str = "parquet",
    ) -> None:
        super().__init__(
            metaconditions,
            systematics=systematics,
            corrections=corrections,
            apply_trigger=apply_trigger,
            nano_version=nano_version,
            bTagEffFileName=bTagEffFileName,
            output_location=output_location,
            taggers=taggers,
            trigger_group=trigger_group,
            analysis=analysis,
            applyCQR=applyCQR,
            skipJetVetoMap=skipJetVetoMap,
            year=year,
            fiducialCuts=fiducialCuts,
            doDeco=doDeco,
            Smear_sigma_m=Smear_sigma_m,
            doFlow_corrections=doFlow_corrections,
            validate_with_electrons=validate_with_electrons,
            output_format=output_format
        )
        self.nano_version = nano_version

        self.el_id_wp = "WP90"
        self.name_convention = "DAS"
        self.min_mvaid = -0.7
        if self.nano_version == 15:
            self.bjet_mva = "btagUParTAK4B"
        else:
            self.bjet_mva = "robustParticleTransformer"

    def process_extra(self, events: ak.Array) -> ak.Array:
        return events, {}

    def postprocess(self, accumulant: Dict[Any, Any]) -> Any:
        pass

    def lhe_columns(self, events, name: str) -> Dict[str, Any]:
        if name == "LHEPdf" and hasattr(events, "LHEPdfWeight"):
            # top stores the sample's PDF weights unpadded, minus the two AlphaS weights
            return {"nweight_LHEPdf": ak.num(events.LHEPdfWeight, axis=1) - 2, "weight_LHEPdf": events.LHEPdfWeight[:, :-2]}
        columns = super().lhe_columns(events, name)
        if not columns:
            logger.info(f"No {name} Weights in dataset {self.dataset_name}")
        return columns

    def process(self, events: ak.Array) -> Dict[Any, Any]:
        print("\n \t INFO: running top processor. \n")
        dataset_name = events.metadata["dataset"]
        add_frixione_info = dataset_name.startswith(("TTG", "TTto", "TGQB", "TJGG", "TBbarQ", "TbarBQ"))
        if "sideband" in dataset_name.lower():
            self.min_mvaid = -0.95

        events = self.begin(events)

        # apply jetvetomap
        if not self.skipJetVetoMap:
            events = jetvetomap(
                self, events, logger, dataset_name, year=self.year[dataset_name][0]
            )

        # remove events affected by EcalBadCalibCrystal
        if self.data_kind == "data":
            excluded_years = ["2018", "2017", "2016preVFP", "2016postVFP"]
            if self.year[dataset_name][0] not in excluded_years:
                events = remove_EcalBadCalibCrystal_events(events)

        # add zero photon mass and charge
        # TODO: remove this temporary fix when https://github.com/scikit-hep/vector/issues/498 is resolved
        events["Photon"] = self.add_zero_photon_mass_and_charge(events.Photon)

        # we need ScEta for corrections and systematics, it is present in NanoAODv13+ and can be calculated using PV for older versions
        events["Photon"] = add_photon_SC_eta(events.Photon, events.PV)

        if self.validate_with_electrons:
            # select photons with an associated electron and a pixel seed
            photons_mask = (events.Photon.electronIdx != -1) & (events.Photon.pixelSeed)
            events["Photon"] = events.Photon[photons_mask]
            events = events[ak.num(events.Photon) >= 2]

        # Need to add ScEta variables to electrons for scale and smearing corrections
        electrons = events.Electron
        electrons["ScEta"] = electrons.eta + electrons.deltaEtaSC
        electrons["isScEtaEB"] = np.abs(electrons.ScEta) < 1.4442
        electrons["isScEtaEE"] = np.abs(electrons.ScEta) > 1.566
        events["Electron"] = electrons

        # add veto EE leak branch for photons, could also be used for electrons
        if self.year[dataset_name][0] == "2022postEE":
            events["Photon"] = veto_EEleak_flag(self, events.Photon)

        # we need the uncorrected pt for jets, photons, electrons and muons for the type-I MET correction
        # field pt_raw is already defined in jerc_jet in a different way, so the name should be avoided
        events["Photon"] = ak.with_field(events.Photon, events.Photon.pt, "pt_nano")
        events["Electron"] = ak.with_field(events.Electron, events.Electron.pt, "pt_nano")
        events["Muon"] = ak.with_field(events.Muon, events.Muon.pt, "pt_nano")
        events["Jet"] = ak.with_field(events.Jet, events.Jet.pt, "pt_nano")

        events = self.apply_object_corrections(events)

        original_photons = events.Photon
        # the MET collection below takes the name MET, so the NanoAOD MET significance is read first
        met_significance = events.PuppiMET.significance if self.nano_version >= 15 else events.MET.significance
        original_met = ak.zip(
            {"pt": events.PuppiMET.pt, "phi": events.PuppiMET.phi},
            with_name="MissingET",
        )

        # Computing the normalizing flow correction
        if self.data_kind == "mc" and self.doFlow_corrections:
            original_photons = apply_flow_corrections_to_photons(
                original_photons,
                events,
                self.meta,
                self.year[dataset_name][0],
                self.add_photonid_mva_run3,
                logger
            )

        # from here on the collections carry every requested object systematic, and Jet its JERC variations
        events = self.vary_objects(
            events,
            {"Photon": original_photons, "Electron": events.Electron, "Muon": events.Muon, "MET": original_met},
        )
        photons, electrons, muons, jets, MET = events.Photon, events.Electron, events.Muon, events.Jet, events.MET

        if self.chained_quantile is not None:
            photons = self.chained_quantile.apply(photons, events)
        # recompute photonid_mva on the fly
        if self.photonid_mva_EB and self.photonid_mva_EE:
            photons = self.add_photonid_mva(photons, events)

        # photon preselection
        if self.validate_with_electrons:
            photons = photon_preselection(self, photons, events, year=self.year[dataset_name][0], electron_veto=False, revert_electron_veto=True)
        else:
            photons = photon_preselection(self, photons, events, year=self.year[dataset_name][0])

        if (self.data_kind == "mc" and add_frixione_info == True):
            photons = attach_geninfo_to_photons(photons)

        diphotons = build_diphoton_candidates(photons, self.min_pt_lead_photon)

        # Apply the fiducial cut at detector level with helper function
        diphotons = apply_fiducial_cut_det_level(self, diphotons)

        # baseline modifications to diphotons
        if self.diphoton_mva is not None:
            diphotons = self.add_diphoton_mva(diphotons, events)

        # workflow specific processing
        events, process_extra = self.process_extra(events)
        if process_extra:
            raise NotImplementedError("process_extra outputs are not plan outputs yet (phase P3)")

        cut_L = getBTagMVACut(self.bjet_mva, "L", self.year[dataset_name][0])
        cut_M = getBTagMVACut(self.bjet_mva, "M", self.year[dataset_name][0])
        cut_T = getBTagMVACut(self.bjet_mva, "T", self.year[dataset_name][0])
        cut_XT = getBTagMVACut(self.bjet_mva, "XT", self.year[dataset_name][0])
        cut_XXT = getBTagMVACut(self.bjet_mva, "XXT", self.year[dataset_name][0])
        btag_score = jets.btagUParTAK4B if self.nano_version == 15 else jets.btagRobustParTAK4B
        pass_bTag = ak.where(
            btag_score > cut_XXT, 5,
            ak.where(
                btag_score > cut_XT, 4,
                ak.where(
                    btag_score > cut_T, 3,
                    ak.where(
                        btag_score > cut_M, 2,
                        ak.where(
                            btag_score > cut_L, 1, 0
                        )
                    )
                )
            )
        )

        # jet_variables
        jets = ak.zip(
            {
                "pt": jets.pt,
                "pt_nano": jets.pt_nano,
                "eta": jets.eta,
                "phi": jets.phi,
                "mass": jets.mass,
                "charge": ak.zeros_like(jets.pt),
                "hFlav": jets.hadronFlavour if self.data_kind == "mc" else ak.zeros_like(jets.pt),
                "pass_bTag": pass_bTag,
                "btagPNetB": jets.btagPNetB,
                "btagPNetCvB": jets.btagPNetCvB,
                "btagPNetCvL": jets.btagPNetCvL,
                "btagPNetQvG": jets.btagPNetQvG,
                "btagPNetTauVJet": jets.btagPNetTauVJet,

                **({
                    "btagUParTAK4B": jets.btagUParTAK4B,
                    "btagUParTAK4CvB": jets.btagUParTAK4CvB,
                    "btagUParTAK4QvG": jets.btagUParTAK4QvG,
                    "btagUParTAK4TauVJet": jets.btagUParTAK4TauVJet,
                } if self.nano_version == 15 else {
                    "btagRobustParTAK4B": jets.btagRobustParTAK4B,
                    "btagRobustParTAK4CvB": jets.btagRobustParTAK4CvB,
                    "btagRobustParTAK4CvL": jets.btagRobustParTAK4CvL,
                    "btagRobustParTAK4QG": jets.btagRobustParTAK4QG,
                }),

                "jetId": add_jetId(jets, self.nano_version, self.year[dataset_name][0], flattenUnflatten=True),  # add jet ID based on nano version
                **(
                    {"neHEF": jets.neHEF, "neEmEF": jets.neEmEF, "chEmEF": jets.chEmEF, "muEF": jets.muEF} if self.nano_version == 12 else {}
                ),
                **(
                    {"neHEF": jets.neHEF, "neEmEF": jets.neEmEF, "chMultiplicity": jets.chMultiplicity, "neMultiplicity": jets.neMultiplicity, "chEmEF": jets.chEmEF, "chHEF": jets.chHEF, "muEF": jets.muEF} if self.nano_version >= 13 else {}
                ),
            }
        )
        jets = ak.with_name(jets, "PtEtaPhiMCandidate")

        electrons = ak.zip(
            {
                "pt": electrons.pt,
                "pt_nano": electrons.pt_nano,
                "eta": electrons.eta,
                "phi": electrons.phi,
                "mass": electrons.mass,
                "charge": electrons.charge,
                "mvaIso_WP90": electrons.mvaIso_WP90,
                "mvaIso_WP80": electrons.mvaIso_WP80,
                **({"mvaTTH": electrons.promptMVA} if self.nano_version == 15 else {"mvaTTH": electrons.mvaTTH}),
                "genPartFlav": electrons.genPartFlav if self.data_kind == "mc" else np.full_like(electrons.pt, -999),
                "pfRelIso03_all": electrons.pfRelIso03_all,
                "pfRelIso03_chg": electrons.pfRelIso03_chg,
            }
        )
        electrons = ak.with_name(electrons, "PtEtaPhiMCandidate")

        muons = ak.zip(
            {
                "pt": muons.pt,
                "pt_nano": muons.pt_nano,
                "eta": muons.eta,
                "phi": muons.phi,
                "mass": muons.mass,
                "charge": muons.charge,
                "tightId": muons.tightId,
                "mediumId": muons.mediumId,
                "looseId": muons.looseId,
                "isGlobal": muons.isGlobal,
                "pfIsoId": muons.pfIsoId,
                **({"mvaTTH": muons.promptMVA} if self.nano_version == 15 else {"mvaTTH": muons.mvaTTH}),
                "genPartFlav": muons.genPartFlav if self.data_kind == "mc" else np.full_like(muons.pt, -999),
                "pfRelIso03_all": muons.pfRelIso03_all,
                "pfRelIso03_chg": muons.pfRelIso03_chg,
            }
        )
        muons = ak.with_name(muons, "PtEtaPhiMCandidate")

        # apply type-I MET correction before selecting (i.e. removing possibly corrected) jets and leptons
        met_corr = propagate_object_corrections_to_met(MET, objects=(jets, photons, electrons, muons), raw_pt_name="pt_nano")
        diphotons["met_pt"] = met_corr.pt
        diphotons["met_phi"] = met_corr.phi
        diphotons["met_significance"] = met_significance

        # lepton cleaning
        electrons = electrons[select_electrons(self, electrons, diphotons)]
        muons = muons[select_muons(self, muons, diphotons)]
        jets = jets[select_jets(self, jets, diphotons, muons, electrons)]

        # remove "jet horns". Although there is no final recipe, applying pT > 50 GeV for jets with abs(eta) in (2.5, 3) seems to help
        # See https://gitlab.cern.ch/cms-jetmet/coordination/coordination/-/issues/113
        excluded_years = ["2018", "2017", "2016preVFP", "2016postVFP"]
        if self.year[dataset_name][0] not in excluded_years:
            jets = jets[
                ~((jets.pt < 50) & (np.abs(jets.eta) > 2.5) & (np.abs(jets.eta) < 3))
            ]
        # ordering in pt since corrections may have changed the order
        electrons = electrons[ak.argsort(electrons.pt, ascending=False)]
        muons = muons[ak.argsort(muons.pt, ascending=False)]
        jets = jets[ak.argsort(jets.pt, ascending=False)]

        # adding selected jets, electrons and muons to events to be used in SF calculations
        events["sel_jets"] = jets
        events["sel_muons"] = muons
        events["sel_electrons"] = electrons

        # Standard jet and bjet counting (pt > 20 GeV)
        n_jets = ak.num(jets)
        n_jets_forward = ak.num(jets[np.abs(jets.eta) > 2.5])
        n_jets_central = ak.num(jets[np.abs(jets.eta) <= 2.5])

        n_bjets_loose = ak.num(jets[jets.pass_bTag >= 1])
        n_bjets_medium = ak.num(jets[jets.pass_bTag >= 2])
        n_bjets_tight = ak.num(jets[jets.pass_bTag >= 3])
        n_bjets_xtight = ak.num(jets[jets.pass_bTag >= 4])
        n_bjets_xxtight = ak.num(jets[jets.pass_bTag >= 5])

        # Jet and bjet counting with pt > 25 GeV
        jets_25 = jets[jets.pt > 25]
        n_jets_25 = ak.num(jets_25)
        n_jets_forward_25 = ak.num(jets_25[np.abs(jets_25.eta) > 2.5])
        n_jets_central_25 = ak.num(jets_25[np.abs(jets_25.eta) <= 2.5])

        n_bjets_loose_25 = ak.num(jets_25[jets_25.pass_bTag >= 1])
        n_bjets_medium_25 = ak.num(jets_25[jets_25.pass_bTag >= 2])
        n_bjets_tight_25 = ak.num(jets_25[jets_25.pass_bTag >= 3])
        n_bjets_xtight_25 = ak.num(jets_25[jets_25.pass_bTag >= 4])
        n_bjets_xxtight_25 = ak.num(jets_25[jets_25.pass_bTag >= 5])

        # Store all jet and bjet counting variables in diphotons
        diphotons["n_jets"] = n_jets
        diphotons["n_jets_forward"] = n_jets_forward
        diphotons["n_jets_central"] = n_jets_central
        diphotons["n_bjets_loose"] = n_bjets_loose
        diphotons["n_bjets_medium"] = n_bjets_medium
        diphotons["n_bjets_tight"] = n_bjets_tight
        diphotons["n_bjets_xtight"] = n_bjets_xtight
        diphotons["n_bjets_xxtight"] = n_bjets_xxtight
        diphotons["JetHT"] = ak.sum(jets.pt, axis=1)

        diphotons["n_jets_25"] = n_jets_25
        diphotons["n_jets_forward_25"] = n_jets_forward_25
        diphotons["n_jets_central_25"] = n_jets_central_25
        diphotons["n_bjets_loose_25"] = n_bjets_loose_25
        diphotons["n_bjets_medium_25"] = n_bjets_medium_25
        diphotons["n_bjets_tight_25"] = n_bjets_tight_25
        diphotons["n_bjets_xtight_25"] = n_bjets_xtight_25
        diphotons["n_bjets_xxtight_25"] = n_bjets_xxtight_25
        diphotons["JetHT_25"] = ak.sum(jets_25.pt, axis=1)

        max_btag_score = ak.max(btag_score, axis=1)
        diphotons["max_btag_score"] = ak.fill_none(max_btag_score, -999.0)
        second_btag_score = ak.where(btag_score == max_btag_score[:, None], -999.0, btag_score)
        diphotons["secondmax_bTag_score"] = ak.fill_none(ak.max(second_btag_score, axis=1), -999.0)

        # For jets with pt > 25 GeV
        btag_score_25 = jets_25.btagUParTAK4B if self.nano_version == 15 else jets_25.btagRobustParTAK4B
        max_btag_score_25 = ak.max(btag_score_25, axis=1)
        diphotons["max_btag_score_25"] = ak.fill_none(max_btag_score_25, -999.0)
        second_btag_score_25 = ak.where(btag_score_25 == max_btag_score_25[:, None], -999.0, btag_score_25)
        diphotons["secondmax_bTag_score_25"] = ak.fill_none(ak.max(second_btag_score_25, axis=1), -999.0)

        num_jets = 8
        jet_properties = [
            "pt", "eta", "phi", "mass", "charge", "btagPNetB", "btagPNetCvB", "btagPNetCvL",
            "btagPNetQvG", "btagPNetTauVJet", "pass_bTag",
            *(
                [
                    "btagUParTAK4B","btagUParTAK4CvB","btagUParTAK4QvG","btagUParTAK4TauVJet"
                ] if self.nano_version == 15 else [
                    "btagRobustParTAK4B", "btagRobustParTAK4CvB","btagRobustParTAK4CvL",
                    "btagRobustParTAK4QG"]
            )
        ]
        for i in range(num_jets):
            for prop in jet_properties:
                key = f"jet{i + 1}_{prop}"
                value = choose_jet(getattr(jets, prop), i, -999.0)
                diphotons[key] = value

        # Adding a 'generation' field to electrons and muons
        electrons['generation'] = ak.ones_like(electrons.pt)
        electrons['ElectronMvaIso_WP80_MuonTightID'] = ak.ones_like(electrons.mvaIso_WP80)
        muons['generation'] = 2 * ak.ones_like(muons.pt)
        muons['ElectronMvaIso_WP80_MuonTightID'] = ak.ones_like(muons.tightId)

        # Combine electrons and muons into a single leptons collection
        leptons = ak.concatenate([electrons, muons], axis=1)
        leptons = ak.with_name(leptons, "PtEtaPhiMCandidate")
        leptons = leptons[ak.argsort(leptons.pt, ascending=False)]
        n_leptons = ak.num(leptons)
        leptons_tight = ak.concatenate([electrons[electrons.mvaIso_WP80], muons[muons.tightId]], axis=1)
        n_leptons_tight = ak.num(leptons_tight)

        diphotons["n_leptons_tight"] = n_leptons_tight
        diphotons["n_leptons"] = n_leptons

        # Annotate diphotons with selected leptons properties
        lepton_properties = ["pt", "eta", "phi", "mass", "charge", "generation", "ElectronMvaIso_WP80_MuonTightID", "mvaTTH", "genPartFlav", "pfRelIso03_all", "pfRelIso03_chg"]
        num_leptons = 2  # Number of leptons to select
        for i in range(num_leptons):
            for prop in lepton_properties:
                key = f"lepton{i + 1}_{prop}"
                # Retrieve the value using the choose_jet function (which can be used for leptons as well)
                value = choose_jet(getattr(leptons, prop), i, -999.0)
                # Store the value in the diphotons dictionary
                diphotons[key] = value

        diphotons = ak.firsts(diphotons)
        if (self.data_kind == "mc" and add_frixione_info == True):
            diphotons = attach_frixione_isolation_flag_to_diphotons(events["GenPart"], diphotons, frix_cones=[0.05, 0.4])

        original_diphotons = copy.copy(diphotons)
        lhe_reweighting, event = _lhe_reweighting(events) if self.data_kind == "mc" else (None, events.event)
        # annotate diphotons with event information
        diphotons["event"] = event
        diphotons["lumi"] = events.luminosityBlock
        diphotons["run"] = events.run
        # nPV just for validation of pileup reweighting
        diphotons["nPV"] = events.PV.npvs
        diphotons["fixedGridRhoAll"] = events.Rho.fixedGridRhoAll
        # annotate diphotons with dZ information (difference between z position of GenVtx and PV) as required by flashggfinalfits
        if self.data_kind == "mc":
            diphotons["genWeight"] = events.genWeight
            diphotons["dZ"] = events.GenVtx.z - events.PV.z
            diphotons["HTXS_Higgs_pt"] = events.HTXS.Higgs_pt
            diphotons["HTXS_Higgs_y"] = events.HTXS.Higgs_y
            diphotons["HTXS_njets30"] = events.HTXS.njets30
            diphotons["HTXS_stage_0"] = events.HTXS.stage_0
        else:
            diphotons["dZ"] = ak.zeros_like(events.PV.z)

        # drop events without a preselected diphoton candidate
        selection_mask = ~ak.is_none(diphotons)
        diphotons = diphotons[selection_mask]

        weights, weight_columns = None, {}
        if self.data_kind == "mc":
            selected = events[selection_mask]
            weights, weight_columns = self.event_weights(
                selected,
                original_diphotons[selection_mask],
                # adding muons and electrons because I don't want to introduce a naming obligation like e.g. "sel_muons" in the syst functions
                muons=selected["sel_muons"],
                electrons=selected["sel_electrons"],
                jets=selected["sel_jets"],
                bTagEffFileName="tth_th",
            )
            diphotons["bTagWeight"] = weights.partial_weight(include=["bTagMultiFixedWP"])

            # for fiducial phase space definitions
            diphotons['fiducialClassicalFlag'] = get_fiducial_flag(selected, flavour='Classical')
            diphotons['fiducialGeometricFlag'] = get_fiducial_flag(selected, flavour='Geometric')
            genJets = get_genJets(
                selected,
                pt_cut=self.jet_pt_threshold,
                eta_cut=2.5,
                jet_pho_min_dr=self.jet_pho_min_dr,
                jet_ele_min_dr=self.jet_ele_min_dr,
                jet_muo_min_dr=self.jet_muo_min_dr,
                electron_pt_threshold=self.electron_pt_threshold,
                electron_max_eta=self.electron_max_eta,
                muon_pt_threshold=self.muon_pt_threshold,
                muon_max_eta=self.muon_max_eta,
            )
            diphotons["GenNBJet"] = ak.sum(
                (genJets.hadronFlavour == 5), axis=-1
            )

            diphotons["weight"] = weights.weight()
            diphotons["weight_central"] = weights.weight() / events["genWeight"][selection_mask]

            if lhe_reweighting:
                diphotons["LHEReweightingWeight"] = events.LHEReweightingWeight[selection_mask]
                diphotons["LHEWeight"] = events.LHEWeight[selection_mask]

        # Add weight variables (=1) for data for consistent datasets
        else:
            diphotons["weight_central"] = ak.ones_like(
                diphotons["event"]
            )
            diphotons["weight"] = ak.ones_like(diphotons["event"])

        # save some disk space, as this analysis targets top quark decays, we can remove events without any jet
        keep = diphotons.n_jets > 0
        if not self.validate_with_electrons:
            # select events within standard HGG mass window only, after all corrections & systematics were applied
            keep = keep & (diphotons.mass > 100) & (diphotons.mass < 180)
        if "sideband" in dataset_name.lower():
            # keep only events in the photon ID sideband: one photon passing, one failing
            photon_IDs = ak.concatenate(
                [diphotons.pho_lead.mvaID[:, None], diphotons.pho_sublead.mvaID[:, None]],
                axis=1,
            )
            keep = keep & (ak.max(photon_IDs, axis=1) > -0.7) & (ak.min(photon_IDs, axis=1) < -0.7)

        keep = per_chunk(_note_if_empty, keep, output_type=str(as_nominal(keep).type.content))

        akarr = diphoton_ak_array(self, diphotons)
        # Remove fixedGridRhoAll from photons to avoid having event-level info per photon
        akarr = akarr[[field for field in akarr.fields if "lead_fixedGridRhoAll" not in field]]
        return self.finish(akarr, weights, weight_columns, context=events, keep=keep)
