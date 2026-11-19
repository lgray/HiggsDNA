from higgs_dna.workflows.pipeline import Pipeline, write_parquet
from higgs_dna.tools.SC_eta import add_photon_SC_eta
from higgs_dna.tools.EELeak_region import veto_EEleak_flag
from higgs_dna.tools.EcalBadCalibCrystal_events import remove_EcalBadCalibCrystal_events
from higgs_dna.tools.gen_helpers import get_fiducial_flag, get_higgs_gen_attributes, match_jet, match_fatjet_hbb, match_jet_to_genpart
from higgs_dna.tools.sigma_m_tools import compute_sigma_m
from higgs_dna.tools.HHbbgg_bpairing import Compute_DNN_bpairing
from higgs_dna.tools.HHbbgg_vbfpairing import apply_VBFHH_pairing
from higgs_dna.tools.HHbbgg_mbb_regression import calculate_mbb_regression
from higgs_dna.tools.jetID import add_jetId
from higgs_dna.selections.photon_selections import photon_preselection
from higgs_dna.selections.diphoton_selections import build_diphoton_candidates, apply_fiducial_cut_det_level
from higgs_dna.selections.lepton_selections import select_electrons, select_muons
from higgs_dna.selections.jet_selections import select_jets, select_jets_eta_dependent, select_fatjets, jetvetomap
from higgs_dna.utils.dumping_utils import diphoton_ak_array
from higgs_dna.utils.misc_utils import choose_jet
from higgs_dna.selections.HHbbgg_selections import (
    getCosThetaStar_CS,
    get_HHbbgg,
    getCosThetaStar_gg,
    getCosThetaStar_jj,
    DeltaR,
    min_of,
    Cxx,
    getChi_t0,
    getChi_t1,
    DeltaPhi,
)
from higgs_dna.tools.flow_corrections import apply_flow_corrections_to_photons

from higgs_dna.tools.mass_decorrelator import decorrelate_mass_resolution
from higgs_dna.tools.truth_info import get_truth_info_dict


from contextlib import contextmanager
from typing import Any, Dict, List, Optional
import functools
import awkward as ak
import numpy
import os
import json
import vector
import copy

import logging

logger = logging.getLogger(__name__)

vector.register_awkward()


#: metadata entry, nonzero when only some events of a chunk have a b from a Higgs
PARTIAL_HBB = "_partial_Hbb"


def _write_part(akarr, destination, metadata, guards):
    """HHbbgg's parquet part: the chunk-guarded fields its chunk did not reach dropped, the LHE sums per index."""
    metadata = dict(metadata)
    if metadata.pop(PARTIAL_HBB, "0") != "0":
        raise ValueError(f"{destination}: only some events have a b from a Higgs, where HiggsDNA's jet*_genMatched_Hbb matching fails")
    drop = set()
    for key, fields in guards:
        if metadata.pop(key) == "0":
            drop.update(fields)
    akarr = akarr[[field for field in akarr.fields if field not in drop]]
    for name in ("LHEScale", "LHEPdf"):
        if f"weight_{name}" in akarr.fields:
            for index, elem in enumerate(ak.sum(akarr[f"weight_{name}"], axis=0)):
                metadata[f"sum_weight_{name}_{index}"] = str(elem)
    write_parquet(akarr, destination, metadata)


class HHbbggProcessor(Pipeline):
    sum_modifiers_matching = "bTagSF"
    jerc_collections = ("Jet", "FatJet")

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
        fiducialCuts: str = "store_flag",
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
            nano_version=nano_version,
            apply_trigger=apply_trigger,
            output_location=output_location,
            bTagEffFileName=bTagEffFileName,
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

        self.bbgg_analysis = ["Res", "Res_DNNpair", "nonRes", "nonResReg", "nonResReg_DNNpair", "nonResReg_vbfpair"]
        self.nano_version = nano_version
        self.name_convention = "DAS"

        # muon selection cuts
        self.muon_pt_threshold = 15
        self.global_muon = True
        self.mu_iso_wp = "loose"
        self.muon_photon_min_dr = 0.4
        self.muon_max_dxy = 0.2
        self.muon_max_dz = 0.5

        # electron selection cuts
        self.el_id_wp = "WP80"
        self.electron_photon_min_dr = 0.3
        self.electron_max_dxy = 0.2
        self.electron_max_dz = 0.5

        # jet selection cuts
        self.jet_jetId = "tightLepVeto"  # can be "tightLepVeto" or "tight": https://twiki.cern.ch/twiki/bin/view/CMS/JetID13p6TeV#nanoAOD_Flags
        self.jet_max_eta = 4.7
        self.jet_eta_thresholds = [2.5, 3.0, 4.7]  # For eta-dependent jet pt cuts

        self.clean_jet_dipho = False
        self.clean_jet_pho = True
        self.clean_jet_ele = False
        self.clean_jet_muo = False

        # fatjet selection cuts, same as jets but for photon dR and pT
        self.fatjet_dipho_min_dr = 0.8
        self.fatjet_pho_min_dr = 0.8
        self.fatjet_ele_min_dr = 0.8
        self.fatjet_muo_min_dr = 0.8
        self.fatjet_pt_threshold = 250
        self.fatjet_max_eta = 4.7

        self.clean_fatjet_dipho = False
        self.clean_fatjet_pho = True
        self.clean_fatjet_ele = False
        self.clean_fatjet_muo = False

        # Objects to save
        self.num_jets_to_store = 10
        self.num_fatjets_to_store = 4
        self.num_leptons_to_store = 4

        self.min_mvaid = -0.9

        # Choose fiducial cut
        self.fiducialCuts = "store_flag"  # right now, this is needed even though default for HHbbgg workflow is store_flag as the defualt command line argument for fiducialCuts ('classical') over rides the default of the workflow

    def process_extra(self, events: ak.Array) -> ak.Array:
        return events, {}

    def process(self, events: ak.Array) -> Dict[Any, Any]:
        events = self.begin(events)
        dataset_name = self.dataset_name
        metadata = self.metadata
        self._guards = []

        # apply jetvetomap: only retain events that without any jets in the EE leakage region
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
        electrons["isScEtaEB"] = numpy.abs(electrons.ScEta) < 1.4442
        electrons["isScEtaEE"] = numpy.abs(electrons.ScEta) > 1.566
        events["Electron"] = electrons

        # add veto EE leak branch for photons, could also be used for electrons
        if (
            self.year[dataset_name][0] == "2022EE"
            or self.year[dataset_name][0] == "2022postEE"
        ):
            events["Photon"] = veto_EEleak_flag(self, events.Photon)
            events["Photon"] = events.Photon[events.Photon.vetoEELeak]
            events["Electron"] = veto_EEleak_flag(self, events.Electron)
            events["Electron"] = events.Electron[events.Electron.vetoEELeak]

        # Keep a copy of the original, JES-corrected, non-PNet-regressed variables
        events["Jet"] = ak.with_field(events.Jet, events.Jet.pt, "pt_orig")
        events["FatJet"] = ak.with_field(events.FatJet, events.FatJet.pt, "pt_orig")

        events = self.apply_object_corrections(events)

        original_photons = events.Photon
        # HHbbgg builds its electrons from the unvaried collection, so electron systematics leave its output nominal
        nominal_electrons = events.Electron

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

        # from here on the collections carry every requested object systematic and JERC variation
        events = self.vary_objects(events, {"Photon": original_photons, "Electron": nominal_electrons})
        photons, jets = events.Photon, events.Jet
        # the jet variation fields are not FatJet properties: HHbbgg stores every remaining one
        fatjets = events.FatJet[[field for field in events.FatJet.fields if not field.endswith(("_up", "_down"))]]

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

        diphotons = build_diphoton_candidates(photons, self.min_pt_lead_photon)

        ## MODIFY WORKFLOW TO SAVE HLT PATHS ##
        HLT_triggers_to_save = [
            HLT_field for HLT_field in events.HLT.fields if 'HLT_Diphoton' in HLT_field
        ]
        for HLT_trigger in events.HLT.fields:
            if any(sub in HLT_trigger for sub in HLT_triggers_to_save):
                diphotons[HLT_trigger] = events.HLT[HLT_trigger]
        ## MODIFY WORKFLOW TO SAVE HLT PATHS ##

        # add genWeight column for claculating efficiencies
        if self.data_kind == "mc":
            diphotons["genWeight"] = events.genWeight

        self.calc_cut_flow("diphoton_selection", diphotons, metadata)

        # Apply the fiducial cut at detector level with helper function
        logger.info(f"Using fiducial cuts: {self.fiducialCuts}")
        diphotons = apply_fiducial_cut_det_level(self, diphotons)
        if self.fiducialCuts == "store_flag":
            diphotons = diphotons[(diphotons.pass_fiducial_classical)
                                  | (diphotons.pass_fiducial_geometric)]
        self.calc_cut_flow("fiducial_cut", diphotons, metadata)

        if self.data_kind == "mc":

            # Add the fiducial flags for particle level
            diphotons['fiducialClassicalFlag'] = get_fiducial_flag(events, flavour='Classical')
            diphotons['fiducialGeometricFlag'] = get_fiducial_flag(events, flavour='Geometric')

            # Did not completely update the genJet part of the base processor because HHbbgg has its own way of dealing with it. We may think of a way to use what was developped to improve our gen selection.
            # Changes that were not replicated here : https://gitlab.cern.ch/cms-analysis/general/HiggsDNA/-/commit/55846b80a83619a9112b95fb8824dfdb71eee0b2
            GenPTH, GenYH, GenPhiH, _, _ = get_higgs_gen_attributes(events)
            diphotons['GenPTH'] = ak.fill_none(GenPTH, -999.0)

        # baseline modifications to diphotons
        if self.diphoton_mva is not None:
            diphotons = self.add_diphoton_mva(diphotons, events)

        # workflow specific processing
        events, process_extra = self.process_extra(events)
        if process_extra:
            raise NotImplementedError("process_extra outputs are not plan outputs yet (phase P3)")

        # jet_variables
        jets = ak.zip(
            {
                "pt": jets.pt,
                "eta": jets.eta,
                "phi": jets.phi,
                "mass": jets.mass,
                "charge": ak.zeros_like(
                    jets.pt
                ),  # added this because jet charge is not a property of photons in nanoAOD v11. We just need the charge to build jet collection.
                "hFlav": jets.hadronFlavour if self.data_kind == "mc" else ak.zeros_like(jets.pt),
                "btagDeepFlav_B": jets.btagDeepFlavB,
                "btagDeepFlav_CvB": jets.btagDeepFlavCvB,
                "btagDeepFlav_CvL": jets.btagDeepFlavCvL,
                "btagDeepFlav_QG": jets.btagDeepFlavQG,
                "btagPNetB": jets.btagPNetB,
                "btagPNetCvL": jets.btagPNetCvL,
                "btagPNetQvG": jets.btagPNetQvG,
                "PNetRegPtRawCorr": jets.PNetRegPtRawCorr,  # Eventually we should add PNet bTag into if statements like below... keeping for now for 2022-23 DNN pairing and mass reg models
                "PNetRegPtRawCorrNeutrino": jets.PNetRegPtRawCorrNeutrino,
                "PNetRegPtRawRes": jets.PNetRegPtRawRes,
                "jetId": add_jetId(jets, self.nano_version, self.year[dataset_name][0], flattenUnflatten=True),  # add jet ID based on nano version
                "rawFactor": jets.rawFactor,
                "pt_orig": jets.pt_orig,
                **(
                    {"btagRobustParTAK4B": jets.btagRobustParTAK4B, "btagRobustParTAK4QG": jets.btagRobustParTAK4QG, "neHEF": jets.neHEF, "neEmEF": jets.neEmEF, "chEmEF": jets.chEmEF, "muEF": jets.muEF} if self.nano_version == 12 else {}
                ),
                **(
                    {"btagRobustParTAK4B": jets.btagRobustParTAK4B, "btagRobustParTAK4QG": jets.btagRobustParTAK4QG, "neHEF": jets.neHEF, "neEmEF": jets.neEmEF, "chMultiplicity": jets.chMultiplicity, "neMultiplicity": jets.neMultiplicity, "chEmEF": jets.chEmEF, "chHEF": jets.chHEF, "muEF": jets.muEF} if self.nano_version == 13 else {}
                ),
                **(
                    {"btagUParTAK4B": jets.btagUParTAK4B, "btagUParTAK4CvL": jets.btagUParTAK4CvL, "UParTRegPtRawCorr": jets.UParTAK4RegPtRawCorr, "UParTRegPtRawCorrNeutrino": jets.UParTAK4RegPtRawCorrNeutrino, "UParTRegPtRawRes": jets.UParTAK4RegPtRawRes, "btagUParTAK4QvG": jets.btagUParTAK4QvG, "neHEF": jets.neHEF, "neEmEF": jets.neEmEF, "chMultiplicity": jets.chMultiplicity, "neMultiplicity": jets.neMultiplicity, "chEmEF": jets.chEmEF, "chHEF": jets.chHEF, "muEF": jets.muEF} if self.nano_version >= 14 else {}
                ),

            }
        )
        jets = ak.with_name(jets, "PtEtaPhiMCandidate")

        electrons = ak.zip(
            {
                "pt": nominal_electrons.pt,
                "eta": nominal_electrons.eta,
                "phi": nominal_electrons.phi,
                "mass": nominal_electrons.mass,
                "charge": nominal_electrons.charge,
                "cutBased": nominal_electrons.cutBased,
                "mvaIso_WP90": nominal_electrons.mvaIso_WP90,
                "mvaIso_WP80": nominal_electrons.mvaIso_WP80,
                "mvaID": nominal_electrons.mvaIso,
                "pfRelIso03_all": nominal_electrons.pfRelIso03_all,
                "pfRelIso04_all": ak.zeros_like(nominal_electrons.pt),  # Iso04 does not exist in nanoAOD, hence filling in zeros
                "pfIsoId": ak.ones_like(nominal_electrons.pt) * 10,  # IsoId does not exist in nanoAOD, hence filling in 10
                "dxy": nominal_electrons.dxy,
                "dz": nominal_electrons.dz,
            }
        )
        electrons = ak.with_name(electrons, "PtEtaPhiMCandidate")

        # Special cut for base workflow to replicate iso cut for electrons also for muons
        # events['Muon'] = events.Muon[events.Muon.pfRelIso03_all < 0.2]

        muons = ak.zip(
            {
                "pt": events.Muon.pt,
                "eta": events.Muon.eta,
                "phi": events.Muon.phi,
                "mass": events.Muon.mass,
                "charge": events.Muon.charge,
                "tightId": events.Muon.tightId,
                "mediumId": events.Muon.mediumId,
                "looseId": events.Muon.looseId,
                "isGlobal": events.Muon.isGlobal,
                "mvaID": events.Muon.mvaMuID,
                "pfRelIso03_all": events.Muon.pfRelIso03_all,
                "pfRelIso04_all": events.Muon.pfRelIso04_all,
                "pfIsoId": events.Muon.pfIsoId,
                "dxy": events.Muon.dxy,
                "dz": events.Muon.dz,
            }
        )
        muons = ak.with_name(muons, "PtEtaPhiMCandidate")

        # create PuppiMET objects
        puppiMET = events.PuppiMET
        puppiMET = ak.with_name(puppiMET, "MissingET")

        # FatJet variables
        fatjets["charge"] = ak.zeros_like(fatjets.pt)
        fatjets = ak.with_name(fatjets, "PtEtaPhiMCandidate")

        # SubJet variables
        subjets = events.SubJet
        subjets["charge"] = ak.zeros_like(subjets.pt)
        subjets = ak.with_name(subjets, "PtEtaPhiMCandidate")

        # GenJetAK8 variables
        if self.data_kind == "mc":
            genjetsAK8 = events.GenJetAK8
            genjetsAK8["charge"] = ak.zeros_like(genjetsAK8.pt)
            genjetsAK8 = ak.with_name(genjetsAK8, "PtEtaPhiMCandidate")

        # lepton cleaning
        sel_electrons = electrons[
            select_electrons(self, electrons, diphotons)
        ]
        sel_muons = muons[
            select_muons(self, muons, diphotons)
        ]

        n_electrons = ak.num(sel_electrons)
        n_muons = ak.num(sel_muons)
        diphotons["n_electrons"] = n_electrons
        diphotons["n_muons"] = n_muons
        diphotons["n_electrons_after_dxy_dz_cuts"] = ak.num(
            sel_electrons[(sel_electrons.dxy < 0.2) & (sel_electrons.dz < 0.5)]
        )
        diphotons["n_muons_after_dxy_dz_cuts"] = ak.num(
            sel_muons[(sel_muons.dxy < 0.2) & (sel_muons.dz < 0.5)]
        )

        # adding selected electrons and muons of the specific variation to events to be used in SF calculations
        events["sel_muons"] = sel_muons
        events["sel_electrons"] = sel_electrons

        # jet selection and pt ordering
        # follows https://indico.cern.ch/event/1624984/contributions/6896120/
        if self.year[dataset_name][0] in ["2022preEE", "2022postEE", "2023preBPix", "2023postBPix"]:
            self.jet_pt_thresholds = [20, 50, 50]
            jet_selection_func = select_jets_eta_dependent
        elif self.year[dataset_name][0] in ["2024"]:
            self.jet_pt_thresholds = [20, 50, 20]
            jet_selection_func = select_jets_eta_dependent
        else:
            jet_selection_func = select_jets
        jets = jets[
            jet_selection_func(self, jets, diphotons, sel_muons, sel_electrons)
        ]
        jets = jets[ak.argsort(jets.pt, ascending=False)]
        jets["index"] = ak.local_index(jets.pt)
        if self.nano_version == 12:
            fatjets["jetId_corrected"] = fatjets.jetId
        else:
            fatjets["jetId_corrected"] = add_jetId(fatjets, self.nano_version, self.year[dataset_name][0], flattenUnflatten=True)  # add fat jet ID based on nano version
        # fatjet selection and pt ordering
        fatjets = fatjets[select_fatjets(self, fatjets, diphotons, sel_muons, sel_electrons)]  # For now, having the same preselection as jet. Can be changed later

        try:
            fatjets = fatjets[ak.argsort(fatjets.particleNetWithMass_HbbvsQCD, ascending=False)]
        except ValueError as e:
            logger.warning(f"Error sorting fatjets: {e}")

        # adding selected jets to events to be used in ctagging SF calculation
        events["sel_jets"] = jets
        n_jets = ak.num(jets)
        Njets2p5 = ak.num(jets[(jets.pt > 30) & (numpy.abs(jets.eta) < 2.5)])

        diphotons["n_jets"] = n_jets
        diphotons["Njets2p5"] = Njets2p5

        ## --------- Beginning of the part added for the HHTobbgg analysis -------
        # Store  N jets with their infos -> Taken from the top workflow. This part of the code was orignally written by Florain Mausolf
        jets_properties = jets.fields
        for i in range(self.num_jets_to_store):  # Number of jets to select
            for prop in jets_properties:
                key = f"jet{i + 1}_{prop}"
                # Retrieve the value using the choose_jet function
                value = choose_jet(getattr(jets, prop), i, -999.0)
                # Store the value in the diphotons dictionary
                diphotons[key] = value

        if self.data_kind == "mc":
            # add in gen jet info here if data is mc #
            #   - boolean array of matched jet: 1 if matched, 0 if not matched but recoJet exists, -999 if recoJet doesn't exist
            #   - genPartonFlav array of matched genJet: genFlav if matched, -999 if no matching genJet or if recoJet doesn't exist
            genjets = events.GenJet
            genjets["charge"] = ak.zeros_like(genjets.pt)
            genjets = ak.with_name(genjets, "PtEtaPhiMCandidate")
            for i in range(self.num_jets_to_store):  # Number of jets to select
                for key, jet_flav in [(f"jet{i + 1}_genMatched", False), (f"jet{i + 1}_genFlav", True)]:
                    # Retrieve the matching boolean using the match_jet function
                    value = match_jet(jets, genjets, i, -999.0, jet_flav=jet_flav)
                    # Store the value in the diphotons dictionary
                    diphotons[key] = value

            gen_b_mask = ((events.GenPart.pdgId == 5) | (events.GenPart.pdgId == -5))
            with self.chunk_guard(ak.sum(ak.num(events.GenPart[gen_b_mask])), diphotons):
                gen_b = ak.pad_none(events.GenPart[gen_b_mask], self.num_jets_to_store)
                motheridx = gen_b.genPartIdxMother
                mask_Hbb = (ak.any(events.GenPart[motheridx].pdgId == 25, axis=1))
                with self.chunk_guard(ak.sum(ak.num(gen_b[mask_Hbb])), diphotons):
                    # upstream's matching fails on a chunk where only some events pass, so the codec refuses it;
                    # on the chunks it writes, gen_b[mask_Hbb] keeps every event
                    self.metadata[PARTIAL_HBB] = ak.sum(mask_Hbb) * (ak.num(mask_Hbb, axis=0) - ak.sum(mask_Hbb))
                    gen_b_hbb = gen_b
                    gen_b_hbb["charge"] = ak.zeros_like(gen_b_hbb.pt)
                    gen_b_hbb = ak.with_name(gen_b_hbb, "PtEtaPhiMCandidate")
                    for i in range(self.num_jets_to_store):  # Number of jets to select
                        key = f"jet{i + 1}_genMatched_Hbb"
                        value = match_jet(jets, gen_b_hbb, i, -999.0)
                        diphotons[key] = ak.fill_none(value, -999.0)

            is_last_copy = events.GenPart.hasFlags(["isLastCopy"])
            b_mask = (abs(events.GenPart.pdgId) == 5)
            # This ensures we only keep b's whose mother is Higgs
            mom_idx = events.GenPart.genPartIdxMother
            higgs_mother = ak.any(abs(events.GenPart[mom_idx].pdgId) == 25, axis=1)

            # 2) Combine them:
            final_bs = events.GenPart[b_mask & is_last_copy & higgs_mother]
            final_bs["charge"] = ak.zeros_like(final_bs.pt)
            final_bs = ak.with_name(final_bs, "PtEtaPhiMCandidate")

            for i in range(self.num_fatjets_to_store):
                key = f"fatjet{i + 1}_genMatched_Hbb"
                value = match_fatjet_hbb(fatjets, final_bs, i, -999.0, jet_size=0.8)
                diphotons[key] = ak.fill_none(value, -999.0)

            #   - boolean array of matched fatjet
            #   - genPartonFlav array of matched genFatJet
            for i in range(self.num_fatjets_to_store):
                for key, jet_flav in [(f"fatjet{i + 1}_genMatched", False), (f"fatjet{i + 1}_genFlav", True)]:
                    value = match_jet(fatjets, genjetsAK8, i, -999.0, jet_size=0.8, jet_flav=jet_flav)
                    diphotons[key] = value

            # Build gen particle collection for bjet matching:
            #   isPrompt: excludes quarks from hadron decays (secondary vertices)
            #   isLastCopy: one entry per parton, no duplicates
            #   abs(pdgId) <= 21: quarks and gluons only, no bosons/hadrons
            gen_parts = events.GenPart[
                events.GenPart.hasFlags(["isPrompt", "isLastCopy"])
                & (abs(events.GenPart.pdgId) <= 21)
            ]
            # Walk up the mother chain to find the true mother (first ancestor with
            # a different abs(pdgId)), skipping intermediate same-particle copies.
            # Once no particle has a same-species ancestor the step is the identity.
            mom_idx = gen_parts.genPartIdxMother
            for _ in range(10):
                safe_idx = ak.where(mom_idx >= 0, mom_idx, 0)
                mom_pdgId_iter = events.GenPart[safe_idx].pdgId
                is_same_particle = (abs(mom_pdgId_iter) == abs(gen_parts.pdgId)) & (mom_idx >= 0)
                grandmom_idx = ak.where(mom_idx >= 0, events.GenPart[safe_idx].genPartIdxMother, -1)
                mom_idx = ak.where(is_same_particle, grandmom_idx, mom_idx)
            safe_mom_idx = ak.where(mom_idx >= 0, mom_idx, 0)
            gen_parts["mother_pdgId"] = ak.where(mom_idx >= 0, events.GenPart[safe_mom_idx].pdgId, 0)
            gen_parts["charge"] = ak.zeros_like(gen_parts.pt)
            gen_parts = ak.with_name(gen_parts, "PtEtaPhiMCandidate")

            # add in gen 4-momenta #
            genPart_status = (
                # events.GenPart.status == 62   # what should status be? 23? 33? 62?
                events.GenPart.hasFlags(['isPrompt', 'isLastCopy'])
            )
            gen_properties = ["pt", "eta", "phi", "mass"]

            # add in gen 4-momenta #
            #   - genTop (if exists)
            gentop_mask = (
                (events.GenPart.pdgId == 6) | (events.GenPart.pdgId == -6)
            ) & genPart_status
            with self.chunk_guard(ak.sum(ak.num(events.GenPart[gentop_mask])), diphotons):
                gentops = ak.pad_none(events.GenPart[gentop_mask], 2)
                gentops["charge"] = ak.where(
                    gentops.pdgId == 6, 2 / 3, 0
                ) + ak.where(gentops.pdgId == -6, -2 / 3, 0)
                gentops = ak.with_name(gentops, "PtEtaPhiMCandidate")

                try:
                    gentops = gentops[ak.argsort(gentops.pt, ascending=False)]
                except ValueError as e:
                    logger.warning(f"Error sorting gentops: {e}")

                for i in range(2):
                    for prop in gen_properties:
                        key = f"gentop{i + 1}_{prop}"
                        value = choose_jet(getattr(gentops, prop), i, -999.0)
                        diphotons[key] = value

            # add in gen 4-momenta #
            #   - vector bosons (if exists)
            genZ_mask = (events.GenPart.pdgId == 23) & genPart_status
            with self.chunk_guard(ak.sum(ak.num(events.GenPart[genZ_mask])), diphotons):
                genZs = ak.pad_none(events.GenPart[genZ_mask], 2)
                genZs["charge"] = ak.zeros_like(genZs.pt)
                genZs = ak.with_name(genZs, "PtEtaPhiMCandidate")

                try:
                    genZs = genZs[ak.argsort(genZs.pt, ascending=False)]
                except ValueError as e:
                    logger.warning(f"Error sorting genZs: {e}")

                for i in range(2):
                    for prop in gen_properties:
                        key = f"genZ{i + 1}_{prop}"
                        value = choose_jet(getattr(genZs, prop), i, -999.0)
                        diphotons[key] = value

            genW_mask = (
                (events.GenPart.pdgId == 24) | (events.GenPart.pdgId == -24)
            ) & genPart_status
            with self.chunk_guard(ak.sum(ak.num(events.GenPart[genW_mask])), diphotons):
                genWs = ak.pad_none(events.GenPart[genW_mask], 2)
                genWs["charge"] = ak.where(
                    genWs.pdgId == 24, 1, 0
                ) + ak.where(genWs.pdgId == -24, -1, 0)
                genWs = ak.with_name(genWs, "PtEtaPhiMCandidate")

                try:
                    genWs = genWs[ak.argsort(genWs.pt, ascending=False)]
                except ValueError as e:
                    logger.warning(f"Error sorting genWs: {e}")

                for i in range(2):
                    for prop in gen_properties:
                        key = f"genW{i + 1}_{prop}"
                        value = choose_jet(getattr(genWs, prop), i, -999.0)
                        diphotons[key] = value

            # add in gen 4-momenta #
            #   - gen Higgs (if exists)
            genHiggs_mask = (events.GenPart.pdgId == 25) & genPart_status
            with self.chunk_guard(ak.sum(ak.num(events.GenPart[genHiggs_mask])), diphotons):
                genHiggs = ak.pad_none(events.GenPart[genHiggs_mask], 2)
                mask_bb = (ak.any(genHiggs.children.pdgId == 5, axis=2)) & (ak.any(genHiggs.children.pdgId == -5, axis=2))
                mask_gg = (ak.all(genHiggs.children.pdgId == 22, axis=2))
                mask_two_part = (ak.num(genHiggs.children.pdgId, axis=2) == 2)
                genHiggs["charge"] = ak.zeros_like(genHiggs.pt)
                genHiggs = ak.with_name(genHiggs, "PtEtaPhiMCandidate")
                diHiggs_bool = (
                    ak.num(events.GenPart[genHiggs_mask], axis=1) == 2
                )
                try:
                    genHiggs = genHiggs[ak.argsort(genHiggs.pt, ascending=False)]
                except ValueError as e:
                    logger.warning(f"Error sorting genHiggs: {e}")
                genHiggsdecay = ak.zip(
                    {
                        "Higgs_toGG": mask_gg & mask_two_part,
                        "Higgs_tobb": mask_bb & mask_two_part,
                    }
                )
                for decay in ["Higgs_tobb", "Higgs_toGG"]:
                    for prop in gen_properties:
                        key = f"gen{decay}_{prop}"
                        value = choose_jet(getattr(genHiggs[genHiggsdecay[decay]], prop), 0, -999.0)
                        diphotons[key] = value

                # add in gen_mHH (if exists)
                genH1 = genHiggs[ak.local_index(genHiggs, axis=1) == 0]
                genH2 = genHiggs[ak.local_index(genHiggs, axis=1) == 1]
                genHH = genH1.add(genH2)
                gen_mHH = ak.firsts((genHH).mass)
                gen_mHH = ak.where(diHiggs_bool, gen_mHH, -999)
                diphotons["gen_mHH"] = gen_mHH

                # add in gen_pT_HH (if exists)
                gen_pT_HH = ak.firsts((genHH).pt)
                gen_pT_HH = ak.where(diHiggs_bool, gen_pT_HH, -999)
                diphotons["gen_pT_HH"] = gen_pT_HH

                # add in gen_cosThetaStar_HH (if exists)
                genH1_boosted = genH1.boost(-genHH.boostvec)
                gen_CosThetaStar_HH = ak.firsts(numpy.cos(genH1_boosted.theta))
                gen_CosThetaStar_HH = ak.where(diHiggs_bool, gen_CosThetaStar_HH, -999)
                diphotons["gen_CosThetaStar_HH"] = gen_CosThetaStar_HH

            # add the generation-level variables for EFT reweighting
            genHiggs_mask_hardProc = (events.GenPart.pdgId == 25) & (events.GenPart.genPartIdxMother == 0)
            with self.chunk_guard(ak.sum(ak.num(events.GenPart[genHiggs_mask_hardProc])), diphotons):
                genHiggs_hardProc = ak.pad_none(events.GenPart[genHiggs_mask_hardProc], 2)
                mask_bb_hardProc = (ak.any(genHiggs_hardProc.children.pdgId == 5, axis=2)) & (ak.any(genHiggs_hardProc.children.pdgId == -5, axis=2))
                mask_gg_hardProc = (ak.all(genHiggs_hardProc.children.pdgId == 22, axis=2))
                mask_two_part_hardProc = (ak.num(genHiggs_hardProc.children.pdgId, axis=2) == 2)
                genHiggs_hardProc["charge"] = ak.zeros_like(genHiggs_hardProc.pt)
                genHiggs_hardProc = ak.with_name(genHiggs_hardProc, "PtEtaPhiMCandidate")
                diHiggs_bool_hardProc = (
                    ak.num(events.GenPart[genHiggs_mask_hardProc], axis=1) == 2
                )
                try:
                    genHiggs_hardProc = genHiggs_hardProc[ak.argsort(genHiggs_hardProc.pt, ascending=False)]
                except ValueError as e:
                    logger.warning(f"Error sorting genHiggs_hardProc: {e}")
                genHiggsdecay_hardProc = ak.zip(
                    {
                        "Higgs_toGG": mask_gg_hardProc & mask_two_part_hardProc,
                        "Higgs_tobb": mask_bb_hardProc & mask_two_part_hardProc,
                    }
                )
                for decay in ["Higgs_tobb", "Higgs_toGG"]:
                    for prop in gen_properties:
                        key = f"gen{decay}_{prop}_hardProc"
                        value = choose_jet(getattr(genHiggs_hardProc[genHiggsdecay_hardProc[decay]], prop), 0, -999.0)
                        diphotons[key] = value

                # add in gen_mHH_hardProc (if exists)
                genH1_hardProc = genHiggs_hardProc[ak.local_index(genHiggs_hardProc, axis=1) == 0]
                genH2_hardProc = genHiggs_hardProc[ak.local_index(genHiggs_hardProc, axis=1) == 1]
                genHH_hardProc = genH1_hardProc.add(genH2_hardProc)
                gen_mHH_hardProc = ak.firsts((genHH_hardProc).mass)
                gen_mHH_hardProc = ak.where(diHiggs_bool_hardProc, gen_mHH_hardProc, -999)
                diphotons["gen_mHH_hardProc"] = gen_mHH_hardProc

                # add in gen_pT_HH_hardProc (if exists)
                gen_pT_HH_hardProc = ak.firsts((genHH_hardProc).pt)
                gen_pT_HH_hardProc = ak.where(diHiggs_bool_hardProc, gen_pT_HH_hardProc, -999)
                diphotons["gen_pT_HH_hardProc"] = gen_pT_HH_hardProc

                # add in gen_cosThetaStar_HH_hardProc (if exists)
                genH1_boosted_hardProc = genH1_hardProc.boost(-genHH_hardProc.boostvec)
                gen_CosThetaStar_HH_hardProc = ak.firsts(numpy.cos(genH1_boosted_hardProc.theta))
                gen_CosThetaStar_HH_hardProc = ak.where(diHiggs_bool_hardProc, gen_CosThetaStar_HH_hardProc, -999)
                diphotons["gen_CosThetaStar_HH_hardProc"] = gen_CosThetaStar_HH_hardProc

            # Add the truth information
            param_values = self.truth_info()
            for key in param_values.keys():
                diphotons[key] = param_values[key]

        # Store btagPNetB working points for all jets
        json_file = os.path.join(os.path.dirname(__file__), "../tools/WPs_btagging_HHbbgg.json")
        with open(json_file, "r") as jf:
            btagging_wps = json.load(jf)
        if self.nano_version < 14:
            btag_field, btag_name = "btagPNetB", "PNet"
        else:
            btag_field, btag_name = "btagUParTAK4B", "UParT"
        nBXXTight = ak.fill_none((ak.sum(jets[btag_field] >= btagging_wps[self.year[dataset_name][0]][btag_name + "XXTight"], axis=1)), 0)
        nBXTight = ak.fill_none((ak.sum(jets[btag_field] >= btagging_wps[self.year[dataset_name][0]][btag_name + "XTight"], axis=1)), 0)
        nBTight = ak.fill_none((ak.sum(jets[btag_field] >= btagging_wps[self.year[dataset_name][0]][btag_name + "Tight"], axis=1)), 0)
        nBMedium = ak.fill_none((ak.sum(jets[btag_field] >= btagging_wps[self.year[dataset_name][0]][btag_name + "Medium"], axis=1)), 0)
        nBLoose = ak.fill_none((ak.sum(jets[btag_field] >= btagging_wps[self.year[dataset_name][0]][btag_name + "Loose"], axis=1)), 0)

        n_fatjets = ak.num(fatjets)
        diphotons["n_fatjets"] = n_fatjets

        # Creatiion a dijet
        dijets_base = ak.combinations(
            jets, 2, fields=("first_jet", "second_jet")
        )
        self.calc_cut_flow("select_two_jets", diphotons[~ak.is_none(ak.firsts(dijets_base))], metadata)
        self.calc_cut_flow("select_two_jets_include_or_atleast_one_fatjet", diphotons[(~ak.is_none(ak.firsts(dijets_base))) | (diphotons["n_fatjets"] > 0)], metadata)

        # HHbbgg :  now turn the dijets into candidates with four momenta and such
        dijets_4mom = dijets_base["first_jet"].add(dijets_base["second_jet"])
        dijets_base["pt"] = dijets_4mom.pt
        dijets_base["eta"] = dijets_4mom.eta
        dijets_base["phi"] = dijets_4mom.phi
        dijets_base["mass"] = dijets_4mom.mass
        dijets_base["charge"] = dijets_4mom.charge
        dijets_base["btag_sum"] = (
            dijets_base["first_jet"][btag_field] + dijets_base["second_jet"][btag_field]
        )
        dijets_base["DeltaR_jj"] = DeltaR(dijets_base["first_jet"], dijets_base["second_jet"])
        try:
            dijets_base = dijets_base[ak.argsort(dijets_base.btag_sum, ascending=False)]
        except ValueError as e:
            logger.warning(f"Error sorting dijets: {e}")

        dijets_base = ak.with_name(dijets_base, "PtEtaPhiMCandidate")

        # Selection on the dijet
        dijets_base = dijets_base[(numpy.abs(dijets_base["first_jet"].eta) < 2.5) & (numpy.abs(dijets_base["second_jet"].eta) < 2.5)]
        self.calc_cut_flow("jet_eta_cut", diphotons[~ak.is_none(ak.firsts(dijets_base))], metadata)
        self.calc_cut_flow("jet_eta_cut_include_or_atleast_one_fatjet", diphotons[(~ak.is_none(ak.firsts(dijets_base))) | (diphotons["n_fatjets"] > 0)], metadata)
        dijets_base = dijets_base[dijets_base.btag_sum > 0]
        self.calc_cut_flow("dijet_b_tag_sum_cut", diphotons[~ak.is_none(ak.firsts(dijets_base))], metadata)
        self.calc_cut_flow("dijet_b_tag_sum_cut_include_or_atleast_one_fatjet", diphotons[(~ak.is_none(ak.firsts(dijets_base))) | (diphotons["n_fatjets"] > 0)], metadata)

        # adding MET to parquet, adding all variables for now
        puppiMET_properties = puppiMET.fields
        for prop in puppiMET_properties:
            key = f"puppiMET_{prop}"
            # Retrieve the value using the choose_jet function (which can be used for puppiMET as well)
            value = getattr(puppiMET, prop)
            # Store the value in the diphotons dictionary
            diphotons[key] = value
            dijets_base[key] = value
        # do mbb regression
        if "2022" in self.year[dataset_name][0]:
            model_file = os.path.join(os.path.dirname(__file__), "../tools/mjj_model_2022.onnx")
        elif any(y in self.year[dataset_name][0] for y in ["2016preVFP", "2016postVFP", "2017", "2018", "2023", "2024", "2025"]):
            model_file = os.path.join(os.path.dirname(__file__), "../tools/mjj_model_2023.onnx")

        dijets_base = calculate_mbb_regression(model_file, dijets_base)

        if any("DNNpair" in item for item in self.bbgg_analysis):
            keras_model = os.path.join(os.path.dirname(__file__), "../tools/HHbbgg_DNN_bpairing_allyears.onnx")
            dijets_base["DNNpair_Score"] = Compute_DNN_bpairing(dijets_base,diphotons,keras_model,self.nano_version)

        for AnType in self.bbgg_analysis:
            dijets = dijets_base
            if AnType not in ["Res", "Res_DNNpair", "nonRes", "nonResReg", "nonResReg_DNNpair", "nonResReg_vbfpair"]:
                raise NotImplementedError
            if "DNNpair" in AnType :
                try :
                    dijets = dijets[ak.argsort(dijets.DNNpair_Score, ascending=False)]
                except ValueError as e:
                    logger.warning(f"Error sorting dijets: {e}")
            if AnType == "nonRes":
                dijets = dijets[dijets["mass"] > 70]
                self.calc_cut_flow(f"{AnType}_dijet_lower_mass_cut", diphotons[~ak.is_none(ak.firsts(dijets))], metadata)
                self.calc_cut_flow(f"{AnType}_dijet_lower_mass_cut_include_or_atleast_one_fatjet", diphotons[(~ak.is_none(ak.firsts(dijets))) | (diphotons["n_fatjets"] > 0)], metadata)
                dijets = dijets[dijets["mass"] < 190]
                self.calc_cut_flow(f"{AnType}_dijet_upper_mass_cut", diphotons[~ak.is_none(ak.firsts(dijets))], metadata)
                self.calc_cut_flow(f"{AnType}_dijet_upper_mass_cut_include_or_atleast_one_fatjet", diphotons[(~ak.is_none(ak.firsts(dijets))) | (diphotons["n_fatjets"] > 0)], metadata)
            if "nonResReg" in AnType:
                dijets = dijets[dijets["mass_DNNreg"] > 70]
                self.calc_cut_flow(f"{AnType}_dijet_lower_mass_cut", diphotons[~ak.is_none(ak.firsts(dijets))], metadata)
                self.calc_cut_flow(f"{AnType}_dijet_lower_mass_cut_include_or_atleast_one_fatjet", diphotons[(~ak.is_none(ak.firsts(dijets))) | (diphotons["n_fatjets"] > 0)], metadata)
                dijets = dijets[dijets["mass_DNNreg"] < 190]
                self.calc_cut_flow(f"{AnType}_dijet_upper_mass_cut", diphotons[~ak.is_none(ak.firsts(dijets))], metadata)
                self.calc_cut_flow(f"{AnType}_dijet_upper_mass_cut_include_or_atleast_one_fatjet", diphotons[(~ak.is_none(ak.firsts(dijets))) | (diphotons["n_fatjets"] > 0)], metadata)
            if "DNNpair" in AnType:
                dijet_DNNpair_Score = choose_jet(dijets.DNNpair_Score, 0, -999.0)
                diphotons[f"{AnType}_dijet_DNNpair_Score"] = dijet_DNNpair_Score

            events[f"{AnType}_dijet_first_pair"] = ak.concatenate([ak.firsts(dijets["first_jet"])[:, None], ak.firsts(dijets["second_jet"])[:, None],], axis=1)
            lead_bjet_pt = choose_jet(dijets["first_jet"].pt, 0, -999.0)
            lead_bjet_eta = choose_jet(dijets["first_jet"].eta, 0, -999.0)
            lead_bjet_phi = choose_jet(dijets["first_jet"].phi, 0, -999.0)
            lead_bjet_mass = choose_jet(dijets["first_jet"].mass, 0, -999.0)
            lead_bjet_charge = choose_jet(dijets["first_jet"].charge, 0, -999.0)
            lead_bjet_btagPNetB = choose_jet(dijets["first_jet"].btagPNetB, 0, -999.0)
            lead_bjet_btagPNetCvL = choose_jet(dijets["first_jet"].btagPNetCvL, 0, -999.0)
            lead_bjet_PNetRegPtRawCorr = choose_jet(dijets["first_jet"].PNetRegPtRawCorr, 0, -999.0)
            lead_bjet_PNetRegPtRawCorrNeutrino = choose_jet(dijets["first_jet"].PNetRegPtRawCorrNeutrino, 0, -999.0)
            lead_bjet_PNetRegPtRawRes = choose_jet(dijets["first_jet"].PNetRegPtRawRes, 0, -999.0)
            if self.nano_version >= 14:
                lead_bjet_btagUParTAK4B = choose_jet(dijets["first_jet"].btagUParTAK4B, 0, -999.0)
                lead_bjet_btagUParTAK4CvL = choose_jet(dijets["first_jet"].btagUParTAK4CvL, 0, -999.0)
                lead_bjet_UParTRegPtRawCorr = choose_jet(dijets["first_jet"].UParTRegPtRawCorr, 0, -999.0)
                lead_bjet_UParTRegPtRawCorrNeutrino = choose_jet(dijets["first_jet"].UParTRegPtRawCorrNeutrino, 0, -999.0)
                lead_bjet_UParTRegPtRawRes = choose_jet(dijets["first_jet"].UParTRegPtRawRes, 0, -999.0)
            lead_bjet_jet_idx = choose_jet(dijets["first_jet"].index, 0, -999.0)
            lead_bjet_rawFactor = choose_jet(dijets["first_jet"].rawFactor, 0, -999.0)
            lead_bjet_pt_orig = choose_jet(dijets["first_jet"].pt_orig, 0, -999.0)
            lead_bjet_hFlav = choose_jet(dijets["first_jet"].hFlav, 0, -999.0)

            sublead_bjet_pt = choose_jet(dijets["second_jet"].pt, 0, -999.0)
            sublead_bjet_eta = choose_jet(dijets["second_jet"].eta, 0, -999.0)
            sublead_bjet_phi = choose_jet(dijets["second_jet"].phi, 0, -999.0)
            sublead_bjet_mass = choose_jet(dijets["second_jet"].mass, 0, -999.0)
            sublead_bjet_charge = choose_jet(dijets["second_jet"].charge, 0, -999.0)
            sublead_bjet_btagPNetB = choose_jet(dijets["second_jet"].btagPNetB, 0, -999.0)
            sublead_bjet_btagPNetCvL = choose_jet(dijets["second_jet"].btagPNetCvL, 0, -999.0)
            sublead_bjet_PNetRegPtRawCorr = choose_jet(dijets["second_jet"].PNetRegPtRawCorr, 0, -999.0)
            sublead_bjet_PNetRegPtRawCorrNeutrino = choose_jet(dijets["second_jet"].PNetRegPtRawCorrNeutrino, 0, -999.0)
            sublead_bjet_PNetRegPtRawRes = choose_jet(dijets["second_jet"].PNetRegPtRawRes, 0, -999.0)
            if self.nano_version >= 14:
                sublead_bjet_btagUParTAK4B = choose_jet(dijets["second_jet"].btagUParTAK4B, 0, -999.0)
                sublead_bjet_btagUParTAK4CvL = choose_jet(dijets["second_jet"].btagUParTAK4CvL, 0, -999.0)
                sublead_bjet_UParTRegPtRawCorr = choose_jet(dijets["second_jet"].UParTRegPtRawCorr, 0, -999.0)
                sublead_bjet_UParTRegPtRawCorrNeutrino = choose_jet(dijets["second_jet"].UParTRegPtRawCorrNeutrino, 0, -999.0)
                sublead_bjet_UParTRegPtRawRes = choose_jet(dijets["second_jet"].UParTRegPtRawRes, 0, -999.0)
            sublead_bjet_jet_idx = choose_jet(dijets["second_jet"].index, 0, -999.0)
            sublead_bjet_rawFactor = choose_jet(dijets["second_jet"].rawFactor, 0, -999.0)
            sublead_bjet_pt_orig = choose_jet(dijets["second_jet"].pt_orig, 0, -999.0)
            sublead_bjet_hFlav = choose_jet(dijets["second_jet"].hFlav, 0, -999.0)

            MET_2D = ak.zip(
                {
                    "pt": puppiMET.pt,
                    "phi": puppiMET.phi,
                },
                depth_limit=1,
                with_name="Momentum2D",
            )
            lead_bjet_2D = ak.zip(
                {
                    "pt": lead_bjet_pt_orig,
                    "phi": lead_bjet_phi,
                },
                depth_limit=1,
                with_name="Momentum2D",
            )
            sublead_bjet_2D = ak.zip(
                {
                    "pt": sublead_bjet_pt_orig,
                    "phi": sublead_bjet_phi,
                },
                depth_limit=1,
                with_name="Momentum2D",
            )
            lead_bjet_2D_PNet = ak.zip(
                {
                    "pt": lead_bjet_pt,
                    "phi": lead_bjet_phi,
                },
                depth_limit=1,
                with_name="Momentum2D",
            )
            sublead_bjet_2D_PNet = ak.zip(
                {
                    "pt": sublead_bjet_pt,
                    "phi": sublead_bjet_phi,
                },
                depth_limit=1,
                with_name="Momentum2D",
            )
            # rough type-1 PNet MET
            # derived from removing lead/sublead Puppi bjets
            # and including their PNet-corrected variants
            MET_2D_PNet = (
                MET_2D.add(lead_bjet_2D.add(sublead_bjet_2D))
                - lead_bjet_2D_PNet.add(sublead_bjet_2D_PNet)
            )

            dijet_pt = choose_jet(dijets.pt, 0, -999.0)
            dijet_eta = choose_jet(dijets.eta, 0, -999.0)
            dijet_phi = choose_jet(dijets.phi, 0, -999.0)
            dijet_mass = choose_jet(dijets.mass, 0, -999.0)
            dijet_mass_DNNreg = choose_jet(dijets.mass_DNNreg, 0, -999.0)
            dijet_charge = choose_jet(dijets.charge, 0, -999.0)

            # Add the bjet matching
            #   - boolean array of matched bjet
            #   - genPartonFlav array of matched genbJet
            #   - pdgId and mother pdgId of closest prompt quark/gluon gen particle
            if self.data_kind == "mc":
                for bjet_type, bjet_4mom in {
                    "lead": ak.firsts(dijets["first_jet"]),
                    "sublead": ak.firsts(dijets["second_jet"])
                }.items():
                    for key, jet_flav in [(f"{bjet_type}_bjet_genMatched", False), (f"{bjet_type}_bjet_genFlav", True)]:
                        value = match_jet(bjet_4mom, genjets, None, -999.0, jet_flav=jet_flav)
                        diphotons[f"{AnType}_{key}"] = value
                    matched_pdgId, matched_mother_pdgId = match_jet_to_genpart(
                        bjet_4mom, gen_parts, -999.0, jet_size=0.4
                    )
                    diphotons[f"{AnType}_{bjet_type}_bjet_genPdgId"] = matched_pdgId
                    diphotons[f"{AnType}_{bjet_type}_bjet_genMotherPdgId"] = matched_mother_pdgId

            # Get the HHbbgg object
            HHbbgg = get_HHbbgg(self, diphotons, dijets)

            # Add the genHiggs matching
            if self.data_kind == "mc":
                Higgs = ak.zip(
                    {
                        "Higgs_toGG": HHbbgg["obj_diphoton"],
                        "Higgs_tobb": HHbbgg["obj_dijet"],
                    }
                )
                with self.chunk_guard(ak.sum(ak.num(events.GenPart[genHiggs_mask])), diphotons):
                    for prop in ["Higgs_toGG", "Higgs_tobb"]:
                        key = f"{prop}_genMatched"
                        value = match_jet(Higgs[prop], genHiggs, None, -999.0)
                        diphotons[f"{AnType}_{key}"] = value

            # Write the variables in diphotons
            diphotons[f"{AnType}_HHbbggCandidate_pt"] = ak.fill_none(HHbbgg.obj_HHbbgg.pt, -999.0)
            diphotons[f"{AnType}_HHbbggCandidate_eta"] = ak.fill_none(HHbbgg.obj_HHbbgg.eta, -999.0)
            diphotons[f"{AnType}_HHbbggCandidate_phi"] = ak.fill_none(HHbbgg.obj_HHbbgg.phi, -999.0)
            diphotons[f"{AnType}_HHbbggCandidate_mass"] = ak.fill_none(HHbbgg.obj_HHbbgg.mass, -999.0)

            diphotons[f"{AnType}_M_X"] = ak.fill_none(HHbbgg.obj_HHbbgg.mass - HHbbgg.obj_diphoton.mass - HHbbgg.obj_dijet.mass + (2 * 125), -999.0)

            diphotons[f"{AnType}_lead_bjet_pt"] = lead_bjet_pt
            diphotons[f"{AnType}_lead_bjet_eta"] = lead_bjet_eta
            diphotons[f"{AnType}_lead_bjet_phi"] = lead_bjet_phi
            diphotons[f"{AnType}_lead_bjet_mass"] = lead_bjet_mass
            diphotons[f"{AnType}_lead_bjet_charge"] = lead_bjet_charge
            diphotons[f"{AnType}_lead_bjet_btagPNetB"] = lead_bjet_btagPNetB
            diphotons[f"{AnType}_lead_bjet_btagPNetCvL"] = lead_bjet_btagPNetCvL
            diphotons[f"{AnType}_lead_bjet_PNetRegPtRawCorr"] = lead_bjet_PNetRegPtRawCorr
            diphotons[f"{AnType}_lead_bjet_PNetRegPtRawCorrNeutrino"] = lead_bjet_PNetRegPtRawCorrNeutrino
            diphotons[f"{AnType}_lead_bjet_PNetRegPtRawRes"] = lead_bjet_PNetRegPtRawRes
            if self.nano_version >= 14:
                diphotons[f"{AnType}_lead_bjet_btagUParTAK4B"] = lead_bjet_btagUParTAK4B
                diphotons[f"{AnType}_lead_bjet_btagUParTAK4CvL"] = lead_bjet_btagUParTAK4CvL
                diphotons[f"{AnType}_lead_bjet_UParTRegPtRawCorr"] = lead_bjet_UParTRegPtRawCorr
                diphotons[f"{AnType}_lead_bjet_UParTRegPtRawCorrNeutrino"] = lead_bjet_UParTRegPtRawCorrNeutrino
                diphotons[f"{AnType}_lead_bjet_UParTRegPtRawRes"] = lead_bjet_UParTRegPtRawRes
            diphotons[f"{AnType}_lead_bjet_jet_idx"] = lead_bjet_jet_idx
            diphotons[f"{AnType}_lead_bjet_rawFactor"] = lead_bjet_rawFactor
            diphotons[f"{AnType}_lead_bjet_pt_orig"] = lead_bjet_pt_orig
            diphotons[f"{AnType}_lead_bjet_hFlav"] = lead_bjet_hFlav

            diphotons[f"{AnType}_sublead_bjet_pt"] = sublead_bjet_pt
            diphotons[f"{AnType}_sublead_bjet_eta"] = sublead_bjet_eta
            diphotons[f"{AnType}_sublead_bjet_phi"] = sublead_bjet_phi
            diphotons[f"{AnType}_sublead_bjet_mass"] = sublead_bjet_mass
            diphotons[f"{AnType}_sublead_bjet_charge"] = sublead_bjet_charge
            diphotons[f"{AnType}_sublead_bjet_btagPNetB"] = sublead_bjet_btagPNetB
            diphotons[f"{AnType}_sublead_bjet_btagPNetCvL"] = sublead_bjet_btagPNetCvL
            diphotons[f"{AnType}_sublead_bjet_PNetRegPtRawCorr"] = sublead_bjet_PNetRegPtRawCorr
            diphotons[f"{AnType}_sublead_bjet_PNetRegPtRawCorrNeutrino"] = sublead_bjet_PNetRegPtRawCorrNeutrino
            diphotons[f"{AnType}_sublead_bjet_PNetRegPtRawRes"] = sublead_bjet_PNetRegPtRawRes
            if self.nano_version >= 14:
                diphotons[f"{AnType}_sublead_bjet_btagUParTAK4B"] = sublead_bjet_btagUParTAK4B
                diphotons[f"{AnType}_sublead_bjet_btagUParTAK4CvL"] = sublead_bjet_btagUParTAK4CvL
                diphotons[f"{AnType}_sublead_bjet_UParTRegPtRawCorr"] = sublead_bjet_UParTRegPtRawCorr
                diphotons[f"{AnType}_sublead_bjet_UParTRegPtRawCorrNeutrino"] = sublead_bjet_UParTRegPtRawCorrNeutrino
                diphotons[f"{AnType}_sublead_bjet_UParTRegPtRawRes"] = sublead_bjet_UParTRegPtRawRes
            diphotons[f"{AnType}_sublead_bjet_jet_idx"] = sublead_bjet_jet_idx
            diphotons[f"{AnType}_sublead_bjet_rawFactor"] = sublead_bjet_rawFactor
            diphotons[f"{AnType}_sublead_bjet_pt_orig"] = sublead_bjet_pt_orig
            diphotons[f"{AnType}_sublead_bjet_hFlav"] = sublead_bjet_hFlav

            diphotons[f"{AnType}_MET_ptPNetCorr"] = ak.where(lead_bjet_2D.pt != -999.0, MET_2D_PNet.pt, -999.0)
            diphotons[f"{AnType}_MET_phiPNetCorr"] = ak.where(lead_bjet_2D.pt != -999.0, MET_2D_PNet.phi, -999.0)

            diphotons[f"{AnType}_dijet_pt"] = dijet_pt
            diphotons[f"{AnType}_dijet_eta"] = dijet_eta
            diphotons[f"{AnType}_dijet_phi"] = dijet_phi
            diphotons[f"{AnType}_dijet_mass"] = dijet_mass
            diphotons[f"{AnType}_dijet_mass_DNNreg"] = dijet_mass_DNNreg
            diphotons[f"{AnType}_dijet_charge"] = dijet_charge

            diphotons[f"{AnType}_pholead_PtOverM"] = ak.fill_none(HHbbgg.pho_lead.pt / HHbbgg.obj_diphoton.mass, -999.0)
            diphotons[f"{AnType}_phosublead_PtOverM"] = ak.fill_none(HHbbgg.pho_sublead.pt / HHbbgg.obj_diphoton.mass, -999.0)

            diphotons[f"{AnType}_FirstJet_PtOverM"] = ak.fill_none(diphotons[f"{AnType}_lead_bjet_pt"] / diphotons[f"{AnType}_dijet_mass"], -999.0)
            diphotons[f"{AnType}_SecondJet_PtOverM"] = ak.fill_none(diphotons[f"{AnType}_sublead_bjet_pt"] / diphotons[f"{AnType}_dijet_mass"], -999.0)

            diphotons[f"{AnType}_DeltaR_j1g1"] = ak.fill_none(DeltaR(HHbbgg.first_jet, HHbbgg.pho_lead), -999.0)
            diphotons[f"{AnType}_DeltaR_j2g1"] = ak.fill_none(DeltaR(HHbbgg.second_jet, HHbbgg.pho_lead), -999.0)
            diphotons[f"{AnType}_DeltaR_j1g2"] = ak.fill_none(DeltaR(HHbbgg.first_jet, HHbbgg.pho_sublead), -999.0)
            diphotons[f"{AnType}_DeltaR_j2g2"] = ak.fill_none(DeltaR(HHbbgg.second_jet, HHbbgg.pho_sublead), -999.0)

            DeltaR_comb = min_of([diphotons[f"{AnType}_DeltaR_j1g1"], diphotons[f"{AnType}_DeltaR_j2g1"], diphotons[f"{AnType}_DeltaR_j1g2"], diphotons[f"{AnType}_DeltaR_j2g2"]])

            diphotons[f"{AnType}_DeltaR_jg_min"] = DeltaR_comb

            # ttH Killer vars #
            b_dijets = ak.firsts(dijets)
            chi_t0 = getChi_t0(
                b_dijets,
                dijets_base,
                n_jets,
                -999.0,
            )
            chi_t1 = getChi_t1(
                b_dijets,
                dijets_base,
                n_jets,
                -999.0,
            )
            diphotons[f"{AnType}_chi_t0"] = ak.fill_none(chi_t0,-999.0)
            diphotons[f"{AnType}_chi_t1"] = ak.fill_none(chi_t1,-999.0)
            diphotons[f"{AnType}_DeltaPhi_j1MET"] = ak.fill_none(DeltaPhi(HHbbgg.first_jet, puppiMET), -999.0)
            diphotons[f"{AnType}_DeltaPhi_j2MET"] = ak.fill_none(DeltaPhi(HHbbgg.second_jet, puppiMET), -999.0)
            diphotons[f"{AnType}_CosThetaStar_CS"] = ak.fill_none(getCosThetaStar_CS(HHbbgg, 6800), -999.0)
            diphotons[f"{AnType}_CosThetaStar_gg"] = ak.fill_none(getCosThetaStar_gg(HHbbgg), -999.0)
            diphotons[f"{AnType}_CosThetaStar_jj"] = ak.fill_none(getCosThetaStar_jj(HHbbgg), -999.0)

            if AnType in ["nonRes", "nonResReg", "nonResReg_DNNpair", "nonResReg_vbfpair"]:
                # Add VBF jets information
                jets["dr_VBFj_b1"] = ak.fill_none(jets.delta_r(HHbbgg.first_jet), -999.0)
                jets["dr_VBFj_b2"] = ak.fill_none(jets.delta_r(HHbbgg.second_jet), -999.0)
                jets["dr_VBFj_g1"] = ak.fill_none(jets.delta_r(HHbbgg.pho_lead), -999.0)
                jets["dr_VBFj_g2"] = ak.fill_none(jets.delta_r(HHbbgg.pho_sublead), -999.0)

                # VBF jet selection
                vbf_jets = jets[(jets.pt > 30) & (jets.dr_VBFj_b1 > 0.4) & (jets.dr_VBFj_b2 > 0.4)]
                vbf_dijets = ak.combinations(
                    vbf_jets, 2, fields=("first_jet", "second_jet")
                )
                vbf_pair = vbf_dijets["first_jet"].add(vbf_dijets["second_jet"])
                vbf_dijets["mass"] = vbf_pair.mass
                vbf_dijets["pt"] = vbf_pair.pt
                vbf_dijets["eta"] = vbf_pair.eta
                vbf_dijets["phi"] = vbf_pair.phi
                vbf_dijets["charge"] = vbf_pair.charge
                vbf_dijets = ak.with_name(vbf_dijets, "PtEtaPhiMCandidate")

                vbf_dijets = vbf_dijets[vbf_dijets.first_jet.pt > 40.]
                vbf_dijets = vbf_dijets[ak.argsort(vbf_dijets.mass, ascending=False)]

                if "vbfpair" in AnType :
                    if any(y in self.year[dataset_name][0] for y in ["2016", "2017", "2018"]):
                        VBFpair_model = os.path.join(os.path.dirname(__file__), "../tools/HHbbgg_vbfpairing_Run2.onnx")
                    elif any(y in self.year[dataset_name][0] for y in ["2022", "2023", "2024", "2025"]):
                        VBFpair_model = os.path.join(os.path.dirname(__file__), "../tools/HHbbgg_vbfpairing_Run3.onnx")

                    vbf_dijets = apply_VBFHH_pairing(VBFpair_model, vbf_dijets, diphotons)
                    try:
                        vbf_dijets = vbf_dijets[vbf_dijets["vbfpair_Class"] == 1]
                    except ValueError as e:
                        logger.warning(f"Error sorting dijets: {e}")

                vbf_dijets = ak.firsts(vbf_dijets)

                # Store VBF jets properties
                vbf_jets_properties = ["pt", "eta", "phi", "mass", "charge", "btagPNetB", "PNetRegPtRawCorr", "PNetRegPtRawCorrNeutrino", "PNetRegPtRawRes", "btagPNetQvG", "btagDeepFlav_QG", "rawFactor", "pt_orig", "index"]
                for i in ["first_jet", "second_jet"]:
                    for prop in vbf_jets_properties:
                        key = f"{AnType}_VBF_{i}_{prop}"
                        value = ak.fill_none(getattr(vbf_dijets[i], prop), -999)
                        # Store the value in the diphotons dictionary
                        diphotons[key] = value
                diphotons[f"{AnType}_VBF_first_jet_PtOverM"] = ak.fill_none(vbf_dijets.first_jet.pt / vbf_dijets.mass, -999)
                diphotons[f"{AnType}_VBF_second_jet_PtOverM"] = ak.fill_none(vbf_dijets.second_jet.pt / vbf_dijets.mass, -999)

                for prop in vbf_jets_properties[:5]:
                    key = f"{AnType}_VBF_dijet_{prop}"
                    value = ak.fill_none(getattr(vbf_dijets, prop), -999)
                    diphotons[key] = value

                if "vbfpair" in AnType :
                    diphotons[f"{AnType}_VBF_dijet_vbfpair_Class"] = ak.fill_none(vbf_dijets.vbfpair_Class, -999)
                    diphotons[f"{AnType}_VBF_dijet_vbfpair_Score_bb"] = ak.fill_none(vbf_dijets.vbfpair_Score_bb, -999.0)
                    diphotons[f"{AnType}_VBF_dijet_vbfpair_Score_jj"] = ak.fill_none(vbf_dijets.vbfpair_Score_jj, -999.0)

                diphotons[f"{AnType}_VBF_jet_eta_prod"] = ak.fill_none(vbf_dijets.first_jet.eta * vbf_dijets.second_jet.eta, -999)
                diphotons[f"{AnType}_VBF_jet_eta_diff"] = ak.fill_none(vbf_dijets.first_jet.eta - vbf_dijets.second_jet.eta, -999)
                diphotons[f"{AnType}_VBF_jet_eta_sum"] = ak.fill_none(vbf_dijets.first_jet.eta + vbf_dijets.second_jet.eta, -999)

                diphotons[f"{AnType}_VBF_DeltaR_j1b1"] = ak.fill_none(vbf_dijets.first_jet.dr_VBFj_b1, -999)
                diphotons[f"{AnType}_VBF_DeltaR_j1b2"] = ak.fill_none(vbf_dijets.first_jet.dr_VBFj_b2, -999)
                diphotons[f"{AnType}_VBF_DeltaR_j2b1"] = ak.fill_none(vbf_dijets.second_jet.dr_VBFj_b1, -999)
                diphotons[f"{AnType}_VBF_DeltaR_j2b2"] = ak.fill_none(vbf_dijets.second_jet.dr_VBFj_b2, -999)

                diphotons[f"{AnType}_VBF_DeltaR_j1g1"] = ak.fill_none(vbf_dijets.first_jet.dr_VBFj_g1, -999)
                diphotons[f"{AnType}_VBF_DeltaR_j1g2"] = ak.fill_none(vbf_dijets.first_jet.dr_VBFj_g2, -999)
                diphotons[f"{AnType}_VBF_DeltaR_j2g1"] = ak.fill_none(vbf_dijets.second_jet.dr_VBFj_g1, -999)
                diphotons[f"{AnType}_VBF_DeltaR_j2g2"] = ak.fill_none(vbf_dijets.second_jet.dr_VBFj_g2, -999)

                DeltaR_jb = min_of([diphotons[f"{AnType}_VBF_DeltaR_j1b1"], diphotons[f"{AnType}_VBF_DeltaR_j2b1"], diphotons[f"{AnType}_VBF_DeltaR_j1b2"], diphotons[f"{AnType}_VBF_DeltaR_j2b2"]])
                DeltaR_jg = min_of([diphotons[f"{AnType}_VBF_DeltaR_j1g1"], diphotons[f"{AnType}_VBF_DeltaR_j2g1"], diphotons[f"{AnType}_VBF_DeltaR_j1g2"], diphotons[f"{AnType}_VBF_DeltaR_j2g2"]])

                diphotons[f"{AnType}_VBF_DeltaR_jb_min"] = DeltaR_jb
                diphotons[f"{AnType}_VBF_DeltaR_jg_min"] = DeltaR_jg

                diphotons[f"{AnType}_VBF_Cgg"] = ak.where(~ak.is_none(vbf_dijets), Cxx(HHbbgg.obj_diphoton.eta, diphotons[f"{AnType}_VBF_jet_eta_diff"], diphotons[f"{AnType}_VBF_jet_eta_sum"]), -999)
                diphotons[f"{AnType}_VBF_Cbb"] = ak.where(~ak.is_none(vbf_dijets), Cxx(HHbbgg.obj_dijet.eta, diphotons[f"{AnType}_VBF_jet_eta_diff"], diphotons[f"{AnType}_VBF_jet_eta_sum"]), -999)

            # add flags for the presence of btagged jets for the different analyses
            diphotons[f"{AnType}_has_two_btagged_jets"] = (diphotons[f"{AnType}_sublead_bjet_pt"] > -998)
            diphotons[f"{AnType}_has_atleast_one_fatjet"] = (diphotons["n_fatjets"] > 0)
            diphotons[f"is_{AnType}"] = (diphotons[f"{AnType}_has_two_btagged_jets"]
                                         | diphotons[f"{AnType}_has_atleast_one_fatjet"])

            self.calc_cut_flow(f"{AnType}_two_btagged_jets", diphotons[diphotons[f"{AnType}_has_two_btagged_jets"]], metadata)
            self.calc_cut_flow(f"{AnType}_two_btagged_jets_or_atleast_one_fatjet", diphotons[diphotons[f"is_{AnType}"]], metadata)

        diphotons = diphotons[(diphotons["is_Res"] | diphotons["is_nonRes"])]

        diphotons["nBXXTight"] = nBXXTight
        diphotons["nBXTight"] = nBXTight
        diphotons["nBTight"] = nBTight
        diphotons["nBMedium"] = nBMedium
        diphotons["nBLoose"] = nBLoose
        # Addition of lepton info-> Taken from the top workflow. This part of the code was orignally written by Florain Mausolf
        # Adding a 'generation' field to electrons and muons
        sel_electrons['generation'] = ak.ones_like(sel_electrons.pt)
        sel_muons['generation'] = 2 * ak.ones_like(sel_muons.pt)

        # Combine electrons and muons into a single leptons collection
        leptons = ak.concatenate([sel_electrons, sel_muons], axis=1)
        leptons = ak.with_name(leptons, "PtEtaPhiMCandidate")

        # Sort leptons by pt in descending order
        try:
            leptons = leptons[ak.argsort(leptons.pt, ascending=False)]
        except ValueError as e:
            logger.warning(f"Error sorting leptons: {e}")

        n_leptons = ak.num(leptons)
        diphotons["n_leptons"] = n_leptons

        # Annotate diphotons with selected leptons properties
        lepton_properties = leptons.fields
        for i in range(self.num_leptons_to_store):  # Number of leptons to select
            for prop in lepton_properties:
                key = f"lepton{i + 1}_{prop}"
                # Retrieve the value using the choose_jet function (which can be used for leptons as well)
                value = choose_jet(getattr(leptons, prop), i, -999.0)
                # Store the value in the diphotons dictionary
                diphotons[key] = value

        # ttH Killer vars cont.
        for jet in range(self.num_jets_to_store):
            for lep in range(self.num_leptons_to_store):
                diphotons[f"DeltaR_j{jet + 1}l{lep + 1}"] = ak.fill_none(DeltaR(ak.firsts(jets[ak.local_index(jets) == jet]), ak.firsts(leptons[ak.local_index(leptons) == lep])), -999.0)
        diphotons["DeltaR_b1l1"] = ak.fill_none(DeltaR(HHbbgg.first_jet, ak.firsts(leptons[ak.local_index(leptons) == 0])), -999.0)
        diphotons["DeltaR_b2l1"] = ak.fill_none(DeltaR(HHbbgg.second_jet, ak.firsts(leptons[ak.local_index(leptons) == 0])), -999.0)
        diphotons["DeltaR_b1l2"] = ak.fill_none(DeltaR(HHbbgg.first_jet, ak.firsts(leptons[ak.local_index(leptons) == 1])), -999.0)
        diphotons["DeltaR_b2l2"] = ak.fill_none(DeltaR(HHbbgg.second_jet, ak.firsts(leptons[ak.local_index(leptons) == 1])), -999.0)

        if self.data_kind == 'mc':
            # add in gen lepton info #
            #   - boolean array of matched to electron: same as jet matching
            #   - boolean array of matched to muon: same as jet matching
            genLeptons = events.GenDressedLepton[
                (events.GenDressedLepton.pdgId == 11)  # electron
                | (events.GenDressedLepton.pdgId == -11)  # electron
                | (events.GenDressedLepton.pdgId == 13)  # muon
                | (events.GenDressedLepton.pdgId == -13)  # muon
            ]
            genLeptons["charge"] = ak.where(genLeptons.pdgId > 0, -1, 0) + ak.where(genLeptons.pdgId < 0, 1, 0)
            genLeptons = ak.with_name(genLeptons, "PtEtaPhiMCandidate")
            genLeptons = genLeptons[ak.argsort(genLeptons.pt, ascending=False)]
            genLepton_abs_pdgId = ak.where(genLeptons.pdgId > 0, genLeptons.pdgId, -genLeptons.pdgId)

            for i in range(self.num_leptons_to_store):  # Number of leptons to select
                key = f"lepton{i + 1}_genMatched"
                # Retrieve the value using the choose_jet function (which can be used for leptons as well)
                value = match_jet(
                    leptons,
                    genLeptons[
                        (
                            genLepton_abs_pdgId == ak.where(
                                ak.firsts(leptons[ak.local_index(leptons) == i])["generation"] == 1, 11, 13
                            )
                        )
                    ],
                    i, -999.0
                )
                # Store the value in the diphotons dictionary
                diphotons[key] = value

        # addition of fatjets and matching subjets, genjet

        fatjet_properties = fatjets.fields
        subjet_properties = subjets.fields
        if self.data_kind == "mc":
            genjetAK8_properties = genjetsAK8.fields
        # Fatjet variables that aren't needed, so they aren't saved to parquet.
        fatjet_drop_vars = {
            "subjet1": {
                "n2b1",
                "n3b1",
                "tau1",
                "tau2",
                "tau3",
                "tau4",
                "hadronFlavour",
                "nBHadrons",
                "nCHadrons",
                "charge",
            },
            "subjet2": {
                "n2b1",
                "n3b1",
                "tau1",
                "tau2",
                "tau3",
                "tau4",
                "hadronFlavour",
                "nBHadrons",
                "nCHadrons",
                "charge",
            },
            "genjetAK8": {"charge"},
            "particleNet_XteVsQCD": None,
            "particleNet_XtmVsQCD": None,
            "particleNet_XttVsQCD": None,
            "particleNetWithMass_H4qvsQCD": None,
            "particleNetWithMass_HccvsQCD": None,
            "particleNetWithMass_TvsQCD": None,
            "particleNetWithMass_WvsQCD": None,
            "particleNetWithMass_ZvsQCD": None,
            "electronIdx3SJ": None,
            "muonIdx3SJ": None,
            "lsf3": None,
            "charge": None,
        }

        for i in range(self.num_fatjets_to_store):  # Number of fatjets to select
            for prop in fatjet_properties:
                if prop[-1] == "G":  # Few of the Idx variables are repeated with name ending with G (eg: 'subJetIdx1G'). Have to figure out why is this the case
                    continue
                if prop in fatjet_drop_vars.keys():
                    continue
                key = f"fatjet{i + 1}_{prop}"
                # Retrieve the value using the choose_jet function (which can be used for fatjets as well)
                value = choose_jet(fatjets[prop], i, -999.0)

                if prop == "genJetAK8Idx":  # add info of matched GenJetAK8
                    for prop_genJetAK8 in genjetAK8_properties:
                        if prop_genJetAK8 in fatjet_drop_vars["genjetAK8"]:
                            continue
                        key_genJetAK8 = f"fatjet{i + 1}_genjetAK8_{prop_genJetAK8}"
                        # Retrieve the value using the choose_jet function (which can also be used here)
                        value_genJetAK8 = choose_jet(genjetsAK8[prop_genJetAK8], value, -999.0)
                        # Store the value in the diphotons dictionary
                        diphotons[key_genJetAK8] = value_genJetAK8
                    continue  # not saving the index values

                if prop in ["subJetIdx1", "subJetIdx2"]:  # add info of matched SubJets
                    subjet_name = prop.replace("Idx", "").lower()
                    for prop_subjet in subjet_properties:
                        if prop_subjet in fatjet_drop_vars[subjet_name]:
                            continue
                        key_subjet = f"fatjet{i + 1}_{subjet_name}_{prop_subjet}"
                        # Retrieve the value using the choose_jet function (which can also be used here)
                        value_subjet = choose_jet(subjets[prop_subjet], value, -999.0)
                        # Store the value in the diphotons dictionary
                        diphotons[key_subjet] = value_subjet
                    continue  # not saving the index values

                # Store the value in the diphotons dictionary
                diphotons[key] = value

        ## ----------  End of the HHTobbgg part ----------

        # run taggers on the events list with added diphotons
        # the shape here is ensured to be broadcastable
        for tagger in self.taggers:
            (
                diphotons["_".join([tagger.name, str(tagger.priority)])],
                tagger_extra,
            ) = tagger(
                events, diphotons
            )  # creates new column in diphotons - tagger priority, or 0, also return list of histrograms here?
            if tagger_extra:
                raise NotImplementedError("tagger outputs are not plan outputs yet (phase P3)")

        # if there are taggers to run, arbitrate by them first
        # Deal with order of tagger priorities
        # Turn from diphoton jagged array to whether or not an event was selected
        if len(self.taggers):
            counts = ak.num(diphotons.pt, axis=1)
            flat_tags = numpy.stack(
                (
                    ak.flatten(
                        diphotons[
                            "_".join([tagger.name, str(tagger.priority)])
                        ]
                    )
                    for tagger in self.taggers
                ),
                axis=1,
            )
            tags = ak.from_regular(
                ak.unflatten(flat_tags, counts), axis=2
            )
            winner = ak.min(tags[tags != 0], axis=2)
            diphotons["best_tag"] = winner

            # lowest priority is most important (ascending sort)
            # leave in order of diphoton pT in case of ties (stable sort)
            sorted_gg = ak.argsort(diphotons.best_tag, stable=True)
            diphotons = diphotons[sorted_gg]

        diphotons = ak.firsts(diphotons)
        original_diphotons = copy.copy(diphotons)
        # annotate diphotons with event information
        diphotons["event"] = events.event
        diphotons["lumi"] = events.luminosityBlock
        diphotons["run"] = events.run
        # nPV just for validation of pileup reweighting
        diphotons["nPV"] = events.PV.npvs
        diphotons["fixedGridRhoAll"] = events.Rho.fixedGridRhoAll
        # annotate diphotons with dZ information (difference between z position of GenVtx and PV) as required by flashggfinalfits
        if self.data_kind == "mc":
            diphotons["genWeight"] = events.genWeight
            diphotons["dZ"] = events.GenVtx.z - events.PV.z
            # Necessary for differential xsec measurements in final fits ("truth" variables)
            diphotons["HTXS_Higgs_pt"] = events.HTXS.Higgs_pt
            diphotons["HTXS_Higgs_y"] = events.HTXS.Higgs_y
            diphotons["HTXS_njets30"] = events.HTXS.njets30  # Need to clarify if this variable is suitable, does it fulfill abs(eta_j) < 2.5? Probably not
            # Preparation for HTXS measurements later, start with stage 0 to disentangle VH into WH and ZH for final fits
            diphotons["HTXS_stage_0"] = events.HTXS.stage_0
        # Fill zeros for data because there is no GenVtx for data, obviously
        else:
            diphotons["dZ"] = ak.zeros_like(events.PV.z)

        # drop events without a preselected diphoton candidate
        # drop events without a tag, if there are tags
        if len(self.taggers):
            selection_mask = ~(
                ak.is_none(diphotons)
                | ak.is_none(diphotons.best_tag)
            )
            diphotons = diphotons[selection_mask]
        else:
            selection_mask = ~ak.is_none(diphotons)
            diphotons = diphotons[selection_mask]

        weights, weight_columns = None, {}
        if self.data_kind == "mc":
            # adding muons and electrons because I don't want to introduce a naming obligation like e.g. "sel_muons" in the syst functions
            weights, weight_columns = self.event_weights(
                events[selection_mask],
                original_diphotons[selection_mask],
                muons=events["sel_muons"][selection_mask],
                electrons=events["sel_electrons"][selection_mask],
                jets=events["nonResReg_vbfpair_dijet_first_pair"][selection_mask],
                bTagEffFileName="HHbbgg",
                btagEffDatasetName="GluGlutoHH_kl-1p00_kt-1p00_c2-0p00",
            )
            if "2024" not in self.year[dataset_name][0]:
                diphotons["bTagWeight"] = weights.partial_weight(include=["bTagSF"])

            diphotons["weight"] = weights.weight()
            diphotons["weight_central"] = weights.weight() / events["genWeight"][selection_mask]

            # Store weights for different width effects
            json_file = os.path.join(os.path.dirname(__file__), "../tools/Weights_interference_HHbbgg.json")
            with open(json_file, "r") as jf:
                weights_interference = json.load(jf)
            if "RelWidth" in dataset_name:
                interference = weights_interference[str(dataset_name.split('_')[-2] + '_' + dataset_name.split('_')[-1])]
                # the JSON value's own dtype (int64 for integer widths), as upstream's python list stored it
                diphotons["weight_interference"] = ak.full_like(diphotons["weight_central"], interference, dtype=numpy.result_type(interference))
            else:
                diphotons["weight_interference"] = ak.full_like(diphotons["weight_central"], 0)

        # Add weight variables (=1) for data for consistent datasets
        else:
            diphotons["weight_central"] = ak.ones_like(
                diphotons["event"]
            )
            diphotons["weight"] = ak.ones_like(diphotons["event"])

        # Compute and store the different variations of sigma_m_over_m
        diphotons = compute_sigma_m(diphotons, processor='base', flow_corrections=self.doFlow_corrections, smear=self.Smear_sigma_m, IsData=(self.data_kind == "data"))

        # Decorrelating the mass resolution - Still need to supress the decorrelator noises
        if self.doDeco:

            # Decorrelate nominal sigma_m_over_m
            diphotons["sigma_m_over_m_nominal_decorr"] = decorrelate_mass_resolution(diphotons, type="nominal", year=self.year[dataset_name][0])

            # decorrelate smeared nominal sigma_m_overm_m
            if (self.Smear_sigma_m):
                diphotons["sigma_m_over_m_smeared_decorr"] = decorrelate_mass_resolution(diphotons, type="smeared", year=self.year[dataset_name][0])

            # decorrelate flow corrected sigma_m_over_m
            if (self.doFlow_corrections):
                diphotons["sigma_m_over_m_corr_decorr"] = decorrelate_mass_resolution(diphotons, type="corr", year=self.year[dataset_name][0])

            # decorrelate flow corrected smeared sigma_m_over_m
            if (self.doFlow_corrections and self.Smear_sigma_m):
                diphotons["sigma_m_over_m_corr_smeared_decorr"] = decorrelate_mass_resolution(diphotons, type="corr_smeared", year=self.year[dataset_name][0], IsSAS_ET_Dependent=True)

            # Instead of the nominal sigma_m_over_m, we will use the smeared version of it -> (https://indico.cern.ch/event/1319585/#169-update-on-the-run-3-mass-r)
            # else:
            #    warnings.warn("Smeamering need to be applied in order to decorrelate the (Smeared) mass resolution. -- Exiting!")
            #    sys.exit(0)

        akarr = diphoton_ak_array(self, diphotons)

        # Remove fixedGridRhoAll from photons to avoid having event-level info per photon
        akarr = akarr[
            [
                field
                for field in akarr.fields
                if "lead_fixedGridRhoAll" not in field
            ]
        ]
        self.wo_btag_column = None if "2024" in self.year[dataset_name][0] else "bTagWeight"
        self.part_codec = functools.partial(_write_part, guards=self._guards)
        return self.finish(akarr, weights, weight_columns, context=events)

    def lhe_columns(self, events, name):
        # HHbbgg drops the two AlphaS weights without padding to 103
        if name == "LHEPdf" and hasattr(events, "LHEPdfWeight"):
            return {"nweight_LHEPdf": ak.num(events.LHEPdfWeight, axis=1) - 2, "weight_LHEPdf": events.LHEPdfWeight[:, :-2]}
        return super().lhe_columns(events, name)

    def truth_info(self):
        """The signal parameters in the dataset's input paths, which must agree for every file."""
        values = {json.dumps(get_truth_info_dict(filename), sort_keys=True) for filename in self.part_uuids}
        if len(values) != 1:
            raise ValueError(f"the input files of {self.dataset_name} name different signal parameters: {sorted(values)}")
        return get_truth_info_dict(next(iter(self.part_uuids)))

    @contextmanager
    def chunk_guard(self, flag, diphotons):
        """The fields the block adds to ``diphotons`` are written only in chunks whose ``flag`` is nonzero."""
        before = set(diphotons.fields)
        yield
        key = f"_chunk_guard_{len(self._guards)}"
        self.metadata[key] = flag
        self._guards.append((key, sorted(set(diphotons.fields) - before)))

    def calc_cut_flow(self, cut_name, diphotons, metadata):
        # function takes input array and adds number of events (for data) or sum of genweights (for mc) for a cut_name in metadata
        # for use with calculating cutflow table
        if self.data_kind == "mc":
            counts = ak.sum(diphotons[~ak.is_none(ak.firsts(diphotons))].genWeight)
        else:
            counts = ak.num(diphotons[~ak.is_none(ak.firsts(diphotons))], axis=0)

        metadata[f"{cut_name}"] = counts

    def postprocess(self, accumulant: Dict[Any, Any]) -> Any:
        pass
