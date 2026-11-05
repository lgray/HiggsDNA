###############################################################################
#                                                                             #
#  This is just an EXAMPLE btagging file made for the phase space of the      #
#  intermediate Run3 analysis of the cross sections.                          #
#                                                                             #
#  In case you want to compute the btagging efficiencies for your analysis,   #
#  insert all your selections on the jets before the calling of select_jets.  #
#  Then run the btagging processor. Do NOT change the MANDATORY PART.         #
#                                                                             #
###############################################################################

from higgs_dna.workflows.skeleton import HggSkeletonProcessor
from higgs_dna.tools.SC_eta import add_photon_SC_eta
from higgs_dna.tools.EELeak_region import veto_EEleak_flag
from higgs_dna.tools.EcalBadCalibCrystal_events import remove_EcalBadCalibCrystal_events
from higgs_dna.tools.gen_helpers import get_fiducial_flag, get_genJets, get_higgs_gen_attributes
from higgs_dna.tools.jetID import add_jetId
from higgs_dna.selections.photon_selections import photon_preselection
from higgs_dna.selections.diphoton_selections import build_diphoton_candidates, apply_fiducial_cut_det_level
from higgs_dna.selections.lepton_selections import select_electrons, select_muons
from higgs_dna.selections.jet_selections import select_jets, jetvetomap, getBTagMVACut
from higgs_dna.selections.lumi_selections import select_lumis
from higgs_dna.utils.dumping_utils import (
    get_obj_syst_dict, apply_naming_convention
)
from higgs_dna.utils.misc_utils import choose_jet
from higgs_dna.tools.flow_corrections import apply_flow_corrections_to_photons

# from higgs_dna.utils.dumping_utils import diphoton_list_to_pandas, dump_pandas
from higgs_dna.systematics import object_systematics as available_object_systematics
from higgs_dna.systematics import object_corrections as available_object_corrections
from higgs_dna.systematics import weight_systematics as available_weight_systematics
from higgs_dna.systematics import weight_corrections as available_weight_corrections
from higgs_dna.systematics import apply_systematic_variations_object_level

import os

from typing import Any, Dict, List, Optional
import awkward as ak
import numpy
import vector
import pathlib
import pickle
import numpy as np


import logging

logger = logging.getLogger(__name__)

vector.register_awkward()


class BTaggingEfficienciesProcessor(HggSkeletonProcessor):
    def __init__(
        self,
        metaconditions: Dict[str, Any],
        systematics: Dict[str, List[Any]] = None,
        corrections: Dict[str, List[Any]] = None,
        apply_trigger: bool = False,
        output_location: Optional[str] = None,
        taggers: Optional[List[Any]] = None,
        nano_version: int = None,
        bTagEffFileName: Optional[str] = None,
        trigger_group: str = ".*DoubleEG.*",
        analysis: str = "mainAnalysis",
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
        if validate_with_electrons:
            raise ValueError(f"Validation with electrons is not supported in {self.__class__.__name__}")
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

    def process(self, events: ak.Array) -> Dict[Any, Any]:
        self.resolve_nano_version(events)
        dataset_name = events.metadata["dataset"]

        # data or monte carlo?
        self.data_kind = "mc" if hasattr(events, "GenPart") else "data"

        # here we start recording possible coffea accumulators
        # most likely histograms, could be counters, arrays, ...
        histos_etc = {}
        histos_etc[dataset_name] = {}
        if self.data_kind == "mc":
            histos_etc[dataset_name]["nTot"] = int(
                ak.num(events.genWeight, axis=0)
            )
            histos_etc[dataset_name]["nPos"] = int(ak.sum(events.genWeight > 0))
            histos_etc[dataset_name]["nNeg"] = int(ak.sum(events.genWeight < 0))
            histos_etc[dataset_name]["nEff"] = int(
                histos_etc[dataset_name]["nPos"] - histos_etc[dataset_name]["nNeg"]
            )
            histos_etc[dataset_name]["genWeightSum"] = float(
                numpy.sum(events.genWeight.to_numpy())
            )
        else:
            histos_etc[dataset_name]["nTot"] = int(len(events))
            histos_etc[dataset_name]["nPos"] = int(histos_etc[dataset_name]["nTot"])
            histos_etc[dataset_name]["nNeg"] = int(0)
            histos_etc[dataset_name]["nEff"] = int(histos_etc[dataset_name]["nTot"])
            histos_etc[dataset_name]["genWeightSum"] = float(len(events))

        # lumi mask
        if self.data_kind == "data":
            try:
                lumimask = select_lumis(self.year[dataset_name][0], events, logger)
                events = events[lumimask]
            except KeyError:
                logger.warning(
                    f"[ lumimask ] Skip now! Unable to find year info of {dataset_name}"
                )
        # metadata array to append to higgsdna output
        metadata = {}

        if self.data_kind == "mc":
            # Add sum of gen weights before selection for normalisation in postprocessing
            metadata["sum_genw_presel"] = str(numpy.sum(events.genWeight.to_numpy()))
        else:
            metadata["sum_genw_presel"] = "Data"

        # apply filters and triggers
        events = self.apply_filters_and_triggers(events)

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

        # Need to add ScEta variables to electrons for scale and smearing corrections
        electrons = events.Electron
        electrons["ScEta"] = electrons.eta + electrons.deltaEtaSC
        electrons["isScEtaEB"] = np.abs(electrons.ScEta) < 1.4442
        electrons["isScEtaEE"] = np.abs(electrons.ScEta) > 1.566
        events["Electron"] = electrons

        # add veto EE leak branch for photons, could also be used for electrons
        if (
            self.year[dataset_name][0] == "2022EE"
            or self.year[dataset_name][0] == "2022postEE"
        ):
            events["Photon"] = veto_EEleak_flag(self, events.Photon)

        # read which systematics and corrections to process
        try:
            correction_names = self.corrections[dataset_name]
        except KeyError:
            correction_names = []
        try:
            systematic_names = self.systematics[dataset_name]
        except KeyError:
            systematic_names = []

        for correction_name in correction_names:
            if correction_name in available_object_corrections.keys():
                logger.info(
                    f"Applying correction {correction_name} to dataset {dataset_name}"
                )
                varying_function = available_object_corrections[correction_name]
                events = varying_function(
                    events=events, year=self.year[dataset_name][0]
                )
            elif correction_name in available_weight_corrections:
                # event weight corrections will be applied after photon preselection / application of further taggers
                continue
            else:
                logger.error(f"The correction '{correction_name}' does not exist.")
                raise ValueError(f"The correction '{correction_name}' does not exist.")

        # apply jetvetomap: only retain events that without any jets in the veto region
        if not self.skipJetVetoMap:
            events = jetvetomap(
                self, events, logger, dataset_name, year=self.year[dataset_name][0]
            )

        original_photons = events.Photon
        # NOTE: jet jerc systematics are added in the correction functions and handled later
        original_jets = events.Jet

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

        # Add additional collections if object systematics should be applied
        collections = {
            "Photon": original_photons,
        }

        # Apply the systematic variations.
        collections = apply_systematic_variations_object_level(
            systematic_names,
            events,
            self.year[dataset_name][0],
            logger,
            available_object_systematics,
            available_weight_systematics,
            collections
        )

        original_photons = collections["Photon"]

        # Write systematic variations to dicts
        photons_dct = {}
        photons_dct["nominal"] = original_photons
        logger.debug(original_photons.systematics.fields)
        for systematic in original_photons.systematics.fields:
            for variation in original_photons.systematics[systematic].fields:
                photons_dct[f"{systematic}_{variation}"] = original_photons.systematics[systematic][variation]

        # NOTE: jet jerc systematics are added in the corrections, now extract those variations and create the dictionary
        jerc_syst_list, jets_dct = get_obj_syst_dict(original_jets, ["pt", "mass"])
        # object systematics dictionary
        logger.debug(f"[ jerc systematics ] {jerc_syst_list}")

        # Build the flattened array of all possible variations
        variations_combined = []
        variations_combined.append(original_photons.systematics.fields)
        # NOTE: jet jerc systematics are not added with add_systematics
        variations_combined.append(jerc_syst_list)
        # Flatten
        variations_flattened = sum(variations_combined, [])  # Begin with empty list and keep concatenating
        # Attach _down and _up
        variations = [item + suffix for item in variations_flattened for suffix in ['_down', '_up']]
        # Add nominal to the list
        variations.append('nominal')
        logger.debug(f"[systematics variations] {variations}")

        for variation in variations:
            photons, jets = photons_dct["nominal"], events.Jet
            if variation == "nominal":
                pass  # Do nothing since we already get the unvaried, but nominally corrected objets above
            elif variation in [*photons_dct]:  # [*dict] gets the keys of the dict since Python >= 3.5
                photons = photons_dct[variation]
            elif variation in [*jets_dct]:
                jets = jets_dct[variation]
            do_variation = variation  # We can also simplify this a bit but for now it works

            if self.chained_quantile is not None:
                photons = self.chained_quantile.apply(photons, events)
            # recompute photonid_mva on the fly
            if self.photonid_mva_EB and self.photonid_mva_EE:
                photons = self.add_photonid_mva(photons, events)

            # photon preselection
            photons = photon_preselection(self, photons, events, year=self.year[dataset_name][0])

            diphotons = build_diphoton_candidates(photons, self.min_pt_lead_photon)

            # Apply the fiducial cut at detector level with helper function
            diphotons = apply_fiducial_cut_det_level(self, diphotons)

            if self.data_kind == "mc":
                # Add the fiducial flags for particle level
                diphotons['fiducialClassicalFlag'] = get_fiducial_flag(events, flavour='Classical')
                diphotons['fiducialGeometricFlag'] = get_fiducial_flag(events, flavour='Geometric')

                GenPTH, GenYH, GenPhiH, _, _ = get_higgs_gen_attributes(events)

                GenPTH = ak.fill_none(GenPTH, -999.0)
                diphotons['GenPTH'] = GenPTH

                genJets = get_genJets(
                    events,
                    pt_cut=30.,
                    eta_cut=2.5,
                    jet_pho_min_dr=self.jet_pho_min_dr,
                    jet_ele_min_dr=self.jet_ele_min_dr,
                    jet_muo_min_dr=self.jet_muo_min_dr,
                    electron_pt_threshold=self.electron_pt_threshold,
                    electron_max_eta=self.electron_max_eta,
                    muon_pt_threshold=self.muon_pt_threshold,
                    muon_max_eta=self.muon_max_eta,
                )
                diphotons['GenNJ'] = ak.num(genJets)
                GenPTJ0 = choose_jet(genJets.pt, 0, -999.0)  # Choose zero (leading) jet and pad with -999 if none
                diphotons['GenPTJ0'] = GenPTJ0

                gen_first_jet_eta = choose_jet(genJets.eta, 0, -999.0)
                gen_first_jet_mass = choose_jet(genJets.mass, 0, -999.0)
                gen_first_jet_phi = choose_jet(genJets.phi, 0, -999.0)

                with numpy.errstate(over='ignore', invalid='ignore'):
                    gen_first_jet_pz = GenPTJ0 * numpy.sinh(gen_first_jet_eta)
                    gen_first_jet_energy = numpy.sqrt((GenPTJ0**2 * numpy.cosh(gen_first_jet_eta)**2) + gen_first_jet_mass**2)

                # B-Jets
                # Following the recommendations of https://twiki.cern.ch/twiki/bin/view/CMSPublic/SWGuideBTagMCTools for hadronFlavour
                # and the Run 2 recommendations for the bjets
                genJetCondition = (genJets.pt > 30) & (numpy.abs(genJets.eta) < 2.5)
                genBJetCondition = genJetCondition & (genJets.hadronFlavour == 5)
                genJets = ak.with_field(genJets, genBJetCondition, "GenIsBJet")
                genCJetCondition = genJetCondition & (genJets.hadronFlavour == 4)
                genJets = ak.with_field(genJets, genCJetCondition, "GenIsCJet")
                genLJetCondition = genJetCondition & (genJets.hadronFlavour == 0)
                genJets = ak.with_field(genJets, genLJetCondition, "GenIsLJet")
                num_bjets = ak.sum(genJets["GenIsBJet"], axis=-1)
                diphotons["GenNBJet"] = num_bjets

                gen_first_bjet_pt = choose_jet(genJets[genJets["GenIsBJet"] == True].pt, 0, -999.0)
                diphotons["GenPTbJ0"] = gen_first_bjet_pt

                gen_first_jet_hFlav = choose_jet(genJets.hadronFlavour, 0, -999.0)
                diphotons["GenJ0hFlav"] = gen_first_jet_hFlav

                with numpy.errstate(over='ignore', invalid='ignore'):
                    GenYJ0 = 0.5 * numpy.log((gen_first_jet_energy + gen_first_jet_pz) / (gen_first_jet_energy - gen_first_jet_pz))

                GenYJ0 = ak.fill_none(GenYJ0, -999)
                GenYJ0 = ak.where(numpy.isnan(GenYJ0), -999, GenYJ0)
                diphotons['GenYJ0'] = GenYJ0

                GenYH = ak.fill_none(GenYH, -999)
                GenYH = ak.where(numpy.isnan(GenYH), -999, GenYH)
                diphotons['GenYH'] = GenYH

                GenAbsPhiHJ0 = numpy.abs(gen_first_jet_phi - GenPhiH)

                # Set all entries above 2*pi to -999
                GenAbsPhiHJ0 = ak.where(
                    GenAbsPhiHJ0 > 2 * numpy.pi,
                    -999,
                    GenAbsPhiHJ0
                )
                GenAbsPhiHJ0_pi_array = ak.full_like(GenAbsPhiHJ0, 2 * numpy.pi)

                # Select the smallest angle
                GenAbsPhiHJ0 = ak.where(
                    GenAbsPhiHJ0 > numpy.pi,
                    GenAbsPhiHJ0_pi_array - GenAbsPhiHJ0,
                    GenAbsPhiHJ0
                )
                GenAbsPhiHJ0 = ak.fill_none(GenAbsPhiHJ0, -999.0)

                diphotons["GenDPhiHJ0"] = GenAbsPhiHJ0

                GenAbsYHJ0 = numpy.abs(GenYJ0 - GenYH)

                # Set all entries above 500 to -999
                GenAbsYHJ0 = ak.where(
                    GenAbsYHJ0 > 500,
                    -999,
                    GenAbsYHJ0
                )

                diphotons["GenDYHJ0"] = GenAbsYHJ0

            # baseline modifications to diphotons
            if self.diphoton_mva is not None:
                diphotons = self.add_diphoton_mva(diphotons, events)

            # workflow specific processing
            events, process_extra = self.process_extra(events)
            histos_etc.update(process_extra)

            btagMVA_selection = {
                "deepJet": {"btagDeepFlavB": jets.btagDeepFlavB},  # Always available
                "particleNet": {"btagPNetB": jets.btagPNetB} if self.nano_version >= 12 else {},
                "robustParticleTransformer": {"btagRobustParTAK4B": jets.btagRobustParTAK4B} if self.nano_version in [12, 13] else {},
                "UParTAK4": {"btagUParTAK4B": jets.btagUParTAK4B} if self.nano_version in [14, 15] else {},
            }

            # jet_variables
            jets = ak.zip(
                {
                    "pt": jets.pt,
                    "eta": jets.eta,
                    "phi": jets.phi,
                    "mass": jets.mass,
                    "charge": ak.zeros_like(
                        jets.pt
                    ),
                    **btagMVA_selection.get(self.bjet_mva, {}),
                    "hFlav": jets.hadronFlavour if self.data_kind == "mc" else ak.zeros_like(jets.pt),
                    "btagDeepFlav_CvB": jets.btagDeepFlavCvB,
                    "btagDeepFlav_CvL": jets.btagDeepFlavCvL,
                    "btagDeepFlav_QG": jets.btagDeepFlavQG,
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
                    "pt": events.Electron.pt,
                    "eta": events.Electron.eta,
                    "phi": events.Electron.phi,
                    "mass": events.Electron.mass,
                    "charge": events.Electron.charge,
                    "cutBased": events.Electron.cutBased,
                    "mvaIso_WP90": events.Electron.mvaIso_WP90,
                    "mvaIso_WP80": events.Electron.mvaIso_WP80,
                }
            )
            electrons = ak.with_name(electrons, "PtEtaPhiMCandidate")

            # Special cut for base workflow to replicate iso cut for electrons also for muons
            events['Muon'] = events.Muon[events.Muon.pfRelIso03_all < 0.2]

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
                    "pfIsoId": events.Muon.pfIsoId
                }
            )
            muons = ak.with_name(muons, "PtEtaPhiMCandidate")

            # lepton cleaning
            sel_electrons = electrons[
                select_electrons(self, electrons, diphotons)
            ]
            sel_muons = muons[select_muons(self, muons, diphotons)]

            # jet selection and pt ordering
            jets = jets[
                select_jets(self, jets, diphotons, sel_muons, sel_electrons)
            ]
            jets = jets[ak.argsort(jets.pt, ascending=False)]

            # adding selected jets to events to be used in ctagging SF calculation
            events["sel_jets"] = jets

            #################################################################################
            #################################################################################
            #################################################################################
            #                                                                               #
            #  The full jet selection for your analysis has to be made up to this point.    #
            #                                                                               #
            #                  B E G I N   O F   M A N D A T O R Y   P A R T                #
            #                                                                               #
            #################################################################################
            #################################################################################
            #################################################################################

            # Based on recommendations for the tight QCD WP seen here: https://btv-wiki.docs.cern.ch/PerformanceCalibration/#working-points
            btag_WP = getBTagMVACut(mva_name=self.bjet_mva,
                                    mva_wp=self.bjet_wp,
                                    year=self.year[dataset_name][0],
                                    nano_version=self.nano_version)

            btag_mva_column = list(btagMVA_selection[self.bjet_mva].keys())[0]

            # B-Jets
            bJetCondition = (jets.pt > 30) & (abs(jets.eta) < 2.5) & (jets[btag_mva_column] >= btag_WP)
            jets = ak.with_field(jets, bJetCondition, "IsBJet")
            num_bjets = ak.sum(jets["IsBJet"], axis=-1)
            diphotons["NBJet"] = num_bjets

            # Efficiency variables
            selected_bjets = jets[jets.hFlav == 5]

            bJetCondition_bjet = (selected_bjets.pt > 30) & (numpy.abs(selected_bjets.eta) < 2.5) & (selected_bjets[btag_mva_column] >= btag_WP)
            jetCondition_bjet = (selected_bjets.pt > 30) & (numpy.abs(selected_bjets.eta) < 2.5)
            num_bjets_bjet = ak.num(selected_bjets[bJetCondition_bjet])
            diphotons["NBJet_GenBJet"] = num_bjets_bjet
            num_jets_bjet = ak.num(selected_bjets[jetCondition_bjet])
            diphotons["NJet_GenBJet"] = num_jets_bjet

            genBJets_selected_bjets_pt_list = ak.flatten(selected_bjets[bJetCondition_bjet].pt.to_list())
            genJets_selected_bjets_pt_list = ak.flatten(selected_bjets[jetCondition_bjet].pt.to_list())

            selected_cjets = jets[jets.hFlav == 4]
            bJetCondition_cjet = (selected_cjets.pt > 30) & (numpy.abs(selected_cjets.eta) < 2.5) & (selected_cjets[btag_mva_column] >= btag_WP)
            jetCondition_cjet = (selected_cjets.pt > 30) & (numpy.abs(selected_cjets.eta) < 2.5)
            num_bjets_cjet = ak.num(selected_cjets[bJetCondition_cjet])
            diphotons["NBJet_GenCJet"] = num_bjets_cjet
            num_jets_cjet = ak.num(selected_cjets[jetCondition_cjet])
            diphotons["NJet_GenCJet"] = num_jets_cjet

            genCJets_selected_cjets_pt_list = ak.flatten(selected_cjets[bJetCondition_cjet].pt.to_list())
            genJets_selected_cjets_pt_list = ak.flatten(selected_cjets[jetCondition_cjet].pt.to_list())

            selected_ljets = jets[jets.hFlav == 0]
            bJetCondition_ljet = (selected_ljets.pt > 30) & (numpy.abs(selected_ljets.eta) < 2.5) & (selected_ljets[btag_mva_column] >= btag_WP)
            jetCondition_ljet = (selected_ljets.pt > 30) & (numpy.abs(selected_ljets.eta) < 2.5)
            num_bjets_ljet = ak.num(selected_ljets[bJetCondition_ljet])
            diphotons["NBJet_GenLJet"] = num_bjets_ljet
            num_jets_ljet = ak.num(selected_ljets[jetCondition_ljet])
            diphotons["NJet_GenLJet"] = num_jets_ljet

            genLJets_selected_ljets_pt_list = ak.flatten(selected_ljets[bJetCondition_ljet].pt.to_list())
            genJets_selected_ljets_pt_list = ak.flatten(selected_ljets[jetCondition_ljet].pt.to_list())

            selected_jets_pt_dict = {
                "genBJet_recoBJet": genBJets_selected_bjets_pt_list,
                "genBJet_recoJet": genJets_selected_bjets_pt_list,
                "genCJet_recoBJet": genCJets_selected_cjets_pt_list,
                "genCJet_recoJet": genJets_selected_cjets_pt_list,
                "genLJet_recoBJet": genLJets_selected_ljets_pt_list,
                "genLJet_recoJet": genJets_selected_ljets_pt_list,
            }

            if self.output_location is not None:
                fname = (
                    events.attrs[
                        "@events_factory"
                    ]._partition_key.replace("/", "_")
                    + ".%s" % self.output_format
                )
                fname = (fname.replace("%2F","")).replace("%3B1","")
                subdirs = []
                if "dataset" in events.metadata:
                    subdirs.append(events.metadata["dataset"])
                subdirs.append(do_variation)

                # Create output directory
                output_dir = os.path.join(self.output_location, os.path.sep.join(subdirs))
                pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

                # Output pt lists
                output_pkl = os.path.join(self.output_location, os.path.sep.join(subdirs), fname).replace("parquet", "pkl")
                with open(output_pkl, 'wb') as pickle_file:
                    pickle.dump(selected_jets_pt_dict, pickle_file)

            #################################################################################
            #################################################################################
            #################################################################################
            #                                                                               #
            #                   E N D    O F    M A N D A T O R Y    P A R T.               #
            #                                                                               #
            #################################################################################
            #################################################################################
            #################################################################################

        return histos_etc

    def process_extra(self, events: ak.Array) -> ak.Array:
        return events, {}

    def postprocess(self, accumulant: Dict[Any, Any]) -> Any:
        pass


class BTaggingEfficienciesHHbbggProcessor(HggSkeletonProcessor):
    def __init__(
        self,
        metaconditions: Dict[str, Any],
        systematics: Dict[str, List[Any]] = None,
        corrections: Dict[str, List[Any]] = None,
        apply_trigger: bool = False,
        output_location: Optional[str] = None,
        taggers: Optional[List[Any]] = None,
        nano_version: int = None,
        bTagEffFileName: Optional[str] = None,
        trigger_group: str = ".*DoubleEG.*",
        analysis: str = "mainAnalysis",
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
        if validate_with_electrons:
            raise ValueError(f"Validation with electrons is not supported in {self.__class__.__name__}")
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

        # photon selection cuts
        self.min_mvaid = -0.7

        # muon selection cuts
        self.muon_pt_threshold = 15
        self.global_muon = True
        self.mu_iso_wp = "loose"
        self.muon_photon_min_dr = 0.4
        self.muon_max_dxy = None
        self.muon_max_dz = None

        # electron selection cuts
        self.el_id_wp = "WP80"
        self.electron_photon_min_dr = 0.3
        self.electron_max_dxy = None
        self.electron_max_dz = None

        # jet selection cuts
        self.jet_jetId = "tightLepVeto"
        self.jet_max_eta = 4.7

        self.clean_jet_dipho = False
        self.clean_jet_pho = True
        self.clean_jet_ele = False
        self.clean_jet_muo = False

        # Choose fiducial cut
        self.fiducialCuts = "store_flag"

        # Choose WPs
        self.bjet_wps = ["L", "M", "T", "XT", "XXT"]

    def process(self, events: ak.Array) -> Dict[Any, Any]:
        dataset_name = events.metadata["dataset"]

        # data or monte carlo?
        self.data_kind = "mc" if hasattr(events, "GenPart") else "data"

        # Era-dependent gen-jet pT threshold:
        # - Run2 (2016–2018): pT > 30 GeV (Run2 recommendation)
        # - Run3 (2022–2025): pT > 20 GeV (Run3 recommendation https://btv-wiki.docs.cern.ch/ScaleFactors/#important-notes)
        if any(y in self.year[dataset_name][0] for y in ["2016", "2017", "2018"]):
            gen_jet_min_pt = 30
        else:
            gen_jet_min_pt = 20

        if self.nano_version in [14, 15]:
            self.bjet_mva = "btagUParTAK4B"
        else:
            self.bjet_mva = "btagPNetB"

        logger.info(f"Deriving b-tagging efficiencies for {dataset_name} ({self.year[dataset_name][0]}) with mva {self.bjet_mva}")

        # here we start recording possible coffea accumulators
        # most likely histograms, could be counters, arrays, ...
        histos_etc = {}
        histos_etc[dataset_name] = {}
        if self.data_kind == "mc":
            histos_etc[dataset_name]["nTot"] = int(
                ak.num(events.genWeight, axis=0)
            )
            histos_etc[dataset_name]["nPos"] = int(ak.sum(events.genWeight > 0))
            histos_etc[dataset_name]["nNeg"] = int(ak.sum(events.genWeight < 0))
            histos_etc[dataset_name]["nEff"] = int(
                histos_etc[dataset_name]["nPos"] - histos_etc[dataset_name]["nNeg"]
            )
            histos_etc[dataset_name]["genWeightSum"] = float(
                numpy.sum(events.genWeight.to_numpy())
            )
        else:
            histos_etc[dataset_name]["nTot"] = int(len(events))
            histos_etc[dataset_name]["nPos"] = int(histos_etc[dataset_name]["nTot"])
            histos_etc[dataset_name]["nNeg"] = int(0)
            histos_etc[dataset_name]["nEff"] = int(histos_etc[dataset_name]["nTot"])
            histos_etc[dataset_name]["genWeightSum"] = float(len(events))

        # lumi mask
        if self.data_kind == "data":
            try:
                lumimask = select_lumis(self.year[dataset_name][0], events, logger)
                events = events[lumimask]
            except:
                logger.info(
                    f"[ lumimask ] Skip now! Unable to find year info of {dataset_name}"
                )
        # metadata array to append to higgsdna output
        metadata = {}

        if self.data_kind == "mc":
            # Add sum of gen weights before selection for normalisation in postprocessing
            metadata["sum_genw_presel"] = str(numpy.sum(events.genWeight.to_numpy()))
        else:
            metadata["sum_genw_presel"] = "Data"

        # apply filters and triggers
        events = self.apply_filters_and_triggers(events)

        # remove events affected by EcalBadCalibCrystal
        if self.data_kind == "data":
            events = remove_EcalBadCalibCrystal_events(events)

        # add zero photon mass
        # TODO: remove this temporary fix when https://github.com/scikit-hep/vector/issues/498 is resolved
        events["Photon"] = self.add_zero_photon_mass_and_charge(events.Photon)

        # we need ScEta for corrections and systematics, it is present in NanoAODv13+ and can be calculated using PV for older versions
        events["Photon"] = add_photon_SC_eta(events.Photon, events.PV)

        # add veto EE leak branch for photons, could also be used for electrons
        if (
            self.year[dataset_name][0] == "2022EE"
            or self.year[dataset_name][0] == "2022postEE"
        ):
            events["Photon"] = veto_EEleak_flag(self, events.Photon)
            events["Photon"] = events.Photon[events.Photon.vetoEELeak]

        # read which systematics and corrections to process
        try:
            correction_names = self.corrections[dataset_name]
        except KeyError:
            correction_names = []
        try:
            systematic_names = self.systematics[dataset_name]
        except KeyError:
            systematic_names = []

        # Keep a copy of the original, JES-corrected, non-PNet-regressed variables
        events["Jet"] = ak.with_field(events.Jet, events.Jet.pt, "pt_orig")

        for correction_name in correction_names:
            if correction_name in available_object_corrections.keys():
                logger.info(
                    f"Applying correction {correction_name} to dataset {dataset_name}"
                )
                varying_function = available_object_corrections[correction_name]
                events = varying_function(
                    events=events, year=self.year[dataset_name][0]
                )
            elif correction_name in available_weight_corrections:
                # event weight corrections will be applied after photon preselection / application of further taggers
                continue
            else:
                logger.error(f"The correction '{correction_name}' does not exist.")
                raise ValueError(f"The correction '{correction_name}' does not exist.")

        # apply jetvetomap: only retain events that without any jets in the veto region
        if not self.skipJetVetoMap:
            events = jetvetomap(
                self, events, logger, dataset_name, year=self.year[dataset_name][0]
            )

        original_photons = events.Photon
        # NOTE: jet jerc systematics are added in the correction functions and handled later
        original_jets = events.Jet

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

        # Add additional collections if object systematics should be applied
        collections = {
            "Photon": original_photons,
        }

        # Apply the systematic variations.
        collections = apply_systematic_variations_object_level(
            systematic_names,
            events,
            self.year[dataset_name][0],
            logger,
            available_object_systematics,
            available_weight_systematics,
            collections
        )

        original_photons = collections["Photon"]

        # Write systematic variations to dicts
        photons_dct = {}
        photons_dct["nominal"] = original_photons
        logger.debug(original_photons.systematics.fields)
        for systematic in original_photons.systematics.fields:
            for variation in original_photons.systematics[systematic].fields:
                photons_dct[f"{systematic}_{variation}"] = original_photons.systematics[systematic][variation]

        # NOTE: jet jerc systematics are added in the corrections, now extract those variations and create the dictionary
        jerc_syst_list, jets_dct = get_obj_syst_dict(original_jets, ["pt", "mass"])
        # object systematics dictionary
        logger.debug(f"[ jerc systematics ] {jerc_syst_list}")

        # Build the flattened array of all possible variations
        variations_combined = []
        variations_combined.append(original_photons.systematics.fields)
        # NOTE: jet jerc systematics are not added with add_systematics
        variations_combined.append(jerc_syst_list)
        # Flatten
        variations_flattened = sum(variations_combined, [])  # Begin with empty list and keep concatenating
        # Attach _down and _up
        variations = [item + suffix for item in variations_flattened for suffix in ['_down', '_up']]
        # Add nominal to the list
        variations.append('nominal')
        logger.debug(f"[systematics variations] {variations}")

        for variation in variations:
            # The PNet corrections are applied during the JES application,
            # using the proper corrections tag in the runner.json.
            # As a result, nominal JES need to be applied to the PNet-corrected jets
            photons, jets = photons_dct["nominal"], jets_dct["nominal"]
            if variation == "nominal":
                pass  # Do nothing since we already get the unvaried, but nominally corrected objets above
            elif variation in [*photons_dct]:  # [*dict] gets the keys of the dict since Python >= 3.5
                photons = photons_dct[variation]
            elif variation in [*jets_dct]:
                jets = jets_dct[variation]
            do_variation = variation  # We can also simplify this a bit but for now it works

            if self.chained_quantile is not None:
                photons = self.chained_quantile.apply(photons, events)
            # recompute photonid_mva on the fly
            if self.photonid_mva_EB and self.photonid_mva_EE:
                photons = self.add_photonid_mva(photons, events)

            # photon preselection
            photons = photon_preselection(self, photons, events, year=self.year[dataset_name][0])

            diphotons = build_diphoton_candidates(photons, self.min_pt_lead_photon)

            # Apply the fiducial cut at detector level with helper function
            diphotons = apply_fiducial_cut_det_level(self, diphotons)
            if self.fiducialCuts == "store_flag":
                diphotons = diphotons[(diphotons.pass_fiducial_classical)
                                      | (diphotons.pass_fiducial_geometric)]

            if self.data_kind == "mc":
                # Add the fiducial flags for particle level
                diphotons['fiducialClassicalFlag'] = get_fiducial_flag(events, flavour='Classical')
                diphotons['fiducialGeometricFlag'] = get_fiducial_flag(events, flavour='Geometric')

                GenPTH, GenYH, GenPhiH, _, _ = get_higgs_gen_attributes(events)
                diphotons['GenPTH'] = ak.fill_none(GenPTH, -999.0)

                genJets = get_genJets(
                    events,
                    pt_cut=gen_jet_min_pt,
                    eta_cut=2.5,
                    jet_pho_min_dr=self.jet_pho_min_dr,
                    jet_ele_min_dr=self.jet_ele_min_dr,
                    jet_muo_min_dr=self.jet_muo_min_dr,
                    electron_pt_threshold=self.electron_pt_threshold,
                    electron_max_eta=self.electron_max_eta,
                    muon_pt_threshold=self.muon_pt_threshold,
                    muon_max_eta=self.muon_max_eta,
                )
                diphotons['GenNJ'] = ak.num(genJets)
                GenPTJ0 = choose_jet(genJets.pt, 0, -999.0)  # Choose zero (leading) jet and pad with -999 if none
                diphotons['GenPTJ0'] = GenPTJ0

                gen_first_jet_eta = choose_jet(genJets.eta, 0, -999.0)
                gen_first_jet_mass = choose_jet(genJets.mass, 0, -999.0)
                gen_first_jet_phi = choose_jet(genJets.phi, 0, -999.0)

                with numpy.errstate(over='ignore', invalid='ignore'):
                    gen_first_jet_pz = GenPTJ0 * numpy.sinh(gen_first_jet_eta)
                    gen_first_jet_energy = numpy.sqrt((GenPTJ0**2 * numpy.cosh(gen_first_jet_eta)**2) + gen_first_jet_mass**2)

                # B-Jets
                # Following the recommendations of https://twiki.cern.ch/twiki/bin/view/CMSPublic/SWGuideBTagMCTools for hadronFlavour
                # and the Run 2 recommendations for the bjets
                genJetCondition = (genJets.pt > gen_jet_min_pt) & (numpy.abs(genJets.eta) < 2.5)
                genBJetCondition = genJetCondition & (genJets.hadronFlavour == 5)
                genJets = ak.with_field(genJets, genBJetCondition, "GenIsBJet")
                genCJetCondition = genJetCondition & (genJets.hadronFlavour == 4)
                genJets = ak.with_field(genJets, genCJetCondition, "GenIsCJet")
                genLJetCondition = genJetCondition & (genJets.hadronFlavour == 0)
                genJets = ak.with_field(genJets, genLJetCondition, "GenIsLJet")
                num_bjets = ak.sum(genJets["GenIsBJet"], axis=-1)
                diphotons["GenNBJet"] = num_bjets

                gen_first_bjet_pt = choose_jet(genJets[genJets["GenIsBJet"] == True].pt, 0, -999.0)
                diphotons["GenPTbJ0"] = gen_first_bjet_pt

                gen_first_jet_hFlav = choose_jet(genJets.hadronFlavour, 0, -999.0)
                diphotons["GenJ0hFlav"] = gen_first_jet_hFlav

                with numpy.errstate(over='ignore', invalid='ignore'):
                    GenYJ0 = 0.5 * numpy.log((gen_first_jet_energy + gen_first_jet_pz) / (gen_first_jet_energy - gen_first_jet_pz))

                GenYJ0 = ak.fill_none(GenYJ0, -999)
                GenYJ0 = ak.where(numpy.isnan(GenYJ0), -999, GenYJ0)
                diphotons['GenYJ0'] = GenYJ0

                GenYH = ak.fill_none(GenYH, -999)
                GenYH = ak.where(numpy.isnan(GenYH), -999, GenYH)
                diphotons['GenYH'] = GenYH

                GenAbsPhiHJ0 = numpy.abs(gen_first_jet_phi - GenPhiH)

                # Set all entries above 2*pi to -999
                GenAbsPhiHJ0 = ak.where(
                    GenAbsPhiHJ0 > 2 * numpy.pi,
                    -999,
                    GenAbsPhiHJ0
                )
                GenAbsPhiHJ0_pi_array = ak.full_like(GenAbsPhiHJ0, 2 * numpy.pi)

                # Select the smallest angle
                GenAbsPhiHJ0 = ak.where(
                    GenAbsPhiHJ0 > numpy.pi,
                    GenAbsPhiHJ0_pi_array - GenAbsPhiHJ0,
                    GenAbsPhiHJ0
                )
                GenAbsPhiHJ0 = ak.fill_none(GenAbsPhiHJ0, -999.0)

                diphotons["GenDPhiHJ0"] = GenAbsPhiHJ0

                GenAbsYHJ0 = numpy.abs(GenYJ0 - GenYH)

                # Set all entries above 500 to -999
                GenAbsYHJ0 = ak.where(
                    GenAbsYHJ0 > 500,
                    -999,
                    GenAbsYHJ0
                )

                diphotons["GenDYHJ0"] = GenAbsYHJ0

            # baseline modifications to diphotons
            if self.diphoton_mva is not None:
                diphotons = self.add_diphoton_mva(diphotons, events)

            # workflow specific processing
            events, process_extra = self.process_extra(events)
            histos_etc.update(process_extra)

            btagMVA_selection = {
                "deepJet": {"btagDeepFlavB": jets.btagDeepFlavB},  # Always available
                "particleNet": {"btagPNetB": jets.btagPNetB} if self.nano_version >= 12 else {},
                "robustParticleTransformer": {"btagRobustParTAK4B": jets.btagRobustParTAK4B} if self.nano_version in [12, 13] else {},
                "btagUParTAK4B": {"btagUParTAK4B": jets.btagUParTAK4B} if self.nano_version in [14, 15] else {},
            }

            # jet_variables
            jets = ak.zip(
                {
                    "pt": jets.pt,
                    "eta": jets.eta,
                    "phi": jets.phi,
                    "mass": jets.mass,
                    "charge": ak.zeros_like(
                        jets.pt
                    ),
                    **btagMVA_selection.get(self.bjet_mva, {}),
                    "hFlav": jets.hadronFlavour if self.data_kind == "mc" else ak.zeros_like(jets.pt),
                    "btagDeepFlav_CvB": jets.btagDeepFlavCvB,
                    "btagDeepFlav_CvL": jets.btagDeepFlavCvL,
                    "btagDeepFlav_QG": jets.btagDeepFlavQG,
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

            # No electron/muon selection applied, as HHbbgg doesn't clean jets with them.
            # Just define them to avoid missing-variables errors.
            electrons = ak.zip(
                {
                    "pt": events.Electron.pt,
                    "eta": events.Electron.eta,
                    "phi": events.Electron.phi,
                    "mass": events.Electron.mass,
                    "charge": events.Electron.charge,
                    "cutBased": events.Electron.cutBased,
                    "mvaIso_WP90": events.Electron.mvaIso_WP90,
                    "mvaIso_WP80": events.Electron.mvaIso_WP80,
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
                    "pfIsoId": events.Muon.pfIsoId
                }
            )
            muons = ak.with_name(muons, "PtEtaPhiMCandidate")

            # lepton cleaning
            sel_electrons = electrons[
                select_electrons(self, electrons, diphotons)
            ]
            sel_muons = muons[select_muons(self, muons, diphotons)]

            # jet selection and pt ordering
            jets = jets[
                select_jets(self, jets, diphotons, sel_muons, sel_electrons)
            ]
            # apply the abs(eta) < 2.5 cut to remain consistent with the dijet selection
            jets = jets[numpy.abs(jets.eta) < 2.5]
            jets = jets[ak.argsort(jets.pt, ascending=False)]
            jets["index"] = ak.local_index(jets.pt)

            # adding selected jets to events to be used in ctagging SF calculation
            events["sel_jets"] = jets

            #################################################################################
            #################################################################################
            #################################################################################
            #                                                                               #
            #  The full jet selection for your analysis has to be made up to this point.    #
            #                                                                               #
            #                  B E G I N   O F   M A N D A T O R Y   P A R T                #
            #                                                                               #
            #################################################################################
            #################################################################################
            #################################################################################

            # Based on recommendations for the tight QCD WP seen here: https://btv-wiki.docs.cern.ch/PerformanceCalibration/#working-points
            if hasattr(self, "bjet_wps") and self.bjet_wps is not None:
                logger.info(f"Deriving b-tagging efficiencies for {dataset_name} ({self.year[dataset_name][0]}) with mva {self.bjet_mva} and WPs {self.bjet_wps}")

                btag_WPs = {
                    wp: getBTagMVACut(
                        mva_name=self.bjet_mva,
                        mva_wp=wp,
                        year=self.year[dataset_name][0],
                        nano_version=self.nano_version
                    )
                    for wp in self.bjet_wps
                }

                btag_mva_column = list(btagMVA_selection[self.bjet_mva].keys())[0]

                # B-Jets
                selected_jets_pt_dict = {}

                for wp, btag_WP in btag_WPs.items():
                    bJetCondition = ((jets.pt > gen_jet_min_pt) & (abs(jets.eta) < 2.5) & (jets[btag_mva_column] >= btag_WP))
                    jets_wp = ak.with_field(jets, bJetCondition, "IsBJet")
                    num_bjets = ak.sum(jets_wp["IsBJet"], axis=-1)
                    diphotons[f"NBJet_{wp}"] = num_bjets

                    # Efficiency variables
                    selected_bjets = jets_wp[jets_wp.hFlav == 5]

                    bJetCondition_bjet = (selected_bjets.pt > gen_jet_min_pt) & (numpy.abs(selected_bjets.eta) < 2.5) & (selected_bjets[btag_mva_column] >= btag_WP)
                    jetCondition_bjet = (selected_bjets.pt > gen_jet_min_pt) & (numpy.abs(selected_bjets.eta) < 2.5)
                    num_bjets_bjet = ak.num(selected_bjets[bJetCondition_bjet])
                    diphotons[f"NBJet_GenBJet_{wp}"] = num_bjets_bjet
                    num_jets_bjet = ak.num(selected_bjets[jetCondition_bjet])
                    diphotons[f"NJet_GenBJet_{wp}"] = num_jets_bjet

                    genBJets_selected_bjets_pt_list = ak.flatten(selected_bjets[bJetCondition_bjet].pt.to_list())
                    genJets_selected_bjets_pt_list = ak.flatten(selected_bjets[jetCondition_bjet].pt.to_list())

                    selected_cjets = jets_wp[jets_wp.hFlav == 4]
                    bJetCondition_cjet = (selected_cjets.pt > gen_jet_min_pt) & (numpy.abs(selected_cjets.eta) < 2.5) & (selected_cjets[btag_mva_column] >= btag_WP)
                    jetCondition_cjet = (selected_cjets.pt > gen_jet_min_pt) & (numpy.abs(selected_cjets.eta) < 2.5)
                    num_bjets_cjet = ak.num(selected_cjets[bJetCondition_cjet])
                    diphotons[f"NBJet_GenCJet_{wp}"] = num_bjets_cjet
                    num_jets_cjet = ak.num(selected_cjets[jetCondition_cjet])
                    diphotons[f"NJet_GenCJet_{wp}"] = num_jets_cjet

                    genCJets_selected_cjets_pt_list = ak.flatten(selected_cjets[bJetCondition_cjet].pt.to_list())
                    genJets_selected_cjets_pt_list = ak.flatten(selected_cjets[jetCondition_cjet].pt.to_list())

                    selected_ljets = jets_wp[jets_wp.hFlav == 0]
                    bJetCondition_ljet = (selected_ljets.pt > gen_jet_min_pt) & (numpy.abs(selected_ljets.eta) < 2.5) & (selected_ljets[btag_mva_column] >= btag_WP)
                    jetCondition_ljet = (selected_ljets.pt > gen_jet_min_pt) & (numpy.abs(selected_ljets.eta) < 2.5)
                    num_bjets_ljet = ak.num(selected_ljets[bJetCondition_ljet])
                    diphotons[f"NBJet_GenLJet_{wp}"] = num_bjets_ljet
                    num_jets_ljet = ak.num(selected_ljets[jetCondition_ljet])
                    diphotons[f"NJet_GenLJet_{wp}"] = num_jets_ljet

                    genLJets_selected_ljets_pt_list = ak.flatten(selected_ljets[bJetCondition_ljet].pt.to_list())
                    genJets_selected_ljets_pt_list = ak.flatten(selected_ljets[jetCondition_ljet].pt.to_list())

                    selected_jets_pt_dict.update({
                        f"genBJet_recoBJet_{wp}": genBJets_selected_bjets_pt_list,
                        f"genBJet_recoJet_{wp}": genJets_selected_bjets_pt_list,
                        f"genCJet_recoBJet_{wp}": genCJets_selected_cjets_pt_list,
                        f"genCJet_recoJet_{wp}": genJets_selected_cjets_pt_list,
                        f"genLJet_recoBJet_{wp}": genLJets_selected_ljets_pt_list,
                        f"genLJet_recoJet_{wp}": genJets_selected_ljets_pt_list,
                    })

                    logger.debug("selected_jets_pt_dict: %s", selected_jets_pt_dict)

            elif hasattr(self, "bjet_wp") and self.bjet_wp is not None:
                btag_WP = getBTagMVACut(mva_name=self.bjet_mva,
                                        mva_wp=self.bjet_wp,
                                        year=self.year[dataset_name][0],
                                        nano_version=self.nano_version)

                btag_mva_column = list(btagMVA_selection[self.bjet_mva].keys())[0]

                # B-Jets
                bJetCondition = (jets.pt > 30) & (abs(jets.eta) < 2.5) & (jets[btag_mva_column] >= btag_WP)
                jets = ak.with_field(jets, bJetCondition, "IsBJet")
                num_bjets = ak.sum(jets["IsBJet"], axis=-1)
                diphotons["NBJet"] = num_bjets

                # Efficiency variables
                selected_bjets = jets[jets.hFlav == 5]

                bJetCondition_bjet = (selected_bjets.pt > 30) & (numpy.abs(selected_bjets.eta) < 2.5) & (selected_bjets[btag_mva_column] >= btag_WP)
                jetCondition_bjet = (selected_bjets.pt > 30) & (numpy.abs(selected_bjets.eta) < 2.5)
                num_bjets_bjet = ak.num(selected_bjets[bJetCondition_bjet])
                diphotons["NBJet_GenBJet"] = num_bjets_bjet
                num_jets_bjet = ak.num(selected_bjets[jetCondition_bjet])
                diphotons["NJet_GenBJet"] = num_jets_bjet

                genBJets_selected_bjets_pt_list = ak.flatten(selected_bjets[bJetCondition_bjet].pt.to_list())
                genJets_selected_bjets_pt_list = ak.flatten(selected_bjets[jetCondition_bjet].pt.to_list())

                selected_cjets = jets[jets.hFlav == 4]
                bJetCondition_cjet = (selected_cjets.pt > 30) & (numpy.abs(selected_cjets.eta) < 2.5) & (selected_cjets[btag_mva_column] >= btag_WP)
                jetCondition_cjet = (selected_cjets.pt > 30) & (numpy.abs(selected_cjets.eta) < 2.5)
                num_bjets_cjet = ak.num(selected_cjets[bJetCondition_cjet])
                diphotons["NBJet_GenCJet"] = num_bjets_cjet
                num_jets_cjet = ak.num(selected_cjets[jetCondition_cjet])
                diphotons["NJet_GenCJet"] = num_jets_cjet

                genCJets_selected_cjets_pt_list = ak.flatten(selected_cjets[bJetCondition_cjet].pt.to_list())
                genJets_selected_cjets_pt_list = ak.flatten(selected_cjets[jetCondition_cjet].pt.to_list())

                selected_ljets = jets[jets.hFlav == 0]
                bJetCondition_ljet = (selected_ljets.pt > 30) & (numpy.abs(selected_ljets.eta) < 2.5) & (selected_ljets[btag_mva_column] >= btag_WP)
                jetCondition_ljet = (selected_ljets.pt > 30) & (numpy.abs(selected_ljets.eta) < 2.5)
                num_bjets_ljet = ak.num(selected_ljets[bJetCondition_ljet])
                diphotons["NBJet_GenLJet"] = num_bjets_ljet
                num_jets_ljet = ak.num(selected_ljets[jetCondition_ljet])
                diphotons["NJet_GenLJet"] = num_jets_ljet

                genLJets_selected_ljets_pt_list = ak.flatten(selected_ljets[bJetCondition_ljet].pt.to_list())
                genJets_selected_ljets_pt_list = ak.flatten(selected_ljets[jetCondition_ljet].pt.to_list())

                selected_jets_pt_dict = {
                    "genBJet_recoBJet": genBJets_selected_bjets_pt_list,
                    "genBJet_recoJet": genJets_selected_bjets_pt_list,
                    "genCJet_recoBJet": genCJets_selected_cjets_pt_list,
                    "genCJet_recoJet": genJets_selected_cjets_pt_list,
                    "genLJet_recoBJet": genLJets_selected_ljets_pt_list,
                    "genLJet_recoJet": genJets_selected_ljets_pt_list,
                }

            if self.output_location is not None:
                fname = (
                    events.attrs[
                        "@events_factory"
                    ]._partition_key.replace("/", "_")
                    + ".%s" % self.output_format
                )
                fname = (fname.replace("%2F","")).replace("%3B1","")
                subdirs = []
                if "dataset" in events.metadata:
                    subdirs.append(events.metadata["dataset"])
                subdirs.append(do_variation)

                # Create output directory
                output_dir = os.path.join(self.output_location, os.path.sep.join(subdirs))
                pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

                # Output pt lists
                output_pkl = os.path.join(self.output_location, os.path.sep.join(subdirs), fname).replace("parquet", "pkl")
                with open(output_pkl, 'wb') as pickle_file:
                    pickle.dump(selected_jets_pt_dict, pickle_file)

            #################################################################################
            #################################################################################
            #################################################################################
            #                                                                               #
            #                   E N D    O F    M A N D A T O R Y    P A R T.               #
            #                                                                               #
            #################################################################################
            #################################################################################
            #################################################################################

        return histos_etc

    def process_extra(self, events: ak.Array) -> ak.Array:
        return events, {}

    def postprocess(self, accumulant: Dict[Any, Any]) -> Any:
        pass


class BTaggingEfficienciesTopProcessor(HggSkeletonProcessor):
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
        self.fiducialCuts = "store_flag"
        self.bjet_wps = ["L", "M", "T", "XT", "XXT"]

        if self.nano_version == 15:
            self.bjet_mva = "btagUParTAK4B"
        else:
            self.bjet_mva = "robustParticleTransformer"

    def process(self, events: ak.Array) -> Dict[Any, Any]:
        self.resolve_nano_version(events)

        print("\n \t INFO: running top processor. \n")
        dataset_name = events.metadata["dataset"]

        # data or monte carlo?
        self.data_kind = "mc" if hasattr(events, "GenPart") else "data"

        # here we start recording possible coffea accumulators
        # most likely histograms, could be counters, arrays, ...
        histos_etc = {}
        histos_etc[dataset_name] = {}
        if self.data_kind == "mc":
            histos_etc[dataset_name]["nTot"] = int(
                ak.num(events.genWeight, axis=0)
            )
            histos_etc[dataset_name]["nPos"] = int(ak.sum(events.genWeight > 0))
            histos_etc[dataset_name]["nNeg"] = int(ak.sum(events.genWeight < 0))
            histos_etc[dataset_name]["nEff"] = int(
                histos_etc[dataset_name]["nPos"] - histos_etc[dataset_name]["nNeg"]
            )
            histos_etc[dataset_name]["genWeightSum"] = float(
                np.sum(events.genWeight.to_numpy())
            )
        else:
            histos_etc[dataset_name]["nTot"] = int(len(events))
            histos_etc[dataset_name]["nPos"] = int(histos_etc[dataset_name]["nTot"])
            histos_etc[dataset_name]["nNeg"] = int(0)
            histos_etc[dataset_name]["nEff"] = int(histos_etc[dataset_name]["nTot"])
            histos_etc[dataset_name]["genWeightSum"] = float(len(events))

        # lumi mask
        if self.data_kind == "data":
            try:
                lumimask = select_lumis(self.year[dataset_name][0], events, logger)
                events = events[lumimask]
            except KeyError:
                logger.warning(
                    f"[ lumimask ] Skip now! Unable to find year info of {dataset_name}"
                )
        # metadata array to append to higgsdna output
        metadata = {}

        if self.data_kind == "mc":
            # Add sum of gen weights before selection for normalisation in postprocessing
            metadata["sum_genw_presel"] = str(np.sum(events.genWeight.to_numpy()))
        else:
            metadata["sum_genw_presel"] = "Data"

        # apply jetvetomap
        if not self.skipJetVetoMap:
            events = jetvetomap(
                self, events, logger, dataset_name, year=self.year[dataset_name][0]
            )

        # apply filters and triggers
        events = self.apply_filters_and_triggers(events)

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

        # read which systematics and corrections to process
        try:
            correction_names = self.corrections[dataset_name]
        except KeyError:
            correction_names = []
        try:
            systematic_names = self.systematics[dataset_name]
        except KeyError:
            systematic_names = []

        # we need the uncorrected pt for jets, photons, electrons and muons for the type-I MET correction
        # field pt_raw is already defined in jerc_jet in a different way, so the name should be avoided
        events["Photon"] = ak.with_field(events.Photon, events.Photon.pt, "pt_nano")
        events["Electron"] = ak.with_field(events.Electron, events.Electron.pt, "pt_nano")
        events["Muon"] = ak.with_field(events.Muon, events.Muon.pt, "pt_nano")
        events["Jet"] = ak.with_field(events.Jet, events.Jet.pt, "pt_nano")

        for correction_name in correction_names:
            if correction_name in available_object_corrections.keys():
                logger.info(
                    f"Applying correction {correction_name} to dataset {dataset_name}"
                )
                varying_function = available_object_corrections[correction_name]
                events = varying_function(events=events, year=self.year[dataset_name][0])
            elif correction_name in available_weight_corrections:
                # event weight corrections will be applied after photon preselection / application of further taggers
                continue
            else:
                logger.error(f"The correction '{correction_name}' does not exist.")
                raise ValueError(f"The correction '{correction_name}' does not exist.")

        original_photons = events.Photon
        # NOTE: jet jerc systematics are added in the correction functions and handled later
        original_jets = events.Jet
        original_electrons = events.Electron
        original_muons = events.Muon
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

        # Add additional collections if object systematics should be applied
        collections = {
            "Photon": original_photons,
        }

        # Apply the systematic variations.
        collections = apply_systematic_variations_object_level(
            systematic_names,
            events,
            self.year[dataset_name][0],
            logger,
            available_object_systematics,
            available_weight_systematics,
            collections
        )

        original_photons = collections["Photon"]

        # Write systematic variations to dicts
        photons_dct = {}
        photons_dct["nominal"] = original_photons
        logger.debug(original_photons.systematics.fields)
        for systematic in original_photons.systematics.fields:
            for variation in original_photons.systematics[systematic].fields:
                photons_dct[f"{systematic}_{variation}"] = original_photons.systematics[systematic][variation]

        electrons_dct = {}
        electrons_dct["nominal"] = original_electrons
        logger.debug(original_electrons.systematics.fields)
        for systematic in original_electrons.systematics.fields:
            for variation in original_electrons.systematics[systematic].fields:
                electrons_dct[f"{systematic}_{variation}"] = original_electrons.systematics[systematic][variation]

        muons_dct = {}
        muons_dct["nominal"] = original_muons
        logger.debug(original_muons.systematics.fields)
        for systematic in original_muons.systematics.fields:
            for variation in original_muons.systematics[systematic].fields:
                muons_dct[f"{systematic}_{variation}"] = original_muons.systematics[systematic][variation]

        met_dct = {"nominal": original_met}
        for syst in original_met.systematics.fields:
            for var in original_met.systematics[syst].fields:
                met_dct[f"{syst}_{var}"] = original_met.systematics[syst][var]

        # NOTE: jet jerc systematics are added in the corrections, now extract those variations and create the dictionary
        jerc_syst_list, jets_dct = get_obj_syst_dict(original_jets, ["pt", "mass"])
        logger.debug(f"[ jerc systematics ] {jerc_syst_list}")

        # Build the flattened array of all possible variations
        variations_combined = []
        variations_combined.append(original_photons.systematics.fields)
        # NOTE: jet jerc systematics are not added with add_systematics
        variations_combined.append(jerc_syst_list)
        variations_flattened = sum(variations_combined, [])
        # Attach _down and _up
        variations = [item + suffix for item in variations_flattened for suffix in ['_down', '_up']]
        # Add nominal to the list
        variations.append('nominal')

        logger.debug(f"[systematics variations] {variations}")

        for variation in variations:
            logger.info(f"Processing {variation} samples.\n")
            photons, electrons, muons, jets = photons_dct["nominal"], electrons_dct["nominal"], muons_dct["nominal"], events.Jet
            if variation == "nominal":
                pass  # Do nothing since we already get the unvaried, but nominally corrected objets above
            elif variation in [*photons_dct]:  # [*dict] gets the keys of the dict since Python >= 3.5
                photons = photons_dct[variation]
                logger.info(f"Replacing nominal photons with variation {variation}.\n")
            elif variation in [*jets_dct]:
                jets = jets_dct[variation]
                logger.info(f"Replacing nominal jets with variation {variation}.\n")
            do_variation = variation  # We can also simplify this a bit but for now it works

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

            # Apply the fiducial cut at detector level with helper function
            diphotons = apply_fiducial_cut_det_level(self, diphotons)

            # baseline modifications to diphotons
            if self.diphoton_mva is not None:
                diphotons = self.add_diphoton_mva(diphotons, events)

            # workflow specific processing
            events, process_extra = self.process_extra(events)
            histos_etc.update(process_extra)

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
            # adding selected jets to events to be used in ctagging SF calculation
            events["sel_jets"] = jets

            diphotons = ak.firsts(diphotons)
            # drop events without a preselected diphoton candidate
            selection_mask = ~ak.is_none(diphotons)

            events = events[selection_mask]

            # return if there is no surviving events
            if len(diphotons) == 0:
                logger.info("No surviving events in this run!")

            btagMVA_selection = {
                "particleNet": {"btagPNetB": jets.btagPNetB} if self.nano_version >= 12 else {},
                "robustParticleTransformer": {"btagRobustParTAK4B": jets.btagRobustParTAK4B} if self.nano_version in [12, 13] else {},
                "btagUParTAK4B": {"btagUParTAK4B": jets.btagUParTAK4B} if self.nano_version in [14, 15] else {},
            }

            #################################################################################
            #################################################################################
            #################################################################################
            #                                                                               #
            #  The full jet selection for your analysis has to be made up to this point.    #
            #                                                                               #
            #                  B E G I N   O F   M A N D A T O R Y   P A R T                #
            #                                                                               #
            #################################################################################
            #################################################################################
            #################################################################################

            # Based on recommendations for the tight QCD WP seen here: https://btv-wiki.docs.cern.ch/PerformanceCalibration/#working-points
            if hasattr(self, "bjet_wps") and self.bjet_wps is not None:
                logger.info(f"Deriving b-tagging efficiencies for {dataset_name} ({self.year[dataset_name][0]}) with mva {self.bjet_mva} and WPs {self.bjet_wps}")

                btag_WPs = {
                    wp: getBTagMVACut(
                        mva_name=self.bjet_mva,
                        mva_wp=wp,
                        year=self.year[dataset_name][0]
                    )
                    for wp in self.bjet_wps
                }

                btag_mva_column = list(btagMVA_selection[self.bjet_mva].keys())[0]

                # B-Jets
                selected_jets_pt_dict = {}

                for wp, btag_WP in btag_WPs.items():
                    bJetCondition = ((jets.pt > self.jet_pt_threshold) & (abs(jets.eta) < 2.5) & (jets[btag_mva_column] >= btag_WP))
                    jets_wp = ak.with_field(jets, bJetCondition, "IsBJet")
                    num_bjets = ak.sum(jets_wp["IsBJet"], axis=-1)
                    diphotons[f"NBJet_{wp}"] = num_bjets

                    # Efficiency variables
                    selected_bjets = jets_wp[jets_wp.hFlav == 5]

                    bJetCondition_bjet = (selected_bjets.pt > self.jet_pt_threshold) & (numpy.abs(selected_bjets.eta) < 2.5) & (selected_bjets[btag_mva_column] >= btag_WP)
                    jetCondition_bjet = (selected_bjets.pt > self.jet_pt_threshold) & (numpy.abs(selected_bjets.eta) < 2.5)
                    num_bjets_bjet = ak.num(selected_bjets[bJetCondition_bjet])
                    diphotons[f"NBJet_GenBJet_{wp}"] = num_bjets_bjet
                    num_jets_bjet = ak.num(selected_bjets[jetCondition_bjet])
                    diphotons[f"NJet_GenBJet_{wp}"] = num_jets_bjet

                    genBJets_selected_bjets_pt_list = ak.flatten(selected_bjets[bJetCondition_bjet].pt.to_list())
                    genJets_selected_bjets_pt_list = ak.flatten(selected_bjets[jetCondition_bjet].pt.to_list())

                    selected_cjets = jets_wp[jets_wp.hFlav == 4]
                    bJetCondition_cjet = (selected_cjets.pt > self.jet_pt_threshold) & (numpy.abs(selected_cjets.eta) < 2.5) & (selected_cjets[btag_mva_column] >= btag_WP)
                    jetCondition_cjet = (selected_cjets.pt > self.jet_pt_threshold) & (numpy.abs(selected_cjets.eta) < 2.5)
                    num_bjets_cjet = ak.num(selected_cjets[bJetCondition_cjet])
                    diphotons[f"NBJet_GenCJet_{wp}"] = num_bjets_cjet
                    num_jets_cjet = ak.num(selected_cjets[jetCondition_cjet])
                    diphotons[f"NJet_GenCJet_{wp}"] = num_jets_cjet

                    genCJets_selected_cjets_pt_list = ak.flatten(selected_cjets[bJetCondition_cjet].pt.to_list())
                    genJets_selected_cjets_pt_list = ak.flatten(selected_cjets[jetCondition_cjet].pt.to_list())

                    selected_ljets = jets_wp[jets_wp.hFlav == 0]
                    bJetCondition_ljet = (selected_ljets.pt > self.jet_pt_threshold) & (numpy.abs(selected_ljets.eta) < 2.5) & (selected_ljets[btag_mva_column] >= btag_WP)
                    jetCondition_ljet = (selected_ljets.pt > self.jet_pt_threshold) & (numpy.abs(selected_ljets.eta) < 2.5)
                    num_bjets_ljet = ak.num(selected_ljets[bJetCondition_ljet])
                    diphotons[f"NBJet_GenLJet_{wp}"] = num_bjets_ljet
                    num_jets_ljet = ak.num(selected_ljets[jetCondition_ljet])
                    diphotons[f"NJet_GenLJet_{wp}"] = num_jets_ljet

                    genLJets_selected_ljets_pt_list = ak.flatten(selected_ljets[bJetCondition_ljet].pt.to_list())
                    genJets_selected_ljets_pt_list = ak.flatten(selected_ljets[jetCondition_ljet].pt.to_list())

                    selected_jets_pt_dict.update({
                        f"genBJet_recoBJet_{wp}": genBJets_selected_bjets_pt_list,
                        f"genBJet_recoJet_{wp}": genJets_selected_bjets_pt_list,
                        f"genCJet_recoBJet_{wp}": genCJets_selected_cjets_pt_list,
                        f"genCJet_recoJet_{wp}": genJets_selected_cjets_pt_list,
                        f"genLJet_recoBJet_{wp}": genLJets_selected_ljets_pt_list,
                        f"genLJet_recoJet_{wp}": genJets_selected_ljets_pt_list,
                    })

                    logger.debug("selected_jets_pt_dict: %s", selected_jets_pt_dict)

            elif hasattr(self, "bjet_wp") and self.bjet_wp is not None:
                btag_WP = getBTagMVACut(mva_name=self.bjet_mva,
                                        mva_wp=self.bjet_wp,
                                        year=self.year[dataset_name][0])

                btag_mva_column = list(btagMVA_selection[self.bjet_mva].keys())[0]

                # B-Jets
                bJetCondition = (jets.pt > 30) & (abs(jets.eta) < 2.5) & (jets[btag_mva_column] >= btag_WP)
                jets = ak.with_field(jets, bJetCondition, "IsBJet")
                num_bjets = ak.sum(jets["IsBJet"], axis=-1)
                diphotons["NBJet"] = num_bjets

                # Efficiency variables
                selected_bjets = jets[jets.hFlav == 5]

                bJetCondition_bjet = (selected_bjets.pt > 30) & (numpy.abs(selected_bjets.eta) < 2.5) & (selected_bjets[btag_mva_column] >= btag_WP)
                jetCondition_bjet = (selected_bjets.pt > 30) & (numpy.abs(selected_bjets.eta) < 2.5)
                num_bjets_bjet = ak.num(selected_bjets[bJetCondition_bjet])
                diphotons["NBJet_GenBJet"] = num_bjets_bjet
                num_jets_bjet = ak.num(selected_bjets[jetCondition_bjet])
                diphotons["NJet_GenBJet"] = num_jets_bjet

                genBJets_selected_bjets_pt_list = ak.flatten(selected_bjets[bJetCondition_bjet].pt.to_list())
                genJets_selected_bjets_pt_list = ak.flatten(selected_bjets[jetCondition_bjet].pt.to_list())

                selected_cjets = jets[jets.hFlav == 4]
                bJetCondition_cjet = (selected_cjets.pt > 30) & (numpy.abs(selected_cjets.eta) < 2.5) & (selected_cjets[btag_mva_column] >= btag_WP)
                jetCondition_cjet = (selected_cjets.pt > 30) & (numpy.abs(selected_cjets.eta) < 2.5)
                num_bjets_cjet = ak.num(selected_cjets[bJetCondition_cjet])
                diphotons["NBJet_GenCJet"] = num_bjets_cjet
                num_jets_cjet = ak.num(selected_cjets[jetCondition_cjet])
                diphotons["NJet_GenCJet"] = num_jets_cjet

                genCJets_selected_cjets_pt_list = ak.flatten(selected_cjets[bJetCondition_cjet].pt.to_list())
                genJets_selected_cjets_pt_list = ak.flatten(selected_cjets[jetCondition_cjet].pt.to_list())

                selected_ljets = jets[jets.hFlav == 0]
                bJetCondition_ljet = (selected_ljets.pt > 30) & (numpy.abs(selected_ljets.eta) < 2.5) & (selected_ljets[btag_mva_column] >= btag_WP)
                jetCondition_ljet = (selected_ljets.pt > 30) & (numpy.abs(selected_ljets.eta) < 2.5)
                num_bjets_ljet = ak.num(selected_ljets[bJetCondition_ljet])
                diphotons["NBJet_GenLJet"] = num_bjets_ljet
                num_jets_ljet = ak.num(selected_ljets[jetCondition_ljet])
                diphotons["NJet_GenLJet"] = num_jets_ljet

                genLJets_selected_ljets_pt_list = ak.flatten(selected_ljets[bJetCondition_ljet].pt.to_list())
                genJets_selected_ljets_pt_list = ak.flatten(selected_ljets[jetCondition_ljet].pt.to_list())

                selected_jets_pt_dict = {
                    "genBJet_recoBJet": genBJets_selected_bjets_pt_list,
                    "genBJet_recoJet": genJets_selected_bjets_pt_list,
                    "genCJet_recoBJet": genCJets_selected_cjets_pt_list,
                    "genCJet_recoJet": genJets_selected_cjets_pt_list,
                    "genLJet_recoBJet": genLJets_selected_ljets_pt_list,
                    "genLJet_recoJet": genJets_selected_ljets_pt_list,
                }

            if self.output_location is not None:
                fname = apply_naming_convention(self, events)
                subdirs = []
                if "dataset" in events.metadata:
                    subdirs.append(events.metadata["dataset"])
                subdirs.append(do_variation)

                # Create output directory
                output_dir = os.path.join(self.output_location, os.path.sep.join(subdirs))
                pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

                # Output pt lists
                output_pkl = os.path.join(self.output_location, os.path.sep.join(subdirs), fname).replace("parquet", "pkl")
                with open(output_pkl, 'wb') as pickle_file:
                    pickle.dump(selected_jets_pt_dict, pickle_file)

            #################################################################################
            #################################################################################
            #################################################################################
            #                                                                               #
            #                   E N D    O F    M A N D A T O R Y    P A R T.               #
            #                                                                               #
            #################################################################################
            #################################################################################
            #################################################################################

        return histos_etc

    def process_extra(self, events: ak.Array) -> ak.Array:
        return events, {}

    def postprocess(self, accumulant: Dict[Any, Any]) -> Any:
        pass
