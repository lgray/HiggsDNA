from higgs_dna.workflows.pipeline import Pipeline
from higgs_dna.tools.SC_eta import add_photon_SC_eta
from higgs_dna.tools.EELeak_region import veto_EEleak_flag
from higgs_dna.tools.EcalBadCalibCrystal_events import remove_EcalBadCalibCrystal_events
from higgs_dna.tools.sigma_m_tools import compute_sigma_m
from higgs_dna.tools.jetID import add_jetId
from higgs_dna.selections.photon_selections_lowmass import photon_preselection_lowmass
from higgs_dna.selections.lepton_selections import select_electrons, select_muons
from higgs_dna.selections.jet_selections import select_jets, jetvetomap
from higgs_dna.selections.diphoton_selections import build_diphoton_candidates
from higgs_dna.utils.dumping_utils import diphoton_ak_array, dress_branches
from higgs_dna.utils.misc_utils import choose_jet
from higgs_dna.tools.flow_corrections import apply_flow_corrections_to_photons
from higgs_dna.tools.mass_decorrelator import decorrelate_mass_resolution
from higgs_dna.tools.diphoton_mva_lowmass import (
    add_diphoton_mva_inputs_for_lowmass,
    eval_diphoton_mva_for_lowmass,
)
from higgs_dna.tools.dykiller_lowmass import eval_dykiller_for_lowmass

import functools
import operator

from typing import Any, Dict, List, Optional
import awkward as ak
import numpy
import vector
import copy

import logging

logger = logging.getLogger(__name__)

vector.register_awkward()


class LowMassProcessor(Pipeline):
    lhe_pdf_length = None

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
        trigger_group: str = ".*DoubleEG.*",
        analysis: str = "lowMassAnalysis",
        applyCQR: bool = False,
        skipJetVetoMap: bool = False,
        year: Dict[str, List[str]] = None,
        fiducialCuts: str = "none",
        doDeco: bool = False,
        Smear_sigma_m: bool = False,
        doFlow_corrections: bool = False,
        validate_with_electrons: bool = False,
        output_format: str = "parquet",
        e_veto: str = "presel",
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
            output_format=output_format,
        )

        self.nano_version = nano_version
        self.name_convention = "DAS"

        # diphoton preselection cuts
        if not self.validate_with_electrons:
            self.min_pt_photon = 18.0
            self.min_pt_lead_photon = 30.0
            self.trigger_group = ".*DoubleEG.*"
            self.analysis = "lowMassAnalysis"
            self.e_veto = e_veto  # presel/single_invert/double_invert
        else:
            self.e_veto = "double_invert"

        # leading/subleading photon pT over m_gg cuts
        self.ptom1_cut = 0.47
        self.ptom2_cut = 0.28
        # mvaid cut > -0.9
        self.min_mvaid = -0.9
        self.diphoton_mass_cut_lo = 65
        self.diphoton_mass_cut_hi = 120
        # beam spot sigma Z for lowmass 2022postEE is 3.5, for other years are different
        ## https://indico.cern.ch/event/1360969/contributions/5864116/attachments/2824580/4934078/2022postEE_LM_DiphotonBDT_Hgg.pdf
        self.beamspot_sigmaZ_map = {
            "2022postEE": 3.5,
            "2022preEE": 3.2,
            "2023preBPix": 3.7,
            "2023postBPix": 3.7,
            "2024": 3.7,
            "default": 3.5,
        }

    def process_extra(self, events: ak.Array) -> ak.Array:
        return events, {}

    def apply_filters(self, events: ak.Array) -> ak.Array:
        # met filters
        met_filters = self.meta["flashggMetFilters"][self.data_kind]
        filtered = functools.reduce(
            operator.and_,
            (events.Flag[metfilter.split("_")[-1]] for metfilter in met_filters),
        )

        return events[filtered]

    def apply_triggers(self, events: ak.Array, apply_to_mc: bool = False) -> ak.Array:
        # trigger selection
        logger.debug(
            f"[apply_triggers] {self.trigger_group} {self.analysis} {self.data_kind} {apply_to_mc}"
        )
        triggered = ak.ones_like(events.event)

        if self.apply_trigger:
            if not apply_to_mc and self.data_kind == "mc":
                return events
            else:
                trigger_names = []
                triggers = self.meta["TriggerPaths"][self.trigger_group][self.analysis]
                hlt = events.HLT
                for trigger in triggers:
                    actual_trigger = trigger.replace("HLT_", "").replace("*", "")
                    for field in hlt.fields:
                        if field.startswith(actual_trigger):
                            trigger_names.append(field)
                triggered = functools.reduce(
                    operator.or_, (hlt[trigger_name] for trigger_name in trigger_names)
                )
                return events[triggered]

        return events

    def apply_filters_and_triggers(self, events: ak.Array) -> ak.Array:
        # ! by default, trigger is not applied to MC
        # ! if need to be applied, change apply_to_mc to True
        return self.apply_triggers(self.apply_filters(events), apply_to_mc=False)

    def part_metadata(self, part, label: str, modifiers, weights) -> Dict[str, Any]:
        return {}

    def process(self, events: ak.Array) -> Dict[Any, Any]:
        dataset_name = events.metadata["dataset"]

        # ! preselection updated since Run3 2023
        # ! ref: https://indico.cern.ch/event/1590752/contributions/6802398/attachments/3177120/5650438/202511_LM_Studies_2023.pdf
        if "2022" in self.year[dataset_name][0]:
            pass
        else:
            self.max_sieie_EB_low_r9 = 0.011
            self.max_sieie_EE_low_r9 = 0.032
            self.max_pho_iso_EB_low_r9 = 3.0
            self.max_pho_iso_EE_low_r9 = 3.0

        events = self.begin(events)

        # apply jetvetomap (upstream before the filters and triggers: row filters commute)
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

        # we need ScEta for corrections and systematics, which is not present in NanoAODv11 but can be calculated using PV
        events["Photon"] = add_photon_SC_eta(events.Photon, events.PV)

        if self.validate_with_electrons:
            # select photons with an associated electron and a pixel seed
            photons_mask = (events.Photon.electronIdx != -1) & (events.Photon.pixelSeed)
            events["Photon"] = events.Photon[photons_mask]
            events = events[ak.num(events.Photon) >= 2]

        # add veto EE leak branch for photons, could also be used for electrons
        if (
            self.year[dataset_name][0] == "2022EE"
            or self.year[dataset_name][0] == "2022postEE"
        ):
            events["Photon"] = veto_EEleak_flag(self, events.Photon)

        events = self.apply_object_corrections(events)

        original_photons = events.Photon

        # Computing the normalizing flow correction
        if self.data_kind == "mc" and self.doFlow_corrections:
            original_photons = apply_flow_corrections_to_photons(
                original_photons,
                events,
                self.meta,
                self.year[dataset_name][0],
                self.add_photonid_mva_run3,
                logger,
            )

        # from here on events.Photon carries every requested photon systematic and events.Jet every JERC one
        events = self.vary_objects(events, {"Photon": original_photons})
        photons, jets = events.Photon, events.Jet

        if self.chained_quantile is not None:
            photons = self.chained_quantile.apply(photons, events)
        # recompute photonid_mva on the fly
        if self.photonid_mva_EB and self.photonid_mva_EE:
            photons = self.add_photonid_mva(photons, events)

        # photon preselection
        photons = photon_preselection_lowmass(
            self, photons, events, year=self.year[dataset_name][0]
        )

        if self.validate_with_electrons:
            photons = photons[photons.electronVeto == 0]

        diphotons = build_diphoton_candidates(photons, self.min_pt_lead_photon)

        # diphoton candidates should pass diphoton_mass cut first
        diphotons = diphotons[
            (diphotons.mass > self.diphoton_mass_cut_lo)
            & (diphotons.mass < self.diphoton_mass_cut_hi)
        ]
        # ! only keep both pass/single pass/none pass pairs
        # presel: both photons don't have pixelSeed
        # single_invert: one photon has pixelSeed, another doesn't have pixelSeed
        # double_invert: both photons have pixelSeed
        logger.debug(f"[ lowmass ] e_veto set to: {self.e_veto}")
        if self.e_veto == "presel":
            diphotons = diphotons[
                (diphotons["pho_lead"].pixelSeed < 0.5)
                & (diphotons["pho_sublead"].pixelSeed < 0.5)
            ]
        elif self.e_veto == "single_invert":
            diphotons = diphotons[
                (
                    (diphotons["pho_lead"].pixelSeed > 0.5)
                    & (diphotons["pho_sublead"].pixelSeed < 0.5)
                )
                | (
                    (diphotons["pho_lead"].pixelSeed < 0.5)
                    & (diphotons["pho_sublead"].pixelSeed > 0.5)
                )
            ]
        elif self.e_veto == "double_invert":
            diphotons = diphotons[
                (diphotons["pho_lead"].pixelSeed > 0.5)
                & (diphotons["pho_sublead"].pixelSeed > 0.5)
            ]
        else:
            logger.error(
                f"[lowmass processor] '{self.e_veto}' is not allowed, please use presel/single_invert/double_invert"
            )

        # adding leading/subleading photon pT, diphoton pT over m_gg
        diphotons["pho_lead", "ptom"] = diphotons["pho_lead"].pt / diphotons["mass"]
        diphotons["pho_sublead", "ptom"] = diphotons["pho_sublead"].pt / diphotons["mass"]
        diphotons["ptom"] = diphotons["pt"] / diphotons["mass"]
        # applying leading/subleading photon pT over m_gg cuts
        diphotons = diphotons[
            (diphotons["pho_lead"].ptom > self.ptom1_cut)
            & (diphotons["pho_sublead"].ptom > self.ptom2_cut)
        ]
        # diphoton mvaid cut
        diphotons["max_mvaid"] = ak.where(
            diphotons["pho_lead"].mvaID > diphotons["pho_sublead"].mvaID,
            diphotons["pho_lead"].mvaID,
            diphotons["pho_sublead"].mvaID
        )
        diphotons["min_mvaid"] = ak.where(
            diphotons["pho_lead"].mvaID > diphotons["pho_sublead"].mvaID,
            diphotons["pho_sublead"].mvaID,
            diphotons["pho_lead"].mvaID
        )
        # sort diphotons by pT
        diphotons = diphotons[ak.argsort(diphotons.pt, ascending=False)]

        # Determine if event passes fiducial Hgg cuts at detector-level
        # fid_det_passed = get_fiducial_mask(diphotons, self.fiducialCuts)
        # diphotons = diphotons[fid_det_passed]
        #
        # if self.data_kind == "mc":

        #     # Add the fiducial flags for particle level
        #     diphotons["fiducialClassicalFlag"] = get_fiducial_flag(
        #         events, flavour="Classical"
        #     )
        #     diphotons["fiducialGeometricFlag"] = get_fiducial_flag(
        #         events, flavour="Geometric"
        #     )

        #     diphotons["PTH"], diphotons["YH"] = get_higgs_gen_attributes(events)

        # baseline modifications to diphotons
        if self.diphoton_mva is not None:
            diphotons = self.add_diphoton_mva(diphotons, events)

        # workflow specific processing
        events, process_extra = self.process_extra(events)
        if process_extra:
            raise NotImplementedError("process_extra outputs are not plan outputs yet (phase P3)")

        btagMVA_selection = {
            "deepJet": {"btagDeepFlavB": jets.btagDeepFlavB},  # Always available
            "particleNet": {"btagPNetB": jets.btagPNetB} if self.nano_version >= 12 else {},
            "robustParticleTransformer": {"btagRobustParTAK4B": jets.btagRobustParTAK4B} if self.nano_version in [12, 13] else {},
            "btagUParTAK4B": {"btagUParTAK4B": jets.btagUParTAK4B} if self.nano_version >= 15 else {},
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
                "pfIsoId": events.Muon.pfIsoId,
            }
        )
        muons = ak.with_name(muons, "PtEtaPhiMCandidate")

        # lepton cleaning
        sel_electrons = electrons[select_electrons(self, electrons, diphotons)]
        sel_muons = muons[select_muons(self, muons, diphotons)]

        # jet selection and pt ordering
        jets = jets[select_jets(self, jets, diphotons, sel_muons, sel_electrons)]
        jets = jets[ak.argsort(jets.pt, ascending=False)]

        # adding selected jets to events to be used in ctagging SF calculation
        events["sel_jets"] = jets
        n_jets = ak.num(jets)
        Njets2p5 = ak.num(jets[(jets.pt > 30) & (numpy.abs(jets.eta) < 2.5)])

        first_jet_pt = choose_jet(jets.pt, 0, -999.0)
        first_jet_eta = choose_jet(jets.eta, 0, -999.0)
        first_jet_phi = choose_jet(jets.phi, 0, -999.0)
        first_jet_mass = choose_jet(jets.mass, 0, -999.0)
        first_jet_charge = choose_jet(jets.charge, 0, -999.0)

        second_jet_pt = choose_jet(jets.pt, 1, -999.0)
        second_jet_eta = choose_jet(jets.eta, 1, -999.0)
        second_jet_phi = choose_jet(jets.phi, 1, -999.0)
        second_jet_mass = choose_jet(jets.mass, 1, -999.0)
        second_jet_charge = choose_jet(jets.charge, 1, -999.0)

        diphotons["first_jet_pt"] = first_jet_pt
        diphotons["first_jet_eta"] = first_jet_eta
        diphotons["first_jet_phi"] = first_jet_phi
        diphotons["first_jet_mass"] = first_jet_mass
        diphotons["first_jet_charge"] = first_jet_charge

        diphotons["second_jet_pt"] = second_jet_pt
        diphotons["second_jet_eta"] = second_jet_eta
        diphotons["second_jet_phi"] = second_jet_phi
        diphotons["second_jet_mass"] = second_jet_mass
        diphotons["second_jet_charge"] = second_jet_charge

        diphotons["n_jets"] = n_jets
        diphotons["Njets2p5"] = Njets2p5

        # * add diphoton mva inputs
        # setup beamspot_sigmaZ based on year
        if self.data_kind == "mc" and self.doFlow_corrections:
            diphotons = add_diphoton_mva_inputs_for_lowmass(
                diphotons,
                events,
                mc_flow_corrected=True,
                beamspot_sigmaZ=self.beamspot_sigmaZ_map.get(
                    self.year[dataset_name][0], self.beamspot_sigmaZ_map["default"]
                ),
            )
        else:
            diphotons = add_diphoton_mva_inputs_for_lowmass(
                diphotons,
                events,
                mc_flow_corrected=False,
                beamspot_sigmaZ=self.beamspot_sigmaZ_map.get(
                    self.year[dataset_name][0], self.beamspot_sigmaZ_map["default"]
                ),
            )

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
                        diphotons["_".join([tagger.name, str(tagger.priority)])]
                    )
                    for tagger in self.taggers
                ),
                axis=1,
            )
            tags = ak.from_regular(ak.unflatten(flat_tags, counts), axis=2)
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
        # Beamspot variables
        diphotons["BeamSpot_sigmaZ"] = events.BeamSpot.sigmaZ
        diphotons["BeamSpot_sigmaZError"] = events.BeamSpot.sigmaZError
        diphotons = dress_branches(diphotons, events.PV, "PV")
        diphotons = dress_branches(diphotons, events.Rho, "Rho")
        diphotons["nTrigEle"] = ak.sum(numpy.abs(events.TrigObj.id) == 11, axis=1)
        diphotons["nTrigPho"] = ak.sum(numpy.abs(events.TrigObj.id) == 22, axis=1)
        # annotate diphotons with dZ information (difference between z position of GenVtx and PV) as required by flashggfinalfits
        if self.data_kind == "mc":
            diphotons["genWeight"] = events.genWeight
            diphotons["dZ"] = events.GenVtx.z - events.PV.z
            # Necessary for differential xsec measurements in final fits ("truth" variables)
            diphotons["HTXS_Higgs_pt"] = events.HTXS.Higgs_pt
            diphotons["HTXS_Higgs_y"] = events.HTXS.Higgs_y
            diphotons["HTXS_njets30"] = (
                events.HTXS.njets30
            )  # Need to clarify if this variable is suitable, does it fulfill abs(eta_j) < 2.5? Probably not
            # Preparation for HTXS measurements later, start with stage 0 to disentangle VH into WH and ZH for final fits
            diphotons["HTXS_stage_0"] = events.HTXS.stage_0
        # Fill zeros for data because there is no GenVtx for data, obviously
        else:
            diphotons["dZ"] = ak.zeros_like(events.PV.z)

        # drop events without a preselected diphoton candidate
        # drop events without a tag, if there are tags
        if len(self.taggers):
            selection_mask = ~(
                ak.is_none(diphotons) | ak.is_none(diphotons.best_tag)
            )
            diphotons = diphotons[selection_mask]
        else:
            selection_mask = ~ak.is_none(diphotons)
            diphotons = diphotons[selection_mask]

        # * evaluate diphoton mva and dykiller score
        # * after all selection and
        # * before map pho_lead and pho_sublead with self.prefixes
        diphotons = eval_diphoton_mva_for_lowmass(
            diphotons, year=self.year[dataset_name][0]
        )
        diphotons = eval_dykiller_for_lowmass(
            diphotons, year=self.year[dataset_name][0]
        )

        weights, weight_columns = None, {}
        if self.data_kind == "mc":
            weights, weight_columns = self.event_weights(events[selection_mask], original_diphotons[selection_mask])
            diphotons["weight"] = weights.weight()
            diphotons["weight_central"] = weights.weight() / events["genWeight"][selection_mask]
        # Add weight variables (=1) for data for consistent datasets
        else:
            diphotons["weight_central"] = ak.ones_like(diphotons["event"])
            diphotons["weight"] = ak.ones_like(diphotons["event"])

        # Compute and store the different variations of sigma_m_over_m
        diphotons = compute_sigma_m(
            diphotons,
            processor="base",
            flow_corrections=self.doFlow_corrections,
            smear=self.Smear_sigma_m,
            IsData=(self.data_kind == "data"),
        )

        # Decorrelating the mass resolution - Still need to supress the decorrelator noises
        if self.doDeco:
            # Decorrelate nominal sigma_m_over_m
            diphotons["sigma_m_over_m_nominal_decorr"] = (
                decorrelate_mass_resolution(
                    diphotons, type="nominal", year=self.year[dataset_name][0]
                )
            )

            # decorrelate smeared nominal sigma_m_overm_m
            if self.Smear_sigma_m:
                diphotons["sigma_m_over_m_smeared_decorr"] = (
                    decorrelate_mass_resolution(
                        diphotons, type="smeared", year=self.year[dataset_name][0]
                    )
                )

            # decorrelate flow corrected sigma_m_over_m
            if self.doFlow_corrections:
                diphotons["sigma_m_over_m_corr_decorr"] = (
                    decorrelate_mass_resolution(
                        diphotons, type="corr", year=self.year[dataset_name][0]
                    )
                )

            # decorrelate flow corrected smeared sigma_m_over_m
            if self.doFlow_corrections and self.Smear_sigma_m:
                diphotons["sigma_m_over_m_corr_smeared_decorr"] = (
                    decorrelate_mass_resolution(
                        diphotons,
                        type="corr_smeared",
                        year=self.year[dataset_name][0],
                        IsSAS_ET_Dependent=True,
                    )
                )

            # Instead of the nominal sigma_m_over_m, we will use the smeared version of it -> (https://indico.cern.ch/event/1319585/#169-update-on-the-run-3-mass-r)
            # else:
            #    warnings.warn("Smeamering need to be applied in order to decorrelate the (Smeared) mass resolution. -- Exiting!")
            #    sys.exit(0)

        akarr = diphoton_ak_array(self, diphotons)
        # Remove fixedGridRhoAll from photons to avoid having event-level info per photon
        akarr = akarr[[field for field in akarr.fields if "lead_fixedGridRhoAll" not in field]]
        return self.finish(akarr, weights, weight_columns, context=events)

    def postprocess(self, accumulant: Dict[Any, Any]) -> Any:
        pass
