from higgs_dna.workflows.pipeline import Pipeline
from higgs_dna.selections.photon_selections import photon_preselection
from higgs_dna.selections.diphoton_selections import build_diphoton_candidates
from higgs_dna.tools.SC_eta import add_photon_SC_eta
from higgs_dna.tools.flow_corrections import apply_flow_corrections_to_photons
from higgs_dna.tools.EcalBadCalibCrystal_events import remove_EcalBadCalibCrystal_events
from higgs_dna.tools.sigma_m_tools import compute_sigma_m
from higgs_dna.tools.jetID import add_jetId
from typing import Any, Dict, List, Optional
import awkward as ak
import logging

import numpy
import copy
from higgs_dna.selections.lepton_selections import select_electrons, select_muons
from higgs_dna.selections.jet_selections import select_jets, select_jets_eta_dependent, jetvetomap, getBTagMVACut
from higgs_dna.tools.EELeak_region import veto_EEleak_flag
from higgs_dna.utils.misc_utils import choose_jet, DPhiV1V2, rapidity_from_pt_eta_mass

from higgs_dna.utils.dumping_utils import diphoton_ak_array

logger = logging.getLogger(__name__)


class ZeeProcessor(Pipeline):
    def __init__(
        self,
        metaconditions: Dict[str, Any],
        systematics: Dict[str, List[Any]] = None,
        corrections: Optional[Dict[str, List[str]]] = None,
        apply_trigger: bool = False,
        nano_version: int = None,
        bTagEffFileName: Optional[str] = None,
        output_location: Optional[str] = None,
        taggers: Optional[List[Any]] = None,
        trigger_group: str = ".*DoubleEG.*",
        analysis: str = "mainAnalysis",
        applyCQR: bool = False,
        skipJetVetoMap: bool = False,
        year: Optional[Dict[str, List[str]]] = None,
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
            trigger_group=".*DoubleEG.*",
            analysis="Dielectron",
            applyCQR=applyCQR,
            skipJetVetoMap=skipJetVetoMap,
            year=year if year is not None else {},
            fiducialCuts=fiducialCuts,
            doDeco=doDeco,
            Smear_sigma_m=Smear_sigma_m,
            doFlow_corrections=doFlow_corrections,
            validate_with_electrons=validate_with_electrons,
            output_format=output_format
        )

        self.nano_version = nano_version
        self.name_convention = "DAS"

        # B Jets
        self.bTagEffFileName = bTagEffFileName
        self.bjet_mva = "particleNet"  # Possible choices: particleNet, deepJet, robustParticleTransformer
        self.bjet_wp = "T"  # Possible choices: L, M, T, XT, XXT

        # diphoton preselection cuts - Based on Dielectron trigger
        self.min_pt_photon = 12.0
        self.min_pt_lead_photon = 23.0

        # Eta-dependent jet pt cuts are set per-dataset in process()

    def postprocess(self, accumulant: Dict[Any, Any]) -> Any:
        pass

    def process(self, events: ak.Array) -> Dict[Any, Any]:
        events = self.begin(events)
        dataset_name = self.dataset_name

        # apply jetvetomap: only retain events that without any jets in the EE leakage region
        # (before the object corrections, as HiggsDNA's zee orders it; event masks commute with begin's filters)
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

        correction_names = self.correction_names
        systematic_names = self.systematic_names

        # Matching photons eta and phi to electrons and making basic selection
        events["Photon"] = events.Photon[events.Photon.electronIdx > -1]
        events = events[ak.num(events.Photon) >= 2]

        # Need to add ScEta for scale and smear corrections
        matched_electrons = events.Electron[events.Photon.electronIdx]
        matched_electrons["ScEta"] = matched_electrons.eta + matched_electrons.deltaEtaSC

        # Adding these entries as they are used inside the Scale and smearing calculations
        matched_electrons["isScEtaEB"] = numpy.abs(matched_electrons.ScEta) < 1.4442
        matched_electrons["isScEtaEE"] = numpy.abs(matched_electrons.ScEta) > 1.566

        events["Electron"] = matched_electrons

        events = self.apply_object_corrections(events)

        photons = events.Photon

        # Keeping the photon eta and phi
        photons["phoeta"] = photons.eta
        photons["phophi"] = photons.phi

        # Substituting the photon eta and phi with the matched electron eta and phi
        photons["eta"] = events.Electron.eta
        photons["phi"] = events.Electron.phi

        photons["ele_charge"] = events.Electron.charge
        photons["ele_cutBased"] = events.Electron.cutBased

        photons["ele_seedGain"] = events.Electron.seedGain
        photons["ele_r9"] = events.Electron.r9
        photons["ele_pt"] = events.Electron.pt
        photons["ele_energy"] = events.Electron.energy
        if self.nano_version >= 13:
            photons["ele_ecalEnergy"] = events.Electron.ecalEnergy
            photons["ele_ecalEnergyError"] = events.Electron.ecalEnergyError
        photons["ele_ScEta"] = events.Electron.eta + events.Electron.deltaEtaSC

        events["Photon"] = photons

        # add veto EE leak branch for photons, could also be used for electrons
        if (
            self.year[dataset_name][0] == "2022EE"
            or self.year[dataset_name][0] == "2022postEE"
        ):
            events["Photon"] = veto_EEleak_flag(self, events.Photon)

        original_photons = events.Photon
        # HiggsDNA registers the electron systematics but selects on the unvaried electrons
        original_electrons = events.Electron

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

        # from here on events.Photon carries the photon systematics, events.Jet the JERC ones
        events = self.vary_objects(events, {"Photon": original_photons, "Electron": original_electrons})
        photons, jets = events.Photon, events.Jet

        if self.chained_quantile is not None:
            photons = self.chained_quantile.apply(photons, events)
        # recompute photonid_mva on the fly
        if self.photonid_mva_EB and self.photonid_mva_EE:
            photons = self.add_photonid_mva(photons, events)

        # photon preselection
        photons = photon_preselection(self, photons, events, year=self.year[dataset_name][0], electron_veto=False, revert_electron_veto=False, IsFlag=True)

        diphotons = build_diphoton_candidates(photons, self.min_pt_lead_photon)

        btagMVA_selection = {
            "deepJet": {"btagDeepFlavB": jets.btagDeepFlavB},  # Always available
            "particleNet": {"btagPNetB": jets.btagPNetB} if self.nano_version >= 12 else {},
            "robustParticleTransformer": {"btagRobustParTAK4B": jets.btagRobustParTAK4B} if self.nano_version in [12, 13] else {},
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
                ),  # added this because jet charge is not a property of photons in nanoAOD v11. We just need the charge to build jet collection.
                **btagMVA_selection.get(self.bjet_mva, {}),
                "hFlav": jets.hadronFlavour
                if self.data_kind == "mc"
                else ak.zeros_like(jets.pt),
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
                "pt": original_electrons.pt,
                "eta": original_electrons.eta,
                "phi": original_electrons.phi,
                "mass": original_electrons.mass,
                "charge": original_electrons.charge,
                "cutBased": original_electrons.cutBased,
                "mvaIso_WP90": original_electrons.mvaIso_WP90,
                "mvaIso_WP80": original_electrons.mvaIso_WP80,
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

        # jet selection and pt ordering (match fiducial per-dataset logic)
        if self.year[dataset_name][0] in ["2022preEE", "2022postEE", "2023preBPix", "2023postBPix", "2024"]:
            self.jet_pt_thresholds = [30, 50, 50]
            self.jet_eta_thresholds = [2.5, 3.0, 4.7]
            jet_selection_func = select_jets_eta_dependent
        else:
            self.jet_pt_thresholds = [30, 50, 30]
            self.jet_eta_thresholds = [2.5, 3.0, 4.7]
            jet_selection_func = select_jets

        jets = jets[
            jet_selection_func(self, jets, diphotons, sel_muons, sel_electrons)
        ]
        jets = jets[ak.argsort(jets.pt, ascending=False)]

        # adding selected jets to events to be used in ctagging SF calculation
        events["sel_jets"] = jets
        n_jets = ak.num(jets)
        Njets2p5 = ak.num(jets[(jets.pt > 30) & (numpy.abs(jets.eta) < 2.5)])
        jets_absEta2p5 = jets[numpy.abs(jets.eta) < 2.5]
        diphotons["NJ_pt30_absEta2p5"] = ak.num(jets_absEta2p5)

        # B-Jets
        btag_WP = getBTagMVACut(mva_name=self.bjet_mva,
                                mva_wp=self.bjet_wp,
                                year=self.year[dataset_name][0])

        btag_mva_column = list(btagMVA_selection[self.bjet_mva].keys())[0]

        bJetCondition = (jets.pt > 30) & (abs(jets.eta) < 2.5) & (jets[btag_mva_column] >= btag_WP)
        jets = ak.with_field(jets, bJetCondition, f"{self.bjet_mva}_IsBJet")
        num_bjets = ak.sum(jets[f"{self.bjet_mva}_IsBJet"], axis=-1)
        diphotons[f"{self.bjet_mva}_NBJet"] = num_bjets

        first_bjet_pt = choose_jet(jets[jets[f"{self.bjet_mva}_IsBJet"] == True].pt, 0, -999.0)
        diphotons[f"{self.bjet_mva}_PTbJ0"] = first_bjet_pt

        first_bjet_mva = choose_jet(jets[jets[f"{self.bjet_mva}_IsBJet"] == True][btag_mva_column], 0, -999.0)
        diphotons[f"{self.bjet_mva}_ScorebJ0"] = first_bjet_mva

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

        diphotons["PTJ0"] = first_jet_pt
        diphotons["first_jet_eta"] = first_jet_eta
        diphotons["first_jet_phi"] = first_jet_phi
        diphotons["first_jet_mass"] = first_jet_mass
        diphotons["first_jet_charge"] = first_jet_charge

        diphotons["PTJ1"] = second_jet_pt
        diphotons["second_jet_eta"] = second_jet_eta
        diphotons["second_jet_phi"] = second_jet_phi
        diphotons["second_jet_mass"] = second_jet_mass
        diphotons["second_jet_charge"] = second_jet_charge

        # Diphoton angular observables (match fiducial naming)
        LeadPho = diphotons["pho_lead"]
        SubleadPho = diphotons["pho_sublead"]

        DeltaPhoPhi = LeadPho.phi - SubleadPho.phi
        DeltaPhoPhi_pi_array = ak.full_like(DeltaPhoPhi, 2 * numpy.pi)
        DeltaPhoPhi = ak.where(
            DeltaPhoPhi > numpy.pi,
            DeltaPhoPhi - DeltaPhoPhi_pi_array,
            DeltaPhoPhi,
        )
        DeltaPhoPhi = ak.where(
            DeltaPhoPhi < -numpy.pi,
            DeltaPhoPhi + DeltaPhoPhi_pi_array,
            DeltaPhoPhi,
        )
        Acop = ak.full_like(DeltaPhoPhi, numpy.pi) - DeltaPhoPhi
        PhiEtaStar = numpy.tan(Acop / 2) / numpy.cosh(
            (LeadPho.eta - SubleadPho.eta) / 2
        )
        PhiEtaStar = ak.fill_none(PhiEtaStar, -999.0)
        diphotons["PhiEtaStar"] = PhiEtaStar

        CosThetaStarCS = 2 * (
            (
                (LeadPho.pz * SubleadPho.energy)
                - (LeadPho.energy * SubleadPho.pz)
            )
            / (
                diphotons["mass"]
                * numpy.sqrt(diphotons["mass"] ** 2 + diphotons["pt"] ** 2)
            )
        )
        CosThetaStarCS = ak.fill_none(CosThetaStarCS, -999.0)
        diphotons["CosThetaStarCS"] = CosThetaStarCS

        YJ0 = rapidity_from_pt_eta_mass(
            first_jet_pt, first_jet_eta, first_jet_mass, fill_value=-999.0
        )
        diphotons["YJ0"] = YJ0
        YJ1 = rapidity_from_pt_eta_mass(
            second_jet_pt, second_jet_eta, second_jet_mass, fill_value=-999.0
        )
        diphotons["YJ1"] = YJ1

        PTJ0_absEta2p5 = choose_jet(jets_absEta2p5.pt, 0, -999.0)
        first_jet_eta_absEta2p5 = choose_jet(jets_absEta2p5.eta, 0, -999.0)
        first_jet_mass_absEta2p5 = choose_jet(jets_absEta2p5.mass, 0, -999.0)
        diphotons["PTJ0_pt30_absEta2p5"] = PTJ0_absEta2p5
        diphotons["YJ0_pt30_absEta2p5"] = rapidity_from_pt_eta_mass(
            PTJ0_absEta2p5,
            first_jet_eta_absEta2p5,
            first_jet_mass_absEta2p5,
            fill_value=-999.0,
        )

        DYHJ0 = YJ0 - diphotons["eta"]
        DYHJ0 = ak.where(numpy.abs(DYHJ0) > 500, -999, DYHJ0)
        DYHJ0 = ak.fill_none(DYHJ0, -999.0)
        diphotons["DYHJ0"] = DYHJ0

        HPhi = ak.fill_none(diphotons.phi, -999)
        DPhiHJ0 = first_jet_phi - HPhi
        DPhiHJ0 = (DPhiHJ0 + numpy.pi) % (2 * numpy.pi) - numpy.pi
        DPhiHJ0 = ak.where(HPhi == -999, -999, DPhiHJ0)
        DPhiHJ0 = ak.where(first_jet_phi == -999, -999, DPhiHJ0)
        diphotons["DPhiHJ0"] = DPhiHJ0

        DYJ0J1 = YJ0 - YJ1
        DYJ0J1 = ak.where(numpy.abs(DYJ0J1) > 500, -999, DYJ0J1)
        DYJ0J1 = ak.where(DYJ0J1 == 0, -999, DYJ0J1)
        DYJ0J1 = ak.fill_none(DYJ0J1, -999.0)
        diphotons["DYJ0J1"] = DYJ0J1

        first_jet_vector = ak.zip(
            {
                "pt": first_jet_pt,
                "eta": first_jet_eta,
                "phi": first_jet_phi,
                "mass": first_jet_mass,
            },
            with_name="Momentum4D",
        )
        second_jet_vector = ak.zip(
            {
                "pt": second_jet_pt,
                "eta": second_jet_eta,
                "phi": second_jet_phi,
                "mass": second_jet_mass,
            },
            with_name="Momentum4D",
        )
        DPhiJ0J1 = DPhiV1V2(first_jet_vector, second_jet_vector)
        DPhiJ0J1 = ak.where(ak.num(jets_absEta2p5) >= 2, DPhiJ0J1, -999.0)
        diphotons["DPhiJ0J1"] = DPhiJ0J1

        padded_jets = ak.pad_none(jets, 2)
        dijet = padded_jets[:, 0] + padded_jets[:, 1]
        MassJ0J1 = ak.fill_none(dijet.mass, -999.0)
        diphotons["MassJ0J1"] = MassJ0J1

        DijetEta = ak.fill_none(dijet.eta, -999.0)
        DijetPhi = ak.fill_none(dijet.phi, -999.0)
        DiphotonEta = ak.fill_none(diphotons["eta"], -999.0)
        DEtaJ0J1H = DijetEta - DiphotonEta
        DEtaJ0J1H = ak.where(DEtaJ0J1H == 0, -999, DEtaJ0J1H)
        DEtaJ0J1H = ak.where(numpy.abs(DEtaJ0J1H) > 500, -999, DEtaJ0J1H)
        DEtaJ0J1H = ak.fill_none(DEtaJ0J1H, -999.0)
        diphotons["DEtaJ0J1H"] = DEtaJ0J1H

        DPhiHJ0J1 = DijetPhi - HPhi
        DPhiHJ0J1 = (DPhiHJ0J1 + numpy.pi) % (2 * numpy.pi) - numpy.pi
        DPhiHJ0J1 = ak.where(HPhi == -999, -999, DPhiHJ0J1)
        DPhiHJ0J1 = ak.where(DijetPhi == -999, -999, DPhiHJ0J1)
        diphotons["DPhiHJ0J1"] = DPhiHJ0J1

        EtaJ0J1 = first_jet_eta - second_jet_eta
        EtaJ0J1 = ak.where(EtaJ0J1 == 0, -999, EtaJ0J1)
        EtaJ0J1 = ak.where(numpy.abs(EtaJ0J1) > 500, -999, EtaJ0J1)
        EtaJ0J1 = ak.fill_none(EtaJ0J1, -999.0)
        diphotons["EtaJ0J1"] = EtaJ0J1

        TauJC_list = []
        TauJC_maxJets = 10
        for i in range(TauJC_maxJets):
            mass = choose_jet(jets.mass, i, -999.0)
            pt = choose_jet(jets.pt, i, -999.0)
            eta = choose_jet(jets.eta, i, -999.0)

            with numpy.errstate(over="ignore", invalid="ignore"):
                cosh_eta = numpy.cosh(eta)
                sinh_eta = numpy.sinh(eta)
                energy = numpy.sqrt((pt**2 * cosh_eta**2) + mass**2)
                pz = pt * sinh_eta
                energy = ak.where(numpy.isinf(energy), -999, energy)
                pz = ak.where(numpy.isinf(pz), -999, pz)
                transverse_mass = numpy.sqrt(pt**2 + mass**2)
                y = numpy.log(
                    (numpy.sqrt((mass**2 + pt**2) * cosh_eta**2) + (pt * sinh_eta))
                    / transverse_mass
                )
                tau_jc = numpy.sqrt(energy**2 - pz**2) / (
                    2 * numpy.cosh(y - diphotons["rapidity"])
                )
            TauJC_list.append(tau_jc)

        # ak.max(ak.Array(TauJC_list), axis=0) as a fold: max never takes a NaN, so it starts from -inf
        TauJC = ak.full_like(TauJC_list[0], -numpy.inf)
        for tau_jc in TauJC_list:
            TauJC = ak.where(tau_jc > TauJC, tau_jc, TauJC)
        TauJC = ak.where(TauJC == 0, -999, TauJC)
        TauJC = ak.fill_none(TauJC, -999.0)
        diphotons["TauJC"] = TauJC

        diphotons["n_jets"] = n_jets
        diphotons["Njets2p5"] = Njets2p5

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
        # annotate diphotons with dZ information (difference between z position of GenVtx and PV) as required by flashggfinalfits
        if self.data_kind == "mc":
            diphotons["genWeight"] = events.genWeight
            diphotons["nTrueInt"] = events.Pileup.nTrueInt
            diphotons["dZ"] = events.GenVtx.z - events.PV.z
        # Fill zeros for data because there is no GenVtx for data, obviously
        else:
            diphotons["dZ"] = ak.zeros_like(events.PV.z)

        # drop events without a preselected diphoton candidate
        # drop events without a tag, if there are tags

        selection_mask = ~ak.is_none(diphotons)
        diphotons = diphotons[selection_mask]

        bTagFixedWP_present = any("bTagFixedWP" in item for item in systematic_names) + any("bTagFixedWP" in item for item in correction_names)
        PNet_present = any("bTagFixedWP_PNet" in item for item in systematic_names) + any("bTagFixedWP_PNet" in item for item in correction_names)

        weights, weight_columns = None, {}
        if self.data_kind == "mc":
            if PNet_present and (self.nano_version < 12):
                logger.error("\n B-Tagging systematics and corrections using Particle Net are only available for NanoAOD v12 or higher. Exiting! \n")
                exit()
            extra = {"bTagEffFileName": self.bTagEffFileName} if bTagFixedWP_present else {}
            weights, _ = self.event_weights(events[selection_mask], original_diphotons[selection_mask], **extra)
            selected = events[selection_mask]
            if "LHEScale" in systematic_names and hasattr(events, "LHEScaleWeight"):
                weight_columns["nweight_LHEScale"] = ak.num(selected.LHEScaleWeight, axis=1)
                weight_columns["weight_LHEScale"] = selected.LHEScaleWeight
            if "LHEPdf" in systematic_names and hasattr(events, "LHEPdfWeight"):
                # two AlphaS weights are removed
                weight_columns["nweight_LHEPdf"] = ak.num(selected.LHEPdfWeight, axis=1) - 2
                weight_columns["weight_LHEPdf"] = selected.LHEPdfWeight[:, :-2]

            diphotons["weight"] = weights.weight() / (
                weights.partial_weight(include=["bTagFixedWP"])
                if bTagFixedWP_present
                else 1
            )
            diphotons["weight_central"] = weights.weight() / (
                (weights.partial_weight(include=["bTagFixedWP"]) * events["genWeight"][selection_mask])
                if bTagFixedWP_present
                else events["genWeight"][selection_mask]
            )

            if bTagFixedWP_present:
                diphotons["weight_bTagFixedWP"] = weights.partial_weight(include=["bTagFixedWP"])
        # Add weight variables (=1) for data for consistent datasets
        else:
            diphotons["weight_central"] = ak.ones_like(
                diphotons["event"]
            )
            diphotons["weight"] = ak.ones_like(diphotons["event"])

        # Compute and store the different variations of sigma_m_over_m
        diphotons = compute_sigma_m(diphotons, processor='base', flow_corrections=self.doFlow_corrections, smear=self.Smear_sigma_m, IsData=(self.data_kind == "data"))

        akarr = diphoton_ak_array(self, diphotons)
        # Remove fixedGridRhoAll from photons to avoid having event-level info per photon
        akarr = akarr[[field for field in akarr.fields if "lead_fixedGridRhoAll" not in field]]
        return self.finish(akarr, weights, weight_columns, context=events)
