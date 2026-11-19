from higgs_dna.workflows.pipeline import Pipeline

from higgs_dna.tools.SC_eta import add_photon_SC_eta
from higgs_dna.tools.EELeak_region import veto_EEleak_flag
from higgs_dna.tools.EcalBadCalibCrystal_events import remove_EcalBadCalibCrystal_events
from higgs_dna.tools.gen_helpers import get_fiducial_flag, get_higgs_truth_attributes
from higgs_dna.tools.sigma_m_tools import compute_sigma_m
from higgs_dna.tools.jetID import add_jetId
from higgs_dna.selections.photon_selections import photon_preselection
from higgs_dna.selections.diphoton_selections import build_diphoton_candidates, apply_fiducial_cut_det_level
from higgs_dna.selections.lepton_selections import select_electrons, select_muons
from higgs_dna.selections.jet_selections import select_jets, jetvetomap
from higgs_dna.utils.dumping_utils import diphoton_ak_array
from higgs_dna.utils.misc_utils import choose_jet
from higgs_dna.tools.flow_corrections import apply_flow_corrections_to_photons

from higgs_dna.tools.mass_decorrelator import decorrelate_mass_resolution

from typing import Any, Dict, List, Optional
import awkward as ak
import numpy
import vector
import copy

import logging

logger = logging.getLogger(__name__)

vector.register_awkward()


class HggBaseProcessor(Pipeline):  # type: ignore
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
        events = self.begin(events)
        dataset_name = self.dataset_name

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

        # add veto EE leak branch for photons, could also be used for electrons
        if (
            self.year[dataset_name][0] == "2022EE"
            or self.year[dataset_name][0] == "2022postEE"
        ):
            events["Photon"] = veto_EEleak_flag(self, events.Photon)

        events = self.apply_object_corrections(events)

        # apply jetvetomap: only retain events that without any jets in the veto region
        if not self.skipJetVetoMap:
            events = jetvetomap(
                self, events, logger, dataset_name, year=self.year[dataset_name][0]
            )

        original_photons = events.Photon
        if any(field.endswith(("_up", "_down")) for field in events.Jet.fields):
            raise NotImplementedError("jet JERC variations are not vary families yet (phase P3)")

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

        # from here on events.Photon carries every requested photon systematic
        events = self.vary_objects(events, {"Photon": original_photons})
        photons = events.Photon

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

        if self.data_kind == "mc":
            # Add the fiducial flags for particle level
            diphotons['fiducialClassicalFlag'] = get_fiducial_flag(events, flavour='Classical')
            diphotons['fiducialGeometricFlag'] = get_fiducial_flag(events, flavour='Geometric')

        # baseline modifications to diphotons
        if self.diphoton_mva is not None:
            diphotons = self.add_diphoton_mva(diphotons, events)

        # workflow specific processing
        events, process_extra = self.process_extra(events)
        if process_extra:
            raise NotImplementedError("process_extra outputs are not plan outputs yet (phase P3)")

        # jet_variables
        jets = events.Jet
        jets = ak.zip(
            {
                "pt": jets.pt,
                "eta": jets.eta,
                "phi": jets.phi,
                "mass": jets.mass,
                "charge": ak.zeros_like(jets.pt),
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
        iso_muons = events.Muon[events.Muon.pfRelIso03_all < 0.2]

        muons = ak.zip(
            {
                "pt": iso_muons.pt,
                "eta": iso_muons.eta,
                "phi": iso_muons.phi,
                "mass": iso_muons.mass,
                "charge": iso_muons.charge,
                "tightId": iso_muons.tightId,
                "mediumId": iso_muons.mediumId,
                "looseId": iso_muons.looseId,
                "isGlobal": iso_muons.isGlobal,
                "pfIsoId": iso_muons.pfIsoId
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

        diphotons["n_jets"] = n_jets
        diphotons["NJ"] = Njets2p5

        with numpy.errstate(over='ignore', invalid='ignore'):
            first_jet_pz = first_jet_pt * numpy.sinh(first_jet_eta)
            first_jet_energy = numpy.sqrt((first_jet_pt**2 * numpy.cosh(first_jet_eta)**2) + first_jet_mass**2)

            first_jet_y = 0.5 * numpy.log((first_jet_energy + first_jet_pz) / (first_jet_energy - first_jet_pz))
            first_jet_y = ak.fill_none(first_jet_y, -999)
            first_jet_y = ak.where(numpy.isnan(first_jet_y), -999, first_jet_y)
        diphotons["YJ0"] = first_jet_y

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
        # Beamspot variables
        diphotons["BeamSpot_sigmaZ"] = events.BeamSpot.sigmaZ
        diphotons["BeamSpot_sigmaZError"] = events.BeamSpot.sigmaZError
        # annotate diphotons with dZ information (difference between z position of GenVtx and PV) as required by flashggfinalfits
        if self.data_kind == "mc":
            diphotons["genWeight"] = events.genWeight
            diphotons["dZ"] = events.GenVtx.z - events.PV.z
            TruthPTH, TruthYH = get_higgs_truth_attributes(events)
            diphotons["TruthPTH"] = TruthPTH
            diphotons["TruthYH"] = TruthYH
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
            weights, weight_columns = self.event_weights(events[selection_mask], original_diphotons[selection_mask])
            diphotons["weight"] = weights.weight()
            diphotons["weight_central"] = weights.weight() / events["genWeight"][selection_mask]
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
        akarr = akarr[[field for field in akarr.fields if "lead_fixedGridRhoAll" not in field]]
        return self.finish(akarr, weights, weight_columns, context=events)

    def postprocess(self, accumulant: Dict[Any, Any]) -> Any:
        pass
