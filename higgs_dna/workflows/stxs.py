from higgs_dna.workflows.pipeline import Pipeline, write_parquet
from higgs_dna.tools.SC_eta import add_photon_SC_eta
from higgs_dna.tools.EELeak_region import veto_EEleak_flag
from higgs_dna.tools.EcalBadCalibCrystal_events import remove_EcalBadCalibCrystal_events
from higgs_dna.tools.gen_helpers import (
    get_fiducial_flag,
    get_genJets,
    get_higgs_gen_attributes,
    label_associated_decay,
)
from higgs_dna.tools.sigma_m_tools import compute_sigma_m
from higgs_dna.tools.jetID import add_jetId
from higgs_dna.selections.photon_selections import photon_preselection
from higgs_dna.selections.diphoton_selections import build_diphoton_candidates, apply_fiducial_cut_det_level
from higgs_dna.selections.lepton_selections import select_electrons, select_muons, select_taus
from higgs_dna.selections.jet_selections import select_jets, select_jets_eta_dependent, jetvetomap, getBTagMVACut
from higgs_dna.utils.dumping_utils import diphoton_ak_array
from higgs_dna.utils.misc_utils import choose_jet, pad_jagged_to_length, per_chunk
from higgs_dna.tools.flow_corrections import apply_flow_corrections_to_photons

from higgs_dna.tools.mass_decorrelator import decorrelate_mass_resolution

from higgs_dna.systematics.MET_systematics import (
    build_puppimet_variations,
    build_type1_puppimet,
    propagate_object_corrections_to_met,
)
from higgs_dna.systematics.event_weight_systematics import calculate_NNLOPS_sf, calculate_MiNLO_NNLOPS_sf


from typing import Any, Dict, List, Optional
import awkward as ak
import json
from functools import partial
import numpy
import pandas as pd
import vector
import graphed
import graphed.systematics as gs
import copy

import logging

logger = logging.getLogger(__name__)

vector.register_awkward()


def _lhepdf_counts(dataset_name, lhe_pdf):
    """The per-event LHEPdf counts, with upstream's warning when the chunk's first event has fewer than 103."""
    counts = ak.num(lhe_pdf, axis=1)
    if len(counts) > 0 and counts[0] < 103:
        logger.warning(
            f"Dataset {dataset_name} has fewer than 103 LHEPdf variations, check the pdf set"
        )
    return counts


def _htxs_inputs(events):
    """The per-event fields the HTXS-bin weight sums read."""
    fields = {
        "HTXS_stage1_2_cat_pTjet30GeV": events.HTXS.stage1_2_cat_pTjet30GeV,
        "HTXS_stage1_2_fine_cat_pTjet30GeV": events.HTXS.stage1_2_fine_cat_pTjet30GeV,
        "genWeight": events.genWeight,
    }
    for name in ("LHEScaleWeight", "LHEPdfWeight"):
        if hasattr(events, name):
            fields[name] = events[name]
    return ak.zip(fields, depth_limit=1)


def _add_htxs_sums(custom_accumulator, inputs, stage, unique_htxs_categories, unique_htxs_fine_categories):
    """HiggsDNA's sums of the generator (and LHE) weights per HTXS stage 1.2 bin, for one selection ``stage``."""
    has_lhe_scale = "LHEScaleWeight" in inputs.fields
    has_lhe_pdf = "LHEPdfWeight" in inputs.fields
    base_dict = {
        "HTXS_stage1_2_cat_pTjet30GeV": inputs.HTXS_stage1_2_cat_pTjet30GeV.to_numpy(),
        "HTXS_stage1_2_fine_cat_pTjet30GeV": inputs.HTXS_stage1_2_fine_cat_pTjet30GeV.to_numpy(),
        "genWeight": inputs.genWeight.to_numpy(),
    }

    # Add LHE scale weights if present
    lhescale_dict = {}
    if has_lhe_scale:
        lhescaleweight = inputs.LHEScaleWeight.to_numpy() * inputs.genWeight.to_numpy()[:, numpy.newaxis]
        n_lhe_scale_weights = lhescaleweight.shape[1]
        lhescale_dict = {
            f"LHEScaleWeight_{i}": lhescaleweight[:, i]
            for i in range(n_lhe_scale_weights)
        }

    # Add LHE pdf weights if present
    lhepdf_dict = {}
    if has_lhe_pdf:
        lhepdfweight = inputs.LHEPdfWeight.to_numpy() * inputs.genWeight.to_numpy()[:, numpy.newaxis]
        n_lhe_pdf_weights = lhepdfweight.shape[1]
        lhepdf_dict = {
            f"LHEPdfWeight_{i}": lhepdfweight[:, i]
            for i in range(n_lhe_pdf_weights)
        }

    accum_dict = base_dict | lhescale_dict | lhepdf_dict

    accum_df = pd.DataFrame(accum_dict, copy=False)
    accum_sums = accum_df.groupby("HTXS_stage1_2_cat_pTjet30GeV").sum().reindex(unique_htxs_categories, fill_value=0)
    accum_fine_sums = accum_df.groupby("HTXS_stage1_2_fine_cat_pTjet30GeV").sum().reindex(unique_htxs_fine_categories, fill_value=0)

    custom_accumulator[f"sum_genw_{stage}_HTXS_stage1_2_cat_pTjet30GeV"] = {}
    custom_accumulator[f"sum_genw_{stage}_HTXS_stage1_2_fine_cat_pTjet30GeV"] = {}
    if has_lhe_scale:
        custom_accumulator[f"sum_lhescalew_{stage}_HTXS_stage1_2_cat_pTjet30GeV"] = {}
        custom_accumulator[f"sum_lhescalew_{stage}_HTXS_stage1_2_fine_cat_pTjet30GeV"] = {}
    if has_lhe_pdf:
        custom_accumulator[f"sum_lhepdfw_{stage}_HTXS_stage1_2_cat_pTjet30GeV"] = {}
        custom_accumulator[f"sum_lhepdfw_{stage}_HTXS_stage1_2_fine_cat_pTjet30GeV"] = {}

    for sums, granularity in ((accum_sums, "cat"), (accum_fine_sums, "fine_cat")):
        for bin_val in sums.index:
            custom_accumulator[f"sum_genw_{stage}_HTXS_stage1_2_{granularity}_pTjet30GeV"][bin_val] = sums["genWeight"][bin_val]

            if has_lhe_scale:
                custom_accumulator[f"sum_lhescalew_{stage}_HTXS_stage1_2_{granularity}_pTjet30GeV"][bin_val] = {
                    f"LHEScaleWeight_{i}": sums[f"LHEScaleWeight_{i}"][bin_val]
                    for i in range(n_lhe_scale_weights)
                }

            if has_lhe_pdf:
                custom_accumulator[f"sum_lhepdfw_{stage}_HTXS_stage1_2_{granularity}_pTjet30GeV"][bin_val] = {
                    f"LHEPdfWeight_{i}": sums[f"LHEPdfWeight_{i}"][bin_val]
                    for i in range(n_lhe_pdf_weights)
                }


def _custom_accumulator(presel, postsel):
    """One chunk's ``custom_accumulator`` metadata: the HTXS-bin sums before and after the selection, as JSON."""
    # the post-selection sums are reindexed to the bins present before the selection
    unique_htxs_categories = numpy.unique(presel.HTXS_stage1_2_cat_pTjet30GeV.to_numpy())
    unique_htxs_fine_categories = numpy.unique(presel.HTXS_stage1_2_fine_cat_pTjet30GeV.to_numpy())
    custom_accumulator = {}
    _add_htxs_sums(custom_accumulator, presel, "presel", unique_htxs_categories, unique_htxs_fine_categories)
    _add_htxs_sums(custom_accumulator, postsel, "postsel", unique_htxs_categories, unique_htxs_fine_categories)
    return json.dumps(
        custom_accumulator,
        default=lambda x: x.item() if isinstance(x, numpy.number) else x
    )


class STXSProcessor(Pipeline):
    #: STXS routes both through the Type-1 PuppiMET
    own_systematics = frozenset({"MET_XY", "MET_unclusteredEnergy"})
    wo_btag_column = "bTagWeight"
    sum_modifiers_matching = "bTagSF"

    def __init__(
        self,
        metaconditions: Dict[str, Any],
        systematics: Optional[Dict[str, List[str]]] = None,
        corrections: Optional[Dict[str, List[str]]] = None,
        apply_trigger: bool = False,
        output_location: Optional[str] = None,
        taggers: Optional[List[Any]] = None,
        nano_version: int = None,
        bTagEffFileName: Optional[str] = None,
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

        self.name_convention = "DAS"

        # Gen-level associated decay classification
        self.associated_decay_config = [
            {
                "name": "ZH",
                "associate": {"pdgId": 23, "multiplicity": 1},
                "decay": {"pdgId": 23, "relationship_to_associate": "self"},
                "categories": {
                    "ZH_ll": {"n_lep": 2},
                    "ZH_nunu": {"n_nu": 2},
                    "ZH_qq": {"n_q": 2},
                },
                "n_higgs": 1,
                "orthogonal_categories": True,
            },
            {
                "name": "ttH",
                "associate": {"pdgId": 6, "multiplicity": 2},
                "decay": {"pdgId": 24, "relationship_to_associate": "child"},
                "categories": {
                    "ttH_lep": {"n_lep": 2, "n_nu": 2},
                    "ttH_semilep": {"n_lep": 1, "n_nu": 1},
                    "ttH_had": {"n_q": 4},
                },
                "n_higgs": 1,
                "orthogonal_categories": True,
            },
            {
                "name": "tH",
                "associate": {"pdgId": 6, "multiplicity": 1},
                "decay": {"pdgId": 24, "relationship_to_associate": "child"},
                "categories": {
                    "tH_lep": {"n_lep": 1, "n_nu": 1},
                    "tH_had": {"n_q": 2},
                },
                "n_higgs": 1,
                "orthogonal_categories": True,
            }
        ]

        # Definitions for particle-type counters used in associated decay categories
        self.associated_decay_particle_map = {
            "n_lep": (11, 13, 15),
            "n_nu": (12, 14, 16),
            "n_q": tuple(range(1, 9)),
        }

        # For eta-dependent jet pt cuts
        self.jet_eta_thresholds = [2.5, 3.0, 4.7]

        # tau selection cuts (for the moment these are just the same as ditau)
        self.tau_pt_threshold = 18
        self.tau_max_eta = 2.3
        self.tau_max_dz = 0.2

        self.tau_photon_min_dr = 0.2

        self.jet_tau_min_dr = 0.4
        self.clean_jet_tau = True

    def part_metadata(self, part, label: str, modifiers) -> Dict[str, Any]:
        metadata = super().part_metadata(part, label, modifiers)
        if self.data_kind != "mc":
            return metadata
        # upstream writes it after sum_weight_central_wo_bTagSF and before the modifier sums
        items = list(metadata.items())
        at = list(metadata).index("sum_weight_central_wo_bTagSF") + 1
        return dict(items[:at] + [("custom_accumulator", gs.member_of(self.custom_accumulator, label))] + items[at:])

    @staticmethod
    def part_codec(akarr, destination, metadata):
        if len(akarr) == 0:
            logger.info("No surviving events in this run!")
        write_parquet(akarr, destination, metadata)

    def lhe_columns(self, events, name: str) -> Dict[str, Any]:
        if name != "LHEPdf":
            columns = super().lhe_columns(events, name)
            if not columns:
                logger.info(f"No {name} Weights in dataset {self.dataset_name}")
            return columns
        if not hasattr(events, "LHEPdfWeight"):
            logger.info(f"No {name} Weights in dataset {self.dataset_name}")
            return {}
        columns = {"nweight_LHEPdf_original": per_chunk(partial(_lhepdf_counts, self.dataset_name), events.LHEPdfWeight, output_type="int64")}
        # Pad if fewer than 103 variations so we don't remove "genuine" variations
        padded_lhe_pdf = pad_jagged_to_length(events.LHEPdfWeight, 103, fill_value=-999.0)
        # Remove the last two variations (either duplicates or AlphaS variations)
        columns["nweight_LHEPdf"] = ak.num(padded_lhe_pdf, axis=1) - 2
        columns["weight_LHEPdf"] = padded_lhe_pdf[:, :-2]
        return columns

    def process(self, events: ak.Array) -> Dict[Any, Any]:
        self.resolve_nano_version(events)
        dataset_name = events.metadata["dataset"]

        bjet_mva = ["deepJet"]
        if self.nano_version >= 12:
            bjet_mva.append("particleNet")
        if self.nano_version in [12, 13]:
            bjet_mva.append("robustParticleTransformer")
        if self.nano_version > 13:
            bjet_mva.append("btagUParTAK4B")
        self.bjet_mva = bjet_mva
        self.bjet_wp = ["L", "M", "T", "XT", "XXT"]

        presel = None
        if hasattr(events, "GenPart"):
            correction_names = self.corrections.get(dataset_name, [])
            generator = None
            for i, correction_name in enumerate(correction_names):
                if (correction_name == "NNLOPS") or (correction_name == "NNLOPS_amcatnlo") or (correction_name == "NNLOPS_powheg") or (correction_name == "NNLOPS_powheg_MiNLO"):
                    nnlops_name = correction_names.pop(i)
                    generator = "powheg" if "powheg" in nnlops_name else "mcatnlo"
                    break
            # ensure that there are no multiple NNLOPS entries
            if generator is not None:
                for correction_name in correction_names:
                    if (correction_name == "NNLOPS") or (correction_name == "NNLOPS_amcatnlo") or (correction_name == "NNLOPS_powheg") or (correction_name == "NNLOPS_powheg_MiNLO"):
                        raise ValueError("Multiple NNLOPS entries found in corrections list")
                if "MiNLO" in nnlops_name:
                    sf_calculator = calculate_MiNLO_NNLOPS_sf
                else:
                    sf_calculator = calculate_NNLOPS_sf
                events["genWeight"] = events.genWeight * sf_calculator(events, dataset_name, generator)

            # the HTXS-bin sums before any selection (MC has no lumi mask)
            if hasattr(events, "LHEScaleWeight"):
                events["LHEScaleWeight"] = ak.to_regular(events.LHEScaleWeight)
            if hasattr(events, "LHEPdfWeight"):
                events["LHEPdfWeight"] = ak.to_regular(events.LHEPdfWeight)
            presel = _htxs_inputs(events)

        events = self.begin(events)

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

        events["Electron", "ScEta"] = events.Electron.eta + events.Electron.deltaEtaSC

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
            events["Photon"] = events.Photon[events.Photon.vetoEELeak]
            events["Electron"] = veto_EEleak_flag(self, events.Electron)
            events["Electron"] = events.Electron[events.Electron.vetoEELeak]

        # Preserve NanoAOD pT for MET propagation; JERC owns pt_raw.
        events["Photon"] = ak.with_field(events.Photon, events.Photon.pt, "pt_nano")
        events["Electron"] = ak.with_field(events.Electron, events.Electron.pt, "pt_nano")
        events["Muon"] = ak.with_field(events.Muon, events.Muon.pt, "pt_nano")
        events["Tau"] = ak.with_field(events.Tau, events.Tau.pt, "pt_nano")
        events["Jet"] = ak.with_field(events.Jet, events.Jet.pt, "pt_nano")
        type1_nano_jets = events.Jet

        # MET_XY is in own_systematics: STXS applies XY after rebuilding Type-1 PuppiMET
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
                logger
            )

        # from here on the collections carry every requested object systematic, and Jet its JERC variations;
        # MET_unclusteredEnergy and MET_XY come from the Type-1 PuppiMET below
        # the Type-1 PuppiMET is rebuilt from the context's collections, the NanoAOD jets among them
        events = self.vary_objects(
            events,
            {"Photon": original_photons, "Electron": events.Electron, "Muon": events.Muon, "Tau": events.Tau,
             "Jet_nano": type1_nano_jets},
        )

        varied_jets = isinstance(events.Jet, graphed.Varied)
        jet_labels = gs.labels(events.Jet) if varied_jets else ("nominal",)
        jerc_syst_list = list(dict.fromkeys(label.rsplit("_", 1)[0] for label in jet_labels if label != "nominal"))
        jets_dct = {label: gs.universe(events.Jet, label) for label in jet_labels if label != "nominal"}
        type1_met, type1_factory_names = build_type1_puppimet(
            events=events,
            corrected_jets=gs.nominal(events.Jet) if varied_jets else events.Jet,
            nano_jets=events.Jet_nano,
            jets_dct=jets_dct,
            jet_systematics=jerc_syst_list,
            year=self.year[dataset_name][0],
            data_kind=self.data_kind,
            correction_names=self.correction_names,
        )
        # Apply optional XY to Type-1 branches and build the separate XY variations.
        met_variations = build_puppimet_variations(
            type1_met,
            events=events,
            year=self.year[dataset_name][0],
            data_kind=self.data_kind,
            factory_names=type1_factory_names,
            nano_met_variations={"nominal": events.PuppiMET},
            correction_names=self.correction_names,
            systematic_names=self.systematic_names,
        )
        # each MET branch joins its family (the jet ones are already on the context); members keep the nominal's form
        type1_nominal = met_variations["nominal"]
        events["PuppiMET_type1"] = type1_nominal
        for family in dict.fromkeys(name.rsplit("_", 1)[0] for name in met_variations if name != "nominal"):
            members = {}
            for tag in ("up", "down"):
                member = met_variations[f"{family}_{tag}"]
                members[tag] = ak.with_field(ak.with_field(type1_nominal, member.pt, "pt"), member.phi, "phi")
            events = graphed.vary(events, family, collections={"PuppiMET_type1": members}, composes_as_union=True)

        photons, electrons, muons, taus, jets = events.Photon, events.Electron, events.Muon, events.Tau, events.Jet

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
        if process_extra:
            raise NotImplementedError("process_extra outputs are not plan outputs yet (phase P3)")

        # jet_variables
        jets = ak.zip(
            {
                "pt": jets.pt,
                "pt_nano": jets.pt_nano,
                "eta": jets.eta,
                "phi": jets.phi,
                "mass": jets.mass,
                "charge": ak.zeros_like(
                    jets.pt
                ),  # added this because jet charge is not a property of photons in nanoAOD v11. We just need the charge to build jet collection.
                "hFlav": jets.hadronFlavour if self.data_kind == "mc" else ak.zeros_like(jets.pt),
                "nConstituents": jets.nConstituents,
                "jetId": add_jetId(jets, self.nano_version, self.year[dataset_name][0], flattenUnflatten=True),  # add jet ID based on nano version
                **(
                    {x: jets[x] for x in jets.fields if x.startswith("btag")}
                ),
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
                "cutBased": electrons.cutBased,
                "mvaIso_WP90": electrons.mvaIso_WP90,
                "mvaIso_WP80": electrons.mvaIso_WP80,
                "leptonFlavour": ak.full_like(electrons.pt, 0),
                "leptonID": electrons.mvaIso
            }
        )
        electrons = ak.with_name(electrons, "PtEtaPhiMCandidate")

        # Special cut for base workflow to replicate iso cut for electrons also for muons
        muons = muons[muons.pfRelIso03_all < 0.2]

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
                "leptonFlavour": ak.full_like(muons.pt, 1),
                "leptonID": muons.mvaMuID
            }
        )
        muons = ak.with_name(muons, "PtEtaPhiMCandidate")

        taus = ak.zip(
            {
                "pt": taus.pt,
                "pt_nano": taus.pt_nano,
                "eta": taus.eta,
                "phi": taus.phi,
                "mass": taus.mass,
                "charge": taus.charge,
                "decayMode": taus.decayMode,
                "dz": taus.dz,
                "idDeepTau2018v2p5VSe": taus.idDeepTau2018v2p5VSe,
                "idDeepTau2018v2p5VSmu": taus.idDeepTau2018v2p5VSmu,
                "idDeepTau2018v2p5VSjet": taus.idDeepTau2018v2p5VSjet,
                "leptonFlavour": ak.full_like(taus.pt, 2),
                "leptonID": ak.full_like(taus.pt, -999.0),  # TODO: we don't have a score, only WPs
                **({"genPartFlav": taus.genPartFlav} if self.data_kind == "mc" else {})
            }
        )
        taus = ak.with_name(taus, "PtEtaPhiMCandidate")

        # Jets are already included in Type-1; propagate only non-jet corrections.
        met_corr = propagate_object_corrections_to_met(
            events.PuppiMET_type1,
            objects=(photons, electrons, muons, taus),
            raw_pt_name="pt_nano",
        )
        # Add MET
        diphotons["MET_pt"] = ak.fill_none(met_corr.pt, -999.0)
        diphotons["MET_phi"] = ak.fill_none(met_corr.phi, -999.0)

        # lepton cleaning
        sel_electrons = electrons[select_electrons(self, electrons, diphotons)]
        sel_muons = muons[select_muons(self, muons, diphotons)]
        sel_taus = taus[select_taus(self, taus, diphotons)]

        # Build pt-ordered lepton collection
        sel_leptons = ak.concatenate([sel_electrons, sel_muons, sel_taus], axis=1)
        sel_leptons = sel_leptons[ak.argsort(sel_leptons.pt, ascending=False)]

        # Add lepton variables to diphotons
        lepton_indices = [0, 1]
        choose_lepton = choose_jet  # TODO this should be renamed to e.g. choose_object
        diphotons["n_leptons"] = ak.num(sel_leptons)
        diphotons["n_electrons"] = ak.num(sel_electrons)
        diphotons["n_muons"] = ak.num(sel_muons)
        diphotons["n_taus"] = ak.num(sel_taus)
        for i in lepton_indices:
            # Add 'merged' leptons
            diphotons[f"Lep{i}_pt"] = choose_lepton(sel_leptons.pt, i, -999.0)
            diphotons[f"Lep{i}_eta"] = choose_lepton(sel_leptons.eta, i, -999.0)
            diphotons[f"Lep{i}_phi"] = choose_lepton(sel_leptons.phi, i, -999.0)
            diphotons[f"Lep{i}_mass"] = choose_lepton(sel_leptons.mass, i, -999.0)
            diphotons[f"Lep{i}_charge"] = choose_lepton(sel_leptons.charge, i, -999.0)
            diphotons[f"Lep{i}_leptonFlavour"] = choose_lepton(sel_leptons.leptonFlavour, i, -999.0)
            diphotons[f"Lep{i}_id"] = choose_lepton(sel_leptons.leptonID, i, -999.0)

            # Add individual leptons
            diphotons[f"Ele{i}_pt"] = choose_lepton(sel_electrons.pt, i, -999.0)
            diphotons[f"Ele{i}_eta"] = choose_lepton(sel_electrons.eta, i, -999.0)
            diphotons[f"Ele{i}_phi"] = choose_lepton(sel_electrons.phi, i, -999.0)
            diphotons[f"Ele{i}_mass"] = choose_lepton(sel_electrons.mass, i, -999.0)
            diphotons[f"Ele{i}_charge"] = choose_lepton(sel_electrons.charge, i, -999.0)
            diphotons[f"Ele{i}_leptonFlavour"] = choose_lepton(sel_electrons.leptonFlavour, i, -999.0)
            diphotons[f"Ele{i}_id"] = choose_lepton(sel_electrons.leptonID, i, -999.0)
            diphotons[f"Muo{i}_pt"] = choose_lepton(sel_muons.pt, i, -999.0)
            diphotons[f"Muo{i}_eta"] = choose_lepton(sel_muons.eta, i, -999.0)
            diphotons[f"Muo{i}_phi"] = choose_lepton(sel_muons.phi, i, -999.0)
            diphotons[f"Muo{i}_mass"] = choose_lepton(sel_muons.mass, i, -999.0)
            diphotons[f"Muo{i}_charge"] = choose_lepton(sel_muons.charge, i, -999.0)
            diphotons[f"Muo{i}_leptonFlavour"] = choose_lepton(sel_muons.leptonFlavour, i, -999.0)
            diphotons[f"Muo{i}_id"] = choose_lepton(sel_muons.leptonID, i, -999.0)
            diphotons[f"Tau{i}_pt"] = choose_lepton(sel_taus.pt, i, -999.0)
            diphotons[f"Tau{i}_eta"] = choose_lepton(sel_taus.eta, i, -999.0)
            diphotons[f"Tau{i}_phi"] = choose_lepton(sel_taus.phi, i, -999.0)
            diphotons[f"Tau{i}_mass"] = choose_lepton(sel_taus.mass, i, -999.0)
            diphotons[f"Tau{i}_charge"] = choose_lepton(sel_taus.charge, i, -999.0)
            diphotons[f"Tau{i}_leptonFlavour"] = choose_lepton(sel_taus.leptonFlavour, i, -999.0)
            diphotons[f"Tau{i}_id"] = choose_lepton(sel_taus.leptonID, i, -999.0)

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
            jet_selection_func(self, jets, diphotons, sel_muons, sel_electrons, sel_taus)
        ]
        jets = jets[ak.argsort(jets.pt, ascending=False)]

        # Btagged jets
        btagMVA_selection = {
            "deepJet": {"btagDeepFlavB": jets.btagDeepFlavB},  # Always available
            "particleNet": {"btagPNetB": jets.btagPNetB} if self.nano_version >= 12 else {},
            "robustParticleTransformer": {"btagRobustParTAK4B": jets.btagRobustParTAK4B} if self.nano_version in [12, 13] else {},
            "btagUParTAK4B": {"btagUParTAK4B": jets.btagUParTAK4B} if self.nano_version > 13 else {},
        }

        base_pt_eta_cut = (jets.pt > 30) & (abs(jets.eta) < 2.5)
        for bjet_mva in self.bjet_mva:
            btag_mva_column = list(btagMVA_selection[bjet_mva].keys())[0]
            for bjet_wp in self.bjet_wp:
                btag_WP = getBTagMVACut(mva_name=bjet_mva,
                                        mva_wp=bjet_wp,
                                        year=self.year[dataset_name][0])
                bJetCondition = base_pt_eta_cut & (jets[btag_mva_column] >= btag_WP)
                jets[f"{bjet_mva}_is{bjet_wp}"] = bJetCondition

        # adding selected jets to events to be used in ctagging SF calculation
        events["sel_jets"] = jets
        n_jets = ak.num(jets)
        Njets2p5 = ak.num(jets[(jets.pt > 30) & (numpy.abs(jets.eta) < 2.5)])

        # Add jets
        jet_indices = [0, 1, 2, 3, 4, 5]
        jet_collection = {}
        for i in jet_indices:
            jet_collection[f"J{i}_pt"] = choose_jet(jets.pt, i, -999.0)
            jet_collection[f"J{i}_eta"] = choose_jet(jets.eta, i, -999.0)
            jet_collection[f"J{i}_phi"] = choose_jet(jets.phi, i, -999.0)
            jet_collection[f"J{i}_mass"] = choose_jet(jets.mass, i, -999.0)
            jet_collection[f"J{i}_charge"] = choose_jet(jets.charge, i, -999.0)
            jet_collection[f"J{i}_nConstituents"] = choose_jet(jets.nConstituents, i, -999.0)
            for btag_key in jets.fields:
                if btag_key.startswith("btag"):
                    jet_collection[f"J{i}_{btag_key}"] = choose_jet(jets[btag_key], i, -999.0)
            for bjet_mva in self.bjet_mva:
                for bjet_wp in self.bjet_wp:
                    jet_collection[f"J{i}_{bjet_mva}_is{bjet_wp}"] = choose_jet(jets[f"{bjet_mva}_is{bjet_wp}"], i, -999)

        # Add Ht (scalar sum of jet Et)
        jet_Et = numpy.sqrt(jets.pt**2 + jets.mass**2)
        jet_Ht = ak.sum(jet_Et, axis=1)
        jet_Ht = ak.fill_none(jet_Ht, -999.0)
        diphotons["HT"] = jet_Ht

        # Add jet variables to diphotons
        for i in jet_indices:
            diphotons[f"J{i}_pt"] = jet_collection[f"J{i}_pt"]
            diphotons[f"J{i}_eta"] = jet_collection[f"J{i}_eta"]
            diphotons[f"J{i}_phi"] = jet_collection[f"J{i}_phi"]
            diphotons[f"J{i}_mass"] = jet_collection[f"J{i}_mass"]
            diphotons[f"J{i}_charge"] = jet_collection[f"J{i}_charge"]
            diphotons[f"J{i}_nConstituents"] = jet_collection[f"J{i}_nConstituents"]
            for btag_key in jet_collection.keys():
                if btag_key.startswith(f"J{i}_btag"):
                    diphotons[btag_key] = jet_collection[btag_key]
            for bjet_mva in self.bjet_mva:
                for bjet_wp in self.bjet_wp:
                    diphotons[f"J{i}_{bjet_mva}_is{bjet_wp}"] = jet_collection[f"J{i}_{bjet_mva}_is{bjet_wp}"]
        diphotons["n_jets"] = n_jets
        diphotons["NJ"] = Njets2p5
        diphotons["n_bjets"] = ak.sum(jets["particleNet_isT"], axis=1)

        # Extract forwardmost selected jet
        eta_sort_idxs = ak.argsort(numpy.abs(jets.eta), ascending=False)
        etasorted_jets = jets[eta_sort_idxs]
        diphotons["JFWD_pt"] = choose_jet(etasorted_jets.pt, 0, -999.0)
        diphotons["JFWD_eta"] = choose_jet(etasorted_jets.eta, 0, -999.0)
        diphotons["JFWD_phi"] = choose_jet(etasorted_jets.phi, 0, -999.0)

        with numpy.errstate(over='ignore', invalid='ignore'):
            first_jet_pz = jet_collection["J0_pt"] * numpy.sinh(jet_collection["J0_eta"])
            first_jet_energy = numpy.sqrt((jet_collection["J0_pt"]**2 * numpy.cosh(jet_collection["J0_eta"])**2) + jet_collection["J0_mass"]**2)

            first_jet_y = 0.5 * numpy.log((first_jet_energy + first_jet_pz) / (first_jet_energy - first_jet_pz))
            first_jet_y = ak.fill_none(first_jet_y, -999)
            first_jet_y = ak.where(numpy.isnan(first_jet_y), -999, first_jet_y)
        diphotons["YJ0"] = first_jet_y

        AbsPhiHJ0 = numpy.abs(jet_collection["J0_phi"] - diphotons["phi"])

        AbsPhiHJ0_pi_array = ak.full_like(AbsPhiHJ0, 2 * numpy.pi)

        # Select the smallest angle
        AbsPhiHJ0 = ak.where(
            AbsPhiHJ0 > numpy.pi,
            AbsPhiHJ0_pi_array - AbsPhiHJ0,
            AbsPhiHJ0
        )
        AbsPhiHJ0 = ak.where(
            AbsPhiHJ0 > 2 * numpy.pi,
            -999,
            ak.where(
                AbsPhiHJ0 < 0,
                -999,
                AbsPhiHJ0
            )
        )
        diphotons["DPhiHJ0"] = AbsPhiHJ0

        AbsYHJ0 = numpy.abs(first_jet_y - diphotons["rapidity"])

        # Set all entries above 500 to -999
        AbsYHJ0 = ak.where(
            AbsYHJ0 > 500,
            -999,
            AbsYHJ0
        )

        diphotons["DYHJ0"] = AbsYHJ0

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
        diphotons["nPVGood"] = events.PV.npvsGood
        diphotons["PVScore"] = events.PV.score
        diphotons["fixedGridRhoAll"] = events.Rho.fixedGridRhoAll
        # Beamspot variables
        diphotons["BeamSpot_sigmaZ"] = events.BeamSpot.sigmaZ
        diphotons["BeamSpot_sigmaZError"] = events.BeamSpot.sigmaZError
        # annotate diphotons with dZ information (difference between z position of GenVtx and PV) as required by flashggfinalfits
        if self.data_kind == "mc":
            diphotons["genWeight"] = events.genWeight
            associated_decay_labels, _ = label_associated_decay(
                events,
                self.associated_decay_config,
                default_label="unclassified",
                raise_on_overlap=True,
                particle_type_map=self.associated_decay_particle_map,
            )
            diphotons["AssociatedDecay"] = associated_decay_labels
            diphotons["dZ"] = events.GenVtx.z - events.PV.z
            # Necessary for differential xsec measurements in final fits ("truth" variables)
            diphotons["HTXS_Higgs_pt"] = events.HTXS.Higgs_pt
            diphotons["HTXS_Higgs_y"] = events.HTXS.Higgs_y
            diphotons["HTXS_njets30"] = events.HTXS.njets30  # Need to clarify if this variable is suitable, does it fulfill abs(eta_j) < 2.5? Probably not
            # Preparation for HTXS measurements later, start with stage 0 to disentangle VH into WH and ZH for final fits
            diphotons["HTXS_stage_0"] = events.HTXS.stage_0
            diphotons["HTXS_stage1_2_cat_pTjet30GeV"] = events.HTXS.stage1_2_cat_pTjet30GeV
            diphotons["HTXS_stage1_2_fine_cat_pTjet30GeV"] = events.HTXS.stage1_2_fine_cat_pTjet30GeV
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
            selected = events[selection_mask]
            weights, weight_columns = self.event_weights(
                selected,
                original_diphotons[selection_mask],
                electrons=sel_electrons[selection_mask],
                muons=sel_muons[selection_mask],
                taus=sel_taus[selection_mask],
            )
            diphotons["bTagWeight"] = weights.partial_weight(include=["bTagSF"])

            diphotons["weight"] = weights.weight()
            diphotons["weight_central"] = weights.weight() / events["genWeight"][selection_mask]

            self.custom_accumulator = graphed.apply(_custom_accumulator, presel, _htxs_inputs(selected))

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

    def process_extra(self, events: ak.Array) -> ak.Array:
        return events, {}

    def postprocess(self, accumulant: Dict[Any, Any]) -> Any:
        pass
