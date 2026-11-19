import os
from dataclasses import dataclass
from urllib.parse import quote

from higgs_dna.workflows.pipeline import Pipeline
from higgs_dna.selections.photon_selections import photon_preselection
from higgs_dna.utils.dumping_utils import diphoton_list_to_pandas, dump_pandas
from higgs_dna.utils.misc_utils import trigger_match, delta_r_with_ScEta
from higgs_dna.tools.SC_eta import add_photon_SC_eta
from higgs_dna.tools.flow_corrections import apply_flow_corrections_to_photons
from higgs_dna.tools.EcalBadCalibCrystal_events import remove_EcalBadCalibCrystal_events
from higgs_dna.tools.sigma_m_tools import compute_sigma_m
from typing import Any, Dict, List, Optional
import awkward as ak
import logging

import numpy

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TagAndProbeParquet:
    """HiggsDNA's tag-and-probe pandas part, built from one part of the candidate record."""

    prefixes: Dict[str, str]
    output_format: str
    is_mc: bool

    def __call__(self, tnp_candidates, destination: str, metadata) -> None:
        df = diphoton_list_to_pandas(self, tnp_candidates)

        # since we annotated the photons with event variables, these exist now for tag and probe. This concerns weights as well as nPV and fixedGridRhoAll Remove:
        if self.is_mc:
            df["weight_no_pu"] = df["tag_weight"]

            # dropping the nominal and varitation weights
            df.drop(["tag_weight", "probe_weight"], axis=1, inplace=True)

        df["nPV"] = df["tag_nPV"]
        df.drop(["tag_nPV", "probe_nPV"], axis=1, inplace=True)
        df["fixedGridRhoAll"] = df["tag_fixedGridRhoAll"]
        df.drop(
            ["tag_fixedGridRhoAll", "probe_fixedGridRhoAll"],
            axis=1,
            inplace=True,
        )
        dump_pandas(self, df, os.path.basename(destination), os.path.dirname(destination))


@dataclass(frozen=True)
class CoffeaKeyName:
    """HiggsDNA's tag-and-probe part name: coffea's partition key with "/" replaced by "_"."""

    uuids: Dict[str, str]
    output_format: str

    def __call__(self, partition) -> str:
        key = "/".join(quote(x, safe="") for x in (self.uuids[partition.uri], partition.tree, f"{partition.entry_start}-{partition.entry_stop}"))
        return key.replace("/", "_") + "." + self.output_format


class TagAndProbeProcessor(Pipeline):
    #: only the photons are varied
    jerc_collections = ()

    def __init__(
        self,
        metaconditions: Dict[str, Any],
        systematics: Dict[str, List[Any]] = None,
        corrections: Optional[Dict[str, List[str]]] = None,
        apply_trigger: bool = False,
        output_location: Optional[str] = None,
        taggers: Optional[List[Any]] = None,
        nano_version: int = None,
        bTagEffFileName: Optional[str] = None,
        trigger_group: str = ".*SingleEle.*",
        analysis: str = "tagAndProbe",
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
            trigger_group=".*SingleEle.*",
            analysis="tagAndProbe",
            applyCQR=applyCQR,
            skipJetVetoMap=False,
            year=year if year is not None else {},
            fiducialCuts=fiducialCuts,
            doDeco=doDeco,
            Smear_sigma_m=Smear_sigma_m,
            doFlow_corrections=doFlow_corrections,
            validate_with_electrons=validate_with_electrons,
            output_format=output_format
        )

        self.prefixes = {"tag": "tag", "probe": "probe"}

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

        events = self.apply_object_corrections(events)

        # HiggsDNA's weight functions read these photons (before the flow corrections and the systematics)
        corrected_photons = original_photons = events.Photon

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

        # from here on events.Photon carries the photon systematics
        events = self.vary_objects(events, {"Photon": original_photons})
        photons = events.Photon

        if self.chained_quantile is not None:
            photons = self.chained_quantile.apply(photons, events)

        # recompute photonid_mva on the fly
        if self.photonid_mva_EB and self.photonid_mva_EE:
            photons = self.add_photonid_mva(photons, events)

        # photon preselection
        photons = photon_preselection(
            self, photons, events, electron_veto=False, revert_electron_veto=True, year=self.year[dataset_name][0]
        )

        if self.data_kind == "mc":
            # TODO: add weight systs and corrections! (if needed)
            # need to annotate the photons already here with a weight since later, each photon can be tag and probe and this changes the length of the array
            photons["weight"] = events["genWeight"]
            # keep only photons matched to gen e+ or e-
            photons = photons[photons.genPartFlav == 11]

        # other event related variables need to be added before the tag&probe combination
        # nPV just for validation of pileup reweighting
        photons["nPV"] = events.PV.npvs
        photons["fixedGridRhoAll"] = events.Rho.fixedGridRhoAll
        # Beamspot variables
        photons["BeamSpot_sigmaZ"] = events.BeamSpot.sigmaZ
        photons["BeamSpot_sigmaZError"] = events.BeamSpot.sigmaZError

        # TODO: HLT matching for data

        # double the number of diphoton candidates (each item in the pair can be both a tag and a probe)
        tnp = ak.combinations(photons, 2, fields=["tag", "probe"])
        pnt = ak.combinations(photons, 2, fields=["probe", "tag"])
        tnp_candidates = ak.concatenate([tnp, pnt], axis=1)

        # Ensure gen matching in MC for origin from gamma star Z (equivalent when it comes to PDG ID assigment in CMS MC)
        # This means a) parent of tag and probe is the same b) parent is a Z
        if self.data_kind == "mc":
            logger.info("Matching to Z boson")
            mask = (tnp_candidates.tag.matched_gen.distinctParentIdxG == tnp_candidates.probe.matched_gen.distinctParentIdxG) & (tnp_candidates.tag.matched_gen.distinctParent.pdgId == 23) & (tnp_candidates.probe.matched_gen.distinctParent.pdgId == 23)
            tnp_candidates = tnp_candidates[ak.fill_none(mask, False)]

        # add ScEta to the matched electrons of the tags
        matched_electrons_tags = tnp_candidates.tag.matched_electron
        matched_electrons_tags["ScEta"] = matched_electrons_tags.eta + matched_electrons_tags.deltaEtaSC

        # check that the e+/e- matched to tag and probe are not the same particle
        if self.data_kind == "mc":
            tnp_candidates = tnp_candidates[
                tnp_candidates.tag.genPartIdx != tnp_candidates.probe.genPartIdx
            ]

        # imply trigger threshold from year
        year = self.year[dataset_name][0]
        if "2016" in year:
            trigger_pt = 27
        elif "2017" in year or "2018" in year:
            trigger_pt = 32
        else:
            trigger_pt = 30

        # find out if we're running on EGMNano samples. If so, filterbit for Ele*_WPTight_Gsf is 12, otherwise 1
        try:
            eledoc = [x for x in events.TrigObj.filterBits.__doc__.split(";") if "for Electron" in x][0]
        except IndexError:
            eledoc = ""

        filterbit = 12 if "1e WPTight L1T match" in eledoc else 1

        # tag selections
        tag_mask = (
            (tnp_candidates.tag.pt > 40)
            & (tnp_candidates.tag.electronIdx != -1)
            & (tnp_candidates.tag.pixelSeed)
            & (
                tnp_candidates.tag.pfChargedIsoPFPV < 20
            )  # was: (tnp_candidates.tag.chargedHadronIso < 20)
            & (
                tnp_candidates.tag.pfChargedIsoPFPV / tnp_candidates.tag.pt < 0.3
            )  # was: (tnp_candidates.tag.chargedHadronIso / tnp_candidates.tag.pt < 0.3)
            & (
                trigger_match(
                    matched_electrons_tags, events.TrigObj, pdgid=11, pt=trigger_pt, filterbit=filterbit, metric=delta_r_with_ScEta, dr=0.1
                )
            )  # match tag with an HLT Ele30 object
        )

        # No selection on the probe to not bias it!

        # apply selections
        tnp_candidates = tnp_candidates[tag_mask]

        # Since the Weights object accepts only flat masks, the tag and probe mask is flattened
        flat_tag_and_probe_mask = ak.any(tag_mask, axis=1)

        # the weights are per event: each event's weight is repeated over its tag-and-probe candidates
        candidates_per_event = tnp_candidates[flat_tag_and_probe_mask]

        # candidates need to be flattened since we have each photon as a tag and probe, otherwise it can't be exported to numpy
        tnp_candidates = ak.flatten(tnp_candidates)

        # performing the weight corrections after the preselctions
        if self.data_kind == "mc":
            weights, _ = self.event_weights(events[flat_tag_and_probe_mask], corrected_photons[flat_tag_and_probe_mask])

        # Compute and store the different variations of sigma_m_over_m
        tnp_candidates = compute_sigma_m(tnp_candidates, processor='tnp', flow_corrections=self.doFlow_corrections, smear=self.Smear_sigma_m, IsData=(self.data_kind == "data"))

        # Adding the tagandprobe pair mass. Based on the expression provided here for a massless pair of particles -> (https://en.wikipedia.org/wiki/Invariant_mass)
        tnp_candidates["mass"] = numpy.sqrt(2 * tnp_candidates["tag"].pt * tnp_candidates["probe"].pt * (numpy.cosh(tnp_candidates["tag"].eta - tnp_candidates["probe"].eta) - numpy.cos(tnp_candidates["tag"].phi - tnp_candidates["probe"].phi)))

        if self.data_kind == "mc":
            def repeat(weight):  # numpy.repeat(weight, n_event_tnp_cand)
                return ak.flatten(ak.broadcast_arrays(weight, candidates_per_event.tag.pt)[0])

            # HiggsDNA stores the variations in every part: its do_variation is set on nominal and never reset
            if len(weights.variations):
                logger.info(
                    "Adding systematic weight variations to nominal output file."
                )
            for modifier in weights.variations:
                tnp_candidates["weight_" + modifier] = repeat(weights.weight(modifier))

            # storing the central weights
            tnp_candidates["weight_central"] = repeat(weights.weight() / events[flat_tag_and_probe_mask].genWeight)
            # generated weights * other weights (pile up, SF, etc ...)
            tnp_candidates["weight"] = repeat(weights.weight())

        return self.finish(tnp_candidates, context=events)

    @property
    def part_codec(self):
        return TagAndProbeParquet(self.prefixes, self.output_format, self.data_kind == "mc")

    def part_name(self):
        return CoffeaKeyName(self.part_uuids, self.output_format)

    def part_metadata(self, part, label: str, modifiers) -> Dict[str, Any]:
        return {}

    def output(self, values: Dict[str, Any]) -> Any:
        return {}

    def process_extra(self, events: ak.Array) -> ak.Array:
        return events, {}

    def postprocess(self, accumulant: Dict[Any, Any]) -> Any:
        pass
