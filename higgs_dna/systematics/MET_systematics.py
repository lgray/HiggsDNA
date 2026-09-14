from functools import lru_cache
from pathlib import Path

import awkward as ak
import correctionlib
import numpy as np

from coffea.jetmet_tools import CorrectedMETFactory, CorrectionLibJEC
from coffea.jetmet_tools.CorrectedMETFactory import corrected_polar_met

from higgs_dna.systematics.jet_systematics_json import (
    get_jer_correction_set,
    get_jer_tag,
    get_jersmear,
    jer_unmatched_eta_mask,
)


_JME_ROOT = Path(__file__).resolve().parent / "JSONs" / "POG" / "JME"


def propagate_object_corrections_to_met(
    met: ak.Array,
    objects: tuple,
    raw_pt_name: str = "pt_nano",
) -> ak.Array:
    """Propagate already-computed object pT shifts into a MET vector."""
    corrected = met
    for obj in objects:
        corrected = corrected_polar_met(
            met_pt=corrected.pt,
            met_phi=corrected.phi,
            jet_pt=obj.pt,
            jet_phi=obj.phi,
            jet_pt_orig=getattr(obj, raw_pt_name),
        )
    return corrected


def add_met_vector_shift(met, dx, dy):
    px = met.pt * np.cos(met.phi) + dx
    py = met.pt * np.sin(met.phi) + dy
    out = ak.with_field(met, np.hypot(px, py), "pt")
    return ak.with_field(out, np.arctan2(py, px), "phi")


def apply_met_variation_to_type1(nominal_type1, nominal_met, varied_met):
    """Transfer the full Cartesian displacement of a MET variation."""
    nominal_px = nominal_met.pt * np.cos(nominal_met.phi)
    nominal_py = nominal_met.pt * np.sin(nominal_met.phi)
    varied_px = varied_met.pt * np.cos(varied_met.phi)
    varied_py = varied_met.pt * np.sin(varied_met.phi)
    return add_met_vector_shift(
        nominal_type1,
        varied_px - nominal_px,
        varied_py - nominal_py,
    )


def _factory_uncertainty_name(systematic):
    prefix = "JER" if systematic.lower().startswith("jer") else "JES"
    return f"{prefix}_{systematic}"


def get_type1_met_variation(met, variation, jet_names, met_variations):
    """Select a factory branch or transfer a non-jet MET variation."""
    if variation == "nominal":
        return met
    systematic, direction = variation.rsplit("_", 1)
    if systematic in jet_names:
        return met[jet_names[systematic]][direction]
    if systematic == "MET_unclusteredEnergy":
        return met.MET_UnclusteredEnergy[direction]
    if variation in met_variations:
        return apply_met_variation_to_type1(
            met, met_variations["nominal"], met_variations[variation]
        )
    return met


def build_puppimet_variations(
    type1_met, *, events, year, data_kind, factory_names,
    nano_met_variations, correction_names, systematic_names,
):
    """Build MET branches after Type-1 and optional XY correction."""
    apply_xy = "MET_XY" in correction_names
    vary_xy = "MET_XY" in systematic_names
    if vary_xy and not apply_xy:
        raise ValueError("MET_XY systematics require MET_XY in corrections")

    sources = list(factory_names)
    if "MET_unclusteredEnergy" in systematic_names:
        sources.append("MET_unclusteredEnergy")
    names = dict.fromkeys([
        "nominal", *nano_met_variations,
        *(f"{source}_{direction}" for source in sources for direction in ("up", "down")),
    ])
    variations = {
        name: get_type1_met_variation(type1_met, name, factory_names, nano_met_variations)
        for name in names
    }
    if apply_xy:
        variations = {
            name: apply_met_xy_correction(value, events=events, year=year, dtmc=data_kind.upper())
            for name, value in variations.items()
        }
    if vary_xy and data_kind == "mc":
        xy = MET_XY_syst(type1_met, events=events, year=year)
        variations.update({
            f"{source}_{direction}": xy[source][direction]
            for source in xy.fields if source.startswith("MET_XY_stat_")
            for direction in ("up", "down")
        })
    return variations


def _type1_json(year):
    """Find the JME payload matching a HiggsDNA Run-3 year label."""
    try:
        campaign_year = int(year[:4])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Type-1 MET year {year!r}") from exc
    if campaign_year not in range(2022, 2026):
        raise ValueError(f"Type-1 MET is not configured for year {year!r}")

    candidates = sorted(_JME_ROOT.glob(f"{campaign_year}_*/jet_jerc.json.gz"))
    epoch = year[4:]
    if epoch.startswith("pre"):
        marker = epoch.removeprefix("pre").lower()
        candidates = [path for path in candidates if marker not in path.parent.name.lower()]
    elif epoch.startswith("post"):
        marker = epoch.removeprefix("post").lower()
        candidates = [path for path in candidates if marker in path.parent.name.lower()]
    elif epoch:
        raise ValueError(f"Invalid Type-1 MET year {year!r}")

    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one Type-1 JME payload for {year!r}, found {candidates}"
        )
    return candidates[0]


def _correctionlib_jec(cset, key):
    if key in cset.compound:
        return CorrectionLibJEC(cset.compound[key])
    if key in cset:
        return CorrectionLibJEC(cset[key])
    raise KeyError(f"Missing JME correction {key!r}")


def _jec_payload_names(cset, data_kind):
    if data_kind not in {"data", "mc"}:
        raise ValueError(f"Type-1 MET data_kind must be 'data' or 'mc'; got {data_kind!r}")

    marker = f"_{data_kind.upper()}_L1L2L3Res_"
    full_names = [name for name in cset.compound if marker in name]
    if len(full_names) != 1:
        raise KeyError(f"Expected one JME correction containing {marker!r}; found {full_names}")

    full_name = full_names[0]
    prefix, algorithm = full_name.rsplit("_L1L2L3Res_", 1)
    return full_name, f"{prefix}_L1FastJet_{algorithm}", prefix, algorithm


def _jes_payload_name(cset, prefix, algorithm, systematic, splitting):
    if not systematic.startswith("jec_syst_"):
        return None

    source = systematic.removeprefix("jec_syst_")
    if splitting == "regrouped" and not source.startswith("Regrouped_"):
        source = f"Regrouped_{source}"
    candidate = f"{prefix}_{source}_{algorithm}"
    if candidate in cset:
        return candidate

    if splitting is None:
        matches = [
            name
            for name in (
                candidate,
                f"{prefix}_Regrouped_{source}_{algorithm}",
            )
            if name in cset
        ]
        if len(matches) == 1:
            return matches[0]

    raise KeyError(
        f"Cannot resolve a {splitting or 'configured'} JES payload for {systematic!r}"
    )


def _jec_splitting(correction_names):
    modes = {
        mode
        for mode in ("regrouped", "full")
        if any(f"_{mode}_syst" in name for name in correction_names)
    }
    if len(modes) > 1:
        raise ValueError(f"Conflicting JEC systematic splitting modes: {sorted(modes)}")
    return next(iter(modes), None)


def _type1_name_map():
    return {
        "METpt": "pt",
        "METphi": "phi",
        "JetPt": "pt",
        "JetPhi": "phi",
        "JetEta": "eta",
        "JetA": "area",
        "ptRaw": "pt_type1_raw",
        "JetRawFactor": "rawFactor",
        "Rho": "Rho",
        "run": "run",
        "UnClusteredEnergyDeltaX": "_unclust_dx",
        "UnClusteredEnergyDeltaY": "_unclust_dy",
        "RawMETpt": "pt",
        "RawMETphi": "phi",
        "JetMuonSubtrFactor": "muonSubtrFactor",
        "JetMuonSubtrDeltaPhi": "muonSubtrDeltaPhi",
        "JetChEmEF": "chEmEF",
        "JetNeEmEF": "neEmEF",
        "CorrT1JetPt": "rawPt",
        "CorrT1JetPhi": "phi",
        "CorrT1JetEta": "eta",
        "CorrT1JetArea": "area",
        "CorrT1JetMuonSubtrFactor": "muonSubtrFactor",
        "CorrT1JetMuonSubtrDeltaPhi": "muonSubtrDeltaPhi",
        "CorrT1JetEmEF": "EmEF",
        "CorrT1JetJERSmearFactor": "jerSmearFactor",
    }


@lru_cache(maxsize=16)
def _get_type1_met_factory(year, data_kind, jet_systematics, smeared, splitting=None):
    cset = correctionlib.CorrectionSet.from_file(str(_type1_json(year)))
    full_name, l1_name, prefix, algorithm = _jec_payload_names(cset, data_kind)

    jes_uncertainties = {}
    if data_kind == "mc":
        for systematic in jet_systematics:
            name = _jes_payload_name(
                cset, prefix, algorithm, systematic, splitting
            )
            if name is not None:
                jes_uncertainties[_factory_uncertainty_name(systematic)] = (
                    CorrectionLibJEC(cset[name])
                )

    return CorrectedMETFactory(
        _type1_name_map(),
        jec_L1L2L3=_correctionlib_jec(cset, full_name),
        jec_L1=_correctionlib_jec(cset, l1_name),
        jes_uncertainties=jes_uncertainties,
        is_t1_smeared_met=smeared,
    )


def _rho_per_event(events):
    """Rho, tolerating the UL naming convention."""
    try:
        return events.Rho.fixedGridRhoFastjetAll
    except AttributeError:
        # UL datasets have a different naming convention
        return events.fixedGridRhoFastjetAll


def _prepare_type1_jets(events, corrected_jets, nano_jets, jets_dct, jet_systematics):
    jets = ak.with_field(
        corrected_jets,
        nano_jets.pt * (1.0 - nano_jets.rawFactor),
        "pt_type1_raw",
    )
    rho = ak.broadcast_arrays(_rho_per_event(events), jets.pt)[0]
    run = ak.broadcast_arrays(events.run, jets.pt)[0]
    jets = ak.with_field(jets, rho, "Rho")
    jets = ak.with_field(jets, run, "run")
    if "muonSubtrDeltaPhi" not in jets.fields:
        jets = ak.with_field(jets, ak.zeros_like(jets.phi), "muonSubtrDeltaPhi")

    factory_names = {}
    for systematic in jet_systematics:
        up_key = f"{systematic}_up"
        down_key = f"{systematic}_down"
        if up_key not in jets_dct or down_key not in jets_dct:
            raise RuntimeError(f"Missing jet systematic pair {up_key!r}/{down_key!r}")
        factory_name = _factory_uncertainty_name(systematic)
        up = ak.zip({"pt": jets_dct[up_key].pt})
        down = ak.zip({"pt": jets_dct[down_key].pt})
        jets = ak.with_field(
            jets,
            ak.zip({"up": up, "down": down}),
            factory_name,
        )
        factory_names[systematic] = factory_name
    return jets, factory_names


def _prepare_corrt1_jets(events):
    if "CorrT1METJet" not in events.fields:
        return None
    jets = events.CorrT1METJet
    rho = ak.broadcast_arrays(_rho_per_event(events), jets.rawPt)[0]
    run = ak.broadcast_arrays(events.run, jets.rawPt)[0]
    jets = ak.with_field(jets, rho, "Rho")
    jets = ak.with_field(jets, run, "run")
    if "muonSubtrDeltaPhi" not in jets.fields:
        jets = ak.with_field(jets, ak.zeros_like(jets.phi), "muonSubtrDeltaPhi")
    if "EmEF" not in jets.fields:
        if "emEF" in jets.fields:
            em_ef = jets.emEF
        elif "chEmEF" in jets.fields and "neEmEF" in jets.fields:
            em_ef = jets.chEmEF + jets.neEmEF
        else:
            em_ef = ak.zeros_like(jets.rawPt)
        jets = ak.with_field(jets, em_ef, "EmEF")
    return jets


def _attach_corrt1_jer(events, jets, year, full_jec, jer_systematic=None, smeared=True):
    """Attach CorrT1 JER factors, optionally leaving nominal unsmeared."""
    path = _type1_json(year)
    cset = correctionlib.CorrectionSet.from_file(str(path))
    _, _, _, algorithm = _jec_payload_names(cset, "mc")
    jer_tag = get_jer_tag(year)
    ptres_tag = f"{jer_tag}_PtResolution_{algorithm}"
    sf_tag = f"{jer_tag}_ScaleFactor_{algorithm}"
    unc_tag = f"{jer_tag}_SFUncertainty_{algorithm}"
    ceval = get_jer_correction_set(str(path), ptres_tag, sf_tag, unc_tag)

    input_fields = {
        "JetA": "area",
        "JetEta": "eta",
        "JetPhi": "phi",
        "JetPt": "rawPt",
        "Rho": "Rho",
        "run": "run",
    }
    full_inputs = {key: jets[input_fields[key]] for key in full_jec.signature}
    full_pt = jets.rawPt * full_jec.getCorrection(**full_inputs)
    event_id = ak.broadcast_arrays(events.event, jets.rawPt)[0]
    values = {
        "JetPt": full_pt,
        "JetEta": jets.eta,
        "GenPt": ak.full_like(full_pt, -1.0),
        "Rho": jets.Rho,
        "EventID": event_id,
    }
    # CorrT1 jets are unmatched; retain the ordinary-jet JER workaround.
    values["GenPt"] = ak.where(
        jer_unmatched_eta_mask(year, jets.eta, values["GenPt"]),
        full_pt,
        values["GenPt"],
    )
    ptres_inputs = [values[item.name] for item in ceval[ptres_tag].inputs]
    values["JER"] = ceval[ptres_tag].evaluate(*ptres_inputs)
    nominal = ak.ones_like(full_pt)
    if smeared:
        _, nominal = get_jersmear(dict(values), ceval, sf_tag, "nom", unc_tag)
    jets = ak.with_field(jets, nominal, "jerSmearFactor")
    if jer_systematic is None:
        return jets

    _, up = get_jersmear(dict(values), ceval, sf_tag, "up", unc_tag)
    _, down = get_jersmear(dict(values), ceval, sf_tag, "down", unc_tag)
    variants = ak.zip(
        {
            "up": ak.zip({"jerSmearFactor": up}),
            "down": ak.zip({"jerSmearFactor": down}),
        }
    )
    return ak.with_field(jets, variants, _factory_uncertainty_name(jer_systematic))


def build_type1_puppimet(
    events,
    corrected_jets,
    nano_jets,
    jets_dct,
    jet_systematics,
    year,
    data_kind,
    correction_names=(),
):
    """Build Type-1 PuppiMET and return its jet-systematic field mapping."""
    jet_systematics = tuple(jet_systematics)
    smeared = data_kind == "mc" and "pt_jer" in corrected_jets.fields
    jer_systematic = next(
        (name for name in jet_systematics if name.lower().startswith("jer")),
        None,
    )
    if (smeared or jer_systematic is not None) and "pt_jec" not in corrected_jets.fields:
        raise ValueError("Type-1 JER requires the JEC-only pt_jec reference")
    factory = _get_type1_met_factory(
        year,
        data_kind,
        jet_systematics,
        smeared,
        _jec_splitting(correction_names),
    )
    jets, factory_names = _prepare_type1_jets(
        events,
        corrected_jets,
        nano_jets,
        jets_dct,
        jet_systematics,
    )
    if smeared:
        safe_pt = ak.where(jets.pt_jec != 0, jets.pt_jec, 1.0)
        jets = ak.with_field(
            jets, jets.pt_jer / safe_pt, "jet_energy_resolution_correction"
        )
    corrt1 = _prepare_corrt1_jets(events)
    if (smeared or jer_systematic is not None) and corrt1 is not None:
        corrt1 = _attach_corrt1_jer(
            events,
            corrt1,
            year,
            factory.jec_L1L2L3,
            jer_systematic,
            smeared=smeared,
        )

    dx, dy = _unclustered_displacement(events.PuppiMET)
    met = ak.with_field(events.PuppiMET, dx, "_unclust_dx")
    met = ak.with_field(met, dy, "_unclust_dy")
    corrected = factory.build(
        in_MET=met,
        in_corrected_jets=jets,
        in_RawMET=events.RawPuppiMET,
        in_CorrT1METJets=corrt1,
    )
    return corrected, factory_names


@lru_cache(maxsize=16)
def _get_xy_correction(year):
    try:
        campaign_year = int(year[:4])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid MET_XY year {year!r}") from exc
    if campaign_year not in range(2022, 2025):
        raise ValueError(f"MET_XY is only available for 2022-2024; got {year!r}")

    paths = sorted(_type1_json(year).parent.glob("met_xyCorrections*.json.gz"))
    if len(paths) != 1:
        raise FileNotFoundError(
            f"Expected one MET-XY payload for {year!r}, found {paths}"
        )
    cset = correctionlib.CorrectionSet.from_file(str(paths[0]))
    return cset["met_xy_corrections"]


def _evaluate_xy(correction, **values):
    args = []
    variation = values.pop("variation", "nom")
    if variation != "nom":
        values["pt_phi"] += f"_{variation}"
    for item in correction.inputs:
        if item.name not in values:
            raise RuntimeError(f"Unsupported MET-XY input {item.name!r}")
        args.append(values[item.name])
    return correction.evaluate(*args)


def apply_met_xy_correction(met, *, events, year, dtmc=None, variation="nom"):
    correction = _get_xy_correction(year)
    if dtmc is None:
        dtmc = "MC" if hasattr(events, "GenPart") else "DATA"
    common = {
        "met_type": "PuppiMET",
        "dtmc": dtmc,
        "variation": variation,
        "met_pt": np.asarray(ak.to_numpy(met.pt), dtype=np.float64),
        "met_phi": np.asarray(ak.to_numpy(met.phi), dtype=np.float64),
        "npvGood": np.asarray(ak.to_numpy(events.PV.npvsGood), dtype=np.float64),
    }
    pt = _evaluate_xy(correction, pt_phi="pt", **common)
    phi = _evaluate_xy(correction, pt_phi="phi", **common)
    out = ak.with_field(met, pt, "pt")
    return ak.with_field(out, phi, "phi")


def MET_XY(events, year=None):
    """Registered nominal PuppiMET XY correction."""
    return ak.with_field(
        events,
        apply_met_xy_correction(events.PuppiMET, events=events, year=year),
        "PuppiMET",
    )


def MET_XY_syst(ptphi, *, events=None, year=None):
    """Combine DATA and MC variations to produce an up/down pair for each of X and Y."""
    if not hasattr(events, "GenPart"):
        raise ValueError("This looks like data! MET_XY_syst is only for MC")
    common = {
        "events": events,
        "year": year,
    }

    # Get variations for each axis and direction, for both DATA and MC
    nominal = {
        dtmc.lower(): apply_met_xy_correction(
            ptphi,
            **common,
            dtmc=dtmc,
            variation="nom",
        )
        for dtmc in ("MC", "DATA")
    }
    variations = {
        f"{dtmc.lower()}_{axis}{direction}": apply_met_xy_correction(
            ptphi,
            **common,
            dtmc=dtmc,
            variation=f"stat_{axis}{'up' if direction == 'up' else 'dn'}",
        )
        for dtmc in ("MC", "DATA")
        for axis in ("x", "y")
        for direction in ("up", "down")
    }

    # Go back to Cartesian and combine DATA/MC in quadrature for each axis
    def _px_py(met):
        return met.pt * np.cos(met.phi), met.pt * np.sin(met.phi)
    nominal_xy = {
        dtmc: _px_py(value) for dtmc, value in nominal.items()
    }
    sigma = {
        f"{axis}_{direction}": np.hypot(
            _px_py(variations[f"mc_{axis}{direction}"])[i] - nominal_xy["mc"][i],
            _px_py(variations[f"data_{axis}{direction}"])[i] - nominal_xy["data"][i],
        )
        for i, axis in enumerate(("x", "y"))
        for direction in ("up", "down")
    }

    # Get the shifted MET by using these Cartesian displacements
    shifted = {}
    nominal_mc = nominal["mc"]
    zeroes = ak.zeros_like(nominal_mc.pt)
    for axis in ("x", "y"):
        for direction, sign in (("up", +1), ("down", -1)):
            delta = sign * sigma[f"{axis}_{direction}"]
            dx, dy = (delta, zeroes) if axis == "x" else (zeroes, delta)
            shifted[f"{axis}_{direction}"] = add_met_vector_shift(nominal_mc, dx, dy)

    # Form result with up/down pairs for each axis
    result = ak.with_field(
        nominal_mc,
        ak.zip(
            {
                "up": shifted["x_up"],
                "down": shifted["x_down"],
            },
            depth_limit=1,
        ),
        "MET_XY_stat_x",
    )

    return ak.with_field(
        result,
        ak.zip(
            {
                "up": shifted["y_up"],
                "down": shifted["y_down"],
            },
            depth_limit=1,
        ),
        "MET_XY_stat_y",
    )


def _unclustered_displacement(met):
    """
    Cartesian displacement of the unclustered energy variation.

    PuppiMET stores the variations as absolute pt/phi rather than as the
    MetUnclustEnUpDelta{X,Y} pair that PF MET carries, so take the difference
    against the nominal. The factory applies this one vector as +/-. The stored
    down agrees with -up to within nanoAOD float compression (10-bit mantissa;
    the residual scales with the quantisation step), so nothing physical is lost
    by symmetrising.
    """
    return (
        met.ptUnclusteredUp * np.cos(met.phiUnclusteredUp) - met.pt * np.cos(met.phi),
        met.ptUnclusteredUp * np.sin(met.phiUnclusteredUp) - met.pt * np.sin(met.phi),
    )


def MET_syst_Unclustered(ptphi, *, events=None, year=None):
    """Return stored NanoAOD variations; STXS uses the Type-1 factory branches."""
    return ak.zip(
        {
            "pt": ak.concatenate(
                [events.PuppiMET.ptUnclusteredUp[:, None], events.PuppiMET.ptUnclusteredDown[:, None]],
                axis=1,
            ),
            "phi": ak.concatenate(
                [
                    events.PuppiMET.phiUnclusteredUp[:, None],
                    events.PuppiMET.phiUnclusteredDown[:, None],
                ],
                axis=1,
            ),
        },
        depth_limit=1,
    )
