import logging
from functools import partial

import awkward as ak
import graphed
from graphed.systematics import nominal
import numba
import numpy as np
import vector

vector.register_awkward()


def choose_jet(jets_variable, n, fill_value):
    """
    this helper function is used to create flat jets from a jagged collection,
    parameters:
    * jet_variable: (ak array) selected variable from the jet collection
    * n: (int) nth jet to be selected
    * fill_value: (float) value with wich to fill the padded none.
    """
    leading_jets_variable = jets_variable[
        ak.local_index(jets_variable) == n
    ]
    leading_jets_variable = ak.pad_none(
        leading_jets_variable, 1
    )
    leading_jets_variable = ak.flatten(
        ak.fill_none(leading_jets_variable, fill_value)
    )
    return leading_jets_variable


def pad_jagged_to_length(jagged_array, target_length, fill_value=1.0):
    """
    Pad the inner (axis=1) lists of a jagged array up to ``target_length`` entries per event.

    Some LHE-weight collections (e.g. LHEPdfWeight/LHEScaleWeight) have a per-event
    length that varies across samples (e.g. light-quark associated ddH/uuH/ssH samples
    carry fewer PDF replicas than the main signal samples). Padded entries default to
    1.0, i.e. identical to the central/nominal weight, so they don't add spread to any
    envelope computed from this array. No-op if the array already has >= target_length
    entries per event.
    """
    pad = partial(_pad_chunk, target_length=target_length, fill_value=fill_value)
    output_type = None
    if is_deferred(jagged_array):
        # upstream's dtype is the chunk's (as-is float32, padded float64); the first rows decide it for the dataset,
        # and a chunk that disagrees raises the output-type check
        first = as_nominal(jagged_array)
        head = graphed.head(first, 1)  # each widening round re-runs the operand's selection
        # head widens to the data's end, so an empty head means every chunk is empty (to_regular gives size 0 there)
        width = int(ak.max(ak.num(head, axis=1))) if len(head) > 0 else 0
        reaches = width >= target_length
        empty = _length_zero(first, width)
        output_type = (empty if reaches else pad(empty)).type.content
    return per_chunk(pad, jagged_array, output_type=output_type)


def _pad_chunk(jagged_array, target_length, fill_value):
    n_current = ak.num(jagged_array, axis=1)
    max_current = int(ak.max(n_current)) if len(jagged_array) > 0 else 0
    if max_current >= target_length:
        return jagged_array
    padded = ak.pad_none(jagged_array, target_length, axis=1)
    return ak.fill_none(padded, fill_value)


def _log_tau_jc(logger, name, i, energy, pz, tau_jc):
    logger.debug(f"{name}: Jet {i}: Energy={energy}, Pz={pz}, TauJC={tau_jc}")
    return tau_jc


def debug_tau_jc(logger, name, i, energy, pz, tau_jc):
    """``tau_jc``, passed through HiggsDNA's per-jet debug line per chunk when ``logger`` is at DEBUG (the line prints the chunk's values)."""
    if not logger.isEnabledFor(logging.DEBUG):
        return tau_jc
    return per_chunk(partial(_log_tau_jc, logger, name, i), energy, pz, tau_jc, output_type=str(as_nominal(tau_jc).type.content))


def max_over_jets(tau_jc_list):
    """``ak.max(ak.Array(tau_jc_list), axis=0)`` without forcing values: max skips NaN, so the fold starts from -inf."""
    tau_jc = ak.full_like(tau_jc_list[0], -np.inf)
    for value in tau_jc_list:
        tau_jc = ak.where(value > tau_jc, value, tau_jc)
    return tau_jc


def rapidity_from_pt_eta_mass(pt, eta, mass, fill_value=-999.0):
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        pz = pt * np.sinh(eta)
        pz = ak.where(eta == fill_value, fill_value, pz)
        energy = np.sqrt((pt**2 * np.cosh(eta)**2) + mass**2)
        rapidity = 0.5 * np.log((energy + pz) / (energy - pz))

    rapidity = ak.fill_none(rapidity, fill_value)
    rapidity = ak.where(np.isnan(rapidity), fill_value, rapidity)
    rapidity = ak.where(np.isinf(rapidity), fill_value, rapidity)
    rapidity = ak.where(eta == fill_value, fill_value, rapidity)
    return rapidity


def add_pnet_prob(
    self,
    jets: ak.highlevel.Array
):
    """
    this helper function is used to add to the jets from the probability of PNet
    calculated starting from the standard scores contained in the JetMET nAODs
    """

    jet_pn_b = jets.particleNetAK4_B

    jet_pn_c = jets.particleNetAK4_CvsL * (1 - jet_pn_b)

    # Use ak.where to constrain the values within [0, 1]
    pn_uds_base = ak.ones_like(jet_pn_b) - jet_pn_b - jet_pn_c
    pn_uds_clipped = ak.where(pn_uds_base < 0, 0, ak.where(pn_uds_base > 1, 1, pn_uds_base))
    jet_pn_uds = pn_uds_clipped * jets.particleNetAK4_QvsG
    jet_pn_uds = ak.where(
        (jets.particleNetAK4_QvsG >= 0) & (jets.particleNetAK4_QvsG < 1),
        jet_pn_uds,
        -1
    )

    jet_pn_g_base = ak.ones_like(jet_pn_b) - jet_pn_b - jet_pn_c - jet_pn_uds
    jet_pn_g = ak.where(jet_pn_g_base < 0, 0, ak.where(jet_pn_g_base > 1, 1, jet_pn_g_base))
    jet_pn_g = ak.where(
        (jets.particleNetAK4_QvsG >= 0) & (jets.particleNetAK4_QvsG < 1),
        jet_pn_g,
        -1
    )

    jet_pn_b_plus_c = ak.where(jet_pn_b >= 0, jet_pn_b + jet_pn_c, -1)
    jet_pn_b_vs_c = ak.where(jet_pn_b >= 0, 1 - jets.particleNetAK4_CvsB, -1)

    jets["pn_b"] = jet_pn_b
    jets["pn_c"] = jet_pn_c
    jets["pn_uds"] = jet_pn_uds
    jets["pn_g"] = jet_pn_g
    jets["pn_b_plus_c"] = jet_pn_b_plus_c
    jets["pn_b_vs_c"] = jet_pn_b_vs_c

    return jets


def add_upart_prob(
    self,
    jets: ak.highlevel.Array
):
    """
    this helper function is used to add to the discriminators BvC and B+C
    calculated starting from the standard UParT scores in the nAODs v15
    """

    upart_B = jets.UParTAK4_B
    upart_SvUDG = jets.UParTAK4_SvUDG
    prob_udg = jets.UParTAK4_UDG
    upart_CvL = jets.UParTAK4_CvsL
    upart_CvB = jets.UParTAK4_CvsB
    prob_s = ak.where(
        upart_B < 0,
        -1,
        upart_SvUDG * prob_udg / (1.0 - upart_SvUDG),
    )
    prob_c = ak.where(
        upart_B < 0,
        -1,
        upart_CvL * (prob_s + prob_udg) / (1 - upart_CvL)
    )
    prob_b = ak.where(
        upart_B < 0,
        -1,
        (1 - upart_CvB) * prob_c / (upart_CvB)
    )

    jet_upart_b_plus_c = ak.where(
        upart_B < 0,
        -1,
        (prob_b + prob_c) / (prob_b + prob_c + prob_s + prob_udg)
    )
    jet_upart_b_vs_c = ak.where(
        upart_B < 0,
        -1,
        (1 - upart_CvB)
    )

    jets["upart_b_plus_c"] = jet_upart_b_plus_c
    jets["upart_b_vs_c"] = jet_upart_b_vs_c

    return jets


def add_noPIDupart_prob(
    self,
    jets: ak.highlevel.Array
):
    """
    this helper function is used to add to the discriminators BvC and B+C
    calculated starting from the custom NOPIDUParT scores in nAODs v15
    """

    NoPIDParTAK4probb = jets.NoPIDParTAK4probb
    NoPIDParTAK4probbb = jets.NoPIDParTAK4probbb
    NoPIDParTAK4probc = jets.NoPIDParTAK4probc
    NoPIDParTAK4probcc = jets.NoPIDParTAK4probcc
    NoPIDParTAK4probg = jets.NoPIDParTAK4probg
    NoPIDParTAK4probs = jets.NoPIDParTAK4probs
    NoPIDParTAK4probud = jets.NoPIDParTAK4probud

    NoPIDupart_b_plus_c = ak.where(
        NoPIDParTAK4probb < 0,
        -1,
        (
            NoPIDParTAK4probb + NoPIDParTAK4probbb + NoPIDParTAK4probc + NoPIDParTAK4probcc
        )
        / (
            NoPIDParTAK4probb + NoPIDParTAK4probbb + NoPIDParTAK4probc + NoPIDParTAK4probcc + NoPIDParTAK4probs + NoPIDParTAK4probud + NoPIDParTAK4probg
        )
    )
    NoPIDupart_b_vs_c = ak.where(
        NoPIDParTAK4probb < 0,
        -1,
        (NoPIDParTAK4probb + NoPIDParTAK4probbb) / (NoPIDParTAK4probb + NoPIDParTAK4probbb + NoPIDParTAK4probc + NoPIDParTAK4probcc)
    )

    jets["NoPIDupart_b_plus_c"] = NoPIDupart_b_plus_c
    jets["NoPIDupart_b_vs_c"] = NoPIDupart_b_vs_c

    return jets


def evaluate_ctag_wp(ctag_wps, nth_jet_b_plus_c, nth_jet_b_vs_c):
    """ParticleNetAK4/UParTAK4 -- exclusive b- and c-tagging categories
    5x: b-tagged; 5x: c-tagged; 0: light

    Returns
    -------
    wp: ak.Array
        working point category for each jet (-1 for invalid scores)
    """
    wp = ak.ones_like(nth_jet_b_plus_c) * -1  # Initialize with -1 for invalid scores
    for wp_cfg in ctag_wps:
        wp_ids = ak.ones_like(nth_jet_b_plus_c) * wp_cfg[0]
        wp = ak.where(
            (wp_cfg[1][0] < nth_jet_b_plus_c) & (nth_jet_b_plus_c <= wp_cfg[1][1]) & (wp_cfg[2][0] < nth_jet_b_vs_c) & (nth_jet_b_vs_c <= wp_cfg[2][1]),
            wp_ids,
            wp
        )

    return wp


def evaluate_btag_sf_eff_multiwp(variation, wp, flat_jet_hFlav, flat_jet_eta, flat_jet_pt, jet_counts, sf_evaluator, eff_evaluator, dataset_name):
    """Evaluate the b-tagging scale factor and efficiency for each jet in multi-WP case"""
    sf = ak.unflatten(
        sf_evaluator.evaluate(
            variation,
            wp,
            flat_jet_hFlav,
            flat_jet_eta,
            flat_jet_pt,
        ),
        jet_counts
    )
    eff = ak.unflatten(
        eff_evaluator.evaluate(
            dataset_name,
            wp,
            flat_jet_hFlav,
            flat_jet_pt
        ),
        jet_counts
    )
    return sf, eff


def compute_btag_multiwp(jets_by_region, _sf_pass, _sf_fail, _btagEff_pass, _btagEff_fail, is_central):
    """Compute the b-tagging weight for light/heavy jets in the multiwp case"""
    w_btag_partial = None

    for key in jets_by_region:
        wp_pass, wp_fail = key
        if wp_pass is not None and wp_fail is not None:
            # jets in (J, J+1): use multi-WP formula
            numerator = _sf_pass[key] * _btagEff_pass[key] - _sf_fail[key] * _btagEff_fail[key]
            denominator = _btagEff_pass[key] - _btagEff_fail[key]
            # SF = 1 when eff_pass == eff_fail (degenerate bin, e.g. both 0 in empty high-pT bins)
            term = ak.where(denominator == 0, 1.0, numerator / denominator)
            # SF = 1 for unphysical cases (numerator < 0): https://btv-wiki.docs.cern.ch/PerformanceCalibration/fixedWPSFRecommendations/
            term = ak.where(numerator < 0, 1.0, term)
        elif wp_pass is not None:
            # region e.g. (T, None)
            term = _sf_pass[key]
        else:
            # region e.g. (None, L)
            numerator = 1 - _sf_fail[key] * _btagEff_fail[key]
            denominator = 1 - _btagEff_fail[key]
            # SF = 1 when eff_L == 1.0 (all jets tagged in this MC bin, denominator = 0)
            term = ak.where(denominator == 0, 1.0, numerator / denominator)

        term_prod = ak.prod(term, axis=1)

        if w_btag_partial is None:
            w_btag_partial = term_prod
        else:
            w_btag_partial = w_btag_partial * term_prod

    return w_btag_partial


@numba.vectorize(
    [
        numba.float32(numba.float32, numba.float32),
        numba.float64(numba.float64, numba.float64),
    ]
)
def delta_phi(a, b):
    """Compute difference in angle given two angles a and b

    Returns a value within [-pi, pi)
    """
    return (a - b + np.pi) % (2 * np.pi) - np.pi


@numba.vectorize(
    [
        numba.float32(numba.float32, numba.float32, numba.float32, numba.float32),
        numba.float64(numba.float64, numba.float64, numba.float64, numba.float64),
    ]
)
def delta_r(eta1, phi1, eta2, phi2):
    r"""Distance in (eta,phi) plane given two pairs of (eta,phi)

    :math:`\sqrt{\Delta\eta^2 + \Delta\phi^2}`
    """
    deta = eta1 - eta2
    dphi = delta_phi(phi1, phi2)
    return np.hypot(deta, dphi)


def delta_r_with_ScEta(a, b):
    """Distance in (eta,phi) plane between two objects using `ScEta` insetad of `eta`"""
    # graphed records only its own ufuncs
    args = (a.ScEta, a.phi, b.eta, b.phi)
    return per_chunk(delta_r, *args, output_type=zero_type(delta_r, *args))


def trigger_match(
        offline_objects, trigobjs, pdgid, pt, filterbit, metric=lambda a, b: a.delta_r(b), dr=0.1
):
    """
    Matches offline objects  with online trigger objects using dR < dr criterion
    The filterbit corresponds to the trigger we want our offline objects to have fired
    """
    pass_pt = trigobjs.pt > pt
    pass_id = abs(trigobjs.id) == pdgid
    pass_filterbit = (trigobjs.filterBits & (0x1 << filterbit)) != 0
    trigger_cands = trigobjs[pass_pt & pass_id & pass_filterbit]
    delta_r = offline_objects.metric_table(trigger_cands, metric=metric)
    pass_delta_r = delta_r < dr
    n_of_trigger_matches = ak.sum(pass_delta_r, axis=2)
    trig_matched_locs = n_of_trigger_matches >= 1

    return trig_matched_locs


def DPhiV1V2(vec1, vec2):
    """
    Compute the generalized azimuthal angle difference Δφ between two objects
    based on their transverse directions and spatial separation.

    This observable captures the relative azimuthal orientation of two objects
    and can be used to study symmetries and angular correlations in a variety
    of systems.

    The definition used is:

        Δφ = sign_factor * arccos(vt1_hat ⋅ vt2_hat)

    where:

        sign_factor = sign((vt1_hat × vt2_hat) ⋅ z_hat) * sign((v1 - v2) ⋅ z_hat)

    Parameters:
        v1 (np.ndarray): 3D vector representing the position or momentum of the first object.
        v2 (np.ndarray): 3D vector representing the position or momentum of the second object.
        vt1_hat (np.ndarray): Unit vector representing the transverse component of the first object.
        vt2_hat (np.ndarray): Unit vector representing the transverse component of the second object.
        z_hat (np.ndarray): Unit vector defining the reference z-axis direction.

    Returns:
        float: The permutation invariant azimuthal angle difference Δφ in radians.

    Notes:
        - This definition is frame-independent as long as the transverse plane and z-axis are consistently defined.
        - Useful in contexts involving angular distributions, symmetry studies, and CP-violation-sensitive observables.
    """
    # Extract 3D direction vectors
    j1dir = ak.zip({"x": vec1.px, "y": vec1.py, "z": vec1.pz}, with_name="Vector3D")
    j2dir = ak.zip({"x": vec2.px, "y": vec2.py, "z": vec2.pz}, with_name="Vector3D")

    # Project to transverse plane (z = 0)
    jt1 = ak.zip({"x": vec1.px, "y": vec1.py, "z": ak.zeros_like(vec1.px)}, with_name="Vector3D")
    jt2 = ak.zip({"x": vec2.px, "y": vec2.py, "z": ak.zeros_like(vec2.px)}, with_name="Vector3D")

    # Normalize transverse vectors
    jt1_unit = jt1.unit()
    jt2_unit = jt2.unit()

    # z-axis unit vector
    z = ak.zip({
        "x": ak.zeros_like(vec1.px),
        "y": ak.zeros_like(vec1.px),
        "z": ak.ones_like(vec1.px),
    }, with_name="Vector3D")

    # Sign from cross and difference
    cross_sign = ak.where(jt1_unit.cross(jt2_unit).dot(z) > 0, 1.0, ak.where(jt1_unit.cross(jt2_unit).dot(z) <= 0, -1.0, 0.0))

    diff_sign = ak.where((j1dir - j2dir).dot(z) > 0, 1.0, ak.where((j1dir - j2dir).dot(z) <= 0, -1.0, 0.0))

    # Dot product
    dot = np.clip(jt1_unit.dot(jt2_unit), -1.0, 1.0)

    # Valid range for acos is [-1, 1]
    jt1_mag = np.hypot(vec1.px, vec1.py)
    jt2_mag = np.hypot(vec2.px, vec2.py)

    valid = (dot >= -1.0) & (dot <= 1.0) & (jt1_mag > 0) & (jt2_mag > 0) & (vec1.pt > 0) & (vec2.pt > 0)

    # Compute acos only for valid entries
    with np.errstate(over='ignore', invalid='ignore'):
        dphi = ak.where(valid, np.arccos(dot) * diff_sign * cross_sign, -999.0)

    return dphi


def infer_nano_version(events):
    """
    Infer the nano version based on which fields appear.

    Versions and their “first-appearance” conditions:
      v10: "etaWidth" in events.Photon.fields
      v11: "mvaMuID" in events.Muon.fields
      v12: "btagPNetB" in events.Jet.fields
      v13: "superclusterEta" in events.Photon.fields
      v14: "btagUParTAK4B" in events.Jet.fields
      v15: "globalParT3_QCD" in events.FatJet.fields

    Each of these fields, once introduced, remains in all subsequent versions.
    """
    # v15 and above
    if "globalParT3_QCD" in events.FatJet.fields:
        return 15
    # v14 and above
    if "btagUParTAK4B" in events.Jet.fields:
        return 14
    # v13 and above
    if "superclusterEta" in events.Photon.fields:
        return 13
    # v12 and above
    if "btagPNetB" in events.Jet.fields:
        return 12
    # v11 and above
    if "mvaMuID" in events.Muon.fields:
        return 11
    # v10 and above
    if "etaWidth" in events.Photon.fields:
        return 10
    else:
        return None


def is_deferred(x):
    return isinstance(x, (graphed.Array, graphed.Varied))


def per_chunk(fn, *args, output_type, name=None):
    """``fn`` once per partition over deferred operands; eager (coffea) callers hold the whole chunk and call it directly."""
    if any(is_deferred(a) for a in args):
        return graphed.apply(fn, *args, name=name, output_type=output_type)
    return fn(*args)


def zero_type(fn, *args):
    """The type ``fn`` gives on length-zero operands of ``args``' recorded types; None when no operand is deferred."""
    if any(is_deferred(a) for a in args):
        return fn(*map(_length_zero, args)).type.content
    return None


def _length_zero(x, size=None):
    # from the recorded form, not a read: graphed's type check is sensitive to parameter order, which head can reorder
    t = x.type.content
    if isinstance(t, ak.types.RegularType) and not isinstance(t.size, int):  # to_regular: the size is the data's
        t = ak.types.RegularType(t.content, size, parameters=t.parameters)
    return ak.Array(ak.forms.from_type(t).length_zero_array())


def as_nominal(x):
    """A deferred operand's nominal member (the operand itself when it is not varied)."""
    return x if isinstance(x, graphed.Array) else nominal(x)
