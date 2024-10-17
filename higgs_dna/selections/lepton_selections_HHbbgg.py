from higgs_dna.selections.object_selections import delta_r_mask
import awkward


def select_electrons_HHbbgg(
    self,
    electrons: awkward.highlevel.Array,
    diphotons: awkward.highlevel.Array,
) -> awkward.highlevel.Array:
    pt_cut = electrons.pt > self.electron_pt_threshold

    eta_cut = abs(electrons.eta) < self.electron_max_eta

    if self.el_id_iso_wp == "WP90":
        id_cut = electrons.mvaIso_WP90
    elif self.el_id_iso_wp == "WP80":
        id_cut = electrons.mvaIso_WP80
    elif self.el_id_iso_wp == "loose":
        id_cut = electrons.cutBased >= 2
    # WPL is not supported anymore with the Run 3 electron ID, CMSSW 130X v12 nanoAODs only have WP80 and WP90 options
    # elif self.el_id_iso_wp == "WPL":
    #    id_cut = electrons.mvaIso_WPL
    else:
        id_cut = electrons.pt > 0.

    if (awkward.num(diphotons.pt, axis=0) > 0):
        lead = awkward.zip(
            {
                "pt": diphotons.pho_lead.pt,
                "eta": diphotons.pho_lead.eta,
                "phi": diphotons.pho_lead.phi,
                "mass": diphotons.pho_lead.mass,
                "charge": diphotons.pho_lead.charge,
            }
        )
        lead = awkward.with_name(lead, "PtEtaPhiMCandidate")
        sublead = awkward.zip(
            {
                "pt": diphotons.pho_sublead.pt,
                "eta": diphotons.pho_sublead.eta,
                "phi": diphotons.pho_sublead.phi,
                "mass": diphotons.pho_sublead.mass,
                "charge": diphotons.pho_sublead.charge,
            }
        )
        sublead = awkward.with_name(sublead, "PtEtaPhiMCandidate")
        dr_pho_lead_cut = delta_r_mask(electrons, lead, self.el_pho_min_dr)
        dr_pho_sublead_cut = delta_r_mask(electrons, sublead, self.el_pho_min_dr)
    else:
        dr_pho_lead_cut = electrons.pt > 0
        dr_pho_sublead_cut = electrons.pt > 0

    dxy_cut = abs(electrons.dxy) < self.electron_max_dxy
    dz_cut = abs(electrons.dz) < self.electron_max_dz

    return pt_cut & eta_cut & id_cut & dr_pho_lead_cut & dr_pho_sublead_cut & dxy_cut & dz_cut


def select_muons_HHbbgg(
    self,
    muons: awkward.highlevel.Array,
    diphotons: awkward.highlevel.Array
) -> awkward.highlevel.Array:
    pt_cut = muons.pt > self.muon_pt_threshold

    eta_cut = abs(muons.eta) < self.muon_max_eta

    if self.mu_id_wp == "tight":
        id_cut = muons.tightId
    elif self.mu_id_wp == "medium":
        id_cut = muons.mediumId
    elif self.mu_id_wp == "loose":
        id_cut = muons.looseId
    else:
        id_cut = muons.pt > 0

    pfiso_cut = muons.pfRelIso04_all < self.mu_pfiso

    if self.global_muon:
        global_cut = muons.isGlobal
    else:
        global_cut = muons.pt > 0

    if (awkward.num(diphotons.pt, axis=0) > 0):
        lead = awkward.zip(
            {
                "pt": diphotons.pho_lead.pt,
                "eta": diphotons.pho_lead.eta,
                "phi": diphotons.pho_lead.phi,
                "mass": diphotons.pho_lead.mass,
                "charge": diphotons.pho_lead.charge,
            }
        )
        lead = awkward.with_name(lead, "PtEtaPhiMCandidate")
        sublead = awkward.zip(
            {
                "pt": diphotons.pho_sublead.pt,
                "eta": diphotons.pho_sublead.eta,
                "phi": diphotons.pho_sublead.phi,
                "mass": diphotons.pho_sublead.mass,
                "charge": diphotons.pho_sublead.charge,
            }
        )
        sublead = awkward.with_name(sublead, "PtEtaPhiMCandidate")
        dr_pho_lead_cut = delta_r_mask(muons, lead, self.mu_pho_min_dr)
        dr_pho_sublead_cut = delta_r_mask(muons, sublead, self.mu_pho_min_dr)
    else:
        dr_pho_lead_cut = muons.pt > 0
        dr_pho_sublead_cut = muons.pt > 0

    dxy_cut = abs(muons.dxy) < self.muon_max_dxy
    dz_cut = abs(muons.dz) < self.muon_max_dz

    return pt_cut & eta_cut & id_cut & pfiso_cut & global_cut & dr_pho_lead_cut & dr_pho_sublead_cut & dxy_cut & dz_cut
