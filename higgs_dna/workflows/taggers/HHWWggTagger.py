"""
20 September 2021
Abraham Tishelman-Charny

The purpose of this tagger is to tag HH->WWgg events.
"""

import awkward as ak
import numpy


class HHWWggTagger:
    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "HHWWggTagger"

    # lower priority is better
    # first decimal point is category within tag (in case for untagged)
    @property
    def priority(self) -> int:
        return 40

    # Lepton selections
    def electron_selection(self, electrons: ak.Array) -> ak.Array:

        return electrons[(electrons.pt > self.min_pt_electron)]

    def muon_selection(self, muons: ak.Array) -> ak.Array:

        return muons[(muons.pt > self.min_pt_muon)]

    # Jet selections
    def jet_selection(self, jets: ak.Array) -> ak.Array:

        return jets[
            (jets.pt > self.min_pt_jet) & (abs(jets.eta) < self.max_abs_eta_jet)
        ]

    def GetCategory(self, nLeptons: ak.Array, nJets: ak.Array) -> ak.Array:

        return ak.where(
            nLeptons == 1,  # Semileptonic
            0,
            ak.where(
                (nLeptons == 0) & (nJets >= 4),  # Fullyhadronic
                1,
                ak.where(nLeptons >= 2, 2, 3),  # Fullyleptonic, else Untagged
            ),
        )

    def __call__(self, events: ak.Array, diphotons: ak.Array) -> ak.Array:

        """
        Pass the lepton and jet selections for a given tagger through the metaconditions?
        """

        # Electron selections
        self.min_pt_electron = 10.0

        # Muon selections
        self.min_pt_muon = 10.0

        # Jet selections
        self.min_pt_jet = 30.0
        self.max_abs_eta_jet = 2.4

        # Get base lepton collections for selections
        electrons = events.Electron
        muons = events.Muon

        electrons = self.electron_selection(electrons)
        muons = self.muon_selection(muons)

        # Get jets for jet selection
        jets = events.Jet
        jets = self.jet_selection(jets)

        nElectrons = ak.num(electrons, axis=1)
        nMuons = ak.num(muons, axis=1)
        nLeptons = numpy.add(nElectrons, nMuons)
        nJets = ak.num(jets, axis=1)

        # every diphoton takes its event's category
        cats = ak.zeros_like(diphotons.pt, dtype=numpy.int64) + self.GetCategory(nLeptons, nJets)
        cats_by_diphoEvt = self.priority + cats

        return (cats_by_diphoEvt, {})
