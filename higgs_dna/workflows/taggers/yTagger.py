from functools import partial

import awkward as ak
import numpy as np

from higgs_dna.utils.misc_utils import per_chunk


def _check(cat, past):
    if ak.any(cat == past):
        raise KeyError
    return cat


class yTagger:

    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "yTagger"

    # lower priority is better
    # first decimal point is category within tag (in case for untagged)
    @property
    def priority(self) -> int:
        return 20

    def GetCategory(self, pz: ak.Array, energy: ak.Array) -> ak.Array:
        """The index of the first demarcation above ``|y|``; KeyError at the chunk with one past the last (or NaN)."""
        evt_y = np.arctanh(pz / energy)

        Demarcation = [0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.90, 2.5]
        cat = sum(~(abs(evt_y) < elem) for elem in Demarcation)
        return per_chunk(partial(_check, past=len(Demarcation)), cat, output_type=None)

    def __call__(self, events: ak.Array, diphotons: ak.Array) -> ak.Array:
        """
        We can classify events according to it's y of diphotons.
        """

        # every diphoton takes its event's first diphoton's category
        first = ak.zeros_like(ak.local_index(diphotons.pz))
        self.pz = diphotons.pz[first]
        self.energy = diphotons.energy[first]

        cats_by_diphoEvt = self.priority + self.GetCategory(self.pz, self.energy)

        return (cats_by_diphoEvt, {})
