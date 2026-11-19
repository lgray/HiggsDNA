from functools import partial

import awkward as ak
import numpy

from higgs_dna.utils.misc_utils import per_chunk


def _draw(counts, priority):
    x = numpy.random.exponential(size=ak.sum(counts))
    return ak.unflatten(priority * (x > 2), counts)


class DummyTagger2:
    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "DummyTagger2"

    # lower priority is better
    # first decimal point is category within tag (in case for untagged)
    @property
    def priority(self) -> int:
        return 10

    def __call__(
        self, events: ak.Array, diphotons: ak.Array
    ) -> ak.Array:
        counts = ak.num(diphotons, axis=1)
        return per_chunk(partial(_draw, priority=self.priority), counts, output_type=None), {}
