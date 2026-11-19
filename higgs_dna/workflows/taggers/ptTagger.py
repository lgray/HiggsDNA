import awkward as ak


class ptTagger:

    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "ptTagger"

    # lower priority is better
    # first decimal point is category within tag (in case for untagged)
    @property
    def priority(self) -> int:
        return 20

    def GetCategory(self, pt: ak.Array) -> ak.Array:
        """The index of the first demarcation above ``pt`` (18 when none is): ``not pt < elem`` keeps NaN at 18."""
        Demarcation = [5, 10, 15, 20, 25, 30, 35, 45, 60, 80, 100, 120, 140, 170, 200, 250, 350, 450]
        return sum(~(pt < elem) for elem in Demarcation)

    def __call__(self, events: ak.Array, diphotons: ak.Array) -> ak.Array:
        """
        We can classify events according to it's pt of diphotons.
        """

        # every diphoton takes its event's first diphoton's category
        self.pt = diphotons.pt[ak.zeros_like(ak.local_index(diphotons.pt))]

        cats_by_diphoEvt = self.priority + self.GetCategory(self.pt)

        return (cats_by_diphoEvt, {})
