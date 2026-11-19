"""The bookkeeping every HiggsDNA workflow repeats, done once on graphed.

A workflow subclasses :class:`Pipeline` and states physics; it calls, in order:

* :meth:`Pipeline.begin` -- counters, lumi mask, ``sum_genw_presel``, MET filters and triggers;
* :meth:`Pipeline.apply_object_corrections` -- the registry's object corrections;
* :meth:`Pipeline.vary_objects` -- the registry's object systematics as ``graphed.vary`` families
  (one-at-a-time universes), so the selection is written once and fans out;
* :meth:`Pipeline.event_weights` -- a :class:`Weights` built from ``genWeight`` with the registry's
  weight corrections and systematics;
* :meth:`Pipeline.finish` -- one parquet part per chunk and per shift label (plus nominal), with the
  weight-modifier columns and sums on the nominal part only; returns the plan outputs.
"""

import logging
import os
import pathlib
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

import awkward
import graphed
import graphed.systematics as gs
import pyarrow as pa
import pyarrow.parquet as pq
from graphed.awkward import gak, gnano
from graphed.write import PartWrite

from higgs_dna.selections.lumi_selections import select_lumis
from higgs_dna.systematics import object_corrections as available_object_corrections
from higgs_dna.systematics import object_systematics as available_object_systematics
from higgs_dna.systematics import weight_corrections as available_weight_corrections
from higgs_dna.systematics import weight_systematics as available_weight_systematics
from higgs_dna.utils.misc_utils import pad_jagged_to_length
from higgs_dna.workflows.skeleton import HggSkeletonProcessor

logger = logging.getLogger(__name__)


def _is_option(array) -> bool:
    return isinstance(array.type.content, awkward.types.OptionType)


def _primitive(array) -> str:
    content = array.type.content
    if isinstance(content, awkward.types.OptionType):
        content = content.content
    return content.primitive


def _filled(weight):
    # coffea's _ensure_flat(allow_missing=True) + MaskedArray.filled(1.0)
    return gak.fill_none(weight, 1.0) if _is_option(weight) else weight


def _ratio(varied, weight):
    # coffea divides in place where weight != 0, so the ratio keeps the varied weight's dtype
    ratio = gak.where(weight != 0.0, varied / weight, varied)
    return ratio if _primitive(ratio) == _primitive(varied) else gak.values_astype(ratio, _primitive(varied))


def _family(modifier: str):
    if modifier.endswith("Up"):
        return modifier[:-2], "up"
    if modifier.endswith("Down"):
        return modifier[:-4], "down"
    raise ValueError(f"modifier {modifier!r} ends in neither Up nor Down")


class Weights:
    """coffea ``Weights``' calling surface over deferred arrays.

    The nominal product accumulates in coffea's order from the starting weight (HiggsDNA starts
    from ``genWeight``); each modifier family is a loose ``graphed.vary`` on the final weight whose
    members are that weight times the modifier's ratio, as coffea's ``weight(modifier)``.
    """

    def __init__(self, weight, storeIndividual: bool = False) -> None:
        self._weight = weight
        self._weights: Dict[str, Any] = {}
        self._modifiers: Dict[str, Any] = {}
        self._names: List[str] = []
        self._storeIndividual = storeIndividual
        self._memo = None

    def _add_variation(self, name, weight, weightUp, weightDown, shift):
        if weightUp is not None:
            weightUp = _filled(weightUp)
            self._modifiers[name + "Up"] = _ratio(weightUp + weight if shift else weightUp, weight)
        if weightDown is not None:
            weightDown = _filled(weightDown)
            self._modifiers[name + "Down"] = _ratio(weight - weightDown if shift else weightDown, weight)

    def _add_factor(self, name, weight):
        if name in self._names:
            raise ValueError(f"Weight '{name}' already exists")
        if name.endswith("Up") or name.endswith("Down"):
            raise ValueError("Avoid using 'Up' and 'Down' in weight names, instead pass appropriate shifts to add() call")
        weight = _filled(weight)
        self._weight = self._weight * weight
        if self._storeIndividual:
            self._weights[name] = weight
        self._names.append(name)
        return weight

    def add(self, name, weight, weightUp=None, weightDown=None, shift=False):
        weight = self._add_factor(name, weight)
        self._add_variation(name, weight, weightUp, weightDown, shift)

    def add_multivariation(self, name, weight, modifierNames, weightsUp, weightsDown, shift=False):
        if len(modifierNames) > 0 and not (len(modifierNames) == len(weightsUp) == len(weightsDown)):
            raise ValueError("Provide the same number of modifier names related to the list of modified weights")
        weight = self._add_factor(name, weight)
        for modifier, weightUp, weightDown in zip(modifierNames, weightsUp, weightsDown):
            self._add_variation(f"{name}_{modifier}", weight, weightUp, weightDown, shift)

    def _vary(self, w, families):
        for family in families:
            up, down = self._modifiers.get(family + "Up"), self._modifiers.get(family + "Down")
            members = {"up": w * up} if up is not None else {}
            members["down"] = w * down if down is not None else w / up
            w = graphed.vary(w, family, composes_as_union=True, **members)
        return w

    def varied(self):
        """The final weight with every modifier family registered on it."""
        key = (id(self._weight), tuple(self._modifiers))
        if self._memo is None or self._memo[0] != key:
            families = dict.fromkeys(_family(m)[0] for m in self._modifiers)
            self._memo = (key, self._vary(self._weight, families))
        return self._memo[1]

    def weight(self, modifier: Optional[str] = None):
        if modifier is None:
            return self._weight
        family, tag = _family(modifier)
        return gs.universe(self.varied(), f"{family}_{tag}")

    @property
    def variations(self):
        keys = set(self._modifiers)
        keys |= {k[:-2] + "Down" for k in self._modifiers if k.endswith("Up")}
        return keys

    def partial_weight(self, include=[], exclude=[], modifier=None):
        if not self._storeIndividual:
            raise ValueError("To be able to request weight exclusion, use storeIndividual=True when creating Weights object.")
        if (include and exclude) or not (include or exclude):
            raise ValueError("Need to specify exactly one of the 'exclude' or 'include' arguments.")
        names = set(self._weights) & set(include) if include else set(self._weights) - set(exclude)
        w = gak.ones_like(self._weight, dtype="float64")  # coffea: numpy.ones(size), then set order
        for name in names:
            w = w * self._weights[name]
        if modifier is None:
            return w
        family, tag = _family(modifier)
        owner = max((n for n in self._weights if family == n or family.startswith(n + "_")), key=len, default=None)
        if owner not in names:
            raise ValueError(f"Modifier {modifier} is not in the list of included weights")
        return gs.universe(self._vary(w, [family]), f"{family}_{tag}")


def write_parquet(akarr, destination: str, metadata: Optional[Mapping[str, str]]) -> None:
    """HiggsDNA's parquet part: arrow table without extension types, columns sorted, metadata merged."""
    pa_table = awkward.to_arrow_table(akarr, extensionarray=False)
    col_names = sorted(pa_table.schema.names)
    pa_table = pa.table([pa_table.column(n) for n in col_names], names=col_names)
    if metadata:
        pa_table = pa_table.replace_schema_metadata({**metadata, **(pa_table.schema.metadata or {})})
    if destination.startswith("root://"):
        import fsspec

        with fsspec.open(destination, "wb") as f:
            pq.write_table(pa_table, f)
    else:
        pathlib.Path(os.path.dirname(destination)).mkdir(parents=True, exist_ok=True)
        pq.write_table(pa_table, destination)


@dataclass(frozen=True)
class PartName:
    """HiggsDNA's part name ``<uuid>_Events_<start>-<stop>.<ext>`` from a partition."""

    uuids: Mapping[str, str]
    ext: str = "parquet"

    def __call__(self, partition) -> str:
        tree = partition.tree.strip("/").split(";")[0]
        return f"{self.uuids[partition.uri]}_{tree}_{partition.entry_start}-{partition.entry_stop}.{self.ext}"


def _project(record, label: str):
    # a label the record does not carry is HiggsDNA's loop re-running nominal for it
    if not isinstance(record, gs.Varied):
        return record
    return gs.universe(record, label) if label in gs.labels(record) else gs.nominal(record)


class Pipeline(HggSkeletonProcessor):
    """HggSkeletonProcessor plus the shared bookkeeping steps (module docstring)."""

    #: ``{file uri: ROOT uuid}`` for part names; the driver sets it before recording
    part_uuids: Mapping[str, str] = {}

    def begin(self, events):
        """Counters, lumi mask, ``sum_genw_presel`` and filters/triggers; return the filtered events.

        Sets ``dataset_name``, ``data_kind``, ``year_tag``, ``correction_names``,
        ``systematic_names``, ``counters`` and ``metadata`` for the steps after it.
        """
        self.resolve_nano_version(events)
        self.dataset_name = events.metadata["dataset"]
        self.data_kind = "mc" if hasattr(events, "GenPart") else "data"
        self.year_tag = self.year[self.dataset_name][0] if self.dataset_name in self.year else None
        self.correction_names = self.corrections.get(self.dataset_name, [])
        self.systematic_names = self.systematics.get(self.dataset_name, [])
        for name in self.correction_names:
            if name not in available_object_corrections and name not in available_weight_corrections:
                raise ValueError(f"The correction '{name}' does not exist.")
        for name in self.systematic_names:
            if name not in available_object_systematics and name not in available_weight_systematics:
                raise ValueError(f"The systematic '{name}' does not exist.")

        if self.data_kind == "mc":
            self.counters = {
                "nTot": gak.num(events.genWeight, axis=0),
                "nPos": gak.sum(events.genWeight > 0),
                "nNeg": gak.sum(events.genWeight < 0),
                "genWeightSum": gak.sum(events.genWeight),
            }
        else:
            self.counters = {"nTot": gak.num(events.run, axis=0)}

        if self.data_kind == "data":
            if self.year_tag is None:
                logger.warning(f"[ lumimask ] Skip now! Unable to find year info of {self.dataset_name}")
            else:
                events = events[select_lumis(self.year_tag, events, logger)]

        self.metadata = {"sum_genw_presel": gak.sum(events.genWeight) if self.data_kind == "mc" else "Data"}
        return self.apply_filters_and_triggers(events)

    def apply_object_corrections(self, events):
        for name in self.correction_names:
            if name in available_object_corrections:
                logger.info(f"Applying correction {name} to dataset {self.dataset_name}")
                events = available_object_corrections[name](events=events, year=self.year_tag)
        return events

    def vary_objects(self, events, collections: Mapping[str, Any]):
        """Set ``collections`` on ``events`` and register each requested object systematic on them.

        Returns the event context (read-only) the rest of the workflow reads. A registry function
        returns its flat up and down values of ``what``; each family is one ``graphed.vary`` with
        HiggsDNA's one-at-a-time (union) universes.
        """
        for name, collection in collections.items():
            events[name] = collection
        events = gnano.events(events, is_data=self.data_kind == "data")
        for name in self.systematic_names:
            if name not in available_object_systematics:
                continue
            spec = available_object_systematics[name]
            target, what = spec["object"], spec["args"]["what"]
            if target not in collections:
                raise ValueError(
                    f"Systematic '{name}' is defined for object '{target}' but no corresponding collection was provided."
                )
            logger.info(f"Adding systematic {name} to {target} collection of dataset.")
            objects = events[target]
            counts = gak.num(objects, axis=1)
            up, down = spec["args"]["varying_function"](
                gak.flatten(objects[what]), events=events, year=self.year_tag
            )
            members = {
                tag: gak.with_field(objects, gak.unflatten(values, counts), what)
                for tag, values in (("up", up), ("down", down))
            }
            events = graphed.vary(events, name, collections={target: members}, composes_as_union=True)
        return events

    def event_weights(self, events, photons):
        """The selected events' :class:`Weights` and the nominal part's raw LHE columns.

        ``events`` and ``photons`` are the selected events and diphotons the registry's weight
        functions take; the container starts from ``genWeight``.
        """
        weights = Weights(events.genWeight, storeIndividual=True)
        common = {"events": events, "photons": photons, "dataset_name": self.dataset_name, "year": self.year_tag}
        for name in self.correction_names:
            if name in available_weight_corrections:
                logger.info(f"Adding correction {name} to weight collection of dataset {self.dataset_name}")
                weights = available_weight_corrections[name](weights=weights, **common)
        columns = {}
        for name in self.systematic_names:
            if name not in available_weight_systematics:
                continue
            logger.info(f"Adding systematic {name} to weight collection of dataset {self.dataset_name}")
            if name == "LHEScale":
                if hasattr(events, "LHEScaleWeight"):
                    columns["nweight_LHEScale"] = gak.num(events.LHEScaleWeight, axis=1)
                    columns["weight_LHEScale"] = events.LHEScaleWeight
            elif name == "LHEPdf":
                if hasattr(events, "LHEPdfWeight"):
                    # 103 entries before dropping the two AlphaS weights, so every sample stores 101
                    padded = pad_jagged_to_length(events.LHEPdfWeight, 103)
                    columns["nweight_LHEPdf"] = gak.num(padded, axis=1) - 2
                    columns["weight_LHEPdf"] = padded[:, :-2]
            else:
                weights = available_weight_systematics[name](weights=weights, **common)
        return weights, columns

    def finish(self, record, weights: Optional[Weights] = None, columns: Optional[Mapping[str, Any]] = None,
               context=None) -> Dict[str, Any]:
        """The plan outputs: the counters and one part per chunk per shift label of ``context``.

        ``record`` is the flat output record (its ``weight`` column summed into
        ``sum_weight_central`` on MC); the nominal part also gets ``columns`` and, for each
        modifier of ``weights``, ``weight_<modifier>`` and ``sum_weight_<modifier>``.
        """
        labels = ["nominal"]
        if context is not None:
            labels += [f"{family}_{tag}" for family, tags in gs.variations(context).items()
                       for tag, (kind, _) in tags.items() if kind == gs.Kind.SHIFT]
        writes = []
        if self.output_location is not None:
            if self.output_format != "parquet":
                raise NotImplementedError("--output-format root is phase P4 (the PartWrite pandas codec)")
            name = PartName(self.part_uuids)
            for label in labels:
                part = _project(record, label)
                metadata = dict(self.metadata)
                if self.data_kind == "mc":
                    metadata["sum_weight_central"] = gak.sum(part.weight)
                if label == "nominal":
                    for key, column in (columns or {}).items():
                        part = gak.with_field(part, _project(column, "nominal"), key)
                    for modifier in sorted(weights.variations) if weights is not None else []:
                        column = weights.weight(modifier=modifier)
                        part = gak.with_field(part, column, "weight_" + modifier)
                        metadata["sum_weight_" + modifier] = gak.sum(column)
                writes.append(PartWrite(part, os.path.join(self.output_location, self.dataset_name, label),
                                        name=name, codec=write_parquet, metadata=metadata))
        return {"counters": self.counters, "writes": writes}
