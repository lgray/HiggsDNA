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

import copy
import functools
import logging
import os
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from urllib.parse import quote
from typing import Any, Dict, List, Mapping, Optional, Tuple

import awkward
import numpy
import graphed
import graphed.systematics as gs
from graphed.awkward import gak, gnano
from graphed.write import PartWrite

from higgs_dna.selections.lumi_selections import select_lumis
from higgs_dna.systematics import object_corrections as available_object_corrections
from higgs_dna.systematics import object_systematics as available_object_systematics
from higgs_dna.systematics import weight_corrections as available_weight_corrections
from higgs_dna.systematics import weight_systematics as available_weight_systematics
from higgs_dna.tools.EcalBadCalibCrystal_events import remove_EcalBadCalibCrystal_events
from higgs_dna.tools.SC_eta import add_photon_SC_eta
from higgs_dna.utils.dumping_utils import diphoton_list_to_pandas, dump_ak_array, dump_pandas, syst_nominal_fields
from higgs_dna.utils.misc_utils import as_nominal, pad_jagged_to_length, per_chunk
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


def _numpy_masked(weight):
    return awkward.Array(awkward.to_numpy(weight, allow_missing=True))


def _as_coffea(weight):
    # coffea's product is a numpy masked array, which re-enters awkward as Unmasked/ByteMasked layout
    like = as_nominal(weight)
    if not _is_option(like):
        return weight
    return graphed.apply(_numpy_masked, weight, output_type=str(like.type.content))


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


def coffea_variations(modifiers):
    """coffea ``Weights.variations`` of ``modifiers`` (its keys, in insertion order), built as coffea builds the set."""
    keys = set(dict.fromkeys(modifiers).keys())
    for k in modifiers:
        if k.endswith("Up"):
            keys.add(k[:-2] + "Down")
    return keys


def _set_product(start, *weights, names, chosen, include, exclude):
    """coffea's ``partial_weight`` product over this chunk, its set of ``names`` iterated in the executing process."""
    by_name = dict(zip(chosen, weights))
    picked = set(dict.fromkeys(names).keys())
    if include:
        picked = picked & set(include)
    if exclude:
        picked = picked - set(exclude)
    w = numpy.ones(len(start))
    for name in picked:
        w = w * numpy.asarray(by_name[name])
    return awkward.Array(w)


@dataclass(frozen=True)
class SetOrder:
    """Keys ``<prefix><member>`` put, in the process that writes the part, in the order upstream's set of members iterates there.

    ``kind`` builds that set from ``names`` as upstream does: "variations" is coffea's ``Weights.variations``,
    "nominal_fields" ``get_obj_syst_dict``'s nominal fields; ``select`` keeps the members starting with it.
    A key ``<prefix><infix>…`` of ``groups``' ``(infix, member)`` is ``member``'s, so it takes that member's place.
    """

    kind: str
    names: Tuple[str, ...]
    prefixes: Tuple[str, ...]
    groups: Tuple[Tuple[str, str], ...] = ()
    select: str = ""
    metadata_prefixes: Tuple[str, ...] = ()
    labels: Optional[Tuple[str, ...]] = None
    formats: Optional[Tuple[str, ...]] = None

    def applies(self, label: str, output_format: str) -> bool:
        return (self.labels is None or label in self.labels) and (self.formats is None or output_format in self.formats)

    def _member(self, rest: str) -> str:
        return next((member for infix, member in self.groups if rest.startswith(infix)), rest)

    def permute(self, keys, prefixes=None) -> List[str]:
        members = coffea_variations(self.names) if self.kind == "variations" else syst_nominal_fields(self.names)
        rank = {m: k for k, m in enumerate(m for m in members if m.startswith(self.select))}
        keys = list(keys)
        placed = [next(((rank[self._member(key[len(p):])], p) for p in prefixes or self.prefixes
                        if key.startswith(p) and self._member(key[len(p):]) in rank), (None, None)) for key in keys]
        out = list(keys)
        for prefix in prefixes or self.prefixes:
            slots = [n for n, (_, p) in enumerate(placed) if p == prefix]
            for n, m in zip(slots, sorted(slots, key=lambda m: placed[m][0])):
                out[n] = keys[m]
        return out


class Weights:
    """coffea ``Weights``' calling surface over deferred arrays.

    The nominal product accumulates in coffea's order from the starting weight (HiggsDNA starts
    from ``genWeight``); each modifier family is a loose ``graphed.vary`` on the final weight whose
    members are that weight times the modifier's ratio, as coffea's ``weight(modifier)``.
    """

    def __init__(self, weight, storeIndividual: bool = False) -> None:
        self._weight = self._start = gak.without_parameters(weight)  # HiggsDNA starts from ak.to_numpy(genWeight)
        self._corrected = None
        self._weights: Dict[str, Any] = {}
        self._modifiers: Dict[str, Any] = {}
        self._names: List[str] = []
        self._storeIndividual = storeIndividual
        self._memo = None
        self._partials: Dict[Tuple[tuple, tuple], Any] = {}
        #: factors divided out of the written ``weight`` and stored as ``weight_<name>`` (zee, fiducial: bTagFixedWP)
        self.detached = ()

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
        self._memo = None
        self._partials = {}
        self._weight = self._weight * weight
        if self._storeIndividual:
            self._weights[name] = weight
        self._names.append(name)
        return weight

    def end_corrections(self) -> None:
        """Factors added after this reach the nominal part only, as HiggsDNA adds weight systematics on its nominal pass."""
        self._corrected = self._weight

    def part_columns(self, label: str = "nominal", corrected: bool = False) -> Dict[str, Any]:
        """The ``weight``, ``weight_central`` (and ``weight_<detached>``) columns a part of ``label`` writes.

        Shifted labels, and the nominal one with ``corrected``, take the weight before the factors added
        after :meth:`end_corrections`. The nominal columns stay varied for the record; shifted ones are that universe's.
        """
        def at(x):
            return x if label == "nominal" else gs.member_of(x, label)

        weight = self._weight if self._corrected is None or (label == "nominal" and not corrected) else self._corrected
        weight, start = _as_coffea(at(weight)), at(self._start)
        if not self.detached:
            return {"weight": weight, "weight_central": weight / start}
        part = at(self.partial_weight(include=list(self.detached)))
        columns = {"weight": weight / part, "weight_central": weight / (part * start)}
        if len(self.detached) == 1:
            columns["weight_" + self.detached[0]] = part
        return columns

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
        if self._memo is None:
            self._memo = self._vary(self._weight, dict.fromkeys(_family(m)[0] for m in self._modifiers))
        return self._memo

    def weight(self, modifier: Optional[str] = None):
        if modifier is None:
            return _as_coffea(self._weight)
        # coffea's product, so the column stays varied over the object families
        if modifier.endswith("Down") and modifier not in self._modifiers:
            return _as_coffea(self._weight / self._modifiers[modifier[:-4] + "Up"])
        return _as_coffea(self._weight * self._modifiers[modifier])

    @property
    def variations(self):
        """coffea's set; its order is this process's, so a recording iterates :attr:`modifiers` instead."""
        return coffea_variations(self._modifiers)

    @property
    def modifiers(self) -> List[str]:
        """:attr:`variations` in insertion order: what a recording iterates (:meth:`set_order` restores coffea's order where it is written)."""
        return list(dict.fromkeys([*self._modifiers, *(k[:-2] + "Down" for k in self._modifiers if k.endswith("Up"))]))

    def set_order(self, **kwargs) -> SetOrder:
        """The ``weight_<modifier>`` columns (and ``kwargs``' metadata keys, labels) in coffea's set order at write time."""
        return SetOrder("variations", tuple(self._modifiers), ("weight_",), **kwargs)

    def partial_weight(self, include=[], exclude=[], modifier=None):
        if not self._storeIndividual:
            raise ValueError("To be able to request weight exclusion, use storeIndividual=True when creating Weights object.")
        if (include and exclude) or not (include or exclude):
            raise ValueError("Need to specify exactly one of the 'exclude' or 'include' arguments.")
        names = list(self._weights)
        chosen = [n for n in names if (n in include if include else n not in exclude)]
        key = (tuple(include), tuple(exclude))
        w = self._partials.get(key)
        if w is None:  # one node per subset: each partial is a distinct callable, so graphed cannot intern repeats
            # the product's order is coffea's set order in the process that runs the chunk, so it is formed there
            product = functools.partial(_set_product, names=tuple(names), chosen=tuple(chosen), include=key[0], exclude=key[1])
            w = self._partials[key] = per_chunk(product, self._weight, *(self._weights[n] for n in chosen), output_type="float64")
        if modifier is None:
            return w
        family, tag = _family(modifier)
        owner = max((n for n in self._weights if family == n or family.startswith(n + "_")), key=len, default=None)
        if owner not in chosen:
            raise ValueError(f"Modifier {modifier} is not in the list of included weights")
        return gs.universe(self._vary(w, [family]), f"{family}_{tag}")


#: metadata key of a part's row count before ``keep``, popped by :func:`_write_part`
_ROWS = "_rows_before_keep"


def _write_part(akarr, destination: str, metadata: Mapping[str, str], codec, lhe_index_sums: bool, orders=()) -> None:
    """``codec`` behind HiggsDNA's empty-part log (rows before ``keep``), ``orders`` and, with ``lhe_index_sums``, its per-index LHE weight sums."""
    metadata = dict(metadata)
    for order in orders:
        fields = order.permute(akarr.fields)
        if fields != akarr.fields:
            akarr = akarr[fields]
        if order.metadata_prefixes:
            metadata = {k: metadata[k] for k in order.permute(list(metadata), order.metadata_prefixes)}
    if metadata.pop(_ROWS) == "0":
        logger.info("No surviving events in this run!")
    if lhe_index_sums:
        sums = [(f"sum_weight_{name}_{index}", str(elem)) for name in ("LHEScale", "LHEPdf") if f"weight_{name}" in akarr.fields
                for index, elem in enumerate(awkward.sum(akarr[f"weight_{name}"], axis=0))]
        items = list(metadata.items())
        # HiggsDNA writes them before the modifier sums
        at = next((i for i, (k, _) in enumerate(items) if k.startswith("sum_weight_") and not k.startswith("sum_weight_central")), len(items))
        metadata = dict(items[:at] + sums + items[at:])
    codec(akarr, destination, metadata)


def write_parquet(akarr, destination: str, metadata: Optional[Mapping[str, str]]) -> None:
    """HiggsDNA's parquet part (``dump_ak_array``) at ``destination``."""
    dump_ak_array(None, akarr, os.path.basename(destination), os.path.dirname(destination), metadata)


_FLAT_ROOT = SimpleNamespace(prefixes={}, output_format="root")  # a part's fields are already prefixed


def write_root(akarr, destination: str, metadata: Optional[Mapping[str, str]]) -> None:
    """HiggsDNA's ROOT part (``dump_pandas`` of ``diphoton_list_to_pandas``) at ``destination``; it carries no metadata."""
    df = diphoton_list_to_pandas(_FLAT_ROOT, akarr)
    dump_pandas(_FLAT_ROOT, df, os.path.basename(destination), os.path.dirname(destination))


@dataclass(frozen=True)
class TaskValues:
    """A plan's per-task ``reduce``: its counters, each histogram's partial, then its parts' paths."""

    n_counters: int
    reduces: tuple
    n_writes: int

    def __call__(self, values):
        paths = values[len(values) - self.n_writes:] if self.n_writes else []
        return [*values[:self.n_counters], *(reduce(values) for reduce in self.reduces), *paths]


def _at(value, label: str):
    """``value`` in universe ``label`` when it is varied."""
    return gs.member_of(value, label) if isinstance(value, graphed.Varied) else value


@dataclass(frozen=True)
class PartName:
    """HiggsDNA's part name ``<id>_Events_<start>-<stop>.<suffix>`` (``apply_naming_convention``).

    ``<id>`` is the ROOT uuid ("Legacy") or the file stem ("DAS").
    """

    uuids: Mapping[str, str]
    convention: str = "Legacy"
    suffix: str = "parquet"

    def __call__(self, partition) -> str:
        tree = partition.tree.strip("/").split(";")[0]
        if self.convention == "DAS":
            first = partition.uri.split("/")[-1].replace(".root", "")
        elif self.convention == "Legacy":
            first = self.uuids[partition.uri]
        else:
            raise ValueError("Invalid naming convention specified.")
        return f"{first}_{tree}_{partition.entry_start}-{partition.entry_stop}.{self.suffix}"


@dataclass(frozen=True)
class CoffeaKeyName:
    """HiggsDNA's coffea-key part name (tag-and-probe, particleLevel): the partition key with "/" replaced by "_"."""

    uuids: Mapping[str, str]
    output_format: str

    def __call__(self, partition) -> str:
        key = (self.uuids[partition.uri], partition.tree, f"{partition.entry_start}-{partition.entry_stop}")
        return "_".join(quote(x, safe="") for x in key) + "." + self.output_format


class Pipeline(HggSkeletonProcessor):
    """HggSkeletonProcessor plus the shared bookkeeping steps (module docstring)."""

    #: ``{file uri: ROOT uuid}`` for part names; the driver sets it before recording
    part_uuids: Mapping[str, str] = {}
    #: ``codec(value, path, metadata)`` writing one part; None: the format's own writer
    part_codec = None
    #: the source events' PSWeight (PartonShower's per-sample width); begin sets it
    source_psweight = None
    #: :class:`SetOrder` s every part of this recording writes with; begin resets it
    write_orders = ()
    #: systematics and corrections the workflow applies itself: the pipeline steps skip them
    own_systematics: frozenset = frozenset()
    #: weight corrections divided out of the written weight (:meth:`Weights.part_columns`)
    detached_weights: tuple = ()
    #: only modifiers containing this get a ``sum_weight_<modifier>`` (None: every modifier)
    sum_modifiers_matching: Optional[str] = None
    #: weight factors ``sum_weight_central_wo_bTagSF`` divides the weight by (empty: no such sum)
    wo_btag_weights: tuple = ()
    #: write ``sum_weight_{LHEScale,LHEPdf}_<index>`` of the written nominal part, after ``keep`` (fiducial, HHbbgg)
    lhe_index_sums = False
    #: ``LHEPdfWeight`` padded to this length before the two AlphaS weights are dropped (None: unpadded)
    lhe_pdf_length: Optional[int] = 103
    #: collections whose JERC variation fields become vary families (HHbbgg adds FatJet)
    jerc_collections: tuple = ("Jet",)
    #: finish drops the record's ``*lead_fixedGridRhoAll*`` fields (event-level rho copied per photon)
    drop_lead_rho = False
    #: a lumi-mask KeyError (no year, or no golden JSON) skips the mask; False re-raises it (Zmmy)
    lumi_mask_optional = True
    #: False: the workflow applies no systematics, so none is checked, weighted or varied (particleLevel)
    apply_systematics = True

    def begin(self, events):
        """Counters, lumi mask, ``sum_genw_presel`` and filters/triggers; return the filtered events.

        Sets ``dataset_name``, ``data_kind``, ``year_tag``, ``correction_names``,
        ``systematic_names``, ``counters``, ``metadata``, ``source_psweight`` and ``write_orders`` for the steps after it.
        """
        self.resolve_nano_version(events)
        self.dataset_name = events.metadata["dataset"]
        self.data_kind = "mc" if hasattr(events, "GenPart") else "data"
        self.year_tag = self.year[self.dataset_name][0] if self.dataset_name in self.year else None
        self.correction_names = self.corrections.get(self.dataset_name, [])
        self.systematic_names = self.systematics.get(self.dataset_name, []) if self.apply_systematics else []
        for name in self.correction_names:
            if name not in available_object_corrections and name not in available_weight_corrections:
                raise ValueError(f"The correction '{name}' does not exist.")
        for name in self.systematic_names:
            if name in self.own_systematics:
                continue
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
            try:  # upstream's: no year, or a year without a golden JSON, skips the mask
                events = events[select_lumis(self.year[self.dataset_name][0], events, logger)]
            except KeyError:
                if not self.lumi_mask_optional:
                    raise
                logger.warning(f"[ lumimask ] Skip now! Unable to find year info of {self.dataset_name}")

        self.metadata = {"sum_genw_presel": gak.sum(events.genWeight) if self.data_kind == "mc" else "Data"}
        self.source_psweight = events.PSWeight if "PSWeight" in events.fields else None  # PartonShower's per-sample width
        self.write_orders = []  # SetOrder: columns upstream writes in a set's order, which is the writing process's
        return self.apply_filters_and_triggers(events)

    def prepare_photons(self, events):
        """HiggsDNA's photon prelude: EcalBadCalibCrystal removal on Run-3 data, zero mass and charge, ``ScEta``."""
        if self.data_kind == "data" and self.year[self.dataset_name][0] not in ("2018", "2017", "2016preVFP", "2016postVFP"):
            events = remove_EcalBadCalibCrystal_events(events)
        # TODO: remove this temporary fix when https://github.com/scikit-hep/vector/issues/498 is resolved
        events["Photon"] = self.add_zero_photon_mass_and_charge(events.Photon)
        # ScEta is in NanoAODv13+ and computed from the PV for older versions
        events["Photon"] = add_photon_SC_eta(events.Photon, events.PV)
        return events

    def apply_object_corrections(self, events):
        for name in self.correction_names:
            if name in available_object_corrections and name not in self.own_systematics:
                logger.info(f"Applying correction {name} to dataset {self.dataset_name}")
                events = available_object_corrections[name](events=events, year=self.year_tag)
        return events

    def vary_objects(self, events, collections: Mapping[str, Any]):
        """Set ``collections`` on ``events`` and register each requested object systematic on them.

        Returns the event context (read-only) the rest of the workflow reads. A registry function
        returns coffea's ``(n, 2)`` up/down values of the flat ``what``; each family is one
        ``graphed.vary`` with HiggsDNA's one-at-a-time (union) universes.
        """
        # registry functions read the events as they were before ``collections`` was set on them
        source = copy.copy(events)
        for name, collection in collections.items():
            events[name] = collection
        events = base = gnano.events(events, is_data=self.data_kind == "data")
        for name in self.systematic_names:
            if name not in available_object_systematics or name in self.own_systematics:
                continue
            spec = available_object_systematics[name]
            target, what = spec["object"], spec["args"]["what"]
            if target not in collections:
                raise ValueError(
                    f"Systematic '{name}' is defined for object '{target}' but no corresponding collection was provided."
                )
            logger.info(f"Adding systematic {name} to {target} collection of dataset.")
            objects = base[target]
            jagged = objects.ndim > 1
            flat = gak.flatten(objects) if jagged else objects
            whats = [what] if isinstance(what, str) else list(what)
            # coffea's UpDownMultiSystematic: one field goes in bare, several as one record
            arg = flat[whats[0]] if len(whats) == 1 else gak.zip({w: flat[w] for w in whats}, depth_limit=1)
            varied = spec["args"]["varying_function"](arg, events=source, year=self.year_tag)
            members = {}
            for tag, k in (("up", 0), ("down", 1)):
                member = objects
                for w in whats:
                    values = varied[:, k] if len(whats) == 1 else varied[:, k][w]
                    member = gak.with_field(member, gak.unflatten(values, gak.num(objects, axis=1)) if jagged else values, w)
                members[tag] = member
            events = graphed.vary(events, name, collections={target: members}, composes_as_union=True)
        # the JERC corrections attach jet variations as ``pt_<syst>_up`` / ``mass_<syst>_down`` fields;
        # members keep every nominal field (vary needs the central form) where HiggsDNA dropped the variation fields
        for collection in self.jerc_collections:
            if collection not in base.fields:
                continue
            jets = base[collection]
            for name in sorted({f[3:-3] for f in jets.fields if f.startswith("pt_") and f.endswith("_up")}):
                members = {
                    tag: gak.with_field(gak.with_field(jets, jets[f"pt_{name}_{tag}"], "pt"), jets[f"mass_{name}_{tag}"], "mass")
                    for tag in ("up", "down")
                }
                events = graphed.vary(events, name, collections={collection: members}, composes_as_union=True)
        return events

    def event_weights(self, events, photons, **extra):
        """The selected events' :class:`Weights` and the nominal part's raw LHE columns.

        ``events`` and ``photons`` are the selected events and diphotons the registry's weight
        functions take, ``extra`` the further arguments a workflow passes them (``jets``, ``meta``, ...);
        the container starts from ``genWeight``.
        """
        weights = Weights(events.genWeight, storeIndividual=True)
        # upstream's ``bTagFixedWP_present``: a substring of any listed correction or systematic (registry keys carry the WP)
        weights.detached = tuple(d for d in self.detached_weights if any(d in n for n in (*self.correction_names, *self.systematic_names)))
        common = self.weight_arguments(events, photons, **extra)
        corrections, systematics = dict(common), dict(common)
        if "bTagFixedWP" in self.detached_weights:  # zee's and fiducial's bTagFixedWP plumbing
            listed = (*self.correction_names, *self.systematic_names)
            if any("bTagFixedWP_PNet" in n for n in listed) and self.nano_version < 12:
                logger.error("\n B-Tagging systematics and corrections using Particle Net are only available for NanoAOD v12 or higher. Exiting! \n")
                sys.exit()
            for arguments, names in ((corrections, self.correction_names), (systematics, self.systematic_names)):
                if any("bTagFixedWP" in n for n in names):
                    arguments.setdefault("bTagEffFileName", self.bTagEffFileName)
        for name in self.correction_names:
            if name in available_weight_corrections and name not in self.own_systematics:
                logger.info(f"Adding correction {name} to weight collection of dataset {self.dataset_name}")
                weights = available_weight_corrections[name](weights=weights, **corrections)
        weights.end_corrections()
        columns = {}
        for name in self.systematic_names:
            if name not in available_weight_systematics or name in self.own_systematics:
                continue
            logger.info(f"Adding systematic {name} to weight collection of dataset {self.dataset_name}")
            if name in ("LHEScale", "LHEPdf"):
                found = self.lhe_columns(events, name)
                if not found:
                    logger.info(f"No {name} Weights in dataset {self.dataset_name}")
                columns.update(found)
            else:
                weights = available_weight_systematics[name](weights=weights, **systematics)
        return weights, columns

    def weight_arguments(self, events, photons, **extra) -> Dict[str, Any]:
        """The keyword arguments every registry weight function gets."""
        return {"events": events, "photons": photons, "dataset_name": self.dataset_name, "year": self.year_tag,
                "source_psweight": self.source_psweight, **extra}

    def lhe_columns(self, events, name: str) -> Dict[str, Any]:
        """The nominal part's raw ``LHEScale`` / ``LHEPdf`` columns."""
        if name == "LHEScale" and hasattr(events, "LHEScaleWeight"):
            return {"nweight_LHEScale": gak.num(events.LHEScaleWeight, axis=1), "weight_LHEScale": events.LHEScaleWeight}
        if name == "LHEPdf" and hasattr(events, "LHEPdfWeight"):
            pdf = events.LHEPdfWeight
            if self.lhe_pdf_length is not None:
                pdf = pad_jagged_to_length(pdf, self.lhe_pdf_length)
            return {"nweight_LHEPdf": gak.num(pdf, axis=1) - 2, "weight_LHEPdf": pdf[:, :-2]}
        return {}

    def part_directory(self, label: str) -> str:
        """The directory of the parts of shift ``label``."""
        return os.path.join(self.output_location, self.dataset_name, label)

    def part_name(self):
        """``name(partition)`` of every part."""
        return PartName(self.part_uuids, getattr(self, "name_convention", "Legacy"), self.output_format)

    def part_metadata(self, part, label: str, modifiers, weights: Optional[Weights]) -> Dict[str, Any]:
        """The weight sums of one part (``modifiers``: those written on it)."""
        metadata = {}
        if self.data_kind == "mc" and "weight" in part.fields:
            metadata["sum_weight_central"] = gak.sum(part.weight)
            if self.wo_btag_weights and weights is not None:
                partial = weights.partial_weight(include=list(self.wo_btag_weights))
                metadata["sum_weight_central_wo_bTagSF"] = gak.sum(part.weight / _at(partial, label))
        for modifier in modifiers:
            if self.sum_modifiers_matching is None or self.sum_modifiers_matching in modifier:
                metadata["sum_weight_" + modifier] = gak.sum(part["weight_" + modifier])
        return metadata

    def output(self, values: Dict[str, Any]) -> Any:
        """The saved output from ``{dataset: counters}``."""
        return values

    def finish(self, record, weights: Optional[Weights] = None, columns: Optional[Mapping[str, Any]] = None,
               context=None, keep=None) -> Dict[str, Any]:
        """The plan outputs: the counters and one part per chunk per shift label of ``context``.

        ``record`` is the flat output record (its ``weight`` column summed into
        ``sum_weight_central`` on MC); the nominal part also gets ``columns`` and, for each
        modifier of ``weights``, ``weight_<modifier>`` and ``sum_weight_<modifier>``. Shifted parts
        write ``weight`` (and ``weight_central``) without the factors added after ``end_corrections``.
        ``keep`` (a row mask, possibly varied) cuts each part after its sums.
        """
        if self.drop_lead_rho and self.output_format == "parquet":  # HiggsDNA's ROOT branch keeps them
            record = record[[field for field in record.fields if "lead_fixedGridRhoAll" not in field]]
        labels = ["nominal"]
        if context is not None:
            labels += [f"{family}_{tag}" for family, tags in gs.variations(context).items()
                       for tag, (kind, _) in tags.items() if kind == gs.Kind.SHIFT]
        writes = []
        if self.output_location is not None:
            if self.output_format not in ("parquet", "root"):
                raise ValueError(f"unknown --output-format {self.output_format!r}")
            part_codec = self.part_codec or (write_root if self.output_format == "root" else write_parquet)
            name = self.part_name()
            orders = list(self.write_orders)
            if weights is not None:
                orders.append(weights.set_order(metadata_prefixes=("sum_weight_",), labels=("nominal",)))
            for label in labels:
                codec = functools.partial(_write_part, codec=part_codec, lhe_index_sums=self.lhe_index_sums,
                                          orders=tuple(o for o in orders if o.applies(label, self.output_format)))
                part = gs.member_of(record, label)
                modifiers = []
                if label != "nominal" and weights is not None:
                    for key, column in weights.part_columns(label).items():
                        if key == "weight" or key in part.fields:
                            part = gak.with_field(part, column, key)
                if label == "nominal":
                    for key, column in (columns or {}).items():
                        part = gak.with_field(part, gs.member_of(column, "nominal"), key)
                    modifiers = weights.modifiers if weights is not None else []
                    for modifier in modifiers:
                        part = gak.with_field(part, gs.member_of(weights.weight(modifier=modifier), "nominal"), "weight_" + modifier)
                    if self.output_format == "root" and "weight" in part.fields:
                        # HiggsDNA assigns the LHE columns just before weight and the modifiers just after
                        # weight_central; only ROOT keeps column order
                        lhe = [k for k in (columns or {}) if k in part.fields]
                        added = ["weight_" + m for m in modifiers]
                        rest = [f for f in part.fields if f not in lhe and f not in added]
                        at = rest.index("weight")
                        rest[at:at] = lhe
                        at = rest.index("weight_central") + 1 if "weight_central" in rest else len(rest)
                        rest[at:at] = added
                        part = part[rest]
                metadata = {k: _at(v, label) for k, v in self.metadata.items()}
                metadata.update(self.part_metadata(part, label, modifiers, weights))
                metadata[_ROWS] = gak.num(part, axis=0)
                if keep is not None:
                    part = part[_at(keep, label)]
                writes.append(PartWrite(part, self.part_directory(label),
                                        name=name, codec=codec, metadata=metadata))
        return {"counters": self.counters, "writes": writes}
