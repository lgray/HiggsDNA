"""Record and run a Pipeline.finish with twelve weights in this process; print its IR digest and whether the part has coffea's order here."""
import hashlib
import json
import operator
import os
import sys
import pathlib

import graphed
import numpy as np
import pyarrow.parquet as pq
from coffea.analysis_tools import Weights as CoffeaWeights
from graphed.awkward import gak
from graphed.core import SequentialRunner

sys.path.insert(0, os.path.dirname(__file__))
import test_pipeline as tp  # noqa: E402
from higgs_dna.workflows.pipeline import Pipeline, Weights  # noqa: E402

tmp = sys.argv[1]
events, path, uuid = tp._events(pathlib.Path(tmp), steps=((0, 6),))
proc = tp._processor([], output_location=os.path.join(tmp, "dump"), output_format="parquet", part_uuids={path: uuid}, dataset_name="ds",
                     metadata={}, counters={}, wo_btag_weights=tuple(f"w{i}" for i in range(0, 12, 2)))
lead = gak.firsts(events.Photon.pt)
sel = ~gak.is_none(lead)
weights = Weights(events.genWeight[sel], storeIndividual=True)
for i in range(12):
    w = gak.ones_like(lead[sel], dtype="float64") * (1.0 + i / 7.0)
    weights.add(f"w{i}", w, w * 1.1, w * 0.9)
record = gak.zip({"pt": lead[sel], "weight": weights.weight()}, depth_limit=1)
out = Pipeline.finish(proc, record, weights)
digests = []
plan = graphed.aggregate_plan(*out["counters"].values(), writes=out["writes"], reduce=list, combine=operator.add, empty=list,
                              on_compiled=lambda c: digests.append(hashlib.sha256(c.ir).hexdigest()))
SequentialRunner().run(plan)

gw = np.array([1.5, -2.0, 1.0, 0.5], np.float32)
coffea = CoffeaWeights(len(gw), storeIndividual=True)
coffea._weight = gw.copy()
for i in range(12):
    w = np.full(len(gw), 1.0 + i / 7.0)
    coffea.add(f"w{i}", w, w * 1.1, w * 0.9)
t = pq.read_table(os.path.join(tmp, "dump", "ds", "nominal", f"{uuid}_Events_0-6.parquet"))
meta = {k.decode(): v.decode() for k, v in t.schema.metadata.items()}
modifiers = ["weight_" + m for m in coffea.variations]
print(json.dumps({
    "digests": digests,
    "columns": t.column_names == sorted(t.column_names),  # HiggsDNA sorts parquet columns; ROOT keeps the set order
    "metadata": [k for k in meta if k.startswith("sum_weight_w")] == ["sum_" + m for m in modifiers],
    "partial": meta["sum_weight_central_wo_bTagSF"] == str(np.sum(coffea.weight() / coffea.partial_weight(include=list(proc.wo_btag_weights)))),
}))
