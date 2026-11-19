from typing import List, Optional

import awkward as ak
import numpy as np
import onnxruntime as ort
from graphed.preserve.externals import ONNX_PLUGIN, record_external

from higgs_dna.utils.misc_utils import as_nominal, is_deferred

_PAYLOADS = {}


def _payload(model_file: str) -> bytes:
    if model_file not in _PAYLOADS:
        with open(model_file, "rb") as f:
            _PAYLOADS[model_file] = f.read()
    return _PAYLOADS[model_file]


def predict(model_file: str, columns: List[ak.Array], width: Optional[int] = None):
    """The model's first output on the flat ``columns`` stacked as one float32 feature matrix.

    An (n, 1) output comes back flat, as the plugin gives it. Deferred columns go through graphed's ONNX plugin;
    ``width`` is the output's row width when it has one.
    """
    if is_deferred(columns[0]):
        # one positional feed, the columns stacked in their common dtype and cast to the graph's float32, as below
        raw = record_external(as_nominal(columns[0]).session, ONNX_PLUGIN, _payload(model_file), columns,
                              params={"args": [[f"${i}" for i in range(len(columns))]]},
                              output_type=(f"{width} * " if width else "") + "float64")
        # the plugin widens the model's float32 output to float64; narrowing back is exact
        return ak.values_astype(raw, np.float32)
    flat_input = np.stack([ak.to_numpy(column) for column in columns], axis=-1).astype(np.float32)
    session = ort.InferenceSession(model_file)
    out = session.run(None, {session.get_inputs()[0].name: flat_input})[0]
    return out.reshape(-1) if out.shape[1:] == (1,) else out
