import gzip
import io
import warnings
import weakref
from typing import List, Optional

import awkward as ak
import numpy
import xgboost
from graphed.preserve.externals import XGBOOST_PLUGIN, record_external

from higgs_dna.utils.misc_utils import as_nominal, is_deferred


def _get_gzip(fname: str) -> bytearray:
    return bytearray(gzip.open(fname, "rb").read())


_magics = {b"\x1f\x8b": _get_gzip}


def load_bdt(fname: str) -> Optional[xgboost.Booster]:
    try:
        bdt = xgboost.Booster()
        with open(fname, "rb") as f:
            magic = f.read(2)
            opener = _magics.get(magic, lambda x: x)
        bdt.load_model(opener(fname))
        remember_file(bdt, fname)
    except xgboost.core.XGBoostError as xgberr:
        warnings.warn(repr(xgberr))
        bdt = None
    except FileNotFoundError as fnferr:
        warnings.warn(repr(fnferr))
        bdt = None
    return bdt


_FILES: "weakref.WeakKeyDictionary[xgboost.Booster, str]" = weakref.WeakKeyDictionary()
_PAYLOADS: "weakref.WeakKeyDictionary[xgboost.Booster, bytes]" = weakref.WeakKeyDictionary()


def remember_file(booster: xgboost.Booster, fname: str) -> None:
    """Record the model file ``booster`` was loaded from; its bytes become the plugin payload when they are JSON."""
    _FILES[booster] = fname


def _payload(booster: xgboost.Booster) -> bytes:
    # built once, at the first deferred predict: the large models are slow to read and to serialize
    if booster not in _PAYLOADS:
        _PAYLOADS[booster] = _json_file(_FILES.get(booster)) or bytes(booster.save_raw("json"))
    return _PAYLOADS[booster]


def _json_file(fname: Optional[str]) -> Optional[bytes]:
    """The file's bytes when they are JSON or gzipped JSON, the plugin's formats; None otherwise."""
    if fname is None:
        return None
    with open(fname, "rb") as f:
        data = f.read()
    head = gzip.GzipFile(fileobj=io.BytesIO(data)).read(2) if data[:2] == b"\x1f\x8b" else data[:2]
    # XGBoost's UBJSON also opens with "{", then a type marker where JSON has a quote or whitespace
    return data if head[:1] == b"{" and head[1:2] in b' \t\r\n"}' else None


def predict(bdt: xgboost.Booster, columns: List[ak.Array], feature_names: List[str], empty: Optional[tuple] = None):
    """``bdt.predict`` over the stacked ``columns`` (``empty``: the shape an empty chunk's prediction takes).

    Deferred columns go through graphed's XGBoost plugin.
    """
    if is_deferred(columns[0]):
        # the plugin labels the columns with the booster's own names, so the eager feature_names check is made here
        if feature_names is not None and bdt.feature_names is not None and list(bdt.feature_names) != list(feature_names):
            raise ValueError(f"feature_names mismatch: {bdt.feature_names} {feature_names}")
        # the plugin widens predict's float32 to float64; narrowing back is exact
        width = f"{empty[1]} * " if empty is not None and len(empty) == 2 else ""
        raw = record_external(as_nominal(columns[0]).session, XGBOOST_PLUGIN, _payload(bdt), columns,
                              output_type=width + "float64")
        return ak.values_astype(raw, numpy.float32)
    matrix = numpy.column_stack([ak.to_numpy(column) for column in columns])
    pred = bdt.predict(xgboost.DMatrix(matrix, feature_names=feature_names))
    if empty is not None and len(pred) == 0:
        pred = numpy.empty(empty, dtype=numpy.float32)
    return pred
