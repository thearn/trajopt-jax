"""Immutable, lossless numerical checkpoints with per-array byte integrity.

Adjacent-element byte XOR and byte shuffling expose repeated floating-point
prefixes to ZIP compression. No floating-point arithmetic or quantization is
used; signed zeros, infinities and NaN payloads retain their original bits.
"""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np

FORMAT = 'xor-byte-shuffle-v1'
TEMPORAL_FORMAT = 'temporal-xor-byte-shuffle-v1'


def _metadata_digest(fields: object, format_name: str = FORMAT) -> str:
    encoded = json.dumps(dict(format=format_name, fields=fields), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def save_checkpoint(path: Path, state: Mapping[str, np.ndarray], *, temporal: bool = False, lzma: bool = False) -> None:
    """Create new evidence, optionally differencing time rows and using ZIP LZMA."""
    fields, arrays = [], {}
    for index, (name, value) in enumerate(state.items()):
        array = np.asarray(value)
        if not isinstance(name, str) or not name or array.dtype.kind not in 'biufc' or array.dtype.fields is not None:
            raise ValueError('Checkpoint fields require nonempty names and unstructured numerical arrays')
        raw = np.ascontiguousarray(array).view(np.uint8).reshape(-1, array.dtype.itemsize)
        if temporal:
            first, trailing = (array.shape[0], math.prod(array.shape[1:])) if array.ndim else (1, 1)
            raw = raw.reshape(first, trailing * array.dtype.itemsize)
        delta = raw.copy()
        delta[1:] = np.bitwise_xor(raw[1:], raw[:-1])
        arrays[f'a{index:05d}'] = np.ascontiguousarray(delta.reshape(-1, array.dtype.itemsize).T)
        fields.append(dict(name=name, dtype=array.dtype.str, shape=array.shape, sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
    format_name = TEMPORAL_FORMAT if temporal else FORMAT
    arrays['metadata'] = np.asarray(
        json.dumps(dict(format=format_name, fields=fields, metadata_sha256=_metadata_digest(fields, format_name)), allow_nan=False)
    )
    with Path(path).open('xb') as stream:
        if lzma:
            with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_LZMA) as packet:
                for name, array in arrays.items():
                    with packet.open(f'{name}.npy', 'w', force_zip64=True) as member:
                        np.lib.format.write_array(member, array, allow_pickle=False)
        else:
            np.savez_compressed(stream, **arrays)


def load_checkpoint(path: Path) -> dict[str, np.ndarray]:
    """Restore original field shapes/dtypes and reject altered or malformed bytes."""
    state = {}
    with np.load(path, allow_pickle=False) as packet:
        metadata = packet['metadata']
        if metadata.shape != () or metadata.dtype.kind != 'U':
            raise ValueError('Invalid checkpoint metadata')
        document = json.loads(metadata.item())
        if not isinstance(document, dict) or document.get('format') not in (FORMAT, TEMPORAL_FORMAT) or not isinstance(document.get('fields'), list):
            raise ValueError('Unknown checkpoint format')
        fields = document['fields']
        if set(document) != {'format', 'fields', 'metadata_sha256'} or document['metadata_sha256'] != _metadata_digest(fields, document['format']):
            raise ValueError('Checkpoint metadata integrity failed')
        expected = {'metadata', *(f'a{i:05d}' for i in range(len(fields)))}
        if len(packet.files) != len(expected) or set(packet.files) != expected:
            raise ValueError('Checkpoint fields are missing or unexpected')
        for index, field in enumerate(fields):
            if not isinstance(field, dict) or set(field) != {'name', 'dtype', 'shape', 'sha256'}:
                raise ValueError('Invalid checkpoint field metadata')
            name, shape = field['name'], field['shape']
            if (
                not isinstance(name, str)
                or not name
                or name in state
                or not isinstance(shape, list)
                or any(type(n) is not int or n < 0 for n in shape)
            ):
                raise ValueError('Invalid checkpoint field name or shape')
            dtype = np.dtype(field['dtype'])
            if dtype.kind not in 'biufc' or dtype.fields is not None:
                raise ValueError('Unsupported checkpoint field dtype')
            delta = packet[f'a{index:05d}']
            if delta.dtype != np.uint8 or delta.shape != (dtype.itemsize, math.prod(shape)):
                raise ValueError('Checkpoint byte dimensions do not match the declared field')
            rows = delta.T
            if document['format'] == TEMPORAL_FORMAT:
                first, trailing = (shape[0], math.prod(shape[1:])) if shape else (1, 1)
                rows = rows.reshape(first, trailing * dtype.itemsize)
            raw = np.ascontiguousarray(np.bitwise_xor.accumulate(rows, axis=0))
            if hashlib.sha256(raw.tobytes()).hexdigest() != field['sha256']:
                raise ValueError(f'Checkpoint byte integrity failed for {name}')
            state[name] = raw.view(dtype).reshape(shape)
    return state
