"""Lossless native checkpoint recording and corruption refusal."""

import json

import numpy as np
import pytest

from trajopt_jax.checkpoint import load_checkpoint, save_checkpoint


@pytest.mark.parametrize('temporal,lzma', [(False, False), (True, False), (True, True)])
def test_checkpoint_preserves_native_bits_shapes_and_endianness(tmp_path, temporal, lzma):
    payloads = np.array([0x7FF8000000000023, 0x7FF0000000000000, 0xFFF0000000000000, 0x8000000000000000, 0], np.uint64)
    state = {
        'X': np.arange(24, dtype=np.float64).reshape(6, 4)[:, ::-1],
        'filter': payloads.view(np.float64),
        'empty': np.empty((7, 0), np.float64),
        'empty_first': np.empty((0, 3), np.float64),
        'mu': np.array(0.1),
        'counts': np.arange(8, dtype='>i4'),
        'flags': np.array([True, False]),
    }
    path = tmp_path / 'state.delta.npz'
    save_checkpoint(path, state, temporal=temporal, lzma=lzma)
    restored = load_checkpoint(path)
    assert list(restored) == list(state)
    for name, original in state.items():
        assert restored[name].shape == original.shape and restored[name].dtype == original.dtype
        assert restored[name].tobytes() == original.tobytes()
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_checkpoint(path, state)
    assert path.read_bytes() == before


@pytest.mark.parametrize('corruption', ['value', 'shape', 'missing', 'duplicate'])
@pytest.mark.parametrize('temporal', [False, True])
def test_checkpoint_rejects_corruption_even_with_valid_zip_crc(tmp_path, corruption, temporal):
    path = tmp_path / 'original.delta.npz'
    save_checkpoint(path, {'X': np.arange(12, dtype=np.float64).reshape(3, 4), 'mu': np.array(0.1)}, temporal=temporal)
    with np.load(path, allow_pickle=False) as packet:
        arrays = {name: packet[name].copy() for name in packet.files}
    metadata = json.loads(arrays['metadata'].item())
    if corruption == 'value':
        arrays['a00000'][0, 0] ^= 1
    elif corruption == 'shape':
        metadata['fields'][0]['shape'] = [4, 4]
    elif corruption == 'missing':
        del arrays['a00001']
    else:
        metadata['fields'][1]['name'] = 'X'
    arrays['metadata'] = np.asarray(json.dumps(metadata))
    bad = tmp_path / 'bad.delta.npz'
    with bad.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    with pytest.raises(ValueError, match='integrity|dimensions|missing|name'):
        load_checkpoint(bad)


def test_checkpoint_refuses_object_fields_without_creating_evidence(tmp_path):
    path = tmp_path / 'bad.delta.npz'
    with pytest.raises(ValueError, match='numerical'):
        save_checkpoint(path, {'X': np.array([object()], dtype=object)})
    assert not path.exists()
