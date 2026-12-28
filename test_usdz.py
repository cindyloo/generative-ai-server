#!/usr/bin/env python3
"""
test_usdz.py
============
Checks POST /convert_to_usdz with a GLB as the body: the USDZ comes straight
back, its moves in the order the GLB has them (the avatar app puts the ones a
child made first) rather than walk or idle first; anything else is refused.

Usage
-----
  python test_usdz.py

The conversion itself needs Blender (BLENDER_PATH) and is skipped without it.
"""

import json
import os
import struct
import tempfile

import seg_server


def animated_glb(names):
    """A triangle that slides sideways, once per name."""
    points = struct.pack('<9f', 0, 0, 0, 1, 0, 0, 0, 1, 0)
    times = struct.pack('<2f', 0, 1)
    moves = struct.pack('<6f', 0, 0, 0, 1, 0, 0)
    binary = points + times + moves
    doc = {
        'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}],
        'nodes': [{'name': 'thing', 'mesh': 0}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0}}]}],
        'buffers': [{'byteLength': len(binary)}],
        'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': 36},
                        {'buffer': 0, 'byteOffset': 36, 'byteLength': 8},
                        {'buffer': 0, 'byteOffset': 44, 'byteLength': 24}],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3',
             'min': [0, 0, 0], 'max': [1, 1, 0]},
            {'bufferView': 1, 'componentType': 5126, 'count': 2, 'type': 'SCALAR',
             'min': [0], 'max': [1]},
            {'bufferView': 2, 'componentType': 5126, 'count': 2, 'type': 'VEC3'}],
        'animations': [{'name': n,
                        'samplers': [{'input': 1, 'output': 2}],
                        'channels': [{'sampler': 0,
                                      'target': {'node': 0, 'path': 'translation'}}]}
                       for n in names],
    }
    payload = json.dumps(doc).encode()
    payload += b' ' * (-len(payload) % 4)
    body = (struct.pack('<I4s', len(payload), b'JSON') + payload
            + struct.pack('<I4s', len(binary), b'BIN\0') + binary)
    return struct.pack('<4sII', b'glTF', 2, 12 + len(body)) + body


def check_refusals(client):
    assert client.post('/convert_to_usdz').status_code == 400
    assert client.post('/convert_to_usdz', data=b'a picture').status_code == 400


def check_move_order():
    """In file order for a posted model; the usual lead for the builder's own."""
    names = ['zoom, then stop', 'walk', 'bow']
    with tempfile.TemporaryDirectory() as tmp:
        glb, usdz = os.path.join(tmp, 'a.glb'), os.path.join(tmp, 'a.usdz')
        with open(glb, 'wb') as f:
            f.write(animated_glb(names))
        _, clips = seg_server.convert_glb_to_usdz(glb, usdz, clip_order=())
        assert [c['name'] for c in clips] == names, clips
        for before, after in zip(clips, clips[1:]):
            assert before['start'] < before['end'] < after['start'], clips
        _, clips = seg_server.convert_glb_to_usdz(glb, usdz)
        assert [c['name'] for c in clips] == ['walk', 'zoom, then stop', 'bow'], clips


def check_posted_model(client):
    answer = client.post('/convert_to_usdz', data=animated_glb(['hop']),
                         content_type='model/gltf-binary')
    assert answer.status_code == 200, answer.data
    assert answer.headers['Content-Type'] == 'model/vnd.usdz+zip'
    assert answer.data[:4] == b'PK\x03\x04'   # a USDZ is a zip


if __name__ == '__main__':
    client = seg_server.app.test_client()
    check_refusals(client)
    if os.path.exists(seg_server._blender_bin()):
        check_move_order()
        check_posted_model(client)
        print('USDZ checks passed')
    else:
        print('Refusals passed; no Blender here, so the conversion was skipped')
