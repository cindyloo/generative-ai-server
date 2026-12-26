#!/usr/bin/env python3
"""
test_move_joints.py
===================
Checks /joints/move: a joint dragged to a spot in the rigged model's space is
stored so that the next /rig (joints_from_model) puts it exactly there, the
joints it wasn't given stay put, and ?undo=true puts the last set back.

Usage
-----
  python test_move_joints.py

Uses a synthetic box mesh, and the pufferfish record 865fee5d too if
results/ has it. Never writes the real pipeline store.
"""

import copy
import os
import tempfile

import numpy as np
import trimesh

import seg_server
from seg_server import joints_from_model, move_joints
from test_tail import FakeStore

NAMES = ['joint_root', 'joint_pelvis', 'joint_spine', 'joint_head',
         'joint_shoulder_left', 'joint_elbow_left']


def _joints():
    return {
        'joint_hints': [{'name': n, 'position_normalized': {'x': 0.5, 'y': 0.2 + 0.1 * i, 'z': 0.5}}
                        for i, n in enumerate(NAMES)],
        'skeleton': [{'parent': a, 'child': b} for a, b in zip(NAMES, NAMES[1:])],
    }


def _placed(joints, glb_path):
    positions, _hierarchy, hints = joints_from_model(joints, glb_path)
    return {h['name']: np.array(p) for h, p in zip(hints, positions)}


def check_round_trip():
    """Dropped somewhere -> rigged exactly there; the rest don't move."""
    box = trimesh.creation.box(extents=(2.0, 3.0, 1.0))
    box.apply_translation((0.5, 1.5, -0.2))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'mesh.glb')
        box.export(path)
        joints = _joints()
        before = _placed(joints, path)

        target = [1.1, 2.4, 0.1]
        moved, unknown = move_joints(joints, {'joint_elbow_left': target,
                                              'joint_wing': [0, 0, 0]}, box.vertices)
        after = _placed(moved, path)

    assert unknown == ['joint_wing'], unknown
    assert np.allclose(after['joint_elbow_left'], target, atol=1e-3), after['joint_elbow_left']
    for name in NAMES[:-1]:
        assert np.allclose(after[name], before[name]), name
    assert moved['previous_joint_hints'] == joints['joint_hints']
    assert joints['joint_hints'][-1]['position_normalized']['x'] == 0.5, 'input untouched'
    print('round trip: ok')


def check_clamped_to_the_mesh():
    """A joint dragged off the model lands on its edge, not in mid-air."""
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    moved, _ = move_joints(_joints(), {'joint_head': [5.0, -5.0, 0.0]}, box.vertices)
    head = next(h for h in moved['joint_hints'] if h['name'] == 'joint_head')
    assert head['position_normalized'] == {'x': 1.0, 'y': 0.0, 'z': 0.5}, head
    print('clamped: ok')


def check_endpoint():
    """POST moves and marks the rig stale; undo restores; bad input refused."""
    mesh_path = 'results/865fee5d/865fee5d_mesh.glb'
    if not os.path.exists(mesh_path):
        print('endpoint: pufferfish mesh not in results/, skipped')
        return
    joints = _joints()
    store = FakeStore({'865fee5d': {'joints': copy.deepcopy(joints)},
                       'nojoints': {}})
    real_store = seg_server._store
    seg_server._store = store
    try:
        client = seg_server.app.test_client()
        moved = client.post('/joints/move?classify_id=865fee5d',
                            json={'positions': {'joint_elbow_left': [-0.5, 0.1, 0.0]}})
        assert moved.status_code == 200, moved.get_json()
        assert store.rig['865fee5d'] == 'stale'
        stored = store.joints['865fee5d']
        assert stored['moved_by_hand'] and stored['previous_joint_hints'] == joints['joint_hints']
        placed = _placed(stored, seg_server._joint_space_glb('865fee5d'))
        assert np.allclose(placed['joint_elbow_left'], [-0.5, 0.1, 0.0], atol=1e-3), placed

        store.records['865fee5d']['joints'] = stored
        undone = client.post('/joints/move?classify_id=865fee5d&undo=true')
        assert undone.status_code == 200, undone.get_json()
        assert store.joints['865fee5d']['joint_hints'] == joints['joint_hints']
        assert 'previous_joint_hints' not in store.joints['865fee5d']
        assert 'moved_by_hand' not in store.joints['865fee5d']

        store.records['865fee5d']['joints'] = copy.deepcopy(joints)
        assert client.post('/joints/move?classify_id=865fee5d&undo=true').status_code == 409
        assert client.post('/joints/move?classify_id=865fee5d',
                           json={'positions': {'joint_wing': [0, 0, 0]}}).status_code == 400
        assert client.post('/joints/move?classify_id=865fee5d',
                           json={'positions': {'joint_head': [0, 0]}}).status_code == 400
        assert client.post('/joints/move?classify_id=nojoints',
                           json={'positions': {'joint_head': [0, 0, 0]}}).status_code == 422
        assert client.post('/joints/move?classify_id=missing',
                           json={'positions': {'joint_head': [0, 0, 0]}}).status_code == 404
    finally:
        seg_server._store = real_store
    print('endpoint: ok')


def check_rigs_carry_their_id():
    """A rigged GLB says which record it is, so a client holding only the
    file can ask for it to be re-rigged; served ones too, however old."""
    import json
    import struct
    from seg_server import GLB_ID_KEY, stamp_glb_id

    def extras(glb):
        n = struct.unpack_from('<I', glb, 12)[0]
        return json.loads(glb[20:20 + n])['asset'].get('extras', {})

    box = trimesh.creation.box()
    plain = trimesh.exchange.gltf.export_glb(trimesh.Scene(box))
    stamped = stamp_glb_id(plain, 'abc123')
    assert extras(stamped)[GLB_ID_KEY] == 'abc123'
    assert stamp_glb_id(stamped, 'abc123') is stamped, 'already stamped: unchanged'
    assert trimesh.load(trimesh.util.wrap_as_stream(stamped), file_type='glb')
    assert stamp_glb_id(b'not a glb', 'x') == b'not a glb'

    path = 'results/865fee5d/865fee5d_rigged.glb'
    if not os.path.exists(path):
        print('rig ids: ok (pufferfish rig not in results/, serving skipped)')
        return
    with open(path, 'rb') as f:
        on_disk = f.read()
    served = seg_server.app.test_client().get('/results/865fee5d/865fee5d_rigged.glb')
    assert served.status_code == 200
    assert extras(served.data)[GLB_ID_KEY] == '865fee5d'
    with open(path, 'rb') as f:
        assert f.read() == on_disk, 'serving must not change the file'
    print('rig ids: ok')


if __name__ == '__main__':
    check_rigs_carry_their_id()
    check_round_trip()
    check_clamped_to_the_mesh()
    check_endpoint()
