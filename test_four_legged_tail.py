#!/usr/bin/env python3
"""
test_four_legged_tail.py
========================
Checks a four-legged animal's tail (add_tail) and ankles (add_wrists_ankles):

  * a tail that hangs to the ground, stands up, or sticks out and bends gets a
    joint where it meets the rump and another halfway along it, whichever way
    the animal faces;
  * a body with no tail, or a stub, gets none;
  * each of the four legs gets an ankle inside it, between knee and foot;
  * joints stored before this gain both without a model call.

Usage
-----
  python test_four_legged_tail.py

Synthetic shapes only; never touches the pipeline store or calls a model.
"""

import copy
import json
import os
import tempfile

import numpy as np
import trimesh

import seg_server as s
from test_four_legs import LEGS, STOCK, horse, place


def _rod(a, b, radius):
    rod = trimesh.creation.cylinder(radius=radius, segment=[a, b], sections=16)
    return trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(rod.vertices, rod.faces, 0.06))


#: name -> the tail's middle line from the rump out, or None.
TAILS = {
    'hanging': [[0, 1.05, -0.75], [0, 0.1, -0.95]],
    'up':      [[0, 1.05, -0.72], [0, 1.75, -0.95]],
    'bent':    [[0, 1.1, -0.72], [0, 1.0, -1.0], [0, 0.4, -1.02]],
    'stub':    [[0, 1.05, -0.75], [0, 1.08, -0.88]],
    'none':    None,
}


def animal(line, turn=0):
    parts = [horse()]
    if line:
        parts += [_rod(a, b, 0.05) for a, b in zip(line, line[1:])]
    mesh = trimesh.util.concatenate(parts)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(turn), [0, 1, 0]))
    return mesh


def joints_for(mesh, head_x=None):
    """The stock joints, put in the legs as /infer_joints does."""
    joints, lo, size = copy.deepcopy(STOCK), mesh.bounds[0], mesh.extents
    where = place(mesh, head_x=head_x)
    for h in joints['joint_hints']:
        n = (where[h['name'].replace('joint_', '')] - lo) / size
        h['position_normalized'] = {k: float(v) for k, v in zip('xyz', n)}
    return joints


def world(mesh, joints):
    return {h['name'].replace('joint_', ''): mesh.bounds[0] + mesh.extents
            * [h['position_normalized'][k] for k in 'xyz'] for h in joints['joint_hints']}


def off_line(point, line):
    """How far a point is from a line of segments."""
    best = np.inf
    for a, b in zip(np.array(line, float), np.array(line[1:], float)):
        t = np.clip((point - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        best = min(best, np.linalg.norm(point - (a + t * (b - a))))
    return best


def check_tails():
    for name, line in TAILS.items():
        for turn, head_x in ((0, None), (90, 0.95), (-90, 0.05)):
            mesh = animal(line, turn)
            joints = s.add_tail(joints_for(mesh, head_x), mesh, 'brown horse')
            at = world(mesh, joints)
            if name in ('stub', 'none'):
                assert 'tail_base' not in at, (name, turn, at['tail_base'])
                continue
            back = trimesh.transformations.rotation_matrix(np.radians(-turn), [0, 1, 0])[:3, :3]
            base, tip = back @ at['tail_base'], back @ at['tail_tip']
            assert off_line(base, line) < 0.13, (name, turn, base)
            assert np.linalg.norm(base - line[0]) < 0.2, (name, turn, base)
            assert off_line(tip, line) < 0.06, (name, turn, tip)
            length = sum(np.linalg.norm(np.subtract(b, a)) for a, b in zip(line, line[1:]))
            assert 0.3 * length < np.linalg.norm(tip - base) < 0.75 * length, (name, turn, tip)
            edges = [(b['parent'], b['child']) for b in joints['skeleton']]
            assert ('joint_pelvis', 'joint_tail_base') in edges
            assert ('joint_tail_base', 'joint_tail_tip') in edges
            again = s.add_tail(copy.deepcopy(joints), mesh, 'brown horse')
            assert again == joints
    print('tails, three ways round: ok')


def check_ankles():
    mesh = animal(None)
    joints = s.add_wrists_ankles(joints_for(mesh), mesh)
    at = world(mesh, joints)
    edges = {(b['parent'], b['child']) for b in joints['skeleton']}
    for end, side in LEGS:
        knee, ankle, foot = (at[f'{end}_{j}_{side}'] for j in ('knee', 'ankle', 'foot'))
        assert foot[1] < ankle[1] < knee[1], (end, side)
        assert np.linalg.norm((ankle - foot)[[0, 2]]) < 0.05, (end, side, ankle, foot)
        assert (f'joint_{end}_knee_{side}', f'joint_{end}_ankle_{side}') in edges
        assert (f'joint_{end}_ankle_{side}', f'joint_{end}_foot_{side}') in edges
        assert (f'joint_{end}_knee_{side}', f'joint_{end}_foot_{side}') not in edges
    print('four ankles: ok')


def check_stored_joints_gain_them():
    mesh = animal(TAILS['bent'])
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'mesh.glb')
        mesh.export(path)
        kept = {}

        class Store:
            def upsert_joints(self, _id, joints): kept['joints'] = joints
            def set_rig_status(self, _id, status): kept['status'] = status
        saved = s._store, s.ps._resolve_path
        s._store, s.ps._resolve_path = Store(), lambda _id, _name: path
        try:
            record = {'joints': joints_for(mesh), 'classify': {'object_type': 'brown horse'}}
            before = json.dumps(record)
            names = {h['name'] for h in s._upgrade_cached_joints('x', record)['joint_hints']}
        finally:
            s._store, s.ps._resolve_path = saved
    assert {'joint_tail_base', 'joint_rear_ankle_left', 'joint_front_ankle_right'} <= names, names
    assert kept['status'] == 'stale' and json.dumps(record) == before
    print('stored joints gain them: ok')


if __name__ == '__main__':
    check_tails()
    check_ankles()
    check_stored_joints_gain_them()
