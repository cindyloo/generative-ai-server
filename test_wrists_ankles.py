#!/usr/bin/env python3
"""
test_wrists_ankles.py
=====================
Checks add_wrists_ankles(): a wrist goes between each elbow and hand, and an
ankle between each knee and foot, where the limb is thinnest before the hand
or foot widens; the skeleton runs elbow -> wrist -> hand and
knee -> ankle -> foot; and cached records gain them without a model call.

Usage
-----
  python test_wrists_ankles.py

Uses a synthetic figure: arms straight out (a T-pose) that narrow to a wrist
at a known place before a wide hand, and legs that narrow to an ankle above
a long flat foot.
"""

import copy

import numpy as np
import trimesh

import seg_server
from seg_server import add_wrists_ankles, wrist_ankle_place

# The figure's own measurements (metres), so the right answers are known.
ELBOW_X, WRIST_X, HAND_TIP_X = 0.45, 0.70, 0.90     # along each arm, from x=0
KNEE_Y, ANKLE_Y, SOLE_Y = 0.45, 0.10, 0.0           # down each leg
HIP_X = 0.12


def _limb(profile, axis_to, at):
    """A limb as one surface: `profile` is [(radius, distance along)], turned
    about its axis, then pointed along `axis_to` from `at`."""
    radii, along = zip(*profile)
    line = np.column_stack([[0.0, *radii, 0.0], [along[0], *along, along[-1]]])
    limb = trimesh.creation.revolve(line, sections=32)   # about +Z
    rot = trimesh.geometry.align_vectors([0, 0, 1], axis_to)
    limb.apply_transform(rot)
    limb.apply_translation(at)
    return limb


def synthetic_figure():
    """Arms straight out (a T-pose) at y=1.3: an upper arm and forearm as one
    tube that narrows to a wrist at WRIST_X, then a wide flat hand out to
    HAND_TIP_X. Legs down from y=0.8: a tube that narrows to an ankle at
    ANKLE_Y, over a long flat foot pointing forward (+Z)."""
    parts = []
    body = trimesh.creation.box(extents=[0.4, 0.6, 0.2])
    body.apply_translation([0, 1.1, 0])
    parts.append(body)
    for sign in (-1, 1):
        parts.append(_limb([(0.06, 0.2), (0.06, ELBOW_X), (0.05, ELBOW_X + 0.05),
                            (0.025, WRIST_X), (0.03, WRIST_X + 0.02)],
                           [sign, 0, 0], [0, 1.3, 0]))
        hand = trimesh.creation.box(extents=[HAND_TIP_X - WRIST_X - 0.02, 0.16, 0.06])
        hand.apply_translation([sign * (WRIST_X + 0.02 + HAND_TIP_X) / 2, 1.3, 0])
        # Down from the hip: distances along are 0.8 - y.
        parts.append(_limb([(0.07, 0.0), (0.06, 0.8 - KNEE_Y),
                            (0.055, 0.8 - ANKLE_Y - 0.08), (0.035, 0.8 - ANKLE_Y),
                            (0.04, 0.8 - ANKLE_Y + 0.02)],
                           [0, -1, 0], [sign * HIP_X, 0.8, 0]))
        foot = trimesh.creation.box(extents=[0.12, ANKLE_Y - 0.015, 0.3])
        foot.apply_translation([sign * HIP_X, (ANKLE_Y - 0.015) / 2, 0.08])
        parts += [hand, foot]
    mesh = trimesh.util.concatenate(parts)
    return trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(
        mesh.vertices, mesh.faces, max_edge=0.02))


def _joints(mesh):
    v = np.asarray(mesh.vertices)
    bmin, brange = v.min(0), v.max(0) - v.min(0)

    def norm(x, y, z=0.0):
        n = (np.array([x, y, z]) - bmin) / brange
        return {'x': float(n[0]), 'y': float(n[1]), 'z': float(n[2])}

    places = {'joint_pelvis': norm(0, 0.8)}
    for side, sign in (('left', -1), ('right', 1)):
        places[f'joint_elbow_{side}'] = norm(sign * ELBOW_X, 1.3)
        places[f'joint_hand_{side}'] = norm(sign * HAND_TIP_X, 1.3)
        places[f'joint_knee_{side}'] = norm(sign * HIP_X, KNEE_Y)
        # As mesh_guided_joint_correction places it: the sole's middle.
        places[f'joint_foot_{side}'] = norm(sign * HIP_X, SOLE_Y + 0.02, 0.06)
    hints = [{'name': n, 'body_part': n.split('_')[1], 'deforms_mesh': True,
              'position_normalized': p} for n, p in places.items()]
    skeleton = []
    for side in ('left', 'right'):
        skeleton += [{'parent': f'joint_elbow_{side}', 'child': f'joint_hand_{side}'},
                     {'parent': f'joint_knee_{side}', 'child': f'joint_foot_{side}'}]
    return {'joint_hints': hints, 'skeleton': skeleton}


def world(mesh, p):
    v = np.asarray(mesh.vertices)
    bmin, brange = v.min(0), v.max(0) - v.min(0)
    return bmin + np.array([p['x'], p['y'], p['z']]) * brange


def check_synthetic():
    mesh = synthetic_figure()
    out = add_wrists_ankles(_joints(mesh), mesh)
    hints = {h['name']: h for h in out['joint_hints']}
    edges = {(b['parent'], b['child']) for b in out['skeleton']}
    for side, sign in (('left', -1), ('right', 1)):
        wrist = world(mesh, hints[f'joint_wrist_{side}']['position_normalized'])
        assert abs(wrist[0] - sign * WRIST_X) < 0.04, (side, wrist)
        assert abs(wrist[1] - 1.3) < 0.02, (side, wrist)
        ankle = world(mesh, hints[f'joint_ankle_{side}']['position_normalized'])
        assert abs(ankle[1] - ANKLE_Y) < 0.05, (side, ankle)
        assert abs(ankle[0] - sign * HIP_X) < 0.02, (side, ankle)
        assert hints[f'joint_wrist_{side}']['body_part'] == 'wrist'
        assert hints[f'joint_ankle_{side}']['body_part'] == 'ankle'
        assert (f'joint_elbow_{side}', f'joint_wrist_{side}') in edges
        assert (f'joint_wrist_{side}', f'joint_hand_{side}') in edges
        assert (f'joint_knee_{side}', f'joint_ankle_{side}') in edges
        assert (f'joint_ankle_{side}', f'joint_foot_{side}') in edges
        assert (f'joint_elbow_{side}', f'joint_hand_{side}') not in edges
    # Twice is the same as once.
    again = add_wrists_ankles(copy.deepcopy(out), mesh)
    assert len(again['joint_hints']) == len(out['joint_hints'])
    assert len(again['skeleton']) == len(out['skeleton'])
    print('synthetic: ok')


def check_plain_tube_and_missing_limbs():
    # A tube that never narrows: the default place, not a random slice.
    tube = _limb([(0.05, -0.5), (0.05, 0.5)], [0, 0, 1], [0, 0, 0])
    tube = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(
        tube.vertices, tube.faces, max_edge=0.02))
    t, _where = wrist_ankle_place(np.asarray(tube.vertices), np.array([0, 0, 0.5]),
                                  np.array([0, 0, -0.5]))
    assert t == seg_server._WRIST_ANKLE_DEFAULT_T, t
    # No arms (a tomato with legs), no legs (a fish): nothing to add.
    mesh = synthetic_figure()
    armless = _joints(mesh)
    armless['joint_hints'] = [h for h in armless['joint_hints']
                              if 'elbow' not in h['name'] and 'hand' not in h['name']]
    out = add_wrists_ankles(armless, mesh)
    names = {h['name'] for h in out['joint_hints']}
    assert not any('wrist' in n for n in names)
    assert 'joint_ankle_left' in names
    print('plain tube and missing limbs: ok')


class FakeStore:
    def __init__(self, records):
        self.records, self.joints, self.rig = records, {}, {}

    def get(self, classify_id):
        return copy.deepcopy(self.records.get(classify_id))

    def upsert_joints(self, classify_id, joints):
        self.joints[classify_id] = joints

    def set_rig_status(self, classify_id, status, error=None):
        self.rig[classify_id] = status


def check_cached_records(tmp_dir):
    """A record stored before wrists and ankles gets them on a cache hit,
    with no model call, and its rig is marked stale; one that has them is
    left alone."""
    import os
    mesh = synthetic_figure()
    path = os.path.join(tmp_dir, 'mesh.glb')
    mesh.export(path)
    old = {'classify': {'object_type': 'cartoon kid'}, 'joints': _joints(mesh)}
    store = FakeStore({'kid1': old})
    real = (seg_server._store, seg_server.classify_joints_with_vision,
            seg_server.ps._resolve_path)

    def no_vision(*a, **k):
        raise AssertionError('the vision model must not be called')

    seg_server._store = store
    seg_server.classify_joints_with_vision = no_vision
    seg_server.ps._resolve_path = lambda _id, name: (
        path if name == 'mesh.glb' else os.path.join(tmp_dir, 'missing-' + name))
    try:
        client = seg_server.app.test_client()
        out = client.post('/infer_joints?classify_id=kid1&cached_only=true').get_json()
        names = {h['name'] for h in out['joint_hints']}
        assert {'joint_wrist_left', 'joint_ankle_right'} <= names, names
        assert store.rig.get('kid1') == 'stale'

        store.records['kid1']['joints'] = store.joints['kid1']
        store.rig.clear()
        client.post('/infer_joints?classify_id=kid1&cached_only=true')
        assert 'kid1' not in store.rig, 'nothing new, so the rig stays'
    finally:
        (seg_server._store, seg_server.classify_joints_with_vision,
         seg_server.ps._resolve_path) = real
    print('cached records: ok')


if __name__ == '__main__':
    import tempfile
    check_synthetic()
    check_plain_tube_and_missing_limbs()
    with tempfile.TemporaryDirectory() as tmp:
        check_cached_records(tmp)
