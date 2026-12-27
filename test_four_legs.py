#!/usr/bin/env python3
"""
test_four_legs.py
=================
Checks that a four-legged body's joints go where its legs and back are
(place_four_legs), starting from the joints model's stock answer and running
the same steps /infer_joints does:

  * facing the camera: each foot, knee and hip in its own leg, the chest over
    the front legs and the pelvis over the back ones, left on -X;
  * with a tail hanging to the ground, or slanted legs;
  * drawn side-on, facing either way;
  * legs that touch: hips and back still spread front to back;
  * a missing leg joint is mirrored, and a person is left alone.

Usage
-----
  python test_four_legs.py

Synthetic shapes only; never touches the pipeline store or calls a model.
"""

import copy
import json

import numpy as np
import trimesh

import seg_server as s
import utils

_text = utils._QUADRUPED_EXAMPLE_JSON
STOCK = json.loads(_text[_text.index('{'):_text.rindex('}') + 1])
LEGS = [(end, side) for end in ('front', 'rear') for side in ('left', 'right')]


def _rod(a, b, radius):
    return trimesh.creation.cylinder(radius=radius, segment=[a, b], sections=16)


def horse(leg_x=0.17, leg_radius=0.07, splay=0.0, tail=False, turn=0):
    """Faces +Z, 1.6 long, its back at 1.0. splay moves the feet outward."""
    body = trimesh.creation.icosphere(subdivisions=4)
    body.apply_scale([0.28, 0.3, 0.8])
    body.apply_translation([0, 1.0, 0])
    parts = [body, _rod([0, 1.1, 0.6], [0, 1.6, 0.95], 0.12),
             _rod([0, 1.6, 0.85], [0, 1.5, 1.25], 0.11)]
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append(_rod([sx * (leg_x + splay), 0, sz * (0.55 + splay)],
                              [sx * leg_x, 0.95, sz * 0.55], leg_radius))
    if tail:
        parts.append(_rod([0, 1.0, -0.75], [0, 0.0, -1.0], 0.05))
    mesh = trimesh.util.concatenate(parts)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(turn), [0, 1, 0]))
    return mesh


def place(mesh, joints=STOCK, rig_type='quadruped', head_x=None):
    joints = copy.deepcopy(joints)
    if head_x is not None:
        for h in joints['joint_hints']:
            if h['name'] == 'joint_head':
                h['position_normalized']['x'] = head_x
    guesses = {h['name']: h['position_normalized']['z'] for h in joints['joint_hints']}
    joints = s.snap_joints_to_mesh(joints, mesh)
    joints = s.mesh_guided_joint_correction(joints, mesh, rig_type)
    joints = s.enforce_bilateral_symmetry(joints)
    joints = s.place_joint_depth(joints, mesh, guesses)
    joints = s.place_four_legs(joints, mesh, guesses)
    lo, size = mesh.vertices.min(axis=0), np.ptp(mesh.vertices, axis=0)
    return {h['name'].replace('joint_', ''):
            lo + size * [h['position_normalized'][k] for k in 'xyz']
            for h in joints['joint_hints']}


def near(got, want, within=0.05):
    assert np.linalg.norm(np.asarray(got) - want) < within, f'{got} should be near {want}'


def check_legs(at, splay=0.0, turned=lambda v: v):
    for end, side in LEGS:
        sx, sz = (-1 if side == 'left' else 1), (1 if end == 'front' else -1)
        def leg(y):
            out = splay * (1 - y / 0.95)
            return turned(np.array([sx * (0.17 + out), y, sz * (0.55 + out)]))
        foot, knee, hip = (at[f'{end}_{j}_{side}'] for j in ('foot', 'knee', 'hip'))
        assert foot[1] < 0.08 and 0.3 < knee[1] < 0.6 and 0.7 < hip[1] < 1.0, (foot, knee, hip)
        near(foot, leg(foot[1])); near(knee, leg(knee[1])); near(hip, leg(hip[1]), 0.08)
    near(at['chest'], turned(np.array([0, 1.0, 0.55])), 0.1)
    near(at['pelvis'], turned(np.array([0, 1.0, -0.55])), 0.1)
    near(at['spine'], turned(np.array([0, 1.0, 0])), 0.1)


def check_facing_the_camera():
    check_legs(place(horse()))
    check_legs(place(horse(splay=0.1)), splay=0.1)
    check_legs(place(horse(tail=True)))
    print('facing the camera, slanted legs, hanging tail: ok')


def check_side_on():
    for turn, head_x in ((90, 0.95), (-90, 0.05)):
        spin = trimesh.transformations.rotation_matrix(np.radians(turn), [0, 1, 0])[:3, :3]
        check_legs(place(horse(turn=turn), head_x=head_x), turned=lambda v: spin @ v)
    print('side-on, either way: ok')


def check_touching_legs():
    at = place(horse(leg_x=0.06, leg_radius=0.09))
    assert at['chest'][2] > 0.2 and at['pelvis'][2] < -0.2, (at['chest'], at['pelvis'])
    for side in ('left', 'right'):
        assert at[f'front_hip_{side}'][2] > 0.2 and at[f'rear_hip_{side}'][2] < -0.2, at
    print('touching legs: ok')


def check_missing_leg_is_mirrored():
    joints = copy.deepcopy(STOCK)
    joints['joint_hints'] = [h for h in joints['joint_hints']
                             if h['name'] not in ('joint_rear_foot_right', 'joint_front_knee_left')]
    check_legs(place(horse(), joints))
    print('missing leg joints: ok')


def check_person_left_alone():
    person = trimesh.util.concatenate([
        _rod([0, 0.8, 0], [0, 1.6, 0], 0.2),
        *(_rod([x * 0.12, 0, 0], [x * 0.12, 0.9, 0], 0.07) for x in (-1, 1))])
    joints = {'joint_hints': [{'name': n, 'position_normalized': {'x': x, 'y': y, 'z': 0.5}}
                              for n, x, y in (('joint_hip_left', 0.3, 0.5), ('joint_foot_left', 0.3, 0.02),
                                              ('joint_pelvis', 0.5, 0.5))]}
    after = s.place_four_legs(copy.deepcopy(joints), person, {})
    assert after == joints
    print('a person: ok')


if __name__ == '__main__':
    check_facing_the_camera()
    check_side_on()
    check_touching_legs()
    check_missing_leg_is_mirrored()
    check_person_left_alone()
