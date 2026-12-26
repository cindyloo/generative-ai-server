#!/usr/bin/env python3
"""
test_orientation.py
===================
Checks that joints land the right way round whatever way a model faces:

  * place_joint_depth puts each joint inside the mesh along the depth axis,
    using the joints model's depth guess (0 = front, +Z) only to choose
    between parts — a turtle facing the camera gets its front legs at the
    front and its back legs at the back;
  * a humanoid's arm joints sit in the middle of the arm, wherever it is;
  * add_tail finds the back of the body: -Z for a fish facing the camera,
    the side away from the head for a fish drawn side-on.

Usage
-----
  python test_orientation.py

Synthetic boxes and ellipsoids only; never touches the pipeline store.
"""

import numpy as np
import trimesh

from seg_server import add_tail, place_joint_depth


def _box(extents, centre):
    b = trimesh.creation.box(extents=extents)
    b.apply_translation(centre)
    return b


def _norm(mesh, world):
    v = mesh.vertices
    lo, rng = v.min(axis=0), np.ptp(v, axis=0)
    n = (np.asarray(world, dtype=float) - lo) / rng
    return {'x': float(n[0]), 'y': float(n[1]), 'z': float(n[2])}


def _world(mesh, p):
    v = mesh.vertices
    return v.min(axis=0) + np.array([p['x'], p['y'], p['z']]) * np.ptp(v, axis=0)


def _hint(name, p):
    return {'name': name, 'position_normalized': dict(p)}


def check_turtle_facing_the_camera():
    """Front and back legs overlap in the front view; depth guesses decide."""
    body = _box((1.0, 0.4, 1.6), (0, 0.5, 0))
    legs = [_box((0.15, 0.4, 0.15), (sx * 0.35, 0.15, sz * 0.6))
            for sx in (-1, 1) for sz in (-1, 1)]
    turtle = trimesh.util.concatenate([body, *legs])
    # The joints model's view: x/y from the picture, z its guess (0 = front).
    front_foot = _norm(turtle, (-0.35, 0.02, 0)); front_foot['z'] = 0.2
    back_foot = _norm(turtle, (-0.35, 0.02, 0)); back_foot['z'] = 0.8
    head = _norm(turtle, (0, 0.6, 0)); head['z'] = 0.05
    joints = {'joint_hints': [_hint('joint_front_foot_left', front_foot),
                              _hint('joint_rear_foot_left', back_foot),
                              _hint('joint_head', head)]}
    guesses = {h['name']: h['position_normalized']['z'] for h in joints['joint_hints']}

    placed = place_joint_depth(joints, turtle, guesses)
    by = {h['name']: _world(turtle, h['position_normalized']) for h in placed['joint_hints']}
    assert by['joint_front_foot_left'][2] > 0.5, by['joint_front_foot_left']   # front leg: +Z
    assert by['joint_rear_foot_left'][2] < -0.5, by['joint_rear_foot_left']    # back leg: -Z
    assert abs(by['joint_front_foot_left'][2] - 0.6) < 0.05                    # its middle
    # The head guess says front, but along that line there's only the body:
    # so the body's middle, not mid-air in front of it.
    assert abs(by['joint_head'][2]) < 0.05, by['joint_head']
    print('turtle facing the camera: ok')


def check_humanoid_arm():
    """An arm held forward of the torso: the hand goes in the arm, not at the
    model's middle depth where there is nothing."""
    torso = _box((0.5, 1.0, 0.3), (0, 1.0, 0))
    arm = _box((0.6, 0.12, 0.12), (0.55, 1.3, 0.25))
    person = trimesh.util.concatenate([torso, arm])
    hand = _norm(person, (0.8, 1.3, 0))          # a guess of 0.5, the default
    hand['z'] = 0.5
    chest = _norm(person, (0, 1.2, 0)); chest['z'] = 0.5
    joints = {'joint_hints': [_hint('joint_hand_right', hand), _hint('joint_chest', chest)]}

    placed = place_joint_depth(joints, person, {'joint_hand_right': 0.5, 'joint_chest': 0.5})
    by = {h['name']: _world(person, h['position_normalized']) for h in placed['joint_hints']}
    assert abs(by['joint_hand_right'][2] - 0.25) < 0.02, by['joint_hand_right']
    assert abs(by['joint_chest'][2]) < 0.02, by['joint_chest']
    print('humanoid arm: ok')


def check_a_joint_just_off_the_mesh_finds_it():
    """Between the legs, say: looks a little to the side."""
    legs = trimesh.util.concatenate([_box((0.1, 0.8, 0.1), (sx * 0.08, 0.4, 0.3))
                                     for sx in (-1, 1)])
    between = _norm(legs, (0.0, 0.5, 0)); between['z'] = 0.5
    joints = {'joint_hints': [_hint('joint_pelvis', between)]}
    placed = place_joint_depth(joints, legs, {})
    z = _world(legs, placed['joint_hints'][0]['position_normalized'])[2]
    assert abs(z - 0.3) < 0.02, z
    print('a joint just off the mesh: ok')


def _fish(long_axis):
    """An ellipsoid body with a thin fan of a tail at the -long_axis end."""
    body = trimesh.creation.icosphere(subdivisions=3)
    stretch = np.ones(3); stretch[long_axis] = 1.0
    body.apply_scale([0.6 if i != long_axis else 1.0 for i in range(3)])
    fin_extents = [0.05, 0.6, 0.05]
    fin_extents[long_axis] = 0.5
    centre = [0, 0, 0]
    centre[long_axis] = -1.15
    if long_axis == 0:
        fin_extents[2] = 0.6
    tail = _box(fin_extents, centre)
    return trimesh.util.concatenate([body, tail])


def check_side_on_fish_tail():
    """Drawn side-on: the head is off to +X, so the tail goes at -X."""
    fish = _fish(long_axis=0)
    joints = {'joint_hints': [
        _hint('joint_pelvis', _norm(fish, (0.0, 0, 0))),
        _hint('joint_head', _norm(fish, (0.8, 0.1, 0))),
    ], 'skeleton': [{'parent': 'joint_pelvis', 'child': 'joint_head'}]}
    out = add_tail(joints, fish, 'cartoon fish')
    tail = {h['name']: _world(fish, h['position_normalized'])
            for h in out['joint_hints'] if 'tail' in h['name']}
    assert set(tail) == {'joint_tail_base', 'joint_tail_tip'}, tail
    assert tail['joint_tail_tip'][0] < -1.1, tail['joint_tail_tip']
    assert tail['joint_tail_tip'][0] < tail['joint_tail_base'][0] < 0, tail
    print('side-on fish tail: ok', np.round(tail['joint_tail_tip'], 2))


def check_facing_fish_tail_is_still_behind():
    """Facing the camera: head above the pelvis, tail at -Z as before."""
    fish = _fish(long_axis=2)
    joints = {'joint_hints': [
        _hint('joint_pelvis', _norm(fish, (0, 0, 0))),
        _hint('joint_head', _norm(fish, (0, 0.5, 0.1))),
    ], 'skeleton': [{'parent': 'joint_pelvis', 'child': 'joint_head'}]}
    out = add_tail(joints, fish, 'cartoon fish')
    tip = next(_world(fish, h['position_normalized'])
               for h in out['joint_hints'] if h['name'] == 'joint_tail_tip')
    assert tip[2] < -1.1, tip
    print('facing fish tail: ok', np.round(tip, 2))


if __name__ == '__main__':
    check_turtle_facing_the_camera()
    check_humanoid_arm()
    check_a_joint_just_off_the_mesh_finds_it()
    check_side_on_fish_tail()
    check_facing_fish_tail_is_still_behind()
