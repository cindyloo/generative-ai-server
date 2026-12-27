#!/usr/bin/env python3
"""
test_side_view.py
=================
Checks that long things are pictured from the side, and that a creature made
from such a picture is turned to face front (+Z) before it gets its joints:

  * which things go side-on, and that /augment_image asks for it;
  * turn_glb turns positions, normals and tangents whatever the node
    transforms, and leaves textures and everything else alone;
  * turn_to_front turns the head to +Z from either side, and leaves alone
    what already faces front;
  * a horse's joints measured on its side view, near legs only, land in all
    four legs, through /infer_joints itself, and survive a silly answer;
  * a turned shark's tail is at its back.

Usage
-----
  python test_side_view.py

Synthetic shapes and stubbed model calls only: never spends a credit.
"""

import io
import os
import tempfile

import numpy as np
import trimesh
from PIL import Image

import seg_server as s
import utils
from test_four_legs import check_legs, horse, place

PICTURE = Image.new('RGBA', (64, 40), (200, 100, 50, 255))


def check_what_goes_side_on():
    kind = lambda t, rig, cat='animal': utils.side_view_kind(
        {'object_type': t, 'rig_type': rig, 'category': cat})
    assert kind('brown horse', 'quadruped') == 'animal'
    assert kind('cartoon shark', 'other') == 'swimmer'
    assert kind('goldfish', 'other') == 'swimmer'
    assert kind('red car', 'vehicle', 'vehicle') == 'vehicle'
    for upright in (kind('girl', 'humanoid', 'humanoid'), kind('shark with arms', 'humanoid'),
                    kind('parrot', 'flying'), kind('penguin', 'biped'),
                    kind('stingray', 'other'), kind('seahorse', 'other'),
                    kind('wind-up toy', 'mechanical', 'mechanical'),
                    utils.side_view_kind({})):
        assert upright is None, upright
    print('what goes side-on: ok')


def check_the_picture_asked_for():
    asked = {}
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, 'in.png')
        PICTURE.save(path)
        saved = s._store, s.edit_image_fal, s._rdir, s.hydrate

        class Store:
            def get(self, _id):
                return {'active_image_path': path, 'classify': asked['is']}
            def __getattr__(self, _name):      # upsert_* and the like
                return lambda *a, **k: None
        def edit(img, prompt):
            asked['prompt'] = prompt
            return img, img
        s._store, s.edit_image_fal, s._rdir, s.hydrate = Store(), edit, lambda _id: folder, lambda r: r
        try:
            for what, words in (
                    ({'object_type': 'horse', 'rig_type': 'quadruped',
                      'augment_prompt': 'Repose facing forward.'}, 'facing left'),
                    ({'object_type': 'shark', 'rig_type': 'other'}, 'tail at the right'),
                    ({'object_type': 'car', 'rig_type': 'vehicle'}, 'full round circles'),
                    ({'object_type': 'car', 'rig_type': 'vehicle', 'augment_prompt':
                      'Repose into a side view of the vehicle'},
                     'Only change the pose. Repose into a side view of the vehicle Clear'),
                    ({'object_type': 'girl', 'rig_type': 'humanoid'}, 'T-pose')):
                asked['is'] = what
                reply = s.app.test_client().post('/augment_image?classify_id=x&force=true')
                assert reply.status_code == 200, reply.data
                assert words in asked['prompt'], asked['prompt']
                assert ('side view' in asked['prompt']) == (what['object_type'] != 'girl')
                assert 'facing forward' not in asked['prompt'].lower()
        finally:
            s._store, s.edit_image_fal, s._rdir, s.hydrate = saved
    print('the picture asked for: ok')


def check_the_pose_asked_of_meshy():
    """T and A poses go to Meshy by name, side-on pictures included."""
    sent = {}

    class Reply:
        def raise_for_status(self): pass
        def json(self): return {'result': 'task'}
    def post(_url, headers=None, json=None):
        sent.update(pose=json.get('pose_mode'))
        return Reply()
    saved = s.requests.post, s._meshy_headers
    s.requests.post, s._meshy_headers = post, lambda: {}
    try:
        for name, pose in (('human', 't-pose'), ('horse', 'a-pose'),
                           ('fish', 'a-pose'), ('car', None)):
            s.meshy_submit(PICTURE, name)
            assert sent['pose'] == pose, (name, sent)
    finally:
        s.requests.post, s._meshy_headers = saved
    print('the pose asked of Meshy: ok')


def _file(mesh, node_transform=None):
    """A textured GLB of a mesh, under a node with a transform of its own."""
    mesh = mesh.copy()
    uv = np.random.default_rng(0).random((len(mesh.vertices), 2))
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=uv, material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.new('RGB', (8, 8), (10, 200, 30))))
    mesh.vertex_normals   # so they're written out
    scene = trimesh.Scene()
    if node_transform is not None:
        mesh.apply_transform(np.linalg.inv(node_transform))
    scene.add_geometry(mesh, transform=node_transform)
    return scene.export(file_type='glb', include_normals=True)


def _load(glb):
    return trimesh.load(io.BytesIO(glb), file_type='glb', force='mesh', process=False)


def check_turning_a_file():
    odd = (trimesh.transformations.rotation_matrix(0.7, [1, 2, 3])
           @ np.diag([2.0, 2.0, 2.0, 1.0]))
    odd[:3, 3] = [0.3, -1, 2]
    quarter = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
    for node in (None, odd):
        before = _file(horse(), node)
        after = s.turn_glb(before, 90)
        a, b = _load(before), _load(after)
        want = trimesh.transform_points(a.vertices, quarter)
        assert np.abs(b.vertices - want).max() < 1e-4
        want = a.vertex_normals @ quarter[:3, :3].T
        assert np.abs(b.vertex_normals - want).max() < 1e-3
        assert np.allclose(a.visual.uv, b.visual.uv)
        assert b.visual.material.baseColorTexture.getpixel((0, 0)) == (10, 200, 30)
        back = _load(s.turn_glb(after, -90))
        assert np.abs(back.vertices - a.vertices).max() < 1e-4
    try:
        s.turn_glb(b'not a glb at all, honestly', 90)
        assert False, 'should have refused'
    except ValueError:
        pass
    print('turning a file: ok')


def shark():
    """Faces +Z; a tail fin at -Z, narrow just before it."""
    body = trimesh.creation.icosphere(subdivisions=4)
    body.apply_scale([0.25, 0.3, 0.8])
    fin = trimesh.creation.box(extents=[0.05, 0.6, 0.25]).subdivide().subdivide().subdivide()
    fin.apply_translation([0, 0, -1.05])
    stalk = trimesh.creation.cylinder(radius=0.07, segment=[[0, 0, -0.6], [0, 0, -1.0]])
    return trimesh.util.concatenate([body, fin, stalk.subdivide().subdivide()])


def _turned(mesh, faces, says):
    """mesh, turned to look `faces` in its picture, through turn_to_front."""
    side = mesh.copy()
    side.apply_transform(trimesh.transformations.rotation_matrix(
        np.radians({'left': -90, 'right': 90, 'viewer': 0}[faces]), [0, 1, 0]))
    if faces == 'left':       # its head is nearest the picture's left edge
        assert side.vertices[np.argmax(mesh.vertices[:, 2])][0] < 0
    asked = s._try_claude
    s._try_claude = lambda *a, **k: {'facing': says} if says else None
    try:
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'm.glb')
            with open(path, 'wb') as f:
                f.write(_file(side))
            degrees = s.turn_to_front(path, PICTURE)
            with open(path, 'rb') as f:
                return degrees, _load(f.read())
    finally:
        s._try_claude = asked


def check_turned_to_face_front():
    for faces, says, want in (('left', 'left', 90), ('right', 'right', -90),
                              ('left', None, 90),        # no answer: as asked for
                              ('viewer', 'viewer', 0), ('viewer', 'left', 0)):
        degrees, mesh = _turned(horse(), faces, says)
        assert degrees == want, (faces, says, degrees)
        assert np.abs(mesh.bounds - horse().bounds).max() < 1e-3, (faces, mesh.bounds)
        check_legs(place(mesh))
    print('turned to face front, legs jointed: ok')


#: Where the horse's joints are, side-on: (along the body, up), in its own units.
SIDE = {'head': (1.05, 1.55), 'neck': (0.8, 1.35), 'chest': (0.5, 1.0), 'spine': (0, 1.0),
        'pelvis': (-0.5, 1.0), 'front_hip': (0.55, 0.85), 'front_knee': (0.55, 0.55),
        'front_foot': (0.55, 0.03), 'rear_hip': (-0.55, 0.85), 'rear_knee': (-0.55, 0.35),
        'rear_foot': (-0.55, 0.03)}


def _infer(mesh, turned, answer):
    """The joints /infer_joints stores for a turned mesh, with the vision
    model giving `answer` for the side view and the stock skeleton otherwise."""
    stored, asked = {}, []
    with tempfile.TemporaryDirectory() as folder:
        picture = os.path.join(folder, 'in.png')
        PICTURE.save(picture)
        glb = os.path.join(folder, 'x_mesh.glb')
        with open(glb, 'wb') as f:
            f.write(_file(mesh))

        class Store:
            def get(self, _id):
                return {'active_image_path': picture, 'mesh': {'turned_degrees': turned},
                        'classify': {'object_type': 'horse', 'rig_type': 'quadruped',
                                     'category': 'animal'}}
            def upsert_joints(self, _id, joints):
                stored.update(joints)
        def model(b64, mime, prompt, max_tokens=0):
            if 'side view of a four-legged' in prompt:
                asked.append('side')
                return answer
            asked.append('front')
            return utils.four_legged_template() if 'joint_hints' in prompt else None
        names = ('_store', '_rdir', 'hydrate', '_try_claude', '_try_gemini', '_try_openai')
        saved = {n: getattr(s, n) for n in names}, s.ps._resolve_path
        s._store, s._rdir, s.hydrate, s._try_claude = Store(), lambda _id: folder, lambda r: r, model
        s._try_gemini = s._try_openai = lambda *a: None
        s.ps._resolve_path = lambda _id, name: os.path.join(folder, f'x_{name}')
        try:
            reply = s.app.test_client().post('/infer_joints?classify_id=x&force=true')
            assert reply.status_code == 200, reply.data
        finally:
            for n, v in saved[0].items():
                setattr(s, n, v)
            s.ps._resolve_path = saved[1]
    lo, size = mesh.vertices.min(axis=0), np.ptp(mesh.vertices, axis=0)
    return asked, {h['name'].replace('joint_', ''):
                   lo + size * [h['position_normalized'][k] for k in 'xyz']
                   for h in stored['joint_hints']}


def check_joints_from_the_side():
    for legs in ({}, {'leg_x': 0.06, 'leg_radius': 0.09}):   # apart, then touching
        mesh = horse(**legs)
        lo, size = mesh.vertices.min(axis=0), np.ptp(mesh.vertices, axis=0)
        for turned in (90, -90):
            answer = {}
            for name, (z, y) in SIDE.items():
                along = (z - lo[2]) / size[2]
                answer[name] = {'x': 1 - along if turned > 0 else along,
                                'y': (y - lo[1]) / size[1]}
            asked, at = _infer(mesh, turned, answer)
            assert asked == ['side'], asked          # no second model call
            if not legs:
                check_legs(at)
            for name, (z, y) in SIDE.items():
                for one in ([name] if name in at else [f'{name}_left', f'{name}_right']):
                    assert abs(at[one][2] - z) < 0.12 and abs(at[one][1] - y) < 0.08, (one, at[one])
            for part in ('front_foot', 'front_knee', 'rear_foot', 'rear_hip'):
                assert at[f'{part}_left'][0] < -0.03 and at[f'{part}_right'][0] > 0.03, part
    # Back to front, upside down, or no answer: the turned mesh's front view.
    silly = {n: {'x': 0.5, 'y': 0.5} for n in SIDE}
    for answer in (silly, {}, None):
        asked, at = _infer(horse(), 90, answer)
        assert asked[0] == 'side' and 'front' in asked, asked
        check_legs(at)
    print('joints measured from the side: ok')


def check_shark_tail():
    for faces in ('left', 'right'):
        _, mesh = _turned(shark(), faces, faces)
        half = {'x': 0.5, 'y': 0.5}
        lo, size = mesh.vertices.min(axis=0), np.ptp(mesh.vertices, axis=0)
        joints = {'joint_hints': [
            {'name': 'joint_root', 'position_normalized': {**half, 'z': 0.55}},
            {'name': 'joint_head', 'position_normalized': {**half, 'z': 0.9}}], 'skeleton': []}
        at = {h['name']: lo + size * [h['position_normalized'][k] for k in 'xyz']
              for h in s.add_tail(joints, mesh, 'shark')['joint_hints']}
        assert at['joint_tail_tip'][2] < -0.9 and abs(at['joint_tail_tip'][0]) < 0.05, at
        assert -1.0 < at['joint_tail_base'][2] < -0.6, at
    print("a turned shark's tail: ok")


if __name__ == '__main__':
    check_what_goes_side_on()
    check_the_picture_asked_for()
    check_the_pose_asked_of_meshy()
    check_turning_a_file()
    check_turned_to_face_front()
    check_joints_from_the_side()
    check_shark_tail()
