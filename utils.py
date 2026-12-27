"""
utils.py

Shared helpers for seg_server.py.

Vision prompts
--------------
  _build_classify_prompt(tag_ctx)
      Lightweight — identify object_type, category, needs_augmentation only.
      Called by /classify. No joint placement.

  _build_joints_prompt(object_type, category, n_joints)
      Focused joint placement — receives known object_type/category as context.
      Called by /joints. No identification, no augmentation assessment.

  _build_vehicle_prompt()
      Combined identify + joint placement for vehicles (unchanged — vehicles
      are a special case where the joint schema is rigid enough that splitting
      adds no value).

The old _build_animal_prompt() is removed. classify_with_vision() now calls
_build_classify_prompt(), and classify_joints_with_vision() calls
_build_joints_prompt() from inside seg_server.py.
"""

import os
import sys
import io
import base64
import logging
import json
import re
import numpy as np
import requests
from PIL import Image

log = logging.getLogger(__name__)

VEHICLE_KEYWORDS = {'car', 'truck', 'vehicle', 'bus', 'bike', 'motorcycle',
                    'van', 'auto', 'wheels'}

HUMANOID_KEYWORDS = {'human', 'person', 'character', 'humanoid', 'man',
                     'woman', 'boy', 'girl', 'robot', 'alien', 'zombie',
                     'totoro', 'creature', 'figure', 'monster'}
                     
ANIMAL_KEYWORDS = {'dog', 'cat', 'bird', 'fish', 'shark', 'whale', 'wolf', 'animal','bug', 'insect', 'butterfly', 'bee'}

MECHANICAL_KEYWORDS = {'gear', 'mechanical', 'hinged', 'lever', 'gadget', 'tool'}
# ── Image helpers ─────────────────────────────────────────────────────────────

def flat_background_cutout(img: Image.Image, tol: int = 6, uniform: float = 0.98,
                           remove_holes: bool = False) -> Image.Image | None:
    """
    Cut an object out of a flat, single-colour background (a render or a
    studio shot), or return None if the background isn't flat.

    The background counts as flat when `uniform` of the border pixels are
    within `tol` (per channel, 0-255) of their median colour. Pixels of that
    colour are removed where they connect to the border, so nothing inside
    the object's outline is touched.

    remove_holes also clears enclosed patches of that colour bigger than
    0.2% of the image: right for a window or the gaps between a wheel's
    spokes in a render, wrong for a drawing, whose white fill is the same
    colour as the paper (it cut a figure down to its outline, and the whites
    out of a bee's eyes). Off by default; enclosed patches then stay
    background-coloured, as u2net leaves them.

    u2net, which /segment otherwise uses, can lose most of an object on a
    plain background: on a LEGO car render it kept the tyres and made the
    whole blue and red body translucent.
    """
    from scipy import ndimage

    rgba = np.array(img.convert('RGBA'))
    px   = rgba[:, :, :3].astype(int)
    edge = np.concatenate([px[0], px[-1], px[:, 0], px[:, -1]])
    bg   = np.median(edge, axis=0)
    if (np.abs(edge - bg).max(axis=1) <= tol).mean() < uniform:
        return None

    near   = np.abs(px - bg).max(axis=2) <= tol
    lab, n = ndimage.label(near)
    sizes  = ndimage.sum(near, lab, range(1, n + 1))
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    holes  = [i + 1 for i, sz in enumerate(sizes)
              if remove_holes and (i + 1) not in border and sz > 0.002 * near.size]
    keep   = ndimage.binary_opening(~np.isin(lab, list(border) + holes), iterations=1)
    if keep.mean() < 0.01:
        return None   # nothing left: not an object on a background
    rgba[:, :, 3] = np.minimum(rgba[:, :, 3], keep * 255)
    return Image.fromarray(rgba, 'RGBA')


def resize_if_needed(img: Image.Image, max_size: int = 1024) -> Image.Image:
    if max(img.size) > max_size:
        ratio    = max_size / max(img.size)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        img      = img.resize(new_size, Image.LANCZOS)
        log.info(f"Resized to {new_size}")
    return img


def img_to_b64(image: Image.Image, fmt: str = 'PNG') -> str:
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def detect_mime_type(img_bytes: bytes) -> str:
    if img_bytes[:8] == b'\x89PNG\r\n\x1a\n':
        return 'image/png'
    elif img_bytes[:3] == b'\xff\xd8\xff':
        return 'image/jpeg'
    elif img_bytes[:4] == b'RIFF' and img_bytes[8:12] == b'WEBP':
        return 'image/webp'
    elif img_bytes[:6] in (b'GIF87a', b'GIF89a'):
        return 'image/gif'
    else:
        return 'image/png'


# ── Keyframe injection ────────────────────────────────────────────────────────
#
# Procedural walk animations injected into the skeleton after joint placement.
# This replaces asking the vision model to generate keyframes (which it does
# inconsistently). inject_keyframes() is called inside run_rig_pipeline()
# after the skeleton is assembled, before run_blender_rig().

# axis, phase (+1 normal / -1 inverted), base amplitude in radians
WALK_KEYFRAMES = {
    "root":      None,
    "pelvis":    ("z",  1,  0.08),
    "spine":     ("y", -1,  0.06),
    "chest":     ("y", -1,  0.05),
    "neck":      ("z",  1,  0.02),
    "head":      ("z", -1,  0.02),
    # Arms are intentionally excluded from the walk cycle -- the user wants
    # a legs-only gait (matching the earlier "only the legs moved from the
    # hips down" baseline), not a counter-swinging arm. build_wave_keyframes
    # still gives the arms their own dedicated 'wave' clip.
    "shoulder":  None,
    "elbow":     None,
    "hand":      None,
    "hip":       ("x",  1,  0.45),
    "leg":       ("x",  1,  0.60),
    "foot":      ("x",  1,  0.20),
    "wing_base": ("x",  1,  0.45),  # ±26° — meaningful flap from spread pose
    "wing_mid":  ("x",  1,  0.30),  # trails base — tip-wave effect
    "wing_tip":  ("x",  1,  0.18),  # trails most
    "axle":      None,
    "body":      None,
}

# Right-side joints get phase flipped so left/right limbs oppose each other
RIGHT_SIDE_FLIP = {"shoulder", "elbow", "hand", "hip", "leg", "foot",
                   "wing_base", "wing_mid", "wing_tip"}


def build_walk_keyframes(body_part: str, joint_name: str,
                         bone_length: float = None) -> list:
    """
    Return an animations list for a joint given its body_part label.
    bone_length: world-space distance to nearest child, used to scale amplitude.
    """
    body_part_lower = (body_part or '').lower()

    if body_part_lower == "wheel":
        return [{
            "clip":      "drive",
            "property":  "rotation_euler",
            "axis":      "x",
            "keyframes": [[0, 0.0], [30, 3.14159], [60, 6.28318]],
            "loop":      True,
        }]

    params = WALK_KEYFRAMES.get(body_part_lower)
    if not params:
        return []

    axis, phase, base_amp = params
    is_right = "right" in joint_name.lower()
    if is_right and body_part_lower in RIGHT_SIDE_FLIP:
        phase *= -1

    if bone_length is not None and bone_length > 1e-6:
        REFERENCE_BONE = 0.4
        amp = base_amp * min(1.5, max(0.5, REFERENCE_BONE / bone_length))
    else:
        amp = base_amp

    print(f"  walk keyframe: {joint_name} body_part={body_part} is_right={is_right} phase={phase} amp={amp}")

    if body_part_lower == 'leg':
        # Knee: unidirectional flexion (a knee only bends one way, never
        # hyperextends) that peaks once during THIS leg's swing and stays
        # at zero through its stance, rather than mirroring hip's own
        # signed oscillation on the same timing. Sharing hip's exact
        # phase and timing (the previous approach) made the knee's
        # rotation RELATIVE TO THE HIP -- the actual visible bend at the
        # knee joint -- tiny, since both rotated together in the same
        # direction at the same time: the leg read as one rigid pendulum
        # swinging from the hip, confirmed directly by the user ("the hip
        # moves the entire leg as if it was frozen"). A real knee does
        # most of its bending near the middle of the swing (clearing the
        # foot off the ground) and stays essentially straight during
        # stance (the planted, weight-bearing half of the cycle).
        # phase's sign (already flipped for the right leg above) is reused
        # here to decide WHICH half of the 60-frame loop is this leg's
        # swing, mirroring hip/foot's own left/right timing split instead
        # of introducing a separate convention.
        if phase > 0:
            kf = [
                [1,  0.0],
                [15, 0.0],
                [30, 0.0],
                [45, 0.0],
                [50, round(amp * 0.6, 4)],
                [55, round(amp, 4)],
                [60, 0.0],
            ]
        else:
            kf = [
                [1,  0.0],
                [15, 0.0],
                [20, round(amp * 0.6, 4)],
                [25, round(amp, 4)],
                [30, 0.0],
                [45, 0.0],
                [60, 0.0],
            ]
        return [{
            "clip":      "walk",
            "property":  "rotation_euler",
            "axis":      axis,
            "keyframes": kf,
            "loop":      True,
        }]

    kf = [
        [1,  0.0],
        [15, round( phase * amp, 4)],
        [30, 0.0],
        [45, round(-phase * amp, 4)],
        [60, 0.0],
    ]
    return [{
        "clip":      "walk",
        "property":  "rotation_euler",
        "axis":      axis,
        "keyframes": kf,
        "loop":      True,
    }]


def build_idle_keyframes(body_part: str, joint_name: str) -> list:
    """
    Gentle idle animation — slow bob and head nod.
    Only animates root (bob) and head (nod). Everything else is silent.
    Uses location for root bob so the whole rigid body moves as a unit.
    Uses 90-frame cycle (slow and calm).
    """
    body_part_lower = (body_part or '').lower()

    if body_part_lower in ('torso', 'pelvis'):
        # Root/pelvis: gentle vertical bob via location.
        # We respond to both labels because 'joint_root' sometimes doesn't
        # exist as a Blender bone (it has no parent so no bone is created).
        # Pelvis always exists and is the natural anchor for whole-body translation.
        return [{
            "clip":      "idle",
            "property":  "location",
            "axis":      "y",          # y = up in Blender Z-up after coord remap
            "keyframes": [
                [1,  0.000],
                [23, 0.012],
                [45, 0.000],
                [68, -0.012],
                [90, 0.000],
            ],
            "loop": True,
        }]

    if body_part_lower == 'head':
        # Head: gentle nod (rotation around x)
        return [{
            "clip":      "idle",
            "property":  "rotation_euler",
            "axis":      "x",
            "keyframes": [
                [1,   0.000],
                [23,  0.04],
                [45,  0.000],
                [68, -0.04],
                [90,  0.000],
            ],
            "loop": True,
        }]

    return []


def build_wave_keyframes(body_part: str, joint_name: str) -> list:
    """
    Wave/flap animations.

    For arm joints: left arm raises and waves (single-sided wave).
    For wing joints: BOTH wings flap together with phase offsets
                     (base leads, mid trails, tip trails most).
    Also generates a 'fold' clip for wings — wings fold down against body.

    60-frame cycle for wave/flap, 40-frame hold for fold.
    """
    body_part_lower = (body_part or '').lower()
    is_left  = 'left'  in joint_name.lower()
    is_right = 'right' in joint_name.lower()

    # ── Arm wave (left only) ──────────────────────────────────────────────────
    # Axis is 'y', not 'x' — and NOT 'z' either, despite 'z' being the axis
    # that intuitively means "the third one". rig.py's create_animations_from_hints
    # remaps these JSON axis labels before applying them:
    #   'x' → Blender Euler index 0 (local X)
    #   'y' → Blender Euler index 2 (local Z)
    #   'z' → Blender Euler index 1 (local Y)
    # _align_bone_roll aligns every bone so local X rotation always produces
    # a front-back swing (correct for walking: legs swing forward/back) and
    # local Z a sideways swing. Raising an arm out to the side to wave needs
    # that sideways swing — local Z — which is JSON axis 'y' after the remap.
    # Two wrong axes were tried and ruled out by actually rendering the clip
    # and reading back the baked world-space joint positions, not by
    # reasoning about the remap alone:
    #   'x' (local X, front-back swing): arm swung backward in depth — the
    #       original bug report ("moves the hand backwards").
    #   'z' (local Y, the bone's OWN head-to-tail axis): a pure twist/roll.
    #       The elbow sits almost exactly ON that axis so it barely moved;
    #       the hand, offset from it by the forearm, swept out to Z≈-0.44 —
    #       a different-looking but equally wrong "backward" motion.
    # Shoulder and elbow rotate around the SAME axis and their angles simply
    # add together (both measured from the upper arm's own rest direction,
    # straight down), so hitting the classic "raised arm, bent elbow, hand
    # near the head" wave silhouette means budgeting the total carefully:
    #   shoulder ~1.4 rad (80°) alone: swings the upper arm from hanging
    #     straight down to nearly horizontal, out to the side.
    #   elbow adds ~1.3 rad (74°) MORE on top of that: continues the same
    #     rotation past horizontal, folding the forearm back up toward
    #     vertical — hand ends up above and behind the elbow, near the head.
    # Two smaller splits were tried and rendered first and both read as one
    # straight extended arm, not a bent elbow: 0.80+0.60 (a nearly-
    # horizontal straight line) and 0.70+1.30 (still only ~70° total at the
    # shoulder, so the "elbow fold" just continued the same shallow rise
    # rather than doubling back past horizontal).
    if body_part_lower == 'shoulder' and is_left:
        return [{
            "clip":      "wave",
            "property":  "rotation_euler",
            "axis":      "y",
            "keyframes": [
                [1,   0.00],
                [15,  1.40],
                [30,  1.20],
                [40,  1.40],
                [50,  1.20],
                [60,  0.00],
            ],
            "loop": True,
        }]

    if body_part_lower == 'elbow' and is_left:
        return [{
            "clip":      "wave",
            "property":  "rotation_euler",
            "axis":      "y",
            "keyframes": [
                [1,   0.00],
                [15,  1.10],
                [30,  1.30],
                [40,  1.10],
                [50,  1.30],
                [60,  0.00],
            ],
            "loop": True,
        }]

    if body_part_lower == 'hand' and is_left:
        return [{
            "clip":      "wave",
            "property":  "rotation_euler",
            "axis":      "z",
            "keyframes": [
                [1,   0.00],
                [30,  0.30],
                [40, -0.30],
                [50,  0.30],
                [60,  0.00],
            ],
            "loop": True,
        }]

    # ── Wing flap (both wings, phase-offset tip wave) ─────────────────────────
    # Bind pose = wings spread horizontally.
    # Flap = rotate up then down from horizontal.
    # Left wing: z+ = up. Right wing: z- = up (mirrored).
    # Phase offsets: base at frame 1, mid lags 4 frames, tip lags 8 frames.
    # This gives the characteristic flexible-wing wave motion.

    if body_part_lower == 'wing_base':
        sign = 1.0 if is_left else -1.0
        return [
            {
                "clip":      "wave",       # flap animation
                "property":  "rotation_euler",
                "axis":      "z",
                "keyframes": [
                    [1,   0.00],
                    [12,  sign * 0.50],    # up stroke
                    [25,  sign * -0.35],   # down stroke
                    [38,  sign * 0.50],    # up again
                    [50,  sign * -0.35],
                    [60,  0.00],
                ],
                "loop": True,
            },
            {
                "clip":      "fold",       # fold wings against body
                "property":  "rotation_euler",
                "axis":      "z",
                "keyframes": [
                    [1,   0.00],
                    [20,  sign * -0.90],   # fold down
                    [40,  sign * -0.90],   # hold folded
                ],
                "loop": False,
            },
        ]

    if body_part_lower == 'wing_mid':
        sign = 1.0 if is_left else -1.0
        return [
            {
                "clip":      "wave",
                "property":  "rotation_euler",
                "axis":      "z",
                "keyframes": [
                    [1,   0.00],
                    [16,  sign * 0.35],    # lags base by 4 frames
                    [29,  sign * -0.22],
                    [42,  sign * 0.35],
                    [54,  sign * -0.22],
                    [60,  0.00],
                ],
                "loop": True,
            },
            {
                "clip":      "fold",
                "property":  "rotation_euler",
                "axis":      "z",
                "keyframes": [
                    [1,   0.00],
                    [22,  sign * -0.60],
                    [40,  sign * -0.60],
                ],
                "loop": False,
            },
        ]

    if body_part_lower == 'wing_tip':
        sign = 1.0 if is_left else -1.0
        return [
            {
                "clip":      "wave",
                "property":  "rotation_euler",
                "axis":      "z",
                "keyframes": [
                    [1,   0.00],
                    [20,  sign * 0.20],    # lags base by 8 frames
                    [33,  sign * -0.12],
                    [46,  sign * 0.20],
                    [58,  sign * -0.12],
                    [60,  0.00],
                ],
                "loop": True,
            },
            {
                "clip":      "fold",
                "property":  "rotation_euler",
                "axis":      "z",
                "keyframes": [
                    [1,   0.00],
                    [25,  sign * -0.35],
                    [40,  sign * -0.35],
                ],
                "loop": False,
            },
        ]

    return []


#: object_type words for creatures that swim rather than walk or fly.
SWIM_KEYWORDS = frozenset({
    'fish', 'shark', 'whale', 'dolphin', 'eel', 'koi', 'guppy', 'salmon',
    'trout', 'tuna', 'minnow', 'tadpole', 'seahorse', 'orca', 'stingray',
})


def is_swimmer(object_type: str) -> bool:
    """Whole words only — 'eel' must not match a wheel. Plurals and
    compounds count: goldfish, pufferfish, sharks."""
    for word in re.findall(r'[a-z]+', (object_type or '').lower()):
        if len(word) > 3 and word.endswith('s'):
            word = word[:-1]
        if word in SWIM_KEYWORDS or word.endswith('fish'):
            return True
    return False


#: Swimmers that say nothing side-on: one is flat, one already stands up.
_NOT_SIDE_ON = frozenset({'stingray', 'ray', 'seahorse'})


def side_view_kind(classify_data: dict) -> str | None:
    """
    'animal', 'swimmer' or 'vehicle' for what is best pictured from the side
    before it's made 3D, else None.

    A horse, a shark or a car is long from front to back. Seen from the
    front most of it is hidden, and the 3D maker has to invent it; from the
    side nearly all of its shape and colouring is in the picture. What
    stands upright or spreads its wings shows most from the front.
    """
    rig_type = (classify_data.get('rig_type') or '').strip().lower()
    category = (classify_data.get('category') or '').strip().lower()
    object_type = classify_data.get('object_type') or ''
    if rig_type == 'vehicle' or (category == 'vehicle' and rig_type in ('', 'other')):
        return 'vehicle'
    if rig_type == 'quadruped':
        return 'animal'
    if rig_type in ('humanoid', 'biped', 'mechanical'):
        return None   # a shark standing up with arms is rigged like a person
    words = {w.rstrip('s') for w in re.findall(r'[a-z]+', object_type.lower())}
    if is_swimmer(object_type) and not words & _NOT_SIDE_ON:
        return 'swimmer'
    return None


SIDE_VIEW_POSES = {
    'animal': (
        "Redraw it in a true side view, in profile, facing left: head at the "
        "left, rear at the right, body level. Standing with all four legs "
        "straight down and apart, the two far legs a little ahead of the near "
        "ones so that all four can be seen separately. The whole animal is in "
        "the picture, with its tail held clear of its legs."),
    'swimmer': (
        "Redraw it in a true side view, in profile, facing left: head at the "
        "left, tail at the right, body straight and level. The whole tail fin "
        "and every other fin are spread and in the picture. No legs or arms."),
    'vehicle': (
        "Redraw it in a true side view, level with the ground, showing its "
        "whole length from front to back. The wheels on the near side are "
        "full round circles, not ovals, and nothing covers them."),
}


def _sweep(amp: float, lag: bool = False) -> list:
    """60-frame side-to-side cycle; lag delays it a quarter cycle."""
    if lag:
        return [[1, -amp], [15, 0.0], [30, amp], [45, 0.0], [60, -amp]]
    return [[1, 0.0], [15, amp], [30, 0.0], [45, -amp], [60, 0.0]]


def build_swim_keyframes(body_part: str, joint_name: str) -> list:
    """
    'swim' clip for a fish: the tail sweeps side to side with its tip a
    quarter cycle behind the base, so the beat travels down the tail; the
    pectoral fins paddle; a dorsal fin sways with the body.

    Axes (see build_wave_keyframes for the remap): the tail points back, so
    after _align_bone_roll local X is world left-right and rotating about it
    would pitch the tail up and down. JSON 'y' (local Z) sweeps it sideways.
    A pectoral fin points sideways, so local X is world up and JSON 'x'
    sweeps it front to back — a paddle. Left and right fins have mirrored
    local axes, so the same values move them symmetrically.

    The joints model labels fins 'wing_*' (it has no fin label), so fins are
    found by body part or by name.
    """
    part = (body_part or '').lower()
    name = (joint_name or '').lower()

    def clip(axis, keyframes):
        return [{
            "clip":      "swim",
            "property":  "rotation_euler",
            "axis":      axis,
            "keyframes": [[f, round(v, 4)] for f, v in keyframes],
            "loop":      True,
        }]

    if part == 'tail' or 'tail' in name:
        if 'tip' in name:
            return clip("y", _sweep(0.45, lag=True))
        return clip("y", _sweep(0.35))

    if 'dorsal' in name:
        return clip("y", _sweep(0.10)) if 'tip' not in name else []

    is_fin = 'fin' in name or part in ('fin', 'wing_base', 'wing_mid', 'wing_tip')
    if is_fin:
        if part == 'wing_base' or 'base' in name:
            return clip("x", _sweep(0.50))
        return clip("x", _sweep(0.30, lag=True))

    return []


def build_fly_keyframes(body_part: str, joint_name: str) -> list:
    """
    'fly' clip for a winged creature: the wings flap (the same tip-trailing
    flap as the wing 'wave'), the legs tuck back and stay there, and the
    tail pitches gently for balance.

    Legs and tail use JSON 'x' (local X, world left-right after
    _align_bone_roll): a front-back swing for a leg pointing down, an
    up-down pitch for a tail pointing back.
    """
    part = (body_part or '').lower()
    name = (joint_name or '').lower()

    if part.startswith('wing'):
        return [dict(a, clip='fly')
                for a in build_wave_keyframes(body_part, joint_name)
                if a['clip'] == 'wave']

    tuck = {'hip': 0.9, 'leg': 0.6, 'knee': 0.6, 'foot': 0.5}.get(part)
    if tuck is not None:
        return [{
            "clip":      "fly",
            "property":  "rotation_euler",
            "axis":      "x",
            "keyframes": [[1, tuck], [60, tuck]],
            "loop":      True,
        }]

    if part == 'tail' or 'tail' in name:
        amp = 0.15 if 'tip' in name else 0.10
        return [{
            "clip":      "fly",
            "property":  "rotation_euler",
            "axis":      "x",
            "keyframes": _sweep(amp, lag='tip' in name),
            "loop":      True,
        }]

    return []


def inject_keyframes(skel: dict, object_type: str = '') -> dict:
    """
    Inject procedural animations into every joint's hint.animations list.
    Produces clips:
      - 'walk'  — limb swing / wing flap cycle (deforming bones only)
      - 'idle'  — gentle bob + head nod (root/pelvis and head only)
      - 'wave'  — left arm wave OR both wings flap with phase offsets
      - 'fold'  — wings fold against body (flying objects only)
      - 'fly'   — wing flap, legs tucked, tail balancing (anything with wings)
      - 'swim'  — tail sweep and fin paddle (object_type names a fish etc.)
    A swimmer gets only 'idle' and 'swim': the joints model labels fins as
    wings, which would otherwise give a fish bird clips. A winged creature's
    'walk' is legs only, and its flap is 'fly' rather than 'wave'.
    Called after skel is assembled, before run_blender_rig().
    """
    swimmer = is_swimmer(object_type)
    flyer   = not swimmer and any(
        ((j.get('hint') or {}).get('body_part') or '').lower().startswith('wing')
        for j in skel['joints'])

    positions = {j['id']: np.array(j['position']) for j in skel['joints']}
    children  = {}
    for bone in skel['bones']:
        children.setdefault(bone['parent'], []).append(bone['child'])

    for joint in skel['joints']:
        hint      = joint.get('hint') or {}
        body_part = hint.get('body_part', '')
        name      = joint.get('name', '')
        deforms   = hint.get('deforms_mesh', True)

        bone_length = None
        child_ids   = children.get(joint['id'], [])
        if child_ids:
            child_pos = positions.get(child_ids[0])
            if child_pos is not None:
                bone_length = float(np.linalg.norm(
                    np.array(joint['position']) - child_pos
                ))

        animations = []
        is_wing    = (body_part or '').lower().startswith('wing')

        # Walk — only deforming bones (limbs); a flyer walks on its legs
        if deforms and not swimmer and not (flyer and is_wing):
            animations += build_walk_keyframes(body_part, name, bone_length)

        # Idle — root bob and head nod only
        animations += build_idle_keyframes(body_part, name)

        if swimmer:
            animations += build_swim_keyframes(body_part, name)
        else:
            # Wave — left arm only or both wings; a flyer's flap is 'fly'
            animations += [a for a in build_wave_keyframes(body_part, name)
                           if not (flyer and a['clip'] == 'wave')]
            if flyer:
                animations += build_fly_keyframes(body_part, name)

        if joint.get('hint') is None:
            joint['hint'] = {}
        joint['hint']['animations'] = animations

    return skel


# ══════════════════════════════════════════════════════════════════════════════
# Vision prompts
# ══════════════════════════════════════════════════════════════════════════════

def _build_classify_prompt(tag_ctx: str = '') -> str:
    """
    Lightweight identify-only prompt for /classify.
    Determines object_type, category, rig_type, and whether augmentation is needed.
    Does NOT ask for joint placement — that is _build_joints_prompt().

    tag_ctx: optional string like '\nThe user identified this as: "dragon".'
    """
    return f"""Analyze this image to identify the object for 3D rigging.{tag_ctx}

Return ONLY valid JSON, no markdown, no extra text:

{{
  "object_type": "brief description of the object",
  "category": "animal|humanoid|vehicle|mechanical|other",
  "rig_type": "humanoid|biped|quadruped|flying|vehicle|mechanical|other",
  "style": "brief description of the visual style and medium",
  "rigid_parts": [],
  "needs_augmentation": false,
  "augment_prompt": ""
}}

Rules:
- object_type: concise noun phrase, e.g. "golden retriever", "toy truck", "anime girl"

- category: what the object IS
    animal    — any non-human creature (dog, dragon, bird, dinosaur)
    humanoid  — human or human-like figure (person, robot, zombie, alien)
    vehicle   — wheeled or motorised object (car, truck, bike)
    mechanical - interlocking mechanical parts (tools, toys, gadgets)
    other     — furniture, food, abstract shapes, etc.

- rig_type: how the object MOVES and should be rigged — based on pose and structure,
    not on what the object is. A dog standing upright on two legs is "biped" not "quadruped".
    humanoid   — upright on two legs WITH arms (person, humanoid robot, zombie)
    biped      — upright on two legs WITHOUT arms (T-rex, penguin, bipedal statue)
    quadruped  — four legs, roughly horizontal spine (dog, horse, cat, lion)
    flying     — wings as primary limbs, may also have legs (bird, bat, dragon)
    vehicle    — wheels and axles (car, truck, bike, spacecraft)
    mechanical - interlocking mechanical parts (tools, toys, gadgets)
    other      — no clear locomotion structure (snake, fish, furniture, abstract)
    If the object currently has NO visible limbs but the user's tag explicitly
    asks for some (e.g. "with legs", "with arms", "walking", "standing"), pick
    the rig_type that matches what the tag requests (e.g. "biped" for "with
    legs") instead of "other" — the missing limbs will be added via
    augmentation, not left unrigged.

- style: describe the visual style and medium in a few specific words.
    This is critical — it will be used to preserve the exact look during augmentation.
    Be precise about technique, detail level, and artistic approach.
    Examples:
      "child's pencil sketch, rough lines, minimal detail, amateur"
      "watercolor painting, soft edges, muted colors, loose brushwork"
      "3D render, photorealistic, metallic bronze surface"
      "cartoon, bold outlines, flat bright colors, simple shapes"
      "crayon drawing, thick lines, basic shapes, bright colors"
      "photograph, realistic, natural lighting, high detail"
      "pixel art, 8-bit style, limited color palette"
      "oil painting, textured brushstrokes, rich colors"
      "digital illustration, clean lines, cel-shaded"
    Never use generic terms like "image" or "picture" — be specific about the medium.

- rigid_parts: list of part labels that should not deform during animation.
    A part is rigid if it is made of hard material OR has no skin/flesh to deform.
    Use only these labels: head, foot, hand, wing_tip
    Examples:
      "bronze dog statue"   → ["head", "foot"]   (solid metal, no deformation)
      "stone golem"         → ["head", "hand", "foot"]
      "humanoid robot"      → ["head", "hand"]   (rigid metal head and hands)
      "cartoon character"   → []                 (soft skin, fully deformable)
      "dragon"              → []                 (organic scales, deformable)
      "zombie"              → []                 (flesh deforms)
    Leave empty [] if the object is organic/soft and should deform naturally.

- needs_augmentation: true if the current pose will make rigging very difficult:
    • Limbs are bent, folded, or hidden (sitting, curled, wings closed)
    • Body parts overlap and cannot be separated
    • Extreme foreshortening hides limb structure
    • The object has NO visible limbs at all, but the user's tag explicitly
      requests a locomotion structure (e.g. "with legs", "with arms",
      "walking") that isn't present in the image — the limbs must be added
    if a vehicle and the wheels are in a front of the car or 3/4 view, better to make a side view
    Set false if pose is neutral/spread out and none of the above apply.
    A limb that is already extended AWAY from the torso (arms out to the
    sides, legs apart) counts as spread even if the character's art style
    draws it as a tapered, curved, or slightly droopy stalk rather than a
    perfectly straight rigid line — that is a normal stylistic choice, NOT
    a rigging problem. Do NOT set true just to make an already-extended
    limb straighter, more symmetric, or more centered — only set true when
    a limb is actually bent back toward the body, tucked away, or hidden.
    Do NOT default to false just because rig_type is "other" — the
    no-visible-limbs rule above still applies to "other" objects when the
    tag requests limbs. Vehicles are only reposed for the wheel-angle reason
    above; mechanical objects are not reposed.
    For flying objects: set false if wings are already spread — spread wings IS the correct rigging pose

- augment_prompt: only if needs_augmentation is true — describe the pose change needed
    while PRESERVING the original style, materials, and appearance.
    Always start with style preservation, then describe the pose change.
    The limbs you describe MUST exactly match the rig_type you chose above —
    the skeleton will only have joints for the limbs rig_type implies, so any
    limb described here that rig_type doesn't cover will end up in the mesh
    with no bone to move it. Never hedge with "if present" or "or small
    stubs" — pick a limb structure and describe it definitely:
      rig_type=biped:      legs ONLY. Do not mention arms, stubs, or any
                            other upper-body limb.
      rig_type=humanoid:   arms AND legs, both explicitly described.
      rig_type=quadruped:  four legs.
      rig_type=flying:     wings (plus legs only if rig_type/object also has them).
      rig_type=other with requested limbs: only the limbs the tag asked for.
    Examples by rig_type:
      humanoid: "Keep the exact same character appearance. Repose into a T-pose with arms extended horizontally."
      biped:    "Keep the exact same appearance. Repose standing upright on two legs, legs slightly apart, facing forward. No arms."
      flying:   "Keep the exact same bird/creature appearance. Repose with wings fully extended horizontally, legs visible below, facing forward."
      quadruped:"Keep the exact same animal appearance. Redraw in a true side view facing left, standing with all four legs apart and visible."
      other with requested limbs: "Keep the exact same appearance, materials, and character.
        Add simple cartoon arms and legs in a T-pose or A-pose, arms extended
        horizontally, standing upright, facing forward."
    Leave empty string if needs_augmentation is false.
"""


def _build_joints_prompt(object_type: str, category: str,
                          n_joints: int | None = None,
                          mesh_bounds: dict | None = None,
                          rig_type: str = '') -> str:
    """
    Focused joint-placement prompt for /infer_joints.
    Receives object_type, category, and rig_type from /classify.
    rig_type drives which skeleton template is shown as an example.

    Key design decisions:
    - Z is always forced to 0.5 in code (center depth).
    - X and Y are the only meaningful coordinates from a frontal image.
    - We ask the model to cover the FULL object even if parts are cropped.

    mesh_bounds: dict with width/height in world units from the mesh GLB.
    n_joints: optional hint (treated as a suggestion).
    rig_type: humanoid|biped|quadruped|flying|vehicle|other
    """
    MIN_JOINTS, MAX_JOINTS = 2, 16
    if n_joints:
        joints_instruction = (
            f"\nAim for approximately {n_joints} joints total, "
            f"covering the FULL object anatomy from head to feet."
        )
    else:
        joints_instruction = (
            f"\nUse between {MIN_JOINTS} and {MAX_JOINTS} joints, "
            f"covering the FULL object anatomy from head to feet."
        )

    # Select example skeleton based on rig_type (how it moves),
    # falling back to category if rig_type is absent (old records)
    rt = (rig_type or category or '').lower()
    if rt == 'humanoid':
        example_json = _HUMANOID_EXAMPLE_JSON
    elif rt == 'biped':
        example_json = _BIPED_EXAMPLE_JSON
    elif rt == 'quadruped':
        example_json = _QUADRUPED_EXAMPLE_JSON
    elif rt == 'flying':
        example_json = _FLYING_EXAMPLE_JSON
    elif rt == 'vehicle':
        example_json = _VEHICLE_EXAMPLE_JSON
    elif rt == 'mechanical':
        example_json = _MECHANICAL_EXAMPLE_JSON
    else:
        # Fallback: use category
        if category == 'humanoid':
            example_json = _HUMANOID_EXAMPLE_JSON
        elif category == 'vehicle':
            example_json = _VEHICLE_EXAMPLE_JSON
        elif category == 'mechanical':
            example_json = _MECHANICAL_EXAMPLE_JSON
        else:
            example_json = _ANIMAL_EXAMPLE_JSON

    if mesh_bounds:
        w = mesh_bounds['width']
        h = mesh_bounds['height']
        hw = h / w

        # Spine proportions by rig type — mostly fixed fractions of total
        # height, EXCEPT neck_y, which is measured directly from the mesh
        # when available (see mesh_bounds['neck_y_detected'] in seg_server.py
        # — a local minimum in cross-sectional width between the shoulders
        # and head). Head-to-body ratio varies a lot per mesh (a chibi/
        # big-head character vs. adult proportions), so a fixed neck_y is
        # wrong for one or the other. chest/spine are then rescaled to keep
        # their original fractional position between pelvis and neck, so
        # the whole spine chain stays consistent even though only neck is
        # independently measured.
        if rt in ('biped', 'humanoid'):
            head_top = 1.00; head_bot_default = 0.75
            neck_y_default = 0.72; chest_y_default = 0.62
            pelvis_y = 0.42; spine_y_default = 0.52
        elif rt == 'quadruped':
            head_top = 1.00; head_bot_default = 0.78
            neck_y_default = 0.72; chest_y_default = 0.58
            pelvis_y = 0.55; spine_y_default = 0.57
        else:
            head_top = 1.00; head_bot_default = 0.78
            neck_y_default = 0.72; chest_y_default = 0.60
            pelvis_y = 0.45; spine_y_default = 0.53

        # pelvis_y is normally a fixed fraction of total height, which
        # assumes legs take up a "normal" share of that height. For a
        # squatty character with very short legs relative to a large round
        # body, the real waist (where legs meet the body) sits much lower
        # than the fixed default — measured directly as the local minimum
        # in cross-sectional width in the lower body (mirrors neck_y
        # detection below, just applied near the legs instead of the head).
        # Only for rig_type='biped' — by definition it has no arms, so
        # there's no A-pose/arms-at-sides arm to pass through this height
        # range and contaminate the profile the way it would for humanoid.
        pelvis_y_detected = mesh_bounds.get('pelvis_y_detected')
        if pelvis_y_detected is not None and rt == 'biped':
            pelvis_y = pelvis_y_detected

        neck_y_detected = mesh_bounds.get('neck_y_detected')
        if neck_y_detected is not None and rt in ('biped', 'humanoid'):
            neck_y   = neck_y_detected
            head_bot = neck_y  # head starts right where the neck narrowing ends
            # chest/spine keep their original fractional position between
            # pelvis and neck (e.g. chest was 2/3 of the way from pelvis to
            # neck in the default proportions) rather than fixed absolutes.
            old_span   = neck_y_default - pelvis_y
            chest_frac = (chest_y_default - pelvis_y) / old_span if old_span else 0.667
            spine_frac = (spine_y_default - pelvis_y) / old_span if old_span else 0.333
            new_span = neck_y - pelvis_y
            chest_y  = pelvis_y + chest_frac * new_span
            spine_y  = pelvis_y + spine_frac * new_span
        else:
            neck_y   = neck_y_default
            head_bot = head_bot_default
            chest_y  = chest_y_default
            spine_y  = spine_y_default

        # Shoulders default to the same height as the neck — a reasonable
        # assumption when a real measurement isn't available, since on a
        # normal humanoid "narrow neck between wide shoulders and wide
        # head" and "where the arms attach" sit at about the same height.
        # That assumption breaks for a body plan where a large head/crown
        # mass sits on a short torso (e.g. broccoli) — the arms can attach
        # much lower, near the waist/collar. shoulder_y_detected_left/right
        # (seg_server.py) trace each arm's own vertex cluster to where it
        # actually merges into the main body mass, bottom-up — a direct
        # geometric answer to "where does this limb visually merge with
        # the body" instead of assuming it lines up with the neck.
        shoulder_y_detected_left  = mesh_bounds.get('shoulder_y_detected_left')
        shoulder_y_detected_right = mesh_bounds.get('shoulder_y_detected_right')
        if (rt in ('humanoid', 'other') and shoulder_y_detected_left is not None
                and shoulder_y_detected_right is not None):
            shoulder_y = (shoulder_y_detected_left + shoulder_y_detected_right) / 2
            shoulder_y_line = (
                f"  shoulder: y ≈ {shoulder_y:.2f}  (measured directly from the "
                f"mesh — the height where each arm's own geometry merges into "
                f"the main body mass; do NOT assume this equals neck height)\n"
            )
        else:
            shoulder_y = neck_y if rt in ('humanoid', 'other') else None
            shoulder_y_line = (f"  shoulder: y ≈ {shoulder_y:.2f}  (same height as "
                               f"neck — they attach at the same point)\n"
                               if shoulder_y is not None else "")

        # Shoulder X must be measured from the TRUNK width, not a fixed
        # fraction of the full mesh width — in a T-pose, the full mesh width
        # is dominated by the outstretched arm span (fingertip to fingertip),
        # so a fraction like 0.20 that would be reasonable for an arms-down
        # pose instead lands way out on the arm. trunk_x_left/right are
        # measured directly from the mesh at waist height, below where the
        # arms reach at any pose.
        trunk_x_left  = mesh_bounds.get('trunk_x_left')
        trunk_x_right = mesh_bounds.get('trunk_x_right')
        if shoulder_y is not None and trunk_x_left is not None and trunk_x_right is not None:
            shoulder_x_line = (
                f"  shoulder: x ≈ {trunk_x_left:.2f} (left) / {trunk_x_right:.2f} "
                f"(right)  — measured from the TRUNK width (waist height), "
                f"NOT a fraction of the full image. In a T-pose the full "
                f"image width includes the outstretched arms, so a naive "
                f"fraction would land on the arm instead of the torso.\n"
            )
        else:
            shoulder_x_line = ""

        mesh_context = f"""
MESH: width={w:.3f} height={h:.3f} ratio={hw:.2f}
y=0.0 = bottom of mesh (feet on ground), y=1.0 = top of mesh (top of head).

SPINE JOINTS — use these Y values directly, do NOT estimate from the image.
The image may be cropped or zoomed in, making the spine appear compressed.
These values are computed from the actual 3D mesh proportions:
  head:   y = {head_bot:.2f} – {head_top:.2f}
  neck:   y ≈ {neck_y:.2f}
  chest:  y ≈ {chest_y:.2f}
  spine:  y ≈ {spine_y:.2f}
  pelvis: y ≈ {pelvis_y:.2f}
  root:   y ≈ {pelvis_y:.2f}  (root and pelvis are coincident — root is
          pelvis's parent, not a separate location)
{shoulder_y_line}{shoulder_x_line}
LIMB JOINTS — estimate X and Y from the image:
  Look at where the legs/arms actually attach and articulate in this specific image.
  The hip x must be at the outer surface of the leg where it meets the pelvis.
  The hip y must be at or very close to pelvis y ({pelvis_y:.2f}) — hips attach
  directly at the pelvis, so do NOT estimate hip y independently from the
  image; use the pelvis y value above.
  The knee y must be the midpoint between hip y and foot y.
  The foot y should be at or near 0.0 (ground level).
  Do NOT copy example x values — measure from the actual image.
"""
    else:
        mesh_context = ""

    return f"""You are placing a 3D skeleton on: "{object_type}"
rig_type: {rt or 'unknown'}  ← this tells you which skeleton structure to use
{joints_instruction}
{mesh_context}
COORDINATE RULES:
  x: 0.0=leftmost edge of mesh, 1.0=rightmost edge.
  y: 0.0=bottom of mesh (feet/ground), 1.0=top of mesh (head).
     For spine joints, use the precomputed values above — do NOT estimate from image.
     For limb joints, estimate from the image.

CRITICAL — COVER THE FULL OBJECT:
  Even if the image shows only part of the object, place joints for the ENTIRE
  anatomy. If the head is at the top, place head/neck joints at y≈1.0.
  If feet are at the bottom, place them at y≈0.0.

CRITICAL — ONLY REAL LIMBS:
  Only place joints where actual limbs exist. Count visible limbs carefully.
  Do NOT invent limbs that are not present on this object.

Do NOT include any "animations" key — animations are added automatically.

{example_json}

BODY_PART LABELS — use exactly these strings, they control the animations:
  Spine chain:  torso, pelvis, spine, chest, neck, head
  Arm chain:    shoulder, elbow, hand
  Leg chain:    hip, leg (for knee), foot
  Wing chain:   wing_base, wing_mid, wing_tip
  Vehicle:      body, axle, wheel

  The label "leg" means the KNEE joint — the middle joint of a leg chain.
  hip → leg (knee) → foot  is the correct leg hierarchy.
  NEVER use "shoulder/elbow/hand" labels for leg joints.
  If there are no arms, omit shoulder/elbow/hand entirely.
  ALWAYS use pelvis as the parent of hip joints (not chest).

LIMB PLACEMENT — measure each joint from the actual image:
  HIP:   at the outer surface of the leg where it visually branches from the pelvis.
    ✗ WRONG:   x=0.40 (too centered — inside the torso)
    ✓ CORRECT: x=0.25 (at the outer left surface of the leg)

  KNEE:  at the visible mid-leg articulation point in the image.
    The knee x is NOT the same as the hip x — legs taper, knee is more centered.
    The knee y = (hip_y + foot_y) / 2  — exact midpoint.
    ✗ WRONG:   knee x copied from hip x (leg has tapered — knee is narrower)
    ✓ CORRECT: knee x at the visible leg surface at knee height

  FOOT:  at the visible foot pad, near y=0.0 (ground level).
    x at the center of the foot pad as seen in the image.
"""


def _build_joint_verification_prompt(object_type: str, rig_type: str) -> str:
    """
    Verification pass for /infer_joints: shown a RENDER of the actual
    reconstructed 3D mesh (not the original 2D source photo) with the
    current joint guesses overlaid as labeled markers, and asked to flag
    any joint that's clearly wrong given the real geometry.

    This exists because the initial joint guess (_build_joints_prompt)
    only ever sees the flat 2D source photo — which can disagree with
    what the mesh reconstruction actually produced — plus a few fixed
    proportion assumptions (e.g. "shoulders sit near the neck") that only
    hold for roughly normal body proportions and visibly fail for an
    unusual body plan (e.g. a character with a head far larger than its
    body). Showing the actual mesh lets the model catch exactly that kind
    of mismatch, which no amount of reasoning from the 2D photo alone
    could resolve.

    The returned corrections are coarse visual estimates, not precise
    measurements — the caller is expected to geometrically snap each one
    to the nearest real mesh surface point rather than trust the raw
    numbers (see verify_and_snap_joints in seg_server.py).
    """
    return f"""You are reviewing a 3D skeleton placement overlaid on a rendered mesh.

The image shows a shaded front-view render of the ACTUAL reconstructed 3D
mesh for a "{object_type}" (rig_type: {rig_type}), with the CURRENTLY
PLACED joints marked as red dots and labeled with their names (labels are
shortened, e.g. "shoulder_left" not "joint_shoulder_left").

STEP 1 — identify the body type you actually see in this render:
- Is it top-heavy (a large head/torso dominating a small lower body)?
- Is it long-waisted or squatty (a large round body over very short legs)?
- Is it roughly normal proportions?
This matters because the two most important joints below do NOT sit at a
fixed height fraction of the body — where they actually are depends
entirely on this body's real proportions, which you can only get from
looking at the image, not from a general assumption about where
shoulders or hips "usually" go.

STEP 2 — this pass ONLY looks at four joints: hip_left, hip_right,
shoulder_left, shoulder_right (and pelvis, which follows directly from
hip). Ignore knee, foot, elbow, and hand entirely — do not comment on or
correct them, even if they look wrong; they are handled elsewhere in the
pipeline and are out of scope here. Touching them in this pass has caused
real regressions before (a correctly-placed hand joint was dragged onto
the elbow in an earlier run) — leave them alone completely.

Some bodies have MULTIPLE similar-looking protrusions — e.g. small round
stub arms AND small round stub legs on the same character. Do not pick
whichever protrusion merely "looks leg-shaped" or "looks arm-shaped" —
identify the leg and arm specifically by which marker is already on them:
the foot_left/foot_right markers (shown in the render, out of scope to
move) are ALREADY on the real legs, and the hand_left/hand_right markers
(if present) are already on the real arms. HIP must be traced up the
EXACT SAME limb that foot_left/foot_right currently sits on — not any
other protrusion, even one that looks similarly leg-like. Likewise
SHOULDER must be traced along the EXACT SAME limb hand_left/hand_right
sits on. If you cannot identify a hand marker at all (this rig type may
have no arms), do not guess a shoulder location from an unlabeled
protrusion — leave shoulder out of your corrections entirely.

For each of the four in-scope joints, the ONLY question that matters is:
where does THAT SPECIFIC limb (identified above) VISUALLY MEET THE MAIN
BODY MASS?
  HIP (left/right): the point where that specific leg (the one
    foot_left/foot_right is on) visibly meets / separates from the main
    body mass. Trace that leg's outline upward from its foot marker until
    it merges into the torso/body silhouette — that merge point, not a
    height fraction, not "partway up the body", is the hip. For a squatty
    body type, this can be much lower than it looks like it "should" be;
    for a normal body type it's roughly at the waist.
  SHOULDER (left/right): the point where that specific arm (the one
    hand_left/hand_right is on) visibly meets / separates from the main
    body mass. Trace that arm's outline inward from its hand marker until
    it merges into the torso/head/body silhouette — that merge point is
    the shoulder. For a top-heavy body type (a large
    head dominating the figure), this can be much lower than "near the
    neck" — do not default to neck height just because that's typical for
    normal proportions.
  PELVIS: the point where hip_left and hip_right converge toward the
    body's centerline — follows directly from your hip answer above, not
    a separate measurement.
  If the current hip, shoulder, or pelvis marker is not sitting at this
  visible merge point, it is wrong and must be corrected, even if it
  looks "close enough" at a glance.

Coordinate system (same convention the markers already use):
  x: 0.0 = leftmost edge of the image, 1.0 = rightmost edge.
  y: 0.0 = bottom of the image, 1.0 = top of the image.

Return ONLY valid JSON, no markdown:
{{
  "body_plan_assessment": "one short sentence describing the proportions you see",
  "corrections": [
    {{"name": "shoulder_left", "x": 0.24, "y": 0.42, "reason": "one short phrase naming the merge point used"}}
  ]
}}

Rules:
- ONLY these names may ever appear in "corrections": hip_left, hip_right,
  shoulder_left, shoulder_right, pelvis. Any other joint name is invalid
  — do not include knee, foot, elbow, or hand under any circumstances.
- You must explicitly re-check all four in-scope joints (plus pelvis)
  against the visible merge point, not just the ones that look obviously
  wrong at a glance.
- Include a joint whenever its current position differs from the merge
  point you find, even by a small amount — small nudges are expected and
  fine, this does not need to be a dramatic error to fix.
- Do NOT change a joint that already matches its merge point.
- If every in-scope joint already matches, return {{"corrections": []}}.
"""


# ── Full example JSON skeletons per category ──────────────────────────────────
# These mirror the original _build_animal_prompt example closely.
# The model needs concrete coordinate values — a position guide table is weaker
# than seeing actual numbers inside real JSON.

_ANIMAL_EXAMPLE_JSON = """\
Return JSON in exactly this structure (adapt joint positions to match the image):

{
  "joint_hints": [
    {"name": "joint_root",           "body_part": "torso",    "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.42, "z": 0.5}},
    {"name": "joint_pelvis",         "body_part": "pelvis",   "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.42, "z": 0.5}},
    {"name": "joint_spine",          "body_part": "spine",    "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.55, "z": 0.5}},
    {"name": "joint_chest",          "body_part": "chest",    "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.65, "z": 0.5}},
    {"name": "joint_neck",           "body_part": "neck",     "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.75, "z": 0.5}},
    {"name": "joint_head",           "body_part": "head",     "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.88, "z": 0.5}},
    {"name": "joint_shoulder_left",  "body_part": "shoulder", "deforms_mesh": true,  "position_normalized": {"x": 0.15, "y": 0.72, "z": 0.5}},
    {"name": "joint_shoulder_right", "body_part": "shoulder", "deforms_mesh": true,  "position_normalized": {"x": 0.85, "y": 0.72, "z": 0.5}},
    {"name": "joint_elbow_left",     "body_part": "elbow",    "deforms_mesh": true,  "position_normalized": {"x": "MEASURE_FROM_IMAGE", "y": "MEASURE_FROM_IMAGE", "z": 0.5}},
    {"name": "joint_elbow_right",    "body_part": "elbow",    "deforms_mesh": true,  "position_normalized": {"x": "MEASURE_FROM_IMAGE", "y": "MEASURE_FROM_IMAGE", "z": 0.5}},
    {"name": "joint_hand_left",      "body_part": "hand",     "deforms_mesh": true,  "position_normalized": {"x": "MEASURE_FROM_IMAGE", "y": "MEASURE_FROM_IMAGE", "z": 0.5}},
    {"name": "joint_hand_right",     "body_part": "hand",     "deforms_mesh": true,  "position_normalized": {"x": "MEASURE_FROM_IMAGE", "y": "MEASURE_FROM_IMAGE", "z": 0.5}},
    {"name": "joint_hip_left",       "body_part": "hip",      "deforms_mesh": true,  "position_normalized": {"x": 0.25, "y": 0.42, "z": 0.5}},
    {"name": "joint_hip_right",      "body_part": "hip",      "deforms_mesh": true,  "position_normalized": {"x": 0.75, "y": 0.42, "z": 0.5}},
    {"name": "joint_knee_left",      "body_part": "leg",      "deforms_mesh": true,  "position_normalized": {"x": 0.25, "y": 0.22, "z": 0.5}},
    {"name": "joint_knee_right",     "body_part": "leg",      "deforms_mesh": true,  "position_normalized": {"x": 0.75, "y": 0.22, "z": 0.5}},
    {"name": "joint_foot_left",      "body_part": "foot",     "deforms_mesh": true,  "position_normalized": {"x": 0.25, "y": 0.02, "z": 0.5}},
    {"name": "joint_foot_right",     "body_part": "foot",     "deforms_mesh": true,  "position_normalized": {"x": 0.75, "y": 0.02, "z": 0.5}}
  ],
  "skeleton": [
    {"parent": "joint_root",           "child": "joint_pelvis"},
    {"parent": "joint_pelvis",         "child": "joint_spine"},
    {"parent": "joint_spine",          "child": "joint_chest"},
    {"parent": "joint_chest",          "child": "joint_neck"},
    {"parent": "joint_neck",           "child": "joint_head"},
    {"parent": "joint_chest",          "child": "joint_shoulder_left"},
    {"parent": "joint_chest",          "child": "joint_shoulder_right"},
    {"parent": "joint_shoulder_left",  "child": "joint_elbow_left"},
    {"parent": "joint_shoulder_right", "child": "joint_elbow_right"},
    {"parent": "joint_elbow_left",     "child": "joint_hand_left"},
    {"parent": "joint_elbow_right",    "child": "joint_hand_right"},
    {"parent": "joint_pelvis",         "child": "joint_hip_left"},
    {"parent": "joint_pelvis",         "child": "joint_hip_right"},
    {"parent": "joint_hip_left",       "child": "joint_knee_left"},
    {"parent": "joint_hip_right",      "child": "joint_knee_right"},
    {"parent": "joint_knee_left",      "child": "joint_foot_left"},
    {"parent": "joint_knee_right",     "child": "joint_foot_right"}
  ],
  "suggested_joints": 18
}

NOTE: The example above shows the full skeleton with both arms AND legs.
Adapt it to match the actual object:
  - If the object has NO arms: remove shoulder/elbow/hand joints entirely
  - If the object has NO legs: remove hip/leg/foot joints entirely
  - If the object has wings instead of arms: rename shoulder→wing_base, elbow→wing_mid, hand→wing_tip
  - ALWAYS use pelvis as the parent of hip joints (not chest)
  - ALWAYS use hip→leg(knee)→foot for the leg chain with body_part labels "hip", "leg", "foot"

KNEE PLACEMENT — most important rule:
  knee_y = (hip_y + foot_y) / 2   ← exact midpoint, no exceptions
  If hip_left is at y=0.42 and foot_left is at y=0.02, knee_left MUST be at y=0.22.
  NEVER place the knee closer to the foot than to the hip.

ARM POSE — determine this FIRST, then place elbow/hand accordingly.
  Elbow and hand height depend entirely on the arm pose in THIS image — there
  is no universal constant, unlike the spine. Look at the image and classify:
    T-POSE (arms held straight out horizontally): elbow y and hand y are
      both approximately EQUAL to shoulder y — the whole arm is one
      horizontal line. Hand x reaches close to the mesh edge (x≈0.0/1.0).
    A-POSE (arms angled down and out, like a capital "A"): elbow y is
      noticeably BELOW shoulder y, and hand y is below elbow y. Hand x is
      further out than shoulder x but less extreme than a T-pose.
    ARMS AT SIDES (hanging down against the body): elbow y is close to
      waist/hip height, hand y is near or below hip height, and hand x is
      close to hip x (arms hang close to the torso, not spread out).
  Measure the actual angle/position you see — do not default to any one of
  these if the image clearly shows something else (e.g. one arm raised).

Replace every "MEASURE_FROM_IMAGE" placeholder above with a value you
measure from the actual image, following the ARM POSE guidance.

POSITION GUIDE (starting points only — override with what you actually see):
  Head:      y≈0.88,  x=0.5
  Neck:      y≈0.75,  x=0.5
  Chest:     y≈0.65,  x=0.5
  Spine:     y≈0.55,  x=0.5
  Pelvis:    y≈0.42,  x=0.5   ← parent of BOTH spine and hips
  Shoulders: y≈0.72,  x≈0.15 (left), x≈0.85 (right)  ← same height as neck, not chest
  Elbows:    measure from image — see ARM POSE above
  Hands:     measure from image — see ARM POSE above
  Hips:      y≈0.42,  x≈0.25 (left), x≈0.75 (right)  ← OUTER EDGE of leg, not center
  Knees:     y = midpoint(hip_y, foot_y), same x as hip
  Feet:      y≈0.02,  same x as hip"""


_HUMANOID_EXAMPLE_JSON = """\
Return JSON in exactly this structure (adapt joint positions to match the image):

{
  "joint_hints": [
    {"name": "joint_root",           "body_part": "torso",    "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.44, "z": 0.5}},
    {"name": "joint_pelvis",         "body_part": "pelvis",   "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.45, "z": 0.5}},
    {"name": "joint_spine",          "body_part": "spine",    "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.55, "z": 0.5}},
    {"name": "joint_chest",          "body_part": "chest",    "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.65, "z": 0.5}},
    {"name": "joint_neck",           "body_part": "neck",     "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.80, "z": 0.5}},
    {"name": "joint_head",           "body_part": "head",     "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.92, "z": 0.5}},
    {"name": "joint_shoulder_left",  "body_part": "shoulder", "deforms_mesh": true,  "position_normalized": {"x": 0.20, "y": 0.76, "z": 0.5}},
    {"name": "joint_shoulder_right", "body_part": "shoulder", "deforms_mesh": true,  "position_normalized": {"x": 0.80, "y": 0.76, "z": 0.5}},
    {"name": "joint_elbow_left",     "body_part": "elbow",    "deforms_mesh": true,  "position_normalized": {"x": "MEASURE_FROM_IMAGE", "y": "MEASURE_FROM_IMAGE", "z": 0.5}},
    {"name": "joint_elbow_right",    "body_part": "elbow",    "deforms_mesh": true,  "position_normalized": {"x": "MEASURE_FROM_IMAGE", "y": "MEASURE_FROM_IMAGE", "z": 0.5}},
    {"name": "joint_hand_left",      "body_part": "hand",     "deforms_mesh": true,  "position_normalized": {"x": "MEASURE_FROM_IMAGE", "y": "MEASURE_FROM_IMAGE", "z": 0.5}},
    {"name": "joint_hand_right",     "body_part": "hand",     "deforms_mesh": true,  "position_normalized": {"x": "MEASURE_FROM_IMAGE", "y": "MEASURE_FROM_IMAGE", "z": 0.5}},
    {"name": "joint_hip_left",       "body_part": "hip",      "deforms_mesh": true,  "position_normalized": {"x": 0.28, "y": 0.44, "z": 0.5}},
    {"name": "joint_hip_right",      "body_part": "hip",      "deforms_mesh": true,  "position_normalized": {"x": 0.72, "y": 0.44, "z": 0.5}},
    {"name": "joint_knee_left",      "body_part": "leg",      "deforms_mesh": true,  "position_normalized": {"x": 0.28, "y": 0.22, "z": 0.5}},
    {"name": "joint_knee_right",     "body_part": "leg",      "deforms_mesh": true,  "position_normalized": {"x": 0.72, "y": 0.22, "z": 0.5}},
    {"name": "joint_foot_left",      "body_part": "foot",     "deforms_mesh": true,  "position_normalized": {"x": 0.28, "y": 0.0,  "z": 0.5}},
    {"name": "joint_foot_right",     "body_part": "foot",     "deforms_mesh": true,  "position_normalized": {"x": 0.72, "y": 0.0,  "z": 0.5}}
  ],
  "skeleton": [
    {"parent": "joint_root",           "child": "joint_pelvis"},
    {"parent": "joint_pelvis",         "child": "joint_spine"},
    {"parent": "joint_spine",          "child": "joint_chest"},
    {"parent": "joint_chest",          "child": "joint_neck"},
    {"parent": "joint_neck",           "child": "joint_head"},
    {"parent": "joint_chest",          "child": "joint_shoulder_left"},
    {"parent": "joint_chest",          "child": "joint_shoulder_right"},
    {"parent": "joint_shoulder_left",  "child": "joint_elbow_left"},
    {"parent": "joint_shoulder_right", "child": "joint_elbow_right"},
    {"parent": "joint_elbow_left",     "child": "joint_hand_left"},
    {"parent": "joint_elbow_right",    "child": "joint_hand_right"},
    {"parent": "joint_pelvis",         "child": "joint_hip_left"},
    {"parent": "joint_pelvis",         "child": "joint_hip_right"},
    {"parent": "joint_hip_left",       "child": "joint_knee_left"},
    {"parent": "joint_hip_right",      "child": "joint_knee_right"},
    {"parent": "joint_knee_left",      "child": "joint_foot_left"},
    {"parent": "joint_knee_right",     "child": "joint_foot_right"}
  ],
  "suggested_joints": 18
}

KNEE PLACEMENT — most important rule:
  The knee y must be the midpoint between hip y and foot y.
  If hip_left is at y=0.44 and foot_left is at y=0.0, then knee_left MUST be at y=0.22.
  Formula: knee_y = (hip_y + foot_y) / 2
  NEVER place the knee closer to the foot than to the hip.

ARM POSE — determine this FIRST, then place elbow/hand accordingly.
  Elbow and hand height depend entirely on the arm pose in THIS image — there
  is no universal constant, unlike the spine. Look at the image and classify:
    T-POSE (arms held straight out horizontally): elbow y and hand y are
      both approximately EQUAL to shoulder y — the whole arm is one
      horizontal line. Hand x reaches close to the mesh edge (x≈0.0/1.0).
    A-POSE (arms angled down and out, like a capital "A"): elbow y is
      noticeably BELOW shoulder y, and hand y is below elbow y. Hand x is
      further out than shoulder x but less extreme than a T-pose.
    ARMS AT SIDES (hanging down against the body): elbow y is close to
      waist/hip height, hand y is near or below hip height, and hand x is
      close to hip x (arms hang close to the torso, not spread out).
  Measure the actual angle/position you see — do not default to any one of
  these if the image clearly shows something else (e.g. one arm raised).

Replace every "MEASURE_FROM_IMAGE" placeholder above with a value you
measure from the actual image, following the ARM POSE guidance.

POSITION GUIDE (use FULL range 0.0–1.0 — starting points only, override with actual image):
  Head:      y≈0.92
  Neck:      y≈0.80
  Chest:     y≈0.65
  Shoulders: x≈0.20 (left), x≈0.80 (right), y≈0.76  ← same height as neck, not chest
  Elbows:    measure from image — see ARM POSE above
  Hands:     measure from image — see ARM POSE above
  Pelvis:    y≈0.44
  Hips:      x≈0.42 (left), x≈0.58 (right), y = top of leg
  Knees:     x same as hip, y = MIDPOINT between hip y and foot y
  Feet:      x≈0.40 (left), x≈0.60 (right), y=0.0"""


_BIPED_EXAMPLE_JSON = """\
This object is a BIPED — upright on two legs, NO arms.
Use this skeleton structure:

{
  "joint_hints": [
    {"name": "joint_root",        "body_part": "torso",  "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.42, "z": 0.5}},
    {"name": "joint_pelvis",      "body_part": "pelvis", "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.44, "z": 0.5}},
    {"name": "joint_spine",       "body_part": "spine",  "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.55, "z": 0.5}},
    {"name": "joint_chest",       "body_part": "chest",  "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.65, "z": 0.5}},
    {"name": "joint_neck",        "body_part": "neck",   "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.75, "z": 0.5}},
    {"name": "joint_head",        "body_part": "head",   "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.88, "z": 0.5}},
    {"name": "joint_hip_left",    "body_part": "hip",    "deforms_mesh": true,  "position_normalized": {"x": 0.25, "y": 0.42, "z": 0.5}},
    {"name": "joint_hip_right",   "body_part": "hip",    "deforms_mesh": true,  "position_normalized": {"x": 0.75, "y": 0.42, "z": 0.5}},
    {"name": "joint_knee_left",   "body_part": "leg",    "deforms_mesh": true,  "position_normalized": {"x": 0.25, "y": 0.22, "z": 0.5}},
    {"name": "joint_knee_right",  "body_part": "leg",    "deforms_mesh": true,  "position_normalized": {"x": 0.75, "y": 0.22, "z": 0.5}},
    {"name": "joint_foot_left",   "body_part": "foot",   "deforms_mesh": true,  "position_normalized": {"x": 0.25, "y": 0.02, "z": 0.5}},
    {"name": "joint_foot_right",  "body_part": "foot",   "deforms_mesh": true,  "position_normalized": {"x": 0.75, "y": 0.02, "z": 0.5}}
  ],
  "skeleton": [
    {"parent": "joint_root",       "child": "joint_pelvis"},
    {"parent": "joint_pelvis",     "child": "joint_spine"},
    {"parent": "joint_spine",      "child": "joint_chest"},
    {"parent": "joint_chest",      "child": "joint_neck"},
    {"parent": "joint_neck",       "child": "joint_head"},
    {"parent": "joint_pelvis",     "child": "joint_hip_left"},
    {"parent": "joint_pelvis",     "child": "joint_hip_right"},
    {"parent": "joint_hip_left",   "child": "joint_knee_left"},
    {"parent": "joint_hip_right",  "child": "joint_knee_right"},
    {"parent": "joint_knee_left",  "child": "joint_foot_left"},
    {"parent": "joint_knee_right", "child": "joint_foot_right"}
  ],
  "suggested_joints": 12
}

NO shoulder/elbow/hand joints — this is a biped with no arms.
Pelvis is the parent of both hips (NOT chest).
knee_y = (hip_y + foot_y) / 2  — place knee at the exact midpoint.

HIP/KNEE/FOOT X PLACEMENT — most common error:
  The hip x must be at the OUTER SURFACE of the leg, not near the body center.
  Look at the image: find the left leg and measure how far left it sits.
  ✗ WRONG:   joint_hip_left at x=0.40 (too centered — puts joint inside the torso)
  ✓ CORRECT: joint_hip_left at x=0.25 (at the outer left surface of the left leg)
  The knee and foot must share the same x as the hip on that side.
  If the legs are narrow and close together, the x values will be closer to 0.5.
  If the legs are wide apart, x values will be closer to 0.1 / 0.9.
  Do NOT copy the example x values — measure from the actual image.

POSITION GUIDE:
  Head:   y≈0.88, x=0.5
  Neck:   y≈0.75, x=0.5
  Chest:  y≈0.65, x=0.5
  Spine:  y≈0.55, x=0.5
  Pelvis: y≈0.42, x=0.5
  Hips:   y≈0.42, x≈0.40 (left) / 0.60 (right)  ← same y as pelvis
  Knees:  y = midpoint(hip_y, foot_y), same x as hip
  Feet:   y≈0.02, x≈0.38 (left) / 0.62 (right)"""


_QUADRUPED_EXAMPLE_JSON = """\
This object is a QUADRUPED — four legs, roughly horizontal spine.
Use this skeleton structure:

{
  "joint_hints": [
    {"name": "joint_root",             "body_part": "torso",    "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.0,  "z": 0.5}},
    {"name": "joint_pelvis",           "body_part": "pelvis",   "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.55, "z": 0.75}},
    {"name": "joint_spine",            "body_part": "spine",    "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.58, "z": 0.5}},
    {"name": "joint_chest",            "body_part": "chest",    "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.58, "z": 0.25}},
    {"name": "joint_neck",             "body_part": "neck",     "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.65, "z": 0.15}},
    {"name": "joint_head",             "body_part": "head",     "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.72, "z": 0.05}},
    {"name": "joint_front_hip_left",   "body_part": "shoulder", "deforms_mesh": true,  "position_normalized": {"x": 0.35, "y": 0.55, "z": 0.22}},
    {"name": "joint_front_hip_right",  "body_part": "shoulder", "deforms_mesh": true,  "position_normalized": {"x": 0.65, "y": 0.55, "z": 0.22}},
    {"name": "joint_front_knee_left",  "body_part": "elbow",    "deforms_mesh": true,  "position_normalized": {"x": 0.35, "y": 0.30, "z": 0.20}},
    {"name": "joint_front_knee_right", "body_part": "elbow",    "deforms_mesh": true,  "position_normalized": {"x": 0.65, "y": 0.30, "z": 0.20}},
    {"name": "joint_front_foot_left",  "body_part": "hand",     "deforms_mesh": true,  "position_normalized": {"x": 0.35, "y": 0.02, "z": 0.18}},
    {"name": "joint_front_foot_right", "body_part": "hand",     "deforms_mesh": true,  "position_normalized": {"x": 0.65, "y": 0.02, "z": 0.18}},
    {"name": "joint_rear_hip_left",    "body_part": "hip",      "deforms_mesh": true,  "position_normalized": {"x": 0.38, "y": 0.55, "z": 0.78}},
    {"name": "joint_rear_hip_right",   "body_part": "hip",      "deforms_mesh": true,  "position_normalized": {"x": 0.62, "y": 0.55, "z": 0.78}},
    {"name": "joint_rear_knee_left",   "body_part": "leg",      "deforms_mesh": true,  "position_normalized": {"x": 0.38, "y": 0.30, "z": 0.80}},
    {"name": "joint_rear_knee_right",  "body_part": "leg",      "deforms_mesh": true,  "position_normalized": {"x": 0.62, "y": 0.30, "z": 0.80}},
    {"name": "joint_rear_foot_left",   "body_part": "foot",     "deforms_mesh": true,  "position_normalized": {"x": 0.38, "y": 0.02, "z": 0.82}},
    {"name": "joint_rear_foot_right",  "body_part": "foot",     "deforms_mesh": true,  "position_normalized": {"x": 0.62, "y": 0.02, "z": 0.82}}
  ],
  "skeleton": [
    {"parent": "joint_root",            "child": "joint_pelvis"},
    {"parent": "joint_pelvis",          "child": "joint_spine"},
    {"parent": "joint_spine",           "child": "joint_chest"},
    {"parent": "joint_chest",           "child": "joint_neck"},
    {"parent": "joint_neck",            "child": "joint_head"},
    {"parent": "joint_chest",           "child": "joint_front_hip_left"},
    {"parent": "joint_chest",           "child": "joint_front_hip_right"},
    {"parent": "joint_front_hip_left",  "child": "joint_front_knee_left"},
    {"parent": "joint_front_hip_right", "child": "joint_front_knee_right"},
    {"parent": "joint_front_knee_left", "child": "joint_front_foot_left"},
    {"parent": "joint_front_knee_right","child": "joint_front_foot_right"},
    {"parent": "joint_pelvis",          "child": "joint_rear_hip_left"},
    {"parent": "joint_pelvis",          "child": "joint_rear_hip_right"},
    {"parent": "joint_rear_hip_left",   "child": "joint_rear_knee_left"},
    {"parent": "joint_rear_hip_right",  "child": "joint_rear_knee_right"},
    {"parent": "joint_rear_knee_left",  "child": "joint_rear_foot_left"},
    {"parent": "joint_rear_knee_right", "child": "joint_rear_foot_right"}
  ],
  "suggested_joints": 18
}

For quadrupeds, z is meaningful: front legs z≈0.2, rear legs z≈0.8.
Spine runs roughly horizontal (y stays nearly constant along z axis).
Front leg joints use shoulder/elbow/hand labels; rear leg joints use hip/leg/foot."""


_FLYING_EXAMPLE_JSON = """\
This object is a FLYING creature — wings as primary limbs.
Use this skeleton structure (adapt if it also has legs):

{
  "joint_hints": [
    {"name": "joint_root",           "body_part": "torso",     "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.45, "z": 0.5}},
    {"name": "joint_spine",          "body_part": "spine",     "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.55, "z": 0.5}},
    {"name": "joint_chest",          "body_part": "chest",     "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.60, "z": 0.5}},
    {"name": "joint_neck",           "body_part": "neck",      "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.72, "z": 0.5}},
    {"name": "joint_head",           "body_part": "head",      "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.88, "z": 0.5}},
    {"name": "joint_wing_base_left",  "body_part": "wing_base", "deforms_mesh": true,  "position_normalized": {"x": 0.20, "y": 0.60, "z": 0.5}},
    {"name": "joint_wing_base_right", "body_part": "wing_base", "deforms_mesh": true,  "position_normalized": {"x": 0.80, "y": 0.60, "z": 0.5}},
    {"name": "joint_wing_mid_left",   "body_part": "wing_mid",  "deforms_mesh": true,  "position_normalized": {"x": 0.08, "y": 0.55, "z": 0.5}},
    {"name": "joint_wing_mid_right",  "body_part": "wing_mid",  "deforms_mesh": true,  "position_normalized": {"x": 0.92, "y": 0.55, "z": 0.5}},
    {"name": "joint_wing_tip_left",   "body_part": "wing_tip",  "deforms_mesh": true,  "position_normalized": {"x": 0.02, "y": 0.50, "z": 0.5}},
    {"name": "joint_wing_tip_right",  "body_part": "wing_tip",  "deforms_mesh": true,  "position_normalized": {"x": 0.98, "y": 0.50, "z": 0.5}},
    {"name": "joint_hip_left",        "body_part": "hip",       "deforms_mesh": true,  "position_normalized": {"x": 0.42, "y": 0.42, "z": 0.5}},
    {"name": "joint_hip_right",       "body_part": "hip",       "deforms_mesh": true,  "position_normalized": {"x": 0.58, "y": 0.42, "z": 0.5}},
    {"name": "joint_foot_left",       "body_part": "foot",      "deforms_mesh": true,  "position_normalized": {"x": 0.42, "y": 0.02, "z": 0.5}},
    {"name": "joint_foot_right",      "body_part": "foot",      "deforms_mesh": true,  "position_normalized": {"x": 0.58, "y": 0.02, "z": 0.5}}
  ],
  "skeleton": [
    {"parent": "joint_root",           "child": "joint_spine"},
    {"parent": "joint_spine",          "child": "joint_chest"},
    {"parent": "joint_chest",          "child": "joint_neck"},
    {"parent": "joint_neck",           "child": "joint_head"},
    {"parent": "joint_chest",          "child": "joint_wing_base_left"},
    {"parent": "joint_chest",          "child": "joint_wing_base_right"},
    {"parent": "joint_wing_base_left", "child": "joint_wing_mid_left"},
    {"parent": "joint_wing_base_right","child": "joint_wing_mid_right"},
    {"parent": "joint_wing_mid_left",  "child": "joint_wing_tip_left"},
    {"parent": "joint_wing_mid_right", "child": "joint_wing_tip_right"},
    {"parent": "joint_root",           "child": "joint_hip_left"},
    {"parent": "joint_root",           "child": "joint_hip_right"},
    {"parent": "joint_hip_left",       "child": "joint_foot_left"},
    {"parent": "joint_hip_right",      "child": "joint_foot_right"}
  ],
  "suggested_joints": 15
}

If the creature has no visible legs (e.g. a bird in flight), remove hip/foot joints.
Wing tips should reach the very edges of the mesh (x≈0.02 and x≈0.98)."""

_MECHANICAL_EXAMPLE_JSON = """\
Return JSON in exactly this structure (adapt to match the image):
 
{
  "joint_hints": [
    {
      "name": "gear",
      "body_part": "gear",
      "deforms_mesh": true,
      "position_normalized": {"x": 0.0, "y": 0.0, "z": 0.0},
      "wheel_radius_normalized": 0.18,
      "rotation_direction": 1,
      "animations": [
        {"clip": "drive", "property": "rotation_euler", "axis": "z",
         "keyframes": [[0,0.0],[30,3.14159],[60,6.28318]], "loop": true}
      ]
    },
    {
      "name": "gear",
      "body_part": "gear",
      "deforms_mesh": true,
      "position_normalized":{"x": 0.0, "y": 0.0, "z": 0.0},
      "wheel_radius_normalized":  0.18,
      "rotation_direction": -1,
      "animations": [
        {"clip": "drive", "property": "rotation_euler", "axis": "z",
         "keyframes": [[0,0.0],[30,-3.14159],[60,-6.28318]], "loop": true}
      ]
    },
    {
      "name": "hinge",
      "body_part": "hinge",
      "deforms_mesh": true,
      "position_normalized":{"x": 0.0, "y": 0.0, "z": 0.0},
      "rotation_direction": -1,
      "animations": [
        {"clip": "drive", "property": "rotation_euler", "axis": "z",
         "keyframes": [[0,0.0],[30,0.45],[60, 0.90]], "loop": true}
      ]
    }
  ],
  "skeleton": [
    {"parent": "body", "child": "gear"}
  ],
  "wheel_colors_rgb": [[13, 13, 13]],
  "suggested_joints": 2
}
 
RULES FOR MECHANICAL OBJECTS:
- Every rotating part: body_part "gear", deforms_mesh true
- Every hinging part:  body_part "hinge", deforms_mesh true
- Fixed bases/frames:  body_part "body",  deforms_mesh false
- Each gear MUST have a unique position — do NOT copy positions from the example"
- gear rotation_direction: +1 = counterclockwise, -1 = clockwise
  Adjacent meshing gears ALWAYS rotate in opposite directions.
- wheel_radius_normalized: measure from gear CENTER to the TIP OF THE OUTERMOST TOOTH in pixels, divide by image height. Do NOT measure to the inner ring — include the full tooth height.
- z is always 0.5 for all joints (front-facing flat objects)
- y convention: 0=TOP of image, 1=BOTTOM (pixel convention)
- Name parts descriptively: gear_red, gear_large, hinge_jaw, hinge_lid etc.
"""
 

_VEHICLE_EXAMPLE_JSON = """\
Return JSON in exactly this structure (adapt joint positions to match the image):
 
{
  "object_type": "lego monster truck",
  "category": "vehicle",
  "needs_augmentation": false,
  "augment_prompt": "",
  "wheel_colors_rgb": [[13, 13, 13], [180, 180, 180]],
  "suggested_joints": 7,
  "joint_hints": [
    {"name": "body",     "body_part": "body",  "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": 0.35, "z": 0.5},  "wheel_radius_normalized": 0.0,  "animations": []},
    {"name": "axle_f",   "body_part": "axle",  "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": "MEASURE_FROM_IMAGE", "z": 0.25}, "wheel_radius_normalized": 0.0,  "animations": []},
    {"name": "axle_r",   "body_part": "axle",  "deforms_mesh": false, "position_normalized": {"x": 0.5,  "y": "MEASURE_FROM_IMAGE", "z": 0.75}, "wheel_radius_normalized": 0.0,  "animations": []},
    {"name": "wheel_fl", "body_part": "wheel", "deforms_mesh": true,  "position_normalized": {"x": 0.15, "y": "MEASURE_FROM_IMAGE", "z": 0.25}, "wheel_radius_normalized": "MEASURE_FROM_IMAGE", "animations": [{"clip": "drive", "property": "rotation_euler", "axis": "x", "keyframes": [[0,0.0],[30,3.14159],[60,6.28318]], "loop": true}]},
    {"name": "wheel_fr", "body_part": "wheel", "deforms_mesh": true,  "position_normalized": {"x": 0.85, "y": "MEASURE_FROM_IMAGE", "z": 0.25}, "wheel_radius_normalized": "MEASURE_FROM_IMAGE", "animations": [{"clip": "drive", "property": "rotation_euler", "axis": "x", "keyframes": [[0,0.0],[30,3.14159],[60,6.28318]], "loop": true}]},
    {"name": "wheel_rl", "body_part": "wheel", "deforms_mesh": true,  "position_normalized": {"x": 0.15, "y": "MEASURE_FROM_IMAGE", "z": 0.75}, "wheel_radius_normalized": "MEASURE_FROM_IMAGE", "animations": [{"clip": "drive", "property": "rotation_euler", "axis": "x", "keyframes": [[0,0.0],[30,3.14159],[60,6.28318]], "loop": true}]},
    {"name": "wheel_rr", "body_part": "wheel", "deforms_mesh": true,  "position_normalized": {"x": 0.85, "y": "MEASURE_FROM_IMAGE", "z": 0.75}, "wheel_radius_normalized": "MEASURE_FROM_IMAGE", "animations": [{"clip": "drive", "property": "rotation_euler", "axis": "x", "keyframes": [[0,0.0],[30,3.14159],[60,6.28318]], "loop": true}]}
  ],
  "skeleton": [
    {"parent": "body", "child": "axle_f"},
    {"parent": "body", "child": "axle_r"},
    {"parent": "axle_f", "child": "wheel_fl"},
    {"parent": "axle_f", "child": "wheel_fr"},
    {"parent": "axle_r", "child": "wheel_rl"},
    {"parent": "axle_r", "child": "wheel_rr"}
  ]
}

Replace all "MEASURE_FROM_IMAGE" placeholders with values measured from the actual image.
"""


#: What the side-view prompt measures on a four-legged animal: the middle of
#: the body, and the two legs nearest the camera. Like a car's hidden wheels,
#: the far legs are mirrored from these.
SIDE_VIEW_JOINTS = (
    'head', 'neck', 'chest', 'spine', 'pelvis',
    'front_hip', 'front_knee', 'front_foot',
    'rear_hip', 'rear_knee', 'rear_foot',
)


def _build_four_legged_side_prompt(object_type: str) -> str:
    """Measure a four-legged animal's joints from a side view: the same idea
    as _build_vehicle_prompt's wheels, with a whole leg in place of each."""
    names = ', '.join(f'"{n}": {{"x": 0.0, "y": 0.0}}' for n in SIDE_VIEW_JOINTS)
    return f"""This is a side view of a four-legged animal: "{object_type}".
Measure where its joints are, to put a skeleton in it.

COORDINATES, as fractions of the picture, which is cropped to the animal:
  x = 0.0 at the left edge, 1.0 at the right edge
  y = 0.0 at the BOTTOM edge (its feet), 1.0 at the TOP edge

MEASURE each one from the picture. Every animal is different: do not guess
from typical values. For the legs, use only the front leg and the back leg
NEAREST the camera; the far ones are worked out from them.
  head:       the middle of the head
  neck:       halfway along the neck
  chest:      inside the body, above the front legs
  spine:      inside the body, halfway along the back
  pelvis:     inside the body, above the back legs
  front_hip:  the shoulder, where the front leg joins the body
  front_knee: where the front leg bends, or halfway down it if it's straight
  front_foot: the middle of the front foot, near y=0
  rear_hip:   where the back leg joins the body
  rear_knee:  where the back leg bends, or halfway down it if it's straight
  rear_foot:  the middle of the back foot, near y=0
Each point goes in the MIDDLE of that part, not on its outline. In each leg
the hip is highest, then the knee, then the foot.

Return ONLY valid JSON, no markdown:
{{{names}}}
"""


def four_legged_template() -> dict:
    """A fresh copy of the stock four-legged skeleton."""
    text = _QUADRUPED_EXAMPLE_JSON
    return json.loads(text[text.index('{'):text.rindex('}') + 1])


def _build_vehicle_prompt(object_type: str, category: str,
                          n_joints: int | None = None,
                          mesh_bounds: dict | None = None,
                          rig_type: str = '') -> str:

    joints_instruction = (
        f"\nAim for approximately {n_joints} joints total, covering the FULL object from top to bottom."
    )

    rt = (rig_type or category or '').lower()
    if rt == 'vehicle':
        example_json = _VEHICLE_EXAMPLE_JSON
    else:
        example_json = _MECHANICAL_EXAMPLE_JSON

    if mesh_bounds:
        w = mesh_bounds['width']
        h = mesh_bounds['height']
        hw = h / w
        mesh_context = f"MESH: width={w:.3f} height={h:.3f} ratio={hw:.2f}"
    else:
        mesh_context = ""

    header = f"""Analyze this vehicle image for 3D rigging. Return ONLY valid JSON.
 rig_type: {rt or 'unknown'} for 3D rigging. Return ONLY valid JSON.
{joints_instruction}
{mesh_context}
COORDINATE CONVENTION:
  x = left/right (0=left,  1=right)
  y = top/bottom (0=top,   1=bottom) — standard image pixel convention, y=0 is TOP
  z = front/rear (0=front, 1=rear)
 
STEP 1 — Identify vehicle type:
  - Bicycle / motorcycle → 2 wheels (wheel_fl=front, wheel_rl=rear) + any visible gears
  - Car / truck / bus   → 4 wheels (wheel_fl, wheel_fr, wheel_rl, wheel_rr)
    Include all 4 wheels even if only 2 are visible — mirror hidden ones.
 
STEP 2 — Identify rotating parts:
  body_part values:
    "body"  — chassis, no animation
    "axle"  — axle rod, no animation
    "wheel" — tire that contacts the ground, animates
    "gear"  — chainring, sprocket, cog — does NOT touch ground, animates
 
STEP 3 — MEASURE wheel positions directly from the image pixels:
  For each visible wheel, find the circle in the image and measure:
    x = horizontal pixel position of wheel center / total image width
    y = vertical pixel position of wheel center / total image height
    wheel_radius_normalized = wheel radius in pixels / total image height

  Do NOT estimate or guess y from typical values.
  Do NOT anchor to example y values — every vehicle is different.
  The wheel center y depends on how large the wheels are and where they sit
  relative to the vehicle body — measure it from what you actually see.

  Sanity check: the bottom of the wheel should be near y=1.0 (bottom of image).
  So wheel_center_y ≈ 1.0 - wheel_radius_normalized.
  If your measured y is much smaller than this, re-measure.

STEP 4 — Mirror hidden wheels:
FOR 4-WHEEL VEHICLES (side view):
  Only 2 wheels are visible. The hidden wheels mirror in x only — same y and z as their visible pair.
  wheel_fl: x=0.15, z=<front z>   wheel_fr: x=0.85, z=<same front z>
  wheel_rl: x=0.15, z=<rear z>    wheel_rr: x=0.85, z=<same rear z>
  fl and fr MUST have the same y value. rl and rr MUST have the same y value.
  fl and fr MUST have different x values. rl and rr MUST have different x values.

"""

    example = example_json

    rules = """RULES:
  - wheel_colors_rgb: inspect EACH ZONE of the wheel separately:
      ZONE 1: tire rubber (outermost ring) — almost always black or dark gray
      ZONE 2: rim/spoke area — often colored or silver
      ZONE 3: hub center — often gray or white
    List ALL zones with distinct colors as separate RGB entries (0-255 integers).
    Do NOT include frame/body colors.
  - body/axle: deforms_mesh false, animations []
  - wheel/gear: deforms_mesh true, include drive animation
  - wheel_radius_normalized: measure from hub center to OUTER TIRE EDGE in pixels,
    divide by total image height.
  - front and rear wheels MUST have different z values
  - left and right wheels MUST have different x values (left≈0.15, right≈0.85)
"""

    return header + example + rules
 
def _build_vehicle_classify_prompt(tag_ctx: str = '') -> str:

    header = """Analyze this image to identify the object for 3D rigging.{tag_ctx}

Return ONLY valid JSON, no markdown, no extra text:

{{
  "object_type": "brief description of the object",
  "category": "vehicle|mechanical|other",
  "rig_type": "vehicle|mechanical|other",
  "style": "brief description of the visual style and medium",
  "rigid_parts": [body],
  "needs_augmentation": false,
  "augment_prompt": ""
}}"""

    rules ="""
Rules:
- object_type: concise noun phrase, e.g. "toy truck", "lego car"

- category: what the object IS
    
    vehicle   — wheeled or motorised object (car, truck, bike)
    mechanical - interlocking mechanical parts (tools, toys, gadgets)
    other     — furniture, food, abstract shapes, etc.

- rig_type: how the object MOVES and should be rigged — based on pose and structure,
    not on what the object is. A dog standing upright on two legs is "biped" not "quadruped".
    vehicle    — wheels and axles (car, truck, bike, spacecraft)
    mechanical - interlocking mechanical parts (tools, toys, gadgets)
    other      — no clear locomotion structure (snake, fish, furniture, abstract)

- style: describe the visual style and medium in a few specific words.
    This is critical — it will be used to preserve the exact look during augmentation.
    Be precise about technique, detail level, and artistic approach.
    Examples:
      "child's pencil sketch, rough lines, minimal detail, amateur"
      "watercolor painting, soft edges, muted colors, loose brushwork"
      "3D render, photorealistic, metallic bronze surface"
      "cartoon, bold outlines, flat bright colors, simple shapes"
      "crayon drawing, thick lines, basic shapes, bright colors"
      "photograph, realistic, natural lighting, high detail"
      "pixel art, 8-bit style, limited color palette"
      "oil painting, textured brushstrokes, rich colors"
      "digital illustration, clean lines, cel-shaded"
    Never use generic terms like "image" or "picture" — be specific about the medium.

- rigid_parts: list of part labels that should not deform during animation.
    A part is rigid if it is made of hard material and has no joints
    Use only these labels: head, body, base, axle
    Examples:
       "bicycle"            → ["body"]   (rigid bike body)
      "car"                 → ["body"]   (rigid car body)
      "a bunny stapler"   → [ "base"]     (rigid head and base)
    Leave empty [] if the object is organic/soft and should deform naturally.

- needs_augmentation: true if the current pose will make rigging very difficult:
    if a vehicle and the wheels are in a front of the car or 3/4 view, better to make a side view
    Set false if pose is neutral/spread out (e.g. already a clean side view) and none of the above apply.
    Do NOT set false just because rig_type is "vehicle" — the wheel-angle rule
    above applies specifically to vehicles. Mechanical objects are not reposed.

- augment_prompt: only if needs_augmentation is true — describe the pose change needed
    while PRESERVING the original style, materials, and appearance.
    Always start with style preservation, then describe the pose change.
    Examples by rig_type:
      vehicle: "Keep the exact same character appearance. Repose into a side view of the vehicle"
      
    Leave empty string if needs_augmentation is false.
"""
    return header + rules

