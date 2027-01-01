import hashlib
import inspect
import json
import math
import re

import cv2
import numpy as np
from PIL import Image

from .layout import (
    _clean_vlm_short_reply,
    _clip_supports_think_tag,
    _inspect_clip_bound_tokens,
    _prepare_vl_probe_tensor,
)
from .utils import (
    MAX_CANVAS_DIM,
    emit_editor_status,
    has_comfy_node,
    invoke_comfy_node,
    pil_to_tensor,
    snap_dim,
)

OUTPAINT_LORA_TRIGGER = (
    "Outpaint the image: replace the solid gray areas with a seamless continuation "
    "of the scene, keeping the existing picture unchanged."
)

# Qwen 2.1 / FLUX 3 horizontal UI/viewer limit is ±45 deg, with 2x angle scaling (180° -> 90° full-frame pan; ±45° = 50% width)
OUTPAINT_UI_MAX_AZ_DEG = 45.0
OUTPAINT_FULL_PAN_AZ_DEG = 90.0
OUTPAINT_DEFAULT_GRAY_PCT = 25
OUTPAINT_MIN_GRAY_PCT = 15
OUTPAINT_MAX_GRAY_PCT = 50


def compute_outpaint_relay_plan(az_deg: float, gray_margin_pct: float = OUTPAINT_DEFAULT_GRAY_PCT):
    """Compute (n_passes, gray_frac_x, max_gray_frac, clamped_pct) for horizontal pan-outpaint.
    UI/viewer range is ±45 deg with 2x scaling (90 deg = 100% frame width, so ±45 deg = 50% width):
      - 25% (default, 1/4): 1 pass up to ±22.5 deg, 2 passes × 25% at ±45 deg
      - 33% (1/3):          1 pass up to ±30 deg, 2 passes × 25% at ±45 deg
      - 50% (max, 1/2):     1 pass × 50% at ±45 deg"""
    try:
        raw_pct = float(gray_margin_pct if gray_margin_pct is not None else OUTPAINT_DEFAULT_GRAY_PCT)
    except (TypeError, ValueError):
        raw_pct = float(OUTPAINT_DEFAULT_GRAY_PCT)
    pct = max(OUTPAINT_MIN_GRAY_PCT, min(OUTPAINT_MAX_GRAY_PCT, int(round(raw_pct))))
    max_gray_frac = (1.0 / 3.0) if pct == 33 else (float(pct) / 100.0)
    total_pan_frac = min(1.0, abs(float(az_deg or 0.0)) / OUTPAINT_FULL_PAN_AZ_DEG)
    if total_pan_frac < 1e-4:
        return 1, 0.0, max_gray_frac, pct
    n_passes = max(1, int(math.ceil((total_pan_frac - 1e-4) / max_gray_frac)))
    gray_frac_x = min(max_gray_frac, total_pan_frac / float(n_passes))
    return n_passes, gray_frac_x, max_gray_frac, pct


def clamp_angle_for_backend(azimuth: float, elevation: float, distance: float, backend_id: str):
    """Normalize and clamp (azimuth, elevation, distance) according to backend capabilities.
    - MiniMax-H3-Image / Qwen-Image-Edit-2511: Azimuth -180..+180 deg, Elevation -60..+90 deg (full 360° orbit)
    - Qwen-Image-2.1 / FLUX 3 Image Klein: Azimuth -45..+45 deg (2x scaling, 90°=100% width), Elevation -60..+90 deg (vertical unrestricted)"""
    bk = str(backend_id or "").strip().lower()
    raw_az = ((float(azimuth or 0.0) % 360.0) + 540.0) % 360.0 - 180.0
    if bk in ("minimax_h3", "qwen_edit_2511", "ideogram_46"):
        az = max(-180.0, min(180.0, raw_az))
    else:
        az = max(-OUTPAINT_UI_MAX_AZ_DEG, min(OUTPAINT_UI_MAX_AZ_DEG, raw_az))
    el = max(-60.0, min(90.0, float(elevation or 0.0)))
    dist = max(0.35, min(2.50, float(distance if distance is not None else 1.0)))
    return az, el, dist


def build_qwen2511_multi_angle_prompt(
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
    background_hint: str = "",
    global_edit_prompt: str = "",
    keypoint_hint: str = "",
) -> str:
    """Build exact `<sks> [azimuth] [elevation] [distance]` prompt for
    fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA (8 azimuths × 4 elevations × 3 distances = 96 poses)."""
    az_360 = ((float(azimuth or 0.0) % 360.0) + 360.0) % 360.0
    az_idx = int(round(az_360 / 45.0)) % 8
    az_table = (
        "front view",                # 0°
        "front-right quarter view",  # 45°
        "right side view",           # 90°
        "back-right quarter view",   # 135°
        "back view",                 # 180°
        "back-left quarter view",    # 225° (-135°)
        "left side view",            # 270° (-90°)
        "front-left quarter view",   # 315° (-45°)
    )
    az_desc = az_table[az_idx]

    el = float(elevation or 0.0)
    if el <= -15.0:
        el_desc = "low-angle shot"
    elif el < 15.0:
        el_desc = "eye-level shot"
    elif el < 45.0:
        el_desc = "elevated shot"
    else:
        el_desc = "high-angle shot"

    dist = max(0.35, min(2.50, float(distance if distance is not None else 1.0)))
    if dist <= 0.78:
        dist_desc = "close-up"
    elif dist >= 1.35:
        dist_desc = "wide shot"
    else:
        dist_desc = "medium shot"

    prompt = f"<sks> {az_desc} {el_desc} {dist_desc}"
    extras = []
    kp = str(keypoint_hint or "").strip().rstrip(".")
    if kp:
        extras.append(kp[0].upper() + kp[1:])
    if str(background_hint or "").strip():
        extras.append(str(background_hint).strip().rstrip("."))
    clean_global = strip_camera_angle_clauses(global_edit_prompt)
    if clean_global:
        extras.append(clean_global.rstrip("."))
    if extras:
        prompt = f"{prompt}. " + ". ".join(extras) + "."
    return prompt


def is_identity_angle(azimuth: float, elevation: float, distance: float) -> bool:
    return (
        abs(float(azimuth or 0.0)) < 1.5
        and abs(float(elevation or 0.0)) < 1.5
        and abs(float(distance if distance is not None else 1.0) - 1.0) < 0.04
    )


def format_angle_shot_label(azimuth: float, elevation: float, distance: float) -> str:
    az_i = int(round(float(azimuth or 0.0)))
    el_i = int(round(float(elevation or 0.0)))
    zoom_pct = int(round((1.0 / max(0.35, float(distance or 1.0))) * 100.0))
    if zoom_pct != 100:
        return f"Az {az_i:+d}° / El {el_i:+d}° / {zoom_pct}%"
    return f"Az {az_i:+d}° / El {el_i:+d}°"


_CAMERA_ANGLE_CLAUSE_PATTERNS = (
    re.compile(
        r"(?i)\b(?:rotate|turn|orbit|pan|tilt|move|shift|swing|change|switch)\b[^.!?\n]{0,60}\b(?:camera|viewpoint|view\s*angle|perspective|angle)\b"
    ),
    re.compile(
        r"(?i)\b(?:camera\s*(?:angle|view|viewpoint|position|orbit|rotation)|bird['’]?s[-\s]?eye|worm['’]?s[-\s]?eye|top[-\s]?down|high[-\s]?angle|low[-\s]?angle|rear\s+view|back\s+view|side\s+view|three[-\s]?quarter\s+view)\b"
    ),
    re.compile(
        r"(?i)\b(?:\d+\s*(?:deg(?:ree)?s?|°)\s*(?:to\s+the\s+)?(?:left|right|up|down|around)|(?:left|right)\s*\d+\s*(?:deg(?:ree)?s?|°))\b"
    ),
    re.compile(
        r"(?:カメラ(?:アングル|視点|位置|角度)?|視点|アングル).{0,20}(?:回転|回す|回して|左|右|上|下|変更|移動|後ろ|背面|俯瞰|あおり|アオリ)"
    ),
    re.compile(
        r"(?:左|右)\s*\d+\s*(?:度|°)\s*(?:回転|回す|回して|カメラ|視点)?"
    ),
)


def strip_camera_angle_clauses(text: str) -> str:
    """Remove camera-angle / rotation sentences from Global Prompt when 3D Camera Angle is active,
    preventing contradictory instructions (e.g. '90 degrees to the right. 90 degrees to the left.')
    while keeping non-camera style / lighting / weather edits intact."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    parts = [p.strip() for p in re.split(r"(?:(?<=[.!?])\s+|(?<=[。！？\n])\s*)", raw) if p and p.strip()]
    kept = []
    for part in parts:
        if any(rx.search(part) for rx in _CAMERA_ANGLE_CLAUSE_PATTERNS):
            continue
        kept.append(part)
    return " ".join(kept).strip()



_ANGLE_VL_REASON_CACHE = {}
_ANGLE_VL_BIND_CACHE = {}
_ANGLE_VL_UNSUPPORTED_CLIP_INFO = {}

_ANGLE_VL_PARTICIPLE_STARTS = (
    "facing",
    "showing",
    "bringing",
    "looking",
    "viewing",
    "centering",
    "framing",
    "capturing",
    "revealing",
    "placing",
    "positioning",
    "highlighting",
    "keeping",
    "with",
)

_ANGLE_VL_EMPTY_VALS = {"none", "n/a", "na", "nothing", "unknown", "empty", "null", "-"}
_ANGLE_VL_REFUSAL_RE = re.compile(
    r"(?i)^(?:sorry|i\s+cannot|i\s+can'?t|unable\s+to|none|n/a|nothing|unchanged|unknown)\b"
)
_ANGLE_VL_DOWN_WORDS_RE = re.compile(
    r"(?i)\b(?:top[- ]?down|bird'?s[- ]?eye|overhead|high[- ]?angle|looking\s+down(?:\s+at)?|from\s+above)\b"
)
_ANGLE_VL_UP_WORDS_RE = re.compile(
    r"(?i)\b(?:worm'?s[- ]?eye|low[- ]?angle|looking\s+up(?:\s+at)?|from\s+below)\b"
)
_MANUAL_VIEW_OVERRIDE_RE = re.compile(
    r"(?i)(?:\b(?:front|back|rear|side|profile|facing|top[- ]?down|overhead|bird'?s[- ]?eye|low[- ]?angle|close[- ]?up|view\s+of)\b|"
    r"正面|背面|後ろ|横顔|側面|真上|俯瞰|煽り)"
)

VL_ANGLE_SYSTEM_PROMPT = (
    "You are a 3D camera viewpoint analyst for image editing.\n"
    "Given Picture 1 and a target camera move, perform exactly 4 steps in order:\n\n"
    "STEP 0 — CLASSIFY THE SCENE TYPE (SCENE):\n"
    "- object: indoor room, furniture, single person, portrait, animal, vehicle, dish, or single foreground product.\n"
    "- street: outdoor street, road, alley, avenue, or urban corridor with buildings/storefronts lining the sides.\n"
    "- building: outdoor standalone building, corner architecture, train station, temple, church, castle, or skyscraper facade.\n"
    "- crowd: outdoor crowd, busy crosswalk, plaza, festival, market, or group of many pedestrians/people.\n\n"
    "STEP 1 — FIND THE CONCRETE TARGET LANDMARK (OBJECT):\n"
    "- For object / building: pick the SINGLE physical object, subject, or main building occupying the largest visible area (2-5 simple English words; ignore plain walls, floor, ceiling, or sky).\n"
    "- For street (CRITICAL): NEVER pick \"street\", \"road\", \"snow-covered street\", \"alley\", or \"scene\" as OBJECT! "
    "A street corridor has no front or back. Instead, pick the concrete physical landmark/building on the side the NEW camera will face across the road:\n"
    "  * If the camera moves LEFT (looking across toward the RIGHT side of Picture 1) -> pick the prominent building/storefront/entrance/kiosk on the RIGHT side of Picture 1 (e.g., \"glass office building and subway entrance\", \"brick cafe storefronts\").\n"
    "  * If the camera moves RIGHT (looking across toward the LEFT side of Picture 1) -> pick the prominent building/storefront/structure on the LEFT side of Picture 1 (e.g., \"gray stone office building\", \"wooden shopfronts\").\n"
    "  * If orbiting 180 deg behind -> pick \"opposite end of the street\" or the main foreground buildings seen from behind.\n"
    "- For crowd: pick the concrete crowd/group anchor (e.g., \"walking pedestrians\", \"crosswalk crowd\", \"festival crowd\").\n\n"
    "STEP 2 — REASON HOW THE SCENE CHANGES AT THE TARGET CAMERA POSITION (CURRENT & REASONING):\n"
    "- Imagine a top-down clock face centered on the scene. The original camera in Picture 1 stands at 6:00 looking toward 12:00 "
    "(9:00 = left side of Picture 1, 3:00 = right side of Picture 1).\n"
    "- Rules by SCENE:\n"
    "  * If SCENE is object or building:\n"
    "    Determine where OBJECT's FRONT currently points (bed/sofa/chair/desk: headboard/backrest toward foot/front; person/animal: face/chest; vehicle: front grille/headlights; building: main entrance facade).\n"
    "    Diagonal-view check (CRITICAL): Never lazily call a diagonal 3/4 view \"6:00\". "
    "If the back/headboard/rear sits on the RIGHT side of Picture 1 and the front/foot extends toward bottom-left/left, its front points to 7:30-8:30. "
    "If its back/rear sits on the LEFT side and its front extends toward bottom-right/right, its front points to 3:30-4:30. Use 6:00 ONLY when genuinely symmetrical straight-on.\n"
    "    Compare OBJECT's front clock position with the TARGET camera clock position: within ~1h -> front facing view; ~1.5-2h -> three-quarter front view; ~3h (~90 deg) -> side profile view; ~4-5h -> rear three-quarter view; ~6h (~180 deg) -> back view.\n"
    "  * If SCENE is street:\n"
    "    The original 1-point corridor runs from 6:00 to 12:00, with left-side buildings at 9:00 (facing right toward 3:00) and right-side buildings at 3:00 (facing left toward 9:00).\n"
    "    - Camera moves ~60-115 deg LEFT (to ~8:00-9:30): stands on the left side looking STRAIGHT ACROSS the road at the 3:00 right-side OBJECT facing nearly flat and straight-on! The road runs horizontally across the bottom foreground, the old left-side buildings are behind the camera out of frame, and the old 12:00 distant street end is off-screen to the left.\n"
    "    - Camera moves ~60-115 deg RIGHT (to ~2:30-4:00): stands on the right side looking STRAIGHT ACROSS the road at the 9:00 left-side OBJECT facing nearly flat and straight-on! The road runs horizontally across the bottom foreground, the old right-side buildings are behind the camera out of frame, and the old 12:00 distant street end is off-screen to the right.\n"
    "    - Camera moves ~25-59 deg LEFT/RIGHT: steep oblique diagonal view across the road toward the opposite-side OBJECT, with the street vanishing sharply off to the camera side.\n"
    "    - Camera moves ~180 deg (to ~12:00): reverse counter-shot looking straight back in the opposite direction.\n"
    "  * If SCENE is crowd:\n"
    "    ~60-115 deg orbit -> lateral side profile view across the crowd with closer foreground pedestrians passing on the camera side; ~25-59 deg -> steep diagonal view across the crowd; ~180 deg -> rear view from behind the crowd showing backs of heads and shoulders.\n"
    "  * If OBJECT has no distinct front/back (round dish, bowl, tree, mountain), describe its new appearance by the requested elevation/distance.\n\n"
    "STEP 3 — CONVERT TO SHORT PROMPT (PROMPT) & NEW-VIEWPOINT LAYOUT (LAYOUT):\n"
    "- PROMPT: ONE ultra-short English viewpoint phrase (3-10 words) describing how OBJECT appears from the NEW camera position.\n"
    "  * Mention ONLY OBJECT (never say \"street\" or \"road\" as the object of a front/3/4 view).\n"
    "  * NEVER write \"left\" or \"right\" inside \"side profile view\", \"three-quarter view\", or before storefronts/buildings in PROMPT.\n"
    "  * NEVER contradict the requested elevation (no \"top-down\"/\"high-angle\"/\"looking down\" unless tilting downward; no \"low-angle\"/\"looking up\" unless tilting upward).\n"
    "  * NEVER include degree numbers, clock times, \"rotate\", \"camera\", \"Picture 1\", or \"image 1\".\n"
    "- LAYOUT: ONE concrete sentence (10-22 English words) describing the NEW transformed composition.\n"
    "  * CRITICAL LEFT/RIGHT SCREEN DIRECTION RULE (for side profiles & 3/4 views): Standing at TARGET camera looking inward at center, "
    "clock positions CLOCKWISE from TARGET (+1h to +5h, e.g. camera at 3:00 viewing a 6:00 front) face toward the LEFT of the new frame (\"looking toward the left\"); "
    "clock positions COUNTER-CLOCKWISE from TARGET (-1h to -5h, e.g. camera at 9:00 viewing a 6:00 front) face toward the RIGHT of the new frame (\"looking toward the right\").\n"
    "  * CRITICAL: When orbiting horizontally (>=25 deg) in a street scene, NEVER describe the old unchanged 1-point corridor "
    "(FORBIDDEN: \"street stretches forward\", \"buildings flanking both sides\", \"centered in the distance\"). "
    "Describe OBJECT facing the camera across the horizontal/diagonal road in the foreground.\n"
    "  * Never invent new objects, never horizontally mirror left/right, and never repeat degree numbers or clock times.\n\n"
    "Examples (for format and 3D logic ONLY — inspect Picture 1 for the real scene):\n"
    "[Target: 8:30 (orbited 75 deg LEFT), eye-level]\n"
    "SCENE: object\n"
    "OBJECT: gray sofa\n"
    "CURRENT: backrest on right (2:00), front faces bottom-left (8:00)\n"
    "REASONING: Target camera at 8:30 stands almost directly in front of the sofa's 8:00 front.\n"
    "PROMPT: front facing view of the gray sofa\n"
    "LAYOUT: The gray sofa is centered facing straight toward the camera with its backrest behind it and the side table beside it.\n\n"
    "[Target: 8:30 (orbited 75 deg LEFT), eye-level]\n"
    "SCENE: street\n"
    "OBJECT: glass office building and subway entrance\n"
    "CURRENT: right-side glass building and subway entrance at 3:00 facing left (9:00) across a straight snowy road\n"
    "REASONING: Target camera at 8:30 stands on the left side looking almost straight across the road at the 3:00 glass building and subway entrance.\n"
    "PROMPT: front facing view of the glass office building and subway entrance\n"
    "LAYOUT: The glass office building and subway entrance face straight toward the camera across the snowy road running horizontally in the foreground.\n\n"
    "[Target: 3:00 (orbited 90 deg RIGHT), eye-level]\n"
    "SCENE: object\n"
    "OBJECT: standing woman\n"
    "CURRENT: facing straight at camera (6:00), back at 12:00\n"
    "REASONING: Target camera at 3:00 is 3 hours from her 6:00 front (6:00 is clockwise from 3:00, so her face points LEFT).\n"
    "PROMPT: side profile view of the standing woman\n"
    "LAYOUT: The standing woman is centered in crisp side profile looking toward the left with the background extending behind her.\n\n"
    "[Target: 9:00 (orbited 90 deg LEFT), eye-level]\n"
    "SCENE: object\n"
    "OBJECT: standing man\n"
    "CURRENT: facing straight at camera (6:00), back at 12:00\n"
    "REASONING: Target camera at 9:00 is 3 hours from his 6:00 front (6:00 is counter-clockwise from 9:00, so his face points RIGHT).\n"
    "PROMPT: side profile view of the standing man\n"
    "LAYOUT: The standing man is centered in crisp side profile looking toward the right with the background extending behind him.\n\n"
    "[Target: 7:30 (orbited 45 deg LEFT), eye-level]\n"
    "SCENE: building\n"
    "OBJECT: brick corner building\n"
    "CURRENT: angled corner building with main facade facing bottom-left (7:30) and side wall toward 1:30\n"
    "REASONING: Target camera at 7:30 stands directly facing the building's 7:30 main facade.\n"
    "PROMPT: straight-on front view of the brick corner building\n"
    "LAYOUT: The brick corner building's main facade faces flat and centered toward the camera with the street running horizontally along the base.\n\n"
    "[Target: 9:00 (orbited 90 deg LEFT), eye-level]\n"
    "SCENE: crowd\n"
    "OBJECT: walking pedestrians\n"
    "CURRENT: pedestrians walking along a busy street toward the 6:00 camera\n"
    "REASONING: Target camera at 9:00 looks laterally across the street, viewing the walking pedestrians in side profile.\n"
    "PROMPT: side profile view across the walking pedestrians\n"
    "LAYOUT: Foreground pedestrians pass close on the left in side profile while the crowd and street stretch horizontally across the frame.\n\n"
    "[Target: 6:00 (no horizontal orbit), top-down overhead (+75 deg)]\n"
    "SCENE: object\n"
    "OBJECT: ramen bowl\n"
    "CURRENT: round bowl seen from a front-high angle\n"
    "REASONING: Camera rises directly overhead to +75 deg with no horizontal orbit, looking straight down into the bowl.\n"
    "PROMPT: top-down view of the ramen bowl\n"
    "LAYOUT: The round ramen bowl fills the center seen straight from above showing all toppings and broth cleanly on the table.\n\n"
    "Output ONLY these 6 lines in exact order:\n"
    "SCENE: <object | street | building | crowd>\n"
    "OBJECT: <2-5 English words — concrete landmark, NEVER 'street'/'road'/'scene'>\n"
    "CURRENT: <brief current orientation>\n"
    "REASONING: <1 short sentence comparing CURRENT with Target camera>\n"
    "PROMPT: <3-10 English words>\n"
    "LAYOUT: <1 concise sentence (10-22 English words) describing the NEW transformed viewpoint>"
)


def format_camera_clock_position(azimuth: float) -> str:
    """Map UI azimuth (-180..+180) onto a top-down clock face where 6:00 = original camera,
    9:00 = left (-90°), 3:00 = right (+90°), 12:00 = behind (±180°)."""
    az = float(azimuth or 0.0)
    total_min = int(round((6.0 - (az / 30.0)) * 60.0)) % 720
    hr = total_min // 60
    mn = total_min % 60
    if hr == 0:
        hr = 12
    return f"{hr}:{mn:02d}"


def build_vl_angle_user_prompt(
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
) -> str:
    """Build the concise, unambiguous per-angle user query for VL_ANGLE_SYSTEM_PROMPT,
    explicitly indicating which side of Picture 1 the new camera looks across toward."""
    az = float(azimuth or 0.0)
    el = float(elevation or 0.0)
    dist = max(0.35, min(2.50, float(distance if distance is not None else 1.0)))
    abs_az = abs(az)
    az_i = int(round(abs_az))
    el_i = int(round(el))
    clock_str = format_camera_clock_position(az)

    street_target_rule = ""
    if abs_az < 3.0:
        horiz_desc = "6:00 (no horizontal orbit)"
    elif abs_az >= 158.0:
        horiz_desc = f"{clock_str} (camera moves 180 deg behind the scene, looking straight back in the opposite direction)"
        street_target_rule = "Street/outdoor rule: describe the 180-deg reverse rear view looking straight back; never describe the original forward view.\n"
    elif az < 0:
        horiz_desc = f"{clock_str} (camera moves {az_i} deg LEFT to the left side, looking across toward the RIGHT side of Picture 1)"
        if abs_az >= 25.0:
            street_target_rule = (
                "Screen-direction note: from this LEFT-side camera looking right, a subject originally facing 6:00 faces toward the RIGHT of the new frame.\n"
                "Street/outdoor rule: if Picture 1 is a street/corridor, pick a concrete building/storefront/entrance on the RIGHT side "
                "of Picture 1 as OBJECT (NEVER pick 'street' or 'road'), and describe the road running horizontally/diagonally in the foreground "
                "(NEVER 'stretches forward with buildings flanking both sides').\n"
            )
    else:
        horiz_desc = f"{clock_str} (camera moves {az_i} deg RIGHT to the right side, looking across toward the LEFT side of Picture 1)"
        if abs_az >= 25.0:
            street_target_rule = (
                "Screen-direction note: from this RIGHT-side camera looking left, a subject originally facing 6:00 faces toward the LEFT of the new frame.\n"
                "Street/outdoor rule: if Picture 1 is a street/corridor, pick a concrete building/storefront/entrance on the LEFT side "
                "of Picture 1 as OBJECT (NEVER pick 'street' or 'road'), and describe the road running horizontally/diagonally in the foreground "
                "(NEVER 'stretches forward with buildings flanking both sides').\n"
            )

    if el >= 72.0:
        elev_desc = f"top-down overhead (+{el_i} deg, looking straight down — include 'top-down' in PROMPT)"
    elif el >= 38.0:
        elev_desc = f"high-angle (+{el_i} deg, looking down — include 'high-angle' in PROMPT)"
    elif el >= 10.0:
        elev_desc = f"slightly elevated (+{el_i} deg, looking slightly down)"
    elif el <= -35.0:
        elev_desc = f"steep worm's-eye low-angle ({el_i} deg, looking sharply upward — include 'low-angle' in PROMPT)"
    elif el <= -10.0:
        elev_desc = f"low-angle ({el_i} deg, looking upward — do NOT write high-angle or top-down in PROMPT)"
    else:
        elev_desc = "eye-level (0 deg, level horizon — do NOT write high-angle, top-down, or low-angle in PROMPT)"

    if dist <= 0.65:
        dist_desc = "tight close-up (include 'close-up' in PROMPT)"
    elif dist <= 0.86:
        dist_desc = "slightly closer framing"
    elif dist >= 1.45:
        dist_desc = "wide establishing shot (include 'wide' in PROMPT)"
    elif dist >= 1.14:
        dist_desc = "slightly wider framing"
    else:
        dist_desc = "same camera distance"

    return (
        f"Target camera position: {horiz_desc}\n"
        f"Target vertical pitch: {elev_desc}\n"
        f"Target distance: {dist_desc}\n"
        f"{street_target_rule}\n"
        "Inspect Picture 1 and output ONLY the 6 lines (SCENE, OBJECT, CURRENT, REASONING, PROMPT, LAYOUT)."
    )

def _filter_kwargs_for_callable(fn, kwargs: dict) -> dict:
    try:
        sig = inspect.signature(fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw:
            return dict(kwargs)
        return {k: v for k, v in kwargs.items() if k in sig.parameters}
    except Exception:
        return dict(kwargs)


def _describe_clip_class(clip) -> str:
    if clip is None:
        return "None"
    parts = []
    for attr in ("cond_stage_model", "tokenizer"):
        obj = getattr(clip, attr, None)
        if obj is not None:
            nm = type(obj).__name__
            if nm and nm not in parts:
                parts.append(nm)
    if not parts:
        parts.append(type(clip).__name__)
    return parts[0]


def _has_manual_view_cue(background_hint: str) -> bool:
    return bool(_MANUAL_VIEW_OVERRIDE_RE.search(str(background_hint or "").strip()))


def _sanitize_vl_short_prompt(raw_prompt: str, elevation: float = 0.0) -> str:
    """Clean formatting boilerplate, pitch contradictions, and left/right profile collisions
    from the VLM's Step 3 PROMPT while preserving its reasoned viewpoint and object."""
    s = str(raw_prompt or "").strip()
    if not s:
        return ""
    s = re.sub(r"^\*+\s*|\s*\*+$", "", s).strip()
    s = re.sub(r"^(?:PROMPT|SHORT_PROMPT|VIEW|OUTPUT|ANSWER)\s*:\s*", "", s, flags=re.IGNORECASE).strip()
    s = s.strip("`'\".;: -•*")

    # Strip echoed rotation/clock/image boilerplate
    s = re.sub(
        r"(?i)^(?:rotate|turn|shift|move|change|orbit)\s+the\s+camera(?:\s+(?:angle|horizontally))?[^,.]*[,.;:]?\s*",
        "",
        s,
    ).strip()
    s = re.sub(r"(?i)\b(?:in|from|of)\s+(?:picture|image)\s*1\b", "", s)
    s = re.sub(r"(?i)\b(?:at|by|from|of|around)?\s*[+-]?\d+\s*(?:degrees?|deg|°)\b", "", s)
    s = re.sub(r"(?i)\b(?:at|from|toward|to)?\s*\d{1,2}:\d{2}\b", "", s)

    # Prevent left/right word collision inside side profile / three-quarter / facade phrases
    s = re.sub(r"(?i)\b(?:left|right)[-\s]+(side\s+profile)\b", r"\1", s)
    s = re.sub(r"(?i)\b(?:left|right)[-\s]+(three[- ]quarter)\b", r"\1", s)
    s = re.sub(r"(?i)\b(front|rear)[-\s]+(?:left|right)[-\s]+(three[- ]quarter)\b", r"\1 \2", s)
    s = re.sub(r"(?i)\b(?:left|right)[-\s]+side\s+((?:[a-z-]+\s+){0,2}(?:storefronts?|buildings?|shops?|facades?|houses?))\b", r"\1", s)

    # Enforce pitch consistency with requested elevation
    el = float(elevation or 0.0)
    if el <= 5.0:
        s = _ANGLE_VL_DOWN_WORDS_RE.sub("", s)
    if el >= -5.0:
        s = _ANGLE_VL_UP_WORDS_RE.sub("", s)

    # Keep only the first concise clause if VLM appended extra commas
    if "," in s:
        first_cl = s.split(",", 1)[0].strip(" ,.;:-")
        if len(first_cl.split()) >= 3:
            s = first_cl

    s = re.sub(r"\s+", " ", s).strip(" ,.;:-")
    s = re.sub(r"^(?:a|an)\s+", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"(?i)(?:\s+\b(?:from|at|by|with|to|in|on)\b)+$", "", s).strip(" ,.;:-")

    if not s or _ANGLE_VL_REFUSAL_RE.search(s):
        return ""
    words = s.split()
    if len(words) < 2:
        return ""
    if len(words) > 12:
        s = " ".join(words[:12]).rstrip(" ,.;:-")
    if len(s) > 96:
        s = s[:96].rsplit(" ", 1)[0].rstrip(" ,.;:-")

    # Normalize lowercase first word for clean joining in both comma and sentence forms
    first_w = s.split(" ", 1)[0]
    if first_w and not first_w.isupper():
        s = first_w.lower() + s[len(first_w):]
    return s


def _sanitize_vl_layout_sentence(raw_layout: str, elevation: float = 0.0) -> str:
    """Sanitize the optional 1-sentence spatial anchor (LAYOUT) used to stabilize MiniMax-H3-Image."""
    s = str(raw_layout or "").strip()
    if not s:
        return ""
    s = re.sub(r"^\*+\s*|\s*\*+$", "", s).strip()
    s = re.sub(r"^(?:LAYOUT|COMPOSITION)\s*:\s*", "", s, flags=re.IGNORECASE).strip()
    s = s.strip("`'\";: -•*")
    m_sent = re.split(r"(?<=[.!?])\s+", s)
    if m_sent and m_sent[0].strip():
        s = m_sent[0].strip()

    s = re.sub(r"(?i)\b(?:in|from|of)\s+(?:picture|image)\s*1\b", "", s)
    s = re.sub(r"(?i)\b(?:at|by|from|of|around)?\s*[+-]?\d+\s*(?:degrees?|deg|°)\b", "", s)
    s = re.sub(r"(?i)\b(?:at|from|toward|to)?\s*\d{1,2}:\d{2}\b", "", s)

    el = float(elevation or 0.0)
    if el <= 5.0 and _ANGLE_VL_DOWN_WORDS_RE.search(s):
        s = _ANGLE_VL_DOWN_WORDS_RE.sub("", s)
    if el >= -5.0 and _ANGLE_VL_UP_WORDS_RE.search(s):
        s = _ANGLE_VL_UP_WORDS_RE.sub("", s)

    s = re.sub(r"\s+", " ", s).strip(" ,.;:-")
    s = re.sub(r"(?i)(?:\s+\b(?:from|at|by|with|to|in|on|and|the|a|an)\b)+$", "", s).strip(" ,.;:-")
    if not s or _ANGLE_VL_REFUSAL_RE.search(s):
        return ""
    words = s.split()
    if len(words) < 5:
        return ""
    if len(words) > 28:
        s = " ".join(words[:28]).rstrip(" ,.;:-")
    if len(s) > 190:
        s = s[:190].rsplit(" ", 1)[0].rstrip(" ,.;:-")
    return s[0].upper() + s[1:] + "."


_INDOOR_OBJECT_GUARD_RE = re.compile(
    r"(?i)\b(?:bed|bedroom|hospital\s+room|sofa|couch|desk|chair|dining\s+table|coffee\s+table|kitchen|bathroom|living\s+room|indoor|interior|armchair|wardrobe|bookshelf|headboard|mattress|pillow|ramen|bowl|plate|cup|mug)\b"
)
_OUTDOOR_CROWD_RE = re.compile(
    r"(?i)\b(?:crowd|pedestrians?|passersby|commuters?|festival|parade|protest|audience|spectators?|busy\s+crosswalk|crowded\s+(?:street|plaza|square|market|sidewalk))\b"
)
_OUTDOOR_STREET_RE = re.compile(
    r"(?i)\b(?:street|alley|avenue|boulevard|roadway|sidewalk|crosswalk|storefronts?|shopfronts?|shopping\s+street|intersection|city\s+street|town\s+street|highway|lane|corridor)\b"
)
_OUTDOOR_BUILDING_RE = re.compile(
    r"(?i)\b(?:building|facade|skyscraper|tower|station|cathedral|church|temple|shrine|castle|palace|museum|courthouse|warehouse|apartment\s+block|office\s+block|house\s+exterior|exterior\s+architecture)\b"
)


_CLOCK_TIME_RE = re.compile(r"\b(1[0-2]|0?[1-9]):([0-5]\d)\b")
_BACK_CLAUSE_RE = re.compile(r"(?i)\b(?:back|backrest|headboard|rear|behind|tail|bumper)\b")
_FRONT_CLAUSE_RE = re.compile(r"(?i)\b(?:front|face|faces|facing|headlights|grille|foot|chest|toward\s+camera|at\s+camera)\b")


def _extract_subject_front_az_from_current(current_str: str):
    """Extract subject front clock position from VLM's CURRENT line and convert to signed azimuth
    (6:00 -> 0°, 9:00 -> -90°, 3:00 -> +90°, 12:00 -> 180°). Returns float or None."""
    raw = str(current_str or "").strip()
    if not raw:
        return None
    clauses = [c.strip() for c in re.split(r"[,;]+", raw) if c and c.strip()]
    picked = None
    # Pass 1: clause explicitly describing front/face with a clock time
    for cl in clauses:
        m = _CLOCK_TIME_RE.search(cl)
        if m and _FRONT_CLAUSE_RE.search(cl):
            picked = (int(m.group(1)), int(m.group(2)))
            break
    # Pass 2: any clause with a clock time that is NOT describing the back/headboard/rear
    if picked is None:
        for cl in clauses:
            m = _CLOCK_TIME_RE.search(cl)
            if m and not _BACK_CLAUSE_RE.search(cl):
                picked = (int(m.group(1)), int(m.group(2)))
                break
    # Pass 3: infer opposite of back/headboard/rear clock time if only back clock was stated
    if picked is None:
        for cl in clauses:
            m = _CLOCK_TIME_RE.search(cl)
            if m and _BACK_CLAUSE_RE.search(cl):
                bh, bm = int(m.group(1)), int(m.group(2))
                fh = ((bh + 6 - 1) % 12) + 1
                picked = (fh, bm)
                break
    if picked is None:
        # Handle plain text "facing straight at/toward camera" without clock digits
        if re.search(r"(?i)facing\s+(?:straight\s+)?(?:at|toward)\s+(?:the\s+)?camera", raw):
            return 0.0
        return None
    hr, mn = picked
    hours = (hr % 12) + (mn / 60.0)
    deg = ((6.0 - hours) * 30.0 + 180.0) % 360.0 - 180.0
    return 180.0 if abs(deg + 180.0) < 1e-6 else float(deg)


def _enforce_layout_profile_chirality(layout: str, current_str: str, azimuth: float, scene_type: str) -> str:
    """Verify that the VLM's LAYOUT left/right gaze/facing direction matches true 3D camera orbit
    physics (prevents VLM from copying 'looking toward the right' on BOTH Az +90° and Az -90°!).
    Exact formula: screen_x = sin(obj_front_az - cam_az):
      screen_x < 0 -> subject's front points toward screen LEFT
      screen_x > 0 -> subject's front points toward screen RIGHT."""
    s = str(layout or "").strip()
    if not s or scene_type not in ("object", "building"):
        return s
    az = float(azimuth or 0.0)
    if abs(az) < 15.0 or abs(az) > 165.0:
        return s
    obj_az = _extract_subject_front_az_from_current(current_str)
    if obj_az is None:
        return s
    screen_x = math.sin(math.radians(obj_az - az))
    if abs(screen_x) < 0.45:
        return s
    want = "left" if screen_x < 0.0 else "right"
    wrong = "right" if want == "left" else "left"

    # Replace inverted gaze/facing direction ("looking toward the right", "facing right", etc.)
    pat = re.compile(
        rf"(?i)\b((?:looking|facing|turned|turning|pointing|gazing)(?:\s+(?:toward|to)(?:\s+the)?)?\s+){wrong}\b"
    )
    fixed = pat.sub(rf"\1{want}", s)
    if fixed != s:
        print(
            f"[ComfyUI-jvXimage-editor] VL Layout chirality guard (Az {az:+.0f}°, obj_front={obj_az:+.0f}°): "
            f"corrected '{wrong}' -> '{want}'"
        )
    return fixed


_GENERIC_CORRIDOR_OBJ_RE = re.compile(
    r"(?i)^(?:(?:snow[- ]?covered|snowy|rainy|wet|busy|empty|city|urban|town|wide|narrow|quiet|downtown|japanese|european|main|commercial|shopping)\s+)*"
    r"(?:street|road|roadway|avenue|boulevard|alley|alleyway|lane|highway|corridor|intersection|sidewalk|scene|view|landscape)$"
)
_CORRIDOR_ECHO_LAYOUT_RE = re.compile(
    r"(?i)(?:stretches?\s+(?:straight\s+)?(?:forward|ahead)|extends?\s+(?:straight\s+)?(?:forward|ahead)|"
    r"flanking\s+both\s+sides|lining\s+both\s+sides|on\s+both\s+sides\s+of\s+the\s+(?:street|road)|"
    r"both\s+sides\s+of\s+the\s+(?:street|road)|centered\s+in\s+the\s+distance|down\s+the\s+center\s+of\s+the\s+(?:street|road)|"
    r"receding\s+(?:straight\s+)?(?:ahead|forward|into\s+the\s+distance))"
)


def _normalize_vl_scene_type(raw_scene: str, obj: str, cur: str, layout: str) -> str:
    """Normalize VL scene classification into ('object', 'street', 'building', 'crowd'),
    protecting indoor/single-object scenes while catching unlabelled outdoor streets/crowds/buildings."""
    rs = str(raw_scene or "").strip().lower()
    rs = re.sub(r"[^a-z_-]+", " ", rs).strip()
    if rs in ("street", "outdoor_street", "city_street", "road", "alley"):
        return "street"
    if rs in ("crowd", "outdoor_crowd", "pedestrians", "people", "group"):
        return "crowd"
    if rs in ("building", "outdoor_building", "architecture", "facade"):
        return "building"
    if rs in ("object", "indoor", "indoor_room", "room", "person", "portrait", "vehicle", "food", "product"):
        combo = f"{obj} {cur} {layout}"
        if not _INDOOR_OBJECT_GUARD_RE.search(combo):
            if _OUTDOOR_CROWD_RE.search(combo):
                return "crowd"
            if _OUTDOOR_STREET_RE.search(obj) or ("1-point" in cur.lower() and _OUTDOOR_STREET_RE.search(combo)):
                return "street"
        return "object"

    combo = f"{obj} {cur} {layout}"
    if _INDOOR_OBJECT_GUARD_RE.search(combo):
        return "object"
    if _OUTDOOR_CROWD_RE.search(combo):
        return "crowd"
    if _OUTDOOR_STREET_RE.search(combo):
        return "street"
    if _OUTDOOR_BUILDING_RE.search(obj):
        return "building"
    return "object"


def _parse_vlm_angle_reasoning_reply(
    text: str,
    azimuth: float = 0.0,
    elevation: float = 0.0,
    distance: float = 1.0,
) -> dict:
    """Parse the 4-line structured VL reasoning output:
      OBJECT: <dominant object>
      CURRENT: <current orientation>
      REASONING: <3D viewpoint reasoning>
      PROMPT: <short prompt>
    Returns dict `{object, current, reasoning, prompt}` or None if no valid prompt was produced."""
    cleaned = _clean_vlm_short_reply(text)
    if not cleaned:
        return None

    # Normalize markdown bold / list bullets before key labels (e.g. "- **PROMPT:** ...")
    norm_lines = []
    for raw_ln in cleaned.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        ln = re.sub(r"^(?:[-•*]+|\d+[\.\)])\s*", "", ln)
        ln = re.sub(r"^\*\*([A-Za-z_ ]+?)\*\*\s*:", r"\1:", ln)
        ln = re.sub(r"^\*\*([A-Za-z_ ]+?:)\*\*", r"\1", ln)
        norm_lines.append(ln)
    norm_text = "\n".join(norm_lines)

    def _grab_field(keys: tuple) -> str:
        pat = "|".join(keys)
        m = re.search(rf"(?im)^(?:{pat})\s*:\s*([^\r\n]+)", norm_text)
        return m.group(1).strip().strip("`'\"").strip() if m else ""

    raw_scene = _grab_field(("SCENE", "SCENE_TYPE", "CATEGORY"))
    obj = _grab_field(("OBJECT", "DOMINANT_OBJECT", "SUBJECT"))
    obj = re.sub(r"^(?:the|a|an)\s+", "", obj, flags=re.IGNORECASE).strip(" ,.;:-")
    if obj.lower() in _ANGLE_VL_EMPTY_VALS:
        obj = ""
    if len(obj.split()) > 6:
        obj = " ".join(obj.split()[:6]).rstrip(" ,.;:-")

    cur = _grab_field(("CURRENT", "CURRENT_ORIENTATION", "ORIENTATION"))
    rsn = _grab_field(("REASONING", "NEW_APPEARANCE", "INFERENCE"))
    raw_p = _grab_field(("PROMPT", "SHORT_PROMPT", "VIEW", "FINAL_PROMPT"))
    raw_l = _grab_field(("LAYOUT", "COMPOSITION"))

    if not raw_p and norm_lines:
        # Fallback if VLM skipped the PROMPT: label and wrote a plain short final line
        last_ln = norm_lines[-1]
        if not re.match(r"(?i)^(?:SCENE|SCENE_TYPE|CATEGORY|OBJECT|DOMINANT_OBJECT|SUBJECT|CURRENT|CURRENT_ORIENTATION|REASONING|LAYOUT|COMPOSITION)\s*:", last_ln):
            raw_p = last_ln

    prompt_clean = _sanitize_vl_short_prompt(raw_p, elevation=elevation)
    if not prompt_clean:
        return None

    layout_clean = _sanitize_vl_layout_sentence(raw_l, elevation=elevation)
    scene_type = _normalize_vl_scene_type(raw_scene, obj, cur, layout_clean)
    layout_clean = _enforce_layout_profile_chirality(layout_clean, cur, azimuth, scene_type)

    # Hard guard against 1-point corridor echo on horizontal outdoor street turns:
    # If VLM echoed the original forward street ("stretches forward with buildings flanking both sides"),
    # discard that poisoned LAYOUT so it never locks the image back to 0 deg!
    abs_az = abs(float(azimuth or 0.0))
    if scene_type == "street" and abs_az >= 25.0:
        if layout_clean and _CORRIDOR_ECHO_LAYOUT_RE.search(layout_clean):
            layout_clean = ""
        # If VLM lazily used generic "snow-covered street" / "city street" as OBJECT, rewrite generic
        # "front/three-quarter view of the street" into an unambiguous cross-street building view
        if _GENERIC_CORRIDOR_OBJ_RE.search(obj) or re.search(
            r"(?i)of\s+the\s+(?:[a-z-]+\s+){0,2}(?:street|road|avenue|alley|corridor)", prompt_clean
        ):
            if abs_az >= 158.0:
                prompt_clean = "reverse view looking back down the opposite direction of the street"
            elif abs_az >= 60.0:
                prompt_clean = "straight-on front elevation view of the buildings across the street"
            else:
                prompt_clean = "steep diagonal view of the buildings across the street"

    return {
        "scene_type": scene_type,
        "object": obj,
        "current": cur,
        "reasoning": rsn,
        "prompt": prompt_clean,
        "layout": layout_clean,
    }


def _try_builtin_textgen_reasoning(clip, sys_prompt: str, user_prompt: str, vl_img_4d, azimuth: float, elevation: float, distance: float, seed: int):
    combined = f"{sys_prompt}\n\n{user_prompt}"
    for node_name in ("TextGenerateV2", "TextGenerate"):
        if not has_comfy_node(node_name):
            continue
        for kw_try in (
            {
                "clip": clip,
                "prompt": combined,
                "images": {"image_1": vl_img_4d},
                "max_length": 224,
                "do_sample": False,
                "temperature": 0.0,
                "seed": int(seed) & 0x7FFFFFFF,
            },
            {
                "clip": clip,
                "prompt": combined,
                "image": vl_img_4d,
                "max_length": 224,
                "do_sample": False,
                "temperature": 0.0,
                "seed": int(seed) & 0x7FFFFFFF,
            },
        ):
            try:
                res = invoke_comfy_node(node_name, **kw_try)
                if res and isinstance(res[0], str) and res[0].strip():
                    parsed = _parse_vlm_angle_reasoning_reply(res[0], azimuth=azimuth, elevation=elevation, distance=distance)
                    if parsed is not None:
                        return parsed
            except Exception:
                continue
    return None


def infer_camera_angle_keypoint_hint_vl_with_status(
    clip,
    source_pil: Image.Image,
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
    seed: int = 42,
) -> tuple:
    """Run the 3-step VL reasoning protocol directly on the connected VLM CLIP:
      1) Find highest-occupancy dominant object (`OBJECT`),
      2) Reason how it appears at the target camera position (`CURRENT` + `REASONING`),
      3) Convert into one ultra-short English viewpoint prompt (`PROMPT`).
    Supports both legacy `llama_template` and latest ComfyUI `skip_template=True, thinking=False`
    APIs plus TextGenerateV2 fallback, with per-(CLIP, image, angle) caching.
    Returns `(prompt_str, status_note, trace_dict_or_None)`."""
    if clip is None or source_pil is None:
        return "", "No CLIP connected", None
    if is_identity_angle(azimuth, elevation, distance):
        return "", "", None

    clip_name = _describe_clip_class(clip)
    cid = id(getattr(clip, "tokenizer", clip))
    if cid in _ANGLE_VL_UNSUPPORTED_CLIP_INFO:
        return "", _ANGLE_VL_UNSUPPORTED_CLIP_INFO[cid], None

    az = float(azimuth or 0.0)
    el = float(elevation or 0.0)
    dist = max(0.35, min(2.50, float(distance if distance is not None else 1.0)))

    try:
        rgb_pil = source_pil.convert("RGB")
        thumb = rgb_pil.resize((64, 64), Image.Resampling.BILINEAR)
        img_hash = hashlib.sha1(thumb.tobytes()).hexdigest()[:16]
    except Exception:
        return "", "Image hash failed", None

    cache_key = (cid, img_hash, int(round(az)), int(round(el)), round(dist, 2))
    if cache_key in _ANGLE_VL_REASON_CACHE:
        cached = _ANGLE_VL_REASON_CACHE[cache_key]
        if cached:
            return cached["prompt"], "cached", cached
        return "", "VLM returned empty prompt", None

    safe_sys = VL_ANGLE_SYSTEM_PROMPT.replace("{", "(").replace("}", ")")
    safe_user = build_vl_angle_user_prompt(az, el, dist).replace("{", "(").replace("}", ")")

    asst_prefix = (
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        if _clip_supports_think_tag(clip)
        else "<|im_start|>assistant\n"
    )
    chat_tmpl = (
        f"<|im_start|>system\n{safe_sys}<|im_end|>\n"
        f"<|im_start|>user\n{{}}<|im_end|>\n"
        f"{asst_prefix}"
    )

    try:
        rgb_u8 = np.asarray(rgb_pil, dtype=np.uint8)
        vl_img_4d = _prepare_vl_probe_tensor(rgb_u8, max_area_side=448)
    except Exception:
        return "", "VL probe tensor failed", None

    if not (hasattr(clip, "tokenize") and hasattr(clip, "generate") and hasattr(clip, "decode")):
        parsed_tg = _try_builtin_textgen_reasoning(clip, safe_sys, safe_user, vl_img_4d, az, el, dist, seed)
        if parsed_tg is not None:
            _ANGLE_VL_REASON_CACHE[cache_key] = parsed_tg
            print(f"[ComfyUI-jvXimage-editor] VL Angle Reasoning via TextGenerate ({format_angle_shot_label(az, el, dist)}): {parsed_tg['prompt']}")
            return parsed_tg["prompt"], "TextGenerate", parsed_tg
        reason = f"{clip_name} has no VLM generate() — connect vl_clip (Qwen-VL / Qwen3-VL / Qwen3.5)"
        _ANGLE_VL_UNSUPPORTED_CLIP_INFO[cid] = reason
        print(f"[ComfyUI-jvXimage-editor] VL Keypoint Hint skipped: {reason}")
        return "", reason, None

    pic_pad = "Picture 1: <|vision_start|><|image_pad|><|vision_end|>"
    raw_pad = "<|vision_start|><|image_pad|><|vision_end|>"
    full_pic = chat_tmpl.replace("{}", f"{pic_pad}\n{safe_user}")
    full_raw = chat_tmpl.replace("{}", f"{raw_pad}\n{safe_user}")
    full_plain = chat_tmpl.replace("{}", safe_user)

    candidates = [
        (f"{pic_pad}\n{safe_user}", {"images": [vl_img_4d], "llama_template": chat_tmpl}, "llama_tmpl+4D_BHWC+pic_pad"),
        (f"{raw_pad}\n{safe_user}", {"images": [vl_img_4d], "llama_template": chat_tmpl}, "llama_tmpl+4D_BHWC+raw_pad"),
        (f"<image1>\n{safe_user}", {"images": [vl_img_4d], "llama_template": chat_tmpl}, "llama_tmpl+4D_BHWC+image1"),
        (full_pic, {"images": [vl_img_4d], "skip_template": True, "thinking": False}, "skip_tmpl+images+pic_pad"),
        (full_raw, {"images": [vl_img_4d], "skip_template": True, "thinking": False}, "skip_tmpl+images+raw_pad"),
        (full_plain, {"images": [vl_img_4d], "skip_template": True, "thinking": False}, "skip_tmpl+images+auto"),
        (full_pic, {"image": vl_img_4d[0], "skip_template": True, "thinking": False}, "skip_tmpl+image+pic_pad"),
        (full_plain, {"image": vl_img_4d[0], "skip_template": True, "thinking": False}, "skip_tmpl+image+auto"),
        (f"{pic_pad}\n{safe_user}", {"images": [vl_img_4d.movedim(-1, 1)], "llama_template": chat_tmpl}, "llama_tmpl+4D_BCHW+pic_pad"),
        (f"{pic_pad}\n{safe_user}", {"images": [vl_img_4d[0]], "llama_template": chat_tmpl}, "llama_tmpl+3D_HWC+pic_pad"),
    ]

    gen_kwargs = _filter_kwargs_for_callable(
        clip.generate,
        {
            "do_sample": False,
            "max_length": 224,
            "temperature": 0.0,
            "top_p": 0.9,
            "repetition_penalty": 1.05,
            "seed": int(seed) & 0x7FFFFFFF,
        },
    )
    dec_kwargs = _filter_kwargs_for_callable(clip.decode, {"skip_special_tokens": True})

    def _gen_and_parse(tok_obj, label_str: str):
        try:
            g_ids = clip.generate(tok_obj, **gen_kwargs)
        except Exception:
            try:
                g_ids = clip.generate(tok_obj, do_sample=False, max_length=224)
            except Exception as e_g:
                print(f"[ComfyUI-jvXimage-editor] VL Angle Reasoning generate failed ({label_str}): {e_g}")
                return None
        try:
            dec = clip.decode(g_ids, **dec_kwargs)
        except Exception as e_d:
            print(f"[ComfyUI-jvXimage-editor] VL Angle Reasoning decode failed ({label_str}): {e_d}")
            return None
        return _parse_vlm_angle_reasoning_reply(dec, azimuth=az, elevation=el, distance=dist)

    def _store_and_return(parsed_obj: dict, bind_lbl: str):
        if len(_ANGLE_VL_REASON_CACHE) >= 64:
            _ANGLE_VL_REASON_CACHE.clear()
        _ANGLE_VL_REASON_CACHE[cache_key] = parsed_obj
        print(
            f"[ComfyUI-jvXimage-editor] VL Angle Reasoning ({format_angle_shot_label(az, el, dist)} via {bind_lbl}): "
            f"SCENE={parsed_obj.get('scene_type')!r} | OBJ={parsed_obj.get('object')!r} | PROMPT={parsed_obj['prompt']!r}"
        )
        return parsed_obj["prompt"], bind_lbl, parsed_obj

    pref_idx = _ANGLE_VL_BIND_CACHE.get(cid)
    tried = set()
    if pref_idx is not None and 0 <= pref_idx < len(candidates):
        tried.add(pref_idx)
        c_p, c_kw, c_lbl = candidates[pref_idx]
        try:
            eff_kw = _filter_kwargs_for_callable(clip.tokenize, c_kw)
            if "images" in eff_kw or "image" in eff_kw:
                c_tok = clip.tokenize(c_p, **eff_kw)
                c_len, c_embed = _inspect_clip_bound_tokens(c_tok)
                if c_embed or c_len >= 16:
                    parsed = _gen_and_parse(c_tok, c_lbl)
                    if parsed is not None:
                        return _store_and_return(parsed, c_lbl)
        except Exception:
            pass
        _ANGLE_VL_BIND_CACHE.pop(cid, None)

    base_len, base_embed = 0, False
    try:
        tok_base = clip.tokenize(safe_user, **_filter_kwargs_for_callable(clip.tokenize, {"llama_template": chat_tmpl}))
        base_len, base_embed = _inspect_clip_bound_tokens(tok_base)
    except Exception:
        try:
            tok_base = clip.tokenize(full_plain)
            base_len, base_embed = _inspect_clip_bound_tokens(tok_base)
        except Exception:
            pass

    any_vision_bound = False
    for idx_c, (c_p, c_kw, c_lbl) in enumerate(candidates):
        if idx_c in tried:
            continue
        try:
            eff_kw = _filter_kwargs_for_callable(clip.tokenize, c_kw)
            if "images" not in eff_kw and "image" not in eff_kw:
                continue
            c_tok = clip.tokenize(c_p, **eff_kw)
            c_len, c_embed = _inspect_clip_bound_tokens(c_tok)
            if (c_embed and not base_embed) or (c_len >= base_len + 16):
                any_vision_bound = True
                parsed = _gen_and_parse(c_tok, c_lbl)
                if parsed is not None:
                    _ANGLE_VL_BIND_CACHE[cid] = idx_c
                    return _store_and_return(parsed, c_lbl)
        except Exception:
            continue

    if not any_vision_bound:
        parsed_tg = _try_builtin_textgen_reasoning(clip, safe_sys, safe_user, vl_img_4d, az, el, dist, seed)
        if parsed_tg is not None:
            return _store_and_return(parsed_tg, "TextGenerate")

        reason = f"{clip_name} is text-only (no vision encoder) — connect vl_clip (Qwen-VL / Qwen3-VL / Qwen3.5)"
        _ANGLE_VL_UNSUPPORTED_CLIP_INFO[cid] = reason
        print(f"[ComfyUI-jvXimage-editor] VL Keypoint Hint skipped: {reason}")
        return "", reason, None

    if len(_ANGLE_VL_REASON_CACHE) >= 64:
        _ANGLE_VL_REASON_CACHE.clear()
    _ANGLE_VL_REASON_CACHE[cache_key] = None
    return "", f"{clip_name} returned unparseable VL reasoning", None


def infer_camera_angle_keypoint_hint_vl(
    clip,
    source_pil: Image.Image,
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
    seed: int = 42,
) -> str:
    cue, _, _ = infer_camera_angle_keypoint_hint_vl_with_status(
        clip=clip,
        source_pil=source_pil,
        azimuth=azimuth,
        elevation=elevation,
        distance=distance,
        seed=seed,
    )
    return cue


def format_vl_reasoning_log(trace: dict, keypoint: str, status: str) -> str:
    """Format compact, transparent VL reasoning block for Executed Prompt display."""
    lines = []
    if isinstance(trace, dict) and (trace.get("object") or trace.get("current") or trace.get("reasoning")):
        lines.append("[VL Reasoning]")
        if trace.get("scene_type"):
            lines.append(f"SCENE: {trace['scene_type']}")
        if trace.get("object"):
            lines.append(f"OBJECT: {trace['object']}")
        if trace.get("current"):
            lines.append(f"CURRENT: {trace['current']}")
        if trace.get("reasoning"):
            lines.append(f"REASONING: {trace['reasoning']}")
        if trace.get("layout"):
            lines.append(f"LAYOUT: {trace['layout']}")
    if keypoint:
        lines.append(f"[VL Keypoint] {keypoint}")
    elif status:
        lines.append(f"[VL Keypoint Skipped] {status}")
    return "\n".join(lines)


def build_ideogram46_fallback_angle_json(
    prompt_text: str,
    vl_trace: dict = None,
) -> str:
    """Safety fallback JSON used ONLY if Ideogram46MagicPrompt fails/truncates."""
    obj = str((vl_trace or {}).get("object") or "").strip()
    kp = str((vl_trace or {}).get("prompt") or "").strip()
    subj_keep = f"the {obj} and surrounding scene from image 1" if obj else "all subjects, objects, materials, and details from image 1"
    view_clause = f" ({kp})" if kp else ""
    payload = {
        "instruction_caption": {
            "high_level_instruction": f"{prompt_text.strip()}{view_clause}",
            "content_change_instructions": [
                {"type": "perspective_shift", "desc": prompt_text.strip()}
            ],
            "content_that_stay_the_same": [
                {"type": "style_reference", "desc": f"The exact appearance, materials, colors, and details of {subj_keep}."}
            ],
            "style_change_instructions": [],
            "style_that_stay_the_same": [
                {"type": "style_reference", "desc": "The natural lighting, color palette, and realistic photographic style from image 1."}
            ],
        }
    }
    return json.dumps(payload, ensure_ascii=False)


def build_minimax_h3_camera_angle_prompt(
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
    primary_tag: str = "<image1>",
    background_hint: str = "",
    global_edit_prompt: str = "",
    keypoint_hint: str = "",
    vl_trace: dict = None,
) -> str:
    """Build a high-stability camera-angle prompt tailored specifically to MiniMax-H3-Image
    (6-step PDD, CFG=1.0, no built-in MagicPrompt).
    Uses official `<image1>` -> `<Subject 1>` / `<Subject 2>` + `is fully preserved.` entity
    grounding, pairs the camera orbit with the VL spatial `LAYOUT` anchor (or deterministic
    anti-mirroring 3D perspective cue when VL is off), and avoids 2D-composition freeze phrases."""
    az = float(azimuth or 0.0)
    el = float(elevation or 0.0)
    dist = max(0.35, min(2.50, float(distance if distance is not None else 1.0)))
    abs_az = abs(az)
    side = "left" if az < 0 else "right"
    opp_side = "right" if az < 0 else "left"
    az_i = int(round(abs_az))
    el_i = int(round(el))

    scene_type = str((vl_trace or {}).get("scene_type") or "object").strip().lower()
    if scene_type not in ("object", "street", "building", "crowd"):
        scene_type = "object"
    is_outdoor_wide = scene_type in ("street", "building", "crowd")

    obj_name = str((vl_trace or {}).get("object") or "").strip()
    layout_cue = str((vl_trace or {}).get("layout") or "").strip()
    kp = str(keypoint_hint or "").strip().rstrip(".")
    bg = str(background_hint or "").strip().rstrip(".")
    extra = strip_camera_angle_clauses(global_edit_prompt)

    if scene_type == "street":
        subj_def = (
            f"The {obj_name}, buildings, road, and street environment in {primary_tag} are <Subject 1>."
            if obj_name
            else f"The buildings, storefronts, road, and outdoor street environment in {primary_tag} are <Subject 1>."
        )
    elif scene_type == "crowd":
        subj_def = (
            f"The {obj_name} and surrounding outdoor urban scene in {primary_tag} are <Subject 1>."
            if obj_name
            else f"The crowd of people and surrounding outdoor scene in {primary_tag} are <Subject 1>."
        )
    elif scene_type == "building":
        subj_def = (
            f"The {obj_name} and surrounding outdoor architecture in {primary_tag} are <Subject 1>."
            if obj_name
            else f"The outdoor building and surrounding architecture in {primary_tag} are <Subject 1>."
        )
    else:
        subj_def = (
            f"The {obj_name} and surrounding scene in {primary_tag} are <Subject 1>."
            if obj_name
            else f"The main subject, objects, and environment in {primary_tag} are <Subject 1>."
        )

    use_style_lock = not bool(extra)
    style_def = (
        f" The exact visual style, lighting, and color palette of {primary_tag} are <Subject 2>."
        if use_style_lock
        else ""
    )

    # CRITICAL for MiniMax-H3-Image: NEVER write "rotated N degrees to the left/right" —
    # H3 interprets "rotated [angle]" as 2D camera roll / Dutch tilt (tilting the whole picture sideways)!
    # Describe ONLY the new physical camera location and viewing direction in 3D space.
    horiz_part = ""
    if abs_az >= 3.0:
        if abs_az >= 158.0:
            horiz_part = "positioned on the exact opposite rear side of the scene looking straight back toward where the original camera stood"
        elif abs_az >= 118.0:
            horiz_part = f"moved around to the rear-{side} side of the scene looking diagonally back across toward the {opp_side}"
        elif abs_az >= 60.0:
            horiz_part = f"moved far over to the {side} side of the scene looking perpendicularly straight across toward the {opp_side} side"
        elif abs_az >= 20.0:
            horiz_part = f"repositioned diagonally over to the {side} side looking across toward the {opp_side} side"
        else:
            horiz_part = f"shifted slightly to the {side} side looking toward the center"

    vert_part = ""
    if el >= 72.0:
        vert_part = "from a steep top-down bird's-eye overhead vantage looking straight down"
    elif el >= 38.0:
        vert_part = "from a high-angle elevated vantage looking downward"
    elif el >= 10.0:
        vert_part = "from a slightly elevated vantage looking downward"
    elif el <= -35.0:
        vert_part = "from a steep worm's-eye ground-level vantage looking sharply upward"
    elif el <= -10.0:
        vert_part = "from a low-angle vantage looking upward"

    dist_part = ""
    if dist <= 0.65:
        dist_part = "moved much closer for a tight close-up framing"
    elif dist <= 0.86:
        dist_part = "moved closer for a tighter framing"
    elif dist >= 1.45:
        dist_part = "pulled far back for a wide establishing shot"
    elif dist >= 1.14:
        dist_part = "pulled slightly back for a wider view"

    move_bits = [b for b in (horiz_part, vert_part, dist_part) if b]
    if move_bits:
        move_str = ", ".join(move_bits)
        view_tail = ""
        if kp:
            view_tail = f", capturing a {kp}"
        elif bg and _has_manual_view_cue(bg):
            view_tail = f", capturing a {bg}"
        target_sent = (
            f"The target image is a new photograph of <Subject 1> taken from a different physical camera position "
            f"{move_str}{view_tail}."
        )
    else:
        target_sent = f"The target image keeps <Subject 1> from the same camera position as {primary_tag}."

    spatial_sents = []
    if layout_cue:
        spatial_sents.append(layout_cue)

    if scene_type == "street":
        if abs_az >= 158.0:
            spatial_sents.append(
                f"Completely discard the original forward street perspective of {primary_tag} and shoot a 180-degree "
                f"reverse counter-shot looking straight back down the opposite direction of the street."
            )
        elif abs_az >= 60.0:
            spatial_sents.append(
                f"Completely abandon the original central down-the-street vanishing point of {primary_tag}: "
                f"stand on the {side} sidewalk looking perpendicularly straight across the road so the original {opp_side}-side buildings "
                f"face flat and straight-on across the full width of the frame, the road and sidewalk run strictly horizontally "
                f"left-to-right across the bottom foreground, the original {side}-side buildings are behind the camera out of frame, "
                f"and the original distant street end is off-screen to the {side}."
            )
        elif abs_az >= 20.0:
            spatial_sents.append(
                f"Break the original centered 1-point street symmetry of {primary_tag}: shift the street vanishing point "
                f"sharply toward the far {side} edge so the road and opposite building facades sweep diagonally across the frame "
                f"in steep oblique 3D perspective without horizontally mirroring {primary_tag}."
            )
    elif scene_type == "crowd":
        if abs_az >= 158.0:
            spatial_sents.append(
                f"Completely reverse the 3D viewpoint around the crowd: show pedestrians from behind (backs of heads, "
                f"shoulders, and coats facing the camera) looking back across the street or plaza in the opposite direction."
            )
        elif abs_az >= 65.0:
            spatial_sents.append(
                f"Abandon the original front-facing crowd layout of {primary_tag}: shoot laterally across the crowd in side profile "
                f"so foreground pedestrians on the {side} pass much closer to the camera while the rest of the crowd, ground, "
                f"and background buildings stretch horizontally across the frame without horizontally mirroring {primary_tag}."
            )
        elif abs_az >= 20.0:
            spatial_sents.append(
                f"Shift the viewpoint diagonally across the crowd and surrounding space: foreground pedestrians on the {side} "
                f"appear larger and closer while the crowd and street/plaza recede diagonally toward the {side} in true 3D depth parallax."
            )
        elif el >= 30.0:
            spatial_sents.append(
                f"Elevate the camera high above the crowd to look downward over the tops of heads, shoulders, and the ground pattern below."
            )
    elif scene_type == "building":
        if abs_az >= 158.0:
            spatial_sents.append(
                f"Completely reverse the 3D viewpoint to show the opposite rear facade of the building and surrounding environment."
            )
        elif abs_az >= 65.0:
            spatial_sents.append(
                f"Completely discard the original facade angle and vanishing points of {primary_tag}: re-render the architecture "
                f"from this perpendicular side position with shifted roofline convergence and the ground/street running horizontally across the lower foreground."
            )
        elif abs_az >= 20.0:
            spatial_sents.append(
                f"Shift the architectural vanishing points strongly toward the {side} side, changing the facade angle and revealing "
                f"the newly visible wall depth and ground plane in true 3D perspective without horizontally mirroring {primary_tag}."
            )
    elif not layout_cue:
        if abs_az >= 158.0:
            spatial_sents.append(
                f"Completely reverse the 3D perspective to look back from behind <Subject 1>, "
                f"naturally revealing the opposite side of the scene without horizontally mirroring {primary_tag}."
            )
        elif 60.0 <= abs_az <= 115.0:
            spatial_sents.append(
                f"Position the camera on the {side} side looking across toward the {opp_side}, so a subject originally facing "
                f"the camera in {primary_tag} appears in crisp side profile looking toward the {opp_side} without horizontally mirroring {primary_tag}."
            )
        elif abs_az >= 20.0:
            spatial_sents.append(
                f"Shift the 3D perspective and vanishing points to match the new camera position on the {side} side "
                f"looking across toward the {opp_side}, keeping elements originally on the {side} side of {primary_tag} "
                f"closer on the {side} and elements on the {opp_side} side on the {opp_side} without horizontally mirroring {primary_tag}."
            )

    if abs_az >= 3.0:
        if is_outdoor_wide:
            spatial_sents.append(
                "Keep the camera strictly upright with zero camera roll or Dutch tilt: "
                "all vertical walls, building edges, poles, and trees remain strictly vertical and the horizon stays flat and horizontal."
            )
        else:
            spatial_sents.append(
                "Keep the camera strictly upright and level with zero camera roll or Dutch tilt."
            )

    if bg and not _has_manual_view_cue(bg):
        spatial_sents.append(f"Surrounding environment: {bg}.")

    if is_outdoor_wide:
        preserve_sent = (
            f"<Subject 1> is partially preserved; its exact architectural materials, building designs, signage, "
            f"crowd clothing, trees, textures, and colors remain consistent with {primary_tag}, while the 3D camera "
            f"viewpoint, vanishing points, ground/road direction, and spatial arrangement change completely to match the new angle."
        )
    else:
        preserve_sent = (
            f"<Subject 1> is fully preserved in exact identity, objects, materials, textures, and colors, "
            f"re-rendered naturally in true 3D perspective from this new camera viewpoint "
            f"(abandoning the original 2D camera framing of {primary_tag})."
        )
    if use_style_lock:
        preserve_sent += " <Subject 2> is fully preserved."
    if extra:
        preserve_sent += f" {extra}"

    parts = [subj_def + style_def, target_sent] + spatial_sents + [preserve_sent]
    return " ".join(p.strip() for p in parts if p and p.strip()).strip()


def build_direct_camera_angle_prompt(
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
    primary_tag: str = "<image1>",
    background_hint: str = "",
    global_edit_prompt: str = "",
    keypoint_hint: str = "",
    vl_trace: dict = None,
    include_layout: bool = False,
) -> str:
    """Build a concise, natural 3D camera viewpoint prompt matching the 3D viewer and UI presets
    (native full 360 deg on MiniMax-H3 & Ideogram 4.6 dev, and vertical pitch / zoom on Qwen 2.1 & FLUX 3).
    Convention (matches 3D viewer `cam_pos = (+sin(az), 0, +cos(az))`, L/R presets, and Qwen 2511 LoRA):
      - Negative Azimuth (L 45° / L 90°, az < 0): Camera orbits to the LEFT  -> 'to the left'.
      - Positive Azimuth (R 45° / R 90°, az > 0): Camera orbits to the RIGHT -> 'to the right'."""
    az = float(azimuth or 0.0)
    el = float(elevation or 0.0)
    dist = max(0.35, min(2.50, float(distance if distance is not None else 1.0)))
    abs_az = abs(az)
    side = "left" if az < 0 else "right"
    az_i = int(round(abs_az))
    el_i = int(round(el))

    # 1) Horizontal rotation clause (natural phrasing identical to effective Global Prompt)
    horiz_clause = ""
    if abs_az >= 3.0:
        if abs_az >= 158.0:
            horiz_clause = "Rotate the camera horizontally 180 degrees around the scene to show the reverse rear view from the opposite side"
        elif abs_az >= 118.0:
            horiz_clause = f"Rotate the camera horizontally {az_i} degrees to the {side} around the scene to show the rear three-quarter view"
        else:
            horiz_clause = f"Rotate the camera horizontally {az_i} degrees to the {side} around the scene"

    # 2) Vertical pitch phrase
    def _deg_article(deg_abs: int) -> str:
        s = str(int(deg_abs))
        return "an" if (s.startswith("8") or deg_abs in (11, 18)) else "a"

    vert_phrase = ""
    if el >= 72.0:
        vert_phrase = f"{_deg_article(el_i)} {el_i}-degree top-down bird's-eye overhead shot"
    elif el >= 38.0:
        vert_phrase = f"{_deg_article(el_i)} {el_i}-degree high-angle shot looking down"
    elif el >= 10.0:
        vert_phrase = f"an elevated {el_i}-degree downward shot"
    elif el <= -35.0:
        vert_phrase = f"{_deg_article(abs(el_i))} {abs(el_i)}-degree worm's-eye low-angle shot looking up"
    elif el <= -10.0:
        vert_phrase = f"{_deg_article(abs(el_i))} {abs(el_i)}-degree low-angle shot looking up"

    # Combine horizontal + vertical cleanly (1 short sentence, optionally anchored by VL keypoint cue)
    kp = str(keypoint_hint or "").strip().rstrip(".")
    kp_is_participle = bool(kp) and (kp.split(" ", 1)[0].lower() in _ANGLE_VL_PARTICIPLE_STARTS)

    sentences = []
    base_move = ""
    if horiz_clause and vert_phrase:
        base_move = f"{horiz_clause} and tilt to {vert_phrase}, keeping the horizon level"
    elif horiz_clause:
        base_move = f"{horiz_clause}, keeping the horizon level"
    elif vert_phrase:
        base_move = f"Change the camera angle to {vert_phrase}"

    if base_move:
        if kp and kp_is_participle:
            sentences.append(f"{base_move}, {kp}.")
        else:
            sentences.append(f"{base_move}.")
            if kp:
                sentences.append(f"{kp[0].upper() + kp[1:]}.")

    # 3) Distance / framing (only when meaningfully changed)
    if dist <= 0.65:
        sentences.append("Move the camera much closer for a tight close-up shot.")
    elif dist <= 0.86:
        sentences.append("Move the camera closer for a tighter shot.")
    elif dist >= 1.45:
        sentences.append("Pull the camera far back for a wide establishing shot.")
    elif dist >= 1.14:
        sentences.append("Pull the camera slightly back for a wider view.")

    if (not base_move) and kp and sentences:
        if kp_is_participle:
            sentences[0] = f"{sentences[0].rstrip('.')}, {kp}."
        else:
            sentences.append(f"{kp[0].upper() + kp[1:]}.")
    if not sentences:
        sentences.append("Keep the camera angle unchanged.")

    if include_layout and isinstance(vl_trace, dict):
        lay_s = str(vl_trace.get("layout") or "").strip()
        if lay_s:
            sentences.append(lay_s)

    # For wide outdoor scenes (street / crowd / building) at strong horizontal turns, add one
    # concise geometric anchor so MagicPrompt breaks the original 1-point corridor / crowd freeze
    # (indoor `object` scenes stay 100% untouched!).
    bg = str(background_hint or "").strip().rstrip(".")
    st_dir = str((vl_trace or {}).get("scene_type") or "object").strip().lower()
    opp_side = "right" if az < 0 else "left"
    if (not _has_manual_view_cue(bg)) and st_dir in ("street", "crowd", "building"):
        if st_dir == "street" and 60.0 <= abs_az <= 115.0:
            sentences.append(
                f"The road and sidewalk run horizontally across the bottom foreground, with the original {opp_side}-side buildings "
                f"facing flat and straight-on across the frame and the original {side}-side buildings behind the camera out of frame."
            )
        elif st_dir == "street" and 25.0 <= abs_az < 60.0:
            sentences.append(
                f"The street vanishing point shifts sharply toward the far {side} edge in steep diagonal perspective, "
                f"bringing the original {opp_side}-side buildings prominently across the frame."
            )
        elif st_dir == "crowd" and 60.0 <= abs_az <= 115.0:
            sentences.append(
                f"Foreground pedestrians pass close on the {side} in side profile while the crowd and ground stretch horizontally across the frame."
            )
        elif st_dir == "crowd" and abs_az >= 158.0:
            sentences.append("Pedestrians are seen from behind looking down the opposite direction.")
        elif st_dir == "building" and 60.0 <= abs_az <= 115.0:
            sentences.append("The ground line runs horizontally across the foreground with shifted architectural perspective.")

    if bg:
        sentences.append(f"Background: {bg}.")
    extra = strip_camera_angle_clauses(global_edit_prompt)
    if extra:
        sentences.append(extra)
    return " ".join(sentences).strip()


def build_pan_outpaint_step_canvas(
    rgb_u8: np.ndarray,
    gray_frac_x: float,
    direction_right: bool,
    gray_frac_y: float = 0.0,
    direction_down: bool = True,
    pass_zoom: float = 0.922,
    border_fill: str = "neutral_gray",
):
    """Build a single pan-outpaint canvas where the leading horizontal edge has an exact
    `gray_frac_x` (up to 50.0% of width) solid #808080 gray margin (or blur_extend fallback),
    with zero unwanted gap on the trailing edge."""
    h, w = rgb_u8.shape[:2]
    pz = float(np.clip(pass_zoom, 0.55, 1.15))
    gfx = float(np.clip(gray_frac_x, 0.0, 0.65))
    gfy = float(np.clip(gray_frac_y, 0.0, 0.45))

    scaled_w = pz * float(w)
    scaled_h = pz * float(h)

    if gfx > 1e-4:
        if direction_right:
            x1 = (1.0 - gfx) * float(w)
            x0 = x1 - scaled_w
            if x0 > 0.0:
                cx = 0.5 * float(w) - 0.5 * gfx * float(w)
                x0 = cx - 0.5 * scaled_w
                x1 = cx + 0.5 * scaled_w
        else:
            x0 = gfx * float(w)
            x1 = x0 + scaled_w
            if x1 < float(w):
                cx = 0.5 * float(w) + 0.5 * gfx * float(w)
                x0 = cx - 0.5 * scaled_w
                x1 = cx + 0.5 * scaled_w
    else:
        x0 = 0.5 * (float(w) - scaled_w)
        x1 = x0 + scaled_w

    if gfy > 1e-4:
        if direction_down:
            y0 = max(gfy * float(h), 0.5 * (float(h) - scaled_h))
            y1 = y0 + scaled_h
        else:
            y1 = min((1.0 - gfy) * float(h), 0.5 * (float(h) + scaled_h))
            y0 = y1 - scaled_h
    else:
        y0 = 0.5 * (float(h) - scaled_h)
        y1 = y0 + scaled_h

    src_corners = np.array(
        [[0.0, 0.0], [float(w - 1), 0.0], [float(w - 1), float(h - 1)], [0.0, float(h - 1)]],
        dtype=np.float32,
    )
    dst_corners = np.array(
        [[x0, y0], [x1 - 1.0, y0], [x1 - 1.0, y1 - 1.0], [x0, y1 - 1.0]],
        dtype=np.float32,
    )
    H_mat = cv2.getPerspectiveTransform(src_corners, dst_corners)

    valid_src = np.full((h, w), 255, dtype=np.uint8)
    valid_warp = cv2.warpPerspective(
        valid_src, H_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    valid_bin = (valid_warp > 240).astype(np.uint8)
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    valid_clean = cv2.erode(valid_bin, k_er, iterations=1).astype(np.float32)

    if border_fill == "blur_extend":
        warped_rep = cv2.warpPerspective(
            rgb_u8, H_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        blur_bg = cv2.GaussianBlur(warped_rep, (0, 0), max(12.0, min(w, h) * 0.03))
        warped_sharp = cv2.warpPerspective(
            rgb_u8, H_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128)
        )
        a3 = valid_clean[:, :, None]
        out_canvas = np.clip(
            warped_sharp.astype(np.float32) * a3 + blur_bg.astype(np.float32) * (1.0 - a3), 0, 255
        ).astype(np.uint8)
    else:
        fill_val = (128, 128, 128)
        warped_sharp = cv2.warpPerspective(
            rgb_u8, H_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=fill_val
        )
        bg = np.full((h, w, 3), fill_val, dtype=np.float32)
        a3 = valid_clean[:, :, None]
        out_canvas = np.clip(
            warped_sharp.astype(np.float32) * a3 + bg * (1.0 - a3), 0, 255
        ).astype(np.uint8)

    outpaint_mask = np.clip(1.0 - valid_clean, 0.0, 1.0).astype(np.float32)
    return out_canvas, outpaint_mask, valid_clean


def build_pan_outpaint_prompt(
    backend_id: str,
    outpaint_lora_mode: bool,
    step_internal_az: float,
    step_el: float,
    primary_tag: str = "<image1>",
    background_hint: str = "",
) -> str:
    bg = str(background_hint or "").strip().rstrip(".")
    bk = str(backend_id or "").strip().lower()

    if outpaint_lora_mode:
        dir_bits = []
        if step_internal_az >= 5.0:
            dir_bits.append(f"camera panning {abs(step_internal_az):.0f} degrees to the right to reveal more of the right side")
        elif step_internal_az <= -5.0:
            dir_bits.append(f"camera panning {abs(step_internal_az):.0f} degrees to the left to reveal more of the left side")
        if step_el >= 5.0:
            dir_bits.append(f"tilted downward by {abs(step_el):.0f} degrees")
        elif step_el <= -5.0:
            dir_bits.append(f"tilted upward by {abs(step_el):.0f} degrees")
        dir_str = ", ".join(dir_bits) if dir_bits else "widened framing"

        auto_desc = (
            f"A natural photorealistic full-frame continuation ({dir_str}) extending only the surrounding walls, "
            f"floor, ceiling, architecture, and ambient lighting cleanly with straight vertical lines and matching vanishing points, "
            f"without duplicating any foreground object."
        )
        scene_line = f"{bg}. {auto_desc}" if bg else auto_desc
        return f"{OUTPAINT_LORA_TRIGGER} Scene: {scene_line}"

    img1 = "image 1" if bk == "flux3_klein" else primary_tag
    dir_parts = []
    if step_internal_az >= 5.0:
        dir_parts.append(f"camera shifted {abs(step_internal_az):.0f} degrees to the right")
    elif step_internal_az <= -5.0:
        dir_parts.append(f"camera shifted {abs(step_internal_az):.0f} degrees to the left")
    if step_el >= 5.0:
        dir_parts.append(f"tilted downward by {abs(step_el):.0f} degrees")
    elif step_el <= -5.0:
        dir_parts.append(f"tilted upward by {abs(step_el):.0f} degrees")
    view_phrase = ", ".join(dir_parts) if dir_parts else "widened framing"
    bg_clause = f" Surrounding environment: {bg}." if bg else ""

    if bk == "flux3_klein":
        return (
            f"Create a single complete, full-frame borderless photograph seamlessly outpainting {img1} into all blurred outer border areas "
            f"({view_phrase}).{bg_clause} Extend the surrounding walls, floor, ceiling, architecture, and natural lighting "
            f"cleanly across every edge with straight vertical lines, zero seams, zero blur margins, and no duplicated objects."
        )
    return (
        f"Outpaint and seamlessly extend {img1} into all blurred outer border areas ({view_phrase}) to create one complete, "
        f"full-frame borderless photograph.{bg_clause} Continue the surrounding walls, floor, ceiling, architecture, and lighting "
        f"naturally across every edge with zero seams, borders, or duplicated objects."
    )


def execute_backend_camera_angle_shot(
    backend,
    source_pil: Image.Image,
    target_w: int,
    target_h: int,
    ui_azimuth: float,
    ui_elevation: float,
    distance: float,
    negative_prompt: str,
    seed: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    preview_mode: str = "auto",
    background_hint: str = "",
    global_edit_prompt: str = "",
    gray_margin_pct: float = OUTPAINT_DEFAULT_GRAY_PCT,
    use_vl_keypoint_hint: bool = True,
    vl_clip=None,
    unique_id=None,
    shot_idx: int = 0,
    total_shots: int = 1,
):
    """Execute one 3D Camera Angle shot using the verified strategy per backend:
    - MiniMax-H3-Image: unrestricted 360 deg (-180..+180 Az, -60..+90 El) single-pass direct camera prompt.
    - Qwen-Image-2.1 & FLUX 3 Image Klein:
        * Pure vertical / zoom (|Az| < 2 deg): unrestricted vertical (-60..+90 El) direct camera prompt on base model.
        * Horizontal (|Az| >= 2 deg, UI capped ±45 deg, 2x scaling 90°=100% width): configurable gray-margin-per-pass `pan_outpaint` relay
          (default 25% = 1 pass up to ±22.5 deg / 2 passes × 25% at ±45 deg; max 50% = 1 pass × 50% at ±45 deg, 32px-aligned, Outpaint LoRA auto-applied),
          plus an automatic post-pan vertical pitch pass when |El| >= 22 deg."""
    caps = backend.capabilities
    bk = caps.backend_id
    az, el, dist = clamp_angle_for_backend(ui_azimuth, ui_elevation, distance, bk)
    shot_prefix = f"Shot {shot_idx + 1}/{total_shots} " if total_shots > 1 else ""
    primary_tag = backend.format_ref_tag(1)

    extra_neg = "gray border, white border, black border, seam, frame, letterbox, duplicated objects, collage, watermark"
    eff_neg = (
        (f"{negative_prompt}, {extra_neg}" if str(negative_prompt or "").strip() else extra_neg)
        if (caps.supports_negative and abs(float(cfg) - 1.0) > 1e-4)
        else ""
    )

    def _maybe_get_vl_keypoint(img_pil, target_az, target_el, target_dist, lbl_str):
        if not use_vl_keypoint_hint:
            return "", "", None
        if _has_manual_view_cue(background_hint):
            return "", "manual hint provided", None
        if hasattr(backend, "get_vl_clip"):
            clip_obj = backend.get_vl_clip(override_clip=vl_clip)
        else:
            clip_obj = vl_clip if vl_clip is not None else getattr(backend, "clip", None)
        if clip_obj is None:
            return "", "No CLIP connected", None
        emit_editor_status(
            unique_id,
            f"[{caps.display_name}] {shot_prefix}VL Keypoint ({lbl_str})",
            shot_idx,
            max(1, total_shots),
            "analyzing",
        )
        try:
            return infer_camera_angle_keypoint_hint_vl_with_status(
                clip=clip_obj,
                source_pil=img_pil,
                azimuth=target_az,
                elevation=target_el,
                distance=target_dist,
                seed=int(seed),
            )
        except Exception as e_vl:
            print(f"[ComfyUI-jvXimage-editor] VL Keypoint Hint fallback: {e_vl}")
            return "", f"error: {e_vl}", None

    if bk == "qwen_edit_2511":
        lbl = format_angle_shot_label(az, el, dist)
        vl_kp, vl_kp_status, vl_trace = _maybe_get_vl_keypoint(source_pil, az, el, dist, lbl)
        angle_model, ma_lora_active, ma_lora_label = backend.get_multi_angle_model_and_state()
        emit_editor_status(
            unique_id,
            f"[{caps.display_name}] {shot_prefix}Angle ({lbl})",
            shot_idx,
            max(1, total_shots),
            "sampling",
        )
        if ma_lora_active:
            prompt = build_qwen2511_multi_angle_prompt(
                azimuth=az,
                elevation=el,
                distance=dist,
                background_hint=background_hint,
                global_edit_prompt=global_edit_prompt,
                keypoint_hint=vl_kp,
            )
        else:
            prompt = build_direct_camera_angle_prompt(
                azimuth=az,
                elevation=el,
                distance=dist,
                primary_tag=primary_tag,
                background_hint=background_hint,
                global_edit_prompt=global_edit_prompt,
                keypoint_hint=vl_kp,
                vl_trace=vl_trace,
                include_layout=True,
            )
        src_resized = source_pil.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
        src_t = pil_to_tensor(src_resized)
        enc_res = max(target_w, target_h)
        if hasattr(backend, "_magic_prompt_seed"):
            backend._magic_prompt_seed = int(seed) & 0x7FFFFFFF
        pos, neg, lat = backend.encode(
            prompt=prompt,
            negative_prompt=eff_neg,
            target_w=target_w,
            target_h=target_h,
            enc_resolution=enc_res,
            image_list=[src_t],
        )
        dec_t, out_pil, out_w, out_h = backend.sample_and_decode(
            positive=pos,
            negative=neg,
            latent=lat,
            target_w=target_w,
            target_h=target_h,
            enc_resolution=enc_res,
            seed=int(seed),
            steps=int(steps),
            cfg=float(cfg),
            sampler_name=sampler_name,
            scheduler=scheduler,
            denoise=1.0,
            force_zero_latent=True,
            preview_mode=preview_mode,
            model_override=angle_model if ma_lora_active else None,
        )
        if (out_w, out_h) != (target_w, target_h):
            out_pil = out_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
            dec_t = pil_to_tensor(out_pil)
        _vl_log_q = format_vl_reasoning_log(vl_trace, vl_kp, vl_kp_status)
        kp_hdr = f"\n{_vl_log_q}" if _vl_log_q else ""
        return dec_t, out_pil, f"[{caps.display_name} Multi-Angle • {lbl} • LoRA={ma_lora_label}]{kp_hdr}\n{prompt}"

    if bk in ("minimax_h3", "ideogram_46") or abs(az) < 2.0:
        lbl = format_angle_shot_label(az, el, dist)
        vl_kp, vl_kp_status, vl_trace = _maybe_get_vl_keypoint(source_pil, az, el, dist, lbl)
        emit_editor_status(
            unique_id,
            f"[{caps.display_name}] {shot_prefix}Angle ({lbl})",
            shot_idx,
            max(1, total_shots),
            "sampling",
        )
        if bk == "minimax_h3":
            prompt = build_minimax_h3_camera_angle_prompt(
                azimuth=az,
                elevation=el,
                distance=dist,
                primary_tag=primary_tag,
                background_hint=background_hint,
                global_edit_prompt=global_edit_prompt,
                keypoint_hint=vl_kp,
                vl_trace=vl_trace,
            )
        else:
            prompt = build_direct_camera_angle_prompt(
                azimuth=az,
                elevation=el,
                distance=dist,
                primary_tag=primary_tag,
                background_hint=background_hint,
                global_edit_prompt=global_edit_prompt,
                keypoint_hint=vl_kp,
                vl_trace=vl_trace,
                include_layout=(bk != "ideogram_46"),
            )
        src_resized = source_pil.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
        src_t = pil_to_tensor(src_resized)
        enc_res = max(target_w, target_h)
        prev_mp_seed = getattr(backend, "_magic_prompt_seed", 0)
        prev_mp_temp = getattr(backend, "_magic_prompt_temp", None)
        prev_mp_topk = getattr(backend, "_magic_prompt_top_k", None)
        prev_mp_topp = getattr(backend, "_magic_prompt_top_p", None)
        prev_mp_val = getattr(backend, "_magic_prompt_validate_json", False)
        prev_mp_fb = getattr(backend, "_magic_prompt_fallback_prompt", "")
        if hasattr(backend, "_magic_prompt_seed"):
            backend._magic_prompt_seed = int(seed) & 0x7FFFFFFF
        if bk == "ideogram_46":
            # Keep Ideogram 4.6 MagicPrompt ON (visually reads image 1 & expands the short target cue
            # into exact perspective_shift JSON while preserving all room/scene objects), with stabilized
            # temp=0.35 + JSON guard/retry + safety fallback JSON.
            if hasattr(backend, "_magic_prompt_temp"):
                backend._magic_prompt_temp = 0.35
            if hasattr(backend, "_magic_prompt_top_k"):
                backend._magic_prompt_top_k = 16
            if hasattr(backend, "_magic_prompt_top_p"):
                backend._magic_prompt_top_p = 0.75
            if hasattr(backend, "_magic_prompt_validate_json"):
                backend._magic_prompt_validate_json = True
            if hasattr(backend, "_magic_prompt_fallback_prompt"):
                backend._magic_prompt_fallback_prompt = build_ideogram46_fallback_angle_json(
                    prompt, vl_trace=vl_trace
                )
        try:
            pos, neg, lat = backend.encode(
                prompt=prompt,
                negative_prompt=eff_neg,
                target_w=target_w,
                target_h=target_h,
                enc_resolution=enc_res,
                image_list=[src_t],
            )
        finally:
            if hasattr(backend, "_magic_prompt_seed"):
                backend._magic_prompt_seed = prev_mp_seed
            if bk == "ideogram_46":
                if hasattr(backend, "_magic_prompt_temp"):
                    backend._magic_prompt_temp = prev_mp_temp
                if hasattr(backend, "_magic_prompt_top_k"):
                    backend._magic_prompt_top_k = prev_mp_topk
                if hasattr(backend, "_magic_prompt_top_p"):
                    backend._magic_prompt_top_p = prev_mp_topp
                if hasattr(backend, "_magic_prompt_validate_json"):
                    backend._magic_prompt_validate_json = prev_mp_val
                if hasattr(backend, "_magic_prompt_fallback_prompt"):
                    backend._magic_prompt_fallback_prompt = prev_mp_fb
        prev_skip_sb = getattr(backend, "_skip_snapback", False)
        if hasattr(backend, "_skip_snapback"):
            backend._skip_snapback = True
        try:
            dec_t, out_pil, out_w, out_h = backend.sample_and_decode(
                positive=pos,
                negative=neg,
                latent=lat,
                target_w=target_w,
                target_h=target_h,
                enc_resolution=enc_res,
                seed=int(seed),
                steps=int(steps),
                cfg=float(cfg),
                sampler_name=sampler_name,
                scheduler=scheduler,
                denoise=1.0,
                force_zero_latent=True,
                preview_mode=preview_mode,
            )
        finally:
            if hasattr(backend, "_skip_snapback"):
                backend._skip_snapback = prev_skip_sb
        if (out_w, out_h) != (target_w, target_h):
            out_pil = out_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
            dec_t = pil_to_tensor(out_pil)
        exp_p = getattr(backend, "last_expanded_prompt", "") or ""
        _vl_log_d = format_vl_reasoning_log(vl_trace, vl_kp, vl_kp_status)
        kp_line = f"{_vl_log_d}\n" if _vl_log_d else ""
        mode_tag = "Direct Angle"
        logged_p = f"{kp_line}{prompt}\n\n[MagicPrompt JSON]\n{exp_p}" if exp_p else f"{kp_line}{prompt}"
        return dec_t, out_pil, f"[{caps.display_name} {mode_tag} • {lbl}]\n{logged_p}"

    outpaint_model, lora_active, lora_label = backend.get_outpaint_model_and_state()
    border_fill = "neutral_gray" if lora_active else "blur_extend"

    work_w = snap_dim(target_w, 32, 64, MAX_CANVAS_DIM)
    work_h = snap_dim(target_h, 32, 64, MAX_CANVAS_DIM)
    base_work_pil = (
        source_pil.convert("RGB")
        if source_pil.mode == "RGB" and source_pil.size == (work_w, work_h)
        else source_pil.convert("RGB").resize((work_w, work_h), Image.Resampling.LANCZOS)
    )
    cur_rgb = np.asarray(base_work_pil, dtype=np.uint8).copy()

    n_passes, gray_frac_x, max_gray_frac, eff_margin_pct = compute_outpaint_relay_plan(az, gray_margin_pct)
    step_ui_az = az / float(n_passes)

    need_post_pitch = abs(el) >= 22.0
    pan_el_total = 0.0 if need_post_pitch else el
    step_pan_el = pan_el_total / float(n_passes)
    gray_frac_y = 0.24 * (abs(step_pan_el) / 22.0) if abs(step_pan_el) >= 2.0 else 0.0

    full_step_az = OUTPAINT_FULL_PAN_AZ_DEG * max_gray_frac
    raw_base_zoom = float(np.clip(0.85 / dist, 0.65, 1.05))
    if dist <= 1.05:
        eff_total_zoom = 1.0 - (1.0 - raw_base_zoom) * min(1.0, abs(az) / max(1.0, full_step_az))
    else:
        eff_total_zoom = raw_base_zoom
    pass_zoom = eff_total_zoom ** (1.0 / float(n_passes))

    total_sub_stages = n_passes + (1 if need_post_pitch else 0)
    disp_margin_pct = 33 if (eff_margin_pct == 33 and abs(gray_frac_x - (1.0 / 3.0)) < 0.006) else int(round(gray_frac_x * 100.0))
    log_lines = [
        f"[{caps.display_name} Pan-Outpaint Relay • UI Az {az:+.0f}°, El {el:+.0f}° • "
        f"{n_passes} pass(es) × {disp_margin_pct}% gray margin (limit {eff_margin_pct}%) • LoRA={lora_label}]"
    ]

    out_pil = Image.fromarray(cur_rgb, mode="RGB")
    for p_idx in range(n_passes):
        emit_editor_status(
            unique_id,
            f"[{caps.display_name}] {shot_prefix}Outpaint Pass {p_idx + 1}/{total_sub_stages} ({disp_margin_pct}% margin)",
            p_idx,
            total_sub_stages,
            "sampling",
        )
        warped_rgb, _mask_np, _valid_clean = build_pan_outpaint_step_canvas(
            rgb_u8=cur_rgb,
            gray_frac_x=gray_frac_x,
            direction_right=(step_ui_az >= 0.0),
            gray_frac_y=gray_frac_y,
            direction_down=(step_pan_el >= 0.0),
            pass_zoom=pass_zoom,
            border_fill=border_fill,
        )
        warped_t = pil_to_tensor(Image.fromarray(warped_rgb, mode="RGB"))

        step_internal_az = math.copysign(min(45.0, abs(step_ui_az)), step_ui_az)
        pass_prompt = build_pan_outpaint_prompt(
            backend_id=bk,
            outpaint_lora_mode=lora_active,
            step_internal_az=step_internal_az,
            step_el=step_pan_el,
            primary_tag=primary_tag,
            background_hint=background_hint,
        )
        if global_edit_prompt and (p_idx == n_passes - 1) and (not need_post_pitch):
            pass_prompt = f"{pass_prompt} {global_edit_prompt.strip()}"

        enc_res = 0 if (bk == "qwen21" and lora_active) else max(work_w, work_h)
        try:
            pos, neg, lat = backend.encode(
                prompt=pass_prompt,
                negative_prompt=eff_neg,
                target_w=work_w,
                target_h=work_h,
                enc_resolution=enc_res,
                image_list=[warped_t],
            )
        except Exception:
            if enc_res == 0:
                enc_res = max(work_w, work_h)
                pos, neg, lat = backend.encode(
                    prompt=pass_prompt,
                    negative_prompt=eff_neg,
                    target_w=work_w,
                    target_h=work_h,
                    enc_resolution=enc_res,
                    image_list=[warped_t],
                )
            else:
                raise

        pass_seed = (int(seed) + p_idx) & 0xFFFFFFFFFFFFFFFF
        _dec_t, pass_pil, _ow, _oh = backend.sample_and_decode(
            positive=pos,
            negative=neg,
            latent=lat,
            target_w=work_w,
            target_h=work_h,
            enc_resolution=max(work_w, work_h),
            seed=pass_seed,
            steps=int(steps),
            cfg=float(cfg),
            sampler_name=sampler_name,
            scheduler=scheduler,
            denoise=1.0,
            force_zero_latent=False,
            preview_mode=preview_mode,
            model_override=outpaint_model,
        )
        out_pil = pass_pil.convert("RGB")
        if out_pil.size != (work_w, work_h):
            out_pil = out_pil.resize((work_w, work_h), Image.Resampling.LANCZOS)
        cur_rgb = np.asarray(out_pil, dtype=np.uint8)
        log_lines.append(f"[Pass {p_idx + 1}/{n_passes}] {pass_prompt}")

    if need_post_pitch:
        emit_editor_status(
            unique_id,
            f"[{caps.display_name}] {shot_prefix}Vertical Pitch ({el:+.0f}°)",
            n_passes,
            total_sub_stages,
            "sampling",
        )
        vl_kp_pitch, vl_st_pitch, vl_tr_pitch = _maybe_get_vl_keypoint(out_pil, 0.0, el, 1.0, f"El {el:+.0f}°")
        pitch_prompt = build_direct_camera_angle_prompt(
            azimuth=0.0,
            elevation=el,
            distance=1.0,
            primary_tag=primary_tag,
            background_hint=background_hint,
            global_edit_prompt=global_edit_prompt,
            keypoint_hint=vl_kp_pitch,
            vl_trace=vl_tr_pitch,
            include_layout=True,
        )
        p_in_t = pil_to_tensor(out_pil)
        p_enc_res = max(work_w, work_h)
        p_pos, p_neg, p_lat = backend.encode(
            prompt=pitch_prompt,
            negative_prompt=eff_neg,
            target_w=work_w,
            target_h=work_h,
            enc_resolution=p_enc_res,
            image_list=[p_in_t],
        )
        _p_dec, p_pil, _pw, _ph = backend.sample_and_decode(
            positive=p_pos,
            negative=p_neg,
            latent=p_lat,
            target_w=work_w,
            target_h=work_h,
            enc_resolution=p_enc_res,
            seed=(int(seed) + n_passes + 17) & 0xFFFFFFFFFFFFFFFF,
            steps=int(steps),
            cfg=float(cfg),
            sampler_name=sampler_name,
            scheduler=scheduler,
            denoise=1.0,
            force_zero_latent=True,
            preview_mode=preview_mode,
            model_override=None,
        )
        out_pil = p_pil.convert("RGB")
        _vl_log_p = format_vl_reasoning_log(vl_tr_pitch, vl_kp_pitch, vl_st_pitch)
        if _vl_log_p:
            log_lines.append(_vl_log_p)
        log_lines.append(f"[Vertical Pitch Pass ({el:+.0f}°)] {pitch_prompt}")

    if out_pil.size != (target_w, target_h):
        out_pil = out_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
    final_t = pil_to_tensor(out_pil)
    return final_t, out_pil, "\n".join(log_lines)
