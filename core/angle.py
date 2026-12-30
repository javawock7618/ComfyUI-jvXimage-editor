import math
import re

import cv2
import numpy as np
from PIL import Image

from .utils import (
    MAX_CANVAS_DIM,
    emit_editor_status,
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


def build_direct_camera_angle_prompt(
    azimuth: float,
    elevation: float,
    distance: float = 1.0,
    primary_tag: str = "<image1>",
    background_hint: str = "",
    global_edit_prompt: str = "",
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
            horiz_clause = "Rotate the camera angle 180 degrees to show the reverse rear view from the opposite side"
        elif abs_az >= 118.0:
            horiz_clause = f"Rotate the camera angle {az_i} degrees to the {side} to show the rear three-quarter view"
        else:
            horiz_clause = f"Rotate the camera angle {az_i} degrees to the {side}"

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

    # Combine horizontal + vertical cleanly (1 short sentence)
    sentences = []
    if horiz_clause and vert_phrase:
        sentences.append(f"{horiz_clause} and tilt to {vert_phrase}.")
    elif horiz_clause:
        sentences.append(f"{horiz_clause}.")
    elif vert_phrase:
        sentences.append(f"Change the camera angle to {vert_phrase}.")

    # 3) Distance / framing (only when meaningfully changed)
    if dist <= 0.65:
        sentences.append("Move the camera much closer for a tight close-up shot.")
    elif dist <= 0.86:
        sentences.append("Move the camera closer for a tighter shot.")
    elif dist >= 1.45:
        sentences.append("Pull the camera far back for a wide establishing shot.")
    elif dist >= 1.14:
        sentences.append("Pull the camera slightly back for a wider view.")

    if not sentences:
        sentences.append("Keep the camera angle unchanged.")

    bg = str(background_hint or "").strip().rstrip(".")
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
        if caps.supports_negative
        else ""
    )

    if bk == "qwen_edit_2511":
        lbl = format_angle_shot_label(az, el, dist)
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
            )
        else:
            prompt = build_direct_camera_angle_prompt(
                azimuth=az,
                elevation=el,
                distance=dist,
                primary_tag=primary_tag,
                background_hint=background_hint,
                global_edit_prompt=global_edit_prompt,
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
        return dec_t, out_pil, f"[{caps.display_name} Multi-Angle • {lbl} • LoRA={ma_lora_label}]\n{prompt}"

    if bk in ("minimax_h3", "ideogram_46") or abs(az) < 2.0:
        lbl = format_angle_shot_label(az, el, dist)
        emit_editor_status(
            unique_id,
            f"[{caps.display_name}] {shot_prefix}Angle ({lbl})",
            shot_idx,
            max(1, total_shots),
            "sampling",
        )
        prompt = build_direct_camera_angle_prompt(
            azimuth=az,
            elevation=el,
            distance=dist,
            primary_tag=primary_tag,
            background_hint=background_hint,
            global_edit_prompt=global_edit_prompt,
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
        logged_p = f"{prompt}\n\n[MagicPrompt JSON]\n{exp_p}" if exp_p else prompt
        return dec_t, out_pil, f"[{caps.display_name} Direct Angle • {lbl}]\n{logged_p}"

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
        pitch_prompt = build_direct_camera_angle_prompt(
            azimuth=0.0,
            elevation=el,
            distance=1.0,
            primary_tag=primary_tag,
            background_hint=background_hint,
            global_edit_prompt=global_edit_prompt,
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
        log_lines.append(f"[Vertical Pitch Pass ({el:+.0f}°)] {pitch_prompt}")

    if out_pil.size != (target_w, target_h):
        out_pil = out_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
    final_t = pil_to_tensor(out_pil)
    return final_t, out_pil, "\n".join(log_lines)
