import os

import cv2
import torch
import numpy as np
from PIL import Image

from .layout import (
    _estimate_crop_ecc_matrix,
    describe_crop_ambient_lighting,
    prepare_isotropic_crop_pil,
    unpad_isotropic_crop_to_u8,
)
from .utils import (
    contains_non_ascii,
    emit_editor_status,
    pil_to_tensor,
    snap_dim,
    translate_to_english,
)

try:
    import folder_paths
except Exception:
    folder_paths = None

_YOLO_MODEL_CACHE = {}
_HAAR_CACHE = {}


def find_yolo_face_model_path() -> str:
    """Locate an Ultralytics YOLO face detector (.pt) in standard ComfyUI model directories."""
    if folder_paths is None or not hasattr(folder_paths, "models_dir"):
        return ""
    models_dir = getattr(folder_paths, "models_dir", "")
    if not models_dir or not os.path.isdir(models_dir):
        return ""

    search_dirs = [
        os.path.join(models_dir, "ultralytics", "bbox"),
        os.path.join(models_dir, "ultralytics", "segm"),
        os.path.join(models_dir, "ultralytics"),
        os.path.join(models_dir, "bbox"),
        os.path.join(models_dir, "facedetection"),
    ]
    candidates = []
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        try:
            for fn in os.listdir(d):
                fl = fn.lower()
                if not fl.endswith(".pt"):
                    continue
                if "face" not in fl:
                    continue
                full = os.path.join(d, fn)
                if not os.path.isfile(full):
                    continue
                # Rank preferred face detectors first
                score = 0
                if "yolov8m" in fl or "yolo11m" in fl:
                    score = 50
                elif "yolov8s" in fl or "yolo11s" in fl:
                    score = 40
                elif "yolov8l" in fl or "yolo11l" in fl:
                    score = 35
                elif "yolov8n" in fl or "yolo11n" in fl:
                    score = 30
                elif "face" in fl:
                    score = 20
                if "bbox" in d.lower():
                    score += 5
                candidates.append((score, fn, full))
        except Exception:
            continue

    if not candidates:
        return ""
    candidates.sort(key=lambda x: (-x[0], x[1]))
    return candidates[0][2]


def get_face_detector_info() -> dict:
    """Report which face detector backend will be used (for UI status badge)."""
    yolo_path = find_yolo_face_model_path()
    yolo_pkg = False
    if yolo_path:
        try:
            import ultralytics  # noqa: F401
            yolo_pkg = True
        except Exception:
            yolo_pkg = False
    if yolo_path and yolo_pkg:
        return {
            "backend": "yolo",
            "model": os.path.basename(yolo_path),
        }
    return {
        "backend": "opencv",
        "model": "OpenCV Haar (Built-in)",
    }


def _nms_boxes(boxes: list, iou_thr: float = 0.35) -> list:
    """Non-Maximum Suppression on [(x1, y1, x2, y2, score), ...]."""
    if len(boxes) <= 1:
        return list(boxes)
    ordered = sorted(boxes, key=lambda b: float(b[4]), reverse=True)
    kept = []
    for cand in ordered:
        ax1, ay1, ax2, ay2, _ = cand
        a_area = max(1.0, float(ax2 - ax1) * float(ay2 - ay1))
        overlap = False
        for k in kept:
            bx1, by1, bx2, by2, _ = k
            iw = max(0.0, float(min(ax2, bx2) - max(ax1, bx1)))
            ih = max(0.0, float(min(ay2, by2) - max(ay1, by1)))
            inter = iw * ih
            if inter <= 0.0:
                continue
            b_area = max(1.0, float(bx2 - bx1) * float(by2 - by1))
            iou = inter / max(1.0, a_area + b_area - inter)
            if iou >= iou_thr or (inter / min(a_area, b_area)) >= 0.65:
                overlap = True
                break
        if not overlap:
            kept.append(cand)
    return kept


def _detect_faces_yolo(rgb_u8: np.ndarray, model_path: str, conf_thr: float = 0.35) -> list:
    from ultralytics import YOLO

    model = _YOLO_MODEL_CACHE.get(model_path)
    if model is None:
        model = YOLO(model_path)
        _YOLO_MODEL_CACHE[model_path] = model

    h, w = rgb_u8.shape[:2]
    det_scale = min(1.0, 1280.0 / float(max(1, max(h, w))))
    if det_scale < 0.999:
        dw = max(32, int(round(w * det_scale)))
        dh = max(32, int(round(h * det_scale)))
        rgb_det = cv2.resize(rgb_u8, (dw, dh), interpolation=cv2.INTER_AREA)
        inv_sx = float(w) / float(dw)
        inv_sy = float(h) / float(dh)
    else:
        rgb_det = rgb_u8
        inv_sx = 1.0
        inv_sy = 1.0
    bgr = cv2.cvtColor(rgb_det, cv2.COLOR_RGB2BGR)
    results = model.predict(bgr, conf=float(conf_thr), verbose=False)
    boxes = []
    for res in results or []:
        b_obj = getattr(res, "boxes", None)
        if b_obj is None:
            continue
        xyxy = b_obj.xyxy.detach().cpu().numpy() if hasattr(b_obj.xyxy, "detach") else np.asarray(b_obj.xyxy)
        confs = b_obj.conf.detach().cpu().numpy() if hasattr(b_obj.conf, "detach") else np.asarray(b_obj.conf)
        for row, cf in zip(xyxy, confs):
            x1 = max(0, min(w - 1, int(round(float(row[0]) * inv_sx))))
            y1 = max(0, min(h - 1, int(round(float(row[1]) * inv_sy))))
            x2 = max(x1 + 1, min(w, int(round(float(row[2]) * inv_sx))))
            y2 = max(y1 + 1, min(h, int(round(float(row[3]) * inv_sy))))
            bw = x2 - x1
            bh = y2 - y1
            if bw < 14 or bh < 14:
                continue
            ar = float(bw) / float(max(1, bh))
            if ar < 0.35 or ar > 2.5:
                continue
            boxes.append((x1, y1, x2, y2, float(cf)))
    return _nms_boxes(boxes, iou_thr=0.35)


def _load_haar(filename: str):
    if filename in _HAAR_CACHE:
        return _HAAR_CACHE[filename]
    base_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
    full = os.path.join(base_dir, filename) if base_dir else ""
    if not full or not os.path.isfile(full):
        _HAAR_CACHE[filename] = None
        return None
    clf = cv2.CascadeClassifier(full)
    if clf.empty():
        _HAAR_CACHE[filename] = None
        return None
    _HAAR_CACHE[filename] = clf
    return clf


def _detect_faces_opencv(rgb_u8: np.ndarray) -> list:
    h, w = rgb_u8.shape[:2]
    det_scale = min(1.0, 1280.0 / float(max(1, max(h, w))))
    if det_scale < 0.999:
        dw = max(32, int(round(w * det_scale)))
        dh = max(32, int(round(h * det_scale)))
        rgb_det = cv2.resize(rgb_u8, (dw, dh), interpolation=cv2.INTER_AREA)
        inv_sx = float(w) / float(dw)
        inv_sy = float(h) / float(dh)
    else:
        dw, dh = w, h
        rgb_det = rgb_u8
        inv_sx = 1.0
        inv_sy = 1.0

    gray = cv2.cvtColor(rgb_det, cv2.COLOR_RGB2GRAY)
    # Mild CLAHE improves detection on dark / fire-lit / high-contrast scenes
    try:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)
    except Exception:
        gray_eq = gray

    min_sz = max(18, int(round(min(dh, dw) * 0.02)))
    raw = []

    def _add_dets(dets, sc_bonus: float):
        for (x, y, bw, bh) in dets if len(dets) else []:
            x1 = max(0, min(w - 1, int(round(float(x) * inv_sx))))
            y1 = max(0, min(h - 1, int(round(float(y) * inv_sy))))
            x2 = max(x1 + 1, min(w, int(round(float(x + bw) * inv_sx))))
            y2 = max(y1 + 1, min(h, int(round(float(y + bh) * inv_sy))))
            raw.append((x1, y1, x2, y2, sc_bonus))

    # 1) alt2 frontal face cascade (high precision, low false positives)
    c_alt2 = _load_haar("haarcascade_frontalface_alt2.xml")
    if c_alt2 is not None:
        for g_in, sc_bonus in ((gray, 0.72), (gray_eq, 0.66)):
            dets = c_alt2.detectMultiScale(
                g_in, scaleFactor=1.10, minNeighbors=5, minSize=(min_sz, min_sz)
            )
            _add_dets(dets, sc_bonus)

    # 2) default frontal face cascade (slightly stricter minNeighbors to avoid non-face false triggers)
    c_def = _load_haar("haarcascade_frontalface_default.xml")
    if c_def is not None:
        dets = c_def.detectMultiScale(
            gray_eq, scaleFactor=1.12, minNeighbors=6, minSize=(min_sz, min_sz)
        )
        _add_dets(dets, 0.58)

    # 3) Profile face fallback (only if frontal cascades found nothing, e.g. 3/4 or side-view portraits)
    if not raw:
        c_prof = _load_haar("haarcascade_profileface.xml")
        if c_prof is not None:
            dets_p = c_prof.detectMultiScale(
                gray_eq, scaleFactor=1.10, minNeighbors=5, minSize=(min_sz, min_sz)
            )
            _add_dets(dets_p, 0.54)
            gray_flip = cv2.flip(gray_eq, 1)
            dets_pf = c_prof.detectMultiScale(
                gray_flip, scaleFactor=1.10, minNeighbors=5, minSize=(min_sz, min_sz)
            )
            for (x, y, bw, bh) in dets_pf if len(dets_pf) else []:
                x_orig = dw - (x + bw)
                x1 = max(0, min(w - 1, int(round(float(x_orig) * inv_sx))))
                y1 = max(0, min(h - 1, int(round(float(y) * inv_sy))))
                x2 = max(x1 + 1, min(w, int(round(float(x_orig + bw) * inv_sx))))
                y2 = max(y1 + 1, min(h, int(round(float(y + bh) * inv_sy))))
                raw.append((x1, y1, x2, y2, 0.54))

    return _nms_boxes(raw, iou_thr=0.35)


def detect_faces_rgb(rgb_u8: np.ndarray, conf_thr: float = 0.35):
    """Hybrid face detector: prefers Ultralytics YOLO face model if available in ComfyUI models/,
    otherwise falls back cleanly to built-in OpenCV Haar cascades.
    Returns (faces_list, detector_label)."""
    if rgb_u8 is None or rgb_u8.size == 0:
        return [], "none"

    yolo_path = find_yolo_face_model_path()
    if yolo_path:
        try:
            faces = _detect_faces_yolo(rgb_u8, yolo_path, conf_thr=conf_thr)
            return faces, f"YOLO:{os.path.basename(yolo_path)}"
        except Exception as e:
            print(f"[ComfyUI-jvXimage-editor] YOLO face detector fallback to OpenCV ({e})")

    faces = _detect_faces_opencv(rgb_u8)
    return faces, "OpenCV-Haar"


def _find_matching_bbox_ref(
    fx1: int,
    fy1: int,
    fx2: int,
    fy2: int,
    img_w: int,
    img_h: int,
    bboxes: list,
    bbox_ref_tensors: dict,
):
    """If the detected face center lies inside (or tightly overlaps) a visible non-remove BBox
    that has an attached reference image, return (ref_tensor, bbox_prompt_str)."""
    if not bboxes or not bbox_ref_tensors:
        return None, ""
    fcx = (fx1 + fx2) * 0.5 / float(max(1, img_w))
    fcy = (fy1 + fy2) * 0.5 / float(max(1, img_h))

    best = None
    best_area = 1e9
    for idx, bb in enumerate(bboxes):
        if not bb.get("visible", True):
            continue
        act = str(bb.get("action") or "edit").strip().lower()
        if act in ("remove", "delete", "del"):
            continue
        bb_key = bb.get("id") or f"idx_{idx}"
        ref_t = bbox_ref_tensors.get(bb_key)
        if ref_t is None:
            continue
        bx1 = float(bb.get("x", 0.0))
        by1 = float(bb.get("y", 0.0))
        bw = float(bb.get("w", 0.0))
        bh = float(bb.get("h", 0.0))
        bx2 = bx1 + bw
        by2 = by1 + bh
        # Small 4% tolerance around BBox edges in case head shifts slightly outside box top
        pad_x = max(0.02, bw * 0.12)
        pad_y = max(0.02, bh * 0.12)
        if (bx1 - pad_x) <= fcx <= (bx2 + pad_x) and (by1 - pad_y) <= fcy <= (by2 + pad_y):
            area = bw * bh
            if area < best_area:
                best_area = area
                best = (ref_t, str(bb.get("prompt") or "").strip())
    return best if best is not None else (None, "")


def _stitch_face_crop_onto_canvas(
    working_rgb_u8: np.ndarray,
    gen_crop_u8: np.ndarray,
    fx1: int,
    fy1: int,
    fx2: int,
    fy2: int,
    cx1: int,
    cy1: int,
    cx2: int,
    cy2: int,
) -> np.ndarray:
    """Align the enhanced face crop via sub-pixel ECC on the outer context, match local skin/ambient
    boundary tone, and blend back using a smooth elliptical mask tightly centered on the face."""
    crop_h, crop_w = cy2 - cy1, cx2 - cx1
    if crop_h <= 2 or crop_w <= 2:
        return working_rgb_u8

    orig_crop = working_rgb_u8[cy1:cy2, cx1:cx2].astype(np.float32)
    gen_crop = gen_crop_u8.astype(np.float32)

    # Local face box coordinates inside crop
    lfx1 = max(0, min(crop_w - 1, fx1 - cx1))
    lfy1 = max(0, min(crop_h - 1, fy1 - cy1))
    lfx2 = max(lfx1 + 2, min(crop_w, fx2 - cx1))
    lfy2 = max(lfy1 + 2, min(crop_h, fy2 - cy1))
    fcx = (lfx1 + lfx2) * 0.5
    fcy = (lfy1 + lfy2) * 0.5
    frx = max(6.0, (lfx2 - lfx1) * 0.64)
    fry = max(6.0, (lfy2 - lfy1) * 0.72)

    # Build elliptical face mask
    yy, xx = np.mgrid[0:crop_h, 0:crop_w].astype(np.float32)
    dist = np.sqrt(((xx - fcx) / frx) ** 2 + ((yy - fcy) / fry) ** 2)

    # 1) Sub-pixel ECC registration on the outer context (hair/neck/background outside face ellipse)
    unmasked_bin = dist > 1.25
    w_ecc, mae_b, mae_a, desc = _estimate_crop_ecc_matrix(orig_crop, gen_crop, unmasked_bin)
    if w_ecc is not None:
        print(f"[ComfyUI-jvXimage-editor] Face Detailer ECC aligned ({desc}): MAE {mae_b:.2f} -> {mae_a:.2f}")
        gen_crop = np.clip(
            cv2.warpAffine(
                gen_crop,
                w_ecc,
                (crop_w, crop_h),
                flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            ),
            0.0,
            255.0,
        ).astype(np.float32)

    # 2) Subtle boundary tone matching on the immediate ring around the face ellipse
    ring = (dist >= 1.08) & (dist <= 1.55)
    if int(ring.sum()) >= 32:
        diff_med = np.median(orig_crop[ring] - gen_crop[ring], axis=0)
        shift = np.clip(diff_med, -12.0, 12.0).reshape(1, 1, 3)
        gen_crop = np.clip(gen_crop + shift, 0.0, 255.0)

    # 3) Smooth elliptical feather mask (1.0 across inner 78% of face, cosine falloff to 0.0 at 1.28x)
    alpha = np.clip((1.28 - dist) / (1.28 - 0.78), 0.0, 1.0)
    alpha = 0.5 - 0.5 * np.cos(np.pi * alpha)
    blur_sig = max(1.5, min(6.0, min(frx, fry) * 0.08))
    alpha = cv2.GaussianBlur(alpha, (0, 0), blur_sig, borderType=cv2.BORDER_REPLICATE)
    alpha = np.clip(np.maximum(alpha, (dist <= 0.72).astype(np.float32)), 0.0, 1.0)

    # Guard crop edges so we never leave a sharp seam if face is near image border
    edge_ramp = np.ones((crop_h, crop_w), dtype=np.float32)
    m_px = max(3, min(10, min(crop_h, crop_w) // 10))
    ramp = np.linspace(0.0, 1.0, m_px, dtype=np.float32)
    if cy1 > 0:
        edge_ramp[:m_px, :] *= ramp[:, None]
    if cy2 < working_rgb_u8.shape[0]:
        edge_ramp[-m_px:, :] *= ramp[::-1, None]
    if cx1 > 0:
        edge_ramp[:, :m_px] *= ramp[None, :]
    if cx2 < working_rgb_u8.shape[1]:
        edge_ramp[:, -m_px:] *= ramp[None, ::-1]
    alpha = alpha * edge_ramp

    blended = np.clip(
        gen_crop * alpha[:, :, None] + orig_crop * (1.0 - alpha[:, :, None]),
        0.0,
        255.0,
    ).astype(np.uint8)

    out = working_rgb_u8.copy()
    out[cy1:cy2, cx1:cx2] = blended
    return out


def run_face_detailer(
    pil_img: Image.Image,
    backend,
    face_cfg: dict,
    bboxes: list,
    bbox_ref_tensors: dict,
    negative_prompt: str,
    seed: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    preview_mode: str = "auto",
    global_prompt_text: str = "",
    unique_id=None,
    is_draft: bool = False,
):
    """Model-agnostic post-processing Face Detailer pass.
    - mode == 'off' or is_draft -> no-op.
    - mode == 'auto' -> runs on any connected backend whenever faces smaller than maxFacePct%
      of the image short side are detected (skipped automatically if no qualifying faces exist).
    Returns (out_pil, summary_log_str)."""
    if pil_img is None or backend is None or is_draft:
        return pil_img, ""

    fc = face_cfg if isinstance(face_cfg, dict) else {}
    mode = "off" if str(fc.get("mode") or "auto").lower().strip() == "off" else "auto"
    if mode == "off":
        return pil_img, ""

    caps = backend.capabilities

    max_face_pct = max(5, min(65, int(round(float(fc.get("maxFacePct", 18) or 18)))))
    max_faces = max(1, min(8, int(round(float(fc.get("maxFaces", 4) or 4)))))
    use_bbox_ref = bool(fc.get("useBBoxRef", True))
    fd_denoise = max(0.10, min(1.0, float(fc.get("denoise", 0.45) if fc.get("denoise") is not None else 0.45)))
    conf_thr = max(0.15, min(0.85, float(fc.get("confidence", 0.35) or 0.35)))

    rgb_u8 = np.asarray(pil_img.convert("RGB"), dtype=np.uint8).copy()
    img_h, img_w = rgb_u8.shape[:2]
    short_side = float(max(1, min(img_w, img_h)))

    faces, det_label = detect_faces_rgb(rgb_u8, conf_thr=conf_thr)
    if not faces:
        return pil_img, ""

    # Filter faces by size threshold (model-agnostic)
    size_cap_ratio = max_face_pct / 100.0
    targets = []
    for (fx1, fy1, fx2, fy2, sc) in faces:
        fw = fx2 - fx1
        fh = fy2 - fy1
        face_ratio = max(fw, fh) / short_side
        if face_ratio <= size_cap_ratio:
            targets.append((fx1, fy1, fx2, fy2, sc, fw * fh))

    if not targets:
        return pil_img, ""

    # Process largest qualifying faces first, up to max_faces
    targets.sort(key=lambda t: t[5], reverse=True)
    targets = targets[:max_faces]

    is_h3 = (getattr(caps, "backend_id", "") == "minimax_h3")
    primary_tag = backend.format_ref_tag(1)
    ref_tag = backend.format_ref_tag(2)
    work_mult = max(16, int(caps.default_multiple))
    if is_h3:
        # MiniMax-H3 uses 1/16 spatial VAE compression (84x84 latent at 1344px vs 64x64 at 1024px)
        work_size = snap_dim(1344, work_mult, 1024, 1536)
    else:
        work_size = snap_dim(max(768, min(1024, int(caps.min_crop_long or 768))), work_mult, 512, 1024)
    try:
        user_fd_steps = int(round(float(fc.get("steps", 0) or 0)))
    except (TypeError, ValueError):
        user_fd_steps = 0
    if user_fd_steps > 0:
        fd_steps = max(1, min(60, user_fd_steps))
    elif is_h3:
        fd_steps = 6
    else:
        fd_steps = max(1, int(round(float(steps) * 0.5)))
    fd_cfg = float(caps.force_cfg) if getattr(caps, "force_cfg", None) is not None else float(cfg)

    def _encode_crop_img2img_latent(crop_t, base_lat_dict):
        """Encode the work_size-aligned face crop through backend.vae so low denoise (< 1.0) refines
        the existing face instead of denoising from an empty zero latent."""
        vae = getattr(backend, "vae", None)
        if vae is None or not isinstance(base_lat_dict, dict) or "samples" not in base_lat_dict:
            return None
        ref_samples = base_lat_dict["samples"]
        if not isinstance(ref_samples, torch.Tensor):
            return None
        try:
            rgb = crop_t[:, :, :, :3]
            if rgb.ndim == 4 and (int(rgb.shape[1]) != int(work_size) or int(rgb.shape[2]) != int(work_size)):
                interp_mode = "area" if (int(rgb.shape[1]) > int(work_size) or int(rgb.shape[2]) > int(work_size)) else "bilinear"
                kw_i = {"align_corners": False} if interp_mode == "bilinear" else {}
                rgb = torch.nn.functional.interpolate(
                    rgb.movedim(-1, 1),
                    size=(int(work_size), int(work_size)),
                    mode=interp_mode,
                    **kw_i,
                ).movedim(1, -1).contiguous()
            enc = vae.encode(rgb)
            if isinstance(enc, (tuple, list)):
                enc = enc[0]
            if not isinstance(enc, torch.Tensor):
                return None
            # Match 4D vs 5D latent dimensionality (e.g. MiniMax-H3 5D [B, C, 1, H, W])
            if ref_samples.ndim == 5 and enc.ndim == 4:
                enc = enc.unsqueeze(2)
            elif ref_samples.ndim == 4 and enc.ndim == 5 and int(enc.shape[2]) == 1:
                enc = enc.squeeze(2)
            if enc.ndim != ref_samples.ndim or int(enc.shape[1]) != int(ref_samples.shape[1]):
                return None
            if int(enc.shape[-2]) != int(ref_samples.shape[-2]) or int(enc.shape[-1]) != int(ref_samples.shape[-1]):
                if enc.ndim == 4:
                    enc = torch.nn.functional.interpolate(
                        enc,
                        size=(int(ref_samples.shape[-2]), int(ref_samples.shape[-1])),
                        mode="bilinear",
                        align_corners=False,
                    )
                else:
                    return None
            enc = enc.to(device=ref_samples.device, dtype=ref_samples.dtype).contiguous()
            return {**base_lat_dict, "samples": enc}
        except Exception as enc_err:
            print(f"[ComfyUI-jvXimage-editor] Face Detailer img2img VAE encode skipped: {enc_err}")
            return None

    # Do NOT inject unrelated global_prompt_text (room/furniture/camera-angle/full-scene prose)
    # into isolated face crops; rely strictly on measured local crop ambient lighting (`amb_cue`).
    _ = global_prompt_text

    working_rgb = rgb_u8
    enhanced_count = 0
    detail_notes = []
    used_denoises = []

    for f_idx, (fx1, fy1, fx2, fy2, sc, _area) in enumerate(targets):
        emit_editor_status(
            unique_id,
            f"[{caps.display_name}] Face Detailer {f_idx + 1}/{len(targets)}",
            f_idx,
            len(targets),
            "sampling",
        )
        fw = max(16, fx2 - fx1)
        fh = max(16, fy2 - fy1)
        fcx = (fx1 + fx2) * 0.5
        fcy = (fy1 + fy2) * 0.5
        if is_h3:
            # Tighter high-density crop (~2.3x face size) for MiniMax-H3's 1/16 VAE so the face
            # receives ~2.7x more latent cells while preserving enough outer context for ECC & blending.
            half_side = max(48.0, max(fw, fh) * 1.15)
            cx1 = max(0, int(round(fcx - half_side)))
            cy1 = max(0, int(round(fcy - half_side * 1.10)))
            cx2 = min(img_w, int(round(fcx + half_side)))
            cy2 = min(img_h, int(round(fcy + half_side * 1.02)))
        else:
            # Context-padded square crop (~2.8x face size) so the model sees hair, neck, shoulders, & ambient lighting
            half_side = max(48.0, max(fw, fh) * 1.45)
            cx1 = max(0, int(round(fcx - half_side)))
            cy1 = max(0, int(round(fcy - half_side * 1.08)))
            cx2 = min(img_w, int(round(fcx + half_side)))
            cy2 = min(img_h, int(round(fcy + half_side * 0.96)))
        crop_w = max(16, cx2 - cx1)
        crop_h = max(16, cy2 - cy1)

        raw_crop = working_rgb[cy1:cy2, cx1:cx2].copy()
        amb_cue = describe_crop_ambient_lighting(raw_crop).strip().rstrip(".")
        env_clause = f" Match the exact scene lighting and color cast ({amb_cue})." if amb_cue else ""

        ref_t, bb_prompt = (
            _find_matching_bbox_ref(fx1, fy1, fx2, fy2, img_w, img_h, bboxes, bbox_ref_tensors)
            if use_bbox_ref
            else (None, "")
        )
        expr_clause = ""
        if bb_prompt:
            bp_en = translate_to_english(bb_prompt) if contains_non_ascii(bb_prompt) else bb_prompt
            if bp_en:
                expr_clause = f" Preserve the natural facial expression appropriate for '{bp_en}'."

        if is_h3:
            if ref_t is not None:
                fd_prompt = (
                    f"The face crop in <image1> is <Subject 1>. "
                    f"The character facial identity and hairstyle in <image2> is <Subject 2>. "
                    f"The target image is a crisp, high-resolution photograph refining the eyes, irises, pupils, "
                    f"eyelashes, eyebrows, nose, lips, and natural skin texture of <Subject 1> to faithfully match <Subject 2>.{expr_clause} "
                    f"<Subject 1> is partially preserved; its exact head position, head orientation "
                    f"(front, 3/4, or side profile — NEVER turn a profile face toward the camera), gaze direction, scale, "
                    f"clothing, rendering style, and background remain unchanged while blurry or distorted facial features "
                    f"are cleanly reconstructed in sharp fine detail. "
                    f"<Subject 2> is fully preserved as the facial identity reference.{env_clause}"
                )
            else:
                fd_prompt = (
                    f"The person's face and head in <image1> are <Subject 1>. "
                    f"The target image is a crisp, high-resolution photograph of <Subject 1> with sharp, naturally detailed eyes, "
                    f"clear irises and pupils, realistic eyelashes, eyebrows, nose, lips, and natural skin texture.{expr_clause} "
                    f"<Subject 1> is partially preserved; the exact person identity, face shape, head position, head orientation "
                    f"(front, 3/4, or side profile — NEVER turn a profile face toward the camera), gaze direction, expression, "
                    f"hairstyle, clothing, rendering style, and background remain unchanged while blurry or distorted facial "
                    f"features are cleanly reconstructed in sharp fine detail.{env_clause}"
                )
        elif ref_t is not None:
            fd_prompt = (
                f"Subtly sharpen and refine the existing face in {primary_tag} with natural photorealistic detail "
                f"matching the facial identity and hairstyle of the person in {ref_tag}.{expr_clause} "
                f"Strictly preserve the exact head position, head orientation (front, 3/4, or side profile — NEVER turn a profile face toward the camera), "
                f"scale, clothing, hair silhouette, and background of {primary_tag} unchanged.{env_clause}"
            )
        else:
            fd_prompt = (
                f"Subtly sharpen and refine the existing face in {primary_tag} with natural photorealistic skin and facial detail.{expr_clause} "
                f"Strictly preserve the exact person identity, head position, head orientation (front, 3/4, or side profile — NEVER turn a profile face toward the camera), "
                f"expression, hairstyle, clothing, and background of {primary_tag} unchanged.{env_clause}"
            )

        crop_pil, pad_box = prepare_isotropic_crop_pil(raw_crop, work_size, work_size)
        if crop_pil.size != (int(work_size), int(work_size)):
            crop_pil = crop_pil.resize((int(work_size), int(work_size)), Image.Resampling.LANCZOS)
        crop_tensor = pil_to_tensor(crop_pil)
        if crop_tensor.ndim == 4 and (int(crop_tensor.shape[1]) != int(work_size) or int(crop_tensor.shape[2]) != int(work_size)):
            interp_m = "area" if (int(crop_tensor.shape[1]) > int(work_size) or int(crop_tensor.shape[2]) > int(work_size)) else "bilinear"
            kw_m = {"align_corners": False} if interp_m == "bilinear" else {}
            crop_tensor = torch.nn.functional.interpolate(
                crop_tensor.movedim(-1, 1),
                size=(int(work_size), int(work_size)),
                mode=interp_m,
                **kw_m,
            ).movedim(1, -1).contiguous()
        img_list = [crop_tensor]
        if ref_t is not None:
            img_list.append(ref_t)

        try:
            prev_skip_mp = getattr(backend, "_skip_magic_prompt", False)
            if hasattr(backend, "_skip_magic_prompt"):
                backend._skip_magic_prompt = True
            try:
                fd_pos, fd_neg, fd_lat = backend.encode(
                    prompt=fd_prompt,
                    negative_prompt=negative_prompt,
                    target_w=work_size,
                    target_h=work_size,
                    enc_resolution=work_size,
                    image_list=img_list,
                )
            finally:
                if hasattr(backend, "_skip_magic_prompt"):
                    backend._skip_magic_prompt = prev_skip_mp

            if is_h3:
                # MiniMax-H3-Image is a 6-step PDD distilled model: `<image1>` already anchors the crop,
                # whereas low-denoise img2img corrupts PDD timesteps and traps upscaled blur in the latent.
                use_denoise = 1.0
                use_zero_lat = True
            else:
                use_denoise = fd_denoise
                use_zero_lat = False
                if fd_denoise < 0.995:
                    img2img_lat = _encode_crop_img2img_latent(crop_tensor, fd_lat)
                    if img2img_lat is not None:
                        fd_lat = img2img_lat
                    else:
                        use_denoise = 1.0
            _, gen_pil, _, _ = backend.sample_and_decode(
                positive=fd_pos,
                negative=fd_neg,
                latent=fd_lat,
                target_w=work_size,
                target_h=work_size,
                enc_resolution=work_size,
                seed=(int(seed) + 701 + f_idx * 13) & 0xFFFFFFFFFFFFFFFF,
                steps=fd_steps,
                cfg=fd_cfg,
                sampler_name=sampler_name,
                scheduler=scheduler,
                denoise=use_denoise,
                force_zero_latent=use_zero_lat,
                preview_mode=preview_mode,
            )
            gen_u8 = unpad_isotropic_crop_to_u8(gen_pil, pad_box, crop_w, crop_h, work_size, work_size)
            working_rgb = _stitch_face_crop_onto_canvas(
                working_rgb_u8=working_rgb,
                gen_crop_u8=gen_u8,
                fx1=fx1,
                fy1=fy1,
                fx2=fx2,
                fy2=fy2,
                cx1=cx1,
                cy1=cy1,
                cx2=cx2,
                cy2=cy2,
            )
            enhanced_count += 1
            used_denoises.append(float(use_denoise))
            detail_notes.append(f"face#{f_idx + 1}({fw}x{fh}px{'+ref' if ref_t is not None else ''})")
        except Exception as e:
            print(f"[ComfyUI-jvXimage-editor] Face Detailer skipped face #{f_idx + 1}: {e}")

    if enhanced_count == 0:
        return pil_img, ""

    d_min = min(used_denoises) if used_denoises else fd_denoise
    d_max = max(used_denoises) if used_denoises else fd_denoise
    denoise_str = f"{d_max:.2f}" if abs(d_max - d_min) < 1e-4 else f"{d_min:.2f}..{d_max:.2f}"
    mode_tag = f"denoise={denoise_str} PDD-zero, {work_size}px" if is_h3 else f"denoise={denoise_str}"
    summary = f"[Face Detailer ({det_label}, {fd_steps} steps, cfg={fd_cfg:.2f}, {mode_tag}) • enhanced {enhanced_count} face(s): {', '.join(detail_notes)}]"
    print(f"[ComfyUI-jvXimage-editor] {summary}")
    return Image.fromarray(working_rgb, mode="RGB"), summary
