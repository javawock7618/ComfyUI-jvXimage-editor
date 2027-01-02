import hashlib
import inspect
import json
import math
import re
import unicodedata

import cv2
import numpy as np
from PIL import Image

from .utils import (
    COLOR_NAME_MAP,
    contains_non_ascii,
    has_comfy_node,
    invoke_comfy_node,
    snap_dim,
    strip_quotes,
    translate_to_english,
)


def _normalize_en(text: str, translate_to_en: bool = False) -> str:
    s = str(text or "").strip()
    if not s:
        return ""
    if translate_to_en and contains_non_ascii(s):
        return translate_to_english(s)
    return s


_REAR_VIEW_RE = re.compile(
    r"(?:後ろ姿|後姿|うしろ姿|後ろ向き|後向き|背面(?:から|ビュー|ショット|図)?|"
    r"背中(?:を向け|から|を見せ)|背を向け|振り返らず|バックショット|バックビュー|"
    r"\bback\s*view\b|\brear\s*view\b|\brear\s*shot\b|"
    r"(?:seen|viewed|shot|shown|captured|looking|photographed)\s+from\s+(?:the\s+)?(?:back|behind)|"
    r"(?:^|[,.;(]\s*)from\s+(?:the\s+)?(?:back|behind)\b|"
    r"\bfacing\s+away\b|\bback\s+turned\b|\bback\s+of\s+(?:the\s+)?head\b)",
    flags=re.IGNORECASE,
)

_FRONT_VIEW_RE = re.compile(
    r"(?:正面(?:を向|向き|から|ビュー|ショット)?|こちらを向|カメラを向|カメラ目線|真っ直ぐこちら|まっすぐこちら|フロントビュー|"
    r"\bfacing\s+(?:forward|straight|directly|(?:the\s+)?camera|us|me|viewer)\b|"
    r"\bfront[\s-]*(?:view|facing)\b|\bhead[\s-]*on\b|"
    r"\b(?:approaching|coming|heading|charging|moving)\s+(?:straight\s+|directly\s+)?(?:toward[s]?\s+)?(?:the\s+)?(?:camera|us|me|viewer)\b|"
    r"\blooking\s+(?:straight|directly)\s+at\s+(?:the\s+)?(?:camera|us|me|viewer)\b)",
    flags=re.IGNORECASE,
)

_TRYON_PROMPT_RE = re.compile(
    r"(?:着せる|着せて|着せ替え|着替える|着替えて|着る|着て|着用|試着|衣装|服装|洋服|服を|水着|ビキニ|ドレス|ワンピース|"
    r"シャツ|Tシャツ|ジャケット|コート|セーター|ニット|パーカー|制服|セーラー服|ブレザー|スカート|ズボン|パンツ|ジーンズ|"
    r"着物|浴衣|コスプレ|下着|ランジェリー|靴|ブーツ|スニーカー|帽子|眼鏡|メガネ|サングラス|ネクタイ|マフラー|"
    r"\btry[\s-]*on\b|\bwear(?:ing)?\b|\bdress(?:ed|ing)?\b|\boutfit\b|\bgarment\b|\bclothing\b|\bclothes\b|"
    r"\bapparel\b|\bcostume\b|\buniform\b|\bswimsuit\b|\bswimwear\b|\bbikini\b|\blingerie\b|"
    r"\bshirt\b|\bt-shirt\b|\bblouse\b|\bjacket\b|\bcoat\b|\bsweater\b|\bhoodie\b|\bskirt\b|"
    r"\bpants\b|\btrousers\b|\bjeans\b|\bkimono\b|\byukata\b|\bshoes\b|\bboots\b|\bsneakers\b|\bhat\b)",
    flags=re.IGNORECASE,
)


_TRYON_EDIT_VERB_RE = re.compile(
    r"(?:着せる|着せて|着せ替え|着替える|着替えて|変更|変え|置き換え|差し替え|"
    r"\bchange\b|\breplace\b|\bswap\b|\bturn\b|\bwear(?:ing)?\b|\bdress(?:ed|ing)?\b|\btry[\s-]*on\b)",
    flags=re.IGNORECASE,
)


def is_tryon_bbox(bb: dict, translate_to_en: bool = False) -> bool:
    if not isinstance(bb, dict):
        return False
    if bb.get("_tryon"):
        return True
    act = str(bb.get("action") or "edit").strip().lower()
    if act not in ("replace", "edit", "add"):
        return False
    raw_p = str(bb.get("prompt") or "").strip()
    if not raw_p:
        return False
    if act != "replace":
        # For Add/Edit without Ref, require both a clothing keyword AND a clothing-change/wear verb
        if str(bb.get("refPath") or "").strip():
            return False
        if _TRYON_PROMPT_RE.search(raw_p) and _TRYON_EDIT_VERB_RE.search(raw_p):
            return True
        if translate_to_en and contains_non_ascii(raw_p):
            en = translate_to_english(raw_p)
            return bool(_TRYON_PROMPT_RE.search(en) and _TRYON_EDIT_VERB_RE.search(en))
        return False
    if _TRYON_PROMPT_RE.search(raw_p):
        return True
    if translate_to_en and contains_non_ascii(raw_p):
        en = translate_to_english(raw_p)
        return bool(_TRYON_PROMPT_RE.search(en))
    return False


def build_direct_tryon_prompt(
    primary_tag: str,
    ref_tag: str,
    extra_prompt: str = "",
    global_edit_prompt: str = "",
    orientation_hint: str = "",
    concise: bool = False,
) -> str:
    """Concise, zero-branch, neck-to-toe Virtual Try-On prompt matching the
    native editing distribution of Qwen-Image-2.1, MiniMax-H3-Image, FLUX 3 Image Klein, Ideogram 4.6, and MOSS-Image."""
    extra = str(extra_prompt or "").strip().rstrip(". ")
    extra_clause = f" ({extra})" if extra else ""
    orient = str(orientation_hint or "").strip()
    bg_extra = str(global_edit_prompt or "").strip().rstrip(". ")
    bg_clause = f" Also transform the scene: {bg_extra}." if bg_extra else ""
    if concise:
        orient_short = f" Keep the exact {orient} orientation." if orient else ""
        return (
            f"Dress the person in {primary_tag} in the exact outfit shown in {ref_tag}{extra_clause}. "
            f"Replace their current clothing with the garment from {ref_tag} naturally fitted to their body.{orient_short} "
            f"Keep the exact same person, face, hairstyle, pose, lighting, and background from {primary_tag}.{bg_clause}"
        )
    orient_clause = (
        f" Strictly maintain the exact {orient} orientation of the person in {primary_tag} "
        f"(render the garments accurately from this {orient} perspective without turning the person around)."
        if orient
        else ""
    )
    return (
        f"Dress the person in {primary_tag} from neck to toe in the exact complete outfit shown in {ref_tag}{extra_clause}. "
        f"Completely replace all of their current clothing, swimwear, legwear, socks, and shoes with the matching garments, legwear, and footwear shown in {ref_tag}, "
        f"matching the exact design, cut, length, and coverage of {ref_tag} fitted naturally to their body and pose.{orient_clause} "
        f"Keep the exact same person, face, hairstyle, expression, pose, body proportions, lighting, and background from {primary_tag}.{bg_clause}"
    )


def build_turnaround_tryon_prompt(
    primary_tag: str,
    ref_tag: str,
    panel_count: int = 3,
    has_closeup: bool = False,
    extra_prompt: str = "",
    global_edit_prompt: str = "",
    concise: bool = False,
) -> str:
    """Dedicated Virtual Try-On prompt for multi-panel character turnaround sheets
    (e.g. [Front | Side | Back] or [Close-up Portrait | Front | Side | Back]).
    Ensures 100% consistent outfit transfer across ALL views while preserving panel layout, close-up framing, and back/side orientations."""
    extra = str(extra_prompt or "").strip().rstrip(". ")
    extra_clause = f" ({extra})" if extra else ""
    n_p = max(2, int(panel_count or 3))
    bg_extra = str(global_edit_prompt or "").strip().rstrip(". ")
    bg_clause = f" Also transform the background/lighting: {bg_extra}." if bg_extra else ""

    if concise:
        if has_closeup:
            return (
                f"Dress the person in {primary_tag} in the exact outfit from {ref_tag}{extra_clause} across all {n_p} panels. "
                f"Keep the EXACT original layout of {primary_tag}: preserve the large close-up face-and-shoulders portrait on the far left "
                f"(DO NOT replace the close-up portrait with a full-body figure; only update the visible neckline and shoulders), "
                f"and keep the front, 90-degree side profile, and back full-body views on the right in their exact positions and orientations. "
                f"Keep the exact same person, face, hairstyle, and clean studio background from {primary_tag}.{bg_clause}"
            )
        return (
            f"Dress the person in {primary_tag} in the exact outfit from {ref_tag}{extra_clause} across all {n_p} panels. "
            f"Keep the exact panel layout, positions, poses, and front/side/back orientations from {primary_tag} without rotating any figure. "
            f"Keep the exact same person, face, hairstyle, and clean studio background from {primary_tag}.{bg_clause}"
        )

    closeup_clause = (
        " CRITICAL: preserve the large close-up face-and-shoulders portrait on the far left exactly as a close-up portrait "
        f"(NEVER replace the close-up portrait with a full-body figure; only dress the visible shoulders, collar, and neckline in the matching upper garment from {ref_tag})."
        if has_closeup
        else ""
    )
    return (
        f"Virtual try-on edit of the {n_p}-panel character sheet in {primary_tag}: "
        f"dress EVERY panel of the person in {primary_tag} consistently in the exact same complete outfit shown in {ref_tag}{extra_clause}.{closeup_clause} "
        f"Keep the exact {n_p}-panel layout, left-to-right order, framing, poses, and body orientations from {primary_tag}: "
        f"render the front view wearing the front of the outfit, the side profile view wearing the accurate side silhouette of the exact same garments and shoes, "
        f"and the rear/back view wearing the accurate back side of the exact same garments and shoes (NEVER turn the back-view or side-view figure to face forward). "
        f"Completely replace 100% of the original clothing, swimwear, bikini, straps, legwear, and footwear in EVERY panel so no original garment remains visible. "
        f"Maintain identical fabric, color, cut, collar, hem length, socks, and shoes across all panels, while preserving the exact same person, face, hairstyle, proportions, and clean studio background from {primary_tag}.{bg_clause}"
    )


def build_text_tryon_prompt(
    primary_tag: str,
    edit_instruction: str,
    global_edit_prompt: str = "",
    concise: bool = False,
) -> str:
    """Clean text-only Virtual Try-On prompt (no reference garment image)."""
    inst = str(edit_instruction or "").strip().rstrip(". ")
    bg_extra = str(global_edit_prompt or "").strip().rstrip(". ")
    bg_clause = f" Also transform the scene: {bg_extra}." if bg_extra else ""
    if concise:
        return (
            f"Edit {primary_tag}: {inst}. "
            f"Keep the exact same person, face, hairstyle, pose, framing, all unmentioned clothing, lighting, and background from {primary_tag} unchanged.{bg_clause}"
        )
    return (
        f"Clothing edit on the person in {primary_tag}: {inst}. "
        f"Fit the updated garment naturally to the person's exact body, pose, and lighting in {primary_tag}. "
        f"Strictly preserve the exact same person, face, hairstyle, expression, pose, body proportions, "
        f"all unmentioned clothing/accessories, lighting, and background from {primary_tag}.{bg_clause}"
    )


def build_text_turnaround_tryon_prompt(
    primary_tag: str,
    edit_instruction: str,
    panel_count: int = 3,
    has_closeup: bool = False,
    global_edit_prompt: str = "",
    concise: bool = False,
) -> str:
    """Dedicated text-only Virtual Try-On prompt for multi-panel character turnaround sheets
    (e.g. [Close-up Portrait | Front | Side | Back] or [Front | Side | Back]).
    Locks panel geometry, close-up portrait framing, strict Front/Side/Back orientations, identity, and unedited garments."""
    inst = str(edit_instruction or "").strip().rstrip(". ")
    n_p = max(2, int(panel_count or 3))
    bg_extra = str(global_edit_prompt or "").strip().rstrip(". ")
    bg_clause = f" Also transform the background/lighting: {bg_extra}." if bg_extra else ""

    if concise:
        if has_closeup:
            return (
                f"Edit {primary_tag}: {inst}. Apply this clothing change consistently across all {n_p} panels. "
                f"Keep the EXACT layout of {primary_tag}: keep the large close-up face-and-shoulders portrait on the far left "
                f"(DO NOT replace the close-up portrait with a full-body figure; only change the visible top on the shoulders), "
                f"and keep the front, side profile, and back full-body views on the right in their exact positions and angles. "
                f"Keep the face, hair, unmentioned clothing, and clean background unchanged.{bg_clause}"
            )
        return (
            f"Edit {primary_tag}: {inst}. Apply this clothing change consistently across all {n_p} views. "
            f"Keep the exact panel layout, positions, poses, front/side/back angles, face, hair, unmentioned clothing, and background of {primary_tag} unchanged.{bg_clause}"
        )

    closeup_clause = (
        " CRITICAL: preserve the large close-up face-and-shoulders portrait on the far left exactly as a close-up portrait "
        "(NEVER replace the close-up portrait with a full-body figure; only update the visible neckline, collar, and shoulders to match the changed garment)."
        if has_closeup
        else ""
    )
    return (
        f"Clothing edit on the {n_p}-panel character sheet in {primary_tag}: {inst}. "
        f"Apply this exact clothing change consistently across ALL {n_p} panels of the person in {primary_tag}.{closeup_clause} "
        f"Strictly keep the exact {n_p}-panel layout, left-to-right order, image alignment, "
        f"framing, scale, poses, and body orientations from {primary_tag}: "
        f"keep the front view facing straight forward, the side profile view in a strict 90-degree side profile, "
        f"and the rear/back view facing strictly away from the camera showing the accurate back of the garment "
        f"(NEVER rotate, turn, or shift any figure or camera angle). "
        f"Maintain identical fabric, color, cut, collar, sleeves, and hem length across every panel, "
        f"while preserving 100% of the exact same person, face, hairstyle, expression, body proportions, "
        f"all unmentioned garments/footwear, and the clean studio background from {primary_tag}.{bg_clause}"
    )


def detect_turnaround_sheet_info(pil_img: Image.Image) -> dict:
    """Detect whether a canvas image is a multi-panel character turnaround sheet on a clean studio backdrop
    (e.g. [Front | Side | Back] or [Bust Close-up | Front | Side | Back]).
    Returns {'is_turnaround': bool, 'panel_count': int, 'has_closeup': bool, 'panels': list}."""
    empty = {"is_turnaround": False, "panel_count": 0, "has_closeup": False, "panels": []}
    if pil_img is None:
        return empty
    if pil_img.mode == "RGBA":
        white_bg = Image.new("RGBA", pil_img.size, (255, 255, 255, 255))
        rgb = np.asarray(Image.alpha_composite(white_bg, pil_img).convert("RGB"), dtype=np.uint8)
    else:
        rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)

    h, w = rgb.shape[:2]
    ar_sheet = float(w) / float(max(1, h))
    if h < 96 or w < 128 or ar_sheet < 1.15:
        return empty

    bw = max(3, min(16, min(h, w) // 32))
    top_strip = rgb[:bw, :, :].reshape(-1, 3).astype(np.float32)
    right_strip = rgb[:, -bw:, :].reshape(-1, 3).astype(np.float32)
    bg_samples = np.concatenate([top_strip, right_strip], axis=0)
    lum = bg_samples.mean(axis=1)
    hi_mask = lum >= np.percentile(lum, 25)
    bg_med = np.median(bg_samples[hi_mask], axis=0)

    row_bg = np.median(rgb[:, -bw:, :].astype(np.float32), axis=1)
    row_bg = cv2.GaussianBlur(row_bg.reshape(h, 1, 3), (1, 15), 0, borderType=cv2.BORDER_REPLICATE).reshape(h, 1, 3)

    top_dev = np.linalg.norm(top_strip - bg_med[None, :], axis=1)
    right_dev = np.linalg.norm(rgb[:, -bw:, :].astype(np.float32) - row_bg, axis=2).ravel()
    clean_frac = float(np.mean(np.concatenate([top_dev, right_dev]) < 46.0))
    if clean_frac < 0.50:
        return empty

    fg_dist = np.max(np.abs(rgb.astype(np.float32) - row_bg), axis=2)
    fg_u8 = (fg_dist > 14.0).astype(np.uint8) * 255
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    band_y0 = int(h * 0.25)
    band_y1 = max(band_y0 + 16, int(h * 0.75))
    col_fill = np.mean(fg_u8[band_y0:band_y1, :] > 0, axis=0).astype(np.float32)
    col_smooth = cv2.GaussianBlur(col_fill.reshape(1, -1), (1, 3), 0).ravel()

    occ_thr = max(0.045, min(0.14, float(np.percentile(col_smooth, 85)) * 0.18))
    occupied = col_smooth > occ_thr
    spans = []
    in_span = False
    s0 = 0
    min_span_w = max(8, int(round(w * 0.035)))
    for x in range(w):
        if occupied[x] and not in_span:
            in_span = True
            s0 = x
        elif (not occupied[x]) and in_span:
            in_span = False
            if (x - s0) >= min_span_w:
                spans.append((s0, x))
    if in_span and (w - s0) >= min_span_w:
        spans.append((s0, w))

    merged = []
    merge_gap = max(2, int(round(w * 0.008)))
    for x0, x1 in spans:
        if merged and (x0 - merged[-1][1]) <= merge_gap:
            merged[-1] = (merged[-1][0], x1)
        else:
            merged.append((x0, x1))

    panels = []
    for idx, (x0, x1) in enumerate(merged):
        sub_fg = fg_u8[:, x0:x1] > 0
        ys, xs = np.where(sub_fg)
        if len(ys) < 60:
            continue
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        px0, px1 = x0 + int(xs.min()), x0 + int(xs.max()) + 1
        pw = max(1, px1 - px0)
        ph = max(1, y1 - y0)
        if ph < h * 0.36:
            continue
        panels.append({
            "idx": idx,
            "x0": px0, "x1": px1, "y0": y0, "y1": y1,
            "pw": pw, "ph": ph,
            "aspect": float(ph) / float(pw),
        })

    full_body = [p for p in panels if p["aspect"] >= 1.55]
    if len(panels) >= 3 and len(full_body) >= 2:
        has_closeup = any(p["aspect"] < 1.55 and p["x0"] < w * 0.30 for p in panels)
        return {
            "is_turnaround": True,
            "panel_count": len(panels),
            "has_closeup": bool(has_closeup),
            "panels": panels,
        }
    return empty


def is_rear_view_prompt(raw_text: str, translate_to_en: bool = False) -> bool:
    s = str(raw_text or "").strip()
    if not s:
        return False
    if _REAR_VIEW_RE.search(s):
        return True
    if translate_to_en and contains_non_ascii(s):
        en = translate_to_english(s)
        return bool(_REAR_VIEW_RE.search(en))
    return False


def extract_turnaround_rear_panel_pil(ref_pil: Image.Image) -> Image.Image:
    """When a rear/back view is requested and ref_pil is a multi-panel character turnaround sheet
    on a plain, gray, or gradient studio background (e.g. [Bust Portrait | Front | Side | Back]
    or [Front | Side | Back]), isolate ONLY the rear-view full-body panel so ReferenceLatent models
    (like FLUX 3 Image Klein) never see the front-portrait face."""
    if ref_pil is None:
        return ref_pil

    # 0) Alpha-composite RGBA onto clean white so transparent PNGs never expose hidden black RGB garbage
    if ref_pil.mode == "RGBA":
        white_bg = Image.new("RGBA", ref_pil.size, (255, 255, 255, 255))
        rgb = np.asarray(Image.alpha_composite(white_bg, ref_pil).convert("RGB"), dtype=np.uint8)
    else:
        rgb = np.asarray(ref_pil.convert("RGB"), dtype=np.uint8)

    h, w = rgb.shape[:2]
    ar_sheet = float(w) / float(max(1, h))
    if h < 96 or w < 96 or ar_sheet < 0.95:
        return ref_pil

    # 1) Per-row studio backdrop estimation from right border + top border (handles vertical studio gradients
    #    AND left/bottom-touching bust portraits!)
    bw = max(3, min(16, min(h, w) // 32))
    top_strip = rgb[:bw, :, :].reshape(-1, 3).astype(np.float32)
    right_strip = rgb[:, -bw:, :].reshape(-1, 3).astype(np.float32)
    bg_samples = np.concatenate([top_strip, right_strip], axis=0)
    lum = bg_samples.mean(axis=1)
    hi_mask = lum >= np.percentile(lum, 25)
    bg_med = np.median(bg_samples[hi_mask], axis=0)

    # Row-wise backdrop profile along right border (smoothly follows vertical studio lighting gradients)
    row_bg = np.median(rgb[:, -bw:, :].astype(np.float32), axis=1)  # (h, 3)
    row_bg = cv2.GaussianBlur(row_bg.reshape(h, 1, 3), (1, 15), 0, borderType=cv2.BORDER_REPLICATE).reshape(h, 1, 3)

    top_dev = np.linalg.norm(top_strip - bg_med[None, :], axis=1)
    right_dev = np.linalg.norm(rgb[:, -bw:, :].astype(np.float32) - row_bg, axis=2).ravel()
    clean_frac = float(np.mean(np.concatenate([top_dev, right_dev]) < 46.0))
    if clean_frac < 0.42:
        return ref_pil

    # 2) Foreground mask against row-wise studio backdrop
    fg_dist = np.max(np.abs(rgb.astype(np.float32) - row_bg), axis=2)
    fg_u8 = (fg_dist > 14.0).astype(np.uint8) * 255
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    # 3) Project waist/hip/thigh band (y=28%..72%) — narrowest body band, avoids twin-tails, text, and floor shadows
    band_y0 = int(h * 0.28)
    band_y1 = max(band_y0 + 16, int(h * 0.72))
    col_fill = np.mean(fg_u8[band_y0:band_y1, :] > 0, axis=0).astype(np.float32)
    col_smooth = cv2.GaussianBlur(col_fill.reshape(1, -1), (1, 3), 0).ravel()

    occ_thr = max(0.045, min(0.14, float(np.percentile(col_smooth, 85)) * 0.18))
    occupied = col_smooth > occ_thr
    spans = []
    in_span = False
    s0 = 0
    min_span_w = max(8, int(round(w * 0.035)))
    for x in range(w):
        if occupied[x] and not in_span:
            in_span = True
            s0 = x
        elif (not occupied[x]) and in_span:
            in_span = False
            if (x - s0) >= min_span_w:
                spans.append((s0, x))
    if in_span and (w - s0) >= min_span_w:
        spans.append((s0, w))

    merged = []
    merge_gap = max(2, int(round(w * 0.008)))
    for x0, x1 in spans:
        if merged and (x0 - merged[-1][1]) <= merge_gap:
            merged[-1] = (merged[-1][0], x1)
        else:
            merged.append((x0, x1))

    # 4) Measure each column's bounding box
    panels = []
    for idx, (x0, x1) in enumerate(merged):
        sub_fg = fg_u8[:, x0:x1] > 0
        ys, xs = np.where(sub_fg)
        if len(ys) < 40:
            continue
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        px0, px1 = x0 + int(xs.min()), x0 + int(xs.max()) + 1
        pw = max(1, px1 - px0)
        ph = max(1, y1 - y0)
        panels.append({
            "idx": idx,
            "x0": px0, "x1": px1, "y0": y0, "y1": y1,
            "pw": pw, "ph": ph,
            "aspect": float(ph) / float(pw),
        })

    def _finalize_panel(crop_arr: np.ndarray) -> Image.Image:
        ch_p, cw_p = crop_arr.shape[:2]
        pad_y = max(14, int(round(ch_p * 0.07)))
        out_h = ch_p + pad_y * 2
        min_out_w = int(round(out_h * 0.62))
        pad_x = max(16, int(round(cw_p * 0.25)), (min_out_w - cw_p) // 2)
        out_w = cw_p + pad_x * 2
        bg_u8 = tuple(int(round(float(v))) for v in np.clip(bg_med, 0, 255))
        out_img = Image.new("RGB", (out_w, out_h), bg_u8)
        out_img.paste(Image.fromarray(crop_arr, mode="RGB"), (pad_x, pad_y))
        long_e = max(out_w, out_h)
        if long_e < 768:
            sc = 768.0 / float(max(1, long_e))
            out_img = out_img.resize(
                (max(64, int(round(out_w * sc))), max(64, int(round(out_h * sc)))),
                Image.Resampling.LANCZOS,
            )
        return out_img

    full_body = [p for p in panels if p["ph"] >= h * 0.36 and p["aspect"] >= 1.85]
    if len(full_body) < 2:
        cand_w = [p for p in panels if p["ph"] >= h * 0.36 and p["aspect"] >= 1.45]
        if len(cand_w) >= 2:
            min_w = min(p["pw"] for p in cand_w)
            full_body = [p for p in cand_w if p["pw"] <= min_w * 2.1]

    if len(full_body) < 2:
        # Safety fallback for wide turnaround sheets (ar >= 1.20 on clean backdrop):
        # isolate the rightmost 30% band (canonical Rear panel) if it contains a tall foreground figure.
        if ar_sheet >= 1.20 and clean_frac >= 0.50:
            rx0 = int(round(w * 0.70))
            sub_r = fg_u8[:, rx0:w] > 0
            ys_r, xs_r = np.where(sub_r)
            if len(ys_r) >= 120:
                ry0, ry1 = int(ys_r.min()), int(ys_r.max()) + 1
                rx_l, rx_r = rx0 + int(xs_r.min()), rx0 + int(xs_r.max()) + 1
                if (ry1 - ry0) >= h * 0.38 and (rx_r - rx_l) >= w * 0.045:
                    return _finalize_panel(rgb[ry0:ry1, rx_l:rx_r])
        return ref_pil

    med_th = float(np.median([p["ph"] for p in full_body]))
    med_tw = float(np.median([p["pw"] for p in full_body]))
    candidates = [
        p for p in full_body
        if abs(p["ph"] - med_th) <= med_th * 0.30 and p["pw"] <= med_tw * 1.90
    ]
    if len(candidates) < 2:
        candidates = full_body

    # 5) Score each full-body candidate for REAR VIEW using TRUE head anatomy (0..13% of full-body height)
    best_panel = candidates[-1]
    best_score = -1e9
    n_cand = len(candidates)
    for rank_i, p in enumerate(candidates):
        sub_rgb = rgb[p["y0"]:p["y1"], p["x0"]:p["x1"]].astype(np.float32)
        sub_m = fg_u8[p["y0"]:p["y1"], p["x0"]:p["x1"]] > 0
        ph, pw = p["ph"], p["pw"]

        cy0, cy1 = max(0, int(ph * 0.01)), max(2, int(ph * 0.05))
        fy0, fy1 = max(cy1, int(ph * 0.05)), max(cy1 + 2, int(ph * 0.125))
        fx0, fx1 = int(pw * 0.28), max(int(pw * 0.28) + 2, int(pw * 0.72))

        crown_px = sub_rgb[cy0:cy1, :][sub_m[cy0:cy1, :]]
        head_px = sub_rgb[fy0:fy1, fx0:fx1][sub_m[fy0:fy1, fx0:fx1]]

        hair_match_bonus = 0.0
        skin_pen = 0.0
        if len(crown_px) >= 4 and len(head_px) >= 4:
            crown_med = np.median(crown_px, axis=0)
            head_med = np.median(head_px, axis=0)
            dist_to_hair = float(np.linalg.norm(head_med - crown_med))
            hair_match_bonus = -dist_to_hair * 0.65

            r_h, g_h, b_h = head_px[:, 0], head_px[:, 1], head_px[:, 2]
            is_skin = (r_h > 135.0) & (r_h > g_h) & (g_h >= b_h - 5.0) & ((r_h - b_h) > 14.0)
            skin_frac = float(np.mean(is_skin))
            skin_pen = -skin_frac * 95.0

        order_prior = (float(rank_i) / float(max(1, n_cand - 1))) * 22.0
        score = hair_match_bonus + skin_pen + order_prior
        if score > best_score:
            best_score = score
            best_panel = p

    return _finalize_panel(rgb[best_panel["y0"]:best_panel["y1"], best_panel["x0"]:best_panel["x1"]])


def prepare_isotropic_crop_pil(crop_rgb_u8: np.ndarray, work_w: int, work_h: int):
    """Resize crop_rgb_u8 to fit (work_w, work_h) with ZERO aspect-ratio distortion,
    padding any 32px-multiple remainder with clean edge replication.
    Returns (work_pil, (pad_l, pad_t, scaled_w, scaled_h))."""
    ch_in, cw_in = crop_rgb_u8.shape[:2]
    scale = min(float(work_w) / float(max(1, cw_in)), float(work_h) / float(max(1, ch_in)))
    scaled_w = max(1, min(int(work_w), int(round(cw_in * scale))))
    scaled_h = max(1, min(int(work_h), int(round(ch_in * scale))))
    resized_pil = Image.fromarray(crop_rgb_u8, mode="RGB").resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
    if scaled_w == int(work_w) and scaled_h == int(work_h):
        return resized_pil, (0, 0, scaled_w, scaled_h)
    resized_np = np.asarray(resized_pil, dtype=np.uint8)
    pad_l = (int(work_w) - scaled_w) // 2
    pad_r = int(work_w) - scaled_w - pad_l
    pad_t = (int(work_h) - scaled_h) // 2
    pad_b = int(work_h) - scaled_h - pad_t
    padded_np = cv2.copyMakeBorder(resized_np, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_REPLICATE)
    return Image.fromarray(padded_np, mode="RGB"), (pad_l, pad_t, scaled_w, scaled_h)


def unpad_isotropic_crop_to_u8(gen_pil: Image.Image, pad_box: tuple, crop_w: int, crop_h: int, work_w: int, work_h: int) -> np.ndarray:
    """Slice out the exact unpadded sub-window from gen_pil and resize back to (crop_w, crop_h)
    so 32px snapping never introduces anisotropic stretch or pixel shift."""
    g_rgb = gen_pil.convert("RGB")
    if g_rgb.size != (int(work_w), int(work_h)):
        g_rgb = g_rgb.resize((int(work_w), int(work_h)), Image.Resampling.LANCZOS)
    pad_l, pad_t, scaled_w, scaled_h = pad_box
    if pad_l > 0 or pad_t > 0 or scaled_w != int(work_w) or scaled_h != int(work_h):
        g_rgb = g_rgb.crop((pad_l, pad_t, pad_l + scaled_w, pad_t + scaled_h))
    if g_rgb.size != (int(crop_w), int(crop_h)):
        g_rgb = g_rgb.resize((int(crop_w), int(crop_h)), Image.Resampling.LANCZOS)
    return np.asarray(g_rgb, dtype=np.uint8)


def _analyze_pose_and_view(raw_text: str, en_text: str) -> dict:
    combined = f"{raw_text or ''} {en_text or ''}".strip()
    is_rear = bool(_REAR_VIEW_RE.search(combined))
    is_front = (not is_rear) and bool(_FRONT_VIEW_RE.search(combined))
    is_sitting = bool(
        re.search(
            r"(?:座る|座って|座り|座った|腰掛け|sitting|seated|\bsit\b|\bsits\b)",
            combined,
            flags=re.IGNORECASE,
        )
    )
    is_lying = bool(
        re.search(
            r"(?:寝る|寝て|横になる|横たわる|膝をつく|しゃがむ|lying|laying|kneeling|crouching|squatting)",
            combined,
            flags=re.IGNORECASE,
        )
    )
    has_pose = bool(str(raw_text or "").strip())

    # IMPORTANT: Keep appearance_attrs subject-neutral (works for people, animals, toys, vehicles, objects)
    # and when rear view is requested, NEVER include words like "face", "eyes", or "front-facing" in positive text.
    if is_rear:
        appearance_attrs = "rear silhouette, back-of-subject design, markings/hair, rear outfit/details, and proportions"
    else:
        appearance_attrs = "identity, shape, design, surface textures, markings/details, and proportions"

    lock_parts = []
    if is_rear:
        lock_parts.append(
            "STRICT 180-DEGREE REAR VIEWPOINT: oriented straight away from the camera toward the scene ahead "
            "(not looking back over the shoulder), showing only the rear side and back."
        )
    elif is_front:
        lock_parts.append(
            "STRICT HEAD-ON FRONT VIEWPOINT: rotated in 3D to face directly straight toward the camera "
            "(symmetrical front-facing view centered on the viewer, overriding any angled or side profile orientation in the reference)."
        )
    if is_sitting:
        lock_parts.append(
            "STRICT SEATED POSE: naturally sitting down with realistic 3D contact and scene occlusion."
        )
    elif is_lying:
        lock_parts.append(
            "STRICT POSE LOCK: naturally positioned in the exact requested lying/kneeling/crouching posture."
        )

    return {
        "has_pose": has_pose,
        "is_rear": is_rear,
        "is_front": is_front,
        "is_sitting": is_sitting,
        "is_lying": is_lying,
        "appearance_attrs": appearance_attrs,
        "lock_clause": " ".join(lock_parts),
    }


def default_ref_tag(idx_1based: int) -> str:
    return f"<image{idx_1based}>"


def format_text_layer_instruction(layer: dict, primary_tag: str = "<image1>") -> str:
    txt = str(layer.get("text") or "").strip()
    if not txt:
        return ""
    escaped = txt.replace('"', '\\"')
    cx_pct = int(round(float(layer.get("x", 0.5)) * 100))
    cy_pct = int(round(float(layer.get("y", 0.5)) * 100))
    color_hex = str(layer.get("color") or "#ffffff")
    return (
        f'Render the exact text "{escaped}" (color {color_hex}) at position ({cx_pct}%, {cy_pct}%) '
        f'matching the exact layout, scale, and orientation shown in {primary_tag}, '
        f'naturally integrating it with the scene lighting and atmosphere while preserving the surrounding background.'
    )


def extract_remove_target(text: str) -> str:
    s = text.strip()
    if not s:
        return ""
    m = re.match(
        r"^(?:delete|remove|erase|clear|eliminate|take\s+out|get\s+rid\s+of)\s+(?:the\s+|a\s+|an\s+|this\s+|that\s+)?(.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    m = re.match(r"^(?:削除|消去|消す|消して|取り除く)[：:\s]*(.+)$", s)
    if m:
        return m.group(1).strip()
    m = re.match(
        r"^(.+?)(?:を削除する|を削除して|を削除|を消去する|を消去して|を消去|を消す|を消して|を取り除く|を取り除いて)$",
        s,
    )
    if m:
        return m.group(1).strip()
    return s


_FOOTWEAR_REMOVE_RE = re.compile(
    r"(?:\b(?:high\s*heels?|heels?|shoes?|boots?|pumps?|stilettos?|sneakers?|sandals?|loafers?|slippers?|footwear|oxfords?|clogs?|flats?)\b"
    r"|靴|ハイヒール|ヒール|パンプス|ブーツ|スニーカー|サンダル|革靴|ローファー|スリッパ|履物)",
    re.IGNORECASE,
)

_WEARABLE_REMOVE_RE = re.compile(
    r"(?:\b(?:high\s*heels?|heels?|shoes?|boots?|pumps?|stilettos?|sneakers?|sandals?|loafers?|slippers?|footwear|oxfords?|clogs?|flats?|"
    r"glasses|sunglasses|eyewear|spectacles|hat|cap|beanie|helmet|hood|lanyard|id\s*badge|badge|name\s*tag|necklace|choker|"
    r"earrings?|bracelet|watch|wrist\s*watch|necktie|bow\s*tie|tie|scarf|belt|handbag|purse|backpack|bag|strap|gloves?|face\s*mask|mask|"
    r"headband|hairpin|hair\s*clip|ribbon|coat|jacket|blazer|cardigan|vest|socks?|stockings?)\b"
    r"|靴|ハイヒール|ヒール|パンプス|ブーツ|スニーカー|サンダル|革靴|ローファー|スリッパ|履物|"
    r"眼鏡|メガネ|サングラス|帽子|キャップ|ヘルメット|ネックストラップ|ストラップ|名札|社員証|IDカード|"
    r"ネックレス|イヤリング|ピアス|腕時計|時計|ネクタイ|マフラー|ベルト|バッグ|鞄|手袋|マスク|ジャケット|コート|靴下)",
    re.IGNORECASE,
)


def is_footwear_remove_target(text: str) -> bool:
    return bool(text and _FOOTWEAR_REMOVE_RE.search(str(text)))


def is_wearable_remove_target(text: str) -> bool:
    return bool(text and _WEARABLE_REMOVE_RE.search(str(text)))


def extract_replace_pair(text: str):
    """Extract (old_target, new_target) from expressions like 'A->B', 'replace A with B', 'AをBに変更'."""
    s = text.strip()
    if not s:
        return "", ""
    m = re.match(r"^(.+?)\s*(?:→|->|=>|➡|⇒)\s*(.+)$", s)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    m = re.match(
        r"^(?:replace|swap|change|turn)\s+(?:the\s+|a\s+|an\s+)?(.+?)\s+(?:with|to|into|for)\s+(?:a\s+|an\s+|the\s+)?(.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip(), m.group(2).strip()
    m = re.match(
        r"^(.+?)(?:を|から)(.+?)(?:に置き換える|に置き換えて|に置き換え|に置換する|に置換して|に置換|に変更する|に変更して|に変更|に変える|に変えて|にする|にして|に|へ)$",
        s,
    )
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", ""


def extract_replace_target(text: str) -> str:
    s = text.strip()
    if not s:
        return ""
    m = re.match(
        r"^(?:replace\s+(?:the\s+|a\s+|an\s+|existing\s+subject\s+|object\s+|it\s+)?with\s+|change\s+(?:to|into)\s+|turn\s+(?:to|into)\s+)(.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip()
    m = re.match(
        r"^(.+?)(?:に置き換える|に置き換えて|に置き換え|に置換する|に置換して|に置換|に変更する|に変更して|に変更|に変える|に変えて)$",
        s,
    )
    if m:
        return m.group(1).strip()
    return s


def spatial_hint(bb: dict) -> str:
    cx = float(bb.get("x", 0.0)) + float(bb.get("w", 0.0)) * 0.5
    cy = float(bb.get("y", 0.0)) + float(bb.get("h", 0.0)) * 0.5
    h_part = "left" if cx < 0.36 else ("right" if cx > 0.64 else "")
    v_part = "upper" if cy < 0.36 else ("lower" if cy > 0.64 else "")
    if v_part and h_part:
        return f"{v_part}-{h_part}"
    if v_part:
        return f"{v_part} center"
    if h_part:
        return f"{h_part} side"
    return "center"


def expand_bbox_prompt(
    bb: dict,
    auto_expand: bool = True,
    ref_tag: str = "",
    compact_ref: bool = False,
    translate_to_en: bool = False,
    primary_tag: str = "<image1>",
) -> str:
    action = str(bb.get("action") or "edit").strip().lower()
    if action in ("delete", "del"):
        action = "remove"
    elif action in ("add",):
        action = "edit"

    raw_prompt = str(bb.get("prompt") or "").strip()

    def _maybe_tr(s: str) -> str:
        return _normalize_en(s, translate_to_en=translate_to_en)

    if ref_tag and action != "remove":
        tr_prompt = _maybe_tr(raw_prompt)
        pv = _analyze_pose_and_view(raw_prompt, tr_prompt)
        attrs = pv["appearance_attrs"]
        locks = f" {pv['lock_clause']}" if pv["lock_clause"] else ""

        if not auto_expand:
            if tr_prompt:
                base_p = tr_prompt if ref_tag in tr_prompt else f"{ref_tag}: {tr_prompt}"
                return f"{base_p}.{locks}".strip()
            if action == "replace":
                return f"Replace the existing subject with the subject from {ref_tag} while keeping the existing pose in {primary_tag}."
            return f"Place the subject(s) from {ref_tag} inside this region."

        bx1 = int(round(float(bb.get("x", 0.0)) * 100))
        by1 = int(round(float(bb.get("y", 0.0)) * 100))
        bx2 = int(round((float(bb.get("x", 0.0)) + float(bb.get("w", 0.0))) * 100))
        by2 = int(round((float(bb.get("y", 0.0)) + float(bb.get("h", 0.0))) * 100))
        bh_pct = max(2, by2 - by1)
        bw_pct = max(2, bx2 - bx1)

        if action == "replace":
            if is_tryon_bbox(bb, translate_to_en=translate_to_en):
                return build_direct_tryon_prompt(primary_tag=primary_tag, ref_tag=ref_tag, extra_prompt=tr_prompt)
            if tr_prompt:
                return (
                    f"Replace the existing subject in {primary_tag} inside this region with the exact subject from {ref_tag}: {tr_prompt}.{locks} "
                    f"Preserve the {attrs} from {ref_tag} while strictly following the requested pose and orientation "
                    f"(remove any plain/white background; if {ref_tag} is a multi-view turnaround sheet, render only ONE single instance in the requested pose rather than copying a neutral sheet pose; "
                    f"preserve non-human forms faithfully without adding human features or limbs). "
                    f"Integrate naturally with the scene lighting, shadows, scale, and 3D perspective."
                )
            return (
                f"Replace the existing subject in {primary_tag} inside this region with the exact subject from {ref_tag}, "
                f"preserving the position, scale, and orientation of the existing subject in {primary_tag} "
                f"(transfer the {attrs} from {ref_tag}; remove any plain/white background or multi-view sheet layout). "
                f"Integrate naturally with the scene lighting, shadows, and perspective."
            )

        # Add / Edit with Reference Image:
        # Branch 1: User specified a custom pose / orientation / action prompt -> POSE & VIEWPOINT TAKE TOP PRIORITY!
        if tr_prompt:
            if compact_ref:
                return (
                    f"Place the exact subject from {ref_tag} inside this region (x:{bx1}%-{bx2}%, y:{by1}%-{by2}%): {tr_prompt}.{locks} "
                    f"Preserve the {attrs} from {ref_tag}, removing any plain/white background "
                    f"(if {ref_tag} is a multi-view turnaround sheet, render only ONE single instance in the requested pose rather than copying a neutral sheet pose; "
                    f"never turn a non-human object/animal into a human). Fit naturally within x:{bx1}%-{bx2}%, y:{by1}%-{by2}% with realistic contact shadows and 3D scene occlusion."
                )
            return (
                f"Add the exact subject from {ref_tag} inside this region (x:{bx1}%-{bx2}%, y:{by1}%-{by2}%): {tr_prompt}.{locks} "
                f"Strictly follow \"{tr_prompt}\" for pose, action, and camera angle while faithfully preserving the {attrs} from {ref_tag} "
                f"(remove any plain/white background; if {ref_tag} is a multi-view turnaround sheet, render only ONE single instance in the requested pose rather than copying a neutral sheet pose; "
                f"preserve non-human objects/animals faithfully without adding human features or limbs). "
                f"Position naturally inside x:{bx1}%-{bx2}%, y:{by1}%-{by2}% with realistic 3D scene occlusion, contact shadows, and matching scene lighting."
            )

        # Branch 2: Blank prompt (pure promptless Ref drop, e.g. 3 marmots on desk, red panda on bed, or single character)
        group_extract_rule = (
            f"Extract the subject(s) from {ref_tag} while completely removing any plain/white background "
            f"(if {ref_tag} is a multi-view turnaround character sheet of the same person, render only ONE single person; "
            f"if {ref_tag} shows multiple animals or objects together as a group, place the complete group together as shown in {ref_tag}), "
            f"faithfully keeping their real shapes and parts without inventing extra legs, stands, or box outlines."
        )
        fit_rule = (
            f"Scale to fit cleanly inside x:{bx1}%-{bx2}%, y:{by1}%-{by2}% ({bw_pct}%W x {bh_pct}%H), "
            f"with the top near y={by1}% and the bottom base resting solidly on the surface at y={by2}% with realistic contact shadows right beneath."
        )
        if compact_ref:
            return f"Place the subject(s) from {ref_tag} naturally inside this region. {group_extract_rule} {fit_rule}"
        return f"Add the subject(s) from {ref_tag} inside this region. {group_extract_rule} {fit_rule} Match the scene lighting, color tone, and perspective."

    if action == "remove":
        target = strip_quotes(_maybe_tr(extract_remove_target(raw_prompt)))
        if target:
            escaped = target.replace('"', '\\"')
            return (
                f'Completely remove "{escaped}" inside this region and seamlessly reconstruct the natural background '
                f'(such as wall, floor, furniture, sky, foliage, or surrounding textures) with matching lighting and colors, '
                f'leaving no trace or artifact.'
            )
        return (
            "Completely erase and remove any person, character, animal, or foreground object inside this region "
            "and seamlessly reconstruct the continuous natural background behind it with matching lighting, texture, and colors, "
            "leaving that area completely empty with no trace or artifact."
        )

    if action == "replace":
        old_raw, new_raw = extract_replace_pair(raw_prompt)
        if old_raw and new_raw:
            old_tr = strip_quotes(_maybe_tr(old_raw)).replace('"', '\\"')
            new_tr = strip_quotes(_maybe_tr(new_raw)).replace('"', '\\"')
            return (
                f'Replace "{old_tr}" inside this region with a detailed "{new_tr}" in the exact same position, tilt, and scale '
                f'(swap only "{old_tr}" itself into "{new_tr}" while strictly preserving any supporting stand, holder, mount, rack, '
                f'chair, furniture, floor, and wall behind or beneath it, resting "{new_tr}" naturally on that existing support), '
                f'matching the scene lighting, shadows, and perspective.'
            )
        target = strip_quotes(_maybe_tr(extract_replace_target(raw_prompt)))
        if not target:
            return ""
        escaped = target.replace('"', '\\"')
        return (
            f'Replace only the main target item inside this region with a detailed "{escaped}" in the exact same position, tilt, and scale, '
            f'while strictly preserving any supporting stand, holder, mount, rack, furniture, floor, and wall that holds or surrounds it '
            f'(rest "{escaped}" naturally on the existing stand or surface with matching lighting, shadows, and perspective).'
        )

    if not raw_prompt:
        return ""

    if auto_expand:
        has_bg_detail = bool(
            re.search(
                r"(?:seamlessly|reconstruct|background|fill\s+with|surrounding|背景|埋める|埋め|補完)",
                raw_prompt,
                flags=re.IGNORECASE,
            )
        )
        if not has_bg_detail:
            rem_match = (
                re.match(
                    r"^(?:delete|remove|erase|clear|eliminate|take\s+out|get\s+rid\s+of)\s+(?:the\s+|a\s+|an\s+|this\s+|that\s+)?(.+)$",
                    raw_prompt,
                    flags=re.IGNORECASE,
                )
                or re.match(r"^(?:削除|消去|消す|消して|取り除く)[：:\s]*(.+)$", raw_prompt)
                or re.match(
                    r"^(.+?)(?:を削除する|を削除して|を削除|を消去する|を消去して|を消去|を消す|を消して|を取り除く|を取り除いて)$",
                    raw_prompt,
                )
            )
            if rem_match:
                target = strip_quotes(_maybe_tr(rem_match.group(1).strip()))
                if target:
                    escaped = target.replace('"', '\\"')
                    return (
                        f'Completely remove "{escaped}" inside this region and seamlessly reconstruct the natural background '
                        f'with matching lighting and colors, leaving no trace or artifact.'
                    )

            old_raw, new_raw = extract_replace_pair(raw_prompt)
            if old_raw and new_raw:
                old_obj = strip_quotes(_maybe_tr(old_raw)).replace('"', '\\"')
                new_obj = strip_quotes(_maybe_tr(new_raw)).replace('"', '\\"')
                if old_obj and new_obj:
                    return (
                        f'Replace "{old_obj}" inside this region with a detailed "{new_obj}" in the exact same position, tilt, and scale '
                        f'(strictly preserving any supporting stand, holder, mount, furniture, floor, and wall around or underneath it), '
                        f'matching the scene lighting, shadows, and perspective.'
                    )

    return _maybe_tr(raw_prompt)


def bbox_overlap_ratio(small_bb: dict, other_bb: dict) -> float:
    ax1 = float(small_bb.get("x", 0.0))
    ay1 = float(small_bb.get("y", 0.0))
    ax2 = ax1 + float(small_bb.get("w", 0.0))
    ay2 = ay1 + float(small_bb.get("h", 0.0))
    bx1 = float(other_bb.get("x", 0.0))
    by1 = float(other_bb.get("y", 0.0))
    bx2 = bx1 + float(other_bb.get("w", 0.0))
    by2 = by1 + float(other_bb.get("h", 0.0))
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    min_area = max(1e-6, min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)))
    return inter / min_area


def _build_flux3_json_bbox_desc(
    bb: dict,
    ref_tag: str = "",
    translate_to_en: bool = False,
) -> str:
    action = str(bb.get("action") or "edit").strip().lower()
    if action in ("delete", "del"):
        action = "remove"
    elif action in ("add",):
        action = "edit"

    raw_p = str(bb.get("prompt") or "").strip()
    tr_p = _normalize_en(raw_p, translate_to_en=translate_to_en) if raw_p else ""

    if action == "remove":
        rem_t = _normalize_en(extract_remove_target(raw_p), translate_to_en=translate_to_en) if raw_p else ""
        if rem_t:
            return f"Completely remove {rem_t} and seamlessly fill with the natural background."
        return "Completely remove the foreground object and seamlessly fill with the natural background."

    if ref_tag:
        pv = _analyze_pose_and_view(raw_p, tr_p)
        front_rot = (
            f", rotated in 3D to a symmetrical head-on front view facing directly straight at the camera "
            f"(not angled sideways as in {ref_tag})"
            if pv["is_front"]
            else ""
        )
        pose_fit_tail = (
            f"{front_rot}; single crisp full subject fitting cleanly inside the box in the requested pose, "
            f"relit to match the scene's ambient light and shadows"
        )
        if action == "replace":
            if is_tryon_bbox(bb, translate_to_en=translate_to_en):
                return build_direct_tryon_prompt(primary_tag="image 1", ref_tag=ref_tag, extra_prompt=tr_p)
            if tr_p:
                tr_clean = tr_p.rstrip(". ")
                if pv["is_rear"]:
                    pose_en = "sitting, seen from behind (back view)" if pv["is_sitting"] else "seen from behind (back view)"
                    return f"Replace the target subject with the exact subject in {ref_tag}, {pose_en}{pose_fit_tail}."
                if ref_tag.lower() in tr_clean.lower():
                    return f"{tr_clean}{pose_fit_tail}."
                return f"Replace the target subject with the exact subject in {ref_tag}, {tr_clean}{pose_fit_tail}."
            return (
                f"Replace the target subject/object in image 1 with the exact subject/object in {ref_tag} "
                f"at the same position, scale, and orientation, matching image 1's lighting and shadows."
            )

        if tr_p:
            tr_clean = tr_p.rstrip(". ")
            # Normalize mistranslated short rear-view phrases (e.g. "sitting backwards") into clear subject+pose English
            if pv["is_rear"]:
                if pv["is_sitting"]:
                    return f"The exact single subject in {ref_tag} is sitting, seen from behind (back view){pose_fit_tail}."
                return f"The exact single subject in {ref_tag}, seen from behind (back view){pose_fit_tail}."
            if ref_tag.lower() in tr_clean.lower():
                return f"{tr_clean}{pose_fit_tail}."
            return f"The exact single subject in {ref_tag}, {tr_clean}{pose_fit_tail}."
        return f"The exact subject(s) in {ref_tag}, crisply rendered and naturally relit with grounded contact shadows."

    # Detect replace pair ("AをBに変更", "A->B", "replace A with B") for BOTH action="replace" and action="edit"
    old_raw, new_raw = extract_replace_pair(raw_p)
    if old_raw and new_raw:
        old_en = _normalize_en(old_raw, translate_to_en=translate_to_en)
        new_en = _normalize_en(new_raw, translate_to_en=translate_to_en)
        if old_en and new_en:
            if new_en.startswith('"') and new_en.endswith('"'):
                return f"Completely replace {old_en} with the exact text {new_en}."
            art = "an" if new_en[:1].lower() in "aeiou" else "a"
            return f"Completely replace the {old_en} with {art} {new_en}, changing its entire body and shape."

    if action == "replace":
        new_t = _normalize_en(extract_replace_target(raw_p), translate_to_en=translate_to_en) if raw_p else ""
        if new_t:
            if new_t.startswith('"') and new_t.endswith('"'):
                return f"Completely replace the existing text/object with the exact text {new_t}."
            art = "an" if new_t[:1].lower() in "aeiou" else "a"
            return f"Completely replace the existing object with {art} {new_t}, changing its entire body and shape."
        return tr_p

    return tr_p


def _invoke_native_flux3_layout_prompt(caption: str, raw_elements: list):
    """Call ComfyUI built-in `Flux3LayoutPrompt` node directly when installed.
    Supports both list-of-dicts and JSON-string `element` inputs across ComfyUI versions."""
    if not has_comfy_node("Flux3LayoutPrompt"):
        return None
    elem_json = json.dumps(raw_elements, ensure_ascii=False)
    for elem_arg in (raw_elements, elem_json):
        try:
            res = invoke_comfy_node("Flux3LayoutPrompt", element=elem_arg, prompt=caption)
            if res and isinstance(res[0], str) and res[0].strip():
                return res[0].strip()
        except Exception:
            continue
    return None


def assemble_flux3_json_bbox_prompt(
    global_prompt: str,
    prompt_in,
    bboxes: list,
    layers: list,
    bbox_ref_tags: dict = None,
    translate_to_en: bool = False,
    is_t2i: bool = False,
    turnaround_info: dict = None,
    sketch_mode: str = "",
    sketch_info: dict = None,
) -> str:
    """Build native FLUX 3 Image Klein layout prompt via ComfyUI's built-in `Flux3LayoutPrompt`
    (with exact official `<obj_N>` caption + 0-1000 `[ymin, xmin, ymax, xmax]` table fallback)."""
    bbox_ref_tags = bbox_ref_tags or {}

    base_text = ""
    if prompt_in is not None:
        ps = str(prompt_in).strip()
        if ps:
            base_text = translate_to_english(ps) if (translate_to_en and contains_non_ascii(ps)) else ps
    elif global_prompt and global_prompt.strip():
        gs = global_prompt.strip()
        base_text = translate_to_english(gs) if (translate_to_en and contains_non_ascii(gs)) else gs

    raw_elements = []
    for idx, bb in enumerate(bboxes or []):
        if not bb.get("visible", True):
            continue
        ref_tag = bbox_ref_tags.get(bb.get("id") or f"idx_{idx}", "")
        desc = _build_flux3_json_bbox_desc(bb, ref_tag=ref_tag, translate_to_en=translate_to_en).strip()
        if not desc:
            continue
        b1000 = bbox_to_1000_yx(
            float(bb.get("x", 0.0)),
            float(bb.get("y", 0.0)),
            float(bb.get("w", 0.0)),
            float(bb.get("h", 0.0)),
        )
        raw_elements.append({
            "type": "obj",
            "bbox": b1000,
            "desc": desc,
        })

    for l in (layers or []):
        if not l.get("visible", True) or l.get("type") != "text":
            continue
        if str(l.get("renderMode") or "ai_blend") != "ai_blend":
            continue
        txt = str(l.get("text") or "").strip()
        if not txt:
            continue
        cx = max(0.0, min(1.0, float(l.get("x", 0.5))))
        cy = max(0.0, min(1.0, float(l.get("y", 0.5))))
        x1 = max(0.0, cx - 0.15)
        y1 = max(0.0, cy - 0.06)
        w = min(1.0 - x1, 0.30)
        h = min(1.0 - y1, 0.12)
        raw_elements.append({
            "type": "text",
            "bbox": bbox_to_1000_yx(x1, y1, w, h),
            "desc": f'Text "{txt}"',
        })

    # Direct natural-language shortcut for standalone Virtual Try-On (single subject OR multi-panel turnaround) on FLUX 3:
    # Layout-JSON (<obj_1> + bbox table) is trained for object insertion and strongly copies image 1's
    # original sleeves/skirt/straps; direct natural-language editing cleanly removes the entire old outfit.
    vis_bbs_all = [(i, b) for i, b in enumerate(bboxes or []) if b.get("visible", True)]
    has_text_el = any(el.get("type") == "text" for el in raw_elements)
    if (not is_t2i) and (not has_text_el) and vis_bbs_all:
        ref_set = {bbox_ref_tags.get(b.get("id") or f"idx_{i}", "") for i, b in vis_bbs_all}
        all_tryon = all(is_tryon_bbox(b, translate_to_en=translate_to_en) for _, b in vis_bbs_all)
        if len(ref_set) == 1 and all_tryon:
            ref0 = next(iter(ref_set))
            ta_info = turnaround_info if isinstance(turnaround_info, dict) else {}
            is_ta = bool(ta_info.get("is_turnaround")) and (
                len(vis_bbs_all) >= 2 or float(vis_bbs_all[0][1].get("w", 0.0)) >= 0.45
            )
            raw_prompts = [str(b.get("prompt") or "").strip() for _, b in vis_bbs_all if str(b.get("prompt") or "").strip()]
            tr_p0 = _normalize_en(raw_prompts[0], translate_to_en=translate_to_en) if raw_prompts else ""
            if ref0:
                if is_ta:
                    return build_turnaround_tryon_prompt(
                        primary_tag="image 1",
                        ref_tag=ref0,
                        panel_count=int(ta_info.get("panel_count", 3) or 3),
                        has_closeup=bool(ta_info.get("has_closeup", False)),
                        extra_prompt=tr_p0,
                        global_edit_prompt=base_text,
                    )
                if len(vis_bbs_all) == 1:
                    return build_direct_tryon_prompt(
                        primary_tag="image 1",
                        ref_tag=ref0,
                        extra_prompt=tr_p0,
                        global_edit_prompt=base_text,
                    )
            elif tr_p0:
                if is_ta:
                    return build_text_turnaround_tryon_prompt(
                        primary_tag="image 1",
                        edit_instruction=tr_p0,
                        panel_count=int(ta_info.get("panel_count", 3) or 3),
                        has_closeup=bool(ta_info.get("has_closeup", False)),
                        global_edit_prompt=base_text,
                    )
                if len(vis_bbs_all) == 1:
                    return build_text_tryon_prompt(
                        primary_tag="image 1",
                        edit_instruction=tr_p0,
                        global_edit_prompt=base_text,
                    )

    if not raw_elements:
        if (not is_t2i) and sketch_mode == "full_sketch":
            sk = sketch_info if isinstance(sketch_info, dict) else {}
            sp_lock = str(sk.get("spatial_lock") or "").strip()
            sp_clause = f" {sp_lock}" if sp_lock else ""
            sk_kind = "pencil line sketch on white paper" if sk.get("is_monochrome_lineart", True) else "rough color sketch"
            subj_clause = f" as {base_text}" if base_text else ""
            return (
                f"Convert the {sk_kind} in image 1 into a clean, fully rendered finished image{subj_clause}, "
                f"matching the exact drawn position, proportions, head/feature placement, and framing of image 1.{sp_clause} "
                f"COMPLETELY ERASE and remove every visible pencil/marker line, gray or black stroke, outline, and doodle mark "
                f"across both the subject and the entire background (including loose outer hair or border strokes) so ZERO drawn lines or lineart overlay remain anywhere, "
                f"extending one continuous, cohesive natural background environment and bokeh seamlessly across the ENTIRE frame from left edge to right edge (including all undrawn white areas) with ZERO blank white margins, split-screen panels, or vertical borders."
            )
        if (not is_t2i) and sketch_mode == "local_sketch":
            sk = sketch_info if isinstance(sketch_info, dict) else {}
            sp_lock = str(sk.get("spatial_lock") or "").strip()
            sp_clause = f" {sp_lock}" if sp_lock else ""
            subj_clause = f" matching '{base_text}'" if base_text else " depicting what is sketched"
            return (
                f"In image 1, faithfully trace and convert the hand-drawn painted strokes into realistic, fully rendered elements{subj_clause} "
                f"at their exact drawn position and scale.{sp_clause} Seamlessly integrate them with the surrounding scene's lighting, shadows, perspective, and texture "
                f"so no raw brush strokes remain, while keeping all unpainted areas of image 1 completely unchanged."
            )
        if (not is_t2i) and base_text and ("image 1" not in base_text.lower()):
            base_clean = base_text.rstrip(". ")
            return (
                f"Edit image 1: {base_clean}. "
                f"Preserve image 1's overall composition and camera perspective, while transforming the entire environment—"
                f"including foreground ground, structures, foliage, and left/right edges—across the full frame "
                f"and replacing the original daylight and shadows under one unified ambient light."
            )
        return base_text

    # Build concise, action-forward FLUX 3 caption citing every boxed element (<obj_1>, <obj_2>, ...)
    # without over-restrictive "keep everything else exactly the same" phrasing that suppresses edits.
    obj_i = 0
    txt_i = 0
    id_entries = []
    tags_list = []
    for el in raw_elements:
        if el["type"] == "text":
            txt_i += 1
            eid = f"text_{txt_i}"
        else:
            obj_i += 1
            eid = f"obj_{obj_i}"
        tags_list.append(f"<{eid}>")
        id_entries.append({
            "id": eid,
            "bbox": el["bbox"],
            "desc": el["desc"],
        })

    tags_str = ", ".join(tags_list)
    if is_t2i:
        default_caption = f"Generate an image placing {tags_str} exactly as described."
        if base_text:
            caption = base_text if any(t in base_text for t in tags_list) else f"{base_text} {default_caption}"
        else:
            caption = default_caption
    else:
        if base_text:
            base_clean = base_text.rstrip(". ")
            if any(t in base_text for t in tags_list):
                caption = (
                    f"Edit image 1: {base_clean}. "
                    f"Preserve image 1's overall composition and camera perspective, while transforming the entire environment—"
                    f"including foreground ground, structures, foliage, and left/right edges—across the full frame "
                    f"and replacing its original daylight and shadows under one unified ambient light. "
                    f"Keep every subject crisp, vivid, and physically grounded with deep contact shadows, colored reflections, rim light, and subtle atmospheric depth."
                )
            else:
                caption = (
                    f"Edit image 1: {base_clean}. "
                    f"Preserve image 1's overall composition and camera perspective, while transforming the entire environment—"
                    f"including foreground ground, structures, foliage, and left/right edges—across the full frame "
                    f"and replacing its original daylight and shadows under one unified ambient light. "
                    f"Seamlessly integrate {tags_str} as crisp, vivid, physically grounded subjects with deep contact shadows, colored reflections, rim light, and subtle atmospheric depth."
                )
        else:
            vis_bbs = [b for b in (bboxes or []) if b.get("visible", True)]
            any_tryon = any(
                is_tryon_bbox(b, translate_to_en=translate_to_en)
                and bool(bbox_ref_tags.get(b.get("id") or f"idx_{i}", ""))
                for i, b in enumerate(bboxes or [])
                if b.get("visible", True)
            )
            all_remove = bool(vis_bbs) and all(
                str(b.get("action") or "edit").strip().lower() in ("remove", "delete", "del")
                for b in vis_bbs
            )
            any_replace = any(
                str(b.get("action") or "edit").strip().lower() == "replace"
                for b in vis_bbs
            )
            if any_tryon:
                caption = (
                    f"Virtual try-on edit of image 1: dress the exact same person in the complete replacement outfit specified in {tags_str}, "
                    f"transferring every garment layer, legwear, and footwear shown in the reference while completely replacing their previous clothing, "
                    f"and keeping their exact face, hairstyle, pose, body proportions, lighting, and background from image 1."
                )
            elif all_remove:
                caption = (
                    f"Edit image 1 to cleanly remove the specified object(s) in {tags_str} and seamlessly reconstruct "
                    f"the continuous natural background with matching lighting and texture."
                )
            elif any_replace:
                caption = (
                    f"Edit image 1 to accurately replace the target region(s) as specified in {tags_str}, "
                    f"matching the exact position, scale, lighting, shadows, and perspective of image 1."
                )
            else:
                caption = (
                    f"Edit image 1 to seamlessly integrate {tags_str} as crisp, physically grounded subjects with deep contact shadows, "
                    f"matching ambient lighting, reflections, and 3D perspective."
                )

    native_out = _invoke_native_flux3_layout_prompt(caption, raw_elements)
    if native_out:
        print(f"[ComfyUI-jvXimage-editor] Built native FLUX 3 prompt via ComfyUI Flux3LayoutPrompt ({len(raw_elements)} boxes)")
        return native_out

    table_json = json.dumps(id_entries, ensure_ascii=False)
    return f"{caption} {table_json}"


def assemble_prompt(
    global_prompt: str,
    prompt_in,
    bboxes: list,
    layers: list,
    guide_mode: str,
    auto_expand_bbox: bool = True,
    bbox_ref_tags: dict = None,
    translate_to_en: bool = False,
    is_t2i: bool = False,
    primary_tag: str = "<image1>",
    use_json_bbox: bool = False,
    turnaround_info: dict = None,
    concise_tryon: bool = False,
    sketch_mode: str = "",
    sketch_info: dict = None,
) -> str:
    bbox_ref_tags = bbox_ref_tags or {}

    if use_json_bbox:
        return assemble_flux3_json_bbox_prompt(
            global_prompt=global_prompt,
            prompt_in=prompt_in,
            bboxes=bboxes,
            layers=layers,
            bbox_ref_tags=bbox_ref_tags,
            translate_to_en=translate_to_en,
            is_t2i=is_t2i,
            turnaround_info=turnaround_info,
            sketch_mode=sketch_mode,
            sketch_info=sketch_info,
        )

    if is_t2i:
        scene_parts = []
        if prompt_in is not None:
            ps = str(prompt_in).strip()
            if ps:
                scene_parts.append(translate_to_english(ps) if translate_to_en else ps)
        elif global_prompt and global_prompt.strip():
            gs = global_prompt.strip()
            scene_parts.append(translate_to_english(gs) if translate_to_en else gs)

        fg_entries = []
        for idx, bb in enumerate(bboxes):
            if not bb.get("visible", True):
                continue
            ref_tag = bbox_ref_tags.get(bb.get("id") or f"idx_{idx}", "")
            area = float(bb.get("w", 0.0)) * float(bb.get("h", 0.0))
            raw_p = str(bb.get("prompt") or "").strip()
            tr_p = _normalize_en(raw_p, translate_to_en=translate_to_en)

            if not ref_tag and area >= 0.70:
                if tr_p:
                    scene_parts.append(tr_p)
                continue

            if not ref_tag and not tr_p:
                continue

            fg_entries.append({
                "orig_idx": idx,
                "bb": bb,
                "area": area,
                "ref_tag": ref_tag,
                "prompt": tr_p,
            })

        scene_text = ", ".join(p for p in scene_parts if p).strip()
        if not fg_entries:
            return scene_text

        has_any_ref = any(bool(e["ref_tag"]) for e in fg_entries)
        subj_lines = []
        for s_i, ent in enumerate(fg_entries):
            bb = ent["bb"]
            x1 = int(round(float(bb.get("x", 0.0)) * 100))
            y1 = int(round(float(bb.get("y", 0.0)) * 100))
            x2 = int(round((float(bb.get("x", 0.0)) + float(bb.get("w", 0.0))) * 100))
            y2 = int(round((float(bb.get("y", 0.0)) + float(bb.get("h", 0.0))) * 100))
            side_hint = spatial_hint(bb)

            parent_ref = ""
            best_ov = 0.0
            for o_i, other in enumerate(fg_entries):
                if o_i == s_i or other["area"] <= ent["area"] * 1.15:
                    continue
                ov = bbox_overlap_ratio(bb, other["bb"])
                if ov >= 0.30 and ov > best_ov:
                    best_ov = ov
                    parent_ref = f", combined/held with Subject {o_i + 1}"

            ref_tag = ent["ref_tag"]
            tr_p = ent["prompt"]
            if ref_tag:
                extra = f", {tr_p}" if tr_p else ""
                desc = f"the single subject from {ref_tag}{extra}"
            else:
                desc = tr_p

            subj_lines.append(
                f"- Subject {s_i + 1} ({side_hint}, area x:{x1}%-{x2}%, y:{y1}%-{y2}%{parent_ref}): {desc}"
            )

        out_parts = []
        if scene_text:
            out_parts.append(f"Scene: {scene_text}.")
        out_parts.append(
            "Compose a single cohesive, photorealistic image containing ONLY the following subjects placed at their exact positions "
            "(each subject appears exactly once; do NOT duplicate or place any subject outside its specified area):\n"
            + "\n".join(subj_lines)
        )
        if has_any_ref:
            out_parts.append(
                "For every reference image, extract only the single subject (ignoring any white background or multi-view "
                "character-sheet layout), render every person and object completely solid and opaque (never transparent or ghosted), "
                "and integrate them naturally with consistent lighting, shadows, scale, and perspective."
            )
        return "\n\n".join(out_parts).strip()

    # Edit Mode
    parts = []
    global_edit_text = ""
    if prompt_in is not None:
        p_str = str(prompt_in).strip()
        if p_str:
            global_edit_text = translate_to_english(p_str) if translate_to_en else p_str
    elif global_prompt and global_prompt.strip():
        g_str = global_prompt.strip()
        global_edit_text = translate_to_english(g_str) if translate_to_en else g_str
    has_global_edit = bool(global_edit_text)

    text_lines = []
    for idx, l in enumerate(layers):
        if not l.get("visible", True) or l.get("type") != "text":
            continue
        if str(l.get("renderMode") or "ai_blend") != "ai_blend":
            continue
        inst = format_text_layer_instruction(l, primary_tag=primary_tag)
        if inst:
            text_lines.append(f"- Text #{idx + 1}: {inst}")
    if text_lines:
        parts.append("Text rendering instructions:\n" + "\n".join(text_lines))

    has_any_ref = any(bool(v) for v in bbox_ref_tags.values())
    bbox_lines = []
    for idx, bb in enumerate(bboxes):
        if not bb.get("visible", True):
            continue
        ref_tag = bbox_ref_tags.get(bb.get("id") or f"idx_{idx}", "")
        bp = expand_bbox_prompt(
            bb,
            auto_expand=auto_expand_bbox,
            ref_tag=ref_tag,
            compact_ref=True,
            translate_to_en=translate_to_en,
            primary_tag=primary_tag,
        )
        if not bp:
            continue
        x1 = int(round(float(bb.get("x", 0.0)) * 100))
        y1 = int(round(float(bb.get("y", 0.0)) * 100))
        x2 = int(round((float(bb.get("x", 0.0)) + float(bb.get("w", 0.0))) * 100))
        y2 = int(round((float(bb.get("y", 0.0)) + float(bb.get("h", 0.0))) * 100))
        w_pct = max(2, x2 - x1)
        h_pct = max(2, y2 - y1)
        color_hex = str(bb.get("color") or "#ef4444").lower()
        cname = COLOR_NAME_MAP.get(color_hex, "colored")
        side_hint = spatial_hint(bb)
        if guide_mode == "annotated":
            bbox_lines.append(
                f"- Region #{idx + 1} ({cname} box, {side_hint}, x:{x1}%-{x2}%, y:{y1}%-{y2}%, exact size {w_pct}%W x {h_pct}%H): {bp}"
            )
        else:
            bbox_lines.append(
                f"- Region #{idx + 1} ({side_hint}, area x:{x1}%-{x2}%, y:{y1}%-{y2}%, exact size {w_pct}%W x {h_pct}%H): {bp}"
            )

    if sketch_mode == "full_sketch":
        sk = sketch_info if isinstance(sketch_info, dict) else {}
        sp_lock = str(sk.get("spatial_lock") or "").strip()
        sp_clause = f" {sp_lock}" if sp_lock else ""
        sk_kind = "pencil line sketch on white paper" if sk.get("is_monochrome_lineart", True) else "rough color sketch"
        subj_clause = f" as {global_edit_text}" if has_global_edit else ""
        parts.insert(
            0,
            f"Convert the {sk_kind} in {primary_tag} into a clean, fully rendered finished image{subj_clause}, "
            f"matching the exact drawn position, proportions, head/feature placement, and framing of {primary_tag}.{sp_clause} "
            f"COMPLETELY ERASE and remove every visible pencil/marker line, gray or black stroke, outline, and doodle mark "
            f"across both the subject and the entire background (including loose outer hair or border strokes) so ZERO drawn lines or lineart overlay remain anywhere, "
            f"extending one continuous, cohesive natural background environment and bokeh seamlessly across the ENTIRE frame from left edge to right edge (including all undrawn white areas) with ZERO blank white margins, split-screen panels, or vertical borders.",
        )
    elif sketch_mode == "local_sketch":
        sk = sketch_info if isinstance(sketch_info, dict) else {}
        sp_lock = str(sk.get("spatial_lock") or "").strip()
        sp_clause = f" {sp_lock}" if sp_lock else ""
        subj_clause = f" matching '{global_edit_text}'" if has_global_edit else " depicting what is sketched"
        parts.insert(
            0,
            f"In {primary_tag}, faithfully trace and convert the hand-drawn painted strokes into realistic, fully rendered elements{subj_clause} "
            f"at their exact drawn position and scale.{sp_clause} Seamlessly integrate them with the surrounding scene's lighting, shadows, perspective, and texture "
            f"so no raw brush strokes remain, while keeping all unpainted areas of {primary_tag} completely unchanged.",
        )
    elif has_global_edit:
        if bbox_lines or text_lines:
            parts.insert(
                0,
                f"GLOBAL SCENE TRANSFORMATION across the ENTIRE image of {primary_tag}: {global_edit_text}. "
                f"Transform the entire surrounding environment, background, sky, lighting, and atmosphere accordingly throughout the full frame.",
            )
        else:
            parts.insert(0, global_edit_text)

    # Clean direct Try-On shortcut for single-subject OR multi-panel turnaround Virtual Try-On
    # (eliminates 1,000+ chars of generic multi-box boilerplate that diluted Try-On attention).
    vis_bbs_edit = [(i, b) for i, b in enumerate(bboxes or []) if b.get("visible", True)]
    if vis_bbs_edit and (not text_lines):
        ref_set = {bbox_ref_tags.get(b.get("id") or f"idx_{i}", "") for i, b in vis_bbs_edit}
        all_tryon = all(is_tryon_bbox(b, translate_to_en=translate_to_en) for _, b in vis_bbs_edit)
        if len(ref_set) == 1 and all_tryon:
            ref0 = next(iter(ref_set))
            ta_info = turnaround_info if isinstance(turnaround_info, dict) else {}
            is_ta = bool(ta_info.get("is_turnaround")) and (
                len(vis_bbs_edit) >= 2 or float(vis_bbs_edit[0][1].get("w", 0.0)) >= 0.45
            )
            raw_prompts = [str(b.get("prompt") or "").strip() for _, b in vis_bbs_edit if str(b.get("prompt") or "").strip()]
            tr_p0 = _normalize_en(raw_prompts[0], translate_to_en=translate_to_en) if raw_prompts else ""
            if ref0:
                if is_ta:
                    return build_turnaround_tryon_prompt(
                        primary_tag=primary_tag,
                        ref_tag=ref0,
                        panel_count=int(ta_info.get("panel_count", 3) or 3),
                        has_closeup=bool(ta_info.get("has_closeup", False)),
                        extra_prompt=tr_p0,
                        global_edit_prompt=global_edit_text,
                        concise=concise_tryon,
                    )
                if len(vis_bbs_edit) == 1:
                    return build_direct_tryon_prompt(
                        primary_tag=primary_tag,
                        ref_tag=ref0,
                        extra_prompt=tr_p0,
                        global_edit_prompt=global_edit_text,
                        concise=concise_tryon,
                    )
            elif tr_p0:
                if is_ta:
                    return build_text_turnaround_tryon_prompt(
                        primary_tag=primary_tag,
                        edit_instruction=tr_p0,
                        panel_count=int(ta_info.get("panel_count", 3) or 3),
                        has_closeup=bool(ta_info.get("has_closeup", False)),
                        global_edit_prompt=global_edit_text,
                        concise=concise_tryon,
                    )
                if len(vis_bbs_edit) == 1:
                    return build_text_tryon_prompt(
                        primary_tag=primary_tag,
                        edit_instruction=tr_p0,
                        global_edit_prompt=global_edit_text,
                        concise=concise_tryon,
                    )

    if bbox_lines:
        n_reg = len(bbox_lines)
        all_phrase = f"ALL {n_reg}" if n_reg > 1 else "the"
        scale_rule = (
            " Keep every regional subject strictly inside its assigned region with realistic 3D scene scale, occlusion, and contact shadows, "
            "without drawing any box outlines or labels."
        )
        ref_rule = (
            " For every reference image, completely remove any plain/white background or multi-view turnaround sheet layout: "
            "when a custom pose or camera view is requested, prioritize that requested pose and orientation over any static standing pose; "
            "when no pose prompt is given, place the complete subject or animal group naturally on the target surface with realistic contact shadows and matching lighting."
            if has_any_ref
            else ""
        )
        if guide_mode == "annotated":
            bg_phrase = (
                "while simultaneously applying the global scene transformation across the entire image"
                if has_global_edit
                else "while preserving the rest of the image"
            )
            parts.append(
                f"In {primary_tag}, edit {all_phrase} marked colored bounding boxes simultaneously ({bg_phrase}; "
                f"remove all bounding box outlines and inside number labels in the final image).{scale_rule}{ref_rule}\n"
                + "\n".join(bbox_lines)
            )
        else:
            bg_phrase = (
                "while simultaneously applying the global scene transformation across the rest of the image"
                if has_global_edit
                else "while preserving the rest of the image"
            )
            parts.append(
                f"In {primary_tag}, edit {all_phrase} coordinate regions simultaneously {bg_phrase}.{scale_rule}{ref_rule}\n"
                + "\n".join(bbox_lines)
            )

    return "\n\n".join(parts).strip()


def cluster_foreground_bboxes(fg_items: list, min_overlap: float = 0.12) -> list:
    n = len(fg_items)
    visited = [False] * n
    clusters = []
    for i in range(n):
        if visited[i]:
            continue
        comp = []
        queue = [i]
        visited[i] = True
        while queue:
            cur = queue.pop(0)
            comp.append(fg_items[cur])
            for j in range(n):
                if not visited[j]:
                    if bbox_overlap_ratio(fg_items[cur]["bb"], fg_items[j]["bb"]) >= min_overlap:
                        visited[j] = True
                        queue.append(j)
        comp.sort(key=lambda it: it["area"], reverse=True)
        ux1 = min(float(it["bb"].get("x", 0.0)) for it in comp)
        uy1 = min(float(it["bb"].get("y", 0.0)) for it in comp)
        ux2 = max(float(it["bb"].get("x", 0.0)) + float(it["bb"].get("w", 0.0)) for it in comp)
        uy2 = max(float(it["bb"].get("y", 0.0)) + float(it["bb"].get("h", 0.0)) for it in comp)
        u_area = max(1e-6, (ux2 - ux1) * (uy2 - uy1))
        clusters.append({
            "items": comp,
            "ux1": max(0.0, ux1),
            "uy1": max(0.0, uy1),
            "ux2": min(1.0, ux2),
            "uy2": min(1.0, uy2),
            "union_area": u_area,
        })
    clusters.sort(key=lambda c: c["union_area"])
    return clusters


def partition_t2i_bboxes(
    bboxes: list,
    global_prompt: str,
    prompt_in,
    bbox_ref_tensors: dict,
    translate_to_en: bool = False,
):
    scene_parts = []
    if prompt_in is not None:
        ps = str(prompt_in).strip()
        if ps:
            scene_parts.append(translate_to_english(ps) if translate_to_en else ps)
    elif global_prompt and global_prompt.strip():
        gs = global_prompt.strip()
        scene_parts.append(translate_to_english(gs) if translate_to_en else gs)

    bbox_ref_tensors = bbox_ref_tensors or {}
    fg_items = []
    for idx, bb in enumerate(bboxes or []):
        if not bb.get("visible", True):
            continue
        act = str(bb.get("action") or "edit").strip().lower()
        if act in ("remove", "delete", "del"):
            continue
        bb_key = bb.get("id") or f"idx_{idx}"
        ref_t = bbox_ref_tensors.get(bb_key)
        ref_rel = str(bb.get("refPath") or "").strip()
        w = max(0.0, float(bb.get("w", 0.0)))
        h = max(0.0, float(bb.get("h", 0.0)))
        area = w * h
        raw_p = str(bb.get("prompt") or "").strip()
        tr_p = _normalize_en(raw_p, translate_to_en=translate_to_en)

        if ref_t is None and area >= 0.70:
            if tr_p:
                scene_parts.append(tr_p)
            continue

        if ref_t is None and not tr_p:
            continue

        fg_items.append({
            "orig_idx": idx,
            "bb_key": bb_key,
            "bb": bb,
            "area": area,
            "ref_t": ref_t,
            "ref_rel": ref_rel,
            "prompt": tr_p,
        })

    scene_text = ", ".join(p for p in scene_parts if p).strip()
    return scene_text, fg_items


def compute_cluster_crop_rect(
    cluster: dict,
    cw: int,
    ch: int,
    is_remove: bool = False,
    expand_top_full: bool = False,
):
    """Compute a calibrated crop window around the BBox.
    - Add/Replace (is_remove=False): tight proportional padding (~87% vertical fill) so models fit the box scale.
    - Remove (is_remove=True): generous surrounding background context (~35-48% vertical fill) so models have
      ample empty street/wall/sky context to reconstruct the erased region cleanly.
    - expand_top_full=True (e.g. footwear Remove): extends cy1=0 so the model sees full upper bodies/heads/backs
      above the legs and preserves front/side/rear foot orientation accurately."""
    bx1 = max(0, min(cw - 2, int(round(cluster["ux1"] * cw))))
    by1 = max(0, min(ch - 2, int(round(cluster["uy1"] * ch))))
    bx2 = max(bx1 + 2, min(cw, int(round(cluster["ux2"] * cw))))
    by2 = max(by1 + 2, min(ch, int(round(cluster["uy2"] * ch))))
    bw = bx2 - bx1
    bh = by2 - by1

    if is_remove:
        pad_x = max(24, int(round(bw * 0.95)))
        pad_top = max(20, int(round(bh * 0.55)))
        pad_bot = max(20, int(round(bh * 0.55)))
        cx1 = max(0, bx1 - pad_x)
        cy1 = max(0, by1 - pad_top)
        cx2 = min(cw, bx2 + pad_x)
        cy2 = min(ch, by2 + pad_bot)

        # Ensure small distant Remove boxes still capture rich local background scenery
        min_rem_w = min(cw, max(int(round(bw * 2.6)), int(round(cw * 0.24))))
        min_rem_h = min(ch, max(int(round(bh * 2.0)), int(round(ch * 0.28))))
        if (cx2 - cx1) < min_rem_w:
            extra = min_rem_w - (cx2 - cx1)
            cx1 = max(0, cx1 - extra // 2)
            cx2 = min(cw, cx1 + min_rem_w)
            cx1 = max(0, cx2 - min_rem_w)
        if (cy2 - cy1) < min_rem_h:
            extra = min_rem_h - (cy2 - cy1)
            cy1 = max(0, cy1 - extra // 2)
            cy2 = min(ch, cy1 + min_rem_h)
            cy1 = max(0, cy2 - min_rem_h)
        if expand_top_full:
            cy1 = 0
    else:
        # Tightly calibrated proportional padding (~6% headroom, ~9% ground/shadow room -> ~87% box height fill)
        # Compensates for diffusion models' natural ~85% framing margin so the subject fills 96-100% of the drawn BBox.
        pad_top = max(4, int(round(bh * 0.06)))
        pad_bot = max(6, int(round(bh * 0.09)))
        # Balanced horizontal context (~28% each side -> ~64% box width fill, keeps local surroundings)
        pad_x = max(8, int(round(bw * 0.28)))

        cx1 = max(0, bx1 - pad_x)
        cy1 = max(0, by1 - pad_top)
        cx2 = min(cw, bx2 + pad_x)
        cy2 = min(ch, by2 + pad_bot)

    # Gentle aspect-ratio guard ONLY for extreme thin ribbons (never blows up height on small/wide boxes)
    crop_w = cx2 - cx1
    crop_h = cy2 - cy1
    min_w = min(cw, int(round(crop_h * 0.45)))
    if crop_w < min_w:
        extra = min_w - crop_w
        cx1 = max(0, cx1 - extra // 2)
        cx2 = min(cw, cx1 + min_w)
        cx1 = max(0, cx2 - min_w)
    crop_w = cx2 - cx1
    min_h = min(ch, int(round(crop_w * 0.30)))
    if crop_h < min_h:
        extra = min_h - crop_h
        cy1 = max(0, cy1 - extra // 2)
        cy2 = min(ch, cy1 + min_h)
        cy1 = max(0, cy2 - min_h)

    return bx1, by1, bx2, by2, cx1, cy1, cx2, cy2


def preclear_remove_crop_rgb(
    crop_rgb_u8: np.ndarray,
    cluster_items: list,
    cx1: int,
    cy1: int,
    cw: int,
    ch: int,
) -> np.ndarray:
    """Anisotropic structure-tensor harmonic pre-clear for Remove crops:
    1) On the outer clean ring (after 2px exterior erode), compute Sobel structure tensor (E[Gx^2], E[Gy^2])
       and tangential conductivities wx=(E[Gy^2]+50)^1.4, wy=(E[Gx^2]+50)^1.4 (ratio clamped to [1/24, 24], wx+wy=1).
    2) Build 1D boundary chord initial field (wx*H + wy*V) and relax over ROI with 24 anisotropic Laplace iterations.
    3) Transfer subtle micro-grain calibrated to the outer clean ring's high-frequency standard deviation."""
    crop_h, crop_w = crop_rgb_u8.shape[:2]
    if crop_h < 8 or crop_w < 8:
        return crop_rgb_u8

    mask_u8 = np.zeros((crop_h, crop_w), dtype=np.uint8)
    for it in (cluster_items or []):
        bb = it["bb"]
        x1 = max(0, min(crop_w, int(round(float(bb.get("x", 0.0)) * cw)) - cx1))
        y1 = max(0, min(crop_h, int(round(float(bb.get("y", 0.0)) * ch)) - cy1))
        x2 = max(x1 + 1, min(crop_w, int(round((float(bb.get("x", 0.0)) + float(bb.get("w", 0.0))) * cw)) - cx1))
        y2 = max(y1 + 1, min(crop_h, int(round((float(bb.get("y", 0.0)) + float(bb.get("h", 0.0))) * ch)) - cy1))
        if x2 > x1 and y2 > y1:
            mask_u8[y1:y2, x1:x2] = 255
    if int(mask_u8.max()) == 0:
        return crop_rgb_u8

    ys_m, xs_m = np.where(mask_u8 > 0)
    min_dim = min(int(ys_m.max() - ys_m.min() + 1), int(xs_m.max() - xs_m.min() + 1))
    dil_r = max(3, min(7, int(round(min_dim * 0.025))))
    k_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_r * 2 + 1, dil_r * 2 + 1))
    mask_dil = cv2.dilate(mask_u8, k_d, iterations=1)

    # Erode exterior by 2px (preserving unmasked crop borders) so Sobel ring & chord endpoints never touch subject edges
    ext_u8 = np.where(mask_dil > 0, 0, 255).astype(np.uint8)
    k_e2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean_ext_u8 = cv2.erode(ext_u8, k_e2, iterations=1, borderType=cv2.BORDER_REPLICATE)
    clean_ext = clean_ext_u8 > 0
    if int(clean_ext.sum()) < 16:
        clean_ext = ext_u8 > 0
    if int(clean_ext.sum()) == 0:
        return crop_rgb_u8

    roi = ~clean_ext
    img_f = crop_rgb_u8.astype(np.float32)

    # Outer clean ring outside 2px-eroded exterior
    ring_w = max(10, min(28, int(round(min_dim * 0.14))))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_w * 2 + 1, ring_w * 2 + 1))
    ring_zone = cv2.dilate((mask_dil > 0).astype(np.uint8) * 255, k_ring, iterations=1) > 0
    clean_ring = ring_zone & clean_ext
    if int(clean_ring.sum()) < 24:
        clean_ring = clean_ext

    # Sobel structure tensor (E[Gx^2], E[Gy^2]) on luminance over clean_ring
    lum = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    e_gx2 = float(np.mean(gx[clean_ring] ** 2))
    e_gy2 = float(np.mean(gy[clean_ring] ** 2))

    wx_raw = (e_gy2 + 50.0) ** 1.4
    wy_raw = (e_gx2 + 50.0) ** 1.4
    ratio = float(np.clip(wx_raw / max(1e-6, wy_raw), 1.0 / 24.0, 24.0))
    wx = ratio / (1.0 + ratio)
    wy = 1.0 - wx

    ring_med = np.median(img_f[clean_ring], axis=0).astype(np.float32)

    ys_roi, xs_roi = np.where(roi)
    ry1, ry2 = int(ys_roi.min()), int(ys_roi.max()) + 1
    rx1, rx2 = int(xs_roi.min()), int(xs_roi.max()) + 1

    # 1D horizontal boundary chord field H (track two-sided valid spans)
    h_chord = img_f.copy()
    h_both = np.zeros((crop_h, crop_w), dtype=bool)
    for y in range(ry1, ry2):
        row_m = roi[y]
        if not np.any(row_m):
            continue
        padded = np.concatenate(([False], row_m, [False]))
        starts = np.where(padded[1:] & (~padded[:-1]))[0]
        ends = np.where((~padded[1:]) & padded[:-1])[0]
        for s, e in zip(starts, ends):
            span = e - s
            has_l = s > 0
            has_r = e < crop_w
            if has_l and has_r:
                c_l = img_f[y, s - 1]
                c_r = img_f[y, e]
                t = np.linspace(1.0 / (span + 1), float(span) / (span + 1), span, dtype=np.float32)[:, None]
                h_chord[y, s:e] = (1.0 - t) * c_l + t * c_r
                h_both[y, s:e] = True
            elif has_l:
                h_chord[y, s:e] = img_f[y, s - 1]
            elif has_r:
                h_chord[y, s:e] = img_f[y, e]
            else:
                h_chord[y, s:e] = ring_med

    # 1D vertical boundary chord field V (track two-sided valid spans)
    v_chord = img_f.copy()
    v_both = np.zeros((crop_h, crop_w), dtype=bool)
    for x in range(rx1, rx2):
        col_m = roi[:, x]
        if not np.any(col_m):
            continue
        padded = np.concatenate(([False], col_m, [False]))
        starts = np.where(padded[1:] & (~padded[:-1]))[0]
        ends = np.where((~padded[1:]) & padded[:-1])[0]
        for s, e in zip(starts, ends):
            span = e - s
            has_t = s > 0
            has_b = e < crop_h
            if has_t and has_b:
                c_t = img_f[s - 1, x]
                c_b = img_f[e, x]
                t = np.linspace(1.0 / (span + 1), float(span) / (span + 1), span, dtype=np.float32)[:, None]
                v_chord[s:e, x] = (1.0 - t) * c_t + t * c_b
                v_both[s:e, x] = True
            elif has_t:
                v_chord[s:e, x] = img_f[s - 1, x]
            elif has_b:
                v_chord[s:e, x] = img_f[e, x]
            else:
                v_chord[s:e, x] = ring_med

    # Initial chord blend: use wx*H + wy*V when both axes are two-sided; when one axis touches an open
    # image border, prefer the closed two-sided axis so foreground crossing the opposite edge is never extruded.
    u = img_f.copy()
    both_2 = roi & h_both & v_both
    only_h = roi & h_both & (~v_both)
    only_v = roi & (~h_both) & v_both
    neither = roi & (~h_both) & (~v_both)
    u[both_2] = wx * h_chord[both_2] + wy * v_chord[both_2]
    u[only_h] = h_chord[only_h]
    u[only_v] = v_chord[only_v]
    if np.any(neither):
        u[neither] = 0.5 * (wx * h_chord[neither] + wy * v_chord[neither]) + 0.5 * ring_med

    # Cap conductivity along an open-border axis during Laplace relaxation to prevent dragging edge foreground
    touches_tb = bool(np.any(roi[0, :]) or np.any(roi[-1, :]))
    touches_lr = bool(np.any(roi[:, 0]) or np.any(roi[:, -1]))
    wx_lap, wy_lap = wx, wy
    if touches_tb and not touches_lr:
        wy_lap = min(wy, 0.25)
        wx_lap = 1.0 - wy_lap
    elif touches_lr and not touches_tb:
        wx_lap = min(wx, 0.25)
        wy_lap = 1.0 - wx_lap

    sy1 = max(0, ry1 - 1)
    sy2 = min(crop_h, ry2 + 1)
    sx1 = max(0, rx1 - 1)
    sx2 = min(crop_w, rx2 + 1)
    sub_u = u[sy1:sy2, sx1:sx2].copy()
    sub_orig = img_f[sy1:sy2, sx1:sx2]
    sub_roi = roi[sy1:sy2, sx1:sx2]
    half_wx = 0.5 * wx_lap
    half_wy = 0.5 * wy_lap

    for _ in range(24):
        up = np.vstack((sub_u[0:1, :], sub_u[:-1, :]))
        dn = np.vstack((sub_u[1:, :], sub_u[-1:, :]))
        lf = np.hstack((sub_u[:, 0:1], sub_u[:, :-1]))
        rt = np.hstack((sub_u[:, 1:], sub_u[:, -1:]))
        nxt = half_wx * (lf + rt) + half_wy * (up + dn)
        sub_u = np.where(sub_roi[:, :, None], nxt, sub_orig)

    # Subtle micro-grain transfer matched to outer clean ring high-frequency std
    low_f = cv2.GaussianBlur(img_f, (0, 0), 1.15, borderType=cv2.BORDER_REPLICATE)
    hf_ring = (img_f - low_f)[clean_ring]
    hf_med = np.median(hf_ring, axis=0)
    hf_mad_std = 1.4826 * np.median(np.abs(hf_ring - hf_med), axis=0)
    grain_std = np.clip(hf_mad_std * 0.70, 0.0, 3.50).astype(np.float32)

    if float(np.max(grain_std)) > 0.05:
        rng_seed = (int(crop_w) * 73856093 ^ int(crop_h) * 19349663 ^ int(img_f[0, 0, 0]) * 83492791) & 0xFFFFFFFF
        rng = np.random.default_rng(rng_seed)
        noise = rng.standard_normal((sy2 - sy1, sx2 - sx1, 3)).astype(np.float32)
        noise = cv2.GaussianBlur(noise, (0, 0), 0.55, borderType=cv2.BORDER_REPLICATE)
        n_std = np.maximum(1e-4, np.std(noise, axis=(0, 1), keepdims=True))
        sub_filled = sub_u + (noise / n_std) * grain_std.reshape(1, 1, 3)
    else:
        sub_filled = sub_u

    m_sub = sub_roi.astype(np.float32)
    m_soft = cv2.GaussianBlur(m_sub, (0, 0), 1.8, borderType=cv2.BORDER_REPLICATE)
    m_soft = np.clip(np.maximum(m_soft, m_sub * 0.92), 0.0, 1.0)[:, :, None]
    u[sy1:sy2, sx1:sx2] = sub_filled * m_soft + sub_orig * (1.0 - m_soft)

    return np.clip(np.round(u), 0, 255).astype(np.uint8)



# ---------------------------------------------------------------------------
# Blank-Remove Auto-Target Detection (Connected VLM CLIP + OpenCV Fallback)
# ---------------------------------------------------------------------------
_REMOVE_TARGET_VL_CACHE = {}
_REMOVE_VL_THINK_CACHE = {}


def _inspect_clip_bound_tokens(tokens) -> tuple:
    """Verify whether ComfyUI CLIP tokenize actually bound vision embeddings/patches."""
    if not isinstance(tokens, dict):
        return 0, False
    has_embed = ("images" in tokens or "pixel_values" in tokens)
    total_len = 0
    for _k, v in tokens.items():
        if isinstance(v, (list, tuple)):
            for seq in v:
                if isinstance(seq, (list, tuple)):
                    total_len += len(seq)
                    for item in seq:
                        tok_val = item[0] if isinstance(item, (list, tuple)) and len(item) > 0 else item
                        if not isinstance(tok_val, (int, float)):
                            has_embed = True
                elif not isinstance(seq, (int, float)):
                    has_embed = True
        elif isinstance(v, dict):
            has_embed = True
    return total_len, has_embed


def _clip_supports_think_tag(clip) -> bool:
    cid = id(getattr(clip, "tokenizer", clip))
    if cid in _REMOVE_VL_THINK_CACHE:
        return _REMOVE_VL_THINK_CACHE[cid]
    supported = False
    try:
        t_th = clip.tokenize("<think>", llama_template="{}")
        n_tok, _ = _inspect_clip_bound_tokens(t_th)
        supported = (1 <= n_tok <= 2)
    except Exception:
        supported = False
    _REMOVE_VL_THINK_CACHE[cid] = supported
    return supported


def _prepare_vl_probe_tensor(rgb_u8: np.ndarray, max_area_side: int = 448):
    """Resize RGB uint8 to ~448x448 on a 28px grid as [1, H, W, 3] float32 in [0, 1]."""
    import torch

    h, w = rgb_u8.shape[:2]
    scale = math.sqrt(float(max_area_side * max_area_side) / float(max(1, h * w)))
    nh = max(28, int(round((h * scale) / 28.0)) * 28)
    nw = max(28, int(round((w * scale) / 28.0)) * 28)
    interp = cv2.INTER_AREA if (nh < h or nw < w) else cv2.INTER_LINEAR
    resized = cv2.resize(rgb_u8, (nw, nh), interpolation=interp)
    arr = resized.astype(np.float32) * (1.0 / 255.0)
    return torch.from_numpy(arr).unsqueeze(0).contiguous()


def _clean_vlm_short_reply(raw: str) -> str:
    s = str(raw or "")
    if "<|im_start|>assistant" in s:
        s = s.split("<|im_start|>assistant")[-1]
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in s.lower():
        idx = s.lower().find("<think>")
        s = s[:idx].strip() or s[idx + 7 :].strip()
    s = s.replace("</think>", "")
    for tok in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"):
        s = s.replace(tok, "")
    return s.strip()


def _parse_vlm_remove_reply(text: str) -> tuple:
    """Parse 'TARGET: <noun phrase> | KIND: <worn|standalone>' from short VLM output."""
    cleaned = _clean_vlm_short_reply(text)
    if not cleaned:
        return "", ""

    target = ""
    kind = ""
    m_t = re.search(r"TARGET\s*:\s*([^|\r\n]+)", cleaned, flags=re.IGNORECASE)
    if m_t:
        target = m_t.group(1).strip().strip("`'\".,;:")
    m_k = re.search(r"KIND\s*:\s*(worn|standalone)", cleaned, flags=re.IGNORECASE)
    if m_k:
        kind = m_k.group(1).strip().lower()

    if not target:
        first_line = cleaned.splitlines()[0].strip()
        first_line = re.sub(r"^(?:Assistant|Output|Answer|Object)\s*:\s*", "", first_line, flags=re.IGNORECASE).strip()
        if "|" in first_line:
            first_line = first_line.split("|", 1)[0].strip()
        target = first_line.strip("`'\".,;:")

    target = re.sub(r"^(?:the|a|an|some|pair of)\s+", "", target, flags=re.IGNORECASE).strip()
    # Reject meta/empty/long rambling replies
    if not target or len(target) > 48 or len(target.split()) > 6:
        return "", ""
    low_t = target.lower()
    if low_t in ("none", "nothing", "empty", "background", "red box", "red rectangle", "unknown", "n/a"):
        return "", ""
    if kind not in ("worn", "standalone"):
        kind = "worn" if is_wearable_remove_target(target) else "standalone"
    elif is_wearable_remove_target(target) or is_footwear_remove_target(target):
        kind = "worn"
    return target, kind


def _vlm_detect_remove_target(clip, marked_rgb_u8: np.ndarray, seed: int = 42) -> tuple:
    """Query the already-connected VLM CLIP (Qwen-VL / Qwen3-VL) with a ~15-token greedy decode
    to identify the object inside the red Remove box and whether it is worn on a body or standalone.
    Returns (target_str, kind_str) or ("", "") if unsupported/unavailable."""
    if clip is None or not hasattr(clip, "tokenize") or not hasattr(clip, "generate") or not hasattr(clip, "decode"):
        return "", ""

    sys_msg = "You are a concise computer-vision object labeler. Follow the exact output format."
    user_q = (
        "Look at the red rectangle in Picture 1. Identify the main object(s) inside the red rectangle to be removed. "
        "Reply in EXACTLY one line:\n"
        "TARGET: <1-4 English words> | KIND: <worn or standalone>\n"
        "Use KIND: worn if it is worn/carried on a person's body (shoes, high heels, glasses, hat, lanyard, badge, bag, watch, coat) "
        "where the person's body/feet/face underneath should stay intact. "
        "Use KIND: standalone if it is an independent object/person/animal/text/mark to erase completely into background."
    )
    asst_prefix = (
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        if _clip_supports_think_tag(clip)
        else "<|im_start|>assistant\n"
    )
    chat_tmpl = (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{{}}<|im_end|>\n"
        f"{asst_prefix}"
    )

    try:
        vl_img_4d = _prepare_vl_probe_tensor(marked_rgb_u8, max_area_side=448)
    except Exception:
        return "", ""

    base_len, base_embed = 0, False
    try:
        tok_base = clip.tokenize(user_q, llama_template=chat_tmpl)
        base_len, base_embed = _inspect_clip_bound_tokens(tok_base)
    except Exception:
        pass

    tokens = None
    full_pic_r = chat_tmpl.replace("{}", f"Picture 1: <|vision_start|><|image_pad|><|vision_end|>\n{user_q}")
    full_raw_r = chat_tmpl.replace("{}", f"<|vision_start|><|image_pad|><|vision_end|>\n{user_q}")
    full_plain_r = chat_tmpl.replace("{}", user_q)
    candidates = [
        (f"Picture 1: <|vision_start|><|image_pad|><|vision_end|>\n{user_q}", {"images": [vl_img_4d], "llama_template": chat_tmpl}),
        (f"<|vision_start|><|image_pad|><|vision_end|>\n{user_q}", {"images": [vl_img_4d], "llama_template": chat_tmpl}),
        (f"<image1>\n{user_q}", {"images": [vl_img_4d], "llama_template": chat_tmpl}),
        (full_pic_r, {"images": [vl_img_4d], "skip_template": True, "thinking": False}),
        (full_raw_r, {"images": [vl_img_4d], "skip_template": True, "thinking": False}),
        (full_plain_r, {"images": [vl_img_4d], "skip_template": True, "thinking": False}),
        (full_pic_r, {"image": vl_img_4d[0], "skip_template": True, "thinking": False}),
        (f"Picture 1: <|vision_start|><|image_pad|><|vision_end|>\n{user_q}", {"images": [vl_img_4d.movedim(-1, 1)], "llama_template": chat_tmpl}),
        (f"Picture 1: <|vision_start|><|image_pad|><|vision_end|>\n{user_q}", {"images": [vl_img_4d[0]], "llama_template": chat_tmpl}),
    ]
    try:
        tok_sig = inspect.signature(clip.tokenize)
        tok_has_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in tok_sig.parameters.values())
        tok_params = set(tok_sig.parameters.keys())
    except Exception:
        tok_has_var, tok_params = True, set()
    for cand_prompt, cand_kw in candidates:
        try:
            eff_kw = dict(cand_kw) if tok_has_var else {k: v for k, v in cand_kw.items() if k in tok_params}
            if "images" not in eff_kw and "image" not in eff_kw:
                continue
            cand_tok = clip.tokenize(cand_prompt, **eff_kw)
            c_len, c_embed = _inspect_clip_bound_tokens(cand_tok)
            if (c_embed and not base_embed) or (c_len >= base_len + 16):
                tokens = cand_tok
                break
        except Exception:
            continue

    if tokens is None:
        return "", ""

    gen_kwargs = {
        "do_sample": False,
        "max_length": 48,
        "temperature": 0.0,
        "top_p": 0.9,
        "seed": int(seed) & 0x7FFFFFFF,
    }
    try:
        gen_sig = inspect.signature(clip.generate)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in gen_sig.parameters.values())
        if not has_var_kw:
            gen_kwargs = {k: v for k, v in gen_kwargs.items() if k in gen_sig.parameters}
        gen_ids = clip.generate(tokens, **gen_kwargs)
    except Exception:
        try:
            gen_ids = clip.generate(tokens, do_sample=False, max_length=48)
        except Exception:
            return "", ""

    try:
        dec_sig = inspect.signature(clip.decode)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in dec_sig.parameters.values())
        if has_var_kw or "skip_special_tokens" in dec_sig.parameters:
            decoded = clip.decode(gen_ids, skip_special_tokens=True)
        else:
            decoded = clip.decode(gen_ids)
    except Exception:
        return "", ""

    return _parse_vlm_remove_reply(decoded)


def _opencv_detect_boundary_crossing_fg(
    crop_rgb_u8: np.ndarray,
    cluster_items: list,
    cx1: int,
    cy1: int,
    cw: int,
    ch: int,
) -> bool:
    """Fast (~5ms) OpenCV fallback when VLM is unavailable: checks whether a distinct foreground
    structure (e.g. legs/ankles/neck/torso against a cleaner background) crosses continuously from
    outside the BBox into the BBox across its top edge, meaning destructive full-box preclear
    would amputate an attached body part."""
    crop_h, crop_w = crop_rgb_u8.shape[:2]
    if crop_h < 24 or crop_w < 24 or not cluster_items:
        return False

    img_f = crop_rgb_u8.astype(np.float32)
    # Estimate dominant outer background color from the crop's left/right/top outer border strips
    m = max(3, min(12, min(crop_h, crop_w) // 16))
    border_pix = np.concatenate(
        [
            img_f[:m, :, :].reshape(-1, 3),
            img_f[:, :m, :].reshape(-1, 3),
            img_f[:, crop_w - m :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border_pix, axis=0)
    bg_mad = float(np.median(np.abs(border_pix - bg_med)))
    fg_thr = max(24.0, bg_mad * 3.5 + 16.0)

    for it in cluster_items:
        bb = it["bb"]
        x1 = max(0, min(crop_w - 2, int(round(float(bb.get("x", 0.0)) * cw)) - cx1))
        y1 = max(0, min(crop_h - 2, int(round(float(bb.get("y", 0.0)) * ch)) - cy1))
        x2 = max(x1 + 2, min(crop_w, int(round((float(bb.get("x", 0.0)) + float(bb.get("w", 0.0))) * cw)) - cx1))
        y2 = max(y1 + 2, min(crop_h, int(round((float(bb.get("y", 0.0)) + float(bb.get("h", 0.0))) * ch)) - cy1))
        if (x2 - x1) < 12 or (y2 - y1) < 12:
            continue

        # Check top-edge continuity (classic case: legs/neck/torso entering a shoe/collar/waist BBox)
        if y1 >= 6 and (y2 - y1) >= 8:
            strip_out = img_f[max(0, y1 - 5) : y1, x1:x2]
            strip_in = img_f[y1 : min(crop_h, y1 + 5), x1:x2]
            if strip_out.size > 0 and strip_in.size > 0:
                col_out = np.mean(strip_out, axis=0)  # [W_box, 3]
                col_in = np.mean(strip_in, axis=0)
                fg_out = np.mean(np.abs(col_out - bg_med), axis=-1) > fg_thr
                fg_in = np.mean(np.abs(col_in - bg_med), axis=-1) > fg_thr
                similar_col = np.mean(np.abs(col_out - col_in), axis=-1) < max(36.0, fg_thr * 1.4)
                crossing = fg_out & fg_in & similar_col
                cross_ratio = float(np.mean(crossing))
                # Distinct limbs/body entering from above (between 3% and 65% of box width, with clean bg elsewhere)
                if 0.03 <= cross_ratio <= 0.65 and float(np.mean(~fg_out)) >= 0.30:
                    return True
    return False


def detect_remove_target_auto(
    clip,
    full_rgb_u8: np.ndarray,
    cluster: dict,
    cw: int,
    ch: int,
    seed: int = 42,
) -> dict:
    """Automatically detect what is inside a blank-prompt Remove BBox using:
    1) Connected VLM CLIP (15-token greedy classification -> TARGET + KIND: worn/standalone),
    2) Fast OpenCV boundary-crossing fallback when VLM is unavailable.
    Returns dict: {target, kind, source, is_footwear, is_wearable}."""
    default_res = {
        "target": "",
        "kind": "standalone",
        "source": "none",
        "is_footwear": False,
        "is_wearable": False,
    }
    if full_rgb_u8 is None or not cluster or not cluster.get("items"):
        return default_res

    # Build a context crop that includes upper body when BBox sits in the lower half
    uy1 = float(cluster.get("uy1", 0.0))
    probe_expand_top = uy1 >= 0.48
    _, _, _, _, px1, py1, px2, py2 = compute_cluster_crop_rect(
        cluster, cw, ch, is_remove=True, expand_top_full=probe_expand_top
    )
    probe_rgb = full_rgb_u8[py1:py2, px1:px2].copy()
    ph, pw = probe_rgb.shape[:2]
    if ph < 8 or pw < 8:
        return default_res

    # Cache lookup by thumbnail hash + box coords + clip identity
    thumb = cv2.resize(probe_rgb, (32, 32), interpolation=cv2.INTER_AREA)
    img_sig = hashlib.sha1(thumb.tobytes()).hexdigest()[:12]
    box_sig = tuple(
        (
            round(float(it["bb"].get("x", 0.0)), 3),
            round(float(it["bb"].get("y", 0.0)), 3),
            round(float(it["bb"].get("w", 0.0)), 3),
            round(float(it["bb"].get("h", 0.0)), 3),
        )
        for it in cluster["items"]
    )
    cache_key = (id(clip) if clip is not None else 0, img_sig, box_sig)
    if cache_key in _REMOVE_TARGET_VL_CACHE:
        return dict(_REMOVE_TARGET_VL_CACHE[cache_key])

    # 1) Try connected VLM CLIP on a red-box annotated probe crop
    marked = probe_rgb.copy()
    lw = max(2, int(round(min(pw, ph) * 0.004)))
    for it in cluster["items"]:
        bb = it["bb"]
        rx1 = max(0, min(pw - 2, int(round(float(bb.get("x", 0.0)) * cw)) - px1))
        ry1 = max(0, min(ph - 2, int(round(float(bb.get("y", 0.0)) * ch)) - py1))
        rx2 = max(rx1 + 2, min(pw - 1, int(round((float(bb.get("x", 0.0)) + float(bb.get("w", 0.0))) * cw)) - px1))
        ry2 = max(ry1 + 2, min(ph - 1, int(round((float(bb.get("y", 0.0)) + float(bb.get("h", 0.0))) * ch)) - py1))
        cv2.rectangle(marked, (rx1, ry1), (rx2, ry2), (239, 68, 68), lw)

    target, kind = _vlm_detect_remove_target(clip, marked, seed=seed)
    if target:
        is_fw = is_footwear_remove_target(target)
        is_wr = (kind == "worn") or is_wearable_remove_target(target) or is_fw
        res = {
            "target": target,
            "kind": "worn" if is_wr else "standalone",
            "source": "vlm",
            "is_footwear": is_fw,
            "is_wearable": is_wr,
        }
        if len(_REMOVE_TARGET_VL_CACHE) >= 32:
            _REMOVE_TARGET_VL_CACHE.clear()
        _REMOVE_TARGET_VL_CACHE[cache_key] = dict(res)
        return res

    # 2) OpenCV boundary-crossing fallback
    crosses = _opencv_detect_boundary_crossing_fg(probe_rgb, cluster["items"], px1, py1, cw, ch)
    if crosses:
        res = {
            "target": "",
            "kind": "worn",
            "source": "opencv_boundary",
            "is_footwear": False,
            "is_wearable": True,
        }
    else:
        res = {
            "target": "",
            "kind": "standalone",
            "source": "opencv_standalone",
            "is_footwear": False,
            "is_wearable": False,
        }
    if len(_REMOVE_TARGET_VL_CACHE) >= 32:
        _REMOVE_TARGET_VL_CACHE.clear()
    _REMOVE_TARGET_VL_CACHE[cache_key] = dict(res)
    return res


def compute_crop_work_dims(
    crop_w: int,
    crop_h: int,
    is_draft: bool,
    enc_resolution: int,
    multiple: int = 16,
    min_long_override: int = 0,
):
    ar = float(crop_w) / float(max(1, crop_h))
    if is_draft:
        target_long = min(640, max(256, max(crop_w, crop_h)))
    else:
        base_long = min(2048, max(768, max(crop_w, crop_h), int(round(enc_resolution * 0.68))))
        target_long = max(base_long, int(min_long_override or 0))

    mult = max(16, int(multiple or 16))
    if ar >= 1.0:
        work_w = snap_dim(target_long, mult, 256, 4096)
        work_h = snap_dim(int(round(work_w / ar)), mult, 256, 4096)
    else:
        work_h = snap_dim(target_long, mult, 256, 4096)
        work_w = snap_dim(int(round(work_h * ar)), mult, 256, 4096)
    return work_w, work_h


def build_t2i_cluster_edit_prompt(
    cluster_items: list,
    cx1: int,
    cy1: int,
    cx2: int,
    cy2: int,
    cw: int,
    ch: int,
    scene_text: str,
    external_socket_refs: list,
    draw_boxes: bool = True,
    ref_tag_fn=None,
):
    ref_tag_fn = ref_tag_fn or default_ref_tag
    primary_tag = ref_tag_fn(1)
    crop_w = max(1, cx2 - cx1)
    crop_h = max(1, cy2 - cy1)

    rel_bboxes = []
    extra_imgs = []
    ref_rel_to_tag = {}
    ext_refs_added = False
    ext_tag_offset = 0

    item_lines = []
    primary_cname = "colored"

    for local_idx, it in enumerate(cluster_items):
        bb = it["bb"]
        bx1 = max(0, min(cw, int(round(float(bb.get("x", 0.0)) * cw))))
        by1 = max(0, min(ch, int(round(float(bb.get("y", 0.0)) * ch))))
        bx2 = max(bx1 + 1, min(cw, int(round((float(bb.get("x", 0.0)) + float(bb.get("w", 0.0))) * cw))))
        by2 = max(by1 + 1, min(ch, int(round((float(bb.get("y", 0.0)) + float(bb.get("h", 0.0))) * ch))))

        rx = max(0.0, min(0.99, (bx1 - cx1) / float(crop_w)))
        ry = max(0.0, min(0.99, (by1 - cy1) / float(crop_h)))
        rw = max(0.01, min(1.0 - rx, (bx2 - bx1) / float(crop_w)))
        rh = max(0.01, min(1.0 - ry, (by2 - by1) / float(crop_h)))

        color_hex = str(bb.get("color") or "#ef4444").lower()
        if local_idx > 0 and color_hex == str(cluster_items[0]["bb"].get("color") or "#ef4444").lower():
            alt_colors = ["#eab308", "#06b6d4", "#ec4899", "#22c55e"]
            color_hex = alt_colors[(local_idx - 1) % len(alt_colors)]
        cname = COLOR_NAME_MAP.get(color_hex, "colored")
        if local_idx == 0:
            primary_cname = cname

        rel_bboxes.append({
            "x": rx,
            "y": ry,
            "w": rw,
            "h": rh,
            "color": color_hex,
            "visible": True,
            "_label": f"#{local_idx + 1}",
        })

        rx1_pct = int(round(rx * 100))
        ry1_pct = int(round(ry * 100))
        rx2_pct = int(round((rx + rw) * 100))
        ry2_pct = int(round((ry + rh) * 100))

        ref_t = it.get("ref_t")
        ref_rel = it.get("ref_rel") or f"__mem_{local_idx}"
        tr_p = str(it.get("prompt") or "").strip()

        ref_tag = ""
        if ref_t is not None:
            if ref_rel in ref_rel_to_tag:
                ref_tag = ref_rel_to_tag[ref_rel]
            else:
                extra_imgs.append(ref_t)
                ref_tag = ref_tag_fn(len(extra_imgs) + 1)
                ref_rel_to_tag[ref_rel] = ref_tag
        elif tr_p and external_socket_refs and re.search(r"<image\d+>", tr_p, flags=re.IGNORECASE):
            if not ext_refs_added:
                ext_tag_offset = len(extra_imgs) + 1
                extra_imgs.extend(external_socket_refs)
                ext_refs_added = True
            tr_p = re.sub(
                r"<image(\d+)>",
                lambda m: ref_tag_fn(max(1, int(m.group(1))) + ext_tag_offset),
                tr_p,
                flags=re.IGNORECASE,
            )

        px_w = max(1, bx2 - bx1)
        px_h = max(1, by2 - by1)
        is_portrait_box = (px_h / float(px_w)) >= 1.35

        box_ref_str = (
            f"{cname} box #{local_idx + 1} (x:{rx1_pct}%-{rx2_pct}%, y:{ry1_pct}%-{ry2_pct}%)"
            if draw_boxes
            else f"region #{local_idx + 1} (x:{rx1_pct}%-{rx2_pct}%, y:{ry1_pct}%-{ry2_pct}%)"
        )
        short_box = f"{cname} box #{local_idx + 1}" if draw_boxes else f"region #{local_idx + 1}"

        if local_idx == 0:
            if ref_tag:
                if tr_p:
                    if is_portrait_box:
                        item_lines.append(
                            f"- Inside {box_ref_str}: show the single full-body subject from {ref_tag} ACTIVELY {tr_p} "
                            f"(expressive dynamic pose, limbs, and motion for '{tr_p}' — do NOT copy the stiff neutral standing pose from {ref_tag}). "
                            f"Scale the entire body from top of head (near the top edge of {short_box}) to feet "
                            f"(near the bottom edge of {short_box}) so the whole figure fits completely inside {short_box} "
                            f"without cropping the legs and without extending below {short_box}."
                        )
                    else:
                        item_lines.append(
                            f"- Inside {box_ref_str}: show the single subject from {ref_tag} ACTIVELY {tr_p} "
                            f"(dynamic pose and action for '{tr_p}' — do NOT copy the static neutral pose from {ref_tag}), "
                            f"scaled to fit completely inside {short_box} from top edge to bottom edge without extending outside."
                        )
                elif is_portrait_box:
                    item_lines.append(
                        f"- Inside {box_ref_str}: place the single full-body subject from {ref_tag}, "
                        f"scaled so the entire body from top of head (near the top edge of {short_box}) to feet "
                        f"(at the bottom edge of {short_box}) fits completely inside {short_box} "
                        f"without cropping the legs and without extending below {short_box}."
                    )
                else:
                    item_lines.append(
                        f"- Inside {box_ref_str}: place the single subject from {ref_tag}, "
                        f"scaled to fit completely inside {short_box} from top edge to bottom edge without extending outside."
                    )
            else:
                item_lines.append(
                    f"- Inside {box_ref_str}: generate {tr_p}, scaled to fit completely inside {short_box} "
                    f"from top edge to bottom edge without extending outside."
                )
        else:
            primary_short = f"{primary_cname} box #1" if draw_boxes else "region #1"
            if ref_tag:
                extra_clause = f" ({tr_p})" if tr_p else ""
                item_lines.append(
                    f"- Inside overlapping {box_ref_str}: place the single subject/item from {ref_tag}{extra_clause}, "
                    f"scaled to {short_box} and naturally held, worn, or interacting with the subject in {primary_short}."
                )
            else:
                item_lines.append(
                    f"- Inside overlapping {box_ref_str}: add {tr_p}, scaled to {short_box} and naturally "
                    f"combined or interacting with the subject in {primary_short}."
                )

    scene_clause = f" ({scene_text})" if scene_text else ""
    box_cleanup = (
        " Completely remove all colored bounding box outlines and number labels in the final image."
        if draw_boxes
        else ""
    )
    has_ref = len(extra_imgs) > 0
    has_action_prompt = any(bool(str(it.get("prompt") or "").strip()) for it in cluster_items)
    pose_rule = (
        "Strictly follow the requested pose, motion, and orientation while faithfully preserving the exact visual appearance, shape, colors, and details from the reference image (never turn non-human objects/animals into humans, and if the reference is a multi-view turnaround sheet, render only one single instance in the requested pose). "
        if (has_ref and has_action_prompt)
        else ""
    )
    ref_extract = (
        "Extract only the single subject from each reference image (ignoring any white background or multi-view "
        "character-sheet turnaround layout). " + pose_rule
        if has_ref
        else ""
    )
    prompt = (
        f"In {primary_tag}, place the specified subject(s) strictly inside the marked region(s) while keeping the "
        f"surrounding background scene{scene_clause} completely unchanged:\n"
        + "\n".join(item_lines)
        + f"\n{ref_extract}Render every subject completely solid and opaque with natural lighting, perspective, "
        f"and ground contact shadow matching {primary_tag}.{box_cleanup}"
    )
    return rel_bboxes, extra_imgs, prompt


def _estimate_crop_ecc_matrix(
    orig_crop_f32: np.ndarray,
    gen_crop_f32: np.ndarray,
    unmasked_bin: np.ndarray,
):
    """Estimate sub-pixel Translation + Clamped-Scale (shear-free, rotation-free) ECC
    inverse-map affine matrix (2x3) on the unmasked context outside the BBox.
    Returns (w_full_2x3_or_None, mae_before, mae_after, desc)."""
    crop_h, crop_w = orig_crop_f32.shape[:2]
    if crop_h < 24 or crop_w < 24:
        return None, 0.0, 0.0, ""
    unmasked_frac = float(unmasked_bin.mean())
    if unmasked_frac < 0.08:
        return None, 0.0, 0.0, ""

    try:
        scale_ecc = min(1.0, 416.0 / float(max(crop_w, crop_h)))
        ew = max(32, int(round(crop_w * scale_ecc)))
        eh = max(32, int(round(crop_h * scale_ecc)))
        sx = float(ew) / float(crop_w)
        sy = float(eh) / float(crop_h)

        orig_g = cv2.cvtColor(np.clip(orig_crop_f32, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        gen_g = cv2.cvtColor(np.clip(gen_crop_f32, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        if ew != crop_w or eh != crop_h:
            orig_s = cv2.resize(orig_g, (ew, eh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            gen_s = cv2.resize(gen_g, (ew, eh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            umask_s = (
                cv2.resize(unmasked_bin.astype(np.uint8) * 255, (ew, eh), interpolation=cv2.INTER_NEAREST) > 127
            ).astype(np.uint8) * 255
        else:
            orig_s = orig_g.astype(np.float32) / 255.0
            gen_s = gen_g.astype(np.float32) / 255.0
            umask_s = unmasked_bin.astype(np.uint8) * 255

        k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        umask_s = cv2.erode(umask_s, k_er, iterations=1)
        if int((umask_s > 0).sum()) < 80:
            return None, 0.0, 0.0, ""

        mae_before = float(np.mean(np.abs(gen_crop_f32[unmasked_bin] - orig_crop_f32[unmasked_bin])))
        best_mat = None
        best_mae = mae_before
        best_desc = ""

        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-4)
        max_shift_small = max(10.0, min(ew, eh) * 0.06)

        # Pass 1: Pure Translation ECC
        w_tr = np.eye(2, 3, dtype=np.float32)
        try:
            cv2.findTransformECC(
                orig_s, gen_s, w_tr, cv2.MOTION_TRANSLATION, criteria, inputMask=umask_s, gaussFiltSize=5
            )
            if abs(float(w_tr[0, 2])) <= max_shift_small and abs(float(w_tr[1, 2])) <= max_shift_small:
                w_full = np.eye(2, 3, dtype=np.float32)
                w_full[0, 2] = float(w_tr[0, 2]) / sx
                w_full[1, 2] = float(w_tr[1, 2]) / sy
                if math.hypot(float(w_full[0, 2]), float(w_full[1, 2])) >= 0.12:
                    cand_tr = cv2.warpAffine(
                        gen_crop_f32, w_full, (crop_w, crop_h),
                        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
                    )
                    mae_tr = float(np.mean(np.abs(cand_tr[unmasked_bin] - orig_crop_f32[unmasked_bin])))
                    if mae_tr < best_mae - 0.05:
                        best_mae = mae_tr
                        best_mat = w_full
                        best_desc = f"translation shift=({w_full[0,2]:+.2f}px, {w_full[1,2]:+.2f}px)"
        except Exception:
            w_tr = np.eye(2, 3, dtype=np.float32)

        # Pass 2: Zero-shear, zero-rotation Scale + Translation refinement (captures 1/16 VAE slight radial zoom drift)
        try:
            w_af = w_tr.copy()
            cv2.findTransformECC(
                orig_s, gen_s, w_af, cv2.MOTION_AFFINE, criteria, inputMask=umask_s, gaussFiltSize=5
            )
            a00, a01, a10, a11 = float(w_af[0, 0]), float(w_af[0, 1]), float(w_af[1, 0]), float(w_af[1, 1])
            if abs(a01) < 0.015 and abs(a10) < 0.015 and 0.982 <= a00 <= 1.018 and 0.982 <= a11 <= 1.018:
                if abs(float(w_af[0, 2])) <= max_shift_small * 1.3 and abs(float(w_af[1, 2])) <= max_shift_small * 1.3:
                    w_st = np.array([
                        [a00, 0.0, float(w_af[0, 2]) / sx],
                        [0.0, a11, float(w_af[1, 2]) / sy],
                    ], dtype=np.float32)
                    cand_st = cv2.warpAffine(
                        gen_crop_f32, w_st, (crop_w, crop_h),
                        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
                    )
                    mae_st = float(np.mean(np.abs(cand_st[unmasked_bin] - orig_crop_f32[unmasked_bin])))
                    if mae_st < best_mae - 0.04:
                        best_mae = mae_st
                        best_mat = w_st
                        best_desc = f"scale+trans scale=({a00:.4f},{a11:.4f}) shift=({w_st[0,2]:+.2f}px,{w_st[1,2]:+.2f}px)"
        except Exception:
            pass

        return best_mat, mae_before, best_mae, best_desc
    except Exception as e:
        print(f"[ComfyUI-jvXimage-editor] Crop ECC alignment skipped: {e}")
    return None, 0.0, 0.0, ""




def _estimate_nonrigid_boundary_flow_field(
    orig_crop_f32: np.ndarray,
    gen_crop_f32: np.ndarray,
    core_f32: np.ndarray,
):
    """Estimate Dirichlet-boundary Harmonic Optical Flow displacement field (dx_full, dy_full)
    on the unmasked context outside `core`. Returns (dx_full, dy_full, p90_disp, mae_before, mae_after) or None."""
    crop_h, crop_w = orig_crop_f32.shape[:2]
    if crop_h < 32 or crop_w < 32:
        return None

    k_excl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    unmasked = (cv2.dilate(core_f32, k_excl, iterations=1) < 0.05)
    if float(unmasked.mean()) < 0.08:
        return None

    try:
        scale = min(1.0, 384.0 / float(max(crop_w, crop_h)))
        sw = max(32, int(round(crop_w * scale)))
        sh = max(32, int(round(crop_h * scale)))
        sx = float(crop_w) / float(sw)
        sy = float(crop_h) / float(sh)

        orig_g = cv2.cvtColor(np.clip(orig_crop_f32, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        gen_g = cv2.cvtColor(np.clip(gen_crop_f32, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        # Mask interior `core` with `orig_g` during flow computation so newly added subjects
        # cannot pull or corrupt optical flow windows near the BBox boundary.
        gen_g_clean = np.where(core_f32 > 0.5, orig_g, gen_g)

        if sw != crop_w or sh != crop_h:
            o_s = cv2.resize(orig_g, (sw, sh), interpolation=cv2.INTER_AREA)
            g_s = cv2.resize(gen_g_clean, (sw, sh), interpolation=cv2.INTER_AREA)
            u_s = (cv2.resize(unmasked.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127)
        else:
            o_s, g_s, u_s = orig_g, gen_g_clean, unmasked

        # Step back 4px from the core edge for anchor sampling so the artificial `core` seam never biases flow
        k_anchor_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        u_anchor = (cv2.erode(u_s.astype(np.uint8) * 255, k_anchor_er, iterations=1) > 127)
        if int(u_anchor.sum()) < 48:
            u_anchor = u_s

        try:
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            dis.setFinestScale(1)
            flow = dis.calc(o_s, g_s, None)
        except Exception:
            flow = cv2.calcOpticalFlowFarneback(
                o_s, g_s, None,
                pyr_scale=0.5, levels=4, winsize=13, iterations=5, poly_n=5, poly_sigma=1.1,
                flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN,
            )

        max_disp_full = min(12.0, max(6.0, min(crop_w, crop_h) * 0.03))
        fx = np.clip(flow[:, :, 0], -max_disp_full / sx, max_disp_full / sx).astype(np.float32)
        fy = np.clip(flow[:, :, 1], -max_disp_full / sy, max_disp_full / sy).astype(np.float32)

        # Anchor `fx` ONLY on vertical edges (|gx|) and `fy` ONLY on horizontal edges (|gy|)
        gx = cv2.Sobel(o_s.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(o_s.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        wx_edge = np.where(np.abs(gx) > 14.0, np.clip((np.abs(gx) - 14.0) / 36.0, 0.0, 1.0), 0.0).astype(np.float32)
        wy_edge = np.where(np.abs(gy) > 14.0, np.clip((np.abs(gy) - 14.0) / 36.0, 0.0, 1.0), 0.0).astype(np.float32)

        grid_x, grid_y = np.meshgrid(np.arange(sw, dtype=np.float32), np.arange(sh, dtype=np.float32))
        g_warp_s = cv2.remap(
            g_s.astype(np.float32),
            grid_x + fx,
            grid_y + fy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        err_before = np.abs(g_s.astype(np.float32) - o_s.astype(np.float32))
        err_after = np.abs(g_warp_s - o_s.astype(np.float32))
        good_flow = (err_after <= err_before + 1.5) & (err_after < 20.0)

        wx = (u_anchor & good_flow).astype(np.float32) * wx_edge
        wy = (u_anchor & good_flow).astype(np.float32) * wy_edge
        if float(wx.sum()) + float(wy.sum()) < 8.0:
            return None

        def _harmonic_solve(f_obs: np.ndarray, w_obs: np.ndarray) -> np.ndarray:
            if float(w_obs.sum()) < 4.0:
                return np.zeros_like(f_obs)
            sig0 = max(12.0, min(sw, sh) * 0.18)
            den0 = cv2.GaussianBlur(w_obs, (0, 0), sig0, borderType=cv2.BORDER_REPLICATE) + 1e-6
            u = cv2.GaussianBlur(f_obs * w_obs, (0, 0), sig0, borderType=cv2.BORDER_REPLICATE) / den0
            anchor = np.clip(w_obs * 2.5, 0.0, 1.0)
            for sig, n_it in ((10.0, 8), (5.0, 8), (2.5, 6)):
                for _ in range(n_it):
                    u = cv2.GaussianBlur(u, (0, 0), sig, borderType=cv2.BORDER_REPLICATE)
                    u = u * (1.0 - anchor) + f_obs * anchor
            return cv2.GaussianBlur(u, (0, 0), 2.0, borderType=cv2.BORDER_REPLICATE)

        fx_s = _harmonic_solve(fx, wx)
        fy_s = _harmonic_solve(fy, wy)

        dx_full = cv2.resize(fx_s, (crop_w, crop_h), interpolation=cv2.INTER_CUBIC) * sx
        dy_full = cv2.resize(fy_s, (crop_w, crop_h), interpolation=cv2.INTER_CUBIC) * sy

        p90_disp = float(np.percentile(np.hypot(dx_full, dy_full), 90))
        if p90_disp < 0.18:
            return None

        mx, my = np.meshgrid(np.arange(crop_w, dtype=np.float32), np.arange(crop_h, dtype=np.float32))
        cand_gen = cv2.remap(
            gen_crop_f32,
            (mx + dx_full).astype(np.float32),
            (my + dy_full).astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        mae_before = float(np.mean(np.abs(gen_crop_f32[unmasked] - orig_crop_f32[unmasked])))
        mae_after = float(np.mean(np.abs(cand_gen[unmasked] - orig_crop_f32[unmasked])))
        if mae_after < mae_before - 0.05:
            return dx_full, dy_full, p90_disp, mae_before, mae_after
    except Exception as e:
        print(f"[ComfyUI-jvXimage-editor] Crop Harmonic Flow skipped: {e}")
    return None




def stitch_cluster_crop_onto_canvas(
    working_rgb_u8: np.ndarray,
    gen_crop_rgb_u8: np.ndarray,
    cluster_items: list,
    cx1: int,
    cy1: int,
    cx2: int,
    cy2: int,
    feather_px: int = 8,
    prev_fg_core_mask: np.ndarray = None,
    restrict_halo_to_band: bool = False,
    strict_outside_lock: bool = False,
):
    """Zero-Hole Boundary-Locked Stitcher (v1.1.22 Sharpness-Preserving Single-Pass Edition):
    1) Estimates rigid + clamped-scale ECC matrix AND Dirichlet Harmonic Optical Flow field,
       then composes both into a SINGLE cv2.remap(..., INTER_LANCZOS4) pass (eliminates double
       resampling blur on fine textures like marmot fur, hair, and guitar strings; 0 passes if aligned).
    2) Spatially-varying boundary illumination/tone matching on the immediate outer ring.
    3) Guaranteed 1.0 alpha inside `core` with box-size-proportional perimeter relaxation
       (skipped on small boxes < 96px and sensitive fur/paw edge protection).
    4) Subject-protected 2-band multi-band blending: wide low-frequency feathering on empty
       wall/under-desk/floor borders (zero visible seam) while locking alpha_lo=1.0 on foreground
       subjects near box edges (zero background washout halo on marmot fur/paws)."""
    ch, cw = working_rgb_u8.shape[:2]
    crop_h, crop_w = cy2 - cy1, cx2 - cx1
    if crop_h <= 1 or crop_w <= 1:
        return working_rgb_u8, prev_fg_core_mask

    orig_crop = working_rgb_u8[cy1:cy2, cx1:cx2].astype(np.float32)
    gen_crop = gen_crop_rgb_u8.astype(np.float32)

    is_remove_only = bool(cluster_items) and all(
        str(it["bb"].get("action") or "edit").strip().lower() in ("remove", "delete", "del")
        for it in cluster_items
    )
    is_replace_any = any(
        str(it["bb"].get("action") or "edit").strip().lower() == "replace"
        for it in (cluster_items or [])
    )

    core = np.zeros((crop_h, crop_w), dtype=np.float32)
    for it in cluster_items:
        bb = it["bb"]
        x1 = max(0, min(crop_w, int(round(float(bb.get("x", 0.0)) * cw)) - cx1))
        y1 = max(0, min(crop_h, int(round(float(bb.get("y", 0.0)) * ch)) - cy1))
        x2 = max(0, min(crop_w, int(round((float(bb.get("x", 0.0)) + float(bb.get("w", 0.0))) * cw)) - cx1))
        y2 = max(0, min(crop_h, int(round((float(bb.get("y", 0.0)) + float(bb.get("h", 0.0))) * ch)) - cy1))
        if x2 > x1 and y2 > y1:
            core[y1:y2, x1:x2] = 1.0

    # 1) Estimate ECC matrix (global translation + clamped scale) outside the BBox
    k_excl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    unmasked_for_ecc = (cv2.dilate(core, k_excl, iterations=1) < 0.05)
    w_ecc, ecc_mae_b, ecc_mae_a, ecc_desc = _estimate_crop_ecc_matrix(orig_crop, gen_crop, unmasked_for_ecc)

    if w_ecc is not None:
        print(
            f"[ComfyUI-jvXimage-editor] Crop ECC aligned ({ecc_desc}): "
            f"unmasked MAE {ecc_mae_b:.2f} -> {ecc_mae_a:.2f}"
        )
        gen_for_flow = cv2.warpAffine(
            gen_crop, w_ecc, (crop_w, crop_h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
        )
    else:
        gen_for_flow = gen_crop

    # 2) Estimate non-rigid Dirichlet Harmonic Optical Flow residual on top of ECC
    flow_res = _estimate_nonrigid_boundary_flow_field(orig_crop, gen_for_flow, core)

    # Apply ECC + Flow in ONE SINGLE Lanczos-4 remap pass directly from untouched `gen_crop`
    # (0 resampling passes if neither ECC nor Flow triggered -> maximum fur/hair sharpness!)
    if w_ecc is not None or flow_res is not None:
        mx, my = np.meshgrid(np.arange(crop_w, dtype=np.float32), np.arange(crop_h, dtype=np.float32))
        if flow_res is not None:
            dx_full, dy_full, p90_disp, f_mae_b, f_mae_a = flow_res
            print(
                f"[ComfyUI-jvXimage-editor] Crop Harmonic Flow aligned: "
                f"unmasked MAE {f_mae_b:.2f} -> {f_mae_a:.2f} (p90 disp={p90_disp:.2f}px)"
            )
            qx = mx + dx_full
            qy = my + dy_full
        else:
            qx = mx
            qy = my

        if w_ecc is not None:
            map_x = (w_ecc[0, 0] * qx + w_ecc[0, 1] * qy + w_ecc[0, 2]).astype(np.float32)
            map_y = (w_ecc[1, 0] * qx + w_ecc[1, 1] * qy + w_ecc[1, 2]).astype(np.float32)
        else:
            map_x = qx.astype(np.float32)
            map_y = qy.astype(np.float32)

        gen_crop = np.clip(
            cv2.remap(
                gen_crop,
                map_x,
                map_y,
                interpolation=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REPLICATE,
            ),
            0.0,
            255.0,
        ).astype(np.float32)

    # 3) Build smooth, zero-hole core stitch mask (guaranteed 1.0 inside the drawn BBox)
    ys_box, xs_box = np.where(core > 0.5)
    box_h_px = int(ys_box.max() - ys_box.min() + 1) if len(ys_box) else crop_h
    box_w_px = int(xs_box.max() - xs_box.min() + 1) if len(xs_box) else crop_w
    min_box_side = max(16, min(box_w_px, box_h_px))
    eff_feath = max(3, min(int(feather_px), max(4, int(round(min_box_side * 0.06)))))

    dil_px = max(2, min(4, eff_feath // 2 + 1))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_px * 2 + 1, dil_px * 2 + 1))
    core_dil = cv2.dilate(core, k_dil, iterations=1)
    k_blur = max(7, (min(12, eff_feath) * 2) | 1)
    if k_blur % 2 == 0:
        k_blur += 1
    core_soft = cv2.GaussianBlur(core_dil, (k_blur, k_blur), 0, borderType=cv2.BORDER_REPLICATE)
    core_soft = np.maximum(core_soft, core)

    # 4) Spatially-Varying Boundary Illumination/Tone Matching (cancels local wall/under-desk/floor VAE bias!)
    ring_w = max(10, min(26, int(feather_px) + 10))
    k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_w * 2 + 1, ring_w * 2 + 1))
    outer_ring = (cv2.dilate(core_dil, k_ring, iterations=1) > 0.5) & (core_soft < 0.02)
    if int(outer_ring.sum()) >= 32:
        bias_obs = np.clip(orig_crop - gen_crop, -18.0, 18.0).astype(np.float32)
        w_ring = outer_ring.astype(np.float32)
        sig_b1 = max(16.0, min(64.0, float(min(crop_h, crop_w)) * 0.11))
        den_b1 = cv2.GaussianBlur(w_ring, (0, 0), sig_b1, borderType=cv2.BORDER_REPLICATE) + 1e-6
        sig_b2 = max(7.0, sig_b1 * 0.35)
        den_b2 = cv2.GaussianBlur(w_ring, (0, 0), sig_b2, borderType=cv2.BORDER_REPLICATE)
        b2_w = np.clip(den_b2 / 0.14, 0.0, 1.0)
        bias_field = np.zeros_like(gen_crop)
        for ch_i in range(3):
            bf1 = cv2.GaussianBlur(bias_obs[:, :, ch_i] * w_ring, (0, 0), sig_b1, borderType=cv2.BORDER_REPLICATE) / den_b1
            bf2 = cv2.GaussianBlur(bias_obs[:, :, ch_i] * w_ring, (0, 0), sig_b2, borderType=cv2.BORDER_REPLICATE) / (den_b2 + 1e-6)
            bias_field[:, :, ch_i] = bf2 * b2_w + bf1 * (1.0 - b2_w)
        bias_field = cv2.GaussianBlur(bias_field, (0, 0), 5.0, borderType=cv2.BORDER_REPLICATE)
        gen_crop = np.clip(gen_crop + np.clip(bias_field, -16.0, 16.0), 0.0, 255.0)
    else:
        perim = np.zeros((crop_h, crop_w), dtype=bool)
        bw_p = min(14, max(4, min(crop_h, crop_w) // 8))
        if cy1 > 0:
            perim[:bw_p, :] = True
        if cy2 < ch:
            perim[-bw_p:, :] = True
        if cx1 > 0:
            perim[:, :bw_p] = True
        if cx2 < cw:
            perim[:, -bw_p:] = True
        perim = perim & (core_soft < 0.02)
        if int(perim.sum()) >= 32:
            diff_med = np.median(orig_crop[perim] - gen_crop[perim], axis=0)
            shift = np.clip(diff_med, -10.0, 10.0).reshape(1, 1, 3)
            gen_crop = np.clip(gen_crop + shift * (1.0 - core_soft[:, :, None]), 0.0, 255.0)

    ys_c, xs_c = np.where(core > 0.5)
    left_avail = int(xs_c.min()) if len(xs_c) else 24
    right_avail = int(crop_w - 1 - xs_c.max()) if len(xs_c) else 24
    top_avail = int(ys_c.min()) if len(ys_c) else 24
    bot_avail = int(crop_h - 1 - ys_c.max()) if len(ys_c) else 24

    def _cosine_ramp(n_px: int) -> np.ndarray:
        if n_px <= 1:
            return np.ones((max(1, n_px),), dtype=np.float32)
        t = np.linspace(0.0, 1.0, n_px, dtype=np.float32)
        return 0.5 - 0.5 * np.cos(np.pi * t)

    env_x = np.ones((crop_w,), dtype=np.float32)
    env_y = np.ones((crop_h,), dtype=np.float32)
    if cx1 > 0 and left_avail > 2:
        r = max(4, min(40, int(left_avail * 0.65)))
        env_x[:r] = np.minimum(env_x[:r], _cosine_ramp(r))
    if cx2 < cw and right_avail > 2:
        r = max(4, min(40, int(right_avail * 0.65)))
        env_x[crop_w - r:] = np.minimum(env_x[crop_w - r:], _cosine_ramp(r)[::-1])
    if cy1 > 0 and top_avail > 2:
        r = max(4, min(36, int(top_avail * 0.65)))
        env_y[:r] = np.minimum(env_y[:r], _cosine_ramp(r))
    if cy2 < ch and bot_avail > 2:
        r = max(4, min(36, int(bot_avail * 0.65)))
        env_y[crop_h - r:] = np.minimum(env_y[crop_h - r:], _cosine_ramp(r)[::-1])

    envelope = env_y[:, None] * env_x[None, :]

    si_blur = None
    ring_p95 = 6.0
    if is_remove_only:
        # Allow a tight connected protrusion band (up to ~12px) outside `core` so protruding
        # object parts (e.g. animal ears or stand feet sticking slightly past the Remove box)
        # that the model cleanly erased are NOT pasted back from orig_crop.
        ext_rem_px = max(5, min(14, eff_feath + 5))
        k_ext_r = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ext_rem_px * 2 + 1, ext_rem_px * 2 + 1))
        outer_band_r = (cv2.dilate(core, k_ext_r, iterations=1) > 0.5) & (core < 0.5)
        k_si_r = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        si_rgb_r = np.mean(
            np.maximum(
                np.maximum(0.0, gen_crop - cv2.dilate(orig_crop, k_si_r)),
                np.maximum(0.0, cv2.erode(orig_crop, k_si_r) - gen_crop),
            ),
            axis=2,
        ).astype(np.float32)
        si_blur_r = cv2.GaussianBlur(si_rgb_r, (5, 5), 0, borderType=cv2.BORDER_REPLICATE)
        ring_p95_r = float(np.percentile(si_blur_r[outer_ring], 95)) if int(outer_ring.sum()) >= 32 else 6.0
        prot_thr_r = min(32.0, max(14.0, ring_p95_r * 1.9 + 6.0))
        prot_bin_r = ((si_blur_r > prot_thr_r) & outer_band_r).astype(np.uint8)
        prot_seed_r = np.maximum(prot_bin_r, (core > 0.5).astype(np.uint8))
        num_pr, pr_lbl = cv2.connectedComponents(prot_seed_r, connectivity=8)
        core_bool_r = (core > 0.5)
        prot_conn_r = np.zeros((crop_h, crop_w), dtype=np.float32)
        for pid in range(1, num_pr):
            pcm = (pr_lbl == pid)
            if np.any(pcm & core_bool_r):
                prot_conn_r[pcm] = 1.0
        prot_soft_r = cv2.GaussianBlur(prot_conn_r, (7, 7), 0, borderType=cv2.BORDER_REPLICATE)
        alpha = np.maximum(core_soft, prot_soft_r) * envelope
    else:
        # Additive-ONLY protrusion guard: NEVER carves holes inside `core_soft`, ONLY extends
        # smoothly by a few pixels outside `core` if a newly generated subject's hair/ear/foot
        # strongly protrudes past the drawn box boundary.
        ext_px = max(3, min(8, eff_feath)) if is_replace_any else max(4, min(12, eff_feath + 3))
        k_ext = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ext_px * 2 + 1, ext_px * 2 + 1))
        outer_band = (cv2.dilate(core, k_ext, iterations=1) > 0.5) & (core < 0.5)

        k_si = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        si_rgb = np.mean(
            np.maximum(
                np.maximum(0.0, gen_crop - cv2.dilate(orig_crop, k_si)),
                np.maximum(0.0, cv2.erode(orig_crop, k_si) - gen_crop),
            ),
            axis=2,
        ).astype(np.float32)
        si_blur = cv2.GaussianBlur(si_rgb, (5, 5), 0, borderType=cv2.BORDER_REPLICATE)

        if int(outer_ring.sum()) >= 32:
            ring_p95 = float(np.percentile(si_blur[outer_ring], 95))
        else:
            ring_p95 = 6.0
        prot_thr = min(38.0, max(18.0, ring_p95 * 2.2 + 8.0))

        prot_bin = ((si_blur > prot_thr) & outer_band).astype(np.uint8)
        prot_seed = np.maximum(prot_bin, (core > 0.5).astype(np.uint8))
        num_p, p_lbl = cv2.connectedComponents(prot_seed, connectivity=8)
        core_bool = (core > 0.5)
        prot_conn = np.zeros((crop_h, crop_w), dtype=np.float32)
        for pid in range(1, num_p):
            pcm = (p_lbl == pid)
            if np.any(pcm & core_bool):
                prot_conn[pcm] = 1.0
        prot_soft = cv2.GaussianBlur(prot_conn, (7, 7), 0, borderType=cv2.BORDER_REPLICATE)
        alpha = np.maximum(core_soft, prot_soft) * envelope

        # Box-size-proportional inward perimeter smoothing ONLY on empty wall/baseboard/floor edges
        # (skipped on small boxes < 96px and uses sensitive fur/paw protection threshold so thin fur never fades!)
        if min_box_side >= 96:
            in_strip_px = max(3, min(10, int(round(min_box_side * 0.032))))
            k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (in_strip_px * 2 + 1, in_strip_px * 2 + 1))
            core_inner = cv2.erode(core, k_in, iterations=1)
            if float(core_inner.max()) > 0.5:
                perim_strip = (core > 0.5) & (core_inner < 0.5)
                has_subj_on_edge = (si_blur > max(6.0, ring_p95 * 1.15 + 2.0)) & perim_strip
                soft_core_in = cv2.GaussianBlur(
                    core_inner,
                    (in_strip_px * 2 + 1, in_strip_px * 2 + 1),
                    0,
                    borderType=cv2.BORDER_REPLICATE,
                )
                keep_edge = np.clip(
                    cv2.GaussianBlur(has_subj_on_edge.astype(np.float32), (9, 9), 0) * 3.5,
                    0.0,
                    1.0,
                )
                relaxed_core = np.where(perim_strip, np.maximum(soft_core_in, core * keep_edge), alpha)
                alpha = np.minimum(alpha, relaxed_core)

    if prev_fg_core_mask is not None:
        prev_sub = prev_fg_core_mask[cy1:cy2, cx1:cx2]
        protect = np.clip(1.0 - prev_sub * (1.0 - core_soft), 0.0, 1.0)
        alpha = alpha * protect

    alpha = np.where(alpha < 0.004, 0.0, alpha)

    # 5) Subject-Protected 2-Band Multi-Band Blending (Burt & Adelson):
    #    - Low-frequency lighting/wall/floor tone blends smoothly over a box-proportional sigma -> ZERO BBox stripe!
    #    - Inside `core`, any foreground subject pixel (fur/paws/clothes) locks alpha_lo=1.0 -> ZERO background washout halo!
    #    - High-frequency edges/textures transition sharply along `alpha` -> ZERO double-vision ghosting!
    sig_freq = max(4.0, min(10.0, float(min_box_side) * 0.038, float(eff_feath) * 0.90))
    orig_lo = cv2.GaussianBlur(orig_crop, (0, 0), sig_freq, borderType=cv2.BORDER_REPLICATE)
    gen_lo = cv2.GaussianBlur(gen_crop, (0, 0), sig_freq, borderType=cv2.BORDER_REPLICATE)
    orig_hi = orig_crop - orig_lo
    gen_hi = gen_crop - gen_lo

    sig_lo_alpha = max(4.0, min(16.0, float(min_box_side) * 0.045))
    alpha_lo = np.clip(cv2.GaussianBlur(alpha, (0, 0), sig_lo_alpha, borderType=cv2.BORDER_REPLICATE), 0.0, 1.0)
    if (not is_remove_only) and si_blur is not None:
        subj_lo_thr = max(8.5, ring_p95 * 1.35 + 2.5)
        subj_inside = ((si_blur > subj_lo_thr) & (core > 0.5)).astype(np.float32)
        if float(subj_inside.max()) > 0.5:
            subj_inside = cv2.dilate(subj_inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
            subj_protect_lo = np.clip(cv2.GaussianBlur(subj_inside, (5, 5), 0, borderType=cv2.BORDER_REPLICATE), 0.0, 1.0)
            if prev_fg_core_mask is not None:
                prev_sub_p = prev_fg_core_mask[cy1:cy2, cx1:cx2]
                subj_protect_lo = subj_protect_lo * np.clip(1.0 - prev_sub_p * (1.0 - core_soft), 0.0, 1.0)
            alpha_lo = np.maximum(alpha_lo, subj_protect_lo)
    alpha_lo = alpha_lo * envelope
    alpha_hi = np.clip(alpha, 0.0, 1.0)

    if strict_outside_lock:
        # Strict outside-BBox lock (matching `align_and_preserve_unmasked_edit` / Always Lock Outside BBox):
        # clamp BOTH high-frequency and low-frequency alpha tightly to the drawn BBox + minimal feather
        # so zero pixels outside the BBox border suffer 48px low-frequency halo bleed or protrusion spill!
        tight_feath = max(2, min(int(eff_feath), 8))
        tight_dil = max(1, min(3, tight_feath // 2))
        k_td = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tight_dil * 2 + 1, tight_dil * 2 + 1))
        tight_base = cv2.dilate(core, k_td, iterations=1)
        k_tb = max(5, (tight_feath * 2) | 1)
        if k_tb % 2 == 0:
            k_tb += 1
        tight_clip = cv2.GaussianBlur(tight_base, (k_tb, k_tb), 0, borderType=cv2.BORDER_CONSTANT)
        tight_clip = np.maximum(tight_clip, core) * envelope
        tight_clip = np.where(tight_clip < 0.004, 0.0, np.clip(tight_clip, 0.0, 1.0))
        alpha_hi = np.minimum(alpha_hi, tight_clip)
        alpha_lo = np.minimum(alpha_lo, tight_clip)
    elif restrict_halo_to_band:
        # Bound low-frequency halo to a clean perimeter band around `core` so it never leaks across the crop
        band_px = max(8, min(20, int(eff_feath) * 2))
        k_band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band_px * 2 + 1, band_px * 2 + 1))
        band_dil = cv2.dilate(core, k_band, iterations=1)
        k_bb = max(7, (min(12, eff_feath) * 2) | 1)
        if k_bb % 2 == 0:
            k_bb += 1
        band_clip = cv2.GaussianBlur(band_dil, (k_bb, k_bb), 0, borderType=cv2.BORDER_CONSTANT)
        band_clip = np.maximum(band_clip, core) * envelope
        band_clip = np.where(band_clip < 0.004, 0.0, np.clip(band_clip, 0.0, 1.0))
        alpha_lo = np.minimum(alpha_lo, band_clip)

    alpha_hi = np.where(alpha_hi < 0.004, 0.0, alpha_hi)
    alpha_lo = np.where(alpha_lo < 0.004, 0.0, alpha_lo)

    blended_lo = gen_lo * alpha_lo[:, :, None] + orig_lo * (1.0 - alpha_lo[:, :, None])
    blended_hi = gen_hi * alpha_hi[:, :, None] + orig_hi * (1.0 - alpha_hi[:, :, None])
    blended = np.clip(blended_lo + blended_hi, 0.0, 255.0).astype(np.uint8)
    # Guarantee 100% bit-exact original pixels wherever both alpha_hi and alpha_lo are zero
    exact_orig = (alpha_hi <= 0.0) & (alpha_lo <= 0.0)
    if np.any(exact_orig):
        orig_u8 = working_rgb_u8[cy1:cy2, cx1:cx2]
        blended[exact_orig] = orig_u8[exact_orig]

    out = working_rgb_u8.copy()
    out[cy1:cy2, cx1:cx2] = blended

    next_prev = np.zeros((ch, cw), dtype=np.float32) if prev_fg_core_mask is None else prev_fg_core_mask.copy()
    prot_mask = core_soft * envelope
    next_prev[cy1:cy2, cx1:cx2] = np.maximum(next_prev[cy1:cy2, cx1:cx2], prot_mask)
    return out, next_prev


def bbox_to_1000_yx(x: float, y: float, w: float, h: float) -> list:
    """Convert normalized (0..1) x,y,w,h to native Qwen3-VL / FLUX 3 [ymin, xmin, ymax, xmax] (0..1000 ints)."""
    y1 = max(0, min(1000, int(round(float(y) * 1000.0))))
    x1 = max(0, min(1000, int(round(float(x) * 1000.0))))
    y2 = max(y1 + 1, min(1000, int(round((float(y) + float(h)) * 1000.0))))
    x2 = max(x1 + 1, min(1000, int(round((float(x) + float(w)) * 1000.0))))
    return [y1, x1, y2, x2]


def describe_crop_ambient_lighting(crop_rgb_u8: np.ndarray) -> str:
    """Estimate concise ambient exposure & color-cast cues from the target crop so
    Per-BBox Crop backends (e.g. MiniMax-H3) physically relight studio-lit references
    instead of pasting bright neutral-white studio lighting into dark/warm/cool scenes."""
    if crop_rgb_u8 is None or crop_rgb_u8.size == 0:
        return ""
    arr = crop_rgb_u8.astype(np.float32)
    luma = arr[:, :, 0] * 0.2126 + arr[:, :, 1] * 0.7152 + arr[:, :, 2] * 0.0722
    luma_med = float(np.median(luma))
    luma_p90 = float(np.percentile(luma, 90))
    r_m = float(np.mean(arr[:, :, 0]))
    g_m = float(np.mean(arr[:, :, 1]))
    b_m = float(np.mean(arr[:, :, 2]))
    warm_ratio = r_m / max(1.0, b_m)
    cool_ratio = b_m / max(1.0, r_m)

    if luma_med < 90.0 and warm_ratio >= 1.45:
        if luma_p90 >= 135.0:
            return (
                "dark night scene illuminated by intense warm orange-amber light and glow, "
                "with warm orange-red reflections and rim light on lit surfaces and deep dark shadows on unlit sides"
            )
        return (
            "dim warm-lit night/evening scene with strong orange-amber ambient color cast and deep shadows"
        )
    if luma_med < 78.0:
        if cool_ratio >= 1.18:
            return "dark cool-blue night scene with dim bluish ambient light and deep dark shadows"
        return "dark low-light night environment with deep shadows and subdued ambient exposure"
    if warm_ratio >= 1.38 and r_m > g_m * 1.12:
        return "strong warm orange-golden ambient lighting, warm highlights, and rich colored shadows"
    if cool_ratio >= 1.25 and b_m > g_m * 1.05:
        return "cool blue-tinted ambient lighting, cool highlights, and cool shadows"
    return ""


def build_edit_cluster_prompt(
    cluster_items: list,
    cx1: int,
    cy1: int,
    cx2: int,
    cy2: int,
    cw: int,
    ch: int,
    auto_expand: bool = True,
    translate_to_en: bool = False,
    draw_boxes: bool = False,
    ref_tag_fn=None,
    direct_mode: bool = True,
    precleared_remove: bool = False,
    scene_context: str = "",
    ambient_lighting: str = "",
):
    """Build a direct, pose-aware edit instruction & isolated reference list for a single BBox crop
    (used by MiniMax-H3-Image and FLUX 3 Image Klein)."""
    ref_tag_fn = ref_tag_fn or default_ref_tag
    primary_tag = ref_tag_fn(1)
    crop_w = max(1, cx2 - cx1)
    crop_h = max(1, cy2 - cy1)

    rel_bboxes = []
    extra_imgs = []
    ref_rel_to_tag = {}
    clauses = []

    def _maybe_tr(s: str) -> str:
        return _normalize_en(s, translate_to_en=translate_to_en)

    for local_idx, it in enumerate(cluster_items):
        bb = it["bb"]
        act = str(bb.get("action") or "edit").strip().lower()
        if act in ("delete", "del"):
            act = "remove"

        bx1 = max(0, min(cw, int(round(float(bb.get("x", 0.0)) * cw))))
        by1 = max(0, min(ch, int(round(float(bb.get("y", 0.0)) * ch))))
        bx2 = max(bx1 + 1, min(cw, int(round((float(bb.get("x", 0.0)) + float(bb.get("w", 0.0))) * cw))))
        by2 = max(by1 + 1, min(ch, int(round((float(bb.get("y", 0.0)) + float(bb.get("h", 0.0))) * ch))))

        rx = max(0.0, min(0.99, (bx1 - cx1) / float(crop_w)))
        ry = max(0.0, min(0.99, (by1 - cy1) / float(crop_h)))
        rw = max(0.01, min(1.0 - rx, (bx2 - bx1) / float(crop_w)))
        rh = max(0.01, min(1.0 - ry, (by2 - by1) / float(crop_h)))

        color_hex = str(bb.get("color") or "#ef4444").lower()
        rel_bboxes.append({
            "x": rx,
            "y": ry,
            "w": rw,
            "h": rh,
            "color": color_hex,
            "visible": True,
            "_label": f"#{local_idx + 1}",
        })

        ref_t = None if act == "remove" else it.get("ref_t")
        ref_rel = it.get("ref_rel") or f"__edit_ref_{local_idx}"
        ref_tag = ""
        if ref_t is not None:
            if ref_rel in ref_rel_to_tag:
                ref_tag = ref_rel_to_tag[ref_rel]
            else:
                extra_imgs.append(ref_t)
                ref_tag = ref_tag_fn(len(extra_imgs) + 1)
                ref_rel_to_tag[ref_rel] = ref_tag

        raw_p = str(bb.get("prompt") or "").strip()
        tr_p = _maybe_tr(raw_p)

        if act == "remove":
            rem_t = _maybe_tr(extract_remove_target(raw_p)) if raw_p else ""
            rem_t_clean = re.sub(r"^(?:the|a|an)\s+", "", rem_t.strip(), flags=re.IGNORECASE).strip() if rem_t else ""
            rel_cx = rx + rw * 0.5
            rel_cy = ry + rh * 0.5
            is_wide_box = rw >= 0.45
            if is_wide_box:
                pos_h = (
                    "across the lower area of"
                    if rel_cy >= 0.62
                    else ("across the upper area of" if rel_cy <= 0.38 else "across")
                )
            else:
                pos_h = "on the left side of" if rel_cx < 0.42 else ("on the right side of" if rel_cx > 0.58 else "in the center of")
            if precleared_remove:
                clauses.append(
                    f"Completely clean and seamlessly reconstruct the pre-cleared area {pos_h} {primary_tag} so it becomes "
                    f"a pure continuous natural underlying surface or background (skin, hair, clothing, wall, baseboard, floor, desk surface, road, foliage, or sky) "
                    f"matching the exact neighboring lighting, perspective, and sharp texture, with ZERO leftover smudges, seams, edges, or partial object fragments, "
                    f"while keeping all surrounding areas unchanged."
                )
            elif rem_t_clean:
                if is_footwear_remove_target(raw_p) or is_footwear_remove_target(rem_t_clean):
                    scope_lbl = f"every visible pair of {rem_t_clean}" if is_wide_box else f"the {rem_t_clean}"
                    clauses.append(
                        f"Remove only {scope_lbl} {pos_h} {primary_tag} so the person is wearing no shoes — "
                        f"naturally show the person's feet (covered by the same tights/stockings/socks already worn on the legs, or natural bare feet if bare-legged) "
                        f"standing cleanly in place, and seamlessly fill the clean background where the shoes and heels were. "
                        f"Strictly match each foot's anatomical orientation to the body and head orientation visible above each pair of legs in {primary_tag}: "
                        f"front-facing figures have toes pointing forward; side-profile figures have feet in matching side profile; "
                        f"and back-view / rear-facing figures MUST show ONLY the back of the heels and ankles from behind (NEVER draw forward-facing toes on a rear-facing figure). "
                        f"Keep the legs, upper body, head, outfit, pose, and everything else in {primary_tag} completely unchanged."
                    )
                elif is_wearable_remove_target(raw_p) or is_wearable_remove_target(rem_t_clean):
                    scope_lbl = f"every visible {rem_t_clean}" if is_wide_box else f"the {rem_t_clean}"
                    clauses.append(
                        f"Remove only {scope_lbl} {pos_h} {primary_tag} and seamlessly reveal the natural underlying "
                        f"skin, hair, clothing, and background that was covered by it with matching lighting and texture. "
                        f"Keep the person's body, face, outfit, and everything else in {primary_tag} completely unchanged."
                    )
                else:
                    scope_lbl = f"all visible {rem_t_clean}" if is_wide_box else f"the {rem_t_clean}"
                    clauses.append(
                        f"Remove only {scope_lbl} {pos_h} {primary_tag} (along with its cast shadow or attached parts) "
                        f"and seamlessly reconstruct the continuous natural underlying surface or background behind it "
                        f"with matching texture and lighting, while keeping everything else in {primary_tag} completely unchanged."
                    )
            else:
                clauses.append(
                    f"Completely erase and remove the prominent person, figure, animal, or foreground object {pos_h} {primary_tag} "
                    f"(along with its shadow, reflection, stand, or attached parts), leaving that entire spot completely empty and seamlessly reconstructing "
                    f"the continuous natural underlying surface or background behind it with matching lighting and texture, while keeping all surrounding areas unchanged."
                )

        elif ref_tag:
            rx1_p = int(round(rx * 100))
            ry1_p = int(round(ry * 100))
            rx2_p = int(round((rx + rw) * 100))
            ry2_p = int(round((ry + rh) * 100))
            w_pct = max(10, min(95, int(round(rw * 100))))
            h_pct = max(10, min(95, int(round(rh * 100))))
            rel_cx = rx + rw * 0.5
            h_pos_phrase = (
                "slightly to the left of center"
                if rel_cx < 0.44
                else ("slightly to the right of center" if rel_cx > 0.56 else "horizontally centered")
            )
            box_cue = (
                f"inside the marked outline area (completely erasing the colored outline and label)"
                if draw_boxes
                else f"{h_pos_phrase} in {primary_tag} (spanning x:{rx1_p}%-{rx2_p}%, y:{ry1_p}%-{ry2_p}%)"
            )

            pv = _analyze_pose_and_view(raw_p, tr_p)
            attrs = pv["appearance_attrs"]
            locks = f" {pv['lock_clause']}" if pv["lock_clause"] else ""

            env_bits = []
            sc_clean = str(scene_context or "").strip().rstrip(".")
            if sc_clean:
                env_bits.append(sc_clean)
            amb_clean = str(ambient_lighting or "").strip().rstrip(".")
            if amb_clean:
                env_bits.append(amb_clean)
            if env_bits:
                env_desc = f" ({'; '.join(env_bits)})"
                relight_clause = (
                    f"RELIGHTING & HARMONIZATION: completely discard the original studio lighting and bright white balance of {ref_tag}; "
                    f"physically relight the entire subject from scratch to match the exact ambient light color, darkness/exposure, "
                    f"directional glow, colored rim lighting, cast shadows, and atmospheric haze of {primary_tag}{env_desc} "
                    f"so it integrates photorealistically into the environment with zero cutout or pasted-on appearance."
                )
            else:
                relight_clause = (
                    f"LIGHTING & HARMONIZATION: strictly match the exact brightness, clean exposure, soft even lighting, "
                    f"and neutral color balance of {primary_tag} (never darken, silhouette, backlight, or add heavy moody shadows)."
                )

            if act == "replace":
                if is_tryon_bbox(bb, translate_to_en=translate_to_en):
                    clauses.append(
                        build_direct_tryon_prompt(primary_tag=primary_tag, ref_tag=ref_tag, extra_prompt=tr_p)
                    )
                elif tr_p:
                    clauses.append(
                        f"Replace the existing target subject/object {box_cue} in {primary_tag} with the exact subject/object from {ref_tag}: {tr_p}.{locks} "
                        f"Preserve the {attrs} from {ref_tag} while strictly following \"{tr_p}\" "
                        f"(remove any plain/white background; if {ref_tag} is a multi-view turnaround sheet, render only ONE single instance in the requested pose rather than copying a neutral sheet pose; "
                        f"preserve non-human forms faithfully without adding human features or limbs). "
                        f"{relight_clause} Do NOT draw any border or outline while keeping the surrounding background of {primary_tag} unchanged."
                    )
                else:
                    clauses.append(
                        f"Replace the existing target subject/object {box_cue} in {primary_tag} with the exact subject/object from {ref_tag} "
                        f"in the same position, scale (roughly {w_pct}% wide x {h_pct}% tall, y={ry1_p}%-{ry2_p}%), and orientation, "
                        f"removing any plain/white background or multi-view sheet layout in {ref_tag} and drawing zero borders or outlines. "
                        f"{relight_clause} Keep surrounding areas of {primary_tag} unchanged."
                    )
            else:
                # Add / Edit with Reference Image
                is_natural_lang_backend = not str(primary_tag).startswith("<")
                if tr_p:
                    if is_natural_lang_backend and pv["is_rear"]:
                        # Ultra-clean, coordinate-free, 100% positive rear-view prompt for FLUX 3 Image Klein (5.6B)
                        seat_phrase = (
                            "sitting naturally with realistic 3D scene occlusion"
                            if pv["is_sitting"]
                            else "oriented naturally away from the camera"
                        )
                        clauses.append(
                            f"Place the exact subject from {ref_tag} in the center of {primary_tag}, {seat_phrase}, "
                            f"viewed completely from directly behind (180-degree full rear view). "
                            f"Show only the rear side and back matching the {attrs} from {ref_tag}. "
                            f"{relight_clause} Keep the surrounding scene identical to {primary_tag}."
                        )
                    elif is_natural_lang_backend:
                        clauses.append(
                            f"Place the exact subject from {ref_tag} in the center of {primary_tag}: {tr_p}. "
                            f"Keep the {attrs} from {ref_tag} (never turning a non-human object/animal into a human) "
                            f"while following the requested pose and orientation naturally with realistic 3D scene occlusion and contact shadows. {relight_clause}"
                        )
                    else:
                        clauses.append(
                            f"Add the exact subject from {ref_tag} {box_cue}: {tr_p}.{locks} "
                            f"Strictly follow the requested pose, action, and orientation (\"{tr_p}\") while preserving the {attrs} from {ref_tag} "
                            f"(remove any plain/white background; if {ref_tag} is a multi-view turnaround sheet, render only ONE single instance in the requested pose rather than copying a neutral sheet pose; "
                            f"preserve non-human objects/animals faithfully without adding human faces, hair, clothing, or limbs). "
                            f"Position naturally within x:{rx1_p}%-{rx2_p}%, y:{ry1_p}%-{ry2_p}% with realistic 3D scene occlusion, "
                            f"natural contact shadows, and ZERO drawn borders or outlines. {relight_clause} "
                            f"Keep all surrounding background areas and objects in {primary_tag} intact."
                        )
                else:
                    if is_natural_lang_backend:
                        clauses.append(
                            f"Place all subjects from {ref_tag} naturally in the center of {primary_tag}, "
                            f"removing any white background and resting them solidly on the surface with realistic contact shadows. {relight_clause} "
                            f"Keep all surrounding furniture, objects, and background in {primary_tag} identical."
                        )
                    else:
                        clauses.append(
                            f"Add the subject(s) from {ref_tag} {box_cue}, completely removing any plain/white background from {ref_tag} "
                            f"(if {ref_tag} is a multi-view turnaround character sheet of one person, render only ONE single person; "
                            f"if {ref_tag} shows multiple animals or objects together as a group, place the complete group together as shown in {ref_tag}), "
                            f"faithfully preserving their real shapes and parts without inventing extra legs, stands, or borders. "
                            f"Scale to occupy roughly {h_pct}% of the frame height and {w_pct}% of the width (top near y={ry1_p}%, bottom base resting directly on the surface at y={ry2_p}% "
                            f"with realistic contact shadows, never drawing any box or outline). {relight_clause} Keep the surrounding scene of {primary_tag} unchanged."
                        )

        elif act == "replace":
            if tr_p and is_tryon_bbox(bb, translate_to_en=translate_to_en):
                clauses.append(build_text_tryon_prompt(primary_tag=primary_tag, edit_instruction=tr_p))
                continue
            rx1_p = int(round(rx * 100))
            ry1_p = int(round(ry * 100))
            rx2_p = int(round((rx + rw) * 100))
            ry2_p = int(round((ry + rh) * 100))
            w_pct = max(10, min(95, int(round(rw * 100))))
            h_pct = max(10, min(95, int(round(rh * 100))))
            old_raw, new_raw = extract_replace_pair(raw_p)
            if old_raw and new_raw:
                old_t = _maybe_tr(old_raw)
                new_t = _maybe_tr(new_raw)
            else:
                old_t = ""
                new_t = _maybe_tr(extract_replace_target(raw_p))
            if not new_t:
                continue
            old_desc = f"the {old_t}" if old_t else "the main target item"
            box_note = " (remove any colored bounding box outline and label)" if draw_boxes else ""
            if not str(primary_tag).startswith("<"):
                clauses.append(
                    f"Replace {old_desc} in {primary_tag} with a realistic {new_t} in the exact same position, angle, and scale{box_note}, "
                    f"with a single clean shape and zero leftover parts of {old_desc}. "
                    f"Keep any supporting stand, holder, furniture, floor, wall, and room lighting identical to {primary_tag}."
                )
            else:
                clauses.append(
                    f"Replace {old_desc} inside x:{rx1_p}%-{rx2_p}%, y:{ry1_p}%-{ry2_p}% of {primary_tag} with a detailed {new_t}{box_note}: "
                    f"swap {old_desc} itself into the {new_t} in the exact same position, resting angle, and scale "
                    f"(spanning roughly {w_pct}% wide x {h_pct}% tall from y={ry1_p}% to y={ry2_p}%, with no drawn borders or outlines), "
                    f"while strictly preserving any supporting stand, holder, mount, rack, furniture, floor, and wall behind or beneath it "
                    f"and matching the scene lighting, shadows, and perspective."
                )

        else:
            if not tr_p:
                continue
            rx1_p = int(round(rx * 100))
            ry1_p = int(round(ry * 100))
            rx2_p = int(round((rx + rw) * 100))
            ry2_p = int(round((ry + rh) * 100))
            w_pct = max(10, min(95, int(round(rw * 100))))
            h_pct = max(10, min(95, int(round(rh * 100))))
            box_note = " (remove the bounding box outline and label)" if draw_boxes else ""
            clauses.append(
                f"Add {tr_p} inside x:{rx1_p}%-{rx2_p}%, y:{ry1_p}%-{ry2_p}% of {primary_tag}{box_note} "
                f"(spanning roughly {w_pct}% wide x {h_pct}% tall from y={ry1_p}% to y={ry2_p}%, with no drawn borders or outlines), "
                f"integrated naturally with the scene lighting, perspective, and contact shadows while keeping all surrounding areas of {primary_tag} unchanged."
            )

    if not clauses:
        return rel_bboxes, extra_imgs, ""

    prompt = " ".join(clauses)
    return rel_bboxes, extra_imgs, prompt.strip()


# ---------------------------------------------------------------------------
# 4-Column Character Sheet Optimizer (1-Pass: Face Close-up | Front | Side | Back)
# ---------------------------------------------------------------------------
CHAR_SHEET_BG_COLOR_MAP = {
    "white": (255, 255, 255),
    "light_gray": (229, 231, 235),
    "neutral": (212, 212, 216),
}

_CHAR_SHEET_BG_DESC_MAP = {
    "white": "a clean solid pure white studio background (#FFFFFF)",
    "light_gray": "a clean solid light neutral gray studio background",
    "neutral": "a clean flat seamless neutral studio backdrop",
}

_CHAR_SHEET_KW_RE = re.compile(
    r"(?i)(?:character\s*sheet|model\s*sheet|reference\s*sheet|turnaround(?:\s*sheet)?|"
    r"キャラ(?:クター)?シート|設定画|四面図|4面図|ターンアラウンド)"
)
_CHAR_SHEET_4COL_RE = re.compile(
    r"(?i)(?:\b4\s*[- ]?\s*(?:col(?:umn)?s?|panels?|views?)\b|"
    r"\bfour\s*[- ]?\s*(?:col(?:umn)?s?|panels?|views?)\b|"
    r"4\s*(?:列|パネル|分割|面|コマ))"
)
_CS_VIEW_FACE_RE = re.compile(r"(?i)(?:close[- ]?up|headshot|portrait|face\s*close|顔|クローズアップ|アップ)")
_CS_VIEW_FRONT_RE = re.compile(r"(?i)(?:front(?:\s*view|\s*full)?|正面)")
_CS_VIEW_SIDE_RE = re.compile(r"(?i)(?:side(?:\s*view|\s*profile|\s*full)?|profile|横(?:向き|顔)?|サイド)")
_CS_VIEW_BACK_RE = re.compile(r"(?i)(?:back(?:\s*view|\s*full)?|rear(?:\s*view|\s*full)?|後ろ|背面|バック)")

_CS_BOILERPLATE_CLAUSE_PATTERNS = (
    re.compile(
        r"(?i)^(?:please\s+)?(?:create|make|generate|draw|render|turn(?:\s+this|\s+it|\s+image\s*1)?\s+into)\s+(?:a\s+)?(?:4[- ]?(?:col(?:umn)?|panel|view)\s+)?(?:character|model|reference|turnaround)\s*sheet\.?$"
    ),
    re.compile(r"(?i)^(?:4[- ]?(?:col(?:umn)?|panel|view)\s+)?(?:character|model|reference|turnaround)\s*sheet\.?$"),
    re.compile(r"^(?:キャラクター|キャラ)?シート(?:作成|生成|化|にして|を作って)?[。.!！]*$"),
    re.compile(r"^(?:四面図|4面図|ターンアラウンド(?:シート)?)(?:作成|生成|化)?[。.!！]*$"),
    re.compile(r"^(?:4|４)\s*(?:列|パネル|分割|面|コマ)[。.!！]*$"),
    re.compile(r"^(?:[1-4１-４])\s*[:：\.．\)\]、\s]+(?:顔の?)?(?:クローズアップ|アップ|フェイス|正面|フロント|横|サイド|側面|後ろ|背面|バック|フル(?:ショット|ボディ)?|全身).*$"),
    re.compile(r"(?i)^(?:[1-4]|col(?:umn)?\s*[1-4]|panel\s*[1-4])\s*[:\.\)\-]\s*(?:face|close[- ]?up|front|side|profile|back|rear)\b.*$"),
)


def detect_4col_char_sheet_request(text: str) -> bool:
    """Detect whether a Global Prompt explicitly asks for a 4-column character sheet
    (Face Close-up | Front Full | Side Full | Back Full)."""
    raw = str(text or "").strip()
    if not raw:
        return False
    norm = unicodedata.normalize("NFKC", raw)
    has_4col = bool(_CHAR_SHEET_4COL_RE.search(norm))
    has_all_4_views = (
        bool(_CS_VIEW_FACE_RE.search(norm))
        and bool(_CS_VIEW_FRONT_RE.search(norm))
        and bool(_CS_VIEW_SIDE_RE.search(norm))
        and bool(_CS_VIEW_BACK_RE.search(norm))
    )
    if _CHAR_SHEET_KW_RE.search(norm) and (has_4col or has_all_4_views):
        return True
    if has_4col and has_all_4_views:
        return True
    return False


def _strip_4col_sheet_boilerplate(text: str) -> str:
    """Remove redundant 4-column sheet layout enumerations from user Global Prompt
    while keeping genuine character / outfit / expression / style details."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    norm = unicodedata.normalize("NFKC", raw)
    # Split on Japanese/ASCII sentence boundaries, line breaks, and list commas ("、" / "," before numbered items)
    chunks = [
        c.strip(" ,、。　\t")
        for c in re.split(
            r"(?:(?<=[.!?])\s+|(?<=[。！？\n])\s*|[、,]\s*(?=[1-4]\s*[:：\.\)])|\n+)",
            norm,
        )
        if c and c.strip(" ,、。　\t")
    ]
    kept = []
    for ch in chunks:
        if any(rx.search(ch) for rx in _CS_BOILERPLATE_CLAUSE_PATTERNS):
            continue
        # Remove inline trailing "4列 ..." listing if appended after a character description in the same clause
        ch2 = re.sub(
            r"(?:[,、\s]+(?:4\s*(?:列|パネル|分割|面)|(?:character|model|turnaround)\s*sheet).*)$",
            "",
            ch,
            flags=re.IGNORECASE,
        ).strip(" ,、。　\t")
        if not ch2:
            continue
        if any(rx.search(ch2) for rx in _CS_BOILERPLATE_CLAUSE_PATTERNS):
            continue
        kept.append(ch2)
    return " ".join(kept).strip()


def build_4col_char_sheet_prompt(
    primary_tag: str = "image 1",
    is_t2i: bool = False,
    extra_prompt: str = "",
    bg_style: str = "white",
    use_ideogram_json: bool = False,
    translate_to_en: bool = False,
    use_minimax_h3_format: bool = False,
) -> str:
    """Build a strict, single-row 4-column character turnaround sheet prompt:
      Col 1 (far left):     Front-facing face & head close-up portrait
      Col 2 (center-left):  Full-body front view (head to toe)
      Col 3 (center-right): Full-body strict 90-degree side profile view (head to toe)
      Col 4 (far right):    Full-body straight back / rear view (head to toe, not looking back)

    When `use_ideogram_json=True` and `is_t2i=False`, outputs Ideogram 4.6 dev's official
    5-field `instruction_caption` JSON (automatically bypassing MagicPrompt so column order,
    rear-view facing, and clean borderless layout are strictly preserved)."""
    bg_key = str(bg_style or "white").strip().lower()
    if bg_key not in _CHAR_SHEET_BG_DESC_MAP:
        bg_key = "white"
    bg_desc = _CHAR_SHEET_BG_DESC_MAP[bg_key]

    cleaned_extra = _strip_4col_sheet_boilerplate(extra_prompt)
    if cleaned_extra and (translate_to_en or contains_non_ascii(cleaned_extra)):
        cleaned_extra = translate_to_english(cleaned_extra)
    cleaned_extra = cleaned_extra.strip()

    if is_t2i:
        subj_phrase = f"the character ({cleaned_extra})" if cleaned_extra else "one single original character"
        return (
            f"A clean horizontal 4-column character turnaround reference sheet of {subj_phrase} "
            f"arranged in a single row from left to right on {bg_desc}, with four evenly spaced vertical columns side by side "
            f"(strictly 1 horizontal row of 4 columns, never a 2x2 grid, no borders, no dividing lines, no text, no numbers, no labels, no watermarks). "
            f"Column 1 (far left): a tightly framed front-facing close-up portrait of the character's face, head, and upper shoulders with a calm neutral expression looking directly at the camera. "
            f"Column 2 (center-left): a full-body front view standing straight facing forward toward the camera from head to toe in a relaxed neutral A-pose with full shoes and feet completely visible. "
            f"Column 3 (center-right): a full-body strict 90-degree side profile view facing right from head to toe, showing the exact side silhouette of the hair, face profile, torso, clothing, legs, and shoes. "
            f"Column 4 (far right): a full-body straight back view standing completely facing away from the camera from head to toe, showing only the back of the head, back of the hairstyle, back of the outfit, and heels of the shoes, with the head facing strictly straight away and never turning back toward the camera. "
            f"Columns 2, 3, and 4 depict the exact same character at identical height and proportions aligned along one level head-top line and one level horizontal ground plane, with identical facial features, hair, outfit details, colors, textures, and footwear across all 4 columns and soft even studio lighting."
        )

    extra_clause = f" Additional character/style notes: {cleaned_extra.rstrip('.')}." if cleaned_extra else ""
    col_layout_desc = (
        f"Arrange strictly 4 evenly spaced vertical columns side by side in ONE single horizontal row from left to right on {bg_desc} "
        f"(never a 2x2 grid, zero overlapping, no panel borders, no dividing lines, no text, no numbers, no labels, no captions, no watermarks). "
        f"Column 1 (far left): a tightly framed front-facing close-up portrait of the face, head, and upper shoulders of the character from {primary_tag}, calm neutral expression looking straight at the camera. "
        f"Column 2 (center-left): a full-body front view of the exact same character standing straight facing forward toward the camera from head to toe in a relaxed neutral standing pose (arms slightly relaxed away from the torso), full head and shoes completely visible inside the frame. "
        f"Column 3 (center-right): a full-body strict 90-degree side profile view of the exact same character turned completely sideways facing right from head to toe, showing the pure side silhouette of hair, face profile, torso, clothing, legs, and shoes. "
        f"Column 4 (far right): a full-body straight rear/back view of the exact same character standing completely facing away from the camera from head to toe, showing only the back of the head, back of the hairstyle, back of the outfit, back of the legs, and heels of the shoes — head facing strictly straight away, never looking back over the shoulder. "
        f"Columns 2, 3, and 4 share the exact same character height, head size, proportions, head-top line, and level horizontal floor baseline with consistent soft even studio lighting across all 4 columns.{extra_clause}"
    )

    if use_ideogram_json:
        # Official Ideogram 4.6 dev 5-field instruction_caption JSON (strict key order, bypasses MagicPrompt)
        extra_keep = f" Incorporate these details consistently across all 4 columns: {cleaned_extra.rstrip('.')}." if cleaned_extra else ""
        payload = {
            "instruction_caption": {
                "high_level_instruction": (
                    f"Turn the single character from {primary_tag} into a clean, horizontal 4-column character turnaround reference sheet "
                    f"on {bg_desc}, showing from left to right: 1) face close-up portrait, 2) full-body front view, "
                    f"3) full-body 90-degree side profile view, and 4) full-body straight back view."
                ),
                "content_change_instructions": [
                    {
                        "type": "scene_modify",
                        "desc": col_layout_desc,
                    }
                ],
                "content_that_stay_the_same": [
                    {
                        "type": "character_reference:character_same",
                        "desc": (
                            f"The exact single character identity, age, facial features, eyes, skin tone, hair color, hairstyle, "
                            f"body proportions, outfit design, colors, textures, accessories, and footwear from {primary_tag}, "
                            f"kept completely identical across all 4 columns.{extra_keep}"
                        ),
                    }
                ],
                "style_change_instructions": [
                    {
                        "type": "composition_change",
                        "desc": (
                            f"Discard the original single-frame composition, framing, pose, and background of {primary_tag}; "
                            f"replace with one clean single-row 4-column character reference sheet on {bg_desc} with no borders or labels."
                        ),
                    }
                ],
                "style_that_stay_the_same": [
                    {
                        "type": "style_reference",
                        "desc": (
                            f"The exact visual style, rendering medium, level of detail, linework or photographic realism, "
                            f"and natural color palette of {primary_tag}, rendered under soft even neutral studio lighting."
                        ),
                    }
                ],
            }
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    if use_minimax_h3_format and (not is_t2i):
        extra_h3_1p = f" Additional notes: {cleaned_extra.rstrip('.')}." if cleaned_extra else ""
        return (
            f"The character and complete outfit in <image1> is <Subject 1>. "
            f"The visual rendering style of <image1> is <Subject 2>. "
            f"The target image is a clean horizontal 4-column character turnaround reference sheet of <Subject 1> on {bg_desc}. "
            f"<Subject 1> is fully preserved. <Subject 2> is fully preserved. "
            f"Arrange strictly 4 evenly spaced vertical columns side by side in ONE single horizontal row from left to right on {bg_desc} "
            f"(never a 2x2 grid, zero overlapping, no panel borders, no dividing lines, no text, no numbers, no labels, no watermarks). "
            f"Column 1 (far left): tightly framed front-facing close-up portrait of <Subject 1>'s face, head, and upper shoulders. "
            f"Column 2 (center-left): full-body front view of <Subject 1> standing straight facing forward from head to toe. "
            f"Column 3 (center-right): full-body strict 90-degree side profile view of <Subject 1> facing right from head to toe. "
            f"Column 4 (far right): full-body straight back view of <Subject 1> facing strictly away from the camera from head to toe (head never turning back). "
            f"Columns 2, 3, and 4 share identical height, proportions, head-top line, and level horizontal floor baseline under soft even studio lighting.{extra_h3_1p}"
        )

    return (
        f"Create a clean horizontal 4-column character turnaround reference sheet of the exact character from {primary_tag}. "
        + col_layout_desc
    )


# ---------------------------------------------------------------------------
# 4-Shot Individual Generation -> Auto 4-Column Sheet Stitch (Option 2)
# ---------------------------------------------------------------------------
def compute_4col_panel_dims(
    target_w: int,
    target_h: int,
    eff_mult: int = 32,
    is_draft: bool = False,
    draft_scale: float = 0.25,
    min_draft_side: int = 256,
    min_crop_long: int = 1024,
    backend_id: str = "",
) -> tuple:
    """Compute natural portrait (panel_w, panel_h) for individual 4-shot character sheet panels.
    - MiniMax-H3-Image: Full targets ~2.0 MP with short_edge >= 1024px (e.g. 1152x1728 on 8:3);
      Draft keeps short_edge >= 512px to prevent identity collapse.
    - Ideogram 4.6 dev: Full targets ~1.04 MP (832x1248 on 8:3, 704x1248 on 2:1/16:9), matching
      the model's ~896x1344 portrait sweet spot instead of cramped 672x1024; Draft >= 256px.
    - Other backends keep the proven ~1024px long-edge sizing."""
    tw = max(64, int(target_w))
    th = max(64, int(target_h))
    col_ar = (float(tw) / 4.0) / float(th)
    panel_ar = max(0.56, min(0.80, col_ar))
    bk = str(backend_id or "").strip().lower()

    mult = max(8, int(eff_mult or 8))
    if bk == "minimax_h3":
        h3_mult = max(mult, 32)
        if is_draft:
            min_side = max(512, int(min_draft_side or 256))
            ideal_w = float(min_side)
            ideal_h = ideal_w / panel_ar
            pw = snap_dim(int(round(ideal_w)), h3_mult, 512, 2048)
            ph = snap_dim(int(round(ideal_h)), h3_mult, 512, 2048)
            return int(pw), int(ph)
        target_area = 2_000_000.0
        ideal_w = max(1024.0, math.sqrt(target_area * panel_ar))
        ideal_h = ideal_w / panel_ar
        pw = snap_dim(int(round(ideal_w)), h3_mult, 1024, 2048)
        ph = snap_dim(int(round(ideal_h)), h3_mult, 1024, 2048)
        return int(pw), int(ph)

    if bk == "ideogram_46" and (not is_draft):
        id_mult = max(mult, 32)
        ph = snap_dim(1248, id_mult, 512, 2048)
        pw = snap_dim(int(round(float(ph) * panel_ar)), id_mult, 512, 2048)
        return int(pw), int(ph)

    if is_draft:
        d_mult = max(mult, 16)
        min_side = max(128, int(min_draft_side or 128))
        sc = max(0.25, min(1.0, float(draft_scale or 0.25)))
        base_long = max(float(min_side) / max(0.5, panel_ar), 1024.0 * sc)
        ideal_h = base_long
        ideal_w = ideal_h * panel_ar
        if min(ideal_w, ideal_h) < float(min_side):
            up = float(min_side) / max(1.0, min(ideal_w, ideal_h))
            ideal_w *= up
            ideal_h *= up
        pw = snap_dim(int(round(ideal_w)), d_mult, min_side, 2048)
        ph = snap_dim(int(round(ideal_h)), d_mult, min_side, 2048)
        return int(pw), int(ph)

    long_edge = max(896, min(1024, int(min_crop_long or 1024)))
    ph = snap_dim(long_edge, mult, 256, 2048)
    pw = snap_dim(int(round(float(ph) * panel_ar)), mult, 256, 2048)
    return int(pw), int(ph)


def prepare_studio_ref_pil(
    ref_pil: Image.Image,
    target_w: int,
    target_h: int,
    bg_rgb: tuple = (255, 255, 255),
) -> Image.Image:
    """Fit a character reference onto an exact (target_w, target_h) studio canvas preserving
    aspect ratio (zero stretching/squishing in ReferenceLatent encoders like Ideogram 4.6).
    If the image has meaningful transparency margins, tightly crops to the alpha subject first."""
    tw = max(64, int(target_w))
    th = max(64, int(target_h))
    bg = (int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2]))

    rgba = ref_pil.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    alpha = arr[:, :, 3]
    if alpha.size > 0 and int(alpha.min()) < 245:
        ys, xs = np.where(alpha > 16)
        if xs.size > 16 and ys.size > 16:
            h0, w0 = alpha.shape[:2]
            bx1, bx2 = int(xs.min()), int(xs.max()) + 1
            by1, by2 = int(ys.min()), int(ys.max()) + 1
            bw_a = bx2 - bx1
            bh_a = by2 - by1
            if (bw_a * bh_a) < (w0 * h0 * 0.92):
                pad = max(8, int(round(max(bw_a, bh_a) * 0.05)))
                cx1 = max(0, bx1 - pad)
                cy1 = max(0, by1 - pad)
                cx2 = min(w0, bx2 + pad)
                cy2 = min(h0, by2 + pad)
                rgba = rgba.crop((cx1, cy1, cx2, cy2))

    # Composite alpha cleanly onto solid studio backdrop
    flat_bg = Image.new("RGBA", rgba.size, (bg[0], bg[1], bg[2], 255))
    flat_rgb = Image.alpha_composite(flat_bg, rgba).convert("RGB")

    rw0, rh0 = flat_rgb.size
    fit = min(float(tw) / float(max(1, rw0)), float(th) / float(max(1, rh0)))
    nw = max(1, int(round(float(rw0) * fit)))
    nh = max(1, int(round(float(rh0) * fit)))
    resized = flat_rgb.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (tw, th), bg)
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def prepare_h3_clean_ref_pil(
    ref_pil: Image.Image,
    bg_rgb: tuple = (255, 255, 255),
    max_short_edge: int = 2048,
) -> Image.Image:
    """Prepare a character reference for MiniMax-H3-Image preserving its full native resolution
    and exact aspect ratio (ZERO artificial side/top letterbox padding and ZERO pre-downscaling
    below 2048px short edge). Transparent RGBA margins are tightly trimmed and alpha-composited
    cleanly onto `bg_rgb`."""
    bg = (int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2]))
    rgba = ref_pil.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    alpha = arr[:, :, 3]
    if alpha.size > 0 and int(alpha.min()) < 245:
        ys, xs = np.where(alpha > 16)
        if xs.size > 16 and ys.size > 16:
            h0, w0 = alpha.shape[:2]
            bx1, bx2 = int(xs.min()), int(xs.max()) + 1
            by1, by2 = int(ys.min()), int(ys.max()) + 1
            bw_a = bx2 - bx1
            bh_a = by2 - by1
            if (bw_a * bh_a) < (w0 * h0 * 0.92):
                pad = max(8, int(round(max(bw_a, bh_a) * 0.05)))
                cx1 = max(0, bx1 - pad)
                cy1 = max(0, by1 - pad)
                cx2 = min(w0, bx2 + pad)
                cy2 = min(h0, by2 + pad)
                rgba = rgba.crop((cx1, cy1, cx2, cy2))

    flat_bg = Image.new("RGBA", rgba.size, (bg[0], bg[1], bg[2], 255))
    flat_rgb = Image.alpha_composite(flat_bg, rgba).convert("RGB")

    rw, rh = flat_rgb.size
    short = min(rw, rh)
    cap = max(512, int(max_short_edge or 2048))
    if short > cap:
        sc = float(cap) / float(max(1, short))
        nw = max(32, int(round(float(rw) * sc)))
        nh = max(32, int(round(float(rh) * sc)))
        flat_rgb = flat_rgb.resize((nw, nh), Image.Resampling.LANCZOS)
    return flat_rgb


def build_4col_shot_prompt(
    shot_key: str,
    primary_tag: str = "image 1",
    secondary_tag: str = "",
    is_t2i: bool = False,
    extra_prompt: str = "",
    bg_style: str = "white",
    use_ideogram_json: bool = False,
    translate_to_en: bool = False,
    use_minimax_h3_format: bool = False,
) -> str:
    """Build a crisp, focused single-character prompt for one panel of the 4-Shot Character Sheet:
      - 'front': Full-body front view (generated first to anchor shoes/lower-body/proportions)
      - 'face':  Tight front-facing face & shoulders close-up portrait
      - 'side':  Strict 90-degree side profile full-body view (facing right)
      - 'back':  Full-body straight back/rear view (head facing straight away, not looking back)"""
    sk = str(shot_key or "front").strip().lower()
    bg_key = str(bg_style or "white").strip().lower()
    if bg_key not in _CHAR_SHEET_BG_DESC_MAP:
        bg_key = "white"
    bg_desc = _CHAR_SHEET_BG_DESC_MAP[bg_key]

    cleaned_extra = _strip_4col_sheet_boilerplate(extra_prompt)
    if cleaned_extra and (translate_to_en or contains_non_ascii(cleaned_extra)):
        cleaned_extra = translate_to_english(cleaned_extra)
    cleaned_extra = cleaned_extra.strip().rstrip(".")
    extra_sfx = f" Additional details: {cleaned_extra}." if cleaned_extra else ""

    has_sec = bool(secondary_tag) and (not is_t2i)

    # T2I Shot 1 (front) has ZERO reference images
    if is_t2i and sk == "front":
        subj = cleaned_extra if cleaned_extra else "one single original character"
        return (
            f"Full-body front view of {subj}, standing straight facing forward toward the camera from head to toe "
            f"in a relaxed neutral standing pose (arms slightly away from the torso), entire head, hands, legs, and shoes completely visible "
            f"with clean headroom and floor margin, on {bg_desc}. Soft even neutral studio lighting, single character only, "
            f"centered, sharp detail, no text, no borders, no grid, no collage."
        )

    # Official MiniMax-H3-Image edit format (ComfyUI MiniMaxH3ImageConditioning uses <image1>/<image2>,
    # <Subject N> + `is fully preserved.` without re-captioning retained clothing parts)
    if use_minimax_h3_format and (not is_t2i):
        extra_h3 = f" Additional notes: {cleaned_extra}." if cleaned_extra else ""
        if sk == "face":
            return (
                f"The character and outfit in <image1> is <Subject 1>. "
                f"The visual rendering style of <image1> is <Subject 2>. "
                f"The target image is a tightly framed front-facing close-up portrait of <Subject 1>'s face, head, and upper shoulders "
                f"centered on {bg_desc} with clean headroom around the hair. "
                f"<Subject 1> is fully preserved. <Subject 2> is fully preserved. "
                f"Only the camera framing zooms in to a head-and-shoulders close-up portrait and the background changes to {bg_desc} "
                f"under soft even neutral studio lighting.{extra_h3} Single portrait only, no text, no labels, no borders."
            )
        if sk == "front":
            return (
                f"The character and complete outfit in <image1> is <Subject 1>. "
                f"The visual rendering style of <image1> is <Subject 2>. "
                f"The target image is a full-body front view of <Subject 1> standing straight facing forward toward the camera "
                f"from head to toe in a relaxed neutral standing pose on {bg_desc}, with full head, hands, legs, and feet completely visible "
                f"and clean headroom and floor margin. "
                f"<Subject 1> is fully preserved. <Subject 2> is fully preserved. "
                f"Only the camera framing shows a full-body front standing view and the background changes to {bg_desc} "
                f"under soft even neutral studio lighting; do not alter <Subject 1>'s face, hairstyle, or clothing.{extra_h3} "
                f"Single character only, no text, no labels, no borders."
            )
        if sk == "side":
            if has_sec:
                return (
                    f"The character and complete outfit in <image1> is <Subject 1>. "
                    f"The full-body lower continuation and footwear of <Subject 1> shown in <image2> is <Subject 2>. "
                    f"The visual rendering style of <image1> is <Subject 3>. "
                    f"The target image is a strict 90-degree side profile full-body view of <Subject 1> facing right from head to toe, "
                    f"standing upright in a relaxed neutral standing pose with arms resting down at the side on {bg_desc}, "
                    f"with clean headroom and floor margin. "
                    f"<Subject 1> is fully preserved. <Subject 2> is fully preserved. <Subject 3> is fully preserved. "
                    f"Only the camera rotates 90 degrees to a pure right-facing side profile (not three-quarter or front-facing) "
                    f"and the background changes to {bg_desc} under soft even neutral studio lighting; do not alter <Subject 1>'s clothing or identity.{extra_h3} "
                    f"Single character only, no text, no labels, no borders."
                )
            return (
                f"The character and complete outfit in <image1> is <Subject 1>. "
                f"The visual rendering style of <image1> is <Subject 2>. "
                f"The target image is a strict 90-degree side profile full-body view of <Subject 1> facing right from head to toe, "
                f"standing upright in a relaxed neutral standing pose with arms resting down at the side on {bg_desc}, "
                f"with clean headroom and floor margin. "
                f"<Subject 1> is fully preserved. <Subject 2> is fully preserved. "
                f"Only the camera rotates 90 degrees to a pure right-facing side profile (not three-quarter or front-facing) "
                f"and the background changes to {bg_desc} under soft even neutral studio lighting; do not alter <Subject 1>'s clothing or identity.{extra_h3} "
                f"Single character only, no text, no labels, no borders."
            )
        # back
        if has_sec:
            return (
                f"The character and complete outfit in <image1> is <Subject 1>. "
                f"The full-body lower continuation and footwear of <Subject 1> shown in <image2> is <Subject 2>. "
                f"The visual rendering style of <image1> is <Subject 3>. "
                f"The target image is a full-body straight rear back view of <Subject 1> standing completely facing away from the camera "
                f"from head to toe in a relaxed neutral standing pose on {bg_desc}, showing only the back of the head and back of the body "
                f"with the head facing strictly away (never turning back) and clean headroom and floor margin. "
                f"<Subject 1> is fully preserved. <Subject 2> is fully preserved. <Subject 3> is fully preserved. "
                f"Only the camera rotates 180 degrees to a straight back view and the background changes to {bg_desc} "
                f"under soft even neutral studio lighting; do not alter <Subject 1>'s clothing or hairstyle.{extra_h3} "
                f"Single character only, no text, no labels, no borders."
            )
        return (
            f"The character and complete outfit in <image1> is <Subject 1>. "
            f"The visual rendering style of <image1> is <Subject 2>. "
            f"The target image is a full-body straight rear back view of <Subject 1> standing completely facing away from the camera "
            f"from head to toe in a relaxed neutral standing pose on {bg_desc}, showing only the back of the head and back of the body "
            f"with the head facing strictly away (never turning back) and clean headroom and floor margin. "
            f"<Subject 1> is fully preserved. <Subject 2> is fully preserved. "
            f"Only the camera rotates 180 degrees to a straight back view and the background changes to {bg_desc} "
            f"under soft even neutral studio lighting; do not alter <Subject 1>'s clothing or hairstyle.{extra_h3} "
            f"Single character only, no text, no labels, no borders."
        )

    # Build shot-specific framing & pose instructions
    if sk == "face":
        high_level = (
            f"Create a tightly framed front-facing close-up portrait of the face, head, and upper shoulders "
            f"of the exact same character from {primary_tag} on {bg_desc}."
        )
        desc_plain = (
            f"Tight front-facing close-up portrait of the face, head, and upper shoulders of the exact same character from {primary_tag}, "
            f"preserving the exact facial expression and gaze from {primary_tag}, centered with clean headroom on {bg_desc}. "
            f"Preserve the exact face shape, eyes, eyebrows, nose, lips, expression, skin tone, hair color, bangs, hairstyle, accessories, collar, "
            f"and rendering style of {primary_tag}.{extra_sfx} Soft even studio lighting, single portrait only, no text, no borders."
        )
        keep_desc = (
            f"The exact character identity, facial features, eyes, expression style, skin tone, hair color, bangs, hairstyle, "
            f"earrings/accessories, neckline/collar, and rendering style from {primary_tag}."
            + (f" Consistent details: {cleaned_extra}." if cleaned_extra else "")
        )
        comp_desc = (
            f"Reframe {primary_tag} into a centered front-facing head-and-shoulders close-up portrait on {bg_desc} "
            f"with soft even studio lighting and clean margin around the hair."
        )
    elif sk == "front":
        high_level = (
            f"Generate a full-body front view of the exact same character from {primary_tag} standing straight facing forward on {bg_desc}."
        )
        desc_plain = (
            f"Full-body front view of the exact same character from {primary_tag}, standing straight facing forward toward the camera "
            f"from head to toe in a relaxed neutral standing pose (both arms, wrists, and hands clearly visible resting slightly away from the torso), "
            f"entire head, hair, outfit, legs, and shoes completely visible with clean margin above the head and below the feet, on {bg_desc}. "
            f"Preserve the exact face, eyes, hair color, hairstyle, body proportions, outfit design, colors, accessories, "
            f"and rendering style of {primary_tag}.{extra_sfx} Soft even studio lighting, single character only, no text, no borders."
        )
        keep_desc = (
            f"The exact character identity, face, eyes, skin tone, hair color, hairstyle, body proportions, outfit design, "
            f"colors, textures, accessories, and rendering style from {primary_tag}."
            + (f" Consistent details: {cleaned_extra}." if cleaned_extra else "")
        )
        comp_desc = (
            f"Full-body straight-on front standing pose from head to toe (arms slightly relaxed away from torso, shoes fully visible) "
            f"centered on {bg_desc} with soft even studio lighting."
        )
    elif sk == "side":
        if has_sec:
            ref_phrase = (
                f"the exact same character shown in {primary_tag} (original identity, face, hair, colors, and style) "
                f"and {secondary_tag} (complete full-body outfit, proportions, and footwear)"
            )
        else:
            ref_phrase = f"the exact same character from {primary_tag}"
        high_level = (
            f"Rotate the camera 90 degrees to show a strict full-body side profile view facing right of {ref_phrase} on {bg_desc}."
        )
        desc_plain = (
            f"Strict 90-degree side profile full-body view facing right of {ref_phrase}, standing upright from head to toe "
            f"in a relaxed neutral standing pose with arms, wrists, and hands resting naturally straight down along the side, entire head, nose profile, hair silhouette, "
            f"outfit, legs, and shoes completely visible with clean headroom and floor margin on {bg_desc}. "
            f"The head and body face purely sideways to the right in true profile (not three-quarter or front-facing).{extra_sfx} "
            f"Soft even studio lighting, single character only, no text, no borders."
        )
        keep_desc = (
            f"The exact character identity, hair color, hairstyle, body proportions, outfit design, colors, textures, "
            f"accessories, and shoes from {primary_tag}"
            + (f" and {secondary_tag}" if has_sec else "")
            + "."
            + (f" Consistent details: {cleaned_extra}." if cleaned_extra else "")
        )
        comp_desc = (
            f"Replace the front-facing pose with a strict 90-degree side profile full-body standing pose facing right from head to toe "
            f"centered on {bg_desc} with soft even studio lighting."
        )
    else:  # "back"
        if has_sec:
            ref_phrase = (
                f"the exact same character shown in {primary_tag} (original hair, outfit design, colors, and style) "
                f"and {secondary_tag} (complete full-body outfit, skirt/pants, proportions, and footwear)"
            )
        else:
            ref_phrase = f"the exact same character from {primary_tag}"
        high_level = (
            f"Rotate the camera 180 degrees to show a straight full-body back/rear view of {ref_phrase} standing facing strictly away from the camera on {bg_desc}."
        )
        desc_plain = (
            f"Full-body straight back/rear view of {ref_phrase}, standing completely facing away from the camera from head to toe "
            f"in a relaxed neutral standing pose (both arms, wrists, and hands clearly visible slightly away from the torso), entire head, back of the hairstyle, back of the outfit, "
            f"back of the legs, and heels of the shoes completely visible with clean headroom and floor margin on {bg_desc}. "
            f"Show only the back of the head and back of the body with the head facing strictly straight away (never turning or looking back toward the camera).{extra_sfx} "
            f"Soft even studio lighting, single character only, no text, no borders."
        )
        keep_desc = (
            f"The exact character hair color, hairstyle back volume, body proportions, outfit design, colors, textures, "
            f"accessories, and footwear from {primary_tag}"
            + (f" and {secondary_tag}" if has_sec else "")
            + "."
            + (f" Consistent details: {cleaned_extra}." if cleaned_extra else "")
        )
        comp_desc = (
            f"Discard the front-facing pose and show a straight 180-degree rear/back full-body standing view from head to toe "
            f"(facing completely away, showing only the back of the head and back of the outfit) centered on {bg_desc} with soft even studio lighting."
        )

    if use_ideogram_json:
        payload = {
            "instruction_caption": {
                "high_level_instruction": high_level,
                "content_change_instructions": [
                    {
                        "type": "scene_modify" if sk in ("face", "front") else "perspective_shift",
                        "desc": desc_plain,
                    }
                ],
                "content_that_stay_the_same": [
                    {
                        "type": "character_reference:character_same",
                        "desc": keep_desc,
                    }
                ],
                "style_change_instructions": [
                    {
                        "type": "composition_change",
                        "desc": comp_desc,
                    }
                ],
                "style_that_stay_the_same": [
                    {
                        "type": "style_reference",
                        "desc": (
                            f"The exact visual style, rendering medium, linework or photographic realism, and natural color palette "
                            f"of {primary_tag}, under soft even neutral studio lighting."
                        ),
                    }
                ],
            }
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    return desc_plain


def _extract_studio_fg_mask_and_bbox(rgb_u8: np.ndarray, target_bg_rgb: tuple) -> tuple:
    """Detect uniform outer studio background via border-connected flood fill guarded by color
    distance + Sobel gradient, equalize ONLY the outer studio background to exact `target_bg_rgb`
    (eliminating vertical brightness seams between stitched panels while protecting white clothing),
    and return (cleaned_rgb_u8, (bx1, by1, bx2, by2), bg_was_uniform)."""
    h, w = rgb_u8.shape[:2]
    full_bbox = (0, 0, w, h)
    if h < 32 or w < 32:
        return rgb_u8.copy(), full_bbox, False

    strip = max(3, min(10, int(round(min(h, w) * 0.015))))
    border_pixels = np.concatenate([
        rgb_u8[:strip, :, :].reshape(-1, 3),
        rgb_u8[-strip:, :, :].reshape(-1, 3),
        rgb_u8[:, :strip, :].reshape(-1, 3),
        rgb_u8[:, -strip:, :].reshape(-1, 3),
    ], axis=0).astype(np.float32)

    b_med = np.median(border_pixels, axis=0)
    b_std = float(np.std(border_pixels - b_med[None, :]))
    # Guard: skip background replacement if border looks like a real scenic background
    if b_std > 28.0:
        return rgb_u8.copy(), full_bbox, False

    # Check luminance match with expected studio backdrop polarity (don't erase deliberate dark backgrounds)
    tgt_lum = 0.299 * target_bg_rgb[0] + 0.587 * target_bg_rgb[1] + 0.114 * target_bg_rgb[2]
    med_lum = float(0.299 * b_med[0] + 0.587 * b_med[1] + 0.114 * b_med[2])
    if abs(tgt_lum - med_lum) > 95.0:
        return rgb_u8.copy(), full_bbox, False

    diff = rgb_u8.astype(np.float32) - b_med[None, None, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))

    # Gradient barrier prevents leaking across subtle outlines of white garments touching the border
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    bg_cand = ((dist <= 22.0) & (grad <= 28.0)).astype(np.uint8)
    n_cc, labels = cv2.connectedComponents(bg_cand, connectivity=4)
    if n_cc <= 1:
        return rgb_u8.copy(), full_bbox, False

    border_ids = np.unique(np.concatenate([
        labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]
    ]))
    border_ids = border_ids[border_ids > 0]
    if border_ids.size == 0:
        return rgb_u8.copy(), full_bbox, False

    outer_bg = np.isin(labels, border_ids)
    # Also softly absorb anti-aliased fringe pixels right adjacent to outer_bg with low color distance
    outer_bg_u8 = outer_bg.astype(np.uint8)
    dil = cv2.dilate(outer_bg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    fringe_bg = (dil > 0) & (~outer_bg) & (dist <= 30.0)
    final_bg = outer_bg | fringe_bg
    fg_raw = (~final_bg).astype(np.uint8)

    # Remove tiny dust speckles (< 0.12% of panel area) when finding tight bbox
    fg_n, fg_lbl, fg_stats, _ = cv2.connectedComponentsWithStats(fg_raw, connectivity=8)
    min_area = max(24, int(round(h * w * 0.0012)))
    keep_fg = np.zeros_like(fg_raw)
    for cid in range(1, fg_n):
        if int(fg_stats[cid, cv2.CC_STAT_AREA]) >= min_area:
            keep_fg[fg_lbl == cid] = 1

    fg_area = int(keep_fg.sum())
    if fg_area < int(h * w * 0.03) or fg_area > int(h * w * 0.97):
        return rgb_u8.copy(), full_bbox, False

    ys, xs = np.where(keep_fg > 0)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    # Smooth 3px edge feather strictly on outer studio background transition
    fg_f = (1.0 - outer_bg_u8.astype(np.float32))
    fg_f = np.where(fringe_bg, np.clip((dist - 10.0) / 22.0, 0.0, 1.0), fg_f).astype(np.float32)
    edge_blur = cv2.GaussianBlur(fg_f, (3, 3), 0.75)
    # Lock interior foreground to exact 1.0 so character texture/colors stay bit-exact
    core_fg = cv2.erode(fg_raw, np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
    alpha = np.where(core_fg, 1.0, edge_blur).astype(np.float32)
    alpha3 = alpha[:, :, None]

    tgt_arr = np.array(target_bg_rgb, dtype=np.float32)[None, None, :]
    cleaned = np.clip(rgb_u8.astype(np.float32) * alpha3 + tgt_arr * (1.0 - alpha3) + 0.5, 0, 255).astype(np.uint8)
    return cleaned, bbox, True


def stitch_4col_char_sheet(
    panel_pils: list,
    out_w: int,
    out_h: int,
    bg_style: str = "white",
) -> Image.Image:
    """Stitch [face_closeup, front_full, side_full, back_full] into a seamless horizontal
    4-column character turnaround sheet of exact size (out_w, out_h) with:
      - border-connected studio background equalization (eliminates column seams),
      - unified head-top & floor baseline height alignment across Columns 2, 3, and 4,
      - balanced framing for Column 1 (Face Close-up)."""
    if not panel_pils or len(panel_pils) != 4:
        raise ValueError("Expected exactly 4 panel PIL images: [face, front, side, back].")

    tw = max(128, int(out_w))
    th = max(64, int(out_h))
    bg_key = str(bg_style or "white").strip().lower()
    bg_rgb = CHAR_SHEET_BG_COLOR_MAP.get(bg_key, (255, 255, 255))

    col_x = [int(round(i * float(tw) / 4.0)) for i in range(5)]
    col_ws = [max(1, col_x[i + 1] - col_x[i]) for i in range(4)]

    cleaned_items = []
    for p_img in panel_pils:
        arr = np.asarray(p_img.convert("RGB"), dtype=np.uint8)
        c_rgb, bbox, is_clean = _extract_studio_fg_mask_and_bbox(arr, bg_rgb)
        cleaned_items.append((Image.fromarray(c_rgb, mode="RGB"), bbox, is_clean, arr.shape[1], arr.shape[0]))

    sheet = Image.new("RGB", (tw, th), bg_rgb)

    top_margin = float(th) * 0.065
    floor_y = int(round(float(th) * 0.935))
    target_fig_h = max(32.0, float(floor_y) - top_margin)

    # Full-body Columns 2, 3, 4 (indices 1, 2, 3): equalize rendered height & share floor baseline
    full_caps = []
    for idx in (1, 2, 3):
        _im, (bx1, by1, bx2, by2), _is_clean, _pw, _ph = cleaned_items[idx]
        fw = max(1, bx2 - bx1)
        fh = max(1, by2 - by1)
        max_w = float(col_ws[idx]) * 0.90
        full_caps.append(max_w * (float(fh) / float(fw)))
    common_fig_h = min(target_fig_h, min(full_caps))
    common_fig_h = max(target_fig_h * 0.65, common_fig_h)

    for idx in range(4):
        im_clean, (bx1, by1, bx2, by2), is_clean, pw, ph = cleaned_items[idx]
        cw_i = col_ws[idx]
        x_base = col_x[idx]

        crop_im = im_clean.crop((bx1, by1, bx2, by2)) if is_clean else im_clean
        fg_w, fg_h = crop_im.size
        if idx == 0:
            # Column 1: Face Close-up — fill column nicely preserving aspect ratio
            max_w = float(cw_i) * 0.92
            max_h = float(th) * 0.88
            sc = min(max_w / float(max(1, fg_w)), max_h / float(max(1, fg_h)))
            rw = max(1, min(cw_i, int(round(float(fg_w) * sc))))
            rh = max(1, min(th, int(round(float(fg_h) * sc))))
            res = crop_im.resize((rw, rh), Image.Resampling.LANCZOS)
            px = x_base + (cw_i - rw) // 2
            # If bust touches bottom edge, anchor cleanly at floor_y; otherwise center vertically
            if is_clean and by2 >= ph - 4:
                py = max(0, min(th - rh, floor_y - rh))
            else:
                py = max(0, (th - rh) // 2)
            sheet.paste(res, (px, py))
        else:
            # Columns 2, 3, 4: Full-Body Front / Side / Back — aligned head-top & floor baseline
            max_w = float(cw_i) * 0.92
            sc = min(common_fig_h / float(max(1, fg_h)), max_w / float(max(1, fg_w)))
            rw = max(1, min(cw_i, int(round(float(fg_w) * sc))))
            rh = max(1, min(th, int(round(float(fg_h) * sc))))
            res = crop_im.resize((rw, rh), Image.Resampling.LANCZOS)
            px = x_base + (cw_i - rw) // 2
            py = max(0, min(th - rh, floor_y - rh))
            sheet.paste(res, (px, py))

    return sheet
