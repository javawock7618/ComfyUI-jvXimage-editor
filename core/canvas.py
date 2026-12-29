import math
import os
import struct
import sys
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .color import apply_color_grade_pil, is_color_grade_active
from .utils import (
    MAX_CANVAS_DIM,
    get_temp_storage_dir,
    load_pil_rgba,
    normalize_multiple,
    resolve_stored_path,
    snap_dim,
    tensor_to_pil_rgba,
)

_FONT_MAP_CACHE = None
_FONT_ENTRY_CACHE = None
_FONT_ALIAS_CACHE = None


def _candidate_font_dirs() -> list:
    dirs = []
    if sys.platform.startswith("win"):
        windir = os.environ.get("WINDIR") or r"C:\Windows"
        dirs.append(os.path.join(windir, "Fonts"))
        localapp = os.environ.get("LOCALAPPDATA")
        if localapp:
            dirs.append(os.path.join(localapp, "Microsoft", "Windows", "Fonts"))
    elif sys.platform == "darwin":
        dirs.extend([
            "/System/Library/Fonts",
            "/Library/Fonts",
            os.path.expanduser("~/Library/Fonts"),
        ])
    else:
        dirs.extend([
            "/usr/share/fonts",
            "/usr/local/share/fonts",
            os.path.expanduser("~/.local/share/fonts"),
            os.path.expanduser("~/.fonts"),
        ])
    return [d for d in dirs if d and os.path.isdir(d)]


def _has_non_ascii(s: str) -> bool:
    return any(ord(ch) > 127 for ch in str(s or ""))


def _decode_sfnt_name_bytes(raw: bytes, platform_id: int, encoding_id: int, language_id: int) -> str:
    if not raw:
        return ""
    try:
        if platform_id == 0 or (platform_id == 3 and encoding_id in (0, 1, 10)):
            return raw.decode("utf-16-be", errors="ignore").replace("\x00", "").strip()
        if platform_id == 3 and encoding_id == 2:
            return raw.decode("cp932", errors="ignore").replace("\x00", "").strip()
        if platform_id == 1:
            if encoding_id == 1 or language_id == 11:
                return raw.decode("cp932", errors="ignore").replace("\x00", "").strip()
            if encoding_id == 0:
                return raw.decode("mac_roman", errors="ignore").replace("\x00", "").strip()
    except Exception:
        return ""
    return ""


def _read_sfnt_face_names(f, face_offset: int) -> dict:
    """Read English and localized (Japanese / non-ASCII) names from one SFNT face's `name` table."""
    f.seek(face_offset)
    hdr = f.read(12)
    if len(hdr) < 12:
        return {}
    _sfnt_ver, num_tables = struct.unpack(">4sH", hdr[:6])
    if num_tables <= 0 or num_tables > 256:
        return {}

    name_off = None
    name_len = 0
    tbl_dir = f.read(num_tables * 16)
    if len(tbl_dir) < num_tables * 16:
        return {}
    for i in range(num_tables):
        tag, _chk, off, length = struct.unpack_from(">4sIII", tbl_dir, i * 16)
        if tag == b"name":
            name_off = off
            name_len = length
            break
    if name_off is None or name_len < 6:
        return {}

    f.seek(name_off)
    name_data = f.read(min(name_len, 2 * 1024 * 1024))
    if len(name_data) < 6:
        return {}
    _fmt, count, str_off = struct.unpack_from(">HHH", name_data, 0)
    if count <= 0 or count > 2048 or str_off >= len(name_data):
        return {}

    # Priority buckets: ja_jp > other_non_ascii > en_us
    # Track nameID 1 (family), 2 (subfamily), 4 (full), 16 (typo family), 17 (typo subfamily)
    ja_names = {}
    other_loc_names = {}
    en_names = {}

    for i in range(count):
        rec_pos = 6 + i * 12
        if rec_pos + 12 > len(name_data):
            break
        pid, eid, lid, nid, length, off = struct.unpack_from(">HHHHHH", name_data, rec_pos)
        if nid not in (1, 2, 4, 16, 17) or length <= 0:
            continue
        s_start = str_off + off
        s_end = s_start + length
        if s_start < 0 or s_end > len(name_data):
            continue
        txt = _decode_sfnt_name_bytes(name_data[s_start:s_end], pid, eid, lid)
        if not txt:
            continue

        is_ja = (pid == 3 and lid == 0x0411) or (pid == 1 and (lid == 11 or eid == 1))
        is_en = (pid == 3 and lid == 0x0409) or (pid == 1 and lid == 0) or (pid == 0 and not _has_non_ascii(txt))

        if is_ja:
            if nid not in ja_names or pid == 3:
                ja_names[nid] = txt
        elif is_en:
            if nid not in en_names or pid == 3:
                en_names[nid] = txt
        elif _has_non_ascii(txt):
            if nid not in other_loc_names or pid == 3:
                other_loc_names[nid] = txt

    def _compose(bucket: dict) -> str:
        fam = bucket.get(16) or bucket.get(1) or ""
        sty = bucket.get(17) or bucket.get(2) or ""
        full = bucket.get(4) or ""
        if fam:
            if sty and sty.lower() not in ("regular", "normal", "標準", "レギュラー"):
                if sty.lower() in fam.lower():
                    return fam
                return f"{fam} ({sty})"
            return fam
        return full

    loc_bucket = ja_names if ja_names else other_loc_names
    loc_disp = _compose(loc_bucket)
    en_disp = _compose(en_names)
    return {
        "loc": loc_disp,
        "en": en_disp,
        "loc_fam": (loc_bucket.get(16) or loc_bucket.get(1) or "").strip(),
        "en_fam": (en_names.get(16) or en_names.get(1) or "").strip(),
    }


def _extract_font_faces_info(full_path: str) -> list:
    """Return list of dicts {index, loc, en, loc_fam, en_fam} for all faces in a .ttf/.otf/.ttc file."""
    out = []
    try:
        with open(full_path, "rb") as f:
            magic = f.read(4)
            if magic == b"ttcf":
                hdr = f.read(8)
                if len(hdr) < 8:
                    return out
                _maj, _min, num_fonts = struct.unpack(">HHI", hdr)
                num_fonts = min(int(num_fonts), 32)
                off_bytes = f.read(num_fonts * 4)
                if len(off_bytes) < num_fonts * 4:
                    return out
                offsets = struct.unpack(f">{num_fonts}I", off_bytes)
                for idx, off in enumerate(offsets):
                    info = _read_sfnt_face_names(f, off)
                    if info:
                        info["index"] = idx
                        out.append(info)
            elif magic in (b"\x00\x01\x00\x00", b"OTTO", b"true", b"typ1"):
                info = _read_sfnt_face_names(f, 0)
                if info:
                    info["index"] = 0
                    out.append(info)
    except Exception:
        return []
    return out


def scan_os_fonts(force_refresh: bool = False) -> dict:
    """Scan installed OS TrueType/OpenType fonts (.ttf/.otf/.ttc including all sub-faces)
    and return {display_name: full_path} with localized (Japanese / non-ASCII) names included."""
    global _FONT_MAP_CACHE, _FONT_ENTRY_CACHE, _FONT_ALIAS_CACHE
    if _FONT_MAP_CACHE is not None and not force_refresh:
        return _FONT_MAP_CACHE

    font_entries = {}
    alias_map = {}
    valid_exts = {".ttf", ".otf", ".ttc"}

    def _register_alias(alias_str: str, entry_tuple: tuple):
        al = str(alias_str or "").strip()
        if not al:
            return
        k_low = al.lower()
        if k_low not in alias_map:
            alias_map[k_low] = entry_tuple

    for root_dir in _candidate_font_dirs():
        for dirpath, _dirnames, filenames in os.walk(root_dir):
            for fn in filenames:
                ext = os.path.splitext(fn)[1].lower()
                if ext not in valid_exts:
                    continue
                full_p = os.path.join(dirpath, fn)
                faces = _extract_font_faces_info(full_p)
                if not faces:
                    # Fallback to PIL FreeType metadata
                    disp_fb = ""
                    try:
                        ft = ImageFont.truetype(full_p, 16)
                        fam, sty = ft.getname()
                        fam = str(fam or "").strip()
                        sty = str(sty or "").strip()
                        if fam:
                            disp_fb = f"{fam} ({sty})" if (sty and sty.lower() != "regular") else fam
                    except Exception:
                        disp_fb = ""
                    if not disp_fb:
                        disp_fb = os.path.splitext(fn)[0]
                    faces = [{"index": 0, "loc": "", "en": disp_fb, "loc_fam": "", "en_fam": disp_fb}]

                for face in faces:
                    face_idx = int(face.get("index", 0) or 0)
                    loc = str(face.get("loc") or "").strip()
                    en = str(face.get("en") or "").strip()
                    # Skip vertical-only "@" CJK pseudo-faces (e.g. "@MS Gothic", "@游ゴシック")
                    if loc.startswith("@") or en.startswith("@"):
                        continue
                    if not loc and not en:
                        en = os.path.splitext(fn)[0]

                    if loc and en and loc.lower() != en.lower():
                        disp = f"{loc} / {en}"
                    else:
                        disp = loc or en

                    entry = (full_p, face_idx)
                    if disp not in font_entries:
                        font_entries[disp] = entry
                    _register_alias(disp, entry)
                    _register_alias(loc, entry)
                    _register_alias(en, entry)
                    _register_alias(face.get("loc_fam") or "", entry)
                    _register_alias(face.get("en_fam") or "", entry)

    # Sort localized/Japanese fonts and ASCII fonts cleanly (case-insensitive)
    sorted_items = sorted(font_entries.items(), key=lambda kv: (0 if _has_non_ascii(kv[0]) else 1, kv[0].lower()))
    _FONT_ENTRY_CACHE = dict(sorted_items)
    _FONT_MAP_CACHE = {k: v[0] for k, v in sorted_items}
    _FONT_ALIAS_CACHE = alias_map
    return _FONT_MAP_CACHE


def resolve_font_entry(font_name: str):
    """Resolve a font display name (or localized/English alias) to (full_path, face_index)."""
    if not font_name:
        return None
    scan_os_fonts()
    if font_name in _FONT_ENTRY_CACHE:
        return _FONT_ENTRY_CACHE[font_name]
    low = font_name.strip().lower()
    if low in _FONT_ALIAS_CACHE:
        return _FONT_ALIAS_CACHE[low]
    # Also try splitting bilingual "Localized / English" name
    if " / " in low:
        for part in low.split(" / "):
            p = part.strip()
            if p in _FONT_ALIAS_CACHE:
                return _FONT_ALIAS_CACHE[p]
    return None


def resolve_font_path(font_name: str):
    ent = resolve_font_entry(font_name)
    return ent[0] if ent else None


def _load_pil_font(font_family: str, font_size: int) -> ImageFont.ImageFont:
    sz = max(8, int(round(font_size)))
    if font_family:
        ent = resolve_font_entry(font_family)
        if ent:
            fp, f_idx = ent
            try:
                return ImageFont.truetype(fp, sz, index=int(f_idx))
            except Exception:
                try:
                    return ImageFont.truetype(fp, sz)
                except Exception:
                    pass
    # Preferred CJK-capable fallback fonts across Windows / macOS / Linux
    fallback_candidates = [
        r"C:\Windows\Fonts\YuGothM.ttc",
        r"C:\Windows\Fonts\meiryo.ttc",
        r"C:\Windows\Fonts\msgothic.ttc",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for fp in fallback_candidates:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, sz)
            except Exception:
                continue
    fmap = scan_os_fonts()
    for fp in fmap.values():
        try:
            return ImageFont.truetype(fp, sz)
        except Exception:
            continue
    return ImageFont.load_default()


def _parse_hex_rgb(hex_color: str, default=(255, 255, 255)) -> tuple:
    s = str(hex_color or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) >= 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except Exception:
            pass
    return default


def save_temp_png(pil_img: Image.Image, prefix: str = "out") -> str:
    tmp_dir = get_temp_storage_dir()
    fname = f"{prefix}_{uuid.uuid4().hex[:10]}.png"
    full_path = os.path.join(tmp_dir, fname)
    pil_img.convert("RGB").save(full_path, format="PNG")
    return fname


def render_text_layer_rgba(layer: dict) -> Image.Image:
    """Render a text layer into a tightly fitted RGBA bitmap matching JS measureTextLayerMetrics."""
    raw_text = str(layer.get("text") if layer.get("text") is not None else "Text")
    lines = (raw_text if len(raw_text) > 0 else " ").splitlines() or [" "]
    font_size = max(8, int(round(float(layer.get("fontSize") or 64))))
    stroke_w = max(0, int(round(float(layer.get("strokeWidth") or 0))))
    line_height = max(12, int(round(font_size * 1.25)))
    pad_x = max(8, int(round(font_size * 0.25 + stroke_w)))
    pad_y = max(6, int(round(font_size * 0.20 + stroke_w)))

    font = _load_pil_font(str(layer.get("fontFamily") or "").strip(), font_size)
    tmp_img = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    tmp_draw = ImageDraw.Draw(tmp_img)

    line_widths = []
    for ln in lines:
        try:
            bbox = tmp_draw.textbbox((0, 0), ln or " ", font=font, stroke_width=stroke_w)
            lw = max(1, int(math.ceil(bbox[2] - bbox[0])))
        except Exception:
            lw = max(1, int(round(len(ln or " ") * font_size * 0.6)))
        line_widths.append(lw)

    content_w = max(20, max(line_widths))
    content_h = max(line_height, len(lines) * line_height)
    box_w = max(4, content_w + pad_x * 2)
    box_h = max(4, content_h + pad_y * 2)

    img = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    bg_op = max(0.0, min(1.0, float(layer.get("bgOpacity") or 0.0)))
    if bg_op > 0.001:
        br, bg, bb = _parse_hex_rgb(layer.get("bgColor") or "#000000", (0, 0, 0))
        rad = max(4, int(round(min(box_w, box_h) * 0.08)))
        draw.rounded_rectangle(
            [0, 0, box_w - 1, box_h - 1],
            radius=rad,
            fill=(br, bg, bb, int(round(bg_op * 255.0))),
        )

    tr, tg, tb = _parse_hex_rgb(layer.get("color") or "#ffffff", (255, 255, 255))
    sr, sg, sb = _parse_hex_rgb(layer.get("strokeColor") or "#000000", (0, 0, 0))
    align = str(layer.get("align") or "center").lower()

    for idx, ln in enumerate(lines):
        if not ln:
            continue
        lw = line_widths[idx]
        if align == "left":
            tx = pad_x
        elif align == "right":
            tx = box_w - pad_x - lw
        else:
            tx = int(round((box_w - lw) * 0.5))
        ty = pad_y + idx * line_height + max(0, int(round((line_height - font_size) * 0.25)))
        draw.text(
            (tx, ty),
            ln,
            font=font,
            fill=(tr, tg, tb, 255),
            stroke_width=stroke_w,
            stroke_fill=(sr, sg, sb, 255) if stroke_w > 0 else None,
        )

    return img


def _blend_rgba_onto_rgb(base_rgb_u8: np.ndarray, top_rgba_u8: np.ndarray, blend_mode: str, opacity: float) -> np.ndarray:
    alpha = (top_rgba_u8[:, :, 3:4].astype(np.float32) / 255.0) * max(0.0, min(1.0, float(opacity)))
    if float(alpha.max()) <= 1e-4:
        return base_rgb_u8

    b = base_rgb_u8.astype(np.float32) / 255.0
    s = top_rgba_u8[:, :, :3].astype(np.float32) / 255.0
    bm = str(blend_mode or "normal").lower()

    if bm == "multiply":
        blended = b * s
    elif bm == "screen":
        blended = 1.0 - (1.0 - b) * (1.0 - s)
    elif bm == "overlay":
        blended = np.where(b < 0.5, 2.0 * b * s, 1.0 - 2.0 * (1.0 - b) * (1.0 - s))
    elif bm == "darken":
        blended = np.minimum(b, s)
    elif bm == "lighten":
        blended = np.maximum(b, s)
    elif bm == "add":
        blended = np.clip(b + s, 0.0, 1.0)
    else:
        blended = s

    out = b * (1.0 - alpha) + blended * alpha
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def _place_transformed_layer_rgba(
    src_rgba: Image.Image,
    layer: dict,
    cw: int,
    ch: int,
    is_paint: bool = False,
    is_text: bool = False,
) -> Image.Image:
    sw, sh = src_rgba.size
    if sw <= 0 or sh <= 0:
        return Image.new("RGBA", (cw, ch), (0, 0, 0, 0))

    if is_text:
        base_w, base_h = float(sw), float(sh)
    elif is_paint:
        base_w, base_h = float(cw), float(ch)
    else:
        fit = min(float(cw) / float(sw), float(ch) / float(sh))
        base_w, base_h = float(sw) * fit, float(sh) * fit

    sx = float(layer.get("scaleX", 1.0) or 1.0)
    sy = float(layer.get("scaleY", 1.0) or 1.0)
    tw = max(1, int(round(base_w * sx)))
    th = max(1, int(round(base_h * sy)))

    resized = src_rgba.resize((tw, th), Image.Resampling.LANCZOS) if (tw != sw or th != sh) else src_rgba
    rot_deg = float(layer.get("rotation") or 0.0)
    if abs(rot_deg) > 1e-3:
        # PIL rotate is counter-clockwise; Canvas2D rotate is clockwise -> negate angle
        resized = resized.rotate(-rot_deg, resample=Image.Resampling.BICUBIC, expand=True)

    cx = float(layer.get("x", 0.5)) * float(cw)
    cy = float(layer.get("y", 0.5)) * float(ch)
    rw, rh = resized.size
    paste_x = int(round(cx - rw * 0.5))
    paste_y = int(round(cy - rh * 0.5))

    full = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    full.paste(resized, (paste_x, paste_y), resized)
    return full


def draw_bboxes_on_pil(base_pil: Image.Image, bboxes: list, inside_label: bool = False, draw_labels: bool = True) -> Image.Image:
    """Draw crisp colored bounding boxes (and optional #N tags when draw_labels=True) on a copy of base_pil.
    When inside_label=True, draws the tag strictly INSIDE the top-left of each box so
    the tag never extends above the box top edge or pushes subjects upward."""
    out = base_pil.convert("RGB").copy()
    if not bboxes:
        return out
    w, h = out.size
    draw = ImageDraw.Draw(out)
    line_w = max(2, int(round(min(w, h) * 0.003)))
    font_sz = max(12, min(28, int(round(min(w, h) * 0.022))))
    font = _load_pil_font("", font_sz)

    for idx, bb in enumerate(bboxes):
        if not bb.get("visible", True):
            continue
        x1 = max(0, min(w - 2, int(round(float(bb.get("x", 0.0)) * w))))
        y1 = max(0, min(h - 2, int(round(float(bb.get("y", 0.0)) * h))))
        x2 = max(x1 + 2, min(w - 1, int(round((float(bb.get("x", 0.0)) + float(bb.get("w", 0.0))) * w))))
        y2 = max(y1 + 2, min(h - 1, int(round((float(bb.get("y", 0.0)) + float(bb.get("h", 0.0))) * h))))
        col = _parse_hex_rgb(bb.get("color") or "#ef4444", (239, 68, 68))

        draw.rectangle([x1, y1, x2, y2], outline=col, width=line_w)
        if not draw_labels:
            continue

        label = str(bb.get("_label") or f"#{idx + 1}")
        try:
            tb = draw.textbbox((0, 0), label, font=font)
            tw, th = max(8, tb[2] - tb[0]), max(8, tb[3] - tb[1])
        except Exception:
            tw, th = len(label) * (font_sz // 2 + 2), font_sz
        pad_x, pad_y = 4, 2
        bw_tag = tw + pad_x * 2
        bh_tag = th + pad_y * 2

        if inside_label:
            lx1 = x1 + line_w
            ly1 = y1 + line_w
        else:
            lx1 = x1
            ly1 = max(0, y1 - bh_tag)
        lx2 = min(w - 1, lx1 + bw_tag)
        ly2 = min(h - 1, ly1 + bh_tag)
        draw.rectangle([lx1, ly1, lx2, ly2], fill=col)
        draw.text((lx1 + pad_x, ly1 + pad_y), label, font=font, fill=(255, 255, 255))

    return out


def render_layout_preview_pil(base_pil: Image.Image, bboxes: list, out_w: int, out_h: int) -> Image.Image:
    """Render Before preview image with BBoxes + semi-transparent Ref image overlays (matching Studio canvas)."""
    out = base_pil.convert("RGBA").resize((max(1, int(out_w)), max(1, int(out_h))), Image.Resampling.LANCZOS)
    w, h = out.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    line_w = max(2, int(round(min(w, h) * 0.003)))
    font_sz = max(12, min(24, int(round(min(w, h) * 0.022))))
    font = _load_pil_font("", font_sz)

    for idx, bb in enumerate(bboxes or []):
        if not bb.get("visible", True):
            continue
        x1 = max(0, min(w - 2, int(round(float(bb.get("x", 0.0)) * w))))
        y1 = max(0, min(h - 2, int(round(float(bb.get("y", 0.0)) * h))))
        x2 = max(x1 + 2, min(w - 1, int(round((float(bb.get("x", 0.0)) + float(bb.get("w", 0.0))) * w))))
        y2 = max(y1 + 2, min(h - 1, int(round((float(bb.get("y", 0.0)) + float(bb.get("h", 0.0))) * h))))
        bw, bh = x2 - x1, y2 - y1
        r, g, b = _parse_hex_rgb(bb.get("color") or "#ef4444", (239, 68, 68))

        odraw.rectangle([x1, y1, x2, y2], fill=(r, g, b, 34))

        act = str(bb.get("action") or "edit").strip().lower()
        ref_rel = str(bb.get("refPath") or "").strip()
        if ref_rel and act not in ("remove", "delete", "del") and bw > 4 and bh > 4:
            full_ref = resolve_stored_path(ref_rel)
            if full_ref:
                try:
                    ref_img = load_pil_rgba(full_ref, 0.0)
                    rw0, rh0 = ref_img.size
                    fit = min(float(bw) / float(max(1, rw0)), float(bh) / float(max(1, rh0)))
                    rw = max(1, int(round(rw0 * fit)))
                    rh = max(1, int(round(rh0 * fit)))
                    ref_res = ref_img.resize((rw, rh), Image.Resampling.LANCZOS)
                    arr = np.asarray(ref_res, dtype=np.uint8).copy()
                    arr[:, :, 3] = np.clip(np.round(arr[:, :, 3].astype(np.float32) * 0.55), 0, 255).astype(np.uint8)
                    ref_semi = Image.fromarray(arr, mode="RGBA")
                    rx = x1 + (bw - rw) // 2
                    ry = y1 + (bh - rh) // 2
                    overlay.alpha_composite(ref_semi, (rx, ry))
                except Exception:
                    pass

        odraw.rectangle([x1, y1, x2, y2], outline=(r, g, b, 255), width=line_w)
        act_sfx = " DEL" if act in ("remove", "delete", "del") else (" REP" if act == "replace" else "")
        ref_sfx = " REF" if (ref_rel and act not in ("remove", "delete", "del")) else ""
        tag = f"#{idx + 1}{act_sfx}{ref_sfx}"
        try:
            tb = odraw.textbbox((0, 0), tag, font=font)
            tw, th = max(8, tb[2] - tb[0]), max(8, tb[3] - tb[1])
        except Exception:
            tw, th = len(tag) * (font_sz // 2 + 2), font_sz
        ty1 = max(0, y1 - (th + 6))
        odraw.rectangle([x1, ty1, min(w - 1, x1 + tw + 8), min(h - 1, ty1 + th + 6)], fill=(r, g, b, 240))
        odraw.text((x1 + 4, ty1 + 2), tag, font=font, fill=(255, 255, 255, 255))

    return Image.alpha_composite(out, overlay).convert("RGB")


def single_bbox_mask(cw: int, ch: int, bb: dict) -> np.ndarray:
    m = np.zeros((ch, cw), dtype=np.float32)
    x1 = max(0, min(cw, int(round(float(bb.get("x", 0.0)) * cw))))
    y1 = max(0, min(ch, int(round(float(bb.get("y", 0.0)) * ch))))
    x2 = max(x1, min(cw, int(round((float(bb.get("x", 0.0)) + float(bb.get("w", 0.0))) * cw))))
    y2 = max(y1, min(ch, int(round((float(bb.get("y", 0.0)) + float(bb.get("h", 0.0))) * ch))))
    if x2 > x1 and y2 > y1:
        m[y1:y2, x1:x2] = 1.0
    return m


def single_text_layer_mask(cw: int, ch: int, layer: dict, pad_px: int = 12) -> np.ndarray:
    txt_rgba = render_text_layer_rgba(layer)
    placed = _place_transformed_layer_rgba(txt_rgba, layer, cw, ch, is_text=True)
    alpha = (np.asarray(placed, dtype=np.uint8)[:, :, 3] > 8).astype(np.float32)
    if float(alpha.max()) <= 0.0:
        return alpha
    pad = max(0, int(pad_px))
    if pad > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad * 2 + 1, pad * 2 + 1))
        alpha = np.clip(cv2.dilate(alpha, k, iterations=1), 0.0, 1.0)
    return alpha


def compute_text_layer_norm_bbox(layer: dict, cw: int, ch: int):
    """Return normalized (x, y, w, h) bounding box of a rendered/transformed text layer, or None."""
    if not layer or layer.get("type") != "text" or cw <= 0 or ch <= 0:
        return None
    txt_rgba = render_text_layer_rgba(layer)
    placed = _place_transformed_layer_rgba(txt_rgba, layer, cw, ch, is_text=True)
    alpha = np.asarray(placed, dtype=np.uint8)[:, :, 3]
    ys, xs = np.where(alpha > 8)
    if len(ys) == 0:
        return None
    x1 = float(int(xs.min())) / float(cw)
    y1 = float(int(ys.min())) / float(ch)
    x2 = float(int(xs.max()) + 1) / float(cw)
    y2 = float(int(ys.max()) + 1) / float(ch)
    return (
        max(0.0, min(1.0, x1)),
        max(0.0, min(1.0, y1)),
        max(0.005, min(1.0, x2 - x1)),
        max(0.005, min(1.0, y2 - y1)),
    )


def single_paint_layer_mask(cw: int, ch: int, layer: dict, pad_px: int = 12) -> np.ndarray:
    """Build a dilated float32 [H, W] mask covering non-transparent brush strokes of a paint layer."""
    mask = np.zeros((ch, cw), dtype=np.float32)
    rel_p = str(layer.get("path") or "").strip()
    if not rel_p:
        return mask
    full_p = resolve_stored_path(rel_p)
    if not full_p:
        return mask
    try:
        src_pil = load_pil_rgba(full_p, 0.0)
        placed = _place_transformed_layer_rgba(src_pil, layer, cw, ch, is_paint=True)
        alpha = np.asarray(placed, dtype=np.uint8)[:, :, 3]
        bin_m = (alpha > 12).astype(np.uint8) * 255
        if int(bin_m.max()) == 0:
            return mask
        rad = max(2, int(pad_px))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rad * 2 + 1, rad * 2 + 1))
        dil = cv2.dilate(bin_m, k, iterations=1)
        return (dil > 0).astype(np.float32)
    except Exception:
        return mask


def _build_sketch_spatial_lock(x1_n: float, y1_n: float, x2_n: float, y2_n: float) -> str:
    """Generate an explicit coordinate, scale/close-up, and continuous-background lock clause from drawn paint bounds."""
    x1p = max(0, min(100, int(round(x1_n * 100.0))))
    y1p = max(0, min(100, int(round(y1_n * 100.0))))
    x2p = max(x1p + 1, min(100, int(round(x2_n * 100.0))))
    y2p = max(y1p + 1, min(100, int(round(y2_n * 100.0))))
    w_pct = max(1, x2p - x1p)
    h_pct = max(1, y2p - y1p)
    cx = (x1_n + x2_n) * 0.5
    cy = (y1_n + y2_n) * 0.5

    h_pos = "on the left side of the frame" if cx < 0.42 else ("on the right side of the frame" if cx > 0.58 else "horizontally centered")
    v_pos = "in the upper portion" if cy < 0.40 else ("in the lower portion" if cy > 0.60 else "")
    pos_phrase = f"{h_pos}, {v_pos}" if v_pos else h_pos

    margins = []
    if x1p >= 18:
        margins.append(
            f"extend continuous natural out-of-focus background across the undrawn left side (x:0%-{x1p}%) "
            f"with NO blank white paper or vertical split"
        )
    if x2p <= 82:
        margins.append(
            f"extend continuous natural out-of-focus background across the undrawn right side (x:{x2p}%-100%) "
            f"with NO blank white paper or vertical split"
        )
    if y1p >= 18:
        margins.append(f"extend matching natural background across the undrawn top area (y:0%-{y1p}%)")
    if y2p <= 82:
        margins.append(f"extend matching natural background across the undrawn bottom area (y:{y2p}%-100%)")

    margin_clause = ("; " + "; ".join(margins)) if margins else ""
    is_edge_to_edge_closeup = (h_pct >= 78 and y1p <= 10 and y2p >= 90)
    if is_edge_to_edge_closeup:
        scale_clause = (
            f" Preserve the exact tight close-up scale filling {h_pct}% of the frame height (y:{y1p}%-{y2p}%, width {w_pct}%), "
            f"cropped at the top and bottom edges exactly as drawn — NEVER zoom out, pull the camera back, shrink the subject, "
            f"add extra torso/shoulders not in the sketch, or recenter into the middle of the frame."
        )
    else:
        scale_clause = (
            f" Preserve the exact drawn scale ({w_pct}%W x {h_pct}%H) and camera distance — "
            f"NEVER zoom out, shrink the subject, pull the camera back, or recenter."
        )
    return (
        f"Strictly lock the drawn subject(s) to their exact sketched position and size "
        f"(x:{x1p}%-{x2p}%, y:{y1p}%-{y2p}%, {pos_phrase}){margin_clause}.{scale_clause}"
    )


def detect_paint_sketch_info(state: dict, cw: int, ch: int, exclude_layer_ids=None) -> dict:
    """Detect whether visible paint layer(s) contain hand-drawn sketch strokes to refine,
    compute exact drawn bounds / spatial lock clause, and classify monochrome line-art vs color rough."""
    bg_layer = state.get("bgLayer") or {}
    has_bg = bool(str(bg_layer.get("path") or "").strip()) and bool(bg_layer.get("visible", True))
    excl = set(exclude_layer_ids or ())
    layers = state.get("layers") or []

    has_image_layer = False
    alpha_union = np.zeros((ch, cw), dtype=np.uint8)
    rgb_accum = np.full((ch, cw, 3), 255, dtype=np.uint8)
    has_sketch_paint = False

    for l in layers:
        if not l.get("visible", True):
            continue
        if l.get("id") in excl:
            continue
        ltype = str(l.get("type") or "image").lower()
        rel_p = str(l.get("path") or "").strip()
        if ltype == "image" and rel_p:
            has_image_layer = True
        elif ltype == "paint" and rel_p:
            if str(l.get("sketchMode") or "refine").lower().strip() == "direct_paint":
                continue
            full_p = resolve_stored_path(rel_p)
            if not full_p:
                continue
            try:
                src_pil = load_pil_rgba(full_p, 0.0)
                placed = _place_transformed_layer_rgba(src_pil, l, cw, ch, is_paint=True)
                p_rgba = np.asarray(placed, dtype=np.uint8)
                a = p_rgba[:, :, 3]
                if int(a.max()) <= 12:
                    continue
                has_sketch_paint = True
                op = max(0.0, min(1.0, float(l.get("opacity", 1.0))))
                eff_a = np.clip(np.round(a.astype(np.float32) * op), 0, 255).astype(np.uint8)
                alpha_union = np.maximum(alpha_union, eff_a)
                rgb_accum = _blend_rgba_onto_rgb(rgb_accum, p_rgba, str(l.get("blendMode") or "normal"), op)
            except Exception:
                continue

    has_base_image = has_bg or has_image_layer
    if not has_sketch_paint:
        return {
            "mode": "",
            "has_sketch_paint": False,
            "has_base_image": has_base_image,
            "paint_coverage": 0.0,
            "bbox_norm": None,
            "spatial_lock": "",
            "is_monochrome_lineart": False,
        }

    drawn = alpha_union > 16
    cov = float(drawn.mean())
    ys, xs = np.where(drawn)
    if ys.size > 0 and xs.size > 0:
        x1_n = float(xs.min()) / float(max(1, cw))
        y1_n = float(ys.min()) / float(max(1, ch))
        x2_n = float(xs.max() + 1) / float(max(1, cw))
        y2_n = float(ys.max() + 1) / float(max(1, ch))
        bbox_norm = (x1_n, y1_n, x2_n, y2_n)
        spatial_lock = _build_sketch_spatial_lock(x1_n, y1_n, x2_n, y2_n)
    else:
        bbox_norm = None
        spatial_lock = ""

    # Classify monochrome line art vs multi-color rough painting on drawn pixels
    pix = rgb_accum[drawn].astype(np.float32)
    if pix.shape[0] > 0:
        sat = np.max(pix, axis=1) - np.min(pix, axis=1)
        med_sat = float(np.median(sat))
        rgb_std = float(np.mean(np.std(pix, axis=0)))
        is_monochrome = (med_sat < 35.0 and rgb_std < 38.0) or (rgb_std < 18.0 and cov < 0.35)
    else:
        is_monochrome = True

    mode = "full_sketch" if (not has_base_image) else "local_sketch"
    return {
        "mode": mode,
        "has_sketch_paint": True,
        "has_base_image": has_base_image,
        "paint_coverage": cov,
        "bbox_norm": bbox_norm,
        "spatial_lock": spatial_lock,
        "is_monochrome_lineart": bool(is_monochrome),
    }


def build_normalized_sketch_input_pil(
    state: dict,
    cw: int,
    ch: int,
    sketch_info: dict,
    exclude_layer_ids=None,
) -> Image.Image:
    """Normalize a full_sketch canvas for diffusion model input without altering the UI canvas:
    - Monochrome line art (whether drawn in white, black, or gray on dark canvas) -> crisp black lines
      on pure white paper (#FFFFFF), matching standard sketch-to-image training distributions.
    - Multi-color rough painting -> preserve painted colors composited onto pure white paper (#FFFFFF)."""
    excl = set(exclude_layer_ids or ())
    layers = state.get("layers") or []
    is_mono = bool((sketch_info or {}).get("is_monochrome_lineart", True))

    working = np.full((ch, cw, 3), 255, dtype=np.uint8)
    alpha_union = np.zeros((ch, cw), dtype=np.float32)

    for l in layers:
        if not l.get("visible", True):
            continue
        if l.get("id") in excl:
            continue
        ltype = str(l.get("type") or "image").lower()
        if ltype == "text":
            if str(l.get("renderMode") or "ai_blend").lower() == "direct_overlay":
                continue
            txt_rgba = render_text_layer_rgba(l)
            placed = _place_transformed_layer_rgba(txt_rgba, l, cw, ch, is_text=True)
            working = _blend_rgba_onto_rgb(
                working,
                np.asarray(placed, dtype=np.uint8),
                str(l.get("blendMode") or "normal"),
                float(l.get("opacity", 1.0)),
            )
        elif ltype == "paint":
            rel_p = str(l.get("path") or "").strip()
            if not rel_p:
                continue
            full_p = resolve_stored_path(rel_p)
            if not full_p:
                continue
            try:
                src_pil = load_pil_rgba(full_p, 0.0)
                placed = _place_transformed_layer_rgba(src_pil, l, cw, ch, is_paint=True)
                p_rgba = np.asarray(placed, dtype=np.uint8)
                op = max(0.0, min(1.0, float(l.get("opacity", 1.0))))
                if is_mono and str(l.get("sketchMode") or "refine").lower().strip() != "direct_paint":
                    a_f = (p_rgba[:, :, 3].astype(np.float32) / 255.0) * op
                    alpha_union = np.maximum(alpha_union, a_f)
                else:
                    working = _blend_rgba_onto_rgb(working, p_rgba, str(l.get("blendMode") or "normal"), op)
            except Exception:
                continue

    if is_mono and float(alpha_union.max()) > 0.0:
        # Balanced graphite strokes (64, 64, 64) on pure white paper (255, 255, 255)
        a_soft = cv2.GaussianBlur(np.clip(alpha_union, 0.0, 1.0), (0, 0), 0.6, borderType=cv2.BORDER_REPLICATE)
        a_soft = np.clip(a_soft * 0.96, 0.0, 1.0)[:, :, None]
        out_f = working.astype(np.float32) * (1.0 - a_soft) + 64.0 * a_soft
        working = np.clip(np.round(out_f), 0, 255).astype(np.uint8)

    return Image.fromarray(working, mode="RGB")


def build_region_mask(cw: int, ch: int, bboxes: list, layers: list, feather_px: int = 0, exclude_layer_ids=None):
    excl = set(exclude_layer_ids or ())
    mask = np.zeros((ch, cw), dtype=np.float32)
    has_mask = False
    for bb in (bboxes or []):
        if not bb.get("visible", True):
            continue
        bm = single_bbox_mask(cw, ch, bb)
        if float(bm.max()) > 0.0:
            mask = np.maximum(mask, bm)
            has_mask = True
    for l in (layers or []):
        if not l.get("visible", True):
            continue
        if l.get("id") in excl:
            continue
        ltype = str(l.get("type") or "image").lower()
        if ltype == "text":
            if str(l.get("renderMode") or "ai_blend") != "ai_blend":
                continue
            tm = single_text_layer_mask(cw, ch, l, pad_px=max(8, int(feather_px) + 4))
            if float(tm.max()) > 0.0:
                mask = np.maximum(mask, tm)
                has_mask = True
        elif ltype == "paint":
            if str(l.get("sketchMode") or "refine").lower().strip() == "direct_paint":
                continue
            pm = single_paint_layer_mask(cw, ch, l, pad_px=max(12, int(feather_px) + 8))
            if float(pm.max()) > 0.0:
                mask = np.maximum(mask, pm)
                has_mask = True

    if has_mask and feather_px and int(feather_px) > 0:
        k = int(feather_px) * 2 + 1
        mask = np.clip(cv2.GaussianBlur(mask, (k, k), 0, borderType=cv2.BORDER_REPLICATE), 0.0, 1.0)
    return mask, has_mask


def apply_text_layers(base_pil: Image.Image, text_layers: list, cw: int, ch: int) -> Image.Image:
    """Composite the given text layers onto base_pil regardless of their renderMode."""
    out_rgb = base_pil.convert("RGB")
    if not text_layers:
        return out_rgb
    tw, th = out_rgb.size
    arr = np.asarray(out_rgb, dtype=np.uint8).copy()
    for l in text_layers:
        if not l.get("visible", True) or l.get("type") != "text":
            continue
        txt_rgba = render_text_layer_rgba(l)
        placed = _place_transformed_layer_rgba(txt_rgba, l, cw, ch, is_text=True)
        if (tw, th) != (cw, ch):
            placed = placed.resize((tw, th), Image.Resampling.LANCZOS)
        arr = _blend_rgba_onto_rgb(
            arr,
            np.asarray(placed, dtype=np.uint8),
            blend_mode=str(l.get("blendMode") or "normal"),
            opacity=float(l.get("opacity", 1.0)),
        )
    return Image.fromarray(arr, mode="RGB")


def apply_direct_overlay_text_layers(base_pil: Image.Image, layers: list, cw: int, ch: int) -> Image.Image:
    direct = [
        l for l in (layers or [])
        if l.get("visible", True)
        and l.get("type") == "text"
        and str(l.get("renderMode") or "ai_blend") == "direct_overlay"
    ]
    return apply_text_layers(base_pil, direct, cw, ch)


def compose_editor_canvas(
    state: dict,
    base_image=None,
    include_direct_text: bool = False,
    default_multiple: int = 8,
    exclude_layer_ids=None,
):
    """Flatten BG layer + Image/RAW/Paint/Text layers into composite_pil, annotated_pil, and region mask."""
    canvas_cfg = state.get("canvas") or {}
    mult = normalize_multiple(canvas_cfg.get("multiple"), default=default_multiple)
    cw = snap_dim(canvas_cfg.get("width") or 1024, mult, 64, MAX_CANVAS_DIM)
    ch = snap_dim(canvas_cfg.get("height") or 1024, mult, 64, MAX_CANVAS_DIM)
    bg_rgb = _parse_hex_rgb(canvas_cfg.get("bgColor") or "#111318", (17, 19, 24))

    working = np.full((ch, cw, 3), bg_rgb, dtype=np.uint8)
    has_content = False

    # Optional external base_image tensor
    if base_image is not None:
        try:
            bpil = tensor_to_pil_rgba(base_image).resize((cw, ch), Image.Resampling.LANCZOS)
            working = _blend_rgba_onto_rgb(working, np.asarray(bpil, dtype=np.uint8), "normal", 1.0)
            has_content = True
        except Exception:
            pass

    # Dedicated BG Layer at bottom
    bg_layer = state.get("bgLayer") or {}
    bg_rel = str(bg_layer.get("path") or "").strip()
    if bg_rel and bg_layer.get("visible", True):
        full_bg = resolve_stored_path(bg_rel)
        if full_bg:
            try:
                bg_pil = load_pil_rgba(full_bg, float(bg_layer.get("rawExposure") or 0.0))
                if is_color_grade_active(bg_layer.get("color")):
                    bg_pil = apply_color_grade_pil(bg_pil, bg_layer.get("color"))
                bw0, bh0 = bg_pil.size
                fm = str(bg_layer.get("fitMode") or "contain").lower()
                if fm == "stretch":
                    nw, nh = cw, ch
                elif fm == "cover":
                    fit = max(float(cw) / float(max(1, bw0)), float(ch) / float(max(1, bh0)))
                    nw, nh = max(1, int(round(bw0 * fit))), max(1, int(round(bh0 * fit)))
                else:
                    fit = min(float(cw) / float(max(1, bw0)), float(ch) / float(max(1, bh0)))
                    nw, nh = max(1, int(round(bw0 * fit))), max(1, int(round(bh0 * fit)))
                bg_res = bg_pil.resize((nw, nh), Image.Resampling.LANCZOS)
                full_bg_rgba = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
                full_bg_rgba.paste(bg_res, ((cw - nw) // 2, (ch - nh) // 2), bg_res)
                working = _blend_rgba_onto_rgb(
                    working,
                    np.asarray(full_bg_rgba, dtype=np.uint8),
                    "normal",
                    float(bg_layer.get("opacity", 1.0)),
                )
                has_content = True
            except Exception as e:
                print(f"[ComfyUI-jvXimage-editor] Failed to load BG layer {full_bg}: {e}")

    # Foreground layers bottom-to-top
    excl = set(exclude_layer_ids or ())
    layers = state.get("layers") or []
    for l in layers:
        if not l.get("visible", True):
            continue
        if l.get("id") in excl:
            continue
        ltype = str(l.get("type") or "image").lower()
        if ltype == "text":
            rm = str(l.get("renderMode") or "ai_blend").lower()
            if rm == "direct_overlay" and not include_direct_text:
                continue
            txt_rgba = render_text_layer_rgba(l)
            placed = _place_transformed_layer_rgba(txt_rgba, l, cw, ch, is_text=True)
            working = _blend_rgba_onto_rgb(
                working,
                np.asarray(placed, dtype=np.uint8),
                str(l.get("blendMode") or "normal"),
                float(l.get("opacity", 1.0)),
            )
            has_content = True
        else:
            rel_p = str(l.get("path") or "").strip()
            if not rel_p:
                continue
            full_p = resolve_stored_path(rel_p)
            if not full_p:
                continue
            try:
                src_pil = load_pil_rgba(full_p, float(l.get("rawExposure") or 0.0) if l.get("isRaw") else 0.0)
                if ltype == "image" and is_color_grade_active(l.get("color")):
                    src_pil = apply_color_grade_pil(src_pil, l.get("color"))
                placed = _place_transformed_layer_rgba(src_pil, l, cw, ch, is_paint=(ltype == "paint"))
                working = _blend_rgba_onto_rgb(
                    working,
                    np.asarray(placed, dtype=np.uint8),
                    str(l.get("blendMode") or "normal"),
                    float(l.get("opacity", 1.0)),
                )
                has_content = True
            except Exception as e:
                print(f"[ComfyUI-jvXimage-editor] Failed to composite layer {full_p}: {e}")

    composite_pil = Image.fromarray(working, mode="RGB")
    bboxes = state.get("bboxes") or []
    feather_px = int((state.get("prompt") or {}).get("maskFeather", 8))
    mask_np, has_mask = build_region_mask(cw, ch, bboxes, layers, feather_px=feather_px, exclude_layer_ids=excl)
    return composite_pil, None, mask_np, has_mask, cw, ch, has_content
