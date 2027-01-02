import hashlib
import inspect
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import torch
from PIL import Image, ImageOps

try:
    import comfy
    import comfy.utils
except Exception:
    comfy = None

try:
    import folder_paths
except Exception:
    folder_paths = None

try:
    import nodes as comfy_nodes
except Exception:
    comfy_nodes = None

try:
    from server import PromptServer
except Exception:
    PromptServer = None

try:
    import rawpy
    RAWPY_AVAILABLE = True
except Exception:
    rawpy = None
    RAWPY_AVAILABLE = False

MAX_CANVAS_DIM = 8192

RAW_EXTENSIONS = {
    ".dng", ".arw", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2",
    ".pef", ".srw", ".raw", ".3fr", ".iiq", ".kdc", ".mrw", ".nrw",
    ".sr2", ".x3f",
}

COLOR_NAME_MAP = {
    "#ef4444": "red",
    "#3b82f6": "blue",
    "#22c55e": "green",
    "#eab308": "yellow",
    "#a855f7": "purple",
    "#06b6d4": "cyan",
    "#f97316": "orange",
    "#ec4899": "pink",
}

_TRANSLATE_CACHE = {}
_TRANSLATE_FAIL_CACHE = {}
_TRANSLATE_COOLDOWN_UNTIL = {}
_TRANSLATE_LAST_FALLBACK_LOG = 0.0

_OFFLINE_JA_GLOSSARY = [
    ("アコースティックギター", "acoustic guitar"),
    ("アコギ", "acoustic guitar"),
    ("エレキギター", "electric guitar"),
    ("エレクトリックギター", "electric guitar"),
    ("エレキベース", "electric bass"),
    ("エレキ", "electric guitar"),
    ("後ろ姿で椅子に座る女性", "a woman sitting on the chair seen from behind (back view)"),
    ("後ろ姿で座る女性", "a woman sitting down seen from behind (back view)"),
    ("椅子に座る女性", "a woman sitting on the chair"),
    ("後ろ姿の女性", "a woman seen from behind (back view)"),
    ("後ろ姿で座る", "sitting down seen from behind (back view)"),
    ("椅子に座って", "sitting on the chair, "),
    ("椅子に座る", "sitting on the chair"),
    ("後ろ姿で", "seen from behind (back view), "),
    ("後姿で", "seen from behind (back view), "),
    ("後ろ姿", "seen from behind (back view)"),
    ("後姿", "seen from behind (back view)"),
    ("後ろ向き", "facing away from the camera (back view)"),
    ("背面", "rear back view"),
    ("正面を向く", "facing forward"),
    ("正面", "front view"),
    ("横向き", "side view"),
    ("横顔", "side profile"),
    ("全身", "full body"),
    ("着せ替え", "try on outfit"),
    ("着替えさせる", "dress in outfit"),
    ("着替える", "change outfit"),
    ("着せる", "dress in"),
    ("着せて", "dress in"),
    ("試着", "try on"),
    ("セーラー服", "sailor uniform"),
    ("学生服", "school uniform"),
    ("ブレザー", "blazer"),
    ("制服", "uniform"),
    ("ワンピース", "one-piece dress"),
    ("ドレス", "dress"),
    ("スカート", "skirt"),
    ("ジャケット", "jacket"),
    ("パーカー", "hoodie"),
    ("セーター", "sweater"),
    ("Tシャツ", "t-shirt"),
    ("シャツ", "shirt"),
    ("コート", "coat"),
    ("ズボン", "pants"),
    ("ジーンズ", "jeans"),
    ("水着", "swimsuit"),
    ("ビキニ", "bikini"),
    ("着物", "kimono"),
    ("浴衣", "yukata"),
    ("スニーカー", "sneakers"),
    ("ブーツ", "boots"),
    ("靴下", "socks"),
    ("靴", "shoes"),
    ("帽子", "hat"),
    ("サングラス", "sunglasses"),
    ("眼鏡", "glasses"),
    ("メガネ", "glasses"),
    ("削除して", "remove"),
    ("削除", "remove"),
    ("消去して", "remove"),
    ("消去", "remove"),
    ("消して", "remove"),
    ("消す", "remove"),
    ("置き換える", "replace with"),
    ("変更する", "change to"),
    ("座っている", "sitting down"),
    ("座って", "sitting down, "),
    ("座る", "sitting down"),
    ("立っている", "standing"),
    ("立つ", "standing"),
    ("歩いている", "walking"),
    ("歩く", "walking"),
    ("走っている", "running"),
    ("走る", "running"),
    ("笑顔", "smiling"),
    ("笑う", "smiling"),
    ("寝ている", "lying down"),
    ("横になる", "lying down"),
    ("女性", "woman"),
    ("女の子", "girl"),
    ("少女", "young girl"),
    ("男性", "man"),
    ("人物", "person"),
    ("マーモット", "marmot"),
    ("レッサーパンダ", "red panda"),
    ("猫", "cat"),
    ("犬", "dog"),
    ("椅子", "chair"),
    ("机の上", "on the desk"),
    ("机", "desk"),
    ("ベッドの上", "on the bed"),
    ("ベッド", "bed"),
    ("青空", "blue sky"),
    ("夕暮れ", "sunset"),
    ("夜景", "night view"),
    ("夜", "night"),
    ("部屋", "room"),
    ("背景", "background"),
]


def _offline_ja_fallback(text: str) -> str:
    out = str(text or "")
    for ja, en in _OFFLINE_JA_GLOSSARY:
        if ja in out:
            out = out.replace(ja, f" {en} ")
    out = re.sub(r"[、。]+", ", ", out)
    out = re.sub(r"\s+", " ", out).strip(" ,")
    return out if out else str(text or "")

_OUTPAINT_LORA_CACHE = {}


def is_raw_filename(filename: str) -> bool:
    ext = os.path.splitext(str(filename or ""))[1].lower()
    return ext in RAW_EXTENSIONS


def get_input_storage_dir() -> str:
    if folder_paths is not None and hasattr(folder_paths, "get_input_directory"):
        base = folder_paths.get_input_directory()
    else:
        base = os.path.abspath("input")
    d = os.path.join(base, "jvx_image_editor")
    os.makedirs(d, exist_ok=True)
    return d


def get_temp_storage_dir() -> str:
    if folder_paths is not None and hasattr(folder_paths, "get_temp_directory"):
        base = folder_paths.get_temp_directory()
    else:
        base = os.path.abspath("temp")
    d = os.path.join(base, "jvx_image_editor")
    os.makedirs(d, exist_ok=True)
    return d


def resolve_stored_path(rel_path: str):
    """Safely resolve a stored relative path under input/jvx_image_editor or temp/jvx_image_editor."""
    if not rel_path or not isinstance(rel_path, str):
        return None
    norm = rel_path.replace("\\", "/").strip().lstrip("/")
    if not norm or ".." in norm.split("/"):
        return None

    in_dir = os.path.abspath(get_input_storage_dir())
    tmp_dir = os.path.abspath(get_temp_storage_dir())

    candidates = []
    if norm.startswith("temp/"):
        sub = norm[5:]
        candidates.append((tmp_dir, os.path.abspath(os.path.join(tmp_dir, sub))))
    elif norm.startswith("input/"):
        sub = norm[6:]
        candidates.append((in_dir, os.path.abspath(os.path.join(in_dir, sub))))
    else:
        candidates.append((in_dir, os.path.abspath(os.path.join(in_dir, norm))))
        candidates.append((tmp_dir, os.path.abspath(os.path.join(tmp_dir, norm))))

    for root_dir, full_p in candidates:
        try:
            if os.path.commonpath([root_dir, full_p]) == root_dir and os.path.isfile(full_p):
                return full_p
        except ValueError:
            continue
    return None


def load_pil_rgba(full_path: str, raw_exposure: float = 0.0) -> Image.Image:
    """Load standard image or Camera RAW (.dng, .arw, .cr2, .cr3, .nef, .raf, ...) as PIL RGBA."""
    if is_raw_filename(full_path):
        if not RAWPY_AVAILABLE or rawpy is None:
            raise RuntimeError(
                f"Cannot open Camera RAW file '{os.path.basename(full_path)}': 'rawpy' is not installed. "
                "Install it with: pip install rawpy"
            )
        ev = max(-3.0, min(3.0, float(raw_exposure or 0.0)))
        exp_shift = float(2.0 ** ev)
        with rawpy.imread(full_path) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=True,
                output_bps=8,
                exp_shift=exp_shift,
                exp_preserve_highlights=0.5,
            )
        return Image.fromarray(rgb, mode="RGB").convert("RGBA")

    img = Image.open(full_path)
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    return img.convert("RGBA")


def pil_to_tensor(pil_img: Image.Image) -> torch.Tensor:
    rgb = pil_img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)


def tensor_to_pil_rgba(t: torch.Tensor) -> Image.Image:
    x = t.detach().cpu().float()
    if x.ndim == 4:
        x = x[0]
    arr = (x.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    if arr.ndim == 2:
        return Image.fromarray(arr, mode="L").convert("RGBA")
    if arr.shape[2] == 4:
        return Image.fromarray(arr, mode="RGBA")
    return Image.fromarray(arr[:, :, :3], mode="RGB").convert("RGBA")


def normalize_multiple(val, default: int = 8) -> int:
    try:
        m = int(round(float(val)))
        return max(1, min(256, m)) if m >= 1 else int(default)
    except Exception:
        return max(1, min(256, int(default or 8)))


def snap_dim(val, multiple: int = 8, min_dim: int = 64, max_dim: int = MAX_CANVAS_DIM) -> int:
    mult = normalize_multiple(multiple, default=8)
    lo = max(mult, ((int(min_dim) + mult - 1) // mult) * mult)
    hi = max(lo, (int(max_dim) // mult) * mult)
    try:
        n = int(round(float(val)))
    except Exception:
        n = 1024
    n = max(lo, min(hi, n))
    return max(lo, min(hi, int(round(n / float(mult))) * mult))


def strip_quotes(s: str) -> str:
    txt = str(s or "").strip()
    while len(txt) >= 2 and (
        (txt[0] == '"' and txt[-1] == '"')
        or (txt[0] == "'" and txt[-1] == "'")
        or (txt[0] == "「" and txt[-1] == "」")
        or (txt[0] == "『" and txt[-1] == "』")
    ):
        txt = txt[1:-1].strip()
    return txt


def contains_non_ascii(s: str) -> bool:
    return any(ord(c) > 127 for c in str(s or ""))


def image_content_hash(pil_img: Image.Image) -> str:
    if pil_img is None:
        return "none"
    try:
        small = pil_img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        return hashlib.sha1(f"{pil_img.size[0]}x{pil_img.size[1]}:".encode() + small.tobytes()).hexdigest()[:16]
    except Exception:
        return "none"


_QUOTED_LITERAL_RE = re.compile(
    r"「([^「」\r\n]+)」"
    r"|『([^『』\r\n]+)』"
    r'|\"([^\"\r\n]+)\"'
    r"|“([^“”\r\n]+)”"
    r"|”([^“”\r\n]+)”"
    r"|＂([^＂\r\n]+)＂"
)


def translate_to_english(text: str) -> str:
    """Translate non-English text to English while preserving:
    - Reference tags: <imageN>, <Picture N>, <Subject N>
    - Quoted literal text: 「...」, 『...』, "...", “...”, ”...”, ＂...＂
      (kept verbatim in original language inside ASCII quotes for text/signage rendering)."""
    src = str(text or "").strip()
    if not src or not contains_non_ascii(src):
        return src
    cached = _TRANSLATE_CACHE.get(src)
    if cached is not None:
        return cached

    # 1) Protect reference tags from being mangled by machine translation
    placeholders = {}

    def _protect_tag(m):
        key = f"__JVXTAG{len(placeholders)}__"
        placeholders[key] = m.group(0)
        return key

    masked = re.sub(r"<(?:image\s*\d+|Picture\s*\d+|Subject\s*\d+)>", _protect_tag, src, flags=re.IGNORECASE)

    # 2) Protect quoted literal phrases (「...」, 『...』, "...", “...”, ”...”, ＂...＂)
    lit_placeholders = {}

    def _protect_lit(m):
        inner = next((g for g in m.groups() if g is not None), "")
        if not inner:
            return m.group(0)
        key = f"JVXLIT{len(lit_placeholders)}END"
        lit_placeholders[key] = inner
        return f'"{key}"'

    masked = _QUOTED_LITERAL_RE.sub(_protect_lit, masked)

    def _restore_all(s_in: str) -> str:
        out_s = s_in
        for key, orig_lit in lit_placeholders.items():
            # Clean any extra spaces MT may add inside quotes around the token
            out_s = re.sub(
                rf'(["“”])\s*{re.escape(key)}\s*(["“”])',
                lambda _m, v=orig_lit: f'"{v}"',
                out_s,
                flags=re.IGNORECASE,
            )
            out_s = re.sub(re.escape(key), lambda _m, v=orig_lit: v, out_s, flags=re.IGNORECASE)
        for key, orig_tag in placeholders.items():
            out_s = re.sub(re.escape(key), lambda _m, v=orig_tag: v, out_s, flags=re.IGNORECASE)
        return out_s

    # If everything non-ASCII was inside protected quotes, no MT call is needed
    if not contains_non_ascii(masked):
        res = _restore_all(masked)
        if len(_TRANSLATE_CACHE) >= 256:
            _TRANSLATE_CACHE.clear()
        _TRANSLATE_CACHE[src] = res
        return res

    global _TRANSLATE_LAST_FALLBACK_LOG
    now = time.monotonic()

    # Reuse recent fallback result within TTL to prevent repeated API hammering on rate limit
    fail_entry = _TRANSLATE_FAIL_CACHE.get(src)
    if fail_entry is not None:
        exp_ts, fb_val = fail_entry
        if now < exp_ts:
            return fb_val
        _TRANSLATE_FAIL_CACHE.pop(src, None)

    def _try_google_gtx(q_txt: str) -> str:
        qs = urllib.parse.urlencode({
            "client": "gtx",
            "sl": "auto",
            "tl": "en",
            "dt": "t",
            "q": q_txt,
        })
        url = f"https://translate.googleapis.com/translate_a/single?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], list):
            parts = [str(seg[0]) for seg in data[0] if isinstance(seg, list) and len(seg) > 0 and seg[0]]
            return "".join(parts).strip()
        return ""

    def _try_google_clients5(q_txt: str) -> str:
        qs = urllib.parse.urlencode({
            "client": "dict-chrome-ex",
            "sl": "auto",
            "tl": "en",
            "q": q_txt,
        })
        url = f"https://clients5.google.com/translate_a/t?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, list) and len(data) > 0:
            first = data[0]
            if isinstance(first, list) and len(first) > 0 and isinstance(first[0], str):
                return first[0].strip()
            if isinstance(first, str):
                return first.strip()
        return ""

    def _try_mymemory(q_txt: str) -> str:
        has_jp = bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", q_txt))
        langpair = "ja|en" if has_jp else "autodetect|en"
        qs = urllib.parse.urlencode({
            "q": q_txt[:490],
            "langpair": langpair,
        })
        url = f"https://api.mymemory.translated.net/get?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict) and int(data.get("responseStatus") or 0) == 200:
            tr_txt = str((data.get("responseData") or {}).get("translatedText") or "").strip()
            if tr_txt and "MYMEMORY WARNING" not in tr_txt.upper():
                return tr_txt
        return ""

    providers = (
        ("google_gtx", _try_google_gtx),
        ("google_clients5", _try_google_clients5),
        ("mymemory", _try_mymemory),
    )

    translated = ""
    last_err = None
    for pname, pfn in providers:
        if now < float(_TRANSLATE_COOLDOWN_UNTIL.get(pname, 0.0)):
            continue
        try:
            cand = pfn(masked)
            if cand:
                translated = cand
                break
        except urllib.error.HTTPError as e:
            last_err = e
            cooldown = 180.0 if int(getattr(e, "code", 0)) == 429 else 45.0
            _TRANSLATE_COOLDOWN_UNTIL[pname] = now + cooldown
        except Exception as e:
            last_err = e
            _TRANSLATE_COOLDOWN_UNTIL[pname] = now + 45.0

    if not translated:
        fb = _restore_all(_offline_ja_fallback(masked))
        if len(_TRANSLATE_FAIL_CACHE) >= 128:
            _TRANSLATE_FAIL_CACHE.clear()
        _TRANSLATE_FAIL_CACHE[src] = (now + 60.0, fb)
        if now - _TRANSLATE_LAST_FALLBACK_LOG >= 60.0:
            _TRANSLATE_LAST_FALLBACK_LOG = now
            reason = str(last_err) if last_err is not None else "all providers cooling down"
            print(
                f"[ComfyUI-jvXimage-editor] Online translation unavailable ({reason}); "
                "using local fallback (cooling down to prevent 429)."
            )
        return fb

    if not translated:
        return src

    translated = _restore_all(translated)

    if len(_TRANSLATE_CACHE) >= 256:
        _TRANSLATE_CACHE.clear()
    _TRANSLATE_CACHE[src] = translated
    return translated


def emit_editor_status(unique_id, text: str, stage_idx: int = 0, stage_total: int = 1, phase: str = "running"):
    if PromptServer is None or getattr(PromptServer, "instance", None) is None:
        return
    if unique_id is None:
        return
    try:
        PromptServer.instance.send_sync(
            "jvx_image_editor_status",
            {
                "node": str(unique_id),
                "text": str(text or ""),
                "stage_idx": int(stage_idx),
                "stage_total": max(1, int(stage_total)),
                "phase": str(phase or "running"),
            },
        )
    except Exception:
        pass


def has_comfy_node(node_name: str) -> bool:
    if comfy_nodes is None:
        return False
    mappings = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", None)
    return isinstance(mappings, dict) and node_name in mappings


def invoke_comfy_node(node_name: str, **kwargs):
    """Invoke a registered ComfyUI node (supports both V1 FUNCTION nodes and V3 ComfyNode.execute)."""
    if comfy_nodes is None:
        raise RuntimeError(f"ComfyUI 'nodes' module unavailable; cannot invoke {node_name}.")
    mappings = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {})
    cls = mappings.get(node_name)
    if cls is None:
        raise RuntimeError(f"ComfyUI node '{node_name}' is not installed/registered.")

    # Resolve callable (V1 FUNCTION or V3 execute)
    fn_name = getattr(cls, "FUNCTION", None) or "execute"
    if hasattr(cls, fn_name):
        raw_attr = getattr(cls, fn_name)
        is_cls_or_static = isinstance(
            inspect.getattr_static(cls, fn_name, None),
            (classmethod, staticmethod),
        )
        fn = raw_attr if is_cls_or_static else getattr(cls(), fn_name)
    else:
        inst = cls()
        fn = getattr(inst, "execute")

    # Filter kwargs against real target signature (for ComfyUI V3 EXECUTE_NORMALIZED, inspect cls.execute)
    try:
        sig_target = getattr(cls, "execute", fn) if fn_name == "EXECUTE_NORMALIZED" else fn
        sig = inspect.signature(sig_target)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        call_kw = dict(kwargs) if has_var_kw else {k: v for k, v in kwargs.items() if k in sig.parameters}
    except Exception:
        call_kw = dict(kwargs)

    out = fn(**call_kw)
    # Unwrap ComfyUI V3 NodeOutput / dict {"result": (...)}
    if isinstance(out, dict) and "result" in out:
        out = out["result"]
    elif hasattr(out, "args") and not isinstance(out, (tuple, list)):
        out = out.args
    if not isinstance(out, (tuple, list)):
        out = (out,)
    return tuple(out)


def zero_out_conditioning(conditioning):
    if has_comfy_node("ConditioningZeroOut"):
        try:
            return invoke_comfy_node("ConditioningZeroOut", conditioning=conditioning)[0]
        except Exception:
            pass
    out = []
    for cond_t, meta in (conditioning or []):
        new_meta = dict(meta) if isinstance(meta, dict) else {}
        if "pooled_output" in new_meta and isinstance(new_meta["pooled_output"], torch.Tensor):
            new_meta["pooled_output"] = torch.zeros_like(new_meta["pooled_output"])
        new_t = torch.zeros_like(cond_t) if isinstance(cond_t, torch.Tensor) else cond_t
        out.append([new_t, new_meta])
    return out



def get_vae_downscale_factor(vae, enc_resolution: int = None) -> int:
    if vae is not None:
        for attr in ("downscale_ratio", "spacial_compression_encode", "spatial_compression_ratio"):
            val = getattr(vae, attr, None)
            if callable(val):
                try:
                    val = val()
                except Exception:
                    val = None
            if isinstance(val, (int, float)) and val >= 4:
                return int(round(val))
            if isinstance(val, (tuple, list)) and len(val) >= 1 and isinstance(val[0], (int, float)) and val[0] >= 4:
                return int(round(val[0]))
    return 8


def get_vae_latent_channels(vae, default: int = 16) -> int:
    if vae is not None:
        for attr in ("latent_channels", "z_channels"):
            val = getattr(vae, attr, None)
            if isinstance(val, int) and val > 0:
                return val
        first_stage = getattr(vae, "first_stage_model", None)
        if first_stage is not None:
            for attr in ("latent_channels", "z_channels", "embed_dim"):
                val = getattr(first_stage, attr, None)
                if isinstance(val, int) and val > 0:
                    return val
    return int(default)


LORA_AUTO_CHOICE = "auto (detect outpaint LoRA)"
LORA_UPSTREAM_CHOICE = "upstream (already loaded in model)"
LORA_NONE_CHOICE = "none (base model blur_extend)"


def get_outpaint_lora_choices() -> list:
    choices = [LORA_AUTO_CHOICE, LORA_UPSTREAM_CHOICE, LORA_NONE_CHOICE]
    if folder_paths is not None and hasattr(folder_paths, "get_filename_list"):
        try:
            choices.extend(list(folder_paths.get_filename_list("loras")))
        except Exception:
            pass
    return choices


def _auto_find_outpaint_lora_name(backend_id: str) -> str:
    if folder_paths is None or not hasattr(folder_paths, "get_filename_list"):
        return ""
    try:
        all_loras = list(folder_paths.get_filename_list("loras"))
    except Exception:
        return ""
    bk = str(backend_id or "").strip().lower()
    candidates = []
    for name in all_loras:
        low = str(name).replace("\\", "/").lower()
        if "outpaint" not in low:
            continue
        if bk == "qwen21" and "qwen" in low:
            # Prefer v2 over v1 if both are installed
            score = (2 if "v2" in low else 1, len(low) * -1)
            candidates.append((score, name))
        elif bk == "flux3_klein" and ("flux" in low or "klein" in low):
            score = (2 if ("flux-3" in low or "flux3" in low or "klein" in low) else 1, len(low) * -1)
            candidates.append((score, name))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def resolve_outpaint_lora_model(model, lora_choice: str, strength_model: float, backend_id: str):
    """Return (work_model, outpaint_lora_active: bool, label: str) for Angle Pan-Outpaint."""
    choice = str(lora_choice or LORA_AUTO_CHOICE).strip()
    strength = float(strength_model if strength_model is not None else 1.0)

    if choice == LORA_NONE_CHOICE or abs(strength) < 1e-4:
        return model, False, "OFF (blur_extend)"

    if choice == LORA_UPSTREAM_CHOICE:
        return model, True, "upstream"

    target_lora = _auto_find_outpaint_lora_name(backend_id) if choice in ("", LORA_AUTO_CHOICE) else choice
    if not target_lora:
        print(
            f"[ComfyUI-jvXimage-editor] No matching Outpaint LoRA found in models/loras for '{backend_id}'; "
            "falling back to base model blur_extend."
        )
        return model, False, "auto-fallback (blur_extend)"

    if folder_paths is None:
        return model, False, "unavailable (blur_extend)"

    try:
        import comfy.sd as comfy_sd
        import comfy.utils as comfy_utils
    except Exception:
        comfy_sd = getattr(comfy, "sd", None) if comfy is not None else None
        comfy_utils = getattr(comfy, "utils", None) if comfy is not None else None

    if comfy_sd is None or comfy_utils is None:
        print("[ComfyUI-jvXimage-editor] comfy.sd unavailable for LoRA loading; falling back to blur_extend.")
        return model, False, "unavailable (blur_extend)"

    lora_path = folder_paths.get_full_path("loras", target_lora)
    if not lora_path or not os.path.isfile(lora_path):
        print(f"[ComfyUI-jvXimage-editor] Outpaint LoRA file not found ({target_lora}); falling back to blur_extend.")
        return model, False, "missing (blur_extend)"

    try:
        try:
            mtime = os.path.getmtime(lora_path)
        except Exception:
            mtime = 0.0
        cache_key = (os.path.abspath(lora_path), mtime)
        lora_sd = _OUTPAINT_LORA_CACHE.get(cache_key)
        if lora_sd is None:
            lora_sd = comfy_utils.load_torch_file(lora_path, safe_load=True)
            if len(_OUTPAINT_LORA_CACHE) >= 8:
                _OUTPAINT_LORA_CACHE.clear()
            _OUTPAINT_LORA_CACHE[cache_key] = lora_sd
        patched_model, _ = comfy_sd.load_lora_for_models(model, None, lora_sd, strength, 0.0)
        short_lbl = f"{os.path.basename(target_lora)} ({strength:.2f})"
        print(f"[ComfyUI-jvXimage-editor] Loaded Angle Outpaint LoRA for {backend_id}: {short_lbl}")
        return patched_model, True, short_lbl
    except Exception as e:
        print(f"[ComfyUI-jvXimage-editor] Failed to apply Outpaint LoRA '{target_lora}' ({e}); falling back to blur_extend.")
        return model, False, "load-error (blur_extend)"
MULTI_ANGLE_LORA_AUTO_CHOICE = "auto (detect multi-angle LoRA)"
MULTI_ANGLE_LORA_UPSTREAM_CHOICE = "upstream (already loaded in model)"
MULTI_ANGLE_LORA_NONE_CHOICE = "none (base model direct angle)"

_MULTI_ANGLE_LORA_CACHE = {}


def get_multi_angle_lora_choices() -> list:
    choices = [
        MULTI_ANGLE_LORA_AUTO_CHOICE,
        MULTI_ANGLE_LORA_UPSTREAM_CHOICE,
        MULTI_ANGLE_LORA_NONE_CHOICE,
    ]
    if folder_paths is not None and hasattr(folder_paths, "get_filename_list"):
        try:
            choices.extend(list(folder_paths.get_filename_list("loras")))
        except Exception:
            pass
    return choices


def _auto_find_multi_angle_lora_name(backend_id: str) -> str:
    if folder_paths is None or not hasattr(folder_paths, "get_filename_list"):
        return ""
    try:
        all_loras = list(folder_paths.get_filename_list("loras"))
    except Exception:
        return ""
    bk = str(backend_id or "").strip().lower()
    candidates = []
    for name in all_loras:
        low = str(name).replace("\\", "/").lower()
        if "angle" not in low:
            continue
        if bk == "qwen_edit_2511":
            # Exclude 2.1-specific angle LoRAs (incompatible architecture)
            if "2.1" in low or "2_1" in low or "qwen21" in low:
                continue
            if "2511" in low:
                score = (3, 1 if "multiple" in low or "multi" in low else 0, -len(low))
                candidates.append((score, name))
            elif "qwen" in low and ("multiple" in low or "multi" in low):
                score = (2, 1 if "edit" in low else 0, -len(low))
                candidates.append((score, name))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def resolve_multi_angle_lora_model(model, lora_choice: str, strength_model: float, backend_id: str):
    """Return (work_model, multi_angle_lora_active: bool, label: str) for 360-deg Multi-Angle LoRA."""
    choice = str(lora_choice or MULTI_ANGLE_LORA_AUTO_CHOICE).strip()
    strength = float(strength_model if strength_model is not None else 0.9)

    if choice == MULTI_ANGLE_LORA_NONE_CHOICE or abs(strength) < 1e-4:
        return model, False, "OFF (base model)"

    if choice == MULTI_ANGLE_LORA_UPSTREAM_CHOICE:
        return model, True, "upstream"

    target_lora = _auto_find_multi_angle_lora_name(backend_id) if choice in ("", MULTI_ANGLE_LORA_AUTO_CHOICE) else choice
    if not target_lora:
        print(
            f"[ComfyUI-jvXimage-editor] No matching Multiple-Angles LoRA found in models/loras for '{backend_id}'; "
            "falling back to base model direct camera prompt."
        )
        return model, False, "auto-fallback (base model)"

    if folder_paths is None:
        return model, False, "unavailable (base model)"

    try:
        import comfy.sd as comfy_sd
        import comfy.utils as comfy_utils
    except Exception:
        comfy_sd = getattr(comfy, "sd", None) if comfy is not None else None
        comfy_utils = getattr(comfy, "utils", None) if comfy is not None else None

    if comfy_sd is None or comfy_utils is None:
        print("[ComfyUI-jvXimage-editor] comfy.sd unavailable for LoRA loading; falling back to base model.")
        return model, False, "unavailable (base model)"

    lora_path = folder_paths.get_full_path("loras", target_lora)
    if not lora_path or not os.path.isfile(lora_path):
        print(f"[ComfyUI-jvXimage-editor] Multiple-Angles LoRA file not found ({target_lora}); falling back to base model.")
        return model, False, "missing (base model)"

    try:
        try:
            mtime = os.path.getmtime(lora_path)
        except Exception:
            mtime = 0.0
        cache_key = (os.path.abspath(lora_path), mtime)
        lora_sd = _MULTI_ANGLE_LORA_CACHE.get(cache_key)
        if lora_sd is None:
            lora_sd = comfy_utils.load_torch_file(lora_path, safe_load=True)
            if len(_MULTI_ANGLE_LORA_CACHE) >= 8:
                _MULTI_ANGLE_LORA_CACHE.clear()
            _MULTI_ANGLE_LORA_CACHE[cache_key] = lora_sd
        patched_model, _ = comfy_sd.load_lora_for_models(model, None, lora_sd, strength, 0.0)
        short_lbl = f"{os.path.basename(target_lora)} ({strength:.2f})"
        print(f"[ComfyUI-jvXimage-editor] Loaded Multiple-Angles LoRA for {backend_id}: {short_lbl}")
        return patched_model, True, short_lbl
    except Exception as e:
        print(f"[ComfyUI-jvXimage-editor] Failed to apply Multiple-Angles LoRA '{target_lora}' ({e}); falling back to base model.")
        return model, False, "load-error (base model)"
MAGIC_PROMPT_LORA_AUTO_CHOICE = "auto (detect magic prompt LoRA)"
MAGIC_PROMPT_LORA_NONE_CHOICE = "none (off)"

_MAGIC_PROMPT_LORA_CACHE = {}


def get_magic_prompt_lora_choices() -> list:
    choices = [
        MAGIC_PROMPT_LORA_AUTO_CHOICE,
        MAGIC_PROMPT_LORA_NONE_CHOICE,
    ]
    if folder_paths is not None and hasattr(folder_paths, "get_filename_list"):
        try:
            choices.extend(list(folder_paths.get_filename_list("loras")))
        except Exception:
            pass
    return choices


def _auto_find_magic_prompt_lora_name(backend_id: str) -> str:
    if folder_paths is None or not hasattr(folder_paths, "get_filename_list"):
        return ""
    try:
        all_loras = list(folder_paths.get_filename_list("loras"))
    except Exception:
        return ""
    bk = str(backend_id or "").strip().lower()
    candidates = []
    for name in all_loras:
        low = str(name).replace("\\", "/").lower()
        if "magic" not in low:
            continue
        if bk == "ideogram_46":
            if "ideogram" in low and ("4.6" in low or "4_6" in low or "46" in low):
                score = (3, 1 if "prompt" in low else 0, -len(low))
                candidates.append((score, name))
            elif "ideogram" in low:
                score = (2, 1 if "prompt" in low else 0, -len(low))
                candidates.append((score, name))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def resolve_magic_prompt_lora_clip(clip, lora_choice: str, strength_clip: float, backend_id: str):
    """Return (patched_clip_or_None, active: bool, label: str) for CLIP-only MagicPrompt LoRA.
    Never mutates the original `clip` (ComfyUI loads LoRA onto a cloned CLIP patcher)."""
    choice = str(lora_choice or MAGIC_PROMPT_LORA_AUTO_CHOICE).strip()
    strength = float(strength_clip if strength_clip is not None else 1.0)

    if choice == MAGIC_PROMPT_LORA_NONE_CHOICE or abs(strength) < 1e-4 or clip is None:
        return None, False, "OFF"

    target_lora = (
        _auto_find_magic_prompt_lora_name(backend_id)
        if choice in ("", MAGIC_PROMPT_LORA_AUTO_CHOICE)
        else choice
    )
    if not target_lora:
        print(
            f"[ComfyUI-jvXimage-editor] No matching MagicPrompt LoRA found in models/loras for '{backend_id}'; "
            "running without MagicPrompt expansion."
        )
        return None, False, "OFF (not found)"

    if folder_paths is None:
        return None, False, "OFF (unavailable)"

    try:
        import comfy.sd as comfy_sd
        import comfy.utils as comfy_utils
    except Exception:
        comfy_sd = getattr(comfy, "sd", None) if comfy is not None else None
        comfy_utils = getattr(comfy, "utils", None) if comfy is not None else None

    if comfy_sd is None or comfy_utils is None:
        return None, False, "OFF (comfy.sd unavailable)"

    lora_path = folder_paths.get_full_path("loras", target_lora)
    if not lora_path or not os.path.isfile(lora_path):
        print(f"[ComfyUI-jvXimage-editor] MagicPrompt LoRA file not found ({target_lora}); skipping.")
        return None, False, "OFF (missing)"

    try:
        try:
            mtime = os.path.getmtime(lora_path)
        except Exception:
            mtime = 0.0
        cache_key = (os.path.abspath(lora_path), mtime)
        lora_sd = _MAGIC_PROMPT_LORA_CACHE.get(cache_key)
        if lora_sd is None:
            lora_sd = comfy_utils.load_torch_file(lora_path, safe_load=True)
            if len(_MAGIC_PROMPT_LORA_CACHE) >= 4:
                _MAGIC_PROMPT_LORA_CACHE.clear()
            _MAGIC_PROMPT_LORA_CACHE[cache_key] = lora_sd
        _, patched_clip = comfy_sd.load_lora_for_models(None, clip, lora_sd, 0.0, strength)
        short_lbl = f"{os.path.basename(target_lora)} ({strength:.2f})"
        print(f"[ComfyUI-jvXimage-editor] Loaded MagicPrompt LoRA (CLIP-only) for {backend_id}: {short_lbl}")
        return patched_clip, True, short_lbl
    except Exception as e:
        print(f"[ComfyUI-jvXimage-editor] Failed to apply MagicPrompt LoRA '{target_lora}' ({e}); skipping.")
        return None, False, "OFF (load error)"
MOSS_EDIT_LORA_AUTO_CHOICE = "auto (detect MOSS edit LoRA)"
MOSS_EDIT_LORA_UPSTREAM_CHOICE = "upstream (already loaded in model)"
MOSS_EDIT_LORA_NONE_CHOICE = "none (base model / T2I only)"

_MOSS_EDIT_LORA_CACHE = {}


def get_moss_edit_lora_choices() -> list:
    choices = [
        MOSS_EDIT_LORA_AUTO_CHOICE,
        MOSS_EDIT_LORA_UPSTREAM_CHOICE,
        MOSS_EDIT_LORA_NONE_CHOICE,
    ]
    if folder_paths is not None and hasattr(folder_paths, "get_filename_list"):
        try:
            choices.extend(list(folder_paths.get_filename_list("loras")))
        except Exception:
            pass
    return choices


def _auto_find_moss_edit_lora_name() -> str:
    if folder_paths is None or not hasattr(folder_paths, "get_filename_list"):
        return ""
    try:
        all_loras = list(folder_paths.get_filename_list("loras"))
    except Exception:
        return ""
    candidates = []
    for name in all_loras:
        low = str(name).replace("\\", "/").lower()
        if "moss" not in low or "edit" not in low:
            continue
        score = (
            2 if ("moss_image_edit" in low or "moss-image-edit" in low) else 1,
            1 if "rank" in low or "64" in low else 0,
            -len(low),
        )
        candidates.append((score, name))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def resolve_moss_edit_lora_model(model, lora_choice: str, strength_model: float):
    """Return (work_model, edit_lora_active: bool, label: str) for MOSS-Image-Edit LoRA.
    Never mutates the original `model` (ComfyUI loads LoRA onto a cloned ModelPatcher)."""
    choice = str(lora_choice or MOSS_EDIT_LORA_AUTO_CHOICE).strip()
    strength = float(strength_model if strength_model is not None else 1.0)

    if choice == MOSS_EDIT_LORA_NONE_CHOICE or abs(strength) < 1e-4 or model is None:
        return model, False, "OFF (base model)"

    if choice == MOSS_EDIT_LORA_UPSTREAM_CHOICE:
        return model, True, "upstream"

    target_lora = (
        _auto_find_moss_edit_lora_name()
        if choice in ("", MOSS_EDIT_LORA_AUTO_CHOICE)
        else choice
    )
    if not target_lora:
        print(
            "[ComfyUI-jvXimage-editor] No matching MOSS-Image-Edit LoRA found in models/loras; "
            "running Edit with base model."
        )
        return model, False, "OFF (not found)"

    if folder_paths is None:
        return model, False, "OFF (unavailable)"

    try:
        import comfy.sd as comfy_sd
        import comfy.utils as comfy_utils
    except Exception:
        comfy_sd = getattr(comfy, "sd", None) if comfy is not None else None
        comfy_utils = getattr(comfy, "utils", None) if comfy is not None else None

    if comfy_sd is None or comfy_utils is None:
        return model, False, "OFF (comfy.sd unavailable)"

    lora_path = folder_paths.get_full_path("loras", target_lora)
    if not lora_path or not os.path.isfile(lora_path):
        print(f"[ComfyUI-jvXimage-editor] MOSS-Image-Edit LoRA file not found ({target_lora}); using base model.")
        return model, False, "OFF (missing)"

    try:
        try:
            mtime = os.path.getmtime(lora_path)
        except Exception:
            mtime = 0.0
        cache_key = (os.path.abspath(lora_path), mtime)
        lora_sd = _MOSS_EDIT_LORA_CACHE.get(cache_key)
        if lora_sd is None:
            lora_sd = comfy_utils.load_torch_file(lora_path, safe_load=True)
            if len(_MOSS_EDIT_LORA_CACHE) >= 4:
                _MOSS_EDIT_LORA_CACHE.clear()
            _MOSS_EDIT_LORA_CACHE[cache_key] = lora_sd
        patched_model, _ = comfy_sd.load_lora_for_models(model, None, lora_sd, strength, 0.0)
        short_lbl = f"{os.path.basename(target_lora)} ({strength:.2f})"
        print(f"[ComfyUI-jvXimage-editor] Loaded MOSS-Image-Edit LoRA (model-only): {short_lbl}")
        return patched_model, True, short_lbl
    except Exception as e:
        print(f"[ComfyUI-jvXimage-editor] Failed to apply MOSS-Image-Edit LoRA '{target_lora}' ({e}); using base model.")
        return model, False, "OFF (load error)"
KREA2_STYLE_LORA_AUTO_CHOICE = "auto (detect Krea 2 style/edit LoRA)"
KREA2_STYLE_LORA_UPSTREAM_CHOICE = "upstream (already loaded in model)"
KREA2_STYLE_LORA_NONE_CHOICE = "none (base model only)"

_KREA2_STYLE_LORA_CACHE = {}


def get_krea2_style_lora_choices() -> list:
    choices = [
        KREA2_STYLE_LORA_AUTO_CHOICE,
        KREA2_STYLE_LORA_UPSTREAM_CHOICE,
        KREA2_STYLE_LORA_NONE_CHOICE,
    ]
    if folder_paths is not None and hasattr(folder_paths, "get_filename_list"):
        try:
            choices.extend(list(folder_paths.get_filename_list("loras")))
        except Exception:
            pass
    return choices


def _auto_find_krea2_style_lora_name() -> str:
    if folder_paths is None or not hasattr(folder_paths, "get_filename_list"):
        return ""
    try:
        all_loras = list(folder_paths.get_filename_list("loras"))
    except Exception:
        return ""
    candidates = []
    for name in all_loras:
        low = str(name).replace("\\", "/").lower()
        has_krea2 = ("krea2" in low) or ("krea-2" in low) or ("krea_2" in low)
        if not has_krea2:
            continue
        is_style_ref = ("style_reference" in low) or ("style-reference" in low) or ("styleref" in low)
        is_id_edit = ("identity_edit" in low) or ("identity-edit" in low) or ("edit" in low)
        is_style = ("style" in low) and ("ref" in low)
        if not (is_style_ref or is_id_edit or is_style):
            continue
        score = (
            3 if is_style_ref else (2 if is_id_edit else 1),
            -len(low),
        )
        candidates.append((score, name))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def resolve_krea2_style_lora_model(model, lora_choice: str, strength_model: float):
    """Return (work_model, lora_active: bool, label: str) for Krea 2 Style/Edit Reference LoRA.
    Never mutates the original `model` (ComfyUI loads LoRA onto a cloned ModelPatcher)."""
    choice = str(lora_choice or KREA2_STYLE_LORA_AUTO_CHOICE).strip()
    strength = float(strength_model if strength_model is not None else 1.0)

    if choice == KREA2_STYLE_LORA_NONE_CHOICE or abs(strength) < 1e-4 or model is None:
        return model, False, "OFF (base model)"

    if choice == KREA2_STYLE_LORA_UPSTREAM_CHOICE:
        return model, True, "upstream"

    target_lora = (
        _auto_find_krea2_style_lora_name()
        if choice in ("", KREA2_STYLE_LORA_AUTO_CHOICE)
        else choice
    )
    if not target_lora:
        print(
            "[ComfyUI-jvXimage-editor] No matching Krea 2 style/edit reference LoRA found in models/loras; "
            "running with base model."
        )
        return model, False, "OFF (not found)"

    if folder_paths is None:
        return model, False, "OFF (unavailable)"

    try:
        import comfy.sd as comfy_sd
        import comfy.utils as comfy_utils
    except Exception:
        comfy_sd = getattr(comfy, "sd", None) if comfy is not None else None
        comfy_utils = getattr(comfy, "utils", None) if comfy is not None else None

    if comfy_sd is None or comfy_utils is None:
        return model, False, "OFF (comfy.sd unavailable)"

    lora_path = folder_paths.get_full_path("loras", target_lora)
    if not lora_path or not os.path.isfile(lora_path):
        print(f"[ComfyUI-jvXimage-editor] Krea 2 LoRA file not found ({target_lora}); using base model.")
        return model, False, "OFF (missing)"

    try:
        try:
            mtime = os.path.getmtime(lora_path)
        except Exception:
            mtime = 0.0
        cache_key = (os.path.abspath(lora_path), mtime)
        lora_sd = _KREA2_STYLE_LORA_CACHE.get(cache_key)
        if lora_sd is None:
            lora_sd = comfy_utils.load_torch_file(lora_path, safe_load=True)
            if len(_KREA2_STYLE_LORA_CACHE) >= 4:
                _KREA2_STYLE_LORA_CACHE.clear()
            _KREA2_STYLE_LORA_CACHE[cache_key] = lora_sd
        patched_model, _ = comfy_sd.load_lora_for_models(model, None, lora_sd, strength, 0.0)
        short_lbl = f"{os.path.basename(target_lora)} ({strength:.2f})"
        print(f"[ComfyUI-jvXimage-editor] Loaded Krea 2 Style/Edit LoRA (model-only): {short_lbl}")
        return patched_model, True, short_lbl
    except Exception as e:
        print(f"[ComfyUI-jvXimage-editor] Failed to apply Krea 2 LoRA '{target_lora}' ({e}); using base model.")
        return model, False, "OFF (load error)"
