import io
import os
import re
import uuid

from .canvas import resolve_font_path, save_temp_png, scan_os_fonts
from .color import apply_color_grade_pil, is_color_grade_active
from .face_detailer import get_face_detector_info
from .utils import (
    RAWPY_AVAILABLE,
    get_input_storage_dir,
    has_comfy_node,
    is_raw_filename,
    load_pil_rgba,
    resolve_stored_path,
    translate_to_english,
)

try:
    from aiohttp import web
except Exception:
    web = None

try:
    from server import PromptServer
except Exception:
    PromptServer = None

try:
    import comfy.samplers
except Exception:
    comfy = None

_ROUTES_REGISTERED = False


def _sanitize_filename(name: str, default: str = "upload.png") -> str:
    base = os.path.basename(str(name or "").replace("\\", "/")).strip()
    base = re.sub(r"[^A-Za-z0-9._\-\u3000-\u9FFF\uF900-\uFAFF]+", "_", base)
    return base or default


def register_routes():
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return
    if web is None or PromptServer is None or getattr(PromptServer, "instance", None) is None:
        return
    _ROUTES_REGISTERED = True

    routes = PromptServer.instance.routes

    @routes.get("/jvx_image_editor/env_info")
    async def jvx_ie_env_info(request):
        samplers = ["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_sde", "uni_pc", "res_multistep"]
        schedulers = ["simple", "normal", "karras", "sgm_uniform", "beta"]
        if comfy is not None and hasattr(comfy, "samplers"):
            try:
                samplers = list(comfy.samplers.KSampler.SAMPLERS)
                schedulers = list(comfy.samplers.KSampler.SCHEDULERS)
            except Exception:
                pass
        return web.json_response({
            "ok": True,
            "rawpy_available": bool(RAWPY_AVAILABLE),
            "samplers": samplers,
            "schedulers": schedulers,
            "available_backends": {
                "qwen21": has_comfy_node("TextEncodeQwenImage21"),
                "qwen_edit_2511": has_comfy_node("TextEncodeQwenImageEditPlus") or has_comfy_node("TextEncodeQwenImageEdit"),
                "minimax_h3": has_comfy_node("MiniMaxH3ImageConditioning"),
                "flux3_klein": has_comfy_node("ReferenceLatent"),
                "ideogram_46": has_comfy_node("Ideogram4Scheduler") or has_comfy_node("ReferenceLatent"),
            "moss_image": has_comfy_node("TextEncodeMOSSImageEdit") or has_comfy_node("CLIPTextEncode"),
            },
            "face_detector": get_face_detector_info(),
        })

    @routes.get("/jvx_image_editor/font_list")
    async def jvx_ie_font_list(request):
        try:
            fmap = scan_os_fonts()
            return web.json_response({"ok": True, "fonts": list(fmap.keys())})
        except Exception as e:
            return web.json_response({"ok": False, "fonts": [], "error": str(e)}, status=500)

    @routes.get("/jvx_image_editor/font_file")
    async def jvx_ie_font_file(request):
        name = request.query.get("name", "")
        fp = resolve_font_path(name)
        if not fp or not os.path.isfile(fp):
            return web.Response(status=404, text="Font not found")
        ext = os.path.splitext(fp)[1].lower()
        ctype = "font/otf" if ext == ".otf" else "font/ttf"
        try:
            with open(fp, "rb") as f:
                data = f.read()
            return web.Response(
                body=data,
                content_type=ctype,
                headers={"Cache-Control": "public, max-age=86400"},
            )
        except Exception as e:
            return web.Response(status=500, text=str(e))

    @routes.get("/jvx_image_editor/image")
    async def jvx_ie_get_image(request):
        rel = request.query.get("path", "")
        try:
            ev = float(request.query.get("ev", "0") or 0.0)
        except Exception:
            ev = 0.0
        full_p = resolve_stored_path(rel)
        if not full_p:
            return web.Response(status=404, text="Image not found")
        try:
            ext = os.path.splitext(full_p)[1].lower()
            if not is_raw_filename(full_p) and abs(ev) < 1e-3 and ext in (".png", ".jpg", ".jpeg", ".webp"):
                ctype = {
                    ".png": "image/png",
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".webp": "image/webp",
                }[ext]
                with open(full_p, "rb") as f:
                    raw_bytes = f.read()
                return web.Response(body=raw_bytes, content_type=ctype)

            pil_img = load_pil_rgba(full_p, raw_exposure=ev)
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            return web.Response(body=buf.getvalue(), content_type="image/png")
        except Exception as e:
            return web.Response(status=500, text=str(e))

    @routes.post("/jvx_image_editor/upload_image")
    async def jvx_ie_upload_image(request):
        try:
            reader = await request.post()
            field = reader.get("file")
            if field is None or not hasattr(field, "file"):
                return web.json_response({"ok": False, "error": "Missing file"}, status=400)
            orig_name = _sanitize_filename(getattr(field, "filename", "image.png"))
            ext = os.path.splitext(orig_name)[1].lower() or ".png"
            is_raw = is_raw_filename(orig_name)
            store_name = f"{uuid.uuid4().hex[:10]}_{orig_name}"
            in_dir = get_input_storage_dir()
            full_p = os.path.join(in_dir, store_name)
            raw_bytes = field.file.read()
            with open(full_p, "wb") as f:
                f.write(raw_bytes)

            if is_raw:
                pil_img = load_pil_rgba(full_p, 0.0)
                w, h = pil_img.size
            else:
                from PIL import Image, ImageOps
                with Image.open(full_p) as _im:
                    try:
                        _im = ImageOps.exif_transpose(_im)
                    except Exception:
                        pass
                    w, h = _im.size
            return web.json_response({
                "ok": True,
                "name": orig_name,
                "rel_path": store_name,
                "width": int(w),
                "height": int(h),
                "is_raw": bool(is_raw),
            })
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)}, status=500)

    @routes.post("/jvx_image_editor/save_paint")
    async def jvx_ie_save_paint(request):
        try:
            reader = await request.post()
            field = reader.get("file")
            layer_id = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(reader.get("layer_id") or "paint"))
            if field is None or not hasattr(field, "file"):
                return web.json_response({"ok": False, "error": "Missing paint file"}, status=400)
            store_name = f"paint_{layer_id}.png"
            full_p = os.path.join(get_input_storage_dir(), store_name)
            with open(full_p, "wb") as f:
                f.write(field.file.read())
            return web.json_response({"ok": True, "rel_path": store_name})
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)}, status=500)

    @routes.post("/jvx_image_editor/promote_temp")
    async def jvx_ie_promote_temp(request):
        try:
            body = await request.json()
            fname = os.path.basename(str(body.get("filename") or "").strip())
            color_cfg = body.get("color")
            full_src = resolve_stored_path(f"temp/{fname}")
            if not full_src:
                return web.json_response({"ok": False, "error": "Temp file not found"}, status=404)
            pil_img = load_pil_rgba(full_src, 0.0)
            if color_cfg and is_color_grade_active(color_cfg):
                pil_img = apply_color_grade_pil(pil_img, color_cfg)
            store_name = f"result_{uuid.uuid4().hex[:10]}.png"
            full_dst = os.path.join(get_input_storage_dir(), store_name)
            pil_img.save(full_dst, format="PNG")
            w, h = pil_img.size
            return web.json_response({
                "ok": True,
                "rel_path": store_name,
                "width": int(w),
                "height": int(h),
            })
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)}, status=500)

    @routes.post("/jvx_image_editor/apply_color")
    async def jvx_ie_apply_color(request):
        try:
            body = await request.json()
            fname = os.path.basename(str(body.get("filename") or "").strip())
            color_cfg = body.get("color") or {}
            full_src = resolve_stored_path(f"temp/{fname}")
            if not full_src:
                return web.json_response({"ok": False, "error": "Temp file not found"}, status=404)
            pil_img = load_pil_rgba(full_src, 0.0).convert("RGB")
            graded = apply_color_grade_pil(pil_img, color_cfg)
            new_fname = save_temp_png(graded, prefix="graded")
            return web.json_response({"ok": True, "filename": new_fname})
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)}, status=500)

    @routes.post("/jvx_image_editor/translate")
    async def jvx_ie_translate(request):
        try:
            body = await request.json()
            text = str(body.get("text") or "")
            translated = translate_to_english(text)
            return web.json_response({
                "ok": True,
                "translated": translated,
                "changed": (translated.strip() != text.strip()),
            })
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)}, status=500)
