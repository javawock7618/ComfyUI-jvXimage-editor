import json
import random
import time

import numpy as np
import torch
from PIL import Image

try:
    from comfy_execution.graph_utils import ExecutionBlocker
except ImportError:
    ExecutionBlocker = None

from .backends import (
    Flux3KleinBackend,
    Ideogram46Backend,
    ImageEditorBackend,
    MiniMaxH3ImageBackend,
    MossImageBackend,
    QwenEdit2511Backend,
    QwenImage21Backend,
)
from .core.align import (
    align_and_preserve_unmasked_edit,
    align_global_edit_pixel_shift,
)
from .core.angle import (
    clamp_angle_for_backend,
    execute_backend_camera_angle_shot,
    format_angle_shot_label,
    is_identity_angle,
    strip_camera_angle_clauses,
)
from .core.color import apply_color_grade_pil, is_color_grade_active
from .core.face_detailer import detect_faces_rgb, run_face_detailer
from .core.canvas import (
    apply_direct_overlay_text_layers,
    apply_text_layers,
    build_normalized_sketch_input_pil,
    build_region_mask,
    compose_editor_canvas,
    detect_paint_sketch_info,
    compute_text_layer_norm_bbox,
    draw_bboxes_on_pil,
    render_layout_preview_pil,
    save_temp_png,
)
from .core.layout import (
    assemble_prompt,
    build_edit_cluster_prompt,
    build_t2i_cluster_edit_prompt,
    cluster_foreground_bboxes,
    compute_cluster_crop_rect,
    compute_crop_work_dims,
    describe_crop_ambient_lighting,
    detect_remove_target_auto,
    detect_turnaround_sheet_info,
    expand_bbox_prompt,
    extract_turnaround_rear_panel_pil,
    is_rear_view_prompt,
    is_tryon_bbox,
    is_footwear_remove_target,
    is_wearable_remove_target,
    partition_t2i_bboxes,
    preclear_remove_crop_rgb,
    prepare_isotropic_crop_pil,
    spatial_hint,
    stitch_cluster_crop_onto_canvas,
    unpad_isotropic_crop_to_u8,
)
from .core.routes import register_routes
from .core.utils import (
    LORA_AUTO_CHOICE,
    MAGIC_PROMPT_LORA_AUTO_CHOICE,
    MAX_CANVAS_DIM,
    MOSS_EDIT_LORA_AUTO_CHOICE,
    MULTI_ANGLE_LORA_AUTO_CHOICE,
    contains_non_ascii,
    emit_editor_status,
    get_magic_prompt_lora_choices,
    get_moss_edit_lora_choices,
    get_multi_angle_lora_choices,
    get_outpaint_lora_choices,
    load_pil_rgba,
    normalize_multiple,
    pil_to_tensor,
    resolve_stored_path,
    snap_dim,
    translate_to_english,
)

# ---------------------------------------------------------------------------
# Backend Connector Nodes (Model Core Separation via JVX_IMG_BACKEND)
# ---------------------------------------------------------------------------
class jvX_Backend_QwenImage21:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
            },
            "optional": {
                "outpaint_lora": (get_outpaint_lora_choices(), {"default": LORA_AUTO_CHOICE}),
                "outpaint_lora_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("JVX_IMG_BACKEND",)
    RETURN_NAMES = ("backend",)
    FUNCTION = "create_backend"
    CATEGORY = "jvX / jvXimage-editor / Backends"

    def create_backend(
        self,
        model,
        clip,
        vae,
        outpaint_lora=LORA_AUTO_CHOICE,
        outpaint_lora_strength=1.0,
    ):
        return (
            QwenImage21Backend(
                model=model,
                clip=clip,
                vae=vae,
                outpaint_lora=outpaint_lora,
                outpaint_lora_strength=float(outpaint_lora_strength),
            ),
        )


class jvX_Backend_QwenEdit2511:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
            },
            "optional": {
                "multi_angle_lora": (get_multi_angle_lora_choices(), {"default": MULTI_ANGLE_LORA_AUTO_CHOICE}),
                "multi_angle_lora_strength": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("JVX_IMG_BACKEND",)
    RETURN_NAMES = ("backend",)
    FUNCTION = "create_backend"
    CATEGORY = "jvX / jvXimage-editor / Backends"

    def create_backend(
        self,
        model,
        clip,
        vae,
        multi_angle_lora=MULTI_ANGLE_LORA_AUTO_CHOICE,
        multi_angle_lora_strength=0.9,
    ):
        return (
            QwenEdit2511Backend(
                model=model,
                clip=clip,
                vae=vae,
                multi_angle_lora=multi_angle_lora,
                multi_angle_lora_strength=float(multi_angle_lora_strength),
            ),
        )


class jvX_Backend_MiniMaxH3:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
            },
            "optional": {
                "use_latent_noise_mask": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("JVX_IMG_BACKEND",)
    RETURN_NAMES = ("backend",)
    FUNCTION = "create_backend"
    CATEGORY = "jvX / jvXimage-editor / Backends"

    def create_backend(
        self,
        model,
        clip,
        vae,
        use_latent_noise_mask=False,
    ):
        return (
            MiniMaxH3ImageBackend(
                model=model,
                clip=clip,
                vae=vae,
                use_latent_noise_mask=bool(use_latent_noise_mask),
            ),
        )


class jvX_Backend_Flux3Klein:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
            },
            "optional": {
                "guidance": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "outpaint_lora": (get_outpaint_lora_choices(), {"default": LORA_AUTO_CHOICE}),
                "outpaint_lora_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("JVX_IMG_BACKEND",)
    RETURN_NAMES = ("backend",)
    FUNCTION = "create_backend"
    CATEGORY = "jvX / jvXimage-editor / Backends"

    def create_backend(
        self,
        model,
        clip,
        vae,
        guidance=0.0,
        outpaint_lora=LORA_AUTO_CHOICE,
        outpaint_lora_strength=1.0,
    ):
        return (
            Flux3KleinBackend(
                model=model,
                clip=clip,
                vae=vae,
                guidance=float(guidance),
                outpaint_lora=outpaint_lora,
                outpaint_lora_strength=float(outpaint_lora_strength),
            ),
        )



class jvX_Backend_Ideogram46:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
            },
            "optional": {
                "magic_prompt_lora": (get_magic_prompt_lora_choices(), {"default": MAGIC_PROMPT_LORA_AUTO_CHOICE}),
                "magic_prompt_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "mu": ("FLOAT", {"default": 1.25, "min": 0.0, "max": 5.0, "step": 0.05}),
                "std": ("FLOAT", {"default": 2.25, "min": 0.1, "max": 5.0, "step": 0.05}),
                "alpha": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 2.0, "step": 0.05}),
                "use_snapback": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("JVX_IMG_BACKEND",)
    RETURN_NAMES = ("backend",)
    FUNCTION = "create_backend"
    CATEGORY = "jvX / jvXimage-editor / Backends"

    def create_backend(
        self,
        model,
        clip,
        vae,
        magic_prompt_lora=MAGIC_PROMPT_LORA_AUTO_CHOICE,
        magic_prompt_strength=1.0,
        mu=1.25,
        std=2.25,
        alpha=0.25,
        use_snapback=False,
    ):
        return (
            Ideogram46Backend(
                model=model,
                clip=clip,
                vae=vae,
                mu=float(mu),
                std=float(std),
                alpha=float(alpha),
                magic_prompt_lora=magic_prompt_lora,
                magic_prompt_strength=float(magic_prompt_strength),
                use_snapback=bool(use_snapback),
            ),
        )


class jvX_Backend_MossImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
            },
            "optional": {
                "edit_lora": (get_moss_edit_lora_choices(), {"default": MOSS_EDIT_LORA_AUTO_CHOICE}),
                "edit_lora_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "edit_format": (["Moss-Image-Edit", "ai-toolkit"], {"default": "Moss-Image-Edit"}),
                "image_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "use_slg_t2i": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("JVX_IMG_BACKEND",)
    RETURN_NAMES = ("backend",)
    FUNCTION = "create_backend"
    CATEGORY = "jvX / jvXimage-editor / Backends"

    def create_backend(
        self,
        model,
        clip,
        vae,
        edit_lora=MOSS_EDIT_LORA_AUTO_CHOICE,
        edit_lora_strength=1.0,
        edit_format="Moss-Image-Edit",
        image_strength=1.0,
        use_slg_t2i=False,
    ):
        return (
            MossImageBackend(
                model=model,
                clip=clip,
                vae=vae,
                edit_lora=edit_lora,
                edit_lora_strength=float(edit_lora_strength),
                edit_format=str(edit_format or "Moss-Image-Edit"),
                image_strength=float(image_strength),
                use_slg_t2i=bool(use_slg_t2i),
            ),
        )


# ---------------------------------------------------------------------------
# Main Model-Agnostic Studio Editor Node
# ---------------------------------------------------------------------------
class jvX_Image_Editor:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "editor_state": ("STRING", {"default": "{}", "multiline": False}),
            },
            "optional": {
                "backend": ("JVX_IMG_BACKEND",),
                "prompt_in": ("STRING", {"forceInput": True}),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "INT", "INT")
    RETURN_NAMES = ("image", "composite_image", "mask", "width", "height")
    FUNCTION = "execute"
    CATEGORY = "jvX / jvXimage-editor"
    OUTPUT_NODE = True

    @classmethod
    def IS_CHANGED(cls, editor_state="{}", **kwargs):
        return editor_state

    def execute(
        self,
        editor_state="{}",
        backend=None,
        prompt_in=None,
        unique_id=None,
    ):
        t0 = time.time()
        try:
            state = json.loads(editor_state) if isinstance(editor_state, str) and editor_state.strip() else {}
        except Exception as e:
            print(f"[ComfyUI-jvXimage-editor] Invalid editor_state JSON: {e}")
            state = {}

        if backend is not None and not isinstance(backend, ImageEditorBackend):
            raise TypeError(
                f"Expected a JVX_IMG_BACKEND instance for 'backend', got {type(backend).__name__}."
            )

        caps = backend.capabilities if backend is not None else None
        default_mult = caps.default_multiple if caps is not None else 8

        run_mode = str(state.get("runMode") or "full").lower()
        is_draft = (run_mode == "draft")

        prompt_cfg = state.get("prompt") or {}
        sampler_cfg = state.get("sampler") or {}
        draft_cfg = state.get("draft") or {}
        bboxes = [dict(b) for b in (state.get("bboxes") or []) if isinstance(b, dict)]
        layers = state.get("layers") or []

        # Detect AI-Blend Text Layers that overlap a Remove/Replace BBox (or sit above an
        # overlapping BBox in stackOrder). Deferring them to Stage 2 prevents Stage 1 BBox
        # Remove/Replace from erasing the user's newly placed Text Layer!
        canvas_cfg_pre = state.get("canvas") or {}
        pre_mult = normalize_multiple(canvas_cfg_pre.get("multiple"), default=default_mult)
        pre_cw = snap_dim(canvas_cfg_pre.get("width") or 1024, pre_mult, 64, MAX_CANVAS_DIM)
        pre_ch = snap_dim(canvas_cfg_pre.get("height") or 1024, pre_mult, 64, MAX_CANVAS_DIM)
        stack_order_list = [str(x) for x in (state.get("stackOrder") or [])]
        stack_rank = {sid: idx for idx, sid in enumerate(stack_order_list)}

        has_base_canvas_content = bool(str((state.get("bgLayer") or {}).get("path") or "").strip()) or any(
            l.get("visible", True) and str(l.get("type") or "image").lower() != "text" and bool(str(l.get("path") or "").strip())
            for l in layers
        )
        vis_bboxes_pre = [b for b in bboxes if b.get("visible", True)]
        deferred_ai_text_layers = []
        deferred_ai_text_boxes = []
        if backend is not None and has_base_canvas_content and vis_bboxes_pre:
            for l in layers:
                if not l.get("visible", True) or l.get("type") != "text":
                    continue
                if str(l.get("renderMode") or "ai_blend") != "ai_blend":
                    continue
                if not str(l.get("text") or "").strip():
                    continue
                tbox = compute_text_layer_norm_bbox(l, pre_cw, pre_ch)
                if tbox is None:
                    continue
                tx, ty, tw, th = tbox
                l_rank = stack_rank.get(str(l.get("id") or ""), 10**6)
                should_defer = False
                for bb in vis_bboxes_pre:
                    bx = float(bb.get("x", 0.0))
                    by = float(bb.get("y", 0.0))
                    bw = float(bb.get("w", 0.0))
                    bh = float(bb.get("h", 0.0))
                    ix = min(tx + tw, bx + bw) - max(tx, bx)
                    iy = min(ty + th, by + bh) - max(ty, by)
                    if ix <= 0.0 or iy <= 0.0:
                        continue
                    act = str(bb.get("action") or "edit").strip().lower()
                    b_rank = stack_rank.get(str(bb.get("id") or ""), 10**6)
                    if act in ("remove", "delete", "del", "replace") or l_rank < b_rank:
                        should_defer = True
                        break
                if should_defer:
                    deferred_ai_text_layers.append(l)
                    deferred_ai_text_boxes.append(tbox)

        deferred_ai_text_ids = {l.get("id") for l in deferred_ai_text_layers if l.get("id")}
        stage1_layers = [l for l in layers if l.get("id") not in deferred_ai_text_ids]
        if deferred_ai_text_layers:
            print(
                f"[ComfyUI-jvXimage-editor] Deferring {len(deferred_ai_text_layers)} AI-Blend Text layer(s) "
                f"to Stage 2 so overlapping BBox Remove/Replace edits only erase the original underlying content."
            )

        composite_pil, annotated_pil, mask_np, has_mask, cw, ch, has_canvas_content = compose_editor_canvas(
            state,
            base_image=None,
            include_direct_text=False,
            default_multiple=default_mult,
            exclude_layer_ids=deferred_ai_text_ids,
        )
        has_direct_text = any(
            l.get("visible", True)
            and l.get("type") == "text"
            and str(l.get("renderMode") or "ai_blend") == "direct_overlay"
            for l in layers
        )
        full_before_pil = composite_pil
        if deferred_ai_text_layers:
            full_before_pil = apply_text_layers(full_before_pil, deferred_ai_text_layers, cw, ch)
        if has_direct_text:
            full_before_pil = apply_direct_overlay_text_layers(full_before_pil, layers, cw, ch)
        pre_grade_before_pil = full_before_pil
        pre_grade_composite_pil = composite_pil
        output_color_cfg = state.get("outputColor") or {}
        has_output_color = is_color_grade_active(output_color_cfg)
        applied_pre_output_color = False
        if backend is not None and has_output_color and has_canvas_content:
            full_before_pil = apply_color_grade_pil(full_before_pil, output_color_cfg)
            composite_pil = apply_color_grade_pil(composite_pil, output_color_cfg)
            applied_pre_output_color = True

        is_t2i = not has_canvas_content
        sketch_info = detect_paint_sketch_info(state, cw, ch, exclude_layer_ids=deferred_ai_text_ids)
        sketch_mode = str(sketch_info.get("mode") or "")
        composite_tensor = pil_to_tensor(pre_grade_before_pil)
        mask_tensor = torch.from_numpy(mask_np).unsqueeze(0)

        # Standalone Canvas Mode (no backend connected): output flattened composite (+ optional outputColor) & mask directly
        if backend is None:
            canvas_after_pil = apply_color_grade_pil(full_before_pil, output_color_cfg) if is_color_grade_active(output_color_cfg) else full_before_pil
            canvas_after_tensor = pil_to_tensor(canvas_after_pil) if has_output_color else composite_tensor
            before_fname = save_temp_png(full_before_pil, prefix="before")
            after_fname = save_temp_png(canvas_after_pil, prefix="after")
            elapsed = round(time.time() - t0, 2)
            ui_payload = {
                "jvx_image_editor_result": [
                    {
                        "before": before_fname,
                        "after": after_fname,
                        "mode": "canvas",
                        "backendId": "canvas_only",
                        "backendName": "Canvas Only",
                        "width": cw,
                        "height": ch,
                        "steps": 0,
                        "seed": 0,
                        "elapsed": elapsed,
                        "prompt": "(No backend connected — exported composite_image & mask only)",
                        "appliedOutputColor": bool(has_output_color and (not applied_pre_output_color)),
                    }
                ]
            }
            return {
                "ui": ui_payload,
                "result": (canvas_after_tensor, composite_tensor, mask_tensor, cw, ch),
            }

        raw_guide_mode = str(prompt_cfg.get("guideMode") or "auto").lower()
        guide_mode = caps.default_guide_mode if raw_guide_mode == "auto" else raw_guide_mode
        use_regional_cond = bool(prompt_cfg.get("regionalConditioning", True)) and caps.supports_regional_cond
        auto_expand_bbox = bool(prompt_cfg.get("autoExpandBBox", True))
        translate_to_en = bool(prompt_cfg.get("translateToEn", False))
        feather_px = int(prompt_cfg.get("maskFeather", 8))
        primary_tag = backend.format_ref_tag(1)

        global_prompt = str(prompt_cfg.get("positive") or "")
        negative_prompt = str(
            prompt_cfg.get("negative")
            if prompt_cfg.get("negative") is not None
            else "nsfw, worst quality, bad anatomy, watermark, jpeg artifact"
        )
        if not caps.supports_negative:
            negative_prompt = ""
        elif sketch_mode in ("full_sketch", "local_sketch"):
            anti_sketch_neg = (
                "hand-drawn lines, sketch lines, pencil lines, marker strokes, gray lines, black outlines, "
                "doodle overlay, lineart overlay, unfinished sketch"
            )
            if sketch_mode == "full_sketch":
                anti_sketch_neg += ", blank white margin, empty white panel, split screen, vertical split border, white paper background"
            negative_prompt = f"{negative_prompt}, {anti_sketch_neg}" if negative_prompt.strip() else anti_sketch_neg

        # Collect BBox-attached reference images (respecting backend max_ref_images)
        external_socket_refs = []
        extra_ref_tensors = []
        max_extra = max(0, int(caps.max_ref_images) - (0 if is_t2i else 1))

        bbox_ref_tags = {}
        bbox_ref_tensors = {}
        bbox_ref_pils = {}
        ref_variant_to_tag = {}
        ref_variant_to_tensor = {}
        ref_variant_to_pil = {}
        for idx, bb in enumerate(bboxes):
            if not bb.get("visible", True):
                continue
            bb_act = str(bb.get("action") or "edit").strip().lower()
            if bb_act in ("remove", "delete", "del"):
                continue
            ref_rel = str(bb.get("refPath") or "").strip()
            if not ref_rel:
                continue
            bb_key = bb.get("id") or f"idx_{idx}"
            want_rear = is_rear_view_prompt(bb.get("prompt") or "", translate_to_en=translate_to_en)
            variant_key = f"{ref_rel}|rear" if want_rear else ref_rel
            if variant_key in ref_variant_to_tag:
                bbox_ref_tags[bb_key] = ref_variant_to_tag[variant_key]
                bbox_ref_tensors[bb_key] = ref_variant_to_tensor[variant_key]
                bbox_ref_pils[bb_key] = ref_variant_to_pil[variant_key]
                continue
            full_ref = resolve_stored_path(ref_rel)
            if not full_ref:
                continue
            try:
                ref_pil = load_pil_rgba(full_ref, 0.0)
                if want_rear:
                    isolated_pil = extract_turnaround_rear_panel_pil(ref_pil)
                    if isolated_pil is not ref_pil:
                        print(
                            f"[ComfyUI-jvXimage-editor] Auto-isolated rear turnaround panel for BBox #{idx + 1} "
                            f"({ref_pil.size[0]}x{ref_pil.size[1]} -> {isolated_pil.size[0]}x{isolated_pil.size[1]})"
                        )
                        ref_pil = isolated_pil
                    else:
                        print(
                            f"[ComfyUI-jvXimage-editor] Rear turnaround check BBox #{idx + 1}: "
                            f"kept full ref ({ref_pil.size[0]}x{ref_pil.size[1]}, mode={ref_pil.mode})"
                        )
                ref_tensor = pil_to_tensor(ref_pil)
                bbox_ref_tensors[bb_key] = ref_tensor
                bbox_ref_pils[bb_key] = ref_pil
                ref_variant_to_tensor[variant_key] = ref_tensor
                ref_variant_to_pil[variant_key] = ref_pil
                if len(extra_ref_tensors) < max_extra:
                    extra_ref_tensors.append(ref_tensor)
                    tag_offset = 0 if is_t2i else 1
                    tag = backend.format_ref_tag(len(extra_ref_tensors) + tag_offset)
                    ref_variant_to_tag[variant_key] = tag
                    bbox_ref_tags[bb_key] = tag
            except Exception as e:
                print(f"[ComfyUI-jvXimage-editor] Failed to load BBox ref image {full_ref}: {e}")

        # Detect multi-panel character turnaround sheet (e.g. [Front | Side | Back] or [Close-up | Front | Side | Back])
        turnaround_info = {"is_turnaround": False, "panel_count": 0, "has_closeup": False, "panels": []}
        if (not is_t2i) and (bbox_ref_pils or any(bb.get("visible", True) for bb in bboxes)):
            try:
                turnaround_info = detect_turnaround_sheet_info(composite_pil)
                if turnaround_info.get("is_turnaround"):
                    print(
                        f"[ComfyUI-jvXimage-editor] Detected {turnaround_info['panel_count']}-panel character turnaround sheet "
                        f"(has_closeup={turnaround_info['has_closeup']})"
                    )
            except Exception:
                turnaround_info = {"is_turnaround": False, "panel_count": 0, "has_closeup": False, "panels": []}

        # Promptless Virtual Try-On auto-detection for Replace + Ref:
        # When `action == "replace"` has a Ref image on an Edit canvas, check if the target BBox
        # covers (or sits directly below) a person's face in composite_pil while the Ref image has NO face
        # (standalone garment / flat-lay outfit). On turnaround sheets, also propagate `_tryon=True` to
        # rear/side-view BBoxes sharing a face-less garment Ref even when no face is visible in that panel.
        if (not is_t2i) and bbox_ref_pils:
            canvas_faces = None
            ref_has_face_cache = {}
            is_ta_canvas = bool(turnaround_info.get("is_turnaround"))

            def _ref_has_face(r_key_in, r_pil_in):
                if r_key_in not in ref_has_face_cache:
                    try:
                        if r_pil_in.mode == "RGBA":
                            wb = Image.new("RGBA", r_pil_in.size, (255, 255, 255, 255))
                            r_rgb = np.asarray(Image.alpha_composite(wb, r_pil_in).convert("RGB"), dtype=np.uint8)
                        else:
                            r_rgb = np.asarray(r_pil_in.convert("RGB"), dtype=np.uint8)
                        r_faces, _ = detect_faces_rgb(r_rgb, conf_thr=0.35)
                        ref_has_face_cache[r_key_in] = len(r_faces) > 0
                    except Exception:
                        ref_has_face_cache[r_key_in] = False
                return ref_has_face_cache[r_key_in]

            for idx, bb in enumerate(bboxes):
                if not bb.get("visible", True):
                    continue
                if str(bb.get("action") or "edit").strip().lower() != "replace":
                    continue
                bb_key = bb.get("id") or f"idx_{idx}"
                r_pil = bbox_ref_pils.get(bb_key)
                if r_pil is None:
                    continue
                if canvas_faces is None:
                    try:
                        c_rgb = np.asarray(composite_pil.convert("RGB"), dtype=np.uint8)
                        canvas_faces, _ = detect_faces_rgb(c_rgb, conf_thr=0.35)
                    except Exception:
                        canvas_faces = []
                if not canvas_faces:
                    break
                bx1 = float(bb.get("x", 0.0)) * cw
                by1 = float(bb.get("y", 0.0)) * ch
                bw_px = max(1.0, float(bb.get("w", 0.0)) * cw)
                bh_px = max(1.0, float(bb.get("h", 0.0)) * ch)
                bx2 = bx1 + bw_px
                by2 = by1 + bh_px
                # Face is either inside the BBox (full-body Try-On) OR directly above it (torso-only Try-On)
                target_is_person = False
                for (fx1, fy1, fx2, fy2, _sc) in canvas_faces:
                    fcx = (fx1 + fx2) * 0.5
                    fcy = (fy1 + fy2) * 0.5
                    if (bx1 - bw_px * 0.15) <= fcx <= (bx2 + bw_px * 0.15) and (by1 - bh_px * 0.40) <= fcy <= by2:
                        target_is_person = True
                        break
                r_key = str(bb.get("refPath") or bb_key)
                if target_is_person and (not _ref_has_face(r_key, r_pil)):
                    bb["_tryon"] = True
                    print(
                        f"[ComfyUI-jvXimage-editor] Auto-detected Virtual Try-On for BBox #{idx + 1} "
                        f"(person detected in canvas, standalone garment/item in Ref)"
                    )
                elif is_ta_canvas and canvas_faces and (not _ref_has_face(r_key, r_pil)):
                    bb["_tryon"] = True
                    print(
                        f"[ComfyUI-jvXimage-editor] Auto-detected Turnaround Virtual Try-On for BBox #{idx + 1} "
                        f"(turnaround sheet with person detected + standalone garment in Ref)"
                    )

        effective_global_prompt = str(prompt_in).strip() if prompt_in is not None else global_prompt.strip()
        has_global_edit_prompt = bool(effective_global_prompt)
        has_visible_bbox_prompt = any(
            bb.get("visible", True)
            and bool(
                expand_bbox_prompt(
                    bb,
                    auto_expand=auto_expand_bbox,
                    ref_tag=bbox_ref_tags.get(bb.get("id") or f"idx_{idx}", ""),
                    primary_tag=primary_tag,
                )
            )
            for idx, bb in enumerate(bboxes)
        )
        # Detect single main-subject Virtual Try-On (full-frame clean 1-pass edit without red box
        # outlines, crop seams, or redundant Regional Conditioning double-encoding).
        has_ai_blend_text = any(
            l.get("visible", True)
            and l.get("type") == "text"
            and str(l.get("renderMode") or "ai_blend") == "ai_blend"
            and bool(str(l.get("text") or "").strip())
            for l in stage1_layers
        )
        vis_bbs_list = [(i, b) for i, b in enumerate(bboxes) if b.get("visible", True)]
        is_single_main_tryon = False
        if (not is_t2i) and (not has_ai_blend_text) and vis_bbs_list:
            if len(vis_bbs_list) == 1:
                _t_idx, _t_bb = vis_bbs_list[0]
                _t_key = _t_bb.get("id") or f"idx_{_t_idx}"
                _t_w = float(_t_bb.get("w", 0.0))
                _t_h = float(_t_bb.get("h", 0.0))
                _t_area = _t_w * _t_h
                _t_has_ref = bool(bbox_ref_tags.get(_t_key))
                _t_has_txt = bool(str(_t_bb.get("prompt") or "").strip())
                # On a multi-panel turnaround sheet, only promote a single BBox to full-sheet Try-On
                # when the user actually enclosed most of the sheet (not a single panel like X 0%-28%).
                _is_ta_sheet = bool(turnaround_info.get("is_turnaround"))
                _covers_scope = (_t_w >= 0.65 and _t_area >= 0.55) if _is_ta_sheet else (_t_area >= 0.22 or _t_h >= 0.55)
                if (
                    (_t_has_ref or _t_has_txt)
                    and is_tryon_bbox(_t_bb, translate_to_en=translate_to_en)
                    and _covers_scope
                ):
                    is_single_main_tryon = True
            elif turnaround_info.get("is_turnaround"):
                # Multi-panel turnaround sheet with 2+ Try-On BBoxes sharing the same Ref OR all text-only:
                # unify into a single clean full-frame turnaround Try-On pass for 100% cross-view consistency.
                _ta_refs = {bbox_ref_tags.get(b.get("id") or f"idx_{i}", "") for i, b in vis_bbs_list}
                _ta_all_tryon = all(is_tryon_bbox(b, translate_to_en=translate_to_en) for _, b in vis_bbs_list)
                _ta_has_text = any(bool(str(b.get("prompt") or "").strip()) for _, b in vis_bbs_list)
                if len(_ta_refs) == 1 and _ta_all_tryon and ("" not in _ta_refs or _ta_has_text):
                    is_single_main_tryon = True
                    print(
                        f"[ComfyUI-jvXimage-editor] Unified {len(vis_bbs_list)} turnaround Try-On BBoxes into "
                        f"1-pass full-sheet Virtual Try-On for cross-panel outfit consistency."
                    )

        raw_bbox_exec = str(prompt_cfg.get("bboxExecMode") or "auto").lower().strip()
        if raw_bbox_exec == "single":
            use_crop_edit_for_bboxes = False
        elif raw_bbox_exec == "crop":
            use_crop_edit_for_bboxes = True
        elif is_single_main_tryon:
            # Clean full-frame 1-pass Try-On on Qwen 2.1, MiniMax-H3, and FLUX 3
            use_crop_edit_for_bboxes = False
        else:
            # Auto:
            # - Native JSON BBox backends (use_json_bbox_prompt=True, e.g. FLUX 3 Image Klein)
            #   stay in 1-pass Single-Pass mode even with Global Prompt + BBoxes so global
            #   lighting stays unified across the frame with zero rectangular crop seams.
            # - Non-JSON backends (e.g. Qwen-Image-2.1 Regional Conditioning) separate
            #   Global Prompt + BBoxes into Stage 1 (Global Edit) -> Stage 2 (Per-BBox Crop)
            #   to avoid ConditioningCombine conflicts between daytime BBoxes and global edits.
            use_crop_edit_for_bboxes = bool(caps.use_crop_edit_for_bboxes) or (
                (not is_t2i)
                and has_global_edit_prompt
                and has_visible_bbox_prompt
                and (not bool(caps.use_json_bbox_prompt))
            )

        if is_single_main_tryon:
            use_regional_cond = False
            use_annotated_img = False
        else:
            use_annotated_img = (not is_t2i) and (guide_mode == "annotated" and has_visible_bbox_prompt)
        effective_guide_mode = "annotated" if use_annotated_img else "coords"

        final_prompt = assemble_prompt(
            global_prompt,
            prompt_in,
            bboxes,
            stage1_layers,
            effective_guide_mode,
            auto_expand_bbox=auto_expand_bbox,
            bbox_ref_tags=bbox_ref_tags,
            translate_to_en=translate_to_en,
            is_t2i=is_t2i,
            primary_tag=primary_tag,
            use_json_bbox=bool(caps.use_json_bbox_prompt),
            turnaround_info=turnaround_info,
            concise_tryon=(caps.backend_id == "moss_image"),
            sketch_mode=sketch_mode,
            sketch_info=sketch_info,
        )
        if is_t2i:
            image_list = list(extra_ref_tensors)
        else:
            model_base_pil = (
                build_normalized_sketch_input_pil(
                    state=state,
                    cw=cw,
                    ch=ch,
                    sketch_info=sketch_info,
                    exclude_layer_ids=deferred_ai_text_ids,
                )
                if sketch_mode == "full_sketch"
                else composite_pil
            )
            if use_annotated_img and (not use_crop_edit_for_bboxes):
                # Draw labels strictly INSIDE each box so top tabs never push the subject upward
                strict_annotated_pil = draw_bboxes_on_pil(model_base_pil, bboxes, inside_label=True)
                primary_img_tensor = pil_to_tensor(strict_annotated_pil)
            else:
                primary_img_tensor = pil_to_tensor(model_base_pil)
            image_list = [primary_img_tensor] + extra_ref_tensors

        eff_mult = max(
            normalize_multiple((state.get("canvas") or {}).get("multiple"), default=default_mult),
            int(caps.default_multiple),
        )
        if is_draft:
            if "scale" in draft_cfg and draft_cfg.get("scale") is not None:
                draft_scale = max(0.25, min(1.0, float(draft_cfg.get("scale", caps.default_draft_scale))))
            else:
                draft_scale = float(caps.default_draft_scale)
            # Enforce >= 16px multiple in Draft (Qwen 2.1 DiT patch=2 x 8x VAE = 16px; FLUX=16px; H3=32px)
            # and scale BOTH sides isotropically when enforcing caps.min_draft_side (256px for H3)
            draft_mult = max(eff_mult, 16)
            min_side = max(64, int(getattr(caps, "min_draft_side", 64) or 64))
            orig_ar = float(cw) / float(max(1, ch))
            ideal_dw = float(cw) * draft_scale
            ideal_dh = float(ch) * draft_scale
            if min(ideal_dw, ideal_dh) < float(min_side):
                sc_min = float(min_side) / max(1.0, min(ideal_dw, ideal_dh))
                ideal_dw *= sc_min
                ideal_dh *= sc_min
            w_lo = snap_dim(int(ideal_dw // draft_mult) * draft_mult, draft_mult, min_side, MAX_CANVAS_DIM)
            w_hi = snap_dim(w_lo + draft_mult, draft_mult, min_side, MAX_CANVAS_DIM)
            h_lo = snap_dim(int(ideal_dh // draft_mult) * draft_mult, draft_mult, min_side, MAX_CANVAS_DIM)
            h_hi = snap_dim(h_lo + draft_mult, draft_mult, min_side, MAX_CANVAS_DIM)
            best_pair = (snap_dim(ideal_dw, draft_mult, min_side, MAX_CANVAS_DIM), snap_dim(ideal_dh, draft_mult, min_side, MAX_CANVAS_DIM))
            best_cost = 1e9
            for tw_c in (w_lo, w_hi):
                for th_c in (h_lo, h_hi):
                    ar_err = abs((float(tw_c) / float(max(1, th_c))) - orig_ar) / max(1e-4, orig_ar)
                    sz_err = (abs(tw_c - ideal_dw) / max(1.0, ideal_dw) + abs(th_c - ideal_dh) / max(1.0, ideal_dh)) * 0.25
                    cost = ar_err + sz_err
                    if cost < best_cost:
                        best_cost = cost
                        best_pair = (tw_c, th_c)
            target_w, target_h = best_pair
            steps = int(draft_cfg.get("steps", caps.default_draft_steps))
            cfg = float(draft_cfg.get("cfg", caps.default_cfg))
            sampler_name = str(draft_cfg.get("sampler") or sampler_cfg.get("sampler") or caps.default_sampler)
            scheduler = str(draft_cfg.get("scheduler") or sampler_cfg.get("scheduler") or caps.default_scheduler)
            denoise = float(sampler_cfg.get("denoise", 1.0))
        else:
            target_w = snap_dim(cw, eff_mult, 64, MAX_CANVAS_DIM)
            target_h = snap_dim(ch, eff_mult, 64, MAX_CANVAS_DIM)
            steps = int(sampler_cfg.get("steps", caps.default_steps))
            cfg = float(sampler_cfg.get("cfg", caps.default_cfg))
            sampler_name = str(sampler_cfg.get("sampler") or caps.default_sampler)
            scheduler = str(sampler_cfg.get("scheduler") or caps.default_scheduler)
            denoise = float(sampler_cfg.get("denoise", 1.0))

        # Apply min_long_edge ONLY on Full runs so Draft scale (e.g. 0.25x) is strictly honored!
        if (not is_draft) and caps.min_long_edge and max(target_w, target_h) < int(caps.min_long_edge):
            scale_up = float(caps.min_long_edge) / float(max(1, max(target_w, target_h)))
            target_w = snap_dim(int(round(target_w * scale_up)), eff_mult, 64, MAX_CANVAS_DIM)
            target_h = snap_dim(int(round(target_h * scale_up)), eff_mult, 64, MAX_CANVAS_DIM)

        if caps.force_cfg is not None:
            cfg = float(caps.force_cfg)

        enc_resolution = max(target_w, target_h)
        preview_mode_str = str(sampler_cfg.get("samplingPreview") or "auto")

        seed_mode = str(sampler_cfg.get("seedMode") or "randomize").lower()
        base_seed = int(sampler_cfg.get("seed") or 0)
        if seed_mode in ("random", "randomize") and base_seed <= 0:
            used_seed = random.randint(0, 2**50 - 1)
        elif seed_mode == "random":
            used_seed = random.randint(0, 2**50 - 1)
        else:
            used_seed = base_seed
        if hasattr(backend, "_magic_prompt_seed"):
            backend._magic_prompt_seed = int(used_seed) & 0x7FFFFFFF

        t2i_scene_text, t2i_fg_items = ("", [])
        use_two_stage_t2i = False
        if is_t2i and use_regional_cond:
            t2i_scene_text, t2i_fg_items = partition_t2i_bboxes(
                bboxes=bboxes,
                global_prompt=global_prompt,
                prompt_in=prompt_in,
                bbox_ref_tensors=bbox_ref_tensors,
                translate_to_en=translate_to_en,
            )
            ref_fg_count = sum(1 for it in t2i_fg_items if it.get("ref_t") is not None)
            if ref_fg_count >= 2:
                use_two_stage_t2i = True

        ma_cfg = state.get("multiAngle") or {}
        ma_raw_shots = ma_cfg.get("shots") if isinstance(ma_cfg.get("shots"), list) else []
        ma_use_multishot = bool(ma_cfg.get("enabled", False)) and bool(ma_cfg.get("multiShot", False)) and len(ma_raw_shots) > 0
        ma_shot_specs = []
        if (not is_t2i) and bool(ma_cfg.get("enabled", False)) and (not bool(getattr(caps, "supports_camera_angle", True))):
            print(f"[ComfyUI-jvXimage-editor] 3D Camera Angle skipped: not supported by {caps.display_name}.")
        if (not is_t2i) and bool(ma_cfg.get("enabled", False)) and bool(getattr(caps, "supports_camera_angle", True)):
            if ma_use_multishot:
                for sh in ma_raw_shots:
                    if not isinstance(sh, dict):
                        continue
                    s_az, s_el, s_dist = clamp_angle_for_backend(
                        sh.get("azimuth", 0.0),
                        sh.get("elevation", 0.0),
                        sh.get("distance", 1.0),
                        caps.backend_id,
                    )
                    ma_shot_specs.append((
                        s_az,
                        s_el,
                        s_dist,
                        str(sh.get("hint") or "").strip(),
                        str(sh.get("label") or "").strip(),
                    ))
            else:
                s_az, s_el, s_dist = clamp_angle_for_backend(
                    ma_cfg.get("azimuth", 0.0),
                    ma_cfg.get("elevation", 0.0),
                    ma_cfg.get("distance", 1.0),
                    caps.backend_id,
                )
                if not is_identity_angle(s_az, s_el, s_dist):
                    ma_shot_specs.append((s_az, s_el, s_dist, "", ""))

        ma_active = len(ma_shot_specs) > 0
        shots_ui_payload = None
        step1_bbox_fname = ""

        out_w, out_h = target_w, target_h

        if use_two_stage_t2i:
            # -------------------------------------------------------------
            # Stage 1: Clean Background Scene Generation (ZERO ref images)
            # -------------------------------------------------------------
            bg_base_text = t2i_scene_text or "clean neutral studio backdrop, soft balanced lighting"
            stage1_prompt = (
                f"{bg_base_text}, clean empty background without foreground people or characters"
            )
            clusters = cluster_foreground_bboxes(t2i_fg_items, min_overlap=0.12)
            total_stages = 1 + len(clusters)
            emit_editor_status(unique_id, f"[{caps.display_name}] Stage 1/{total_stages}: Background", 0, total_stages, "sampling")
            stage_log = [f"[Stage 1 - Background ({caps.display_name})]\n{stage1_prompt}"]
            s1_pos, s1_neg, s1_lat = backend.encode(
                prompt=stage1_prompt,
                negative_prompt=negative_prompt,
                target_w=target_w,
                target_h=target_h,
                enc_resolution=enc_resolution,
                image_list=[],
            )
            _, stage1_pil, out_w, out_h = backend.sample_and_decode(
                positive=s1_pos,
                negative=s1_neg,
                latent=s1_lat,
                target_w=target_w,
                target_h=target_h,
                enc_resolution=enc_resolution,
                seed=used_seed,
                steps=steps,
                cfg=cfg,
                sampler_name=sampler_name,
                scheduler=scheduler,
                denoise=denoise,
                preview_mode=preview_mode_str,
            )

            # -------------------------------------------------------------
            # Stage 2: Context-Padded Crop-and-Stitch Placement per Cluster
            # -------------------------------------------------------------
            working_rgb = np.asarray(stage1_pil.convert("RGB"), dtype=np.uint8).copy()
            prev_core_mask = None
            draw_boxes_in_crop = (guide_mode == "annotated")

            for c_idx, cl in enumerate(clusters):
                emit_editor_status(
                    unique_id,
                    f"[{caps.display_name}] Stage {c_idx + 2}/{total_stages}: Region {c_idx + 1}",
                    c_idx + 1,
                    total_stages,
                    "sampling",
                )
                _, _, _, _, cx1, cy1, cx2, cy2 = compute_cluster_crop_rect(cl, out_w, out_h)
                crop_w = max(2, cx2 - cx1)
                crop_h = max(2, cy2 - cy1)
                work_cw, work_ch = compute_crop_work_dims(
                    crop_w,
                    crop_h,
                    is_draft=is_draft,
                    enc_resolution=enc_resolution,
                    multiple=max(16, caps.default_multiple),
                    min_long_override=caps.min_crop_long,
                )

                rel_bbs, cluster_extra_imgs, cluster_prompt = build_t2i_cluster_edit_prompt(
                    cluster_items=cl["items"],
                    cx1=cx1,
                    cy1=cy1,
                    cx2=cx2,
                    cy2=cy2,
                    cw=out_w,
                    ch=out_h,
                    scene_text=t2i_scene_text,
                    external_socket_refs=external_socket_refs,
                    draw_boxes=draw_boxes_in_crop,
                    ref_tag_fn=backend.format_ref_tag,
                )
                crop_pil, pad_box_t2i = prepare_isotropic_crop_pil(working_rgb[cy1:cy2, cx1:cx2], work_cw, work_ch)
                if draw_boxes_in_crop and (pad_box_t2i[0] > 0 or pad_box_t2i[1] > 0):
                    pl, pt, sw_p, sh_p = pad_box_t2i
                    adj_bbs = [
                        {
                            **rb,
                            "x": (pl + float(rb["x"]) * sw_p) / float(work_cw),
                            "y": (pt + float(rb["y"]) * sh_p) / float(work_ch),
                            "w": (float(rb["w"]) * sw_p) / float(work_cw),
                            "h": (float(rb["h"]) * sh_p) / float(work_ch),
                        }
                        for rb in rel_bbs
                    ]
                    crop_input_pil = draw_bboxes_on_pil(crop_pil, adj_bbs, inside_label=True)
                else:
                    crop_input_pil = draw_bboxes_on_pil(crop_pil, rel_bbs, inside_label=True) if draw_boxes_in_crop else crop_pil
                cluster_img_list = ([pil_to_tensor(crop_input_pil)] + cluster_extra_imgs)[: caps.max_ref_images]
                stage_log.append(f"[Stage 2 - Cluster {c_idx + 1} ({crop_w}x{crop_h} -> {work_cw}x{work_ch})]\n{cluster_prompt}")

                crop_enc_res = max(work_cw, work_ch)
                c_pos, c_neg, c_lat = backend.encode(
                    prompt=cluster_prompt,
                    negative_prompt=negative_prompt,
                    target_w=work_cw,
                    target_h=work_ch,
                    enc_resolution=crop_enc_res,
                    image_list=cluster_img_list,
                )
                _, gen_crop_pil, _, _ = backend.sample_and_decode(
                    positive=c_pos,
                    negative=c_neg,
                    latent=c_lat,
                    target_w=work_cw,
                    target_h=work_ch,
                    enc_resolution=crop_enc_res,
                    seed=used_seed + c_idx + 1,
                    steps=steps,
                    cfg=cfg,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                    denoise=1.0,
                    preview_mode=preview_mode_str,
                )
                gen_resized = unpad_isotropic_crop_to_u8(gen_crop_pil, pad_box_t2i, crop_w, crop_h, work_cw, work_ch)
                working_rgb, prev_core_mask = stitch_cluster_crop_onto_canvas(
                    working_rgb_u8=working_rgb,
                    gen_crop_rgb_u8=gen_resized,
                    cluster_items=cl["items"],
                    cx1=cx1,
                    cy1=cy1,
                    cx2=cx2,
                    cy2=cy2,
                    feather_px=feather_px,
                    prev_fg_core_mask=prev_core_mask,
                )

            after_pil = Image.fromarray(working_rgb, mode="RGB")
            final_decoded = pil_to_tensor(after_pil)
            out_prompt = "\n\n".join(stage_log)

        elif (not is_t2i) and use_crop_edit_for_bboxes and has_visible_bbox_prompt:
            # -------------------------------------------------------------
            # Isolated Per-Cluster Crop-and-Stitch BBox Editing
            # -------------------------------------------------------------
            edit_items = []
            for idx, bb in enumerate(bboxes):
                if not bb.get("visible", True):
                    continue
                bb_key = bb.get("id") or f"idx_{idx}"
                act = str(bb.get("action") or "edit").strip().lower()
                ref_t = None if act in ("remove", "delete", "del") else bbox_ref_tensors.get(bb_key)
                ref_rel = "" if act in ("remove", "delete", "del") else str(bb.get("refPath") or "").strip()
                if not expand_bbox_prompt(
                    bb,
                    auto_expand=auto_expand_bbox,
                    ref_tag=(backend.format_ref_tag(2) if ref_t is not None else ""),
                    primary_tag=primary_tag,
                ):
                    continue
                area = max(0.0, float(bb.get("w", 0.0))) * max(0.0, float(bb.get("h", 0.0)))
                edit_items.append({
                    "orig_idx": idx,
                    "bb_key": bb_key,
                    "bb": bb,
                    "area": area,
                    "ref_t": ref_t,
                    "ref_rel": ref_rel,
                })

            # Isolate EVERY BBox into its own single-task crop pass so slightly overlapping
            # boxes (e.g. a Replace box touching a Ref box) never compete or cancel each other out.
            def _edit_pass_order(it):
                a = str(it["bb"].get("action") or "edit").strip().lower()
                if a in ("remove", "delete", "del"):
                    return (0, -float(it["area"]))
                if a == "replace":
                    return (1, -float(it["area"]))
                # Execute Add/Edit BBoxes in Unified Layer Stack back-to-front order (bottom of list -> top of list)
                # so background placements (e.g. items on a desk) render before foreground subjects in front of the desk.
                return (2, -int(it["orig_idx"]))

            ordered_items = sorted(edit_items, key=_edit_pass_order)
            clusters = []
            for it in ordered_items:
                bb = it["bb"]
                bx1 = max(0.0, float(bb.get("x", 0.0)))
                by1 = max(0.0, float(bb.get("y", 0.0)))
                bx2 = min(1.0, bx1 + max(0.0, float(bb.get("w", 0.0))))
                by2 = min(1.0, by1 + max(0.0, float(bb.get("h", 0.0))))
                clusters.append({
                    "items": [it],
                    "ux1": bx1,
                    "uy1": by1,
                    "ux2": bx2,
                    "uy2": by2,
                    "union_area": max(1e-6, (bx2 - bx1) * (by2 - by1)),
                })
            if clusters:
                base_global_text = effective_global_prompt
                has_global_pass = bool(base_global_text)
                total_stages = (1 if has_global_pass else 0) + len(clusters)
                stage_log = []
                g_prompt_en = ""

                if has_global_pass:
                    emit_editor_status(
                        unique_id,
                        f"[{caps.display_name}] Stage 1/{total_stages}: Global Edit",
                        0,
                        total_stages,
                        "sampling",
                    )
                    g_prompt = translate_to_english(base_global_text) if translate_to_en else base_global_text
                    g_prompt_en = translate_to_english(base_global_text) if contains_non_ascii(base_global_text) else g_prompt
                    if caps.use_json_bbox_prompt:
                        g_base_clean = g_prompt_en.rstrip(". ")
                        g_prompt_enc = (
                            g_prompt_en
                            if (primary_tag.lower() in g_prompt_en.lower())
                            else (
                                f"Edit {primary_tag} while keeping the original background layout, structures, and camera perspective of {primary_tag} intact: "
                                f"{g_base_clean}."
                            )
                        )
                    elif caps.supports_image_tags and (primary_tag not in g_prompt):
                        g_prompt_enc = f"Edit {primary_tag}: {g_prompt}"
                    else:
                        g_prompt_enc = g_prompt
                    stage_log.append(f"[Global Edit ({caps.display_name})]\n{g_prompt_enc}")
                    s1_src_pil = (
                        composite_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
                        if (is_draft and composite_pil.size != (target_w, target_h))
                        else composite_pil
                    )
                    g_pos, g_neg, g_lat = backend.encode(
                        prompt=g_prompt_enc,
                        negative_prompt=negative_prompt,
                        target_w=target_w,
                        target_h=target_h,
                        enc_resolution=enc_resolution,
                        image_list=[pil_to_tensor(s1_src_pil)],
                    )
                    _exp_s1 = getattr(backend, "last_expanded_prompt", "") or ""
                    if _exp_s1:
                        stage_log.append(f"[MagicPrompt JSON]\n{_exp_s1}")
                    _, base_pil, out_w, out_h = backend.sample_and_decode(
                        positive=g_pos,
                        negative=g_neg,
                        latent=g_lat,
                        target_w=target_w,
                        target_h=target_h,
                        enc_resolution=enc_resolution,
                        seed=used_seed,
                        steps=steps,
                        cfg=cfg,
                        sampler_name=sampler_name,
                        scheduler=scheduler,
                        denoise=denoise,
                        preview_mode=preview_mode_str,
                    )
                else:
                    base_pil = composite_pil.resize((target_w, target_h), Image.Resampling.LANCZOS).convert("RGB")
                    out_w, out_h = target_w, target_h

                working_rgb = np.asarray(base_pil.convert("RGB"), dtype=np.uint8).copy()
                prev_core_mask = None
                draw_boxes_in_crop = (guide_mode == "annotated")
                stage_offset = 1 if has_global_pass else 0

                for c_idx, cl in enumerate(clusters):
                    st_num = stage_offset + c_idx
                    emit_editor_status(
                        unique_id,
                        f"[{caps.display_name}] Region {c_idx + 1}/{len(clusters)}",
                        st_num,
                        total_stages,
                        "sampling",
                    )
                    is_remove_cl = bool(cl["items"]) and all(
                        str(it["bb"].get("action") or "edit").strip().lower() in ("remove", "delete", "del")
                        for it in cl["items"]
                    )
                    is_blank_remove_cl = is_remove_cl and all(
                        not str(it["bb"].get("prompt") or "").strip()
                        for it in cl["items"]
                    )

                    cl_items_eff = cl["items"]
                    auto_rem_note = ""
                    auto_rem_info = None
                    if is_blank_remove_cl:
                        auto_rem_info = detect_remove_target_auto(
                            clip=getattr(backend, "clip", None),
                            full_rgb_u8=working_rgb,
                            cluster=cl,
                            cw=out_w,
                            ch=out_h,
                            seed=used_seed + c_idx,
                        )
                        if auto_rem_info.get("target"):
                            det_t = auto_rem_info["target"]
                            cl_items_eff = [
                                {**it_e, "bb": {**it_e["bb"], "prompt": det_t}}
                                for it_e in cl["items"]
                            ]
                            auto_rem_note = (
                                f"[Auto-Detect Remove ({auto_rem_info['source']}): "
                                f"'{det_t}' ({auto_rem_info['kind']})]"
                            )
                            print(f"[ComfyUI-jvXimage-editor] {auto_rem_note}")
                        elif auto_rem_info.get("source") == "opencv_boundary":
                            auto_rem_note = "[Auto-Detect Remove (opencv_boundary): attached body/foreground detected -> skipping preclear]"
                            print(f"[ComfyUI-jvXimage-editor] {auto_rem_note}")

                    is_footwear_rem = is_remove_cl and (
                        bool(auto_rem_info and auto_rem_info.get("is_footwear"))
                        or any(
                            is_footwear_remove_target(str(it_f["bb"].get("prompt") or ""))
                            for it_f in cl_items_eff
                        )
                    )
                    is_wearable_rem = is_remove_cl and (
                        is_footwear_rem
                        or bool(auto_rem_info and auto_rem_info.get("is_wearable"))
                        or any(
                            is_wearable_remove_target(str(it_w["bb"].get("prompt") or ""))
                            for it_w in cl_items_eff
                        )
                    )
                    use_preclear_initial = bool(is_blank_remove_cl and (not is_wearable_rem))

                    _, _, _, _, cx1, cy1, cx2, cy2 = compute_cluster_crop_rect(
                        cl, out_w, out_h, is_remove=is_remove_cl, expand_top_full=is_footwear_rem
                    )
                    crop_w = max(2, cx2 - cx1)
                    crop_h = max(2, cy2 - cy1)
                    work_cw, work_ch = compute_crop_work_dims(
                        crop_w,
                        crop_h,
                        is_draft=is_draft,
                        enc_resolution=enc_resolution,
                        multiple=max(16, caps.default_multiple),
                        min_long_override=caps.min_crop_long,
                    )

                    raw_crop_rgb = working_rgb[cy1:cy2, cx1:cx2].copy()
                    crop_ambient_cue = describe_crop_ambient_lighting(raw_crop_rgb)

                    def _run_crop_pass(use_preclear: bool, seed_off: int):
                        r_bbs, c_extras, c_prompt = build_edit_cluster_prompt(
                            cluster_items=cl_items_eff,
                            cx1=cx1,
                            cy1=cy1,
                            cx2=cx2,
                            cy2=cy2,
                            cw=out_w,
                            ch=out_h,
                            auto_expand=auto_expand_bbox,
                            translate_to_en=translate_to_en,
                            draw_boxes=(draw_boxes_in_crop and not is_remove_cl),
                            ref_tag_fn=backend.format_ref_tag,
                            direct_mode=True,
                            precleared_remove=use_preclear,
                            scene_context=g_prompt_en,
                            ambient_lighting=crop_ambient_cue,
                        )
                        if not c_prompt:
                            return None, "", 0
                        src_rgb_for_model = (
                            preclear_remove_crop_rgb(raw_crop_rgb, cl["items"], cx1, cy1, out_w, out_h)
                            if use_preclear
                            else raw_crop_rgb
                        )
                        c_pil, pad_box_ed = prepare_isotropic_crop_pil(src_rgb_for_model, work_cw, work_ch)
                        if draw_boxes_in_crop and not is_remove_cl:
                            pl, pt, sw_p, sh_p = pad_box_ed
                            adj_r_bbs = [
                                {
                                    **rb,
                                    "x": (pl + float(rb["x"]) * sw_p) / float(work_cw),
                                    "y": (pt + float(rb["y"]) * sh_p) / float(work_ch),
                                    "w": (float(rb["w"]) * sw_p) / float(work_cw),
                                    "h": (float(rb["h"]) * sh_p) / float(work_ch),
                                }
                                for rb in r_bbs
                            ]
                            c_in_pil = draw_bboxes_on_pil(c_pil, adj_r_bbs, inside_label=True)
                        else:
                            c_in_pil = c_pil
                        c_imgs = ([pil_to_tensor(c_in_pil)] + c_extras)[: caps.max_ref_images]
                        c_enc_res = max(work_cw, work_ch)
                        c_pos, c_neg, c_lat = backend.encode(
                            prompt=c_prompt,
                            negative_prompt=negative_prompt,
                            target_w=work_cw,
                            target_h=work_ch,
                            enc_resolution=c_enc_res,
                            image_list=c_imgs,
                        )
                        _, g_pil, _, _ = backend.sample_and_decode(
                            positive=c_pos,
                            negative=c_neg,
                            latent=c_lat,
                            target_w=work_cw,
                            target_h=work_ch,
                            enc_resolution=c_enc_res,
                            seed=used_seed + seed_off,
                            steps=steps,
                            cfg=cfg,
                            sampler_name=sampler_name,
                            scheduler=scheduler,
                            denoise=1.0,
                            preview_mode=preview_mode_str,
                        )
                        g_u8 = unpad_isotropic_crop_to_u8(g_pil, pad_box_ed, crop_w, crop_h, work_cw, work_ch)
                        return g_u8, c_prompt, len(c_extras)

                    gen_resized, cluster_prompt, n_c_refs = _run_crop_pass(
                        use_preclear=use_preclear_initial, seed_off=c_idx + 1
                    )
                    if gen_resized is None:
                        continue

                    # Safety fallback for direct Remove: retry ONLY when overall MAE < 4.5, P95 < 12.0,
                    # AND P99 < 22.0 (avoids false fallback when a small target like shoes occupies <5% of a wide BBox).
                    # For wearable/body-attached targets (shoes, heels, glasses, hat, lanyard, etc.), NEVER wipe the
                    # whole BBox with preclear (which would erase the person's feet/face/body); retry with a fresh seed.
                    if is_remove_cl and (not use_preclear_initial):
                        core_chk = np.zeros((crop_h, crop_w), dtype=bool)
                        for it_chk in cl["items"]:
                            bb_c = it_chk["bb"]
                            kx1 = max(0, min(crop_w, int(round(float(bb_c.get("x", 0.0)) * out_w)) - cx1))
                            ky1 = max(0, min(crop_h, int(round(float(bb_c.get("y", 0.0)) * out_h)) - cy1))
                            kx2 = max(kx1 + 1, min(crop_w, int(round((float(bb_c.get("x", 0.0)) + float(bb_c.get("w", 0.0))) * out_w)) - cx1))
                            ky2 = max(ky1 + 1, min(crop_h, int(round((float(bb_c.get("y", 0.0)) + float(bb_c.get("h", 0.0))) * out_h)) - cy1))
                            core_chk[ky1:ky2, kx1:kx2] = True
                        if int(core_chk.sum()) >= 16:
                            pix_diff = np.mean(
                                np.abs(gen_resized[core_chk].astype(np.float32) - raw_crop_rgb[core_chk].astype(np.float32)),
                                axis=-1,
                            )
                            core_mae = float(np.mean(pix_diff))
                            core_p95 = float(np.percentile(pix_diff, 95.0))
                            core_p99 = float(np.percentile(pix_diff, 99.0))
                            if core_mae < 4.5 and core_p95 < 12.0 and core_p99 < 22.0:
                                if is_wearable_rem:
                                    print(
                                        f"[ComfyUI-jvXimage-editor] Wearable Targeted Remove had minimal change "
                                        f"(MAE={core_mae:.2f}, P95={core_p95:.2f}, P99={core_p99:.2f}); "
                                        f"retrying Region {c_idx + 1} with fresh seed (preserving body/feet without preclear)."
                                    )
                                    gen_retry, p_retry, n_r_refs = _run_crop_pass(use_preclear=False, seed_off=c_idx + 101)
                                else:
                                    print(
                                        f"[ComfyUI-jvXimage-editor] Targeted Remove had minimal change "
                                        f"(MAE={core_mae:.2f}, P95={core_p95:.2f}, P99={core_p99:.2f}); "
                                        f"retrying Region {c_idx + 1} with pre-cleared inpaint cue."
                                    )
                                    gen_retry, p_retry, n_r_refs = _run_crop_pass(use_preclear=True, seed_off=c_idx + 101)
                                if gen_retry is not None:
                                    gen_resized, cluster_prompt, n_c_refs = gen_retry, p_retry, n_r_refs

                    _hdr_note = f" {auto_rem_note}" if auto_rem_note else ""
                    stage_log.append(
                        f"[Region {c_idx + 1} ({crop_w}x{crop_h} -> {work_cw}x{work_ch}, refs={n_c_refs}){_hdr_note}]\n{cluster_prompt}"
                    )
                    working_rgb, prev_core_mask = stitch_cluster_crop_onto_canvas(
                        working_rgb_u8=working_rgb,
                        gen_crop_rgb_u8=gen_resized,
                        cluster_items=cl["items"],
                        cx1=cx1,
                        cy1=cy1,
                        cx2=cx2,
                        cy2=cy2,
                        feather_px=feather_px,
                        prev_fg_core_mask=prev_core_mask,
                        restrict_halo_to_band=True,
                    )

                after_pil = Image.fromarray(working_rgb, mode="RGB")
                final_decoded = pil_to_tensor(after_pil)
                out_prompt = "\n\n".join(stage_log)
            else:
                after_pil = composite_pil.resize((target_w, target_h), Image.Resampling.LANCZOS).convert("RGB")
                final_decoded = pil_to_tensor(after_pil)
                out_prompt = final_prompt


        elif (not ma_active) or has_visible_bbox_prompt:
            mode_lbl = "Draft" if is_draft else "Full"
            emit_editor_status(unique_id, f"[{caps.display_name}] {mode_lbl}: Encoding & Sampling", 0, 1, "sampling")

            out_prompt = final_prompt

            eff_global_text = effective_global_prompt
            if eff_global_text and translate_to_en:
                eff_global_text = translate_to_english(eff_global_text)

            base_enc_prompt = final_prompt
            base_enc_imgs = (
                image_list[:1]
                if ((not is_t2i) and use_regional_cond and (not caps.supports_image_tags) and has_visible_bbox_prompt)
                else list(image_list)
            )

            if is_draft and (not is_t2i) and base_enc_imgs and base_enc_imgs[0] is not None:
                im0 = base_enc_imgs[0]
                if im0.ndim == 4 and (int(im0.shape[1]) != int(target_h) or int(im0.shape[2]) != int(target_w)):
                    base_enc_imgs = list(base_enc_imgs)
                    base_enc_imgs[0] = torch.nn.functional.interpolate(
                        im0.movedim(-1, 1), size=(int(target_h), int(target_w)), mode="area"
                    ).movedim(1, -1).contiguous()
            positive, negative, latent = backend.encode(
                prompt=base_enc_prompt,
                negative_prompt=negative_prompt,
                target_w=target_w,
                target_h=target_h,
                enc_resolution=enc_resolution,
                image_list=base_enc_imgs,
            )
            _exp_std = getattr(backend, "last_expanded_prompt", "") or ""
            if _exp_std:
                out_prompt = f"{out_prompt}\n\n[MagicPrompt JSON]\n{_exp_std}".strip()

            if use_regional_cond:
                positive = backend.apply_regional_conditioning(
                    base_positive=positive,
                    negative_prompt=negative_prompt,
                    target_w=target_w,
                    target_h=target_h,
                    enc_resolution=enc_resolution,
                    image_list=image_list,
                    cw=cw,
                    ch=ch,
                    layers=stage1_layers,
                    bboxes=bboxes,
                    feather_px=feather_px,
                    auto_expand_bbox=auto_expand_bbox,
                    bbox_ref_tags=bbox_ref_tags,
                    bbox_ref_tensors=bbox_ref_tensors,
                    composite_pil=composite_pil,
                    use_annotated_img=use_annotated_img,
                    translate_to_en=translate_to_en,
                    is_t2i=is_t2i,
                    global_prompt_text=eff_global_text,
                )

            if (not is_t2i) and (sketch_mode != "full_sketch") and has_mask and (not eff_global_text):
                latent = backend.maybe_attach_noise_mask(latent, mask_np, target_w, target_h)

            final_decoded, after_pil, out_w, out_h = backend.sample_and_decode(
                positive=positive,
                negative=negative,
                latent=latent,
                target_w=target_w,
                target_h=target_h,
                enc_resolution=enc_resolution,
                seed=used_seed,
                steps=steps,
                cfg=cfg,
                sampler_name=sampler_name,
                scheduler=scheduler,
                denoise=denoise,
                preview_mode=preview_mode_str,
            )

            preserve_mode = str(prompt_cfg.get("preserveUnmasked") or "auto").lower().strip()
            has_global_prompt = bool(effective_global_prompt)
            mask_cov = float((mask_np > 0.05).mean()) if has_mask else 0.0
            is_partial_mask = has_mask and (mask_cov < 0.92)
            # Strictly preserve unmasked pixels outside partial BBoxes across ALL backends whenever
            # Global prompt is empty (and whenever preserve_mode == "always"), so regions outside the
            # user's drawn BBox are never overwritten or drifted.
            should_preserve_unmasked = (
                (not is_t2i)
                and (sketch_mode != "full_sketch")
                and is_partial_mask
                and (
                    preserve_mode == "always"
                    or (preserve_mode == "auto" and (not has_global_prompt))
                )
            )
            if should_preserve_unmasked:
                raw_edit_mask_np, _ = build_region_mask(cw, ch, bboxes, stage1_layers, feather_px=0)
                after_pil = align_and_preserve_unmasked_edit(
                    orig_pil=composite_pil,
                    gen_pil=after_pil,
                    raw_edit_mask_np=raw_edit_mask_np,
                    feather_px=feather_px,
                )
                final_decoded = pil_to_tensor(after_pil)
            elif (not is_t2i) and (sketch_mode != "full_sketch") and preserve_mode != "off" and (not (caps.use_json_bbox_prompt and has_mask)):
                after_pil = align_global_edit_pixel_shift(
                    orig_pil=composite_pil,
                    gen_pil=after_pil,
                    translation_only=(is_draft or is_single_main_tryon),
                )
                final_decoded = pil_to_tensor(after_pil)

        # -----------------------------------------------------------------
        # Stage 2: Deferred AI-Blend Text Pass (runs AFTER BBox Remove/Replace
        # so the new Text Layer is blended cleanly onto the erased surface!)
        # -----------------------------------------------------------------
        if deferred_ai_text_layers and ("after_pil" in locals()) and (after_pil is not None):
            emit_editor_status(
                unique_id,
                f"[{caps.display_name}] Stage 2: AI Blend Text",
                1,
                2,
                "sampling",
            )
            cur_w, cur_h = after_pil.size
            text_comp_pil = apply_text_layers(after_pil, deferred_ai_text_layers, cw, ch)
            ux1 = max(0.0, min(b[0] for b in deferred_ai_text_boxes) - 0.02)
            uy1 = max(0.0, min(b[1] for b in deferred_ai_text_boxes) - 0.02)
            ux2 = min(1.0, max(b[0] + b[2] for b in deferred_ai_text_boxes) + 0.02)
            uy2 = min(1.0, max(b[1] + b[3] for b in deferred_ai_text_boxes) + 0.02)
            txt_bb = {
                "x": ux1,
                "y": uy1,
                "w": max(0.02, ux2 - ux1),
                "h": max(0.02, uy2 - uy1),
                "action": "edit",
                "visible": True,
            }
            txt_cl = {
                "items": [{"bb": txt_bb}],
                "ux1": ux1,
                "uy1": uy1,
                "ux2": ux2,
                "uy2": uy2,
                "union_area": max(1e-6, (ux2 - ux1) * (uy2 - uy1)),
            }
            _, _, _, _, t_cx1, t_cy1, t_cx2, t_cy2 = compute_cluster_crop_rect(txt_cl, cur_w, cur_h, is_remove=False)
            t_crop_w = max(2, t_cx2 - t_cx1)
            t_crop_h = max(2, t_cy2 - t_cy1)
            t_work_w, t_work_h = compute_crop_work_dims(
                t_crop_w,
                t_crop_h,
                is_draft=is_draft,
                enc_resolution=enc_resolution,
                multiple=max(16, caps.default_multiple),
                min_long_override=caps.min_crop_long,
            )
            quoted_txts = ", ".join(
                f'"{str(l.get("text") or "").strip().replace(chr(34), chr(92) + chr(34))}"'
                for l in deferred_ai_text_layers
                if str(l.get("text") or "").strip()
            )
            txt_blend_prompt = (
                f"Naturally blend and integrate the text {quoted_txts} already placed in {primary_tag} "
                f"onto the underlying surface so it looks authentically written or printed on that surface. "
                f"Strictly preserve every exact character, glyph shape, font style, color, position, rotation, and size shown in {primary_tag}, "
                f"while harmonizing subtle surface lighting, texture, and shading. Keep all surrounding areas unchanged."
            )
            comp_rgb_s2 = np.asarray(text_comp_pil.convert("RGB"), dtype=np.uint8)
            t_crop_pil, t_pad_box = prepare_isotropic_crop_pil(comp_rgb_s2[t_cy1:t_cy2, t_cx1:t_cx2], t_work_w, t_work_h)
            t_enc_res = max(t_work_w, t_work_h)
            t_pos, t_neg, t_lat = backend.encode(
                prompt=txt_blend_prompt,
                negative_prompt=negative_prompt,
                target_w=t_work_w,
                target_h=t_work_h,
                enc_resolution=t_enc_res,
                image_list=[pil_to_tensor(t_crop_pil)],
            )
            _, t_gen_pil, _, _ = backend.sample_and_decode(
                positive=t_pos,
                negative=t_neg,
                latent=t_lat,
                target_w=t_work_w,
                target_h=t_work_h,
                enc_resolution=t_enc_res,
                seed=(used_seed + 777) & 0xFFFFFFFFFFFFFFFF,
                steps=steps,
                cfg=cfg,
                sampler_name=sampler_name,
                scheduler=scheduler,
                denoise=1.0,
                preview_mode=preview_mode_str,
            )
            t_gen_u8 = unpad_isotropic_crop_to_u8(t_gen_pil, t_pad_box, t_crop_w, t_crop_h, t_work_w, t_work_h)
            base_s1_rgb = np.asarray(after_pil.convert("RGB"), dtype=np.uint8)
            stitched_s2, _ = stitch_cluster_crop_onto_canvas(
                working_rgb_u8=base_s1_rgb,
                gen_crop_rgb_u8=t_gen_u8,
                cluster_items=txt_cl["items"],
                cx1=t_cx1,
                cy1=t_cy1,
                cx2=t_cx2,
                cy2=t_cy2,
                feather_px=feather_px,
            )
            after_pil = Image.fromarray(stitched_s2, mode="RGB")
            final_decoded = pil_to_tensor(after_pil)
            out_prompt = f"{out_prompt}\n\n[Stage 2 - AI Blend Text ({t_crop_w}x{t_crop_h} -> {t_work_w}x{t_work_h})]\n{txt_blend_prompt}".strip()

        face_detailer_cfg = state.get("faceDetailer") or {"mode": "auto"}
        global_text_for_fd = effective_global_prompt

        if not ma_active:
            after_pil, fd_log = run_face_detailer(
                pil_img=after_pil,
                backend=backend,
                face_cfg=face_detailer_cfg,
                bboxes=bboxes,
                bbox_ref_tensors=bbox_ref_tensors,
                negative_prompt=negative_prompt,
                seed=used_seed,
                steps=steps,
                cfg=cfg,
                sampler_name=sampler_name,
                scheduler=scheduler,
                preview_mode=preview_mode_str,
                global_prompt_text=global_text_for_fd,
                unique_id=unique_id,
                is_draft=is_draft,
            )
            if fd_log:
                final_decoded = pil_to_tensor(after_pil)
                out_prompt = f"{out_prompt}\n\n{fd_log}".strip()

            if has_direct_text:
                after_pil = apply_direct_overlay_text_layers(after_pil, layers, cw, ch)
                final_decoded = pil_to_tensor(after_pil)

            if has_output_color and (not applied_pre_output_color):
                after_pil = apply_color_grade_pil(after_pil, output_color_cfg)
                final_decoded = pil_to_tensor(after_pil)

            after_fname = save_temp_png(after_pil, prefix="after")
        else:
            # -------------------------------------------------------------
            # 3D Camera Angle (Beta): MiniMax-H3 Native 360° / Qwen2.1 & FLUX3 ±45° 50%-Step Pan-Outpaint
            # -------------------------------------------------------------
            bbox_subjects_note = ""
            if has_visible_bbox_prompt:
                angle_source_pil = after_pil
                step1_bbox_fname = save_temp_png(after_pil, prefix="step1_bbox")
                pre_stage_header = f"[Step 1 - BBox Pre-Edit ({caps.display_name})]\n{out_prompt}\n\n"
                subj_bits = []
                for b_obj in (bboxes or []):
                    if not b_obj.get("visible", True):
                        continue
                    b_act = str(b_obj.get("action") or "edit").strip().lower()
                    if b_act in ("remove", "delete", "del"):
                        continue
                    b_txt = str(b_obj.get("prompt") or "").strip()
                    if b_txt and (translate_to_en or contains_non_ascii(b_txt)):
                        b_txt = translate_to_english(b_txt)
                    elif b_obj.get("refName") and not b_txt:
                        b_txt = f"placed subject ({b_obj.get('refName')})"
                    if b_txt:
                        subj_bits.append(f"{spatial_hint(b_obj)}: {b_txt}")
                if subj_bits:
                    bbox_subjects_note = (
                        "Keep all newly placed or edited subjects from "
                        + primary_tag
                        + " ("
                        + "; ".join(subj_bits[:4])
                        + ") firmly in place and consistent across the 3D viewpoint."
                    )
            else:
                angle_source_pil = composite_pil
                pre_stage_header = ""

            raw_bg_hint = str(ma_cfg.get("backgroundHint") or ma_cfg.get("sceneHint") or "").strip()
            bg_hint_en = (
                translate_to_english(raw_bg_hint)
                if (raw_bg_hint and (translate_to_en or contains_non_ascii(raw_bg_hint)))
                else raw_bg_hint
            )
            raw_global_only = effective_global_prompt
            global_for_angle = ""
            if raw_global_only and (not has_visible_bbox_prompt):
                raw_g_en = (
                    translate_to_english(raw_global_only)
                    if (translate_to_en or contains_non_ascii(raw_global_only))
                    else raw_global_only
                )
                global_for_angle = strip_camera_angle_clauses(raw_g_en)

            shot_tensors = []
            shot_pils = []
            shot_logs = []
            shots_ui_payload = []
            n_shots = len(ma_shot_specs)

            for s_idx, (s_az, s_el, s_dist, s_hint, s_lbl) in enumerate(ma_shot_specs):
                comb_hint = bg_hint_en
                if s_hint:
                    s_hint_en = (
                        translate_to_english(s_hint)
                        if (translate_to_en or contains_non_ascii(s_hint))
                        else s_hint
                    )
                    comb_hint = f"{comb_hint}. {s_hint_en}".strip(". ") if comb_hint else s_hint_en
                if bbox_subjects_note:
                    comb_hint = f"{comb_hint}. {bbox_subjects_note}".strip(". ") if comb_hint else bbox_subjects_note

                shot_seed = used_seed if (n_shots == 1) else ((used_seed + s_idx * 97) & 0xFFFFFFFFFFFFFFFF)
                try:
                    gray_margin_pct = float(ma_cfg.get("grayMarginPct", 25))
                except (TypeError, ValueError):
                    gray_margin_pct = 25.0
                s_dec, s_pil, s_log = execute_backend_camera_angle_shot(
                    backend=backend,
                    source_pil=angle_source_pil,
                    target_w=target_w,
                    target_h=target_h,
                    ui_azimuth=s_az,
                    ui_elevation=s_el,
                    distance=s_dist,
                    negative_prompt=negative_prompt,
                    seed=shot_seed,
                    steps=steps,
                    cfg=cfg,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                    preview_mode=preview_mode_str,
                    background_hint=comb_hint,
                    global_edit_prompt=global_for_angle,
                    gray_margin_pct=gray_margin_pct,
                    unique_id=unique_id,
                    shot_idx=s_idx,
                    total_shots=n_shots,
                )
                s_pil, s_fd_log = run_face_detailer(
                    pil_img=s_pil,
                    backend=backend,
                    face_cfg=face_detailer_cfg,
                    bboxes=bboxes,
                    bbox_ref_tensors=bbox_ref_tensors,
                    negative_prompt=negative_prompt,
                    seed=shot_seed,
                    steps=steps,
                    cfg=cfg,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                    preview_mode=preview_mode_str,
                    global_prompt_text=global_text_for_fd,
                    unique_id=unique_id,
                    is_draft=is_draft,
                )
                if s_fd_log:
                    s_dec = pil_to_tensor(s_pil)
                    s_log = f"{s_log}\n{s_fd_log}"
                if has_direct_text:
                    s_pil = apply_direct_overlay_text_layers(s_pil, layers, cw, ch)
                    s_dec = pil_to_tensor(s_pil)
                if has_output_color and (not applied_pre_output_color):
                    s_pil = apply_color_grade_pil(s_pil, output_color_cfg)
                    s_dec = pil_to_tensor(s_pil)

                disp_lbl = s_lbl or format_angle_shot_label(s_az, s_el, s_dist)
                s_fname = save_temp_png(s_pil, prefix=f"after_s{s_idx + 1}")
                shot_tensors.append(s_dec)
                shot_pils.append(s_pil)
                shot_logs.append(s_log)
                shots_ui_payload.append({
                    "label": disp_lbl,
                    "after": s_fname,
                    "prompt": pre_stage_header + s_log,
                })

            after_pil = shot_pils[0]
            out_w, out_h = after_pil.size
            final_decoded = torch.cat(shot_tensors, dim=0) if len(shot_tensors) > 1 else shot_tensors[0]
            out_prompt = pre_stage_header + ("\n\n".join(shot_logs))
            after_fname = shots_ui_payload[0]["after"]


        if any(bb.get("visible", True) for bb in (bboxes or [])):
            before_pil = render_layout_preview_pil(pre_grade_before_pil, bboxes, out_w, out_h)
        else:
            before_pil = pre_grade_before_pil.resize((out_w, out_h), Image.Resampling.LANCZOS)
        before_fname = save_temp_png(before_pil, prefix="before")
        elapsed = round(time.time() - t0, 2)

        ui_payload = {
            "jvx_image_editor_result": [
                {
                    "before": before_fname,
                    "after": after_fname,
                    "mode": run_mode,
                    "backendId": caps.backend_id,
                    "backendName": caps.display_name,
                    "width": out_w,
                    "height": out_h,
                    "steps": steps,
                    "seed": used_seed,
                    "elapsed": elapsed,
                    "prompt": out_prompt,
                    "appliedOutputColor": bool(has_output_color and (not applied_pre_output_color)),
                    "angleActive": bool(ma_active),
                    "shots": shots_ui_payload or [],
                    "step1Before": step1_bbox_fname,
                }
            ]
        }

        block_draft = bool(draft_cfg.get("blockDownstream", True))
        if is_draft and block_draft and ExecutionBlocker is not None:
            out_image = ExecutionBlocker(None)
        else:
            out_image = final_decoded

        return {
            "ui": ui_payload,
            "result": (out_image, composite_tensor, mask_tensor, out_w, out_h),
        }


register_routes()

NODE_CLASS_MAPPINGS = {
    "jvX_Image_Editor": jvX_Image_Editor,
    "jvX_Backend_QwenImage21": jvX_Backend_QwenImage21,
    "jvX_Backend_QwenEdit2511": jvX_Backend_QwenEdit2511,
    "jvX_Backend_MiniMaxH3": jvX_Backend_MiniMaxH3,
    "jvX_Backend_Flux3Klein": jvX_Backend_Flux3Klein,
    "jvX_Backend_Ideogram46": jvX_Backend_Ideogram46,
    "jvX_Backend_MossImage": jvX_Backend_MossImage,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "jvX_Image_Editor": "ComfyUI-jvXimage-editor",
    "jvX_Backend_QwenImage21": "jvX Backend: Qwen-Image-2.1",
    "jvX_Backend_QwenEdit2511": "jvX Backend: Qwen-Image-Edit-2511",
    "jvX_Backend_MiniMaxH3": "jvX Backend: MiniMax-H3-Image",
    "jvX_Backend_Flux3Klein": "jvX Backend: FLUX 3 Image Klein",
    "jvX_Backend_Ideogram46": "jvX Backend: Ideogram 4.6 dev",
    "jvX_Backend_MossImage": "jvX Backend: MOSS-Image",
}
