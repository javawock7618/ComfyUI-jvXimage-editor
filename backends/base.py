from dataclasses import dataclass, asdict
import re
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

from ..core.canvas import draw_bboxes_on_pil, single_bbox_mask, single_text_layer_mask
from ..core.layout import (
    expand_bbox_prompt,
    format_text_layer_instruction,
    is_tryon_bbox,
    spatial_hint,
)
from ..core.sampler import sample_and_decode_latent
from ..core.utils import (
    COLOR_NAME_MAP,
    LORA_AUTO_CHOICE,
    resolve_outpaint_lora_model,
    get_vae_downscale_factor,
    get_vae_latent_channels,
    has_comfy_node,
    invoke_comfy_node,
    pil_to_tensor,
)


@dataclass
class BackendCapabilities:
    backend_id: str = "generic"
    display_name: str = "Generic Backend"
    default_steps: int = 8
    default_draft_steps: int = 3
    default_draft_scale: float = 0.25
    default_cfg: float = 1.0
    default_sampler: str = "euler"
    default_scheduler: str = "simple"
    default_multiple: int = 8
    default_guide_mode: str = "annotated"
    supports_negative: bool = True
    supports_regional_cond: bool = True
    supports_image_tags: bool = True
    max_ref_images: int = 16
    min_crop_long: int = 0
    min_long_edge: int = 0
    min_draft_side: int = 64
    force_cfg: Optional[float] = None
    preserve_latent_shape: bool = False
    use_crop_edit_for_bboxes: bool = False
    use_json_bbox_prompt: bool = False
    supports_camera_angle: bool = True
    supports_char_sheet: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


class ImageEditorBackend:
    """Abstract base adapter connecting a diffusion/editing model stack to jvX Image Editor."""

    def __init__(
        self,
        model,
        clip,
        vae,
        capabilities: BackendCapabilities,
        outpaint_lora: str = LORA_AUTO_CHOICE,
        outpaint_lora_strength: float = 1.0,
        vl_clip=None,
    ):
        self.model = model
        self.clip = clip
        self.vae = vae
        self.vl_clip = vl_clip
        self.capabilities = capabilities
        self.outpaint_lora = str(outpaint_lora or LORA_AUTO_CHOICE)
        self.outpaint_lora_strength = float(outpaint_lora_strength if outpaint_lora_strength is not None else 1.0)
        self._cached_outpaint_state = None

    def get_vl_clip(self, override_clip=None):
        """Return the preferred Vision-Language CLIP for VL Keypoint Hint & Remove auto-detection."""
        if override_clip is not None:
            return override_clip
        if getattr(self, "vl_clip", None) is not None:
            return self.vl_clip
        return self.clip

    def get_outpaint_model_and_state(self):
        if self._cached_outpaint_state is None:
            self._cached_outpaint_state = resolve_outpaint_lora_model(
                model=self.model,
                lora_choice=self.outpaint_lora,
                strength_model=self.outpaint_lora_strength,
                backend_id=self.capabilities.backend_id,
            )
        return self._cached_outpaint_state

    def format_ref_tag(self, idx_1based: int) -> str:
        if self.capabilities.supports_image_tags:
            return f"<image{int(idx_1based)}>"
        if int(idx_1based) <= 1:
            return "the original image"
        if int(idx_1based) == 2:
            return "the reference image"
        return f"reference image {int(idx_1based) - 1}"

    def make_empty_latent(
        self,
        target_w: int,
        target_h: int,
        enc_resolution: int = None,
        channels_override: int = None,
        downscale_override: int = None,
    ) -> dict:
        downscale = downscale_override or get_vae_downscale_factor(self.vae, enc_resolution=enc_resolution)
        ch = channels_override or get_vae_latent_channels(self.vae, default=16)
        lat_h = max(4, int(round(target_h / float(downscale))))
        lat_w = max(4, int(round(target_w / float(downscale))))
        samples = torch.zeros([1, int(ch), lat_h, lat_w], dtype=torch.float32)
        return {"samples": samples}

    def encode(
        self,
        prompt: str,
        negative_prompt: str,
        target_w: int,
        target_h: int,
        enc_resolution: int,
        image_list: list,
    ):
        raise NotImplementedError("Subclasses must implement encode().")

    def maybe_attach_noise_mask(self, latent: dict, mask_np: np.ndarray, target_w: int, target_h: int) -> dict:
        return latent

    def apply_regional_conditioning(
        self,
        base_positive,
        negative_prompt: str,
        target_w: int,
        target_h: int,
        enc_resolution: int,
        image_list: list,
        cw: int,
        ch: int,
        layers: list,
        bboxes: list,
        feather_px: int = 8,
        auto_expand_bbox: bool = True,
        bbox_ref_tags: dict = None,
        bbox_ref_tensors: dict = None,
        composite_pil: Image.Image = None,
        use_annotated_img: bool = True,
        translate_to_en: bool = False,
        is_t2i: bool = False,
        global_prompt_text: str = "",
    ):
        if not self.capabilities.supports_regional_cond or is_t2i:
            return base_positive
        if not has_comfy_node("ConditioningSetMask") or not has_comfy_node("ConditioningCombine"):
            return base_positive

        bbox_ref_tags = bbox_ref_tags or {}
        bbox_ref_tensors = bbox_ref_tensors or {}
        primary_tag = self.format_ref_tag(1)
        max_refs = max(1, int(self.capabilities.max_ref_images))

        def _feather(m: np.ndarray) -> np.ndarray:
            if feather_px and int(feather_px) > 0:
                ys_m, xs_m = np.where(m > 0.5)
                if len(ys_m):
                    mh = int(ys_m.max() - ys_m.min() + 1)
                    mw = int(xs_m.max() - xs_m.min() + 1)
                    eff_f = max(2, min(int(feather_px), max(2, int(round(min(mw, mh) * 0.05)))))
                else:
                    eff_f = int(feather_px)
                k = eff_f * 2 + 1
                blurred = np.clip(cv2.GaussianBlur(m, (k, k), 0), 0.0, 1.0)
                return np.maximum(blurred, m)
            return np.clip(m, 0.0, 1.0)

        regions = []
        for l in layers:
            if not l.get("visible", True) or l.get("type") != "text":
                continue
            if str(l.get("renderMode") or "ai_blend") != "ai_blend":
                continue
            inst = format_text_layer_instruction(l, primary_tag=primary_tag)
            if not inst:
                continue
            m = single_text_layer_mask(cw, ch, l, pad_px=max(10, int(feather_px) + 6))
            if float(m.max()) > 0.0:
                regions.append((1.0, inst, m, image_list[:max_refs], 1.0))

        ref_fg_items = []
        non_ref_bbs = []
        for idx, bb in enumerate(bboxes):
            if not bb.get("visible", True):
                continue
            bb_key = bb.get("id") or f"idx_{idx}"
            ref_t = bbox_ref_tensors.get(bb_key)
            act = str(bb.get("action") or "edit").strip().lower()
            area = float(bb.get("w", 0.0)) * float(bb.get("h", 0.0))
            if ref_t is not None and composite_pil is not None and act not in ("remove", "delete", "del"):
                ref_fg_items.append({
                    "orig_idx": idx,
                    "bb_key": bb_key,
                    "bb": bb,
                    "area": area,
                    "ref_t": ref_t,
                    "ref_rel": str(bb.get("refPath") or "").strip(),
                })
            else:
                non_ref_bbs.append((idx, bb_key, bb, area))

        for it in ref_fg_items:
            bb = it["bb"]
            ref_t = it["ref_t"]
            color_hex = str(bb.get("color") or "#ef4444").lower()
            cname = COLOR_NAME_MAP.get(color_hex, "colored")
            side_hint = spatial_hint(bb)
            single_bb = {**bb, "_label": "#1"}
            single_img_pil = draw_bboxes_on_pil(composite_pil, [single_bb], inside_label=True) if use_annotated_img else composite_pil
            reg_images = [pil_to_tensor(single_img_pil), ref_t][:max_refs]
            bp = expand_bbox_prompt(
                bb,
                auto_expand=auto_expand_bbox,
                ref_tag=self.format_ref_tag(2),
                compact_ref=False,
                translate_to_en=translate_to_en,
                primary_tag=primary_tag,
            )
            g_atmo = (
                f" Match the global scene lighting and atmosphere ({global_prompt_text.strip()})."
                if str(global_prompt_text or "").strip()
                else ""
            )
            if use_annotated_img:
                reg_prompt = (
                    f"In {primary_tag}, strictly inside the marked {cname} bounding box #1 ({side_hint}): {bp}{g_atmo} "
                    f"Remove the bounding box outline and inside label in the final image."
                )
            else:
                reg_prompt = f"In {primary_tag}, strictly inside the target region ({side_hint}): {bp}{g_atmo}"
            m = single_bbox_mask(cw, ch, bb)
            raw_s = bb.get("strength", None)
            try:
                user_s = float(raw_s) if raw_s is not None else 1.0
                if is_tryon_bbox(bb, translate_to_en=translate_to_en) and (abs(user_s - 1.0) < 1e-3 or abs(user_s - 1.25) < 1e-3):
                    eff_s = 1.55
                else:
                    eff_s = 1.35 if abs(user_s - 1.0) < 1e-3 else max(0.05, min(5.0, user_s))
            except (TypeError, ValueError):
                eff_s = 1.55 if is_tryon_bbox(bb, translate_to_en=translate_to_en) else 1.35
            if bp and float(m.max()) > 0.0:
                regions.append((it["area"], reg_prompt, m, reg_images, eff_s))

        for _idx, bb_key, bb, area in non_ref_bbs:
            color_hex = str(bb.get("color") or "#ef4444").lower()
            cname = COLOR_NAME_MAP.get(color_hex, "colored")
            side_hint = spatial_hint(bb)
            act = str(bb.get("action") or "edit").strip().lower()
            if act in ("delete", "del"):
                act = "remove"
            ref_tag = "" if act == "remove" else bbox_ref_tags.get(bb_key, "")
            bp = expand_bbox_prompt(
                bb,
                auto_expand=auto_expand_bbox,
                ref_tag=ref_tag,
                compact_ref=False,
                translate_to_en=translate_to_en,
                primary_tag=primary_tag,
            )
            if not bp:
                continue
            uses_extra_tag = bool(re.search(r"<image[2-9]\d*>", bp, flags=re.IGNORECASE))
            if composite_pil is not None and not uses_extra_tag:
                single_bb = {**bb, "_label": "#1"}
                single_img_pil = draw_bboxes_on_pil(composite_pil, [single_bb], inside_label=True) if use_annotated_img else composite_pil
                reg_images = [pil_to_tensor(single_img_pil)]
                reg_prompt = (
                    f"In {primary_tag}, inside the marked {cname} bounding box #1 ({side_hint}): {bp} "
                    f"Remove the bounding box outline and label in the final image."
                    if use_annotated_img
                    else f"In {primary_tag}, on the {side_hint}: {bp}"
                )
            else:
                reg_images = image_list[:max_refs]
                reg_prompt = (
                    f"In {primary_tag}, inside the {cname} bounding box ({side_hint}): {bp}"
                    if use_annotated_img
                    else bp
                )
            default_s = 1.25 if act in ("replace", "remove") else 1.0
            raw_s = bb.get("strength", None)
            try:
                strength = max(0.05, min(5.0, float(raw_s))) if raw_s is not None else default_s
            except (TypeError, ValueError):
                strength = default_s
            m = single_bbox_mask(cw, ch, bb)
            if float(m.max()) > 0.0:
                regions.append((area, reg_prompt, m, reg_images, strength))

        if not regions:
            return base_positive

        regions.sort(key=lambda r: r[0])
        claimed_edit = np.zeros((ch, cw), dtype=np.float32)
        masked_region_conds = []
        for _area, reg_prompt, raw_m, reg_images, strength in regions:
            try:
                eff_m = np.clip(raw_m - 0.65 * claimed_edit, 0.0, 1.0)
                if float(eff_m.max()) <= 0.01:
                    continue
                feath_m = _feather(eff_m)
                claimed_edit = np.clip(claimed_edit + feath_m, 0.0, 1.0)
                reg_pos, _, _ = self.encode(
                    prompt=reg_prompt,
                    negative_prompt=negative_prompt,
                    target_w=target_w,
                    target_h=target_h,
                    enc_resolution=enc_resolution,
                    image_list=reg_images,
                )
                mask_t = torch.from_numpy(feath_m).unsqueeze(0)
                masked_pos = invoke_comfy_node(
                    "ConditioningSetMask",
                    conditioning=reg_pos,
                    mask=mask_t,
                    set_cond_area="default",
                    strength=float(strength),
                )[0]
                masked_region_conds.append(masked_pos)
            except Exception as e:
                print(f"[ComfyUI-jvXimage-editor] Regional conditioning skipped: {e}")

        if not masked_region_conds:
            return base_positive

        combined = base_positive

        for m_pos in masked_region_conds:
            try:
                combined = invoke_comfy_node(
                    "ConditioningCombine",
                    conditioning_1=combined,
                    conditioning_2=m_pos,
                )[0]
            except Exception as e:
                print(f"[ComfyUI-jvXimage-editor] Regional combine skipped: {e}")

        return combined

    def sample_and_decode(
        self,
        positive,
        negative,
        latent,
        target_w: int,
        target_h: int,
        enc_resolution: int,
        seed: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        denoise: float,
        force_zero_latent: bool = False,
        stage_schedule=None,
        preview_mode: str = "auto",
        model_override=None,
    ):
        eff_cfg = float(self.capabilities.force_cfg) if self.capabilities.force_cfg is not None else float(cfg)
        active_model = model_override if model_override is not None else self.model
        return sample_and_decode_latent(
            work_model=active_model,
            vae=self.vae,
            positive=positive,
            negative=negative,
            latent=latent,
            target_w=target_w,
            target_h=target_h,
            enc_resolution=enc_resolution,
            seed=seed,
            steps=steps,
            cfg=eff_cfg,
            sampler_name=sampler_name,
            scheduler=scheduler,
            denoise=denoise,
            force_zero_latent=force_zero_latent,
            stage_schedule=stage_schedule,
            preview_mode=preview_mode,
            preserve_latent_shape=bool(self.capabilities.preserve_latent_shape),
        )
