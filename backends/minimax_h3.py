import cv2
import numpy as np
import torch

from ..core.utils import (
    MAX_CANVAS_DIM,
    invoke_comfy_node,
    snap_dim,
    zero_out_conditioning,
)
from .base import BackendCapabilities, ImageEditorBackend


class MiniMaxH3ImageBackend(ImageEditorBackend):
    """Backend adapter for MiniMax-H3-Image (MiniMaxH3ImageConditioning, ComfyUI 0.45.0+).
    - Supports up to 16 reference images (<image1> ..), 24ch 1/16 latent, 32px resolution snapping.
    - Forces CFG=1.0 with ConditioningZeroOut negative conditioning (per PDD 6-step head spec)."""

    def __init__(
        self,
        model,
        clip,
        vae,
        use_latent_noise_mask: bool = False,
        vl_clip=None,
    ):
        super().__init__(
            model=model,
            clip=clip,
            vae=vae,
            vl_clip=vl_clip,
            capabilities=BackendCapabilities(
                backend_id="minimax_h3",
                display_name="MiniMax-H3-Image",
                default_steps=6,
                default_draft_steps=2,
                default_draft_scale=0.25,
                default_cfg=1.0,
                default_sampler="euler",
                default_scheduler="simple",
                default_multiple=32,
                default_guide_mode="coords",
                supports_negative=False,
                supports_regional_cond=False,
                supports_image_tags=True,
                max_ref_images=16,
                min_crop_long=1024,
                min_long_edge=1024,
                min_draft_side=256,
                force_cfg=1.0,
                preserve_latent_shape=True,
                use_crop_edit_for_bboxes=True,
            ),
        )
        self.use_latent_noise_mask = bool(use_latent_noise_mask)

    def encode(
        self,
        prompt: str,
        negative_prompt: str,
        target_w: int,
        target_h: int,
        enc_resolution: int,
        image_list: list,
    ):
        tw_f, th_f = float(max(1, target_w)), float(max(1, target_h))
        if min(tw_f, th_f) < 256.0:
            sc_min = 256.0 / min(tw_f, th_f)
            tw_f *= sc_min
            th_f *= sc_min
        w32 = snap_dim(int(round(tw_f)), 32, 256, MAX_CANVAS_DIM)
        h32 = snap_dim(int(round(th_f)), 32, 256, MAX_CANVAS_DIM)

        images_dict = {}
        for idx, img_t in enumerate((image_list or [])[:16]):
            if img_t is not None:
                images_dict[f"image_{idx + 1}"] = img_t

        base_kw = {
            "clip": self.clip,
            "prompt": prompt or "",
            "width": int(w32),
            "height": int(h32),
            "vae": self.vae,
        }
        strict_kw = dict(base_kw)
        if images_dict:
            strict_kw["images"] = images_dict

        try:
            res = invoke_comfy_node("MiniMaxH3ImageConditioning", **strict_kw)
        except TypeError:
            flat_kw = dict(base_kw)
            for k, v in images_dict.items():
                flat_kw[k] = v
            res = invoke_comfy_node("MiniMaxH3ImageConditioning", **flat_kw)

        if len(res) < 2:
            raise RuntimeError(f"MiniMaxH3ImageConditioning returned unexpected outputs (len={len(res)}).")

        positive = res[0]
        latent = res[1]
        negative = zero_out_conditioning(positive)
        return positive, negative, latent

    def maybe_attach_noise_mask(self, latent: dict, mask_np: np.ndarray, target_w: int, target_h: int) -> dict:
        if not self.use_latent_noise_mask or mask_np is None:
            return latent
        if not isinstance(latent, dict) or "samples" not in latent:
            return latent
        m = mask_np.astype(np.float32)
        if float(m.max()) <= 0.01:
            return latent
        if m.shape[0] != target_h or m.shape[1] != target_w:
            m = cv2.resize(m, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        mask_t = torch.from_numpy(np.clip(m, 0.0, 1.0)).unsqueeze(0)
        return {**latent, "noise_mask": mask_t}
