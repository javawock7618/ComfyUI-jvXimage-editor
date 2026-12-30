import torch

from ..core.sampler import sample_and_decode_latent
from ..core.utils import (
    MOSS_EDIT_LORA_AUTO_CHOICE,
    get_vae_downscale_factor,
    get_vae_latent_channels,
    has_comfy_node,
    invoke_comfy_node,
    resolve_moss_edit_lora_model,
    zero_out_conditioning,
)
from .base import BackendCapabilities, ImageEditorBackend


class MossImageBackend(ImageEditorBackend):
    """Unified Backend adapter for MOSS-Image (T2I) and MOSS-Image-Edit (LoRA, ComfyUI v0.43.0+).
    - 5B single-stream DiT with Qwen3.5-9B (`type: moss_image`) + FLUX.2 32ch 1/16 VAE.
    - Empty canvas (T2I): runs clean base MOSS-Image via CLIPTextEncode (with optional SkipLayerGuidanceDiT).
    - Canvas with image(s) (Edit): automatically clones the model and applies MOSS-Image-Edit LoRA
      (e.g. `moss_image_edit_lora_rank_64_bf16.safetensors`) and encodes both positive & negative prompts
      through native `TextEncodeMOSSImageEdit` (up to 4 reference images)."""

    def __init__(
        self,
        model,
        clip,
        vae,
        edit_lora: str = MOSS_EDIT_LORA_AUTO_CHOICE,
        edit_lora_strength: float = 1.0,
        edit_format: str = "Moss-Image-Edit",
        image_strength: float = 1.0,
        use_slg_t2i: bool = False,
    ):
        super().__init__(
            model=model,
            clip=clip,
            vae=vae,
            capabilities=BackendCapabilities(
                backend_id="moss_image",
                display_name="MOSS-Image",
                default_steps=25,
                default_draft_steps=8,
                default_draft_scale=0.25,
                default_cfg=2.5,
                default_sampler="er_sde",
                default_scheduler="simple",
                default_multiple=16,
                default_guide_mode="coords",
                supports_negative=True,
                supports_regional_cond=False,
                supports_image_tags=False,
                max_ref_images=4,
                min_crop_long=1024,
                min_long_edge=0,
                min_draft_side=256,
                force_cfg=None,
                preserve_latent_shape=False,
                use_crop_edit_for_bboxes=True,
                use_json_bbox_prompt=False,
                supports_camera_angle=False,
                supports_char_sheet=False,
            ),
        )
        self.edit_lora = str(edit_lora or MOSS_EDIT_LORA_AUTO_CHOICE)
        self.edit_lora_strength = float(edit_lora_strength if edit_lora_strength is not None else 1.0)
        self.edit_format = str(edit_format or "Moss-Image-Edit")
        self.image_strength = float(image_strength if image_strength is not None else 1.0)
        self.use_slg_t2i = bool(use_slg_t2i)
        self._cached_edit_state = None
        self._cached_slg_model = None
        self._last_is_edit = False

    def format_ref_tag(self, idx_1based: int) -> str:
        return f"image {int(idx_1based)}"

    def get_edit_model_and_state(self):
        if self._cached_edit_state is None:
            self._cached_edit_state = resolve_moss_edit_lora_model(
                model=self.model,
                lora_choice=self.edit_lora,
                strength_model=self.edit_lora_strength,
            )
        return self._cached_edit_state

    def _get_t2i_model(self):
        if not self.use_slg_t2i or not has_comfy_node("SkipLayerGuidanceDiT"):
            return self.model
        if self._cached_slg_model is None:
            try:
                self._cached_slg_model = invoke_comfy_node(
                    "SkipLayerGuidanceDiT",
                    model=self.model,
                    double_layers="22",
                    single_layers="22",
                    start_percent=0.01,
                    end_percent=0.15,
                    rescaling_scale=0.0,
                )[0]
            except Exception as e:
                print(f"[ComfyUI-jvXimage-editor] MOSS-Image SkipLayerGuidanceDiT skipped: {e}")
                self._cached_slg_model = self.model
        return self._cached_slg_model

    def _encode_t2i_text(self, text: str):
        if has_comfy_node("CLIPTextEncode"):
            return invoke_comfy_node("CLIPTextEncode", clip=self.clip, text=text or "")[0]
        tokens = self.clip.tokenize(text or "")
        return self.clip.encode_from_tokens_scheduled(tokens)

    def _prepare_edit_images(self, imgs: list, target_w: int, target_h: int) -> list:
        out = []
        max_ref_edge = max(1024, max(int(target_w), int(target_h)))
        for img_i, img_t in enumerate(imgs or []):
            if img_t is None:
                continue
            rgb = img_t[:, :, :, :3]
            if rgb.ndim == 4:
                rh_in, rw_in = int(rgb.shape[1]), int(rgb.shape[2])
                if img_i == 0:
                    if rh_in != int(target_h) or rw_in != int(target_w):
                        interp_mode = "area" if (rh_in > int(target_h) or rw_in > int(target_w)) else "bilinear"
                        kw_i = {"align_corners": False} if interp_mode == "bilinear" else {}
                        rgb = torch.nn.functional.interpolate(
                            rgb.movedim(-1, 1), size=(int(target_h), int(target_w)), mode=interp_mode, **kw_i
                        ).movedim(1, -1).contiguous()
                elif max(rh_in, rw_in) > max_ref_edge:
                    sc_r = float(max_ref_edge) / float(max(rh_in, rw_in))
                    nh_r = max(64, int(round((rh_in * sc_r) / 16.0)) * 16)
                    nw_r = max(64, int(round((rw_in * sc_r) / 16.0)) * 16)
                    rgb = torch.nn.functional.interpolate(
                        rgb.movedim(-1, 1), size=(nh_r, nw_r), mode="area"
                    ).movedim(1, -1).contiguous()
            out.append(rgb)
        return out

    def _encode_moss_edit_single(self, text: str, prep_imgs: list):
        """Invoke ComfyUI native `TextEncodeMOSSImageEdit` with autogrow / flat-kw compatibility."""
        images_dict_0 = {f"image_{i}": im for i, im in enumerate(prep_imgs)}
        images_dict_1 = {f"image_{i + 1}": im for i, im in enumerate(prep_imgs)}
        base_kw = {
            "clip": self.clip,
            "prompt": text or "",
            "vae": self.vae,
            "edit_format": self.edit_format,
            "image_strength": float(self.image_strength),
        }
        attempts = [
            {**base_kw, "images": images_dict_0},
            {**base_kw, "images": images_dict_1},
            {**base_kw, **images_dict_0},
            {**base_kw, **images_dict_1},
            {**base_kw, "images": prep_imgs[0] if prep_imgs else None},
        ]
        last_err = None
        for kw_try in attempts:
            try:
                res = invoke_comfy_node("TextEncodeMOSSImageEdit", **kw_try)
                if res and res[0] is not None:
                    return res[0]
            except (TypeError, ValueError, KeyError) as e:
                last_err = e
                continue
        raise RuntimeError(f"TextEncodeMOSSImageEdit failed: {last_err}")

    def encode(
        self,
        prompt: str,
        negative_prompt: str,
        target_w: int,
        target_h: int,
        enc_resolution: int,
        image_list: list,
    ):
        imgs = [im for im in (image_list or []) if im is not None][: self.capabilities.max_ref_images]
        self._last_is_edit = bool(imgs)
        neg_txt = str(negative_prompt or "").strip()

        ref_channels = None
        ref_downscale = None

        if imgs:
            prep_imgs = self._prepare_edit_images(imgs, target_w, target_h)
            if has_comfy_node("TextEncodeMOSSImageEdit"):
                positive = self._encode_moss_edit_single(prompt or "", prep_imgs)
                negative = self._encode_moss_edit_single(neg_txt, prep_imgs)
            else:
                # Fallback for older ComfyUI builds without TextEncodeMOSSImageEdit
                positive = self._encode_t2i_text(prompt or "")
                negative = self._encode_t2i_text(neg_txt) if neg_txt else zero_out_conditioning(positive)
                if self.vae is not None and has_comfy_node("ReferenceLatent"):
                    for rgb in prep_imgs:
                        ref_samples = self.vae.encode(rgb)
                        if isinstance(ref_samples, torch.Tensor) and ref_samples.ndim >= 4:
                            ref_channels = int(ref_samples.shape[1])
                            est = float(max(int(rgb.shape[1]), int(rgb.shape[2]))) / float(
                                max(1, max(int(ref_samples.shape[-2]), int(ref_samples.shape[-1])))
                            )
                            ref_downscale = min((8, 16, 32), key=lambda c: abs(c - est))
                        positive = invoke_comfy_node(
                            "ReferenceLatent", conditioning=positive, latent={"samples": ref_samples}
                        )[0]
                        negative = invoke_comfy_node(
                            "ReferenceLatent", conditioning=negative, latent={"samples": ref_samples}
                        )[0]
        else:
            positive = self._encode_t2i_text(prompt or "")
            negative = self._encode_t2i_text(neg_txt) if neg_txt else zero_out_conditioning(positive)

        latent = None
        if has_comfy_node("EmptyFlux2LatentImage"):
            try:
                latent = invoke_comfy_node(
                    "EmptyFlux2LatentImage",
                    width=int(target_w),
                    height=int(target_h),
                    batch_size=1,
                )[0]
            except Exception:
                latent = None

        if latent is None:
            ch = ref_channels or get_vae_latent_channels(self.vae, default=32)
            ds = ref_downscale or get_vae_downscale_factor(self.vae, enc_resolution=enc_resolution)
            latent = self.make_empty_latent(
                target_w,
                target_h,
                enc_resolution=enc_resolution,
                channels_override=ch,
                downscale_override=ds,
            )
        return positive, negative, latent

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
        if model_override is not None:
            active_model = model_override
        elif self._last_is_edit:
            active_model, _, _ = self.get_edit_model_and_state()
        else:
            active_model = self._get_t2i_model()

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
            cfg=float(cfg),
            sampler_name=sampler_name,
            scheduler=scheduler,
            denoise=denoise,
            force_zero_latent=force_zero_latent,
            stage_schedule=stage_schedule,
            preview_mode=preview_mode,
            preserve_latent_shape=bool(self.capabilities.preserve_latent_shape),
        )
