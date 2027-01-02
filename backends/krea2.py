from ..core.sampler import sample_and_decode_latent
from ..core.utils import (
    KREA2_STYLE_LORA_AUTO_CHOICE,
    get_vae_downscale_factor,
    get_vae_latent_channels,
    has_comfy_node,
    invoke_comfy_node,
    resolve_krea2_style_lora_model,
    zero_out_conditioning,
)
from .base import BackendCapabilities, ImageEditorBackend


class Krea2Backend(ImageEditorBackend):
    """Backend adapter for Krea 2 (Turbo / RAW) with Qwen3-VL-4B (`type: krea2`) and Qwen-Image 16ch 1/8 VAE.
    - Empty canvas (T2I, no reference images): runs clean base Krea 2 via `CLIPTextEncode` with `style_ref_lora`
      automatically OFF (zero LoRA overhead/contamination on pure T2I).
    - Reference / simple edit (1–3 images): encodes via `TextEncodeQwenImageEditPlus` (with official
      `FluxKontextMultiReferenceLatentMethod` when available) and automatically applies the detected
      `style_ref_lora` (e.g. `krea2_style_reference.safetensors` or `krea2-identity-edit` LoRA) when set to Auto.
    - Optionally applies resolution-aware `ModelSamplingFlux` (`max_shift=1.15`, `base_shift=0.50`).
    - 3D Camera Angle and 4-Column Character Sheet are disabled (`supports_camera_angle=False`, `supports_char_sheet=False`)."""

    def __init__(
        self,
        model,
        clip,
        vae,
        style_ref_lora: str = KREA2_STYLE_LORA_AUTO_CHOICE,
        style_ref_lora_strength: float = 1.0,
        ref_latent_method: str = "index_timestep_zero",
        use_flux_shift: bool = True,
        max_shift: float = 1.15,
        base_shift: float = 0.50,
    ):
        super().__init__(
            model=model,
            clip=clip,
            vae=vae,
            capabilities=BackendCapabilities(
                backend_id="krea2",
                display_name="Krea 2",
                default_steps=8,
                default_draft_steps=3,
                default_draft_scale=0.25,
                default_cfg=1.0,
                default_sampler="euler",
                default_scheduler="simple",
                default_multiple=16,
                default_guide_mode="coords",
                supports_negative=True,
                supports_regional_cond=False,
                supports_image_tags=False,
                max_ref_images=3,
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
        self.style_ref_lora = str(style_ref_lora or KREA2_STYLE_LORA_AUTO_CHOICE)
        self.style_ref_lora_strength = float(
            style_ref_lora_strength if style_ref_lora_strength is not None else 1.0
        )
        self.ref_latent_method = str(ref_latent_method or "index_timestep_zero").strip()
        self.use_flux_shift = bool(use_flux_shift)
        self.max_shift = float(max_shift if max_shift is not None else 1.15)
        self.base_shift = float(base_shift if base_shift is not None else 0.50)
        self._cached_ref_lora_state = None
        self._cached_flux_shift_models = {}
        self._last_has_ref = False

    def format_ref_tag(self, idx_1based: int) -> str:
        return f"Picture {int(idx_1based)}"

    def get_style_ref_model_and_state(self):
        if self._cached_ref_lora_state is None:
            self._cached_ref_lora_state = resolve_krea2_style_lora_model(
                model=self.model,
                lora_choice=self.style_ref_lora,
                strength_model=self.style_ref_lora_strength,
            )
        return self._cached_ref_lora_state

    def _apply_flux_shift(self, base_model, target_w: int, target_h: int):
        if (not self.use_flux_shift) or (base_model is None) or (not has_comfy_node("ModelSamplingFlux")):
            return base_model
        key = (id(base_model), int(target_w), int(target_h), round(self.max_shift, 4), round(self.base_shift, 4))
        if key in self._cached_flux_shift_models:
            return self._cached_flux_shift_models[key]
        try:
            shifted = invoke_comfy_node(
                "ModelSamplingFlux",
                model=base_model,
                max_shift=float(self.max_shift),
                base_shift=float(self.base_shift),
                width=int(target_w),
                height=int(target_h),
            )[0]
            if len(self._cached_flux_shift_models) >= 8:
                self._cached_flux_shift_models.clear()
            self._cached_flux_shift_models[key] = shifted
            return shifted
        except Exception as e:
            print(f"[ComfyUI-jvXimage-editor] Krea 2 ModelSamplingFlux skipped: {e}")
            return base_model

    def _encode_t2i_text(self, text: str):
        if has_comfy_node("CLIPTextEncode"):
            return invoke_comfy_node("CLIPTextEncode", clip=self.clip, text=text or "")[0]
        tokens = self.clip.tokenize(text or "")
        return self.clip.encode_from_tokens_scheduled(tokens)

    def _apply_ref_latent_method(self, cond):
        method = self.ref_latent_method
        if (not method) or method.lower() == "none":
            return cond
        if not has_comfy_node("FluxKontextMultiReferenceLatentMethod"):
            return cond
        try:
            res = invoke_comfy_node(
                "FluxKontextMultiReferenceLatentMethod",
                conditioning=cond,
                reference_latents_method=method,
            )
            if res and res[0] is not None:
                return res[0]
        except Exception as e:
            print(f"[ComfyUI-jvXimage-editor] Krea 2 FluxKontextMultiReferenceLatentMethod skipped: {e}")
        return cond

    def _encode_edit_plus(self, text: str, imgs: list):
        if has_comfy_node("TextEncodeQwenImageEditPlus"):
            kw = {
                "clip": self.clip,
                "prompt": text or "",
                "vae": self.vae,
            }
            for idx, img_t in enumerate(imgs[:3]):
                kw[f"image{idx + 1}"] = img_t
            cond = invoke_comfy_node("TextEncodeQwenImageEditPlus", **kw)[0]
            return self._apply_ref_latent_method(cond)
        if has_comfy_node("TextEncodeQwenImageEdit"):
            kw = {
                "clip": self.clip,
                "prompt": text or "",
                "vae": self.vae,
            }
            if imgs:
                kw["image"] = imgs[0]
            cond = invoke_comfy_node("TextEncodeQwenImageEdit", **kw)[0]
            return self._apply_ref_latent_method(cond)
        raise RuntimeError(
            "Neither 'TextEncodeQwenImageEditPlus' nor 'TextEncodeQwenImageEdit' is available in this ComfyUI build."
        )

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
        self._last_has_ref = bool(imgs)
        neg_txt = str(negative_prompt or "").strip()

        if imgs:
            positive = self._encode_edit_plus(prompt or "", imgs)
            if neg_txt:
                negative = self._encode_edit_plus(neg_txt, imgs)
            else:
                negative = zero_out_conditioning(positive)
        else:
            positive = self._encode_t2i_text(prompt or "")
            if neg_txt:
                negative = self._encode_t2i_text(neg_txt)
            else:
                negative = zero_out_conditioning(positive)

        ch = get_vae_latent_channels(self.vae, default=16)
        ds = get_vae_downscale_factor(self.vae, enc_resolution=enc_resolution)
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
        elif self._last_has_ref:
            active_model, _, _ = self.get_style_ref_model_and_state()
        else:
            # Pure T2I (no reference images): automatically keep style/edit LoRA OFF!
            active_model = self.model

        active_model = self._apply_flux_shift(active_model, target_w=target_w, target_h=target_h)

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
