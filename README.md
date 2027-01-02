# ComfyUI-jvXimage-editor

> **English** | **[日本語 (README_JA.md)](./README_JA.md)**

**A Nearly Promptless, Model-Agnostic Visual Image Editor for ComfyUI.**

Built around a **decoupled Editor + Model Backend architecture**, **ComfyUI-jvXimage-editor** brings the exact same interactive studio workflow to **6 interchangeable Model Backends** — **MiniMax-H3-Image**, **Qwen-Image-2.1**, **Qwen-Image-Edit-2511**, **FLUX 3 Image Klein**, **Ideogram 4.6 dev**, and **MOSS-Image (T2I / Edit LoRA)** — just swap a single `JVX_IMG_BACKEND` connector node!

> **Note:** This custom node suite was created with **Gemini**.

---

## Concept: "Nearly Promptless" Editing Across 6 Model Backends

Instead of wiring dozens of nodes and writing fragile long prompts for every model family:
- **Erase an object:** Draw a BBox, pick **Remove**, leave the prompt blank (or specify only a target item to remove), and run.
- **Insert or swap a character/object:** Draw a BBox, drop a reference photo onto the box, and run.
- **Add typography:** Drag **+ Text**, pick any installed OS font, and choose **AI Blend** or **Direct Overlay**.
- **Switch models anytime:** Re-plug `jvX Backend: MiniMax-H3-Image`, `jvX Backend: Qwen-Image-2.1`, `jvX Backend: Qwen-Image-Edit-2511`, `jvX Backend: FLUX 3 Image Klein`, `jvX Backend: Ideogram 4.6 dev`, `jvX Backend: MOSS-Image`, or `jvX Backend: Krea 2` into the single `backend` input — the UI automatically detects the model and adapts steps, Draft defaults (`0.25` scale), CFG, resolution multiple (8/16/32), Megapixel presets (0.5–2MP vs. 1–16MP), and BBox guide mode.

---

## Supported Model Backends (6 Backends)

```text
[jvX Backend: MiniMax-H3-Image]     (model, clip, vae, use_latent_noise_mask?)  ──┐
[jvX Backend: Qwen-Image-2.1]       (model, clip, vae, outpaint_lora?)          ──┤
[jvX Backend: Qwen-Image-Edit-2511] (model, clip, vae, multi_angle_lora?)       ──┼──▶ [ComfyUI-jvXimage-editor] ──▶ image
[jvX Backend: FLUX 3 Image Klein]   (model, clip, vae, guidance?, outpaint_lora?)─┤      (Canvas / BBox / Angle (Beta) / Color / Compare)
[jvX Backend: Ideogram 4.6 dev]     (model, clip, vae, mu/std/alpha, snapback?) ──┤
[jvX Backend: MOSS-Image]           (model, clip, vae, edit_lora?, slg_t2i?)    ──┤
[jvX Backend: Krea 2]               (model, clip, vae, style_ref_lora?, shift?) ──┘
```

| Backend Node | ComfyUI Encoding Path | Recommended Defaults (Full / Draft) | Key Capabilities |
| :--- | :--- | :--- | :--- |
| **`jvX Backend: MiniMax-H3-Image`** | `MiniMaxH3ImageConditioning` + `ConditioningZeroOut` | `6 steps` / Draft `0.25x, 2 steps`, `CFG 1.0`, `32px` multiple, `4–16 MP`, `Coords Only` | Up to 16 ref images (`<image1>..`), 24ch 1/16 latent, native up to 8192px, isolated BBox crop-and-stitch, & optional `use_latent_noise_mask`. |
| **`jvX Backend: Qwen-Image-2.1`** | `TextEncodeQwenImage21` | `8 steps` / Draft `0.25x, 3 steps`, `CFG 1.0`, `8px` multiple, `0.5–2 MP`, `Annotated + Coords` | Up to 16 ref images (`<image1>..`), positive & negative conditioning, and Regional Conditioning (1-pass simultaneous BBox editing). |
| **`jvX Backend: Qwen-Image-Edit-2511`** | `TextEncodeQwenImageEditPlus` | `4 steps` / Draft `0.25x, 2 steps`, `CFG 1.0`, `16px` multiple, `0.5–2 MP`, `Coords Only` | Up to 3 ref images (`Picture 1..3`), Per-BBox Crop editing, **Native 360° Camera Angle via Multiple-Angles LoRA (`<sks>`)**. |
| **`jvX Backend: FLUX 3 Image Klein`** | `CLIPTextEncode` + `ReferenceLatent` + `ConditioningZeroOut` | `16 steps` / Draft `0.25x, 3 steps`, `CFG 1.0`, `16px` multiple, `0.5–2 MP`, `Coords Only` | Up to 10 ref latents (32ch 1/16 FLUX.2 VAE), native 0–1000 JSON BBox 1-pass editing (`image 1..N`), & `guidance`. |
| **`jvX Backend: Ideogram 4.6 dev`** | `CLIPTextEncode` + `ReferenceLatent` + `Ideogram4Scheduler` | `12 steps` / Draft `0.25x, 4 steps`, `CFG 1.0`, `32px` multiple, `1–8 MP`, `Coords Only` | Up to 5 ref images (`image 1..5`), **MagicPrompt LoRA (`Ideogram46MagicPrompt` CLIP-only auto-expansion; automatically bypassed during Face Detailer)**, **360° native Camera Angle (H3-compatible)**, CFG-free 12-step flow (`mu=1.25, std=2.25, alpha=0.25`), & optional `Ideogram46Snapback`. |
| **`jvX Backend: MOSS-Image`** | `CLIPTextEncode` (T2I) / `TextEncodeMOSSImageEdit` (Edit) | `25 steps` / Draft `0.25x, 8 steps`, `CFG 2.5`, `er_sde / simple`, `16px` multiple, `0.5–2 MP`, `Coords Only` | **Auto-switching T2I + Edit LoRA**: runs clean base model on empty canvas (optional SLG) and automatically applies `moss_image_edit_lora*` on a cloned model with up to 4 ref images (`image 1..4`) when editing (3D Camera Angle disabled). |
| **Unconnected (`Canvas Only`)** | None | — | Runs as a standalone non-AI layer compositor, Camera RAW developer, OS font renderer, and mask generator. |

---

## Core Studio Features (Shared Across All 6 Backends)

1. **Strict-Fit Nearly Promptless BBox Editing & Execution Modes:** `Add / Edit` (`1.00` default strength), `Remove` (`1.25`, zero-prompt VLM + OpenCV auto-target detection (`worn` vs. `standalone` automatic routing), full-body orientation-aware footwear removal, structure-tensor anisotropic Laplace pre-clear, and targeted `"Remove only the {target}..."` with MAE/P95/P99 fallback), `Replace` (`1.25`), per-BBox `Strength` (`0.05–5.00`), exact top-to-bottom size & relative multi-box scale locking with inside-box labels, scale-calibrated proportional crop-and-stitch with single-pass Lanczos-4 ECC + Harmonic Optical Flow alignment and subject-protected 2-band blending, auto-detected single-subject & multi-panel turnaround sheet Virtual Try-On (preserving Front/Side/Back orientations with 1-pass outfit consistency), and switchable **`BBox Execution Mode`** (`Auto` / `Single-Pass (1 Sample)` / `Per-BBox Crop`).
2. **Automatic Face Detailer (Model-Agnostic img2img Refinement):** Hybrid YOLO (`models/ultralytics/...`) / built-in OpenCV Haar small-face detection with configurable **`Steps`** (`0 = Auto`: **`6 steps`** on `MiniMax-H3-Image`, half of main steps elsewhere; `1–60` manual override), **`Denoise`** (`0.10–1.00`, default **`0.45`** via VAE-encoded img2img latent), `Max Face %` threshold, `Max Faces`, optional BBox Reference identity matching, sub-pixel ECC + elliptical feather stitching, crop-only local ambient lighting (no unrelated global prompt leakage), face-BBox Latent `noise_mask` during sampling + tight face-BBox & Editor-BBox clipping (100% bit-exact outside BBoxes), full user `Denoise` control on MiniMax-H3-Image with 5D VAE img2img + 1280px high-density 2.3x crop + strict head-angle lock, and automatic Ideogram MagicPrompt bypass for fast face refinement passes.
3. **Zero Pixel-Shift Alignment Engine:**
   - **Localized BBox / Text Edits:** Sub-pixel translation ECC registration on the unmasked region + perimeter color matching + **100% bit-exact unmasked pixel preservation** across both `Single-Pass` and `Per-BBox Crop` (`Auto` matches `Always Lock Outside BBox` on BBox-only edits with zero low-frequency halo spill, plus safe VAE-encoded `use_latent_noise_mask` and bypassed `prompt_in` detection).
   - **Full-Image Global Edits (No BBox):** 2-stage **Homography ECC + Diffeomorphic Smooth Optical Flow** (`det(J) >= 0.65`) on illumination-invariant Sobel edge maps with a single full-resolution bicubic remap.
4. **Unified Layer Stack, Camera RAW (18 Formats), Color Grading & OS Font Typography:** Dedicated BG layer with auto W×H matching, real-time RAW EV (`-3.0..+3.0 EV` via `rawpy`), non-destructive per-layer and output finishing color grading, 7 blend modes, 40-step Undo/Redo, paint layers with **AI Sketch-to-Image / Local Sketch Refinement** (`Sketch to Refine` / `Direct Paint`), and searchable OS system fonts (`AI Blend` / `Direct Overlay`).
5. **Two-Stage Context-Padded T2I Layout Engine:** On an empty canvas with BBoxes, Stage 1 generates a clean background and Stage 2 renders overlapping subject clusters in scale-calibrated crops and stitches them seamlessly.
6. **Interactive 3D Camera Angle (Beta — `MiniMax-H3-Image` / `Qwen-Image-Edit-2511` / `Ideogram 4.6 dev` Recommended):**
   - **`MiniMax-H3-Image` & `Ideogram 4.6 dev`:** Unrestricted `-180°..+180°` horizontal orbit and `-60°..+90°` vertical pitch via concise direct camera rotation prompts (with automatic **VL Keypoint Hint** 3-step VLM reasoning (scene-type classification [`object` / `street` / `building` / `crowd`] → dominant anchor detection → 3D target-angle appearance & layout inference → concise short prompt + outdoor vanishing-point release) via the connected VLM CLIP or optional `vl_clip` input on Editor / MiniMax-H3 Backend (required for text-only `MiniMaxH3TEModel_`; supports Qwen2.5-VL / Qwen3-VL / Qwen3.5-VL, cached per image & angle, toggleable in the Angle tab), automatic Ideogram Snapback bypass, dynamic MagicPrompt seed, and conflicting Global Prompt camera-clause stripping).
   - **`Qwen-Image-Edit-2511`:** Native 360° orbit via `Qwen-Image-Edit-2511-Multiple-Angles-LoRA` (`<sks>`).
   - **`Qwen-Image-2.1` & `FLUX 3 Image Klein`:** Unrestricted vertical pitch (`-60°..+90°`) + horizontal `-45°..+45°` (2x angle scaling: `±45°` = `50%` frame width) via automatic **Configurable Gray-Margin Pan-Outpaint Relay** (`15%–50%`, default **`25%`**), plus Multi-Shot batch output and automatic BBox → Angle 2-step chaining.
7. **4-Column Character Sheet Generator (`🧍 4-Col Sheet` — 4-Shot Stitch & 1-Pass):** One-click preset in the Prompts tab (plus `8:3` / `2:1` / `16:9` quick sizes) for `[1: Face Close-up | 2: Front Full | 3: Side Full | 4: Back Full]` sheets. Defaults to **4-Shot Stitch (`4shot`)**: generates 4 individual high-res portrait panels (`Front` → `Face` → `Side` → `Back`, with `Front` establishing shoes/lower body and feeding `Side`/`Back` alongside the original reference, optional Face Detailer on `Front`, automatic `Ideogram46Snapback` bypass, stabilized Ideogram 4.6 (`image1`/`image2` autogrow fix, `max_length=8192`, `ReferenceMultiLatent` + 32px ref snap, `temp=0.25` + JSON validation/retry/Direct-JSON fallback, ~1.04 MP `832×1248` panels), MiniMax-H3-Image (~2 MP panels, unshrunk native-AR reference, `<imageN>/<Subject>` (`fully preserved`) prompting, capped Face Detailer `denoise<=0.22`), and Qwen 2511 Multi-Angle LoRA), equalizes outer studio background seams, aligns head-top & floor baselines across full-body views, and exposes `Sheet` / `Face` / `Front` / `Side` / `Back` tabs in Compare. Also includes **1-Pass Prompt (`1pass`)** with Ideogram Direct JSON (greyed out / disabled on `MOSS-Image`).
8. **Built-In Studio UX:** `⚡ Draft` / `▶ Run` with `ExecutionBlocker`, Before/After Compare slider with Executed Prompt & `➕ Apply as Layer`, right-sidebar docked live sampling preview (`Auto` / `Fast RGB` / `Off`), zero-gap `▸ I/O` collapse, and full **Nodes 2.0 (Frontend 1.61+) & 1.0** compatibility.

---

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/<your-account>/ComfyUI-jvXimage-editor.git
cd ComfyUI-jvXimage-editor
pip install -r requirements.txt
pip install rawpy  # optional: enables Camera RAW support
```
Restart ComfyUI and hard-reload your browser (`Ctrl + F5`).

> **Note:** `ComfyUI-jvXimage-editor` uses its own isolated API routes (`/jvx_image_editor/*`), CSS classes (`.jvx-ie-*`), and storage folders (`input/jvx_image_editor/`, `temp/jvx_image_editor/`), so it can coexist safely alongside `ComfyUI-QI-jvX-Image-Editor`.

---

## Replacing Existing Text with a Text Layer

To erase existing text (on signs, whiteboards, packaging, etc.) and replace it with a new Text Layer, follow these steps (in **`AI Blend`** mode, overlapping edits automatically run in two stages: **Stage 1 erases only the original text**, and **Stage 2 blends the Text Layer** onto the cleaned surface):

1. **Add & order the Text Layer:** Click **`+ Text`** to place and style your text (font, color, angle, position), and place the **Text layer above** the BBox in the layer stack.
2. **Configure a BBox to erase the original text:** Click **`+ BBox`** over the existing text, place the **BBox below** the Text layer in the layer stack, and set the BBox action/prompt for text removal (such as **`Remove`** with **`delete text`** or blank, adapted as needed for the active model/BBox mode).
3. **Run:** Click **⚡ Draft** or **▶ Run** to erase the old text and composite the new Text Layer in order (set `Render Mode` to **`Direct Overlay`** if you want exact unblended font glyphs).

## Quick Start

1. Add one of the 7 Backend nodes from **`jvX / jvXimage-editor / Backends`** (e.g., `jvX Backend: MiniMax-H3-Image`, `jvX Backend: Qwen-Image-2.1`, `jvX Backend: Qwen-Image-Edit-2511`, `jvX Backend: FLUX 3 Image Klein`, `jvX Backend: Ideogram 4.6 dev`, `jvX Backend: MOSS-Image`, or `jvX Backend: Krea 2`) and connect its `model`, `clip`, and `vae`.
2. Add **`ComfyUI-jvXimage-editor`** from **`jvX / jvXimage-editor`** and connect the Backend node's `backend` output to the Editor's `backend` input.
   - The topbar badge updates automatically (e.g., `● Qwen 2.1`, `● MiniMax H3`, `● FLUX 3 Klein`, `● Ideogram 4.6`, `● MOSS-Image`, `● Krea 2`) and remembers your custom sampler settings per backend (loading recommended defaults for `steps`, `Draft scale/steps/CFG`, `CFG`, `multiple`, and `Guide Mode` on first switch, with `↺ Defaults` to reset), including through `Branch` / `Switch` / `Reroute` nodes.
3. Drop an image (or Camera RAW file) onto the canvas, draw a BBox / attach a reference / add Text, and click **⚡ Draft** or **▶ Run**.

---

## Architecture Overview

```text
ComfyUI-jvXimage-editor/
├── __init__.py               # ComfyUI entry point & WEB_DIRECTORY
├── nodes.py                  # jvX_Image_Editor Studio + 7 Backend connector nodes
├── core/
│   ├── utils.py              # Paths, RAW/PIL/Tensor helpers, snapping (up to 8192px), translation
│   ├── canvas.py             # Layer compositor, OS font scanning/rendering, masks, BBox overlays
│   ├── color.py              # Per-layer & output finishing color grading
│   ├── align.py              # Zero Pixel-Shift Engine (localized ECC + global Homography/Flow)
│   ├── angle.py              # 3D Camera Angle (Beta): H3/Ideogram/Qwen2511 360° & Qwen2.1/FLUX3 Pan-Outpaint
│   ├── layout.py             # Short-command expansion, anisotropic Laplace pre-clear, crop-and-stitch engine
│   ├── face_detailer.py      # Hybrid YOLO/Haar Automatic Face Detailer (VAE img2img denoise + ECC stitch)
│   ├── sampler.py            # Live sampling preview callback & common_ksampler / VAE decode
│   └── routes.py             # Local HTTP API (/jvx_image_editor/*)
├── backends/
│   ├── base.py               # ImageEditorBackend base class, regional conditioning & BackendCapabilities
│   ├── minimax_h3.py         # MiniMax-H3-Image adapter (MiniMaxH3ImageConditioning + NoiseMask)
│   ├── qwen21.py             # Qwen-Image-2.1 adapter (TextEncodeQwenImage21)
│   ├── qwen_edit_2511.py     # Qwen-Image-Edit-2511 adapter (TextEncodeQwenImageEditPlus + 360° Multi-Angle LoRA)
│   ├── flux3_klein.py        # FLUX 3 Image Klein (5.6B) adapter (CLIPTextEncode + ReferenceLatent)
│   ├── ideogram_46.py        # Ideogram 4.6 dev (9.3B) adapter (Ideogram4Scheduler + ReferenceLatent + Snapback)
│   ├── moss_image.py         # MOSS-Image (5B) unified T2I + auto Edit-LoRA adapter (TextEncodeMOSSImageEdit, 25st / CFG 2.5 / er_sde+simple)
│   └── krea2.py              # Krea 2 (Turbo / RAW) T2I + TextEncodeQwenImageEditPlus ref adapter (auto style/edit LoRA on ref, auto-OFF on T2I)
└── web/
    └── jvx_image_editor.js   # Model-aware Studio UI (Nodes 2.0 & 1.0 compliant)
```

### Extending with New Models
To support a new editing model, subclass `ImageEditorBackend` in `backends/`, define its `BackendCapabilities` and `encode()` method (plus optional `maybe_attach_noise_mask()`), and register a thin connector node in `nodes.py`. All canvas tools, alignment, Face Detailer, 2-stage T2I, Compare, and Draft features work automatically.

---

## License

MIT License
