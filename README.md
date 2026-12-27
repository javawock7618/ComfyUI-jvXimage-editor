# ComfyUI-jvXimage-editor

> **English** | **[日本語 (README_JA.md)](./README_JA.md)**

**A Nearly Promptless, Model-Agnostic Visual Image Editor for ComfyUI.**

Built around a **decoupled Editor + Model Backend architecture**, **ComfyUI-jvXimage-editor** brings the exact same interactive studio workflow to **MiniMax-H3-Image**, **Qwen-Image-2.1**, **Qwen-Image-Edit-2511**, **FLUX 3 Image Klein**, **Ideogram 4.6 dev**, and **MOSS-Image (T2I / Edit LoRA)** — just swap a single `JVX_IMG_BACKEND` connector node!

> **Note:** This custom node suite was created with **Gemini**.

---

## Concept: "Nearly Promptless" Editing Across Multiple Models

Instead of wiring dozens of nodes and writing fragile long prompts for every model family:
- **Erase an object:** Draw a BBox, pick **Remove**, leave the prompt blank, and run.
- **Insert or swap a character/object:** Draw a BBox, drop a reference photo onto the box, and run.
- **Add typography:** Drag **+ Text**, pick any installed OS font, and choose **AI Blend** or **Direct Overlay**.
- **Switch models anytime:** Re-plug `jvX Backend: MiniMax-H3-Image`, `jvX Backend: Qwen-Image-2.1`, `jvX Backend: Qwen-Image-Edit-2511`, `jvX Backend: FLUX 3 Image Klein`, or `jvX Backend: Ideogram 4.6 dev` into the single `backend` input — the UI automatically detects the model and adapts steps, Draft defaults (`0.25` scale, `2–3` steps), CFG, resolution multiple (8/16/32), Megapixel presets (0.5–2MP vs. 4–16MP), and BBox guide mode.

---

## Supported Model Backends

```text
[jvX Backend: MiniMax-H3-Image]     (model, clip, vae, use_latent_noise_mask?)  ──┐
[jvX Backend: Qwen-Image-2.1]       (model, clip, vae, outpaint_lora?)          ──┤
[jvX Backend: Qwen-Image-Edit-2511] (model, clip, vae, multi_angle_lora?)       ──┼──▶ [ComfyUI-jvXimage-editor] ──▶ image
[jvX Backend: FLUX 3 Image Klein]   (model, clip, vae, guidance?, outpaint_lora?)─┤      (Canvas / BBox / Angle (Beta) / Color / Compare)
[jvX Backend: Ideogram 4.6 dev]     (model, clip, vae, mu/std/alpha, snapback?) ──┘
```

| Backend Node | ComfyUI Encoding Path | Recommended Defaults (Full / Draft) | Key Capabilities |
| :--- | :--- | :--- | :--- |
| **`jvX Backend: MiniMax-H3-Image`** | `MiniMaxH3ImageConditioning` + `ConditioningZeroOut` | `6 steps` / Draft `0.25x, 2 steps`, `CFG 1.0`, `32px` multiple, `4–16 MP`, `Coords Only` | Up to 16 ref images (`<image1>..`), 24ch 1/16 latent, native up to 8192px, isolated BBox crop-and-stitch, & optional `use_latent_noise_mask`. |
| **`jvX Backend: Qwen-Image-2.1`** | `TextEncodeQwenImage21` | `8 steps` / Draft `0.25x, 3 steps`, `CFG 1.0`, `8px` multiple, `0.5–2 MP`, `Annotated + Coords` | Up to 16 ref images (`<image1>..`), positive & negative conditioning, and Regional Conditioning (1-pass simultaneous BBox editing). |
| **`jvX Backend: Qwen-Image-Edit-2511`** | `TextEncodeQwenImageEditPlus` | `4 steps` / Draft `0.25x, 2 steps`, `CFG 1.0`, `16px` multiple, `0.5–2 MP`, `Coords Only` | Up to 3 ref images (`Picture 1..3`), Per-BBox Crop editing, **Native 360° Camera Angle via Multiple-Angles LoRA (`<sks>`)**. |
| **`jvX Backend: FLUX 3 Image Klein`** | `CLIPTextEncode` + `ReferenceLatent` + `ConditioningZeroOut` | `16 steps` / Draft `0.25x, 3 steps`, `CFG 1.0`, `16px` multiple, `0.5–2 MP`, `Coords Only` | Up to 10 ref latents (32ch 1/16 FLUX.2 VAE), native 0–1000 JSON BBox 1-pass editing (`image 1..N`), & `guidance`. |
| **`jvX Backend: Ideogram 4.6 dev`** | `CLIPTextEncode` + `ReferenceLatent` + `Ideogram4Scheduler` | `12 steps` / Draft `0.25x, 4 steps`, `CFG 1.0`, `32px` multiple, `1–8 MP`, `Coords Only` | Up to 5 ref images (`image 1..5`), **MagicPrompt LoRA (`Ideogram46MagicPrompt` CLIP-only auto-expansion)**, **360° native Camera Angle (H3-compatible)**, CFG-free 12-step flow (`mu=1.25, std=2.25, alpha=0.25`), & optional `Ideogram46Snapback`. |
| **`jvX Backend: MOSS-Image`** | `CLIPTextEncode` (T2I) / `TextEncodeMOSSImageEdit` (Edit) | `30 steps` / Draft `0.25x, 8 steps`, `CFG 3.0`, `16px` multiple, `0.5–2 MP`, `Coords Only` | **Auto-switching T2I + Edit LoRA**: runs clean base model on empty canvas (optional SLG) and automatically applies `moss_image_edit_lora*` on a cloned model with up to 4 ref images (`image 1..4`) when editing (3D Camera Angle disabled). |
| **Unconnected (`Canvas Only`)** | None | — | Runs as a standalone non-AI layer compositor, Camera RAW developer, OS font renderer, and mask generator. |

---

## Core Studio Features (Shared Across All Backends)

1. **Strict-Fit Nearly Promptless BBox Editing & Execution Modes:** `Add / Edit` (`1.00` default strength), `Remove` (`1.25`, zero-prompt Telea-precleared background fill), `Replace` (`1.25`), per-BBox `Strength` (`0.05–5.00`), exact top-to-bottom size & relative multi-box scale locking with inside-box labels, scale-calibrated proportional crop-and-stitch with single-pass Lanczos-4 ECC + Harmonic Optical Flow alignment and subject-protected 2-band blending, auto-detected single-subject & multi-panel turnaround sheet Virtual Try-On (preserving Front/Side/Back orientations with 1-pass outfit consistency), and switchable **`BBox Execution Mode`** (`Auto` / `Single-Pass (1 Sample)` / `Per-BBox Crop`).
2. **Zero Pixel-Shift Alignment Engine:**
   - **Localized BBox / Text Edits:** Sub-pixel translation ECC registration on the unmasked region + perimeter color matching + **100% bit-exact unmasked pixel preservation** (prevents cumulative VAE/edit degradation even across multi-pass edits).
   - **Full-Image Global Edits (No BBox):** 2-stage **Homography ECC + Diffeomorphic Smooth Optical Flow** (`det(J) >= 0.65`) on illumination-invariant Sobel edge maps with a single full-resolution bicubic remap.
3. **Unified Layer Stack, Camera RAW (18 Formats), Color Grading & OS Font Typography:** Dedicated BG layer with auto W×H matching, real-time RAW EV (`-3.0..+3.0 EV` via `rawpy`), non-destructive per-layer and output finishing color grading, 7 blend modes, 40-step Undo/Redo, paint layers, and searchable OS system fonts (`AI Blend` / `Direct Overlay`).
4. **Two-Stage Context-Padded T2I Layout Engine:** On an empty canvas with BBoxes, Stage 1 generates a clean background and Stage 2 renders overlapping subject clusters in scale-calibrated crops and stitches them seamlessly.
5. **Interactive 3D Camera Angle (Beta — `MiniMax-H3-Image` Recommended):**
   - **`MiniMax-H3-Image` (Recommended):** Unrestricted `-180°..+180°` horizontal orbit and `-60°..+90°` vertical pitch via direct 3D camera viewpoint prompting.
   - **`Qwen-Image-2.1` & `FLUX 3 Image Klein`:** Unrestricted vertical pitch (`-60°..+90°`) + horizontal `-45°..+45°` (2x angle scaling: `±45°` = `50%` frame width) via automatic **Configurable Gray-Margin Pan-Outpaint Relay** (slider `15%–50%`, default **`25%`** = `1 pass` up to `±22.5°`, `2 passes × 25%` at `±45°`; up to `50%` = `1 pass × 50%` at `±45°`, auto-detecting `ausboss/Qwen-Image-2.1-Outpaint-LoRA` and `ausboss/FLUX-3-Image-Klein-Outpaint-LoRA` when installed, with seamless `blur_extend` fallback), plus Multi-Shot batch output and automatic BBox → Angle 2-step chaining.
6. **Built-In Studio UX:** `⚡ Draft` / `▶ Run` with `ExecutionBlocker`, Before/After Compare slider with Executed Prompt & `➕ Apply as Layer`, right-sidebar docked live sampling preview (`Auto` / `Fast RGB` / `Off`), zero-gap `▸ I/O` collapse, and full **Nodes 2.0 (Frontend 1.61+) & 1.0** compatibility.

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

1. Add a Backend node from **`jvX / jvXimage-editor / Backends`** (e.g., `jvX Backend: Qwen-Image-2.1`, `jvX Backend: MiniMax-H3-Image`, or `jvX Backend: FLUX 3 Image Klein`) and connect its `model`, `clip`, and `vae`.
2. Add **`ComfyUI-jvXimage-editor`** from **`jvX / jvXimage-editor`** and connect the Backend node's `backend` output to the Editor's `backend` input.
   - The topbar badge updates automatically (e.g., `● Qwen 2.1`, `● MiniMax H3`, `● FLUX 3 Klein`) remembers your custom sampler settings per backend (loading recommended defaults for `steps`, `Draft scale/steps/CFG`, `CFG`, `multiple`, and `Guide Mode` on first switch, with `↺ Defaults` to reset), including through `Branch` / `Switch` / `Reroute` nodes.
3. Drop an image (or Camera RAW file) onto the canvas, draw a BBox / attach a reference / add Text, and click **⚡ Draft** or **▶ Run**.

---

## Architecture Overview

```text
ComfyUI-jvXimage-editor/
├── __init__.py               # ComfyUI entry point & WEB_DIRECTORY
├── nodes.py                  # jvX_Image_Editor Studio + 5 Backend connector nodes
├── core/
│   ├── utils.py              # Paths, RAW/PIL/Tensor helpers, snapping (up to 8192px), translation
│   ├── canvas.py             # Layer compositor, OS font scanning/rendering, masks, BBox overlays
│   ├── align.py              # Zero Pixel-Shift Engine (localized ECC + global Homography/Flow)
│   ├── angle.py              # 3D Camera Angle (Beta): H3 native 360° & Qwen/FLUX 15%..50% (default 25%) Gray-Margin Pan-Outpaint
│   ├── layout.py             # Short-command expansion, prompt assembly, crop-and-stitch engine
│   ├── sampler.py            # Live sampling preview callback & common_ksampler / VAE decode
│   └── routes.py             # Local HTTP API (/jvx_image_editor/*)
├── backends/
│   ├── base.py               # ImageEditorBackend base class, regional conditioning & BackendCapabilities
│   ├── minimax_h3.py         # MiniMax-H3-Image adapter (MiniMaxH3ImageConditioning + NoiseMask)
│   ├── qwen21.py             # Qwen-Image-2.1 adapter (TextEncodeQwenImage21)
│   ├── qwen_edit_2511.py     # Qwen-Image-Edit-2511 adapter (TextEncodeQwenImageEditPlus + 360° Multi-Angle LoRA)
│   ├── flux3_klein.py        # FLUX 3 Image Klein (5.6B) adapter (CLIPTextEncode + ReferenceLatent)
│   ├── ideogram_46.py        # Ideogram 4.6 dev (9.3B) adapter (Ideogram4Scheduler + ReferenceLatent + Snapback)
│   └── moss_image.py         # MOSS-Image (5B) unified T2I + auto Edit-LoRA adapter (TextEncodeMOSSImageEdit)
└── web/
    └── jvx_image_editor.js   # Model-aware Studio UI (Nodes 2.0 & 1.0 compliant)
```

### Extending with New Models
To support a new editing model, subclass `ImageEditorBackend` in `backends/`, define its `BackendCapabilities` and `encode()` method (plus optional `maybe_attach_noise_mask()`), and register a thin connector node in `nodes.py`. All canvas tools, alignment, 2-stage T2I, Compare, and Draft features work automatically.

---

## License

MIT License
