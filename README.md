# ComfyUI-jvXimage-editor

> **English** | **[日本語 (README_JA.md)](./README_JA.md)**

**A Nearly Promptless, Model-Agnostic Visual Studio Image Editor for ComfyUI (`v0.1.0`).**

Built on a **decoupled Studio Core + Modular Backend (`JVX_IMG_BACKEND`) architecture**, **ComfyUI-jvXimage-editor** brings the exact same interactive canvas, BBox layout engine, scene harmonization, automatic face detailing, 3D camera angle inference, Camera RAW development, and OS font typography workflow to **MiniMax-H3-Image**, **Qwen-Image-2.1**, **FLUX 3 Image Klein**, and **Ideogram 4.6 dev** — simply swap a single backend connector node.

> **Note:** This custom node suite was created with **Gemini**.

---

## Table of Contents

1. [System Architecture & Execution Pipeline](#1-system-architecture--execution-pipeline)
2. [Supported Model Backends (Technical Matrix)](#2-supported-model-backends-technical-matrix)
3. [Strict-Fit BBox Layout & Crop-and-Stitch Engine](#3-strict-fit-bbox-layout--crop-and-stitch-engine)
4. [Post-BBox Scene Harmonization Engine](#4-post-bbox-scene-harmonization-engine)
5. [Zero Pixel-Shift Alignment Engine](#5-zero-pixel-shift-alignment-engine)
6. [Automatic Face Detailer & 4-Layer Non-Human Guard](#6-automatic-face-detailer--4-layer-non-human-guard)
7. [2-Step VL 3D Camera Angle (Beta)](#7-2-step-vl-3d-camera-angle-beta)
8. [OS Font Typography & Standalone Text Edit](#8-os-font-typography--standalone-text-edit)
9. [Non-Destructive Color Grading & Camera RAW (18 Formats)](#9-non-destructive-color-grading--camera-raw-18-formats)
10. [Frontend Studio UI & Nodes 2.0 (Frontend 1.61+) Engineering](#10-frontend-studio-ui--nodes-20-frontend-161-engineering)
11. [Node Reference, HTTP API & State Schema](#11-node-reference-http-api--state-schema)
12. [Installation, Quick Start & Extending Backends](#12-installation-quick-start--extending-backends)

---

## 1. System Architecture & Execution Pipeline

### Modular Backend Separation (`JVX_IMG_BACKEND`)

All model-specific encoding, latent sizing, reference tagging, CFG enforcement, and custom scheduling live inside thin `ImageEditorBackend` subclasses under `backends/`. The main `jvX_Image_Editor` node and every `core/*` imaging engine operate strictly through the `ImageEditorBackend` interface and its `BackendCapabilities` dataclass.

```text
[jvX Backend: MiniMax-H3-Image]   (model, clip, vae, vl_clip?, use_latent_noise_mask?) ──┐
[jvX Backend: Qwen-Image-2.1]     (model, clip, vae)                                   ──┤
[jvX Backend: FLUX 3 Image Klein] (model, clip, vae, guidance?)                        ──┼──▶ [ComfyUI-jvXimage-editor]
[jvX Backend: Ideogram 4.6 dev]   (model, clip, vae, magic_prompt_lora?, mu/std/alpha) ──┘      │
                                                                                                ├── image (IMAGE)
                                                                                                ├── composite_image (IMAGE)
                                                                                                ├── mask (MASK)
                                                                                                ├── width (INT)
                                                                                                └── height (INT)
```

### End-to-End Execution Pipeline (`jvX_Image_Editor.execute`)

```text
editor_state JSON + Optional prompt_in + Optional JVX_IMG_BACKEND
  │
  ├─► 0. Pre-Analysis & Canvas Flattening (core/canvas.py)
  │       • Detect overlapping AI-Blend Text / Standalone Text "Edit" mode
  │         └─ Auto-synthesize `_auto_text_erase` Remove BBox + defer text to Stage 2
  │       • Composite BG (RAW/Image + Color Grade) + Image/Paint/Text layers
  │       • Resolve BBox Ref images (auto-isolate Turnaround front/rear panels)
  │       • Auto-detect Promptless Virtual Try-On (canvas face × non-face garment Ref)
  │       • If backend is None ──► Standalone Canvas Mode (output composite & mask)
  │
  ├─► 1. Primary Diffusion Stage
  │       ├─ (A) 2-Stage T2I Layout (Empty canvas + >=2 Ref BBoxes):
  │       │       Stage 1 clean background ──► Stage 2 per-cluster Crop-and-Stitch
  │       ├─ (B) Isolated Per-BBox Crop-and-Stitch (H3 / Ideogram / FLUX3+Ref / Global+BBox):
  │       │       Optional Global Edit pass ──► Ordered per-BBox crops (Remove → Replace → Add/Edit)
  │       │       with Isotropic Padding + Single-Pass Lanczos-4 ECC/Flow + 2-Band Stitch
  │       └─ (C) Single-Pass Full-Frame / Regional Conditioning / Single Main Try-On:
  │               Optional ConditioningSetMask + Zero Pixel-Shift Alignment
  │
  ├─► 2. Post-BBox Scene Harmonization (core/harmonize.py)
  │       • Stage A (Draft & Full, ~15ms): Black-point/cast match + Silhouette Light-Wrap + Contact AO
  │       • Stage B (Full Run): Full-frame AI Harmonize + ECC + Joint Edge-Guided Relighting + Shadow Apron
  │
  ├─► 3. Stage 2 Deferred AI-Blend Text Pass (nodes.py)
  │       • Composites deferred Text layers onto the erased/harmonized surface and blends via crop pass
  │
  ├─► 4. Branch: Standard Output vs. 3D Camera Angle (Beta)
  │       ├─ Standard: Face Detailer (with 4-layer non-human guard) ──► Direct Overlay Text ──► Output Color Grade
  │       └─ 3D Angle: 2-Step VL Scene Extract + Text-Only 3D Inference (per shot / Multi-Shot batch)
  │                    ──► Face Detailer ──► Direct Overlay Text ──► Output Color Grade
  │
  └─► 5. UI Compare Payload & Draft ExecutionBlocker
          • Saves Before/After temp PNGs, executed prompt log, and blocks downstream on Draft if enabled
```

---

## 2. Supported Model Backends (Technical Matrix)

When a backend is connected to `ComfyUI-jvXimage-editor`, the studio UI reads the connected node type via `detectConnectedBackendProfile()` and automatically configures recommended steps, Draft scale/steps, CFG, dimension snapping multiple, Megapixel presets, and BBox guide mode.

| Backend Node | ComfyUI Encoding Path | Latent & Snap Spec | Ref Tag & Limit | Defaults (Full / Draft) | Specialized Backend Features |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`jvX Backend: MiniMax-H3-Image`** | `MiniMaxH3ImageConditioning` + `ConditioningZeroOut` | 24ch, 1/16 VAE, **32px** multiple, up to **8192px**, `min_crop_long=1024`, `min_draft_side=256` | `<image1>..` (**16** refs) | `6 st` / Draft `0.25x, 2 st`, `CFG 1.0` (forced), `4–16 MP`, `Coords Only` | Per-BBox Crop default, optional `vl_clip` (Qwen3-VL) for 2-Step VL 3D Angle, optional `use_latent_noise_mask`. |
| **`jvX Backend: Qwen-Image-2.1`** | `TextEncodeQwenImage21` | 16ch, 1/8 VAE, **8px** multiple (≥16px in Draft), up to **4096px** | `<image1>..` (**16** refs) | `8 st` / Draft `0.25x, 3 st`, `CFG 1.0`, `0.5–2 MP`, `Annotated + Coords` | Full Negative Prompt & `ConditioningSetMask` Regional Conditioning (1-pass multi-BBox), auto 2-stage for Global+BBox. |
| **`jvX Backend: FLUX 3 Image Klein`** | `CLIPTextEncode` + `ReferenceLatent` + `ConditioningZeroOut` | 32ch, 1/16 FLUX.2 VAE, **16px** multiple, up to **4096px**, `min_crop_long=1024` | `image 1..` (**10** refs) | `16 st` / Draft `0.25x, 3 st`, `CFG 1.0` (forced), `0.5–2 MP`, `Coords Only` | Native 0–1000 `[ymin,xmin,ymax,xmax]` JSON layout via `Flux3LayoutPrompt` (text-only BBoxes), auto Per-BBox Crop for Ref/Remove/Replace, optional `FluxGuidance`. |
| **`jvX Backend: Ideogram 4.6 dev`** | `CLIPTextEncode` + `ReferenceMultiLatent` (`ReferenceLatent` fallback) + `Ideogram4Scheduler` | 128ch FLUX.2 VAE, **32px** multiple, up to **4096px**, `min_crop_long=1024`, `min_draft_side=256` | `image 1..` (**5** refs) | `12 st` / Draft `0.25x, 4 st`, `CFG 1.0` (forced), `1–8 MP`, `Coords Only` | CLIP-only `Ideogram46MagicPrompt` LoRA auto-detection (`max_length=8192`), custom flow schedule (`mu=1.25, std=2.25, alpha=0.25`), optional `Ideogram46Snapback` (auto-bypassed on Angle/Harmonize). |
| **Unconnected (`Canvas Only`)** | None | User-defined `multiple` (1–256px), up to **8192px** | — | 0 steps | Pure non-AI layer compositor, Camera RAW developer, OS font renderer, color grader, and mask generator. |

---

## 3. Strict-Fit BBox Layout & Crop-and-Stitch Engine

Implemented in `core/layout.py`, this engine solves the classic multi-subject diffusion failure modes: cross-talk between reference images, bounding-box scale drift, aspect-ratio stretching, double-resampling blur, and rectangular paste seams.

### 3.1 Automatic Execution Mode Routing (`bboxExecMode`)
* **`Auto` (default):**
  * **MiniMax-H3 / Ideogram 4.6:** Always uses isolated **Per-BBox Crop-and-Stitch**.
  * **FLUX 3 Image Klein:** Uses **Per-BBox Crop** whenever any visible BBox carries a Ref image or `Remove`/`Replace` action (eliminating multi-`ReferenceLatent` identity hijacking), and **1-Pass Native JSON BBox** (`Flux3LayoutPrompt`) for pure text-only additions.
  * **Qwen-Image-2.1:** Uses **1-Pass Regional Conditioning** (`ConditioningSetMask`), automatically switching to **2-Stage (Global Edit → Per-BBox Crop)** when both a Global Prompt and BBoxes are present.
  * **Single Main-Subject Virtual Try-On:** Automatically switches to a clean **1-Pass Full-Frame Edit** across all backends (no box outlines, no crop seams).
* **Deterministic Pass Ordering:** In Per-BBox Crop mode, boxes execute in strict dependency order: `Remove` (largest first) → `Replace` (largest first) → `Add / Edit` (Unified Layer Stack back-to-front order so background items render before foreground subjects).

### 3.2 Proportional Crop & Zero-Distortion Isotropic Padding
* **`compute_cluster_crop_rect()`:**
  * For `Add / Replace`: tight proportional padding (~8% headroom, ~18% ground/shadow room, ~28% horizontal context) so the BBox occupies ~82% of crop height, naturally locking subject scale to the drawn frame.
  * For `Remove`: generous background context (~95% horizontal, ~55% vertical, minimum 24%×28% of canvas) so the model has ample wall/floor/sky texture to reconstruct the erased region.
* **`prepare_isotropic_crop_pil()` / `unpad_isotropic_crop_to_u8()`:** Resizes crops isotropically into the backend's 16px/32px-snapped `work_w × work_h` canvas and fills any remainder with `cv2.BORDER_REFLECT_101`, then slices out the exact unpadded sub-window after decoding. This guarantees **zero anisotropic aspect-ratio stretch**.

### 3.3 Single-Pass Lanczos-4 ECC + Dirichlet Harmonic Optical Flow Stitcher
Implemented in `stitch_cluster_crop_onto_canvas()`:
1. **Sub-Pixel ECC Registration (`_estimate_crop_ecc_matrix`):** Estimates Translation + zero-shear/zero-rotation Clamped-Scale (`0.982–1.018`) affine warp strictly on the unmasked outer context.
2. **Dirichlet Boundary Harmonic Optical Flow (`_estimate_nonrigid_boundary_flow_field`):** Estimates residual non-rigid VAE drift outside the BBox via `DISOpticalFlow` (Farneback fallback), anchored strictly to strong Sobel edges (`|gx|` for horizontal flow, `|gy|` for vertical flow), and solves a smooth harmonic interpolation across the BBox interior.
3. **Single-Pass Composed Remap:** Composes the ECC matrix and Harmonic Flow field into a **single `cv2.remap(..., INTER_LANCZOS4)` pass** directly from the raw decoded crop (0 passes if already aligned), completely eliminating double-resampling softness on hair, fur, and fine textures.
4. **Spatially-Varying Boundary Tone Matching:** Computes a dual-scale Gaussian illumination bias field on the unchanged outer ring (`bg_ring`, excluding protruding subjects via shift-invariant foreground diff + Sobel gradient diff) to cancel subtle crop-to-canvas exposure/tint drift.
5. **Subject-Protected 2-Band Multi-Band Blending (Burt & Adelson):**
   * Splits `orig_crop` and `gen_crop` into low-frequency (`orig_lo`, `gen_lo`) and high-frequency (`orig_hi`, `gen_hi`) bands.
   * Blends low-frequency tone over a wide box-proportional Gaussian alpha (`alpha_lo`) for invisible background transitions, while locking `alpha_lo = 1.0` on detected foreground subject pixels (`_compute_shift_invariant_fg_diff`) so background colors never bleed into subject silhouettes.
   * Includes an additive connected-component protrusion guard + interior empty-corner protection + out-of-bounds remap guard.

### 3.4 Remove Pre-Clear & Fail-Safe Retry
* Blank-prompt `Remove` crops are pre-cleared via `preclear_remove_crop_rgb()` using border-padded `cv2.INPAINT_TELEA` + Gaussian seam smoothing so diffusion models cannot copy the original object back from `<image1>`.
* Targeted `Remove` (with a prompt) checks the resulting core MAE; if the model ignored removal (`MAE < 5.5`), it automatically retries once with Telea pre-clearing.

### 3.5 Turnaround Sheet Isolation & Promptless Virtual Try-On
* **Character Turnaround Auto-Isolation (`extract_turnaround_rear_panel_pil` / `extract_turnaround_front_panel_pil`):** On multi-panel studio turnaround sheets (e.g. `[Bust | Front | Side | Back]`), row-wise backdrop profiling + waist-band column projection + head-crown hair-vs-skin scoring isolates only the Rear panel when a back-view prompt (`後ろ姿`, `back view`, etc.) is requested, or the Front full-body panel for FLUX 3.
* **Promptless Virtual Try-On Auto-Detection:** When `action == "replace"` has an attached Ref image on an Edit canvas, the engine runs face detection on both the canvas BBox zone (including the head region directly above a torso box) and the Ref image. If a person is present in the canvas while the Ref has no face (standalone garment/flat-lay), `_tryon = True` is set automatically and a dedicated neck-to-toe Try-On prompt is generated.

---

## 4. Post-BBox Scene Harmonization Engine

Implemented in `core/harmonize.py` (`run_bbox_harmonize_pass`), this two-stage engine integrates newly placed BBox subjects into the base environment while keeping unedited background pixels and signage 100% sharp.

* **Subject & Shadow Apron Masking (`_build_placed_subject_and_apron_masks`):** Uses shift-invariant RGB foreground diff + morphological hole filling to locate the exact placed subject pixels (`subj_mask`), silhouette rim (`rim_mask`), and an elliptical ground-shadow apron (`apron_mask`) anchored beneath the subject's actual base `act_y2`.
* **Stage A — Analytical Optical Integration (~15ms, Draft & Full):**
  1. Per-object local black-level (12th-percentile dark floor) and ambient chromaticity cast matching against an outer background ring (`9px–45px`).
  2. Optical background **Light-Wrap** onto the silhouette rim weighted by background luminance.
  3. Subtle grounded contact **Ambient Occlusion (AO)** directly under ground-resting bases (automatically skipped when the surface below is open blue sky).
* **Stage B — Full-Frame AI Scene Harmonize (Full Run only):**
  1. Runs a fast `0.50×–0.65×` step full-frame relighting pass (`allow_snapback=False` on Ideogram 4.6) followed by background ECC registration.
  2. Extracts the illumination delta `harm_rgb - opt_rgb` gated by structural agreement (`struct_agree`) and filters it through a 17-tap **Joint Edge-Guided Bilateral Smoother** (`_joint_edge_guided_smooth`) so directional light and bounce color transfer smoothly across 3D surfaces without blurring high-resolution crop textures or bleeding across sharp internal edges.
  3. Transfers grounded cast shadows and subtle color reflections inside `apron_mask` while exponentially suppressing bright spikes (`exp(-(max(0, d_lum - 4)/13)^2)`) so stray objects never appear on the ground.

| Harmonize Mode | `tone_str` | `wrap_str` | `ao_str` | `relight_str` | `shadow_str` | Max Delta (`max_d`) | AI Step Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`subtle`** | 0.16 | 0.18 | 0.10 | 0.48 | 0.68 | ±28.0 | 0.50× |
| **`auto` (default)** | 0.24 | 0.24 | 0.14 | 0.66 | 0.84 | ±38.0 | 0.50× |
| **`strong`** | 0.30 | 0.30 | 0.18 | 0.82 | 0.94 | ±54.0 | 0.65× |
| **`off`** | — | — | — | — | — | — | Skipped |

---

## 5. Zero Pixel-Shift Alignment Engine

Implemented in `core/align.py`, controlled via **Pixel-Shift Lock** (`auto` / `always` / `off`):

1. **Localized BBox / Text Edits (`align_and_preserve_unmasked_edit`):**
   * Estimates sub-pixel Affine (singular values clamped to `[0.94, 1.06]`) → Translation fallback ECC strictly on the unmasked background.
   * Matches perimeter exposure/tint bias along an outer ring and composites with adaptive feathering, guaranteeing **100% bit-exact preservation of unmasked pixels** even across repeated iterative edits.
2. **Full-Image Global Edits (`align_global_edit_pixel_shift`):**
   * Extracts normalized Sobel edge maps (invariant to day→night, weather, and color grading changes).
   * **Stage 1:** Homography ECC (Translation-only in Draft/low-res) to remove global camera/VAE shift.
   * **Stage 2:** Smooth macro optical flow (`Farneback` + large Gaussian regularization) with strict **diffeomorphic Jacobian determinant guard** ($\det(J) = (1 + u_x)(1 + v_y) - u_y v_x \ge 0.65$, auto-damped if violated) to eliminate localized elastic warping without folding artifacts.
   * Applies both stages in a single full-resolution bicubic `cv2.remap()` only when edge correlation strictly improves.

---

## 6. Automatic Face Detailer & 4-Layer Non-Human Guard

Implemented in `core/face_detailer.py` (`run_face_detailer`), this model-agnostic post-processing pass automatically restores small or distant human faces on Full runs (automatically skipped on Draft runs or when no qualifying small faces are detected).

### Hybrid Detector & Enhancement Pipeline
* **Detector Priority:** Automatically searches `models/ultralytics/bbox/`, `segm/`, `bbox/`, and `facedetection/` for Ultralytics YOLO face models (`yolov8*/yolo11*face*.pt`, ranked `m > s > l > n`), falling back seamlessly to built-in **OpenCV Haar Cascades** (`frontalface_alt2` + CLAHE → `frontalface_default` → `profileface` + horizontal flip) with NMS (`IoU >= 0.35`).
* **Trigger & Crop:** Processes up to `maxFaces` (default `4`) faces whose `max(fw, fh) / min(img_w, img_h) <= maxFacePct%` (default `18%`), extracting a ~2.8× context-padded square crop (`work_size = 768–1024px`) at `0.5×` base steps. If the face lies inside a BBox with an attached human Ref image (`useBBoxRef=True`), the original high-res Ref image is passed to preserve facial identity.
* **Seamless Elliptical Stitching:** Sub-pixel ECC registration on the outer hair/neck ring + local skin/ambient ring tone matching (±12) + smooth cosine-feathered elliptical mask (`1.0` inside `0.72×`, cosine falloff to `0.0` at `1.28×`).

### 4-Layer Animal / Non-Human False-Positive Guard
Human face detectors occasionally trigger on animals (red pandas, dogs, cats, raccoons, marmots) or plushies. To prevent animals from being overwritten with human faces, every detected candidate passes 4 independent gates:
1. **Elevated Confidence Threshold:** Default YOLO confidence raised to `0.50` (and stricter OpenCV `minNeighbors=6..7`).
2. **Gate A (BBox Prompt & Ref Filename Guard):** Rejects detections inside BBoxes whose prompt or `refName` matches animal/creature/plushie keywords (EN/JA) without human subject keywords (bypassed for `_tryon` garment boxes).
3. **Gate B (High-Res Ref Reverse Verification):** For non-Try-On BBoxes with an attached Ref image, runs face detection (`conf >= 0.58`) + visual non-human check on the original high-res Ref image itself; if no confident human face exists in the Ref, the BBox is treated as an animal/object and skipped.
4. **Gate C (Visual Animal-Face Heuristic — works even without BBoxes):** Evaluates YCrCb human skin-tone fraction inside the inner face ellipse, high-contrast compact dark animal nose buttons against bright muzzle cheeks, and surrounding rust-orange/white/pitch-black fur ring signatures.

---

## 7. 2-Step VL 3D Camera Angle (Beta)

Implemented in `core/angle.py`, **3D Camera Angle (Beta)** provides full **360°** horizontal orbit (`Azimuth -180°..+180°`), vertical pitch (`Elevation -60°..+90°`), and camera zoom (`Distance 0.35..2.50`) across all 4 backends, complete with an interactive 3D card viewport in the Studio UI, Multi-Shot batch output, and automatic BBox Pre-Edit → Angle 2-step chaining.

### 2-Step Vision-Language 3D Reasoning Pipeline
Directly asking an image-edit model to rotate a room or street by 90°–180° often causes 2D mirror-flipping or frozen background layouts. To solve this, the engine separates **visual fact extraction** from **3D spatial reasoning**:

```text
Source Image
  │
  ├─► Step 1 (VL Scene Extract — Clean Qwen3-VL, MagicPrompt LoRA OFF)
  │     Extracts a strict 10-line inventory: SCENE_TYPE (indoor/outdoor), SCENE,
  │     LEFT_ITEMS, CENTER_ITEMS, RIGHT_ITEMS, BACK_WALL, LEFT_WALL, RIGHT_WALL, FLOOR, STYLE.
  │     (Cached in RAM + persistent disk JSON: input/jvx_image_editor/_vl_angle_cache_v1.json)
  │
  ├─► Step 1.5 (Deterministic Rigid-Body 3D Projection Guide in Python)
  │     Computes exact geometric rules for the target (Az, El, Dist):
  │     • Outdoor ±90°: full-width straight-on architectural elevation, horizontal foreground road
  │     • Indoor  ±90°: strict depth ordering along receding wall, wall-attachment preservation,
  │       far straight-on side wall, and exclusion of behind-camera items from VISIBLE_OBJECTS
  │     • ±180°: full reverse counter-shot with left/right swap
  │
  ├─► Step 2 (Text-Only Qwen3-VL 3D Viewpoint Inference — image_tensor=None)
  │     Reasons strictly from Step 1 inventory + Step 1.5 geometry with ZERO front-image visual bias,
  │     emitting HLI, VIEW_DESC, and filtered VISIBLE_OBJECTS (also cached in RAM + disk).
  │
  └─► Step 3 (Backend-Native Prompt Formatting)
        • Ideogram 4.6 dev: Official `instruction_caption` JSON (`perspective_shift` + filtered `object_reference:object_same` / `style_reference`)
        • MiniMax-H3 / Qwen 2.1 / FLUX 3: Model-tailored 3D re-photograph / architectural elevation prompt
        (Tip: Connect a Qwen3-VL CLIP to `jvX Backend: MiniMax-H3-Image`'s optional `vl_clip` input to enable 2-Step VL on H3; otherwise H3 uses its native direct 360° prompt.)
```

* **Coordinate Convention:** Positive Azimuth (`R +45° / +90°`) turns the camera right (camera physically orbits to the **left** looking across toward the **right** side of `image 1`); Negative Azimuth (`L -45° / -90°`) turns the camera left (camera orbits to the **right** looking toward the **left** side).
* **Resolution-Invariant Cache Key:** Uses active layer state signatures or a 16×16 quantized BOX-averaged perceptual digest so switching between Draft/Full or 8/16/32px canvas snapping reuses cached VL inferences instantaneously.

---

## 8. OS Font Typography & Standalone Text Edit

Implemented in `core/canvas.py` and `nodes.py`:

* **SFNT `name` Table Binary Parser (`_read_sfnt_face_names` / `_extract_font_faces_info`):** Scans system font directories (Windows / macOS / Linux) for `.ttf`, `.otf`, and multi-face `.ttc` collections, decoding UTF-16-BE / CP932 / MacRoman `name` records (IDs 1, 2, 4, 16, 17) to expose **bilingual localized + English font names** (e.g., `游ゴシック (Bold) / Yu Gothic (Bold)`) while filtering out `@` vertical pseudo-faces. Fonts are served to the browser via `/jvx_image_editor/font_file` (`FontFace` API) so the 2D canvas preview matches PIL rendering.
* **Render Modes:**
  * **`AI Blend`:** Integrates text onto the underlying surface with realistic lighting, grain, and shading.
  * **`Direct Overlay`:** Composites razor-sharp vector/bitmap glyphs after all AI diffusion passes (immune to diffusion distortion).
* **Text Actions (`Add` vs. `Edit`):**
  * **`Add`:** Overlays new text onto the canvas.
  * **`Edit` (Standalone Erase & Replace — No manual BBox required):** Automatically computes the rendered text's normalized bounding box (`compute_text_layer_norm_bbox`), synthesizes an internal `_auto_text_erase` Remove BBox for **Stage 1** to cleanly erase existing underlying text into a blank surface, and defers the new `AI Blend` Text layer to **Stage 2** so it blends cleanly onto the erased surface (after Harmonize). Manual BBox + overlapping Text Layer stacks also trigger this automatic 2-stage deferral.

---

## 9. Non-Destructive Color Grading & Camera RAW (18 Formats)

* **Camera RAW (`core/utils.py`):** Supports 18 RAW extensions (`.dng`, `.arw`, `.cr2`, `.cr3`, `.nef`, `.raf`, `.orf`, `.rw2`, `.pef`, `.srw`, `.raw`, `.3fr`, `.iiq`, `.kdc`, `.mrw`, `.nrw`, `.sr2`, `.x3f`) via optional `rawpy` with camera white balance, highlight preservation (`0.5`), and real-time per-layer exposure adjustment (`-3.0..+3.0 EV`).
* **1:1 Browser ↔ Python Color Pipeline (`core/color.py` & `web/jvx_image_editor.js`):**
  Both the live browser Canvas2D preview (with interactive Before/After split guide) and the Python NumPy output engine execute the exact same 10-stage math in identical order:
  1. `Exposure` ($2^{\text{EV}}$)
  2. `Temperature` & `Tint` (linear RGB channel gains)
  3. `Highlights` & `Shadows` (Rec.709 luma-weighted quadratic curves)
  4. `Contrast` (pivot 0.5 gain)
  5. `Gamma` ($x^{1/\gamma}$)
  6. `Saturation` (Rec.709 luma interpolation)
  7. `Vignette` (radial quartic falloff)
  8. `Sharpness` (3×3 unsharp mask)
  * **Output Finishing Grade** can be previewed live in Compare view with zero re-generation and baked instantaneously via `/jvx_image_editor/apply_color`.

---

## 10. Frontend Studio UI & Nodes 2.0 (Frontend 1.61+) Engineering

Implemented in `web/jvx_image_editor.js` (~8,900 lines, zero external JS build dependencies):

* **Nodes 2.0 (Frontend 1.61+) & Nodes 1.0 Dual Compliance:**
  * Uses pure CSS `:has(.jvx-ie-root)` rules to override Vue's `.lg-node-widgets` / `.lg-node-widget` fixed `210px` height and hide ghost native widgets without affecting Nodes 1.0.
  * `domWidget.computeSize` returns constant minimums (`[540, 260]`) to prevent Nodes 1.0 infinite growth loops; `computeLayoutSize` sets `maxHeight: undefined`.
  * Hidden `editor_state` input uses `"multiline": False` in `nodes.py` and `hideRawWidget()` in JS without setting `converted-widget`.
* **Zero-Gap I/O Collapse (`▸ I/O`):**
  * Never applies `display: none` to slot elements (preventing Nodes 2.0 `getBoundingClientRect() == (0,0,0,0)` wire disconnects on tab switch). Instead uses a 0px height/flex/padding/opacity collapse class with strict forbidden-container guards (`card`, header/title, `.lg-node-widget`, `.dom-widget`).
  * `Float32Array`-safe size checks (`val.length >= 2`), deferred `_ioRegistry` registration, and `onConfigure`/`onSerialize` persistence.
* **Ctrl+C Duplication Protection:** Strips `null` values for `aux_id`, `cnr_id`, and `ver` in `node.properties` (preventing Zod validation errors on copy/paste) and guards DOM observers via `isLiveGraphNode(node)`.
* **Studio UX:** Unified draggable layer stack (BBox + Text + Image/RAW + Paint + pinned BG), 40-step Undo/Redo, continuous `+ BBox` / `+ Text` draw modes, double-click inline popovers, `🌐 EN` prompt translation (preserving `<imageN>` tags and quoted literals `「...」`/`"..."`), docked live sampling preview (`Auto` / `Fast RGB` / `Off`), and Before/After split compare with Executed Prompt viewer & `➕ Apply as Layer`.

---

## 11. Node Reference, HTTP API & State Schema

### Registered ComfyUI Nodes

| Node Class | Display Name | Category | Inputs | Outputs |
| :--- | :--- | :--- | :--- | :--- |
| `jvX_Image_Editor` | `ComfyUI-jvXimage-editor` | `jvX / jvXimage-editor` | `editor_state` (hidden), `backend?`, `prompt_in?` | `image`, `composite_image`, `mask`, `width`, `height` |
| `jvX_Backend_MiniMaxH3` | `jvX Backend: MiniMax-H3-Image` | `jvX / jvXimage-editor / Backends` | `model`, `clip`, `vae`, `vl_clip?`, `use_latent_noise_mask?` | `backend` (`JVX_IMG_BACKEND`) |
| `jvX_Backend_QwenImage21` | `jvX Backend: Qwen-Image-2.1` | `jvX / jvXimage-editor / Backends` | `model`, `clip`, `vae` | `backend` (`JVX_IMG_BACKEND`) |
| `jvX_Backend_Flux3Klein` | `jvX Backend: FLUX 3 Image Klein` | `jvX / jvXimage-editor / Backends` | `model`, `clip`, `vae`, `guidance?` | `backend` (`JVX_IMG_BACKEND`) |
| `jvX_Backend_Ideogram46` | `jvX Backend: Ideogram 4.6 dev` | `jvX / jvXimage-editor / Backends` | `model`, `clip`, `vae`, `magic_prompt_lora?`, `magic_prompt_strength?`, `mu?`, `std?`, `alpha?`, `use_snapback?` | `backend` (`JVX_IMG_BACKEND`) |

### Local HTTP API Endpoints (`core/routes.py`)

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/jvx_image_editor/env_info` | Returns `rawpy_available`, ComfyUI `samplers`/`schedulers`, `available_backends`, and active `face_detector` (YOLO vs OpenCV). |
| `GET` | `/jvx_image_editor/font_list` | Scans and returns sorted bilingual OS font display names. |
| `GET` | `/jvx_image_editor/font_file?name=...` | Serves `.ttf`/`.otf` binary with `Cache-Control: max-age=86400` for browser `FontFace` loading. |
| `GET` | `/jvx_image_editor/image?path=...&ev=...` | Serves stored input/temp images or develops Camera RAW on-the-fly with EV shift (path-traversal guarded). |
| `POST` | `/jvx_image_editor/upload_image` | Uploads standard image or RAW file into `input/jvx_image_editor/` and returns dimensions & `is_raw`. |
| `POST` | `/jvx_image_editor/save_paint` | Persists transparent hand-drawn paint layer PNG into `input/jvx_image_editor/`. |
| `POST` | `/jvx_image_editor/promote_temp` | Promotes a generated Compare `temp/` PNG (with optional color grade) into `input/` as a new canvas layer. |
| `POST` | `/jvx_image_editor/apply_color` | Bakes Output Finishing Grade onto a Compare `temp/` PNG without re-running diffusion. |
| `POST` | `/jvx_image_editor/translate` | Translates non-English prompt text to English while preserving `<imageN>` tags and quoted literals (with offline JA glossary fallback). |

### Top-Level `editor_state` JSON Keys
`uiSize`, `slotsCollapsed`, `runMode` (`full`|`draft`), `lastBackendId`, `runNonce`, `canvas` (`width`, `height`, `multiple`, `bgColor`), `bgLayer`, `layers` (`image`|`paint`|`text`), `bboxes` (`x`, `y`, `w`, `h`, `action`, `strength`, `prompt`, `refPath`, `refName`, `color`, `visible`), `stackOrder`, `prompt` (`positive`, `negative`, `guideMode`, `bboxExecMode`, `harmonizeMode`, `regionalConditioning`, `autoExpandBBox`, `translateToEn`, `preserveUnmasked`, `maskFeather`), `sampler`, `draft`, `multiAngle`, `faceDetailer` (`mode`, `maxFacePct`, `maxFaces`, `useBBoxRef`), `outputColor`, `lastResult`.

---

## 12. Installation, Quick Start & Extending Backends

### Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/javawock7618/ComfyUI-jvXimage-editor.git
cd ComfyUI-jvXimage-editor
pip install -r requirements.txt
pip install rawpy  # optional: enables Camera RAW (.dng, .arw, .cr2, .cr3, .nef, .raf, ...)
```
Restart ComfyUI and hard-reload your browser (`Ctrl + F5`).

> **Isolation Note:** API routes (`/jvx_image_editor/*`), CSS classes (`.jvx-ie-*`), and storage folders (`input/jvx_image_editor/`, `temp/jvx_image_editor/`) are completely namespaced and can safely coexist with other editor nodes.

### Quick Start
1. Add a Backend node from **`jvX / jvXimage-editor / Backends`** and connect its `model`, `clip`, and `vae`.
2. Add **`ComfyUI-jvXimage-editor`** from **`jvX / jvXimage-editor`** and connect `backend` → `backend`.
3. Drop an image (or Camera RAW) onto the canvas, draw a BBox / attach a reference / add Text, and click **⚡ Draft** or **▶ Run**.

### Module Structure & Adding a New Backend

```text
ComfyUI-jvXimage-editor/
├── __init__.py               # ComfyUI entry point & WEB_DIRECTORY
├── nodes.py                  # jvX_Image_Editor + 4 Backend connector nodes
├── pyproject.toml            # ComfyUI Registry metadata
├── requirements.txt          # numpy, Pillow, opencv-python
├── LICENSE                   # MIT License
├── core/
│   ├── utils.py              # Path safety, RAW/PIL/Tensor, snapping, translation, LoRA helpers
│   ├── canvas.py             # Layer compositor, SFNT OS font scanner/renderer, masks, BBox overlays
│   ├── align.py              # Zero Pixel-Shift Engine (localized ECC + global Homography/Diffeomorphic Flow)
│   ├── layout.py             # Prompt expansion, Turnaround isolation, Isotropic Crop & 2-Band Stitcher
│   ├── harmonize.py          # 2-Stage BBox Scene Harmonization (Optical + Joint Edge-Guided AI Relight)
│   ├── face_detailer.py      # Hybrid YOLO/Haar Face Detailer + 4-Layer Animal/Non-Human Guard
│   ├── angle.py              # 2-Step VL 3D Camera Angle (Beta) + Persistent Disk Cache
│   ├── color.py              # 10-stage non-destructive Color Grading (1:1 with JS Canvas2D)
│   ├── sampler.py            # Live preview callback & ComfyUI common_ksampler / custom sigma decode
│   └── routes.py             # Local HTTP API (/jvx_image_editor/*)
├── backends/
│   ├── base.py               # ImageEditorBackend base class, Regional Conditioning & BackendCapabilities
│   ├── minimax_h3.py         # MiniMax-H3-Image adapter
│   ├── qwen21.py             # Qwen-Image-2.1 adapter
│   ├── flux3_klein.py        # FLUX 3 Image Klein adapter
│   └── ideogram_46.py        # Ideogram 4.6 dev adapter
└── web/
    └── jvx_image_editor.js   # Model-aware Studio UI (Nodes 2.0 & 1.0 compliant)
```

To add a new model family:
1. Create `backends/my_model.py` subclassing `ImageEditorBackend`, declare its `BackendCapabilities`, and implement `encode()` (plus optional `format_ref_tag()` / `maybe_attach_noise_mask()` / `sample_and_decode()`).
2. Register a thin `jvX_Backend_*` node in `nodes.py` and add a matching profile entry to `BACKEND_PROFILES` in `web/jvx_image_editor.js`.
3. All studio features (Crop-and-Stitch, Harmonize, Face Detailer, 3D Angle, Pixel-Shift Lock, Color, Text, Draft, Compare) work automatically.

---

## Changelog

### v0.1.2
- **Resilient Multi-Provider Online Translation (`core/utils.py`)**: Added 3-tier automatic fallback (`Google Translate` -> `MyMemory API` -> `Google Mobile Web` -> local glossary fallback) with 429/403/503 cooldown circuit breaker, request throttling, short-term fail cache, and log rate-limiting to eliminate `HTTP 429: Too Many Requests` failures.

### v0.1.1
- **Global Edit + BBox Harmonize & Seam Fixes (`nodes.py`, `core/harmonize.py`, `core/layout.py`)**: Passed Stage 1 Global Edit base output to Final Harmonize, sampled outer background tones from `after_rgb`, disabled box outlines in Auto isolated crops, skipped grounding/contact AO for airborne/floating subjects, and added dynamic pose override for ReferenceLatent models.

---

## License

MIT License — see [LICENSE](./LICENSE).
