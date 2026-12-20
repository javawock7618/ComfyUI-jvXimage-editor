# ComfyUI-jvXimage-editor

> **[English (README.md)](./README.md)** | **日本語**

**複数の編集可能画像モデルに対応した、ComfyUI 向け「ほぼプロンプトレス」統合スタジオ・イメージエディタ（`v0.1.0`）。**

**エディタ本体（UI＋画像処理エンジン）とモデルコア（`JVX_IMG_BACKEND`）を完全分離**したモジュラー設計により、**MiniMax-H3-Image**、**Qwen-Image-2.1**、**FLUX 3 Image Klein**、**Ideogram 4.6 dev** を、たった 1 本のバックエンドケーブルを繋ぎ替えるだけで同一のスタジオ UI・BBox レイアウト・シーンハーモナイズ・自動フェイスディティーラー・3D カメラアングル・Camera RAW 現像・OS フォント描画パイプラインから扱えます。

> **補足：** このカスタムノードは **Gemini** で作成しました。

---

## 目次

1. [システムアーキテクチャと実行パイプライン](#1-システムアーキテクチャと実行パイプライン)
2. [対応モデルバックエンド技術仕様一覧](#2-対応モデルバックエンド技術仕様一覧)
3. [厳密フィット BBox レイアウト＆クロップ＆ステッチエンジン](#3-厳密フィット-bbox-レイアウトクロップステッチエンジン)
4. [ポスト BBox シーンハーモナイズエンジン（Final Harmonize）](#4-ポスト-bbox-シーンハーモナイズエンジンfinal-harmonize)
5. [ゼロ・ピクセルシフト位置合わせエンジン](#5-ゼロピクセルシフト位置合わせエンジン)
6. [自動 Face Detailer と 4 層・動物／非人物誤検出ガード](#6-自動-face-detailer-と-4-層動物非人物誤検出ガード)
7. [2-Step VL 3D カメラアングル（Beta）](#7-2-step-vl-3d-カメラアングルbeta)
8. [OS フォントテキスト＆単体テキスト自動消去・入れ替え](#8-os-フォントテキスト単体テキスト自動消去入れ替え)
9. [非破壊カラーグレーディング＆Camera RAW（18 形式）](#9-非破壊カラーグレーディングcamera-raw18-形式)
10. [フロントエンド UI＆Nodes 2.0（Frontend 1.61+）実装技術](#10-フロントエンド-uinodes-20frontend-161実装技術)
11. [ノード入出力・ローカル HTTP API・State スキーマ仕様](#11-ノード入出力ローカル-http-apistate-スキーマ仕様)
12. [インストール・クイックスタート・新バックエンド拡張方法](#12-インストールクイックスタート新バックエンド拡張方法)

---

## 1. システムアーキテクチャと実行パイプライン

### モジュラーバックエンド分離（`JVX_IMG_BACKEND`）

モデル固有のエンコード経路・Latent 形状・参照タグ書式・CFG 強制・カスタムスケジューラはすべて `backends/` 配下の `ImageEditorBackend` サブクラスへカプセル化されています。本体ノード `jvX_Image_Editor` および `core/*` の各画像処理エンジンは `ImageEditorBackend` インタフェースと `BackendCapabilities` データクラスのみを通じて動作します。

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

### エンドツーエンド実行パイプライン（`jvX_Image_Editor.execute`）

```text
editor_state JSON ＋ 任意 prompt_in ＋ 任意 JVX_IMG_BACKEND
  │
  ├─► 0. 事前解析＆キャンバス合成 (core/canvas.py)
  │       • 重複 AI-Blend Text / 単体テキスト "Edit" モードを検出
  │         └─ Stage 1 用 `_auto_text_erase` Remove BBox を自動合成＋テキストを Stage 2 へ遅延
  │       • BG（RAW/Image＋カラー補正）＋ Image / Paint / Text レイヤーを合成
  │       • BBox 参照画像を読み込み（三面図の正面／背面パネルを自動分離）
  │       • プロンプトレス Virtual Try-On を自動判定（キャンバス顔 × 非顔衣服 Ref）
  │       • backend 未接続時 ──► Canvas Only モード（合成画像とマスクのみ即出力）
  │
  ├─► 1. メイン拡散ステージ
  │       ├─ (A) 2 段階 T2I レイアウト（空キャンバス ＋ Ref BBox 2 個以上）:
  │       │       Stage 1 背景生成 ──► Stage 2 クラスタ別クロップ＆ステッチ配置
  │       ├─ (B) 独立 Per-BBox クロップ＆ステッチ（H3 / Ideogram / FLUX3+Ref / Global+BBox）:
  │       │       任意 Global Edit ──► BBox 別クロップ（Remove → Replace → Add/Edit）
  │       │       等方性パディング ＋ 単一パス Lanczos-4 ECC/Flow ＋ 2 バンド合成
  │       └─ (C) 1 パス全体編集 / Regional Conditioning / 単一メイン Try-On:
  │               任意 ConditioningSetMask ＋ ゼロ・ピクセルシフト位置合わせ
  │
  ├─► 2. ポスト BBox シーンハーモナイズ (core/harmonize.py)
  │       • Stage A（Draft/Full 共通・約15ms）: 黒レベル/色温度合わせ ＋ シルエット Light-Wrap ＋ 接地 AO
  │       • Stage B（Full のみ）: フルフレーム AI Harmonize ＋ ECC ＋ Joint Edge-Guided リライティング ＋ 影エプロン転送
  │
  ├─► 3. Stage 2 遅延 AI-Blend テキスト合成 (nodes.py)
  │       • 消去・ハーモナイズ済みの下地へテキストを配置し、クロップパスで文字形状を保ったまま馴染ませる
  │
  ├─► 4. 分岐：通常出力 vs 3D カメラアングル（Beta）
  │       ├─ 通常: Face Detailer（4 層非人物ガード付き）──► Direct Overlay Text ──► 仕上げカラー補正
  │       └─ Angle: 2-Step VL シーン抽出 ＋ テキスト専用 3D 視点推論（単発 / Multi-Shot バッチ）
  │                 ──► Face Detailer ──► Direct Overlay Text ──► 仕上げカラー補正
  │
  └─► 5. UI Compare ペイロード出力＆Draft ExecutionBlocker
          • Before/After PNG・実行プロンプトを保存し、Draft 時は下流ノードをブロック（設定可）
```

---

## 2. 対応モデルバックエンド技術仕様一覧

バックエンドを接続すると、UI が `detectConnectedBackendProfile()` で接続ノードを自動判別し、推奨ステップ数・Draft 倍率/ステップ・CFG・解像度倍数・MP プリセット・BBox ガイド方式を自動設定します。

| バックエンドノード | ComfyUI エンコード経路 | Latent・スナップ仕様 | 参照タグ＆上限 | 推奨デフォルト（Full / Draft） | バックエンド固有の技術機能 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`jvX Backend: MiniMax-H3-Image`** | `MiniMaxH3ImageConditioning` ＋ `ConditioningZeroOut` | 24ch, 1/16 VAE, **32px** 倍数, 最大 **8192px**, `min_crop_long=1024`, `min_draft_side=256` | `<image1>..` (**16** 枚) | `6 st` / Draft `0.25倍, 2 st`, `CFG 1.0` (強制), `4–16 MP`, `Coords Only` | Per-BBox Crop 標準、任意 `vl_clip`（Qwen3-VL 等）による 2-Step VL 3D アングル対応、任意 `use_latent_noise_mask`。 |
| **`jvX Backend: Qwen-Image-2.1`** | `TextEncodeQwenImage21` | 16ch, 1/8 VAE, **8px** 倍数（Draft は ≥16px）, 最大 **4096px** | `<image1>..` (**16** 枚) | `8 st` / Draft `0.25倍, 3 st`, `CFG 1.0`, `0.5–2 MP`, `Annotated + Coords` | ネガティブプロンプト＆`ConditioningSetMask` リージョナル条件付け完全対応（1 パス同時編集）、Global+BBox 時は自動 2 段階化。 |
| **`jvX Backend: FLUX 3 Image Klein`** | `CLIPTextEncode` ＋ `ReferenceLatent` ＋ `ConditioningZeroOut` | 32ch, 1/16 FLUX.2 VAE, **16px** 倍数, 最大 **4096px**, `min_crop_long=1024` | `image 1..` (**10** 枚) | `16 st` / Draft `0.25倍, 3 st`, `CFG 1.0` (強制), `0.5–2 MP`, `Coords Only` | テキストのみ BBox は `Flux3LayoutPrompt` の 0–1000 `[ymin,xmin,ymax,xmax]` JSON 1 パス編集、Ref/Remove/Replace 時は自動 Per-BBox Crop、任意 `FluxGuidance`。 |
| **`jvX Backend: Ideogram 4.6 dev`** | `CLIPTextEncode` ＋ `ReferenceMultiLatent`（`ReferenceLatent` フォールバック）＋ `Ideogram4Scheduler` | 128ch FLUX.2 VAE, **32px** 倍数, 最大 **4096px**, `min_crop_long=1024`, `min_draft_side=256` | `image 1..` (**5** 枚) | `12 st` / Draft `0.25倍, 4 st`, `CFG 1.0` (強制), `1–8 MP`, `Coords Only` | CLIP 専用 `Ideogram46MagicPrompt` LoRA 自動検出（`max_length=8192`）、専用シグマ（`mu=1.25, std=2.25, alpha=0.25`）、任意 `Ideogram46Snapback`（Angle/Harmonize 時は自動バイパス）。 |
| **未接続（`Canvas Only`）** | なし | 任意 `multiple`（1–256px）, 最大 **8192px** | — | 0 steps | AI を使わない純粋なレイヤー合成・Camera RAW 現像・OS フォント描画・カラー補正・マスク生成ノードとして動作。 |

---

## 3. 厳密フィット BBox レイアウト＆クロップ＆ステッチエンジン

`core/layout.py` に実装されたレイアウトエンジンは、複数参照画像の混線（クロストーク）、サイズ崩れ、アスペクト比歪み、二重リサンプリングによるボケ、矩形の貼り付け跡といった編集モデル特有の課題を解決します。

### 3.1 BBox 実行モードの自動ルーティング（`bboxExecMode`）
* **`Auto`（既定）：**
  * **MiniMax-H3 / Ideogram 4.6：** 独立 **Per-BBox Crop-and-Stitch** を使用。
  * **FLUX 3 Image Klein：** 参照画像または `Remove`/`Replace` を含む BBox がある場合は **Per-BBox Crop** へ自動切替（複数 `ReferenceLatent` 間のキャラ乗っ取りを防止）、テキスト追加のみの BBox はネイティブ **1-Pass JSON BBox**（`Flux3LayoutPrompt`）で高速実行。
  * **Qwen-Image-2.1：** **1-Pass Regional Conditioning**（`ConditioningSetMask`）で同時処理し、Global Prompt と BBox を併用する場合のみ **Global Edit → Per-BBox Crop** の 2 段階へ自動分離。
  * **単一メイン被写体の Virtual Try-On：** 全バックエンドで枠線なし・継ぎ目なしのクリーンな **1-Pass フルフレーム編集** へ自動切替。
* **決定論的パス実行順：** Per-BBox Crop 時は `Remove`（面積降順）→ `Replace`（面積降順）→ `Add / Edit`（統一レイヤースタックの背面→前面順）で実行し、机の上の小物など背景配置が手前の人物に上書きされない順序を保証します。

### 3.2 比例クロップ＆等方性パディング（歪みゼロ化）
* **`compute_cluster_crop_rect()`：**
  * `Add / Replace` 時：上約 8%・下約 18%（足元・接地影の余白）・左右約 28% の比例パディングを取り、BBox がクロップ高さの約 82% を占めるようにすることで、モデルが描いた枠どおりのスケールで被写体を配置します。
  * `Remove` 時：左右約 95%・上下約 55%（最低でも画面の 24%×28%）の広い背景コンテキストを確保し、壁・床・空を連続的に再構成します。
* **`prepare_isotropic_crop_pil()` / `unpad_isotropic_crop_to_u8()`：** 16px/32px 倍数の作業解像度 `work_w × work_h` へアスペクト比を一切変えずに等方性リサイズし、余りピクセルを `cv2.BORDER_REFLECT_101` でパディング、デコード後に正確な実領域だけを切り出すことで **縦横比の歪みを完全にゼロ** にします。

### 3.3 単一パス Lanczos-4（ECC ＋ Dirichlet 調和オプティカルフロー）＆ 2 バンド合成
`stitch_cluster_crop_onto_canvas()` の 5 段階処理：
1. **サブピクセル ECC 位置合わせ（`_estimate_crop_ecc_matrix`）：** BBox 外周の未編集領域のみで平行移動＋せん断なし／回転なしの制限スケール（`0.982–1.018`）アフィン行列を推定。
2. **Dirichlet 境界調和オプティカルフロー（`_estimate_nonrigid_boundary_flow_field`）：** 1/16 VAE 特有の局所非剛体ズレを `DISOpticalFlow`（Farneback フォールバック）で計測。水平フローは縦エッジ `|gx|`、垂直フローは横エッジ `|gy|` のみにアンカーし、BBox 内部へ滑らかに調和補間します。
3. **単一パス合成リマップ：** ECC 行列と調和フロー場を **1 回の `cv2.remap(..., INTER_LANCZOS4)` パス** へ合成（ズレがなければ 0 パス）。二重リサンプリングによる毛並み・髪・弦などの細部劣化を根絶しています。
4. **空間可変・外周トーン合わせ：** シフト不変前景差分＋Sobel 勾配差分で飛び出し被写体を除外した純粋背景リング（`bg_ring`）から 2 スケールのガウシアン照度バイアス場を推定し、クロップ内外の微妙な露出・色味差を相殺します。
5. **被写体保護 2 バンドマルチバンド合成（Burt & Adelson）：**
   * 低周波成分（照明・壁色）は枠サイズ比例の広いフェザー（`alpha_lo`）で継ぎ目なく繋ぎつつ、2D ベクトル RGB シフト不変前景差分（`_compute_shift_invariant_fg_diff`）で検出した前景被写体上は `alpha_lo = 1.0` にロックして背景の色滲み（ハロー）を防止。
   * 高周波成分（エッジ・テクスチャ）はシャープなマスク `alpha_hi` で切り替えて二重像を防止。さらに連結成分ベースの飛び出し保護・空白コーナー保護・OOB リマップガードを組み込んでいます。

### 3.4 Remove 事前消去とフェイルセーフ再試行
* プロンプト空欄の `Remove` は `preclear_remove_crop_rgb()` で境界パディング付き `cv2.INPAINT_TELEA` ＋ガウシアン平滑化により対象を物理的に事前消去してからモデルへ渡し、元物体の残存やコピー戻りを防止します。
* 対象指定ありの `Remove` でも、生成後の BBox 内 MAE が `5.5` 未満（モデルが消去を無視した状態）であれば自動で Telea 事前消去付きリトライを 1 回実行します。

### 3.5 三面図パネル自動分離＆プロンプトレス Virtual Try-On 自動検出
* **三面図パネル自動分離（`extract_turnaround_rear_panel_pil` / `extract_turnaround_front_panel_pil`）：** `[バストアップ | 正面 | 横 | 背面]` 形式のキャラクター三面図から、行別スタジオ背景推定・腰帯列投影・頭頂部の髪色 vs 肌色スコアリングにより、後ろ姿指定時は背面パネルのみ、FLUX 3 の正面・アクション指定時は正面全身パネルのみを自動切り出しします。
* **プロンプトレス Virtual Try-On 自動検出：** `action == "replace"`＋参照画像ドロップ時、キャンバス側 BBox 内（または胴体枠の直上）に人物の顔があり、参照画像側に顔がない（単体の服・平置き衣装）場合に `_tryon = True` を自動付与し、顔・髪型・ポーズ・背景を完全保持して服装・靴下・靴のみを差し替えます。

---

## 4. ポスト BBox シーンハーモナイズエンジン（Final Harmonize）

`core/harmonize.py`（`run_bbox_harmonize_pass`）に実装された 2 段階ハーモナイズエンジンにより、配置した被写体の「貼り付け感」を消しつつ、未編集背景の看板やディテールは 100% 鮮明に保ちます。

* **被写体＆シャドウエプロン抽出（`_build_placed_subject_and_apron_masks`）：** シフト不変 RGB 差分＋穴埋めにより実際の配置被写体領域（`subj_mask`）、輪郭リム（`rim_mask`）、および被写体の実際の接地面 `act_y2` を基準とした楕円形の接地影・反射エプロン（`apron_mask`）を生成します。
* **Stage A — 解析的光学統合（約 15ms・Draft / Full 共通）：**
  1. 外周リング（`9px–45px`）の 12 パーセンタイル暗部（黒レベル／大気ヘイズ床）および環境色温度のローカル一致。
  2. 背景輝度に応じたシルエット輪郭への光学的 **Light-Wrap（背景光回り込み）**。
  3. 接地底面直下の控えめな **Contact AO（接地アンビエントオクルージョン）**（直下が青空の場合は自動スキップ）。
* **Stage B — フルフレーム AI シーンハーモナイズ（Full Run のみ）：**
  1. フルフレームで `0.50×–0.65×` ステップの照明統一パスを実行（Ideogram 4.6 は `allow_snapback=False`）し、未編集背景でサブピクセル ECC 位置合わせ。
  2. 構造一致ゲート（`struct_agree`）で形状ズレを弾いた照明差分 `harm_rgb - opt_rgb` を、17 タップの **Joint Edge-Guided Bilateral Smoother**（`_joint_edge_guided_smooth`）でエッジ停止平滑化してから `subj_mask` へ加算転送。高解像度クロップの細部シャープネスを一切損なわずに光源方向・反射光を統合します。
  3. `apron_mask` 内では接地影・落ち影（暗化方向）と微細な色反射を転送しつつ、明点スパイクを指数関数ゲート $\exp(-(\max(0, \Delta L - 4)/13)^2)$ で抑え、地面に不要なゴミが出現するのを防ぎます。

| Harmonize モード | `tone_str` | `wrap_str` | `ao_str` | `relight_str` | `shadow_str` | 最大差分 (`max_d`) | AI ステップ比率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`subtle`** | 0.16 | 0.18 | 0.10 | 0.48 | 0.68 | ±28.0 | 0.50× |
| **`auto`（既定）** | 0.24 | 0.24 | 0.14 | 0.66 | 0.84 | ±38.0 | 0.50× |
| **`strong`** | 0.30 | 0.30 | 0.18 | 0.82 | 0.94 | ±54.0 | 0.65× |
| **`off`** | — | — | — | — | — | — | スキップ |

---

## 5. ゼロ・ピクセルシフト位置合わせエンジン

`core/align.py` に実装され、Prompt タブの **Pixel-Shift Lock**（`auto` / `always` / `off`）で制御できます。

1. **BBox / Text 局所編集時（`align_and_preserve_unmasked_edit`）：**
   * 未編集背景のみで特異値制限付き Affine（`[0.94, 1.06]`）→ Translation フォールバック ECC 位置合わせを実行。
   * 外周リングで露出・色味バイアスを合わせた上で適応フェザー合成し、**未編集領域のピクセルを 100% ビット完全保持**（連続編集による VAE 劣化やズレを完全防止）。
2. **全体編集時（`align_global_edit_pixel_shift`）：**
   * 昼→夜・天候変化・色調変更に影響されない正規化 Sobel エッジマップを抽出。
   * **Stage 1：** Homography ECC（Draft/低解像度時は保守的 Translation ECC のみ）で全体のカメラ/VAE シフトを除去。
   * **Stage 2：** 滑らかなマクロオプティカルフロー（Farneback＋大半径ガウシアン正則化）に **微分同相ヤコビアン行列式ガード**（$\det(J) = (1 + u_x)(1 + v_y) - u_y v_x \ge 0.65$、下回る場合は自動減衰）を適用し、折り返し破綻なしに局所弾性ズレを補正。エッジ相関が改善した場合のみ単一フル解像度バイキュービック `cv2.remap()` で適用します。

---

## 6. 自動 Face Detailer と 4 層・動物／非人物誤検出ガード

`core/face_detailer.py`（`run_face_detailer`）は、Full Run 実行時に画面内の小さな顔だけを自動検出して高精細復元するモデル非依存の後処理パスです（Draft 実行時および対象顔が存在しない場合は自動で完全スキップ）。

### ハイブリッド顔検出＆高精細化パイプライン
* **検出器優先順位：** `models/ultralytics/bbox/`, `segm/`, `bbox/`, `facedetection/` 内の Ultralytics YOLO 顔検出モデル（`yolov8*/yolo11*face*.pt`、`m > s > l > n` 順）を自動検出し、未導入環境では内蔵 **OpenCV Haar Cascade**（`frontalface_alt2`＋CLAHE → `frontalface_default` → `profileface`＋左右反転）へ自動フォールバックします（NMS `IoU >= 0.35`）。
* **発動条件＆クロップ復元：** 顔の大きさが画像短辺の `maxFacePct%`（既定 `18%`）以下の顔を大きい順に最大 `maxFaces`（既定 `4`）個処理。約 2.8 倍のコンテキスト付き正方形クロップ（`768–1024px`）を切り出し、基本ステップ数の `0.5×` で高精細復元します。顔が参照画像付き BBox 内にある場合（`useBBoxRef=True`）は元の高解像度 Ref 画像を渡して同一人物の顔立ちを維持します。
* **楕円フェザー＆ECC 合成：** 外周の髪・首・背景リングでサブピクセル ECC 位置合わせ＋境界トーン合わせ（±12）を行い、顔中心にフィットした滑らかなコサイン楕円マスク（内側 `0.72×` は `1.0`、外側 `1.28×` で `0.0`）でシームレスに合成します。

### 4 層・動物／非人物誤検出ガード
顔検出器はレッサーパンダ・犬・猫・アライグマ・マーモット・ぬいぐるみ等を低スコアの顔として誤検出することがあります。動物が人間の顔に書き換わる事故を防ぐため、すべての検出候補を 4 層でフィルタリングします：
1. **検出信頼度の引き上げ：** YOLO 既定しきい値を `0.50` へ引き上げ（OpenCV Haar も `minNeighbors=6..7` に厳格化）。
2. **Gate A（BBox プロンプト／Ref ファイル名ガード）：** 顔を含む BBox のプロンプトまたは `refName` に動物・ぬいぐるみ系キーワード（日英対応）が含まれ、人物キーワードがない場合は即スキップ（`_tryon` の衣服 BBox は除外）。
3. **Gate B（高解像度 Ref 画像の逆検証）：** 非 Try-On の参照画像付き BBox について、元の高解像度 Ref 画像自体に対して `conf >= 0.58` の顔検出＋非人物チェックを実施し、確実な人間の顔がなければ動物・小物とみなしてスキップ。
4. **Gate C（視覚的動物顔ヒューリスティクス — BBox 外の背景動物にも対応）：** 顔楕円内の YCrCb 人肌率、明るいマズル中央のコンパクトな黒い動物鼻ボタン、顔外周のオレンジ/白/黒の毛並みリング特徴を解析し、背景に元からいる動物も自動で除外します。

---

## 7. 2-Step VL 3D カメラアングル（Beta）

`core/angle.py` により、全 4 バックエンドで **フル 360° 水平回転**（`Azimuth -180°..+180°`）・**上下チルト**（`Elevation -60°..+90°`）・**カメラ距離ズーム**（`Distance 0.35..2.50`）に対応。スタジオ内のインタラクティブ 3D プレビュービューポート、Multi-Shot バッチ出力、BBox 事前編集 → アングル変換の自動 2 ステップ連携を備えます。

### 2-Step VL 3D 視点推論パイプライン
画像編集モデルに正面画像だけを見せて「90°〜180° 回転して」と指示すると、2D の左右反転（ミラーリング）や背景固定が起きがちです。本実装では**視覚的事実の抽出**と**3D 空間推論**を明確に分離しています：

```text
入力画像
  │
  ├─► Step 1（VL シーン抽出 — クリーン Qwen3-VL、MagicPrompt LoRA OFF）
  │     画像から 10 行の構造化インベントリを抽出：SCENE_TYPE (indoor/outdoor), SCENE,
  │     LEFT_ITEMS, CENTER_ITEMS, RIGHT_ITEMS, BACK_WALL, LEFT_WALL, RIGHT_WALL, FLOOR, STYLE。
  │     （RAM ＋ 永続ディスク JSON `input/jvx_image_editor/_vl_angle_cache_v1.json` へキャッシュ）
  │
  ├─► Step 1.5（Python 剛体 3D 投影ルール計算）
  │     目標の (Az, El, Dist) に基づく厳密な幾何ルールを生成：
  │     • 屋外 ±90°：通りを正面から見据える水平建築立面図、前景道路は完全水平
  │     • 屋内 ±90°：後退壁に沿った厳密な奥行き順序、壁際家具の固定、カメラ背後の物体を VISIBLE_OBJECTS から除外
  │     • ±180°：左右反転を伴う完全な 180° 背面カウンターショット
  │
  ├─► Step 2（テキスト専用 Qwen3-VL 3D 視点推論 — image_tensor=None）
  │     正面画像の視覚バイアスをゼロにした状態で Step 1＋Step 1.5 のみから新しい視点の
  │     HLI / VIEW_DESC / VISIBLE_OBJECTS を推論（RAM ＋ ディスクキャッシュ共有）。
  │
  └─► Step 3（バックエンド別プロンプト構築）
        • Ideogram 4.6 dev：公式 `instruction_caption` JSON（`perspective_shift`＋フィルタ済み `object_reference:object_same` / `style_reference`）
        • MiniMax-H3 / Qwen 2.1 / FLUX 3：各モデルに最適化した 3D 再撮影／建築立面プロンプト
        （※MiniMax-H3 は任意の `vl_clip` に Qwen3-VL を繋ぐと 2-Step VL が有効になり、未接続時は H3 ネイティブ直接 360° プロンプトで動作します。）
```

* **回転方向の規約：** `R+`（正の Azimuth、`+45°/+90°`）はカメラを右へ振る（カメラ自体は**左側**へ回り込み、`image 1` の**右側**を見据える）、`L-`（負の Azimuth、`-45°/-90°`）はカメラを左へ振る（カメラ自体は**右側**へ回り込み、**左側**を見据える）直感操作に統一しています。
* **解像度スナップ不変キャッシュ：** レイヤー構成ハッシュまたは 16×16 量子化 BOX ダイジェストをキーにするため、Draft ↔ Full 切替や 8/16/32px 倍数変更でも VL 推論結果を即座に再利用できます。

---

## 8. OS フォントテキスト＆単体テキスト自動消去・入れ替え

`core/canvas.py` と `nodes.py` により、プロンプトに頼らず思い通りの書体・位置・角度で文字入れ／文字書き換えができます。

* **SFNT `name` テーブル直接バイナリ解析（`_read_sfnt_face_names` / `_extract_font_faces_info`）：** Windows / macOS / Linux のシステムフォントフォルダから `.ttf` / `.otf` / `.ttc`（全サブフェイス含む）を走査し、UTF-16-BE / CP932 / MacRoman の `name` レコード（ID 1, 2, 4, 16, 17）を解析。`游ゴシック (Bold) / Yu Gothic (Bold)` のような**日本語＋英語バイリンガル名**で検索でき、縦書き専用 `@` フォントは自動除外します。`/jvx_image_editor/font_file` 経由でブラウザ `FontFace` へ配信するため、キャンバスプレビューと出力結果が一致します。
* **描画モード：**
  * **`AI Blend`：** 看板・紙・衣服などの質感や照明に合わせて AI が自然に馴染ませます。
  * **`Direct Overlay`：** 全拡散パス完了後にくっきりしたフォントを直接合成します（文字崩れゼロ）。
* **テキスト Action（`Add` vs `Edit`）：**
  * **`Add`：** 新規テキストをそのまま配置。
  * **`Edit`（単体テキスト入れ替え — 手動 BBox 不要）：** テキストの描画範囲を `compute_text_layer_norm_bbox()` で自動算出し、**Stage 1** 用の内部消去枠（`_auto_text_erase`）を自動合成して元画像の文字だけを消去した後、**Stage 2** で新しい `AI Blend` テキストを消去済みサーフェスへ馴染ませます（手動 Remove/Replace BBox と重ねた場合も自動で 2 段階化）。

---

## 9. 非破壊カラーグレーディング＆Camera RAW（18 形式）

* **Camera RAW 現像（`core/utils.py`）：** オプションの `rawpy` を導入すると 18 種の RAW 形式（`.dng`, `.arw`, `.cr2`, `.cr3`, `.nef`, `.raf`, `.orf`, `.rw2`, `.pef`, `.srw`, `.raw`, `.3fr`, `.iiq`, `.kdc`, `.mrw`, `.nrw`, `.sr2`, `.x3f`）をそのままドラッグ＆ドロップでき、レイヤーごとにリアルタイム露出補正（`-3.0..+3.0 EV`）が可能です。
* **ブラウザ ⇔ Python 1:1 カラーパイプライン（`core/color.py` & `web/jvx_image_editor.js`）：**
  ブラウザのリアルタイムプレビュー（Before/After スプリットガイド付き）と Python 側の最終出力エンジンが、以下の 10 項目を完全に同一の数式・順序で計算します：
  1. `Exposure` ($2^{\text{EV}}$) → 2. `Temperature` / `Tint`（RGB ゲイン）→ 3. `Highlights` / `Shadows`（Rec.709 輝度 2 次カーブ）→ 4. `Contrast`（0.5 基準）→ 5. `Gamma` ($x^{1/\gamma}$) → 6. `Saturation`（Rec.709 輝度補間）→ 7. `Vignette`（放射 4 次減衰）→ 8. `Sharpness`（3×3 アンシャープマスク）。
  * **Output Finishing Grade** は Compare 画面上で再生成ゼロのままリアルタイム調整でき、`/jvx_image_editor/apply_color` で即座に焼き込み保存できます。

---

## 10. フロントエンド UI＆Nodes 2.0（Frontend 1.61+）実装技術

`web/jvx_image_editor.js`（外部ビルドツール不要の単一 ES モジュール）には、ComfyUI 最新フロントエンド向けの再発防止設計を組み込んでいます：

* **Nodes 2.0（Frontend 1.61+）＆ 1.0 完全両立：**
  * 純粋 CSS `:has(.jvx-ie-root)` で Vue の `.lg-node-widgets` / `.lg-node-widget` の固定 `210px` 高さや幽霊ネイティブウィジェット余白を上書き（Nodes 1.0 には影響なし）。
  * `domWidget.computeSize` は定数最小サイズ `[540, 260]` を返して Nodes 1.0 の無限拡大ループを防止し、`computeLayoutSize` は `maxHeight: undefined` を返却。
  * 非表示 `editor_state` 入力は `nodes.py` で `"multiline": False`、JS で `hideRawWidget()`（`converted-widget` 非付与）。
* **余白ゼロ＆ワイヤー切断防止の `▸ I/O` 折りたたみ：**
  * スロット要素へ `display: none` を一切使わず（タブ切替後の `getBoundingClientRect() == (0,0,0,0)` によるワイヤー切断を防止）、`0px` 高さ／フレックス／余白／透明度クラス＋禁止コンテナガード（ノードカード・ヘッダー・`.lg-node-widget`・`.dom-widget`）で折り畳みます。
  * `Float32Array` 対応サイズ判定、遅延 `_ioRegistry` 登録、`onConfigure`/`onSerialize` による完全状態復元に対応。
* **Ctrl+C 複製保護：** `node.properties` 内の `aux_id`, `cnr_id`, `ver` が `null` の場合は自動削除（Zod スキーマエラー防止）し、`isLiveGraphNode(node)` で一時クローンからの DOM 干渉を遮断します。

---

## 11. ノード入出力・ローカル HTTP API・State スキーマ仕様

### 登録ノード一覧

| ノードクラス名 | 表示名 | カテゴリ | 入力 | 出力 |
| :--- | :--- | :--- | :--- | :--- |
| `jvX_Image_Editor` | `ComfyUI-jvXimage-editor` | `jvX / jvXimage-editor` | `editor_state` (非表示), `backend?`, `prompt_in?` | `image`, `composite_image`, `mask`, `width`, `height` |
| `jvX_Backend_MiniMaxH3` | `jvX Backend: MiniMax-H3-Image` | `jvX / jvXimage-editor / Backends` | `model`, `clip`, `vae`, `vl_clip?`, `use_latent_noise_mask?` | `backend` (`JVX_IMG_BACKEND`) |
| `jvX_Backend_QwenImage21` | `jvX Backend: Qwen-Image-2.1` | `jvX / jvXimage-editor / Backends` | `model`, `clip`, `vae` | `backend` (`JVX_IMG_BACKEND`) |
| `jvX_Backend_Flux3Klein` | `jvX Backend: FLUX 3 Image Klein` | `jvX / jvXimage-editor / Backends` | `model`, `clip`, `vae`, `guidance?` | `backend` (`JVX_IMG_BACKEND`) |
| `jvX_Backend_Ideogram46` | `jvX Backend: Ideogram 4.6 dev` | `jvX / jvXimage-editor / Backends` | `model`, `clip`, `vae`, `magic_prompt_lora?`, `magic_prompt_strength?`, `mu?`, `std?`, `alpha?`, `use_snapback?` | `backend` (`JVX_IMG_BACKEND`) |

### ローカル HTTP API エンドポイント（`core/routes.py`）

| メソッド | エンドポイント | 役割 |
| :--- | :--- | :--- |
| `GET` | `/jvx_image_editor/env_info` | `rawpy_available`、ComfyUI の `samplers`/`schedulers`、`available_backends`、有効な `face_detector`（YOLO / OpenCV）を返却。 |
| `GET` | `/jvx_image_editor/font_list` | 走査済みのバイリンガル OS フォント名一覧を返却。 |
| `GET` | `/jvx_image_editor/font_file?name=...` | ブラウザ `FontFace` 用に `.ttf`/`.otf` バイナリを配信（`max-age=86400`）。 |
| `GET` | `/jvx_image_editor/image?path=...&ev=...` | 保存済み画像または Camera RAW のリアルタイム EV 現像 PNG を配信（パストラバーサル防止付き）。 |
| `POST` | `/jvx_image_editor/upload_image` | 画像／RAW を `input/jvx_image_editor/` へ保存し、解像度と `is_raw` を返却。 |
| `POST` | `/jvx_image_editor/save_paint` | 手描き透過ペイントレイヤー PNG を `input/jvx_image_editor/` へ保存。 |
| `POST` | `/jvx_image_editor/promote_temp` | Compare の `temp/` 出力画像（任意カラー適用可）を `input/` へ昇格して新規レイヤー化。 |
| `POST` | `/jvx_image_editor/apply_color` | Compare の `temp/` 画像へ仕上げカラー補正を拡散再実行なしで焼き込み保存。 |
| `POST` | `/jvx_image_editor/translate` | `<imageN>` タグや引用符リテラル（`「...」`/`"..."`）を保護しつつ英語翻訳（オフライン和英フォールバック付き）。 |

### `editor_state` トップレベル JSON キー
`uiSize`, `slotsCollapsed`, `runMode` (`full`|`draft`), `lastBackendId`, `runNonce`, `canvas` (`width`, `height`, `multiple`, `bgColor`), `bgLayer`, `layers` (`image`|`paint`|`text`), `bboxes` (`x`, `y`, `w`, `h`, `action`, `strength`, `prompt`, `refPath`, `refName`, `color`, `visible`), `stackOrder`, `prompt` (`positive`, `negative`, `guideMode`, `bboxExecMode`, `harmonizeMode`, `regionalConditioning`, `autoExpandBBox`, `translateToEn`, `preserveUnmasked`, `maskFeather`), `sampler`, `draft`, `multiAngle`, `faceDetailer` (`mode`, `maxFacePct`, `maxFaces`, `useBBoxRef`), `outputColor`, `lastResult`。

---

## 12. インストール・クイックスタート・新バックエンド拡張方法

### インストール

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/javawock7618/ComfyUI-jvXimage-editor.git
cd ComfyUI-jvXimage-editor
pip install -r requirements.txt
pip install rawpy  # オプション：Camera RAW（.dng, .arw, .cr2, .cr3, .nef, .raf 等）読み込みを有効化
```
ComfyUI を再起動し、ブラウザをスーパーリロード（`Ctrl + F5`）してください。

> **独立性について：** API ルート（`/jvx_image_editor/*`）、CSS クラス（`.jvx-ie-*`）、保存ディレクトリ（`input/jvx_image_editor/`, `temp/jvx_image_editor/`）を完全に独立させているため、他のエディタ系カスタムノードと共存しても競合しません。

### クイックスタート
1. **`jvX / jvXimage-editor / Backends`** カテゴリから使いたいバックエンドノードを追加し、`model` / `clip` / `vae` を接続します。
2. **`jvX / jvXimage-editor`** から **`ComfyUI-jvXimage-editor`** を追加し、`backend` 同士を接続します。
3. キャンバスへ画像（または Camera RAW）をドロップし、BBox 描画・参照画像ドロップ・Text 配置を行って **⚡ Draft** または **▶ Run** を実行します。

### モジュール構成と新バックエンド追加手順

```text
ComfyUI-jvXimage-editor/
├── __init__.py               # ComfyUI エントリポイント・WEB_DIRECTORY
├── nodes.py                  # jvX_Image_Editor 本体 ＋ 4 種の Backend ノード
├── pyproject.toml            # ComfyUI Registry メタデータ
├── requirements.txt          # numpy, Pillow, opencv-python
├── LICENSE                   # MIT License
├── core/
│   ├── utils.py              # パス保護・RAW/PIL/Tensor 変換・スナップ・翻訳・LoRA ヘルパー
│   ├── canvas.py             # レイヤー合成・SFNT OS フォントスキャン＆描画・マスク・BBox 描画
│   ├── align.py              # ゼロ・ピクセルシフト位置合わせ（局所 ECC ＋ 全体 Homography/微分同相 Flow）
│   ├── layout.py             # プロンプト展開・三面図分離・等方性クロップ＆2 バンドステッチャー
│   ├── harmonize.py          # 2 段階 BBox シーンハーモナイズ（解析光学統合 ＋ Joint Edge-Guided AI リライト）
│   ├── face_detailer.py      # ハイブリッド YOLO/Haar Face Detailer ＋ 4 層・動物／非人物誤検出ガード
│   ├── angle.py              # 2-Step VL 3D カメラアングル (Beta) ＋ 永続ディスクキャッシュ
│   ├── color.py              # 10 段階非破壊カラーグレーディング（JS Canvas2D と 1:1 一致）
│   ├── sampler.py            # ライブプレビューコールバック＆サンプラー・カスタムシグマ実行
│   └── routes.py             # ローカル HTTP API (/jvx_image_editor/*)
├── backends/
│   ├── base.py               # ImageEditorBackend 基底クラス・リージョナル条件付け＆BackendCapabilities
│   ├── minimax_h3.py         # MiniMax-H3-Image アダプタ
│   ├── qwen21.py             # Qwen-Image-2.1 アダプタ
│   ├── flux3_klein.py        # FLUX 3 Image Klein アダプタ
│   └── ideogram_46.py        # Ideogram 4.6 dev アダプタ
└── web/
    └── jvx_image_editor.js   # モデル自動認識対応スタジオ UI (Nodes 2.0 / 1.0 完全対応)
```

新しいモデルを追加するには、`backends/` に `ImageEditorBackend` のサブクラスを 1 ファイル追加して `BackendCapabilities` と `encode()` を実装し、`nodes.py` にコネクタノード、`web/jvx_image_editor.js` の `BACKEND_PROFILES` にプロファイルを登録するだけで、全スタジオ機能がそのまま新モデルへ適用されます。

---

## 更新履歴

### v0.1.2
- **オンライン翻訳の 3 段フォールバック＆429 耐性強化 (`core/utils.py`)**: `Google Translate` → `MyMemory API` → `Google Mobile Web` → ローカル辞書の自動切替を追加。429/403/503 時のクールダウン制御、リクエスト間隔スロットリング、失敗キャッシュ、警告ログ抑制により `HTTP 429: Too Many Requests` エラーを解消。

### v0.1.1
- **Global Edit＋BBox 併用時の Harmonize・境界・浮遊・ポーズ制御改善 (`nodes.py`, `core/harmonize.py`, `core/layout.py`)**: Stage 1 Global Edit 後の画像を Harmonize 参照元へ統一し、`after_rgb` 基準の周辺サンプリングへ変更。Auto 独立クロップ時の枠線描画抑止、浮遊被写体への接地影／AO 自動スキップ、ReferenceLatent 系モデルでの動的ポーズ上書きを実装。

---

## ライセンス

MIT License — 詳細は [LICENSE](./LICENSE) を参照してください。
