# ComfyUI-jvXimage-editor

> **[English (README.md)](./README.md)** | **日本語**

**6 種の編集可能画像モデルバックエンドに対応した、ComfyUI 向け「ほぼプロンプトレス」統合スタジオ・イメージエディタです。**

**エディタ本体（UI＋画像処理基盤）とモデルコア（7 Backends）を完全分離**したモジュラー設計により、**MiniMax-H3-Image**、**Qwen-Image-2.1**、**Qwen-Image-Edit-2511**、**FLUX 3 Image Klein**、**Ideogram 4.6 dev**、**MOSS-Image（T2I / Edit LoRA 自動切替）** を、たった 1 本の `JVX_IMG_BACKEND` ケーブルを繋ぎ替えるだけで同じ直感 UI から扱えます。

> **補足：** このカスタムノードは **Gemini** で作成しました。

---

## コンセプト：「ほぼプロンプトレス」なマルチモデル画像編集（6 Backends 対応）

モデルごとに異なる複雑なノード配線や長い英語プロンプトを書き直す必要はありません。
- **不要物を消したいとき：** BBox で囲み、Action を **Remove** にしてプロンプト空欄（または消したい対象名のみ入力）で実行。
- **人物や小物を追加・差し替えたいとき：** BBox を描き、参照画像を枠へドロップして実行。
- **文字を入れたいとき：** **`+ Text`** で枠を描き、OS インストール済みフォントを選んで **AI Blend** または **Direct Overlay** で配置。
- **モデルを切り替えたいとき：** `jvX Backend: MiniMax-H3-Image` / `Qwen-Image-2.1` / `Qwen-Image-Edit-2511` / `FLUX 3 Image Klein` / `Ideogram 4.6 dev` / `MOSS-Image` / `Krea 2` の 6 種を繋ぎ替えるだけ。接続されたモデルを UI が自動判別し、推奨ステップ数・Draft 初期値（`0.25` 倍率）・CFG・解像度倍数（8 / 16 / 32）・MP プリセット（0.5〜2MP / 1〜16MP）・BBox ガイド方式を自動で切り替えます。

---

## 対応モデルバックエンド一覧（7 Backends）

```text
[jvX Backend: MiniMax-H3-Image]     (model, clip, vae, use_latent_noise_mask?)  ──┐
[jvX Backend: Qwen-Image-2.1]       (model, clip, vae, outpaint_lora?)          ──┤
[jvX Backend: Qwen-Image-Edit-2511] (model, clip, vae, multi_angle_lora?)       ──┼──▶ [ComfyUI-jvXimage-editor] ──▶ image
[jvX Backend: FLUX 3 Image Klein]   (model, clip, vae, guidance?, outpaint_lora?)─┤      (Canvas / BBox / Angle (Beta) / Color / Compare)
[jvX Backend: Ideogram 4.6 dev]     (model, clip, vae, mu/std/alpha, snapback?) ──┤
[jvX Backend: MOSS-Image]           (model, clip, vae, edit_lora?, slg_t2i?)    ──┤
[jvX Backend: Krea 2]               (model, clip, vae, style_ref_lora?, shift?) ──┘
```

| バックエンドノード | ComfyUI エンコード経路 | 推奨デフォルト値（Full / Draft） | 主な対応機能・特徴 |
| :--- | :--- | :--- | :--- |
| **`jvX Backend: MiniMax-H3-Image`** | `MiniMaxH3ImageConditioning` ＋ `ConditioningZeroOut` | `6 steps` / Draft `0.25倍, 2 steps`, `CFG 1.0`, `32px` 倍数, `4〜16 MP`, `Coords Only` | 最大 16 枚参照（`<image1>..`）、24ch 1/16 Latent、最大 8192px 対応、独立クロップ BBox 編集＆任意 `use_latent_noise_mask` 対応。 |
| **`jvX Backend: Qwen-Image-2.1`** | `TextEncodeQwenImage21` | `8 steps` / Draft `0.25倍, 3 steps`, `CFG 1.0`, `8px` 倍数, `0.5〜2 MP`, `Annotated + Coords` | 最大 16 枚参照（`<image1>..`）、ネガティブプロンプト対応、リージョナルコンディショニング完全対応（1 パス同時 BBox 編集）。 |
| **`jvX Backend: Qwen-Image-Edit-2511`** | `TextEncodeQwenImageEditPlus` | `4 steps` / Draft `0.25倍, 2 steps`, `CFG 1.0`, `16px` 倍数, `0.5〜2 MP`, `Coords Only` | 最大 3 枚参照（`Picture 1..3`）、Per-BBox Crop 編集、**Multiple-Angles LoRA (`<sks>`) によるネイティブ 360° カメラアングル対応**。 |
| **`jvX Backend: FLUX 3 Image Klein`** | `CLIPTextEncode` ＋ `ReferenceLatent` ＋ `ConditioningZeroOut` | `16 steps` / Draft `0.25倍, 3 steps`, `CFG 1.0`, `16px` 倍数, `0.5〜2 MP`, `Coords Only` | 最大 10 枚参照（32ch 1/16 FLUX.2 VAE）、ネイティブ 0〜1000 JSON BBox 1 パス編集（`image 1..N`）＆ `guidance` 対応。 |
| **`jvX Backend: Ideogram 4.6 dev`** | `CLIPTextEncode` ＋ `ReferenceLatent` ＋ `Ideogram4Scheduler` | `12 steps` / Draft `0.25倍, 4 steps`, `CFG 1.0`, `32px` 倍数, `1〜8 MP`, `Coords Only` | 最大 5 枚参照（`image 1..5`）、**MagicPrompt LoRA（`Ideogram46MagicPrompt` CLIP 専用自動適用・Face Detailer 時は自動スキップ）**、**H3 準拠のネイティブ 360° カメラアングル**、CFG フリー 12 ステップ（`mu=1.25, std=2.25, alpha=0.25`）、任意 `Ideogram46Snapback` 対応。 |
| **`jvX Backend: MOSS-Image`** | `CLIPTextEncode`（T2I） / `TextEncodeMOSSImageEdit`（Edit） | `25 steps` / Draft `0.25倍, 8 steps`, `CFG 2.5`, `er_sde / simple`, `16px` 倍数, `0.5〜2 MP`, `Coords Only` | **T2I / Edit LoRA 自動切替**：空キャンバス時はベースモデル単体（任意 SLG）で生成、画像編集時はクローンモデルへ `moss_image_edit_lora*` を自動適用し最大 4 枚参照（`image 1..4`）で編集（公式推奨 `CFG 4.0`、3D カメラアングル非対応・UI 自動グレーアウト）。 |
| **未接続（`Canvas Only`）** | なし | — | AI を使わない純粋なレイヤー合成・Camera RAW 現像・OS フォント描画・マスク出力ノードとして動作。 |

---

## 全 6 バックエンド共通のスタジオ機能

1. **枠どおり厳密フィット BBox 編集＆実行モード切替：** `Add / Edit`（既定強度 `1.00`）、`Remove`（既定強度 `1.25`・空プロンプト時は接続済み VLM CLIP＋OpenCV 境界判定による自動対象認識（着用物 `worn`／独立物体 `standalone` 自動分岐）、靴 Remove 時の全身クロップ＆後ろ姿かかと向き連動、構造テンソル異方性ラプラス事前消去、テキスト指定時は `"Remove only the {target}..."` 直接消去＋MAE/P95/P99 最小変化時のみ安全フォールバック）、`Replace`（既定強度 `1.25`）、BBox ごとの `Strength` 調整（`0.05〜5.00`）、上下端ロック＋複数枠の相対スケール比自動指定＋枠内ラベル描画、比例クロップ＆単一パス Lanczos-4（ECC＋調和オプティカルフロー）＋被写体保護 2 バンド合成、単体人物および三面図・四面図キャラクターシートの自動 Virtual Try-On（正面・横・背面・顔アップの全パネルを 1 パスで統一着せ替え）、Prompt タブの **`BBox Execution Mode`**（`Auto` / `Single-Pass (1回サンプリング)` / `Per-BBox Crop`）切替。
2. **自動 Face Detailer（モデル非依存・VAE img2img 顔ディテール補正）：** Ultralytics YOLO（`models/ultralytics/...`）優先／OpenCV Haar 自動フォールバックによる小顔自動検出、VAE エンコード img2img Latent を用いた **`Steps`** 指定（`0 = Auto`：**`MiniMax-H3-Image` は既定 `6 steps`**、他モデルはメイン `Steps` の半分／`1〜60` 手動上書き可）・**`Denoise`** 強度調整（`0.10〜1.00`、既定 **`0.45`**）、`Max Face %` サイズ上限・`Max Faces` 上限、BBox 参照画像との自動顔アイデンティティ連携、サブピクセル ECC 位置合わせ＋楕円フェザー合成・クロップ実測照明のみの自動反映（無関係な Global プロンプト混入を排除）を搭載。サンプリング時の顔 BBox 準拠 Latent `noise_mask`＋タイト楕円マスク＆エディタ BBox クリップ（BBox 外は 100% 非破壊）を適用し、MiniMax-H3-Image でもユーザー指定 `Denoise` をそのまま反映する 5D VAE img2img＋1280px 高密度クロップ＋頭部向き厳密ロックに対応（Ideogram 4.6 使用時は Face Detailer パスの MagicPrompt トークン展開を自動スキップして高速実行）。
3. **ゼロ・ピクセルシフト位置合わせエンジン：**
   - **BBox／テキスト局所編集時：** 未編集領域でのサブピクセル平行移動 ECC 補正＋外周色味合わせ＋**未編集ピクセル 100% そのまま保持**（`Single-Pass`・`Per-BBox Crop` の両経路で、`Auto` 時も BBox 単体編集では `Always Lock Outside BBox` と同等の厳密ロック＆ハロー漏れゼロを実現。安全な VAE エンコード `use_latent_noise_mask`・バイパス済み `prompt_in` 自動検知にも対応）。
   - **全体編集時（BBox なし）：** 照明・天候不変 Sobel エッジマップ上での **ホモグラフィ ECC ＋ 微分同相マクロフロー**（`det(J) >= 0.65`）＋単一フル解像度バイキュービック再サンプリング。
4. **統合レイヤースタック・Camera RAW 18 形式・カラーグレーディング・OS フォントテキスト：** BG レイヤー自動解像度同期、リアルタイム RAW 露出補正（`-3.0〜+3.0 EV`、`rawpy`）、レイヤー別・仕上げ用カラー調整、7 種ブレンドモード、40 段階 Undo/Redo、**手描きラフ自動清書対応ペイントレイヤー**（BG なし Sketch-to-Image ／ BG あり局所清書、`Sketch to Refine` / `Direct Paint` 切替）、OS システムフォント検索（`AI Blend` / `Direct Overlay`）。
5. **2 段階クロップ＆ステッチ T2I レイアウトエンジン：** 空キャンバス＋BBox 実行時、Stage 1 で背景を生成し、Stage 2 で重なりクラスタを比例クロップ描画してシームレス合成。
6. **3D カメラアングル（Beta — `MiniMax-H3-Image` / `Qwen-Image-Edit-2511` / `Ideogram 4.6 dev` 推奨）：**
   - **`MiniMax-H3-Image` / `Ideogram 4.6 dev`（推奨）：** 上下（`-60°〜+90°`）・左右（`-180°〜+180°`）とも制限なしの簡潔な直接カメラ回転プロンプトで 360° 視点変更（接続済み VLM CLIP または任意の `vl_clip` 入力［Editor / MiniMax-H3 Backend 両対応・テキスト専用の `MiniMaxH3TEModel_` 利用時は Qwen-VL / Qwen3-VL / Qwen3.5 を接続］による **VL Keypoint Hint**［シーン種別判定（`object` / `street` / `building` / `crowd`）＋3 ステップ VL 推論（最大占有要素特定 → 目標角度での見え方＆空間配置推論 → 短いプロンプト変換＋屋外消失点・群衆パース解放）・キャッシュ＆Angle タブ ON/OFF 対応］・Ideogram Snapback 自動バイパス・MagicPrompt シード連動・Global プロンプトの競合カメラ指示自動除外に対応）。
   - **`Qwen-Image-Edit-2511`（Multiple-Angles LoRA 併用推奨）：** `fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA`（`<sks>` 書式、8方位×4仰角×3距離＝96ポーズ）を Angle 有効時のみ自動適用し、風景を含む 360° 視点変更に対応。
   - **`Qwen-Image-2.1` / `FLUX 3 Image Klein`：** 上下（`-60°〜+90°`）は制限なし、左右は **`±45°`**（2 倍スケーリング：`±45°` で画面幅 `50%` 拡張、`15%〜50%`・既定 **`25%`** の可変グレー余白 `pan_outpaint` リレー）で空間拡張。Multi-Shot バッチ出力および BBox 編集 → アングル変換の自動 2 ステップ連携にも対応。
7. **4 列キャラクターシート生成（`🧍 4-Col Sheet` — 4-Shot 個別生成＆自動合成 / 1-Pass 両対応）：** Prompt タブのワンクリックプリセット（`8:3` / `2:1` / `16:9` クイックサイズ付き）で `[1: 顔クローズアップ | 2: 正面全身 | 3: 横全身 | 4: 背面全身]` の 4 列シートを高精度生成。既定の **4-Shot Stitch（`4shot`）** では高解像度ポートレートパネルを 4 枚個別生成（`Front` で靴・全身衣装を確定し、元参照＋`Front` を `Side` / `Back` へ連携、`Front` のみ Face Detailer 自動適用、`Ideogram46Snapback` 自動バイパス、**Ideogram 4.6 安定化**（公式 `image1`/`image2` スロット修正・`max_length=8192`・`ReferenceMultiLatent`＋全参照 32px スナップ・MagicPrompt `temp=0.25`＋JSON 検証/再試行/Direct JSON フォールバック・約 1.04 MP `832×1248` パネル）、**MiniMax-H3-Image 最適化**（約 2 MP パネル・元比率/縮小なし参照・`<imageN>/<Subject>`（`fully preserved`） 形式・Face Detailer `denoise<=0.22` 安全上限）、および Qwen 2511 Multi-Angle LoRA 連携対応）し、外周スタジオ背景の境目均質化・全身 3 列の頭頂線＆床ライン自動整列結合を実行。Compare に `Sheet` / `Face` / `Front` / `Side` / `Back` タブを表示します（高速な **1-Pass Prompt（`1pass`）** へも切替可／`MOSS-Image` 接続時はグレーアウト＆自動スキップ）。
8. **快適なスタジオ UI：** `⚡ Draft` / `▶ Run`（`ExecutionBlocker` 対応）、Before/After スプリット比較＋実行プロンプト確認＋`➕ Apply as Layer`、右サイドバー最下部ドックのライブサンプリングプレビュー（`Auto` / `Fast RGB` / `Off`）、ゼロ余白 `▸ I/O` 折りたたみ、**Nodes 2.0（Frontend 1.61+）＆ 1.0 完全対応**。

---

## インストール

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/<your-account>/ComfyUI-jvXimage-editor.git
cd ComfyUI-jvXimage-editor
pip install -r requirements.txt
pip install rawpy  # オプション：Camera RAW 読み込みを有効化
```
ComfyUI を再起動し、ブラウザをスーパーリロード（`Ctrl + F5`）してください。

> **備考：** 本リポジトリは API ルート（`/jvx_image_editor/*`）、CSS クラス（`.jvx-ie-*`）、保存ディレクトリ（`input/jvx_image_editor/`, `temp/jvx_image_editor/`）を独立させているため、既存の `ComfyUI-QI-jvX-Image-Editor` と同時にインストールしても競合しません。

---

## 元テキストの削除＆テキストレイヤー入れ替え手順

既存の看板やホワイトボードなどの文字を消しつつ、新しいテキストレイヤーに入れ替えたい場合は、以下の手順で実行してください（`AI Blend` モードでは重なりを自動判別し、**Stage 1 で元文字のみを消去 → Stage 2 でテキストレイヤーを馴染ませる 2 段階処理**が自動適用されます）。

1. **テキストレイヤーを配置：** **`+ Text`** で文字を追加して位置・フォント・色・角度を調整し、レイヤー一覧で **Text レイヤーを上** に配置します。
2. **BBox で元文字を消去指定：** **`+ BBox`** で元文字の範囲を囲み、レイヤー一覧で **BBox を Text より下** に配置します。Action は **`Remove`**（プロンプトは **`delete text`** や空欄など）を設定します。
3. **実行：** **⚡ Draft** または **▶ Run** をクリックすると、元文字の消去とテキストレイヤーの合成が順番に実行されます（文字の形をそのまま残したい場合は `Render Mode` を **`Direct Overlay`** にします）。

## クイックスタート

1. **`jvX / jvXimage-editor / Backends`** カテゴリから使いたいモデルのバックエンドノード（全 7 種：`jvX Backend: MiniMax-H3-Image`、`Qwen-Image-2.1`、`Qwen-Image-Edit-2511`、`FLUX 3 Image Klein`、`Ideogram 4.6 dev`、`MOSS-Image`）を追加し、`model` / `clip` / `vae` を接続します。
2. **`jvX / jvXimage-editor`** から **`ComfyUI-jvXimage-editor`** を追加し、バックエンドノードの `backend` 出力をエディタの `backend` 入力へ接続します。
   - 上部バーにモデルバッジ（例：`● Qwen 2.1`、`● MiniMax H3`、`● FLUX 3 Klein`、`● Ideogram 4.6`、`● MOSS-Image`、`● Krea 2`）が表示され、バックエンドごとにサンプラー設定（Steps・CFG・Denoise・Sampler・Scheduler・Draft 倍率/Steps/CFG・倍数・ガイド方式）を個別記憶します（初回切替時のみ推奨デフォルトを読み込み、`↺ Defaults` ボタンで明示リセット可能）。`Branch` / `Switch` / `Reroute` 経由の切替にも自動追従します。
3. キャンバスへ画像（または Camera RAW）をドラッグ＆ドロップし、BBox 描画・参照画像ドロップ・Text 配置などを行って **⚡ Draft** または **▶ Run** をクリックします。

---

## モジュール構成と拡張方法

```text
ComfyUI-jvXimage-editor/
├── __init__.py               # ComfyUI エントリポイント・WEB_DIRECTORY
├── nodes.py                  # jvX_Image_Editor 本体 ＋ 7 種の Backend ノード
├── core/
│   ├── utils.py              # パス管理・RAW/PIL/Tensor 変換・最大 8192px スナップ・翻訳
│   ├── canvas.py             # レイヤー合成・OS フォントスキャン＆描画・マスク・BBox 描画
│   ├── color.py              # レイヤー別および出力仕上げカラーグレーディング
│   ├── align.py              # ゼロ・ピクセルシフト補正（局所 ECC / 全体 Homography+Flow）
│   ├── angle.py              # 3D カメラアングル (Beta): H3/Ideogram/Qwen2511 360° & Qwen2.1/FLUX3 Pan-Outpaint
│   ├── layout.py             # 短文自動展開・構造テンソル異方性ラプラス事前消去・クロップ＆ステッチエンジン
│   ├── face_detailer.py      # YOLO/Haar 自動 Face Detailer (VAE img2img Denoise + ECC ステッチ)
│   ├── sampler.py            # ライブサンプリングプレビュー＆サンプラー・VAE デコード
│   └── routes.py             # ローカル HTTP API (/jvx_image_editor/*)
├── backends/
│   ├── base.py               # ImageEditorBackend 基底クラス・リージョナル条件付け & BackendCapabilities
│   ├── minimax_h3.py         # MiniMax-H3-Image アダプタ (MiniMaxH3ImageConditioning + NoiseMask)
│   ├── qwen21.py             # Qwen-Image-2.1 アダプタ (TextEncodeQwenImage21)
│   ├── qwen_edit_2511.py     # Qwen-Image-Edit-2511 アダプタ (TextEncodeQwenImageEditPlus ＋ 360° Multi-Angle LoRA)
│   ├── flux3_klein.py        # FLUX 3 Image Klein (5.6B) アダプタ (CLIPTextEncode + ReferenceLatent)
│   ├── ideogram_46.py        # Ideogram 4.6 dev (9.3B) アダプタ (Ideogram4Scheduler + ReferenceLatent + Snapback)
│   ├── moss_image.py         # MOSS-Image (5B) 統合 T2I ＋ 自動 Edit-LoRA アダプタ (TextEncodeMOSSImageEdit, 25st / CFG 2.5 / er_sde+simple)
│   └── krea2.py              # Krea 2 (Turbo / RAW) T2I ＋ TextEncodeQwenImageEditPlus 参照アダプタ（参照時 Auto LoRA / T2I 自動 OFF）
└── web/
    └── jvx_image_editor.js   # モデル自動認識対応スタジオ UI (Nodes 2.0 / 1.0 完全対応)
```

### 新しいモデルを追加する場合
`backends/` に `ImageEditorBackend` のサブクラスを 1 ファイル追加し、`BackendCapabilities` と `encode()` を実装して `nodes.py` にコネクタノードを登録するだけで、全スタジオ機能（厳密フィット BBox・自動 Face Detailer・Pixel-Shift Lock・Color・2 段階 T2I・Compare・Draft）がそのまま新モデルへ適用されます。

---

## ライセンス

MIT License
