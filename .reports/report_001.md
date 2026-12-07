# Report 001：IP-FaceDiff の本環境での動作確認

## 1. 概要

顔動画編集手法 IP-FaceDiff (https://github.com/Tharun-Anand/IP-FaceDiff) を本PC (WSL2 Ubuntu 22.04，NVIDIA GeForce RTX 2080 Ti 11GB，RAM 31GB) で動作させた．
公開リポジトリはそのままでは実行できない状態であったため，欠落ファイルの補完，重みの特定，ハードコードされたパスの修正，および 11GB の GPU で実用的な速度で動作させるためのメモリ関連の修正を行った．
その結果，TokenFlow 公式のデモ動画 `woman-running.mp4` (論文の比較動画 Video1 の入力と同一) に対し，前処理 (DDIM 反転) から動画編集，定量評価までを全条件で正常に完了した．

## 2. 公開リポジトリの問題点と対処

| 問題 | 対処 |
| :--- | :--- |
| `util.py`，`tokenflow_utils.py` が欠落しており import に失敗する | 元になった TokenFlow (MIT License) から補完した |
| README の `inference.py`，`configs/config_pnp.yaml`，`assets/videos/` が存在しない (README は別プロジェクトの流用と考えられる) | `edit_video.py` を推論スクリプトとして使用し，設定例 `configs/config_pnp.yaml` を作成した |
| README の Google Drive の重み `weights_remapped.pth` は `video_encoder`/`au_encoder`/`clf_head` からなる動画分類モデルであり，コードから使用されない | 使用しない．`identity_model/` の重みは別途特定した |
| `identity_model/` に設定ファイルのみがあり重みが無い | 全設定ファイル (model_index，unet，vae，text_encoder，scheduler) が Hugging Face Hub の `rootkan/wucaicai-celeb-heywhale` (CelebA で再学習された SD v1.4) と完全に一致したため，同リポジトリの重みを使用した (`download_weights.py`) |
| `/home/sushanth/...` の絶対パスがハードコードされている | `--model_path` / `config["model_path"]` で指定可能にした |
| `edit_video.py` がグローバル変数 `config` に依存する | `self.config` を参照するよう修正した |
| diffusers 0.21 が `scale` 引数を渡し，TokenFlow のパッチ関数で `TypeError` が発生する | パッチした `forward` が追加引数を受け取るよう修正した |
| 拡張自己注意の原実装で VRAM が飽和し，16 フレームでも 11 分以上終わらない | 数学的に等価な `scaled_dot_product_attention` に置換した (`tests/test_tokenflow_attention.py` で原実装との一致を確認，3件合格) |
| CUDA メモリの断片化と VAE デコード時のメモリ不足で WSL の共有メモリに退避し，著しく低速化する | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，デコード前の `empty_cache()`，VAE のバッチサイズ 4 を適用した |

なお，論文著者が `finetune-diffusion/` で CelebA-HQ を用いて独自に再学習した重みは公開されていない．
したがって本環境の結果は「公開コード + 設定ファイルが一致する公開重み」による再現であり，論文の結果と同一である保証はない．

## 3. 実行環境

| 項目 | 値 |
| :--- | :--- |
| 仮想環境 | `.venv_ipfacediff` (uv，Python 3.10) |
| PyTorch | 2.1.2+cu121 (cuDNN 8902) |
| diffusers / transformers | 0.21.4 / 4.33.3 |
| GPU | NVIDIA GeForce RTX 2080 Ti 11GB (sm_75) |

TokenFlow のパッチは diffusers 内部の `BasicTransformerBlock` と `ResnetBlock2D` を置き換えるため，TokenFlow の公開時期に近い diffusers 0.21 系に固定した．

## 4. 実験条件 (ex001)

プログラムは `programs/ex001_ipfacediff_woman_running/run.py` であり，結果は `outputs/ex001_ipfacediff_woman_running/{プロンプト}/attn{a}_f{f}_gs{g}/{seed}/` に保存した．
モデルの学習は行わず，推論のみを実施した．

| 項目 | 値 |
| :--- | :--- |
| 入力動画 | `woman-running.mp4` の先頭 40 フレーム，512×512 |
| DDIM 反転 | 500 ステップ，反転プロンプト "a woman running"，保存する時刻 50 |
| 編集のサンプリング | DDIM 50 ステップ，バッチサイズ 8 (キーフレーム 5 枚)，guidance scale 7.5 |
| 負のプロンプト | "ugly, blurry, low res, unrealistic, unaesthetic" |
| 編集プロンプト | "a woman running, with bangs"，"a woman running, wearing eyeglasses"，"a woman running, with blonde hair" |
| PnP の注入率 ($` \tau_{\mathrm{attn}}, \tau_{f} `$) | (0.5, 0.8)：TokenFlow の既定値，(0.3, 0.5)：注入を弱めた条件 |
| seed | 0，1 |

編集プロンプトは，論文の比較動画 (Video1〜4) で用いられた編集 (前髪，髭，眼鏡，金髪) から，入力動画の人物に適用可能なものを選んだ．
$` \tau_{\mathrm{attn}} `$ は自己注意の Query と Key を入力動画から注入する時刻の割合，$` \tau_{f} `$ は ResNet の特徴を注入する時刻の割合であり，値が大きいほど入力動画の構造が強く保持される．

評価指標は以下の通りであり，いずれもフレーム平均である．
CLIP には `openai/clip-vit-base-patch32` を用いた．

| 指標 | 内容 |
| :--- | :--- |
| `clip_text_edit` | 編集後フレームと編集プロンプトの CLIP 類似度．入力フレームでの値 `clip_text_input` より大きければ編集が反映されたことを示す |
| `clip_image_sim` | 入力フレームと編集後フレームの CLIP 画像特徴の類似度．内容の保持度の目安 |
| `psnr_vs_input` | 入力フレームに対する編集後フレームの PSNR [dB]．構造の保持度の目安 |
| `temporal_diff_edit` | 編集後の隣接フレーム間の平均絶対差．入力での値 `temporal_diff_input` と同程度であればちらつきが少ない |
| `edit_seconds`，`max_vram_allocated_gb` | 1条件の編集に要した時間と最大 VRAM 割当量 |

## 5. 実験結果

### 5.1 定量評価

2 seed の平均±標準偏差を以下に示す (`outputs/ex001_ipfacediff_woman_running/summary.csv`)．

| プロンプト | 注入率 | clip_text_edit | clip_text_input | clip_image_sim | PSNR [dB] | temporal_diff_edit | temporal_diff_input |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| bangs | (0.5, 0.8) | 0.217±0.000 | 0.222 | 0.913±0.000 | 23.24±0.02 | 0.042±0.000 | 0.038 |
| bangs | (0.3, 0.5) | 0.232±0.006 | 0.222 | 0.821±0.008 | 22.38±0.06 | 0.040±0.002 | 0.038 |
| eyeglasses | (0.5, 0.8) | 0.231±0.001 | 0.232 | 0.903±0.001 | 23.21±0.01 | 0.043±0.000 | 0.038 |
| eyeglasses | (0.3, 0.5) | 0.225±0.001 | 0.232 | 0.843±0.002 | 22.03±0.00 | 0.042±0.000 | 0.038 |
| blonde hair | (0.5, 0.8) | 0.190±0.001 | 0.197 | 0.893±0.002 | 22.62±0.01 | 0.042±0.000 | 0.038 |
| blonde hair | (0.3, 0.5) | 0.225±0.006 | 0.197 | 0.762±0.010 | 21.40±0.05 | 0.040±0.001 | 0.038 |

![clip_text_edit](../outputs/ex001_ipfacediff_woman_running/metric_clip_text_edit.png)

![clip_image_sim](../outputs/ex001_ipfacediff_woman_running/metric_clip_image_sim.png)

![temporal_diff_edit](../outputs/ex001_ipfacediff_woman_running/metric_temporal_diff_edit.png)

### 5.2 定性評価

既定の注入率 (0.5, 0.8) の結果を以下に示す．
上段が入力であり，以下は各プロンプトの編集結果である．

![frames default](../outputs/ex001_ipfacediff_woman_running/frames_attn0.5_f0.8_gs7.5_seed0.png)

注入を弱めた (0.3, 0.5) の結果を以下に示す．

![frames weak injection](../outputs/ex001_ipfacediff_woman_running/frames_attn0.3_f0.5_gs7.5_seed0.png)

### 5.3 計算コスト

修正後の設定では，1条件 (40 フレーム) の編集は約 203 秒，最大 VRAM 割当量は 5.5GB (予約 6.2GB) であった．
DDIM 反転の前処理は全条件で共有され，約 20 分を要した．
bangs (0.5, 0.8) の seed 0 のみ，VAE デコードの修正前に実行したため 747 秒，最大 VRAM 割当量 8.2GB となっており，`metric_edit_seconds.png` と `metric_max_vram_allocated_gb.png` の bangs (0.5, 0.8) の標準偏差が大きいのはこのためである．
編集結果そのものは VAE のバッチサイズに依存しないため，この条件の画質の評価値は他の条件と比較可能である．
GPU が1枚であり，1条件で VRAM を 6GB 程度使用するため，条件の並列実行は行わなかった．

## 6. 考察

既定の注入率 (0.5, 0.8) では，3つのプロンプトのいずれにおいても `clip_text_edit` が入力の値を上回らず，図からも前髪，眼鏡，金髪の付与はほとんど確認できない．
一方で `clip_image_sim` は 0.89〜0.91，PSNR は約 23dB と高く，人物の姿勢や背景の構造は強く保持されている．
すなわち既定値では入力動画の特徴の注入が支配的であり，属性の編集が抑制されたと考えられる．
また，プロンプトによらず肌が明るく背景が平滑化される傾向が共通して見られ，これは `identity_model` (CelebA で再学習された SD) の画風が反映されたものと考えられる．

注入を弱めた (0.3, 0.5) では，blonde hair の `clip_text_edit` が 0.197 から 0.225 に，bangs が 0.222 から 0.232 に上昇し，図でも金髪化が明確に確認できる．
その代償として `clip_image_sim` は 0.76〜0.84 に低下し，背景の建物や空に崩れが生じている．
eyeglasses はどちらの条件でも眼鏡が生成されず，`clip_text_edit` も入力を下回った．
入力動画では顔の領域が 512×512 のフレーム中で約 60 画素四方と小さく，潜在空間 (64×64) では数画素に相当するため，眼鏡のような細かい属性の生成が困難であった可能性がある．
ただし本実験では顔の大きさを変えた比較を行っていないため，これは推測である．

時間的な一貫性については，`temporal_diff_edit` が 0.040〜0.043 であり，入力動画の 0.038 と同程度であった．
図においても，フレーム間で髪色や顔の見た目が大きく変化するちらつきは見られず，TokenFlow による特徴の伝播が機能していると考えられる．

## 7. 未解決の論点と次に検討すべき作業

- 論文著者が再学習した `identity_model` の重みは公開されておらず，本環境では設定ファイルが一致する `rootkan/wucaicai-celeb-heywhale` を代用した．論文の結果との差の要因を切り分けるには，`finetune-diffusion/train_text_to_image.py` による CelebA-HQ での再学習が候補となる．ただしデータセットの準備と，11GB の GPU での学習可否の確認が必要である．
- 論文の比較動画 (Video2〜4) のように顔が大きく写った動画では，入力そのものが公開されていない．顔をクロップした動画 (`preprocess.py` のコメントアウトされた dlib による顔クロップ処理の利用を含む) で，eyeglasses 等の細かい属性が編集できるかを確認する必要がある．
- 注入率は 2 条件のみを比較した．$` \tau_{\mathrm{attn}} `$ と $` \tau_{f} `$ を個別に変化させ，編集の反映度 (`clip_text_edit`) と構造の保持度 (`clip_image_sim`，PSNR) のトレードオフを調べる余地がある．guidance scale も同様である．
- 同一性の保持を直接評価する指標 (ArcFace 等の顔認証モデルの特徴の類似度) は未導入である．IP-FaceDiff の主張である同一性の保持を定量評価するには追加が必要である．
- ControlNet (`--sd_version ControlNet`) および depth モードは動作確認していない．

## 8. 成果物

| 種類 | パス |
| :--- | :--- |
| 修正済みの元リポジトリ | `IP-FaceDiff/code/code/` (`cd IP-FaceDiff && git diff` で差分を確認可能) |
| 実験プログラム | `programs/ex001_ipfacediff_woman_running/` |
| テスト | `tests/test_tokenflow_attention.py` |
| 編集結果 (フレーム，mp4)，評価値 | `outputs/ex001_ipfacediff_woman_running/{プロンプト}/{注入率}/{seed}/` (`img_ode/`，`tokenflow_PnP_fps_10.mp4`，`metrics.json`) |
| 可視化 | `visualize_result.ipynb`，`outputs/ex001_ipfacediff_woman_running/*.png`，`summary.csv` |
| 環境 | `requirements_ipfacediff.txt`，`.venv_ipfacediff/` |
| 説明 | `document.md` |
