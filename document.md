# IP-FaceDiff 実行環境

本プロジェクトは，顔動画編集手法 IP-FaceDiff (WACV 2024，https://github.com/Tharun-Anand/IP-FaceDiff) を本PC (WSL2 Ubuntu 22.04，NVIDIA GeForce RTX 2080 Ti 11GB) で実行するための環境である．
IP-FaceDiff は TokenFlow (https://github.com/omerbt/TokenFlow) の動画編集の枠組みにおいて，Stable Diffusion (SD) を顔画像で再学習したモデル (`identity_model`) に置き換えた手法である．
入力動画を DDIM 反転で潜在変数に変換し，キーフレームの拡張自己注意と Plug-and-Play (PnP) の特徴注入，および TokenFlow による特徴の伝播を用いて，人物の同一性と動画の構造を保ったままテキストで顔の属性を編集する．

## ディレクトリ構成

```text
./
├── IP-FaceDiff/                       # 元リポジトリの clone (動作に必要な修正を加えている)
│   └── code/code/
│       ├── preprocess.py              # 入力動画のフレーム分解と DDIM 反転 (潜在変数の保存)
│       ├── edit_video.py              # TokenFlow + PnP による動画編集
│       ├── tokenflow_utils.py         # [補完] TokenFlow の注意機構・特徴注入のパッチ (SDPA 版を追加)
│       ├── util.py                    # [補完] TokenFlow の補助関数
│       ├── download_weights.py        # [追加] identity_model の重みとサンプル動画の取得
│       ├── configs/config_pnp.yaml    # [追加] edit_video.py 単体実行用の設定例
│       ├── identity_model/            # 顔画像で再学習された SD v1.4 (設定は同梱，重みは取得が必要)
│       ├── T2I_Model/                 # 未使用 (コードから参照されない)
│       ├── finetune-diffusion/        # SD の再学習スクリプト (CelebA-HQ 前提，本環境では未実行)
│       └── LICENSE_TokenFlow          # 補完したファイルのライセンス (MIT)
├── programs/ex001_ipfacediff_woman_running/
│   ├── inference.ipynb                # 1条件の推論 (前処理 → 編集 → 表示・評価) を対話的に実行するノートブック
│   ├── run.py                         # 前処理 → 全条件の編集 → 評価 を実行する実験スクリプト
│   ├── edit_entry.py                  # 1条件の編集を別プロセスで実行し，時間と VRAM を記録
│   └── evaluate.py                    # CLIP 類似度・PSNR・時間的な差分による評価
├── tests/test_tokenflow_attention.py  # SDPA 版の拡張自己注意が原実装と等価であることのテスト
├── datasets/ex001_ipfacediff_woman_running/   # 入力フレームと DDIM 反転の潜在変数 (Git 管理外)
├── outputs/ex001_ipfacediff_woman_running/    # 編集結果・評価値・可視化結果 (Git 管理外)
├── visualize_result.ipynb             # outputs/ を走査して結果を可視化するノートブック
├── requirements_ipfacediff.txt        # Python 依存ライブラリ
├── .orders/ .reports/ .logs/          # 作業指示，作業報告，AI エージェントのログ
└── document.md
```

## 処理の流れと依存関係

```mermaid
flowchart TD
    A[download_weights.py] -->|identity_model の重み| M[(identity_model)]
    A -->|woman-running.mp4| V[(入力動画)]
    R[programs/ex001/run.py] --> P[preprocess.py]
    V --> P
    M --> P
    P -->|フレーム PNG| D1[(datasets/.../frames)]
    P -->|各時刻の潜在変数 noisy_latents_t.pt| D2[(datasets/.../latents)]
    R -->|条件ごとに config.yaml を作成| E[edit_entry.py]
    E --> EV[edit_video.run]
    EV --> TU[tokenflow_utils.py<br/>拡張自己注意・PnP 注入・TokenFlow 伝播]
    D1 --> EV
    D2 --> EV
    M --> EV
    EV -->|img_ode/ 編集フレーム, mp4| O[(outputs/.../seed/)]
    R --> EVAL[evaluate.py]
    O --> EVAL
    EVAL -->|metrics.json| O
    O --> NB[visualize_result.ipynb]
    NB -->|metric_*.png, frames_*.png, summary.csv| O
```

`edit_video.py` の主要なクラスと関数の関係は以下の通りである．

```mermaid
flowchart LR
    run --> TF[TokenFlow.__init__<br/>モデル読込・潜在変数とノイズ ε の復元]
    run --> ED[TokenFlow.edit_video]
    ED --> IM[init_method<br/>register_extended_attention_pnp<br/>register_conv_injection<br/>set_tokenflow]
    ED --> SL[sample_loop]
    SL --> BD[batched_denoise_step]
    BD -->|キーフレーム| DS1[denoise_step pivotal]
    BD -->|バッチごと| DS2[denoise_step]
    DS1 & DS2 --> UNET[UNet + 注入された特徴]
```

## 環境構築

```bash
# 1. 仮想環境の作成 (uv)
uv venv .venv_ipfacediff --python 3.10
VIRTUAL_ENV=.venv_ipfacediff uv pip install -r requirements_ipfacediff.txt --index-strategy unsafe-best-match

# 2. 重みとサンプル動画の取得 (Hugging Face のトークンは tokens.json の huggingface_hub を使用)
.venv_ipfacediff/bin/python IP-FaceDiff/code/code/download_weights.py

# 3. Jupyter カーネルの登録
.venv_ipfacediff/bin/python -m ipykernel install --user --name ipfacediff --display-name "Python (.venv_ipfacediff)"
```

主要なバージョンは Python 3.10，PyTorch 2.1.2+cu121，diffusers 0.21.4，transformers 4.33.3 である．
TokenFlow のパッチは diffusers の内部実装 (`BasicTransformerBlock`，`ResnetBlock2D` の forward) を置き換えるため，diffusers の版を上げる場合は動作確認が必要である．

## 実行方法

```bash
# 実験 ex001 (前処理 + 3プロンプト × 2 seed の編集 + 評価)．完了済みの条件はスキップされる
.venv_ipfacediff/bin/python programs/ex001_ipfacediff_woman_running/run.py

# 1条件の推論をノートブックで実行 (冒頭のセルで動画，プロンプト，注入率，seed を変更する)
# VS Code ではカーネル "Python (.venv_ipfacediff)" を選んで開く．コマンドラインで実行する場合は以下
cd programs/ex001_ipfacediff_woman_running && ../../.venv_ipfacediff/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 inference.ipynb && cd ../..

# 可視化 (outputs/ex001_.../ に metric_*.png，frames_*.png，summary.csv を保存)
.venv_ipfacediff/bin/jupyter nbconvert --to notebook --execute --inplace visualize_result.ipynb

# テスト
.venv_ipfacediff/bin/python -m pytest tests
```

元リポジトリのスクリプトを直接使う場合は，`IP-FaceDiff/code/code/` で以下を実行する．

```bash
cd IP-FaceDiff/code/code
../../../.venv_ipfacediff/bin/python preprocess.py --data_path assets/videos/woman-running.mp4 \
    --sd_version 1.5 --steps 500 --n_frames 40 --batch_size 8 --inversion_prompt "a woman running"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ../../../.venv_ipfacediff/bin/python edit_video.py --config_path configs/config_pnp.yaml
```

新しい動画を編集する場合は，`programs/ex001_ipfacediff_woman_running/run.py` の `VIDEO_PATH`，`PREPROCESS["inversion_prompt"]`，`PROMPTS` を変更する．
入力は顔が大きく写った正方形の動画が望ましく，`n_frames` は `batch_size` の倍数とする．

## 元リポジトリに対する修正

| ファイル | 修正内容 | 理由 |
| :--- | :--- | :--- |
| `util.py`，`tokenflow_utils.py` | TokenFlow から補完 | 公開リポジトリに含まれておらず import に失敗するため |
| `preprocess.py`，`edit_video.py` | `/home/sushanth/...` の絶対パスを `--model_path` / `config["model_path"]` に置換 | 作者環境のパスがハードコードされていたため |
| `preprocess.py` | DDIM の時刻を決める `toy_scheduler` を `identity_model` から読み込む | 未使用の SD 2.1 等をダウンロードしないため |
| `preprocess.py` | `--frames_root` の追加，ControlNet 用 import の有効化，SD v1.5 の移転先 ID へ変更 | 出力先の指定と，削除された `runwayml/...` への対応 |
| `edit_video.py` | グローバル変数 `config` の参照を `self.config` に変更，`--exact_output_path` の追加 | 他のスクリプトから `run(config)` を呼び出せるようにするため |
| `tokenflow_utils.py` | パッチした forward が `scale` 等の追加引数を受け取るよう変更 | diffusers 0.21 が LoRA 用の `scale` 引数を渡すため |
| `tokenflow_utils.py` | 拡張自己注意を `scaled_dot_product_attention` で計算 (既定)．`TOKENFLOW_ATTN_IMPL=original` で原実装 | 原実装では 11GB の VRAM が飽和し著しく低速化するため．等価性は `tests/` で確認 |
| `edit_video.py` | デコード前に `torch.cuda.empty_cache()`，VAE のバッチサイズを環境変数 `IPFD_VAE_BATCH_SIZE` で指定可能に (実験では 4) | サンプリング後の VAE デコードで VRAM が溢れ，1条件 12 分以上かかっていたため (修正後は約 3.4 分) |
| `download_weights.py`，`configs/config_pnp.yaml`，`.gitignore` | 追加 | 重みの取得と単体実行の設定例 |

11GB 級の GPU では，`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` を設定しないとメモリの断片化で VRAM が溢れ，WSL の共有メモリへの退避により大幅に低速化する．
`programs/ex001_ipfacediff_woman_running/` のスクリプトはこれを自動で設定する．

## 重みに関する注意

- README に記載された Google Drive の重み (`weights_remapped.pth`) は `video_encoder`，`au_encoder`，`clf_head` からなる動画分類モデルの重みであり，本リポジトリのコードからは使用されない．同じく `shape_predictor_68_face_landmarks.dat` (dlib) もコメントアウトされた処理でのみ使用される．
- `identity_model/` の全設定ファイルは Hugging Face Hub の `rootkan/wucaicai-celeb-heywhale` と完全に一致するため，同リポジトリの重みを使用している．論文著者が `finetune-diffusion/` で独自に再学習した重みは公開されておらず，論文の結果を完全に再現できるとは限らない．
- 重みは Hugging Face のキャッシュ (`~/.cache/huggingface/`) に保存され，`identity_model/` にはシンボリックリンクが作成される．

## Git 管理上の注意

- `IP-FaceDiff/` は元リポジトリの clone であり，修正はコミットせず作業ツリー上の変更として保持している (`cd IP-FaceDiff && git diff` で確認できる)．
- 重み (`*.bin`)，サンプル動画，`datasets/`，`outputs/`，`.venv_*` は Git 管理外である．
- `tokens.json` (Hugging Face，Gemini の API キー) は `.gitignore` に含まれている．
