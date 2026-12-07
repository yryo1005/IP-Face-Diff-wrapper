"""
ex001: IP-FaceDiff による顔動画編集の動作確認実験．

IP-FaceDiff は学習済みの拡散モデルを用いる推論手法であり，本実験ではモデルの学習は行わない．
以下の処理を順に実行する．
    1. 入力動画をフレームに分解し，DDIM 反転で各時刻の潜在変数を保存する (preprocess.py)．
       結果は datasets/ex001_ipfacediff_woman_running/ に保存し，全条件で共有する．
    2. 編集プロンプト × PnP 注入率 × seed の全組み合わせについて動画編集を実行する (edit_video.py)．
    3. 編集結果を CLIP 類似度，PSNR，時間的な差分で評価し metrics.json に保存する．

結果の保存先:
    outputs/ex001_ipfacediff_woman_running/{プロンプト}/attn{a}_f{f}_gs{g}/{seed}/

GPU が1枚 (RTX 2080 Ti, 11GB) のため，並列数1で1条件の VRAM を計測した結果から，
条件の並列実行は行わず逐次実行とする (report_001.md 参照)．

使用例:
    python programs/ex001_ipfacediff_woman_running/run.py
"""
import itertools
import json
import os
import subprocess
import sys

# 11GB 級 GPU では CUDA メモリの断片化で VRAM が溢れ大幅に低速化するため，拡張可能セグメントを有効化する
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import yaml
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CODE_DIR = os.path.join(ROOT, "IP-FaceDiff", "code", "code")
sys.path.insert(0, HERE)

from evaluate import evaluate  # noqa: E402

EX_NAME = "ex001_ipfacediff_woman_running"
VIDEO_PATH = os.path.join(CODE_DIR, "assets", "videos", "woman-running.mp4")
MODEL_PATH = os.path.join(CODE_DIR, "identity_model")
DATASET_DIR = os.path.join(ROOT, "datasets", EX_NAME)
OUTPUT_DIR = os.path.join(ROOT, "outputs", EX_NAME)

# ---- 前処理 (DDIM 反転) の条件．TokenFlow の既定値に合わせる ----
PREPROCESS = {
    "sd_version": "1.5",          # identity_model は SD v1.x 系 (保存パス名にのみ使用)
    "steps": 500,                 # DDIM 反転のステップ数
    "save_steps": 50,             # 潜在変数を保存する時刻の数 (= 編集時の n_timesteps)
    "n_frames": 40,
    "batch_size": 8,
    "inversion_prompt": "a woman running",
    "H": 512,
    "W": 512,
}

# ---- 編集の探索空間 ----
# order_001: 論文の比較動画 (Video1-4) で用いられた編集 (前髪，髭，眼鏡，金髪) を参考にプロンプトを設定
PROMPTS = [
    "a woman running, with bangs",
    "a woman running, wearing eyeglasses",
    "a woman running, with blonde hair",
]
PNP_PARAMS = [  # (pnp_attn_t, pnp_f_t, guidance_scale)
    (0.5, 0.8, 7.5),  # order_001: TokenFlow の既定値
    (0.3, 0.5, 7.5),  # order_001: 既定値では編集が弱かったため，注入を減らし編集を強めた条件を追加
]
SEEDS = [0, 1]

BASE_EDIT_CONFIG = {
    "device": "cuda",
    "n_frames": PREPROCESS["n_frames"],
    "n_inversion_steps": PREPROCESS["steps"],
    "n_timesteps": PREPROCESS["save_steps"],
    "sd_version": PREPROCESS["sd_version"],
    "model_path": MODEL_PATH,
    "negative_prompt": "ugly, blurry, low res, unrealistic, unaesthetic",
    "batch_size": 8,
}


def slugify(text):
    """
    文字列をディレクトリ名に使える形式へ変換する．

    Args:
        text (str): 変換する文字列．

    Returns:
        str: 英数字とアンダースコアのみからなる文字列．
    """
    return "".join(c if c.isalnum() else "_" for c in text).strip("_")


def frames_dir():
    """
    前処理で作成される入力フレームのディレクトリを返す．

    Returns:
        str: フレームのディレクトリパス．
    """
    return os.path.join(DATASET_DIR, "frames", os.path.splitext(os.path.basename(VIDEO_PATH))[0])


def run_preprocess():
    """
    preprocess.py を実行し，入力フレームと DDIM 反転の潜在変数を作成する．
    既に作成済み (inverted.mp4 が存在) の場合はスキップする．

    Returns:
        None
    """
    video_name = os.path.splitext(os.path.basename(VIDEO_PATH))[0]
    done_flag = os.path.join(DATASET_DIR, "latents", f"sd_{PREPROCESS['sd_version']}", video_name,
                             f"steps_{PREPROCESS['steps']}", f"nframes_{PREPROCESS['n_frames']}", "inverted.mp4")
    if os.path.exists(done_flag):
        print("[INFO] 前処理済みのためスキップ:", done_flag)
        return
    cmd = [sys.executable, os.path.join(CODE_DIR, "preprocess.py"),
           "--data_path", VIDEO_PATH,
           "--frames_root", os.path.join(DATASET_DIR, "frames"),
           "--save_dir", os.path.join(DATASET_DIR, "latents"),
           "--model_path", MODEL_PATH]
    for key in ["sd_version", "steps", "save_steps", "n_frames", "batch_size", "inversion_prompt", "H", "W"]:
        cmd += [f"--{key}", str(PREPROCESS[key])]
    subprocess.run(cmd, check=True, cwd=CODE_DIR)


def run_edit(prompt, pnp_attn_t, pnp_f_t, guidance_scale, seed):
    """
    1条件分の動画編集と評価を実行する．metrics.json が存在する条件はスキップする．

    Args:
        prompt (str): 編集プロンプト．
        pnp_attn_t (float): 自己注意の Q,K を注入する時刻の割合．
        pnp_f_t (float): ResNet 特徴を注入する時刻の割合．
        guidance_scale (float): Classifier-free guidance の強さ．
        seed (int): 乱数シード．

    Returns:
        dict | None: 評価指標の辞書．スキップした場合は None．
    """
    out_dir = os.path.join(OUTPUT_DIR, slugify(prompt), f"attn{pnp_attn_t}_f{pnp_f_t}_gs{guidance_scale}", str(seed))
    if os.path.exists(os.path.join(out_dir, "metrics.json")):
        return None
    os.makedirs(out_dir, exist_ok=True)
    config = dict(BASE_EDIT_CONFIG, seed=seed, prompt=prompt, pnp_attn_t=pnp_attn_t, pnp_f_t=pnp_f_t,
                  guidance_scale=guidance_scale, output_path=out_dir, data_path=frames_dir(),
                  latents_path=os.path.join(DATASET_DIR, "latents"))
    config_path = os.path.join(out_dir, "config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config, f, allow_unicode=True)

    subprocess.run([sys.executable, os.path.join(HERE, "edit_entry.py"), config_path], check=True, cwd=CODE_DIR)

    metrics = evaluate(frames_dir(), os.path.join(out_dir, "img_ode"), prompt)
    with open(os.path.join(out_dir, "runtime.json")) as f:
        metrics.update(json.load(f))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    """
    前処理と全条件の編集・評価を実行する．

    Returns:
        None
    """
    run_preprocess()
    grid = list(itertools.product(PROMPTS, PNP_PARAMS, SEEDS))
    for prompt, (attn_t, f_t, gs), seed in tqdm(grid, desc="edit", leave=False):
        metrics = run_edit(prompt, attn_t, f_t, gs, seed)
        if metrics is not None:
            print(f"[RESULT] {prompt} attn={attn_t} f={f_t} gs={gs} seed={seed}: {metrics}")


if __name__ == "__main__":
    main()
