"""
1条件分の IP-FaceDiff 編集を別プロセスで実行するためのエントリポイント．

GPU メモリを条件ごとに確実に解放するため，run.py から subprocess として呼び出される．
実行時間と最大 VRAM 使用量を `{output_path}/runtime.json` に保存する．

使用例:
    python edit_entry.py path/to/config.yaml
"""
import json
import os
import sys
import time

# 11GB 級 GPU では CUDA メモリの断片化で VRAM が溢れ大幅に低速化するため，拡張可能セグメントを有効化する
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("IPFD_VAE_BATCH_SIZE", "4")  # VAE デコードのバッチサイズ (結果には影響しない)

import torch
import yaml

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "IP-FaceDiff", "code", "code"))
sys.path.insert(0, CODE_DIR)

import edit_video  # noqa: E402  (CODE_DIR を sys.path に追加した後に import する)


def main(config_path):
    """
    設定ファイルを読み込み，IP-FaceDiff (TokenFlow + PnP) による動画編集を実行する．

    Args:
        config_path (str): edit_video.py 形式の YAML 設定ファイルのパス．

    Returns:
        None
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)
    os.makedirs(config["output_path"], exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    edit_video.run(config)
    runtime = {
        "edit_seconds": time.time() - start,
        "max_vram_allocated_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
        "max_vram_reserved_gb": torch.cuda.max_memory_reserved() / 1024 ** 3,
    }
    with open(os.path.join(config["output_path"], "runtime.json"), "w") as f:
        json.dump(runtime, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1])
