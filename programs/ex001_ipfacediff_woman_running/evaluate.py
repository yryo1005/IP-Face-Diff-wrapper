"""
IP-FaceDiff の編集結果を定量評価するモジュール．

評価指標（いずれもフレーム平均）:
    - clip_text_edit    : 編集後フレームと編集プロンプトの CLIP 類似度（編集の反映度）
    - clip_text_input   : 入力フレームと編集プロンプトの CLIP 類似度（比較用の基準値）
    - clip_image_sim    : 入力フレームと編集後フレームの CLIP 画像特徴の類似度（内容・同一性の保持度の目安）
    - psnr_vs_input     : 入力フレームに対する編集後フレームの PSNR [dB]（構造保持の目安）
    - temporal_diff_edit  : 編集後の隣接フレーム間の平均絶対差（時間的な一貫性．小さいほどちらつきが少ない）
    - temporal_diff_input : 入力の隣接フレーム間の平均絶対差（比較用の基準値）
"""
import glob
import os

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

CLIP_NAME = "openai/clip-vit-base-patch32"


def load_frames(frames_dir, n_frames=None, size=(512, 512)):
    """
    ディレクトリ内の PNG フレームを読み込む．

    Args:
        frames_dir (str): `00000.png` 形式のフレームを含むディレクトリ．
        n_frames (int | None): 読み込む先頭フレーム数．None の場合は全て．
        size (tuple[int, int]): リサイズ後の (W, H)．

    Returns:
        np.ndarray: 形状 (T, H, W, 3)，値域 [0, 1] の float32 配列．
    """
    paths = sorted(glob.glob(os.path.join(frames_dir, "*.png")))
    if n_frames is not None:
        paths = paths[:n_frames]
    frames = [np.asarray(Image.open(p).convert("RGB").resize(size, Image.LANCZOS), dtype=np.float32) / 255.0
              for p in paths]
    return np.stack(frames)


def psnr(x, y):
    """
    2つの動画の PSNR をフレームごとに計算して平均する．

    Args:
        x (np.ndarray): 形状 (T, H, W, 3)，値域 [0, 1]．
        y (np.ndarray): 形状 (T, H, W, 3)，値域 [0, 1]．

    Returns:
        float: フレーム平均の PSNR [dB]．
    """
    mse = ((x - y) ** 2).reshape(len(x), -1).mean(axis=1)
    return float(np.mean(10 * np.log10(1.0 / np.maximum(mse, 1e-10))))


def temporal_diff(x):
    """
    隣接フレーム間の平均絶対差を計算する．

    Args:
        x (np.ndarray): 形状 (T, H, W, 3)，値域 [0, 1]．

    Returns:
        float: 隣接フレーム間の平均絶対差．
    """
    return float(np.abs(x[1:] - x[:-1]).mean())


@torch.no_grad()
def clip_scores(input_frames, edit_frames, prompt, device="cuda"):
    """
    CLIP を用いてテキスト・画像間および画像間の類似度を計算する．

    Args:
        input_frames (np.ndarray): 入力フレーム．形状 (T, H, W, 3)，値域 [0, 1]．
        edit_frames (np.ndarray): 編集後フレーム．形状 (T, H, W, 3)，値域 [0, 1]．
        prompt (str): 編集プロンプト．
        device (str): 計算に用いるデバイス．

    Returns:
        dict: `clip_text_edit`，`clip_text_input`，`clip_image_sim` をキーとする float の辞書．
    """
    model = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_NAME)

    def image_features(frames):
        images = [Image.fromarray((f * 255).astype(np.uint8)) for f in frames]
        inputs = processor(images=images, return_tensors="pt").to(device)
        feats = model.get_image_features(**inputs)
        return feats / feats.norm(dim=-1, keepdim=True)

    text_inputs = processor(text=[prompt], return_tensors="pt", padding=True).to(device)
    text_feat = model.get_text_features(**text_inputs)
    text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)

    feat_in = image_features(input_frames)
    feat_ed = image_features(edit_frames)
    return {
        "clip_text_edit": float((feat_ed @ text_feat.T).mean()),
        "clip_text_input": float((feat_in @ text_feat.T).mean()),
        "clip_image_sim": float((feat_in * feat_ed).sum(dim=-1).mean()),
    }


def evaluate(input_dir, edit_dir, prompt, device="cuda"):
    """
    入力フレームと編集後フレームから全評価指標を計算する．

    Args:
        input_dir (str): 入力フレームのディレクトリ．
        edit_dir (str): 編集後フレームのディレクトリ (edit_video.py の img_ode/)．
        prompt (str): 編集プロンプト．
        device (str): CLIP の計算に用いるデバイス．

    Returns:
        dict: 評価指標名をキー，値を float とする辞書．
    """
    edit_frames = load_frames(edit_dir)
    input_frames = load_frames(input_dir, n_frames=len(edit_frames))
    metrics = {
        "psnr_vs_input": psnr(input_frames, edit_frames),
        "temporal_diff_edit": temporal_diff(edit_frames),
        "temporal_diff_input": temporal_diff(input_frames),
    }
    metrics.update(clip_scores(input_frames, edit_frames, prompt, device))
    return metrics
