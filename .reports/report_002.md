# Report 002：IP-FaceDiff の推論ノートブックの作成

## 1. 概要

report_001 で整備した IP-FaceDiff の推論処理を，Jupyter Notebook 上で段階ごとに実行・確認できる `programs/ex001_ipfacediff_woman_running/inference.ipynb` として作成した．
`run.py` は全条件を subprocess で一括実行するのに対し，本ノートブックは1条件の推論を，`preprocess.py` と `edit_video.py` の関数をセル内で直接呼び出して実行し，各段階の結果をその場で表示する．
作成したノートブックを新しい編集プロンプト "a woman running, with red hair" で実行し，最後のセルまでエラーなく完了することを確認した．

## 2. ノートブックの構成

| セクション | 内容 |
| :--- | :--- |
| 1. 設定 | 入力動画，反転プロンプト，フレーム数，編集プロンプト，PnP の注入率 (`PNP_ATTN_T`，`PNP_F_T`)，guidance scale，seed を変数で指定する．torch の import 前に `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` と `IPFD_VAE_BATCH_SIZE=4` を設定する |
| 2. 前処理 | `util.save_video_frames` でフレームに分解し，`preprocess.prep` で DDIM 反転を行う．同じ動画と設定の `inverted.mp4` があれば再利用する．入力フレームと反転後の再構成フレームを並べて表示する |
| 3. 編集 | `edit_video.run(config)` で編集を実行し，実行時間と最大 VRAM を `runtime.json` に保存する．同条件の `metrics.json` があり `SKIP_IF_EXISTS=True` の場合はスキップする |
| 4. 結果の表示と評価 | 入力と編集後のフレームを並べて表示し，編集後の mp4 を埋め込み再生する．`evaluate.py` で評価値を計算し `metrics.json` に保存する |

結果の保存先は `run.py` と同じ `outputs/ex001_ipfacediff_woman_running/{プロンプト}/attn{a}_f{f}_gs{g}/{seed}/` であるため，`visualize_result.ipynb` で他の条件と合わせて可視化できる．
`preprocess.prep` はスクリプトとして実行した場合にのみ定義されるモジュール変数 `device` を参照するため，ノートブックでは `preprocess.device = "cuda:0"` を設定してから呼び出している．
GPU メモリの解放のため，前処理，編集，評価の後に `gc.collect()` と `torch.cuda.empty_cache()` を実行している．

## 3. 動作確認

### 3.1 条件

前処理は report_001 で作成済みの潜在変数 (40 フレーム，DDIM 反転 500 ステップ) を再利用した．
編集プロンプトは "a woman running, with red hair"，注入率は ($` \tau_{\mathrm{attn}}, \tau_{f} `$) = (0.3, 0.5)，guidance scale は 7.5，seed は 0 とした．
その他の条件は report_001 と同一である．

### 3.2 結果

![red hair](../outputs/ex001_ipfacediff_woman_running/a_woman_running__with_red_hair/attn0.3_f0.5_gs7.5/0/notebook_frames.png)

| 指標 | 値 |
| :---: | :---: |
| clip_text_edit / clip_text_input | 0.248 / 0.196 |
| clip_image_sim | 0.774 |
| PSNR [dB] | 21.48 |
| temporal_diff_edit / temporal_diff_input | 0.0378 / 0.0378 |
| 編集時間 [秒] | 268 |
| 最大 VRAM 割当量 / 予約量 [GB] | 5.54 / 6.18 |

髪は全フレームで一貫して赤みを帯びた色に変化し，`clip_text_edit` は入力の 0.196 から 0.248 に上昇した．
この上昇幅 0.052 は，report_001 の同じ注入率での blonde hair の上昇幅 0.028 (2 seed 平均) より大きい．
一方で，ベストや上着も赤みを帯びており，編集が髪以外の領域にも漏れている．
背景の建物や空が崩れる傾向は，report_001 の (0.3, 0.5) の条件と同様である．
隣接フレーム間の差分は入力と同等であり，時間的な一貫性は保たれている．
編集時間は report_001 の `run.py` の約 203 秒に対して 268 秒であった．
ノートブックのカーネル上で実行したことによる差と考えられるが，原因の切り分けは行っていない．

## 4. 未解決の論点と次に検討すべき作業

- 色の編集が髪以外 (衣服) に漏れる問題がある．マスクによる編集領域の限定や，注入率の中間値 ((0.4, 0.65) 等) での比較が候補である．
- ノートブックでの編集時間が `run.py` より約 30% 長かった原因は未調査である．
- report_001 の未解決の論点 (著者の再学習済みの重みが非公開，顔が大きく写った動画での検証，同一性の評価指標の未導入) は引き続き残っている．

## 5. 成果物

| 種類 | パス |
| :--- | :--- |
| 推論ノートブック (実行済み) | `programs/ex001_ipfacediff_woman_running/inference.ipynb` |
| 編集結果 | `outputs/ex001_ipfacediff_woman_running/a_woman_running__with_red_hair/attn0.3_f0.5_gs7.5/0/` |
| 更新した可視化 | `visualize_result.ipynb`，`outputs/ex001_ipfacediff_woman_running/*.png`，`summary.csv` |
| 更新した説明 | `document.md` (ノートブックの配置と実行方法を追記) |
