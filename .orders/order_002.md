# Order 002

## ユーザーの指示（原文）

```text
推論のプログラムをipynbで作って
```

## 解釈

- order_001 で整備した IP-FaceDiff の推論処理（入力動画のフレーム分解と DDIM 反転 → TokenFlow + PnP による編集 → 評価）を，Jupyter Notebook 上で対話的に実行できる形にする．
- `run.py` のように subprocess で呼び出すのではなく，ノートブックのセル内で `preprocess.py` と `edit_video.py` の関数を直接呼び出し，各段階の結果（入力フレーム，再構成，編集結果，評価値）をノートブック上に表示する．
- 入力動画，編集プロンプト，PnP の注入率，seed などはノートブック冒頭の変数で変更できるようにする．
- 前処理済みの潜在変数がある場合は再利用し，結果は order_001 と同じ `outputs/ex001_ipfacediff_woman_running/{プロンプト}/{注入率}/{seed}/` の規則で保存する（`visualize_result.ipynb` で一括して可視化できるようにするため）．
- 配置先は `programs/ex001_ipfacediff_woman_running/inference.ipynb` とし，実際に実行して動作を確認する．
