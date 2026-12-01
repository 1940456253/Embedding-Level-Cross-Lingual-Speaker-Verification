# 話者照合の埋め込みレベルにおける言語間適応

言語：[English](./README.md) | [中文](./README_中文.md) | **日本語**

本プロジェクトは *Statistical Modeling and Metric Learning for Embedding-Level Cross-Lingual Adaptation in Speaker Verification* の CN-Celeb2 → SITW 実験を対象とします。特徴は MFCC/FBank、エンコーダは ECAPA-TDNN/Res2Net/X-Vector のみです。PyCharm でプロジェクトのルートを開き、作業ディレクトリをルートに設定して `src/` のスクリプトを実行できます。

## 環境と入力

従来の話者モデルと同じ Python/PyTorch 環境を使用します。CPU/CUDA 環境に合う `torch` と `torchaudio` を先に導入し、`pip install -r requirements.txt` を実行してください。事前学習には CUDA GPU が必要です。**音声、重み、埋め込み、過去の実験結果は同梱しません。** 6 組の重みは GitHub Releases で別途配布する予定です。現時点では `checkpoints/` は空です。

音声は 16 kHz とし、CSV の `path` には自分の環境の絶対パスを指定してください。

| ファイル | 必須列 | 内容 |
| --- | --- | --- |
| `data/cn2_train.csv` | `ID,path,spk` | CN-Celeb2 学習用、2,793 話者 |
| `data/sitw_dev.csv` | `ID,path,spk` | 話者ラベル付き SITW Dev |
| `data/sitw_eval.csv` | `ID,path` | SITW Eval；`ID` は公式リスト中の音声ファイル名の stem |
| `enroll-core.lst`, `core-core.lst` | 公式 SITW プロトコル | 登録音声と照合試行 |

SITW Dev の話者ラベルはファイル名から推測しません。使用許諾のある正しいラベルを用意してください。論文の Dev は 119 話者・1,958 発話であり、別のデータでは論文と同じ数値にはなりません。Eval のラベルは最終評価にのみ使用します。

## 実行手順

1. 最初に三つの CSV を生成します。CN-Celeb2 は `音声ルート/話者ID/.../音声.wav` を想定し、必要に応じて `--speaker-depth` を変更します。SITW Dev は先生の `train_npy.csv`（`spk,path` 列）と対応する NPY 音声、または `utt2spk` と正規に取得した Dev WAV/FLAC を使います。SITW Eval は公式 core-core リストと音声から作成します。

```bash
python src/prepare_data.py cn2 --audio-root CN2_AUDIO_ROOT --output data/cn2_train.csv
python src/prepare_data.py sitw-dev --audio-root SITW_DEV_AUDIO_ROOT --labels TRAIN_NPY_CSV_OR_UTT2SPK --output data/sitw_dev.csv
python src/prepare_data.py sitw-eval --audio-root SITW_EVAL_AUDIO_ROOT --enroll-list SITW_EVAL/lists/enroll-core.lst --trial-key SITW_EVAL/keys/core-core.lst --output data/sitw_eval.csv
python src/prepare_data.py verify --split cn2 --manifest data/cn2_train.csv
python src/prepare_data.py verify --split dev --manifest data/sitw_dev.csv
python src/prepare_data.py verify --split eval --manifest data/sitw_eval.csv
```

2. GitHub Releases から各 `embedding_model.ckpt` を取得します。ゼロから学習する場合は 6 条件の各組について次を実行します（例：ECAPA + FBank）。

```bash
python src/pretrain.py --encoder ecapa --feature fbank --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/ecapa_fbank --gpu 0
```

3. 同じ重みで Dev と Eval の埋め込みを別々に抽出します。`ecapa`/`res2net`/`xvector` と `mfcc`/`fbank` を組み合わせ、6 条件すべてで実施します。

```bash
python src/extract_embeddings.py --encoder ecapa --feature fbank --checkpoint checkpoints/ecapa_fbank/embedding_model.ckpt --split dev --manifest data/sitw_dev.csv --output outputs/embeddings/ecapa_fbank_dev.npz
python src/extract_embeddings.py --encoder ecapa --feature fbank --checkpoint checkpoints/ecapa_fbank/embedding_model.ckpt --split eval --manifest data/sitw_eval.csv --output outputs/embeddings/ecapa_fbank_eval.npz
```

発話を 30 秒ごとに分割し、短い音声はゼロ埋めします。残りが 2 秒以上なら末尾に合わせた追加チャンクを使用し、チャンクの生埋め込みを平均します。

4. 適応と公式 SITW Eval core-core の評価を実施します。

```bash
python src/adapt.py --embedding-root outputs/embeddings --enroll-list SITW_EVAL/lists/enroll-core.lst --trial-key SITW_EVAL/keys/core-core.lst --output outputs/adaptation
```

まず `--encoder ecapa --feature fbank --max-epochs 1` で 1 条件のみ確認できます。LDA、PLDA、教師あり対照学習、トリプレット損失による適応、スコア平均を実行し、選択設定・スコア・EER・MinDCF・アダプタの重みを保存します。

## 再現性の範囲

ローカルの実行経路は論文の**主要手法**を対象とし、アーキテクチャ、損失、少数話者などの 7 種類の詳細な追加実験を完全再現するものではありません。元の Colab コードは既存キャッシュと固定パスに依存します。実データ・6 組の重み・PyTorch 実行環境がないため、音声から最終結果までの数値一致は未検証です。公開前に上流コード、重みの再配布許諾、データの利用条件を確認してください。

## 最初から実行する場合：正確な順番

PyCharm ではこのフォルダをプロジェクトとして開き、適合する `torch` と `torchaudio` を入れた Python インタープリタを設定します。各 `src/*.py` の**作業ディレクトリはプロジェクトのルート**とし、以下のコマンドのスクリプト名以降を実行パラメータに貼り付けてください。最初に `pip install -r requirements.txt` を実行します。`PATH_...` は自分のファイルパスに置換します。空白を含むパスは引用符で囲んでください。

**手順 1：三つの CSV を生成・確認する。** CN-Celeb2、SITW Dev、SITW Eval を取得・展開します。SITW Dev には正しい話者ラベルが必要です。先生の実験で使った `train_npy.csv`（`spk,path`）または `utt2spk` を指定します。同じ発話の重複行はまとめます。Dev NPY にサンプルレートのメタデータはないため、元のデータが 16 kHz であることを確認してください。Eval は公式リストが参照する発話を自動で集めます。話者ラベルを音声ファイル名から推測することはありません。

```bash
python src/prepare_data.py cn2 --audio-root PATH_CN2_AUDIO --output data/cn2_train.csv
python src/prepare_data.py sitw-dev --audio-root PATH_SITW_DEV_AUDIO --labels PATH_TRAIN_NPY_CSV_OR_UTT2SPK --output data/sitw_dev.csv
python src/prepare_data.py sitw-eval --audio-root PATH_SITW_EVAL_AUDIO --enroll-list PATH_SITW_EVAL/lists/enroll-core.lst --trial-key PATH_SITW_EVAL/keys/core-core.lst --output data/sitw_eval.csv
python src/prepare_data.py verify --split cn2 --manifest data/cn2_train.csv
python src/prepare_data.py verify --split dev --manifest data/sitw_dev.csv
python src/prepare_data.py verify --split eval --manifest data/sitw_eval.csv
```

CN-Celeb2 は 2,793 話者であることを確認します。話者 ID が第 1 階層でない場合は `--speaker-depth 2` などを指定します。CN-Celeb2 の音声は任意の事前学習に使い、**CN-Celeb2 の埋め込みを別途抽出する必要はありません**。適応では SITW Dev/Eval の埋め込みを使用します。

**手順 2：6 組の事前学習済み重みを用意する。** GitHub Releases に重みが公開されている場合は、各 `embedding_model.ckpt` を `checkpoints/ecapa_mfcc/`、`ecapa_fbank/`、`res2net_mfcc/`、`res2net_fbank/`、`xvector_mfcc/`、`xvector_fbank/` に配置します。**この ZIP に重みはなく、現時点で Releases の公開も確認していません。** 重みがない場合は CUDA GPU 上で次の 6 コマンドを実行して事前学習します。

```bash
python src/pretrain.py --encoder ecapa --feature mfcc --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/ecapa_mfcc --gpu 0
python src/pretrain.py --encoder ecapa --feature fbank --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/ecapa_fbank --gpu 0
python src/pretrain.py --encoder res2net --feature mfcc --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/res2net_mfcc --gpu 0
python src/pretrain.py --encoder res2net --feature fbank --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/res2net_fbank --gpu 0
python src/pretrain.py --encoder xvector --feature mfcc --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/xvector_mfcc --gpu 0
python src/pretrain.py --encoder xvector --feature fbank --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/xvector_fbank --gpu 0
```

10 epoch 終了時のチェックポイントは通常 `outputs/pretrain/モデル_特徴/models/CKPT-EPOCH-10-00/embedding_model.ckpt` です。末尾が `00` 以外なら実際の `CKPT-EPOCH-10-*` を使用します。以下の `--checkpoint` を対応するファイルへ置換します。モデルや特徴が違う重みを流用しないでください。

**手順 3：12 個の SITW 埋め込みファイルを作る。** 下記は Releases から取得した重みを上記 `checkpoints/` に置いた場合のコマンドです。手順 2 で自分で学習した場合は `--checkpoint` だけ変更します。6 条件に対して Dev と Eval を一度ずつ、同じ重みを使って実行します。

```bash
python src/extract_embeddings.py --encoder ecapa --feature mfcc --checkpoint checkpoints/ecapa_mfcc/embedding_model.ckpt --split dev --manifest data/sitw_dev.csv --output outputs/embeddings/ecapa_mfcc_dev.npz
python src/extract_embeddings.py --encoder ecapa --feature mfcc --checkpoint checkpoints/ecapa_mfcc/embedding_model.ckpt --split eval --manifest data/sitw_eval.csv --output outputs/embeddings/ecapa_mfcc_eval.npz
python src/extract_embeddings.py --encoder ecapa --feature fbank --checkpoint checkpoints/ecapa_fbank/embedding_model.ckpt --split dev --manifest data/sitw_dev.csv --output outputs/embeddings/ecapa_fbank_dev.npz
python src/extract_embeddings.py --encoder ecapa --feature fbank --checkpoint checkpoints/ecapa_fbank/embedding_model.ckpt --split eval --manifest data/sitw_eval.csv --output outputs/embeddings/ecapa_fbank_eval.npz
python src/extract_embeddings.py --encoder res2net --feature mfcc --checkpoint checkpoints/res2net_mfcc/embedding_model.ckpt --split dev --manifest data/sitw_dev.csv --output outputs/embeddings/res2net_mfcc_dev.npz
python src/extract_embeddings.py --encoder res2net --feature mfcc --checkpoint checkpoints/res2net_mfcc/embedding_model.ckpt --split eval --manifest data/sitw_eval.csv --output outputs/embeddings/res2net_mfcc_eval.npz
python src/extract_embeddings.py --encoder res2net --feature fbank --checkpoint checkpoints/res2net_fbank/embedding_model.ckpt --split dev --manifest data/sitw_dev.csv --output outputs/embeddings/res2net_fbank_dev.npz
python src/extract_embeddings.py --encoder res2net --feature fbank --checkpoint checkpoints/res2net_fbank/embedding_model.ckpt --split eval --manifest data/sitw_eval.csv --output outputs/embeddings/res2net_fbank_eval.npz
python src/extract_embeddings.py --encoder xvector --feature mfcc --checkpoint checkpoints/xvector_mfcc/embedding_model.ckpt --split dev --manifest data/sitw_dev.csv --output outputs/embeddings/xvector_mfcc_dev.npz
python src/extract_embeddings.py --encoder xvector --feature mfcc --checkpoint checkpoints/xvector_mfcc/embedding_model.ckpt --split eval --manifest data/sitw_eval.csv --output outputs/embeddings/xvector_mfcc_eval.npz
python src/extract_embeddings.py --encoder xvector --feature fbank --checkpoint checkpoints/xvector_fbank/embedding_model.ckpt --split dev --manifest data/sitw_dev.csv --output outputs/embeddings/xvector_fbank_dev.npz
python src/extract_embeddings.py --encoder xvector --feature fbank --checkpoint checkpoints/xvector_fbank/embedding_model.ckpt --split eval --manifest data/sitw_eval.csv --output outputs/embeddings/xvector_fbank_eval.npz
```

`outputs/embeddings/` に 12 個の NPZ があることを確認します。Dev には話者ラベル、Eval には公式の発話 ID が含まれます。各ファイルの埋め込み次元は 192 です。

**手順 4：主要な適応手法を実行し、公式 Eval を評価する。** 12 個の NPZ が完成してから次を実行します。

```bash
python src/adapt.py --embedding-root outputs/embeddings --enroll-list PATH_SITW_EVAL/lists/enroll-core.lst --trial-key PATH_SITW_EVAL/keys/core-core.lst --output outputs/adaptation --max-epochs 10
```

簡易動作確認に限り `--encoder ecapa --feature fbank --max-epochs 1` を追加できます。ただし、この短縮設定は論文の結果には使用できません。通常実行では Dev の話者分離データで LDA/PLDA とアダプタの設定を選び、全 Dev で再学習した後、公式 Eval core-core のみに適用します。Eval のラベルで設定を選びません。

**手順 5：出力を確認する。** `outputs/adaptation/all6_metrics.csv` が 6 条件の総括表です。条件ごとに `_metrics.csv`、`_scores.npz`、`_selected.json`、`_supcon.pt`、`_triplet.pt` も保存されます。`Unadapted`、`LDA`、`PLDA`、`SUPCON`、`TRIPLET`、`LDA+SupCon`、`LDA+Triplet` の EER (%) と MinDCF を同条件内で比較します。LDA→PLDA、すべてのスコア組合せ、話者数・アダプタ構造・損失関数のアブレーション、NPLDA はこの入口に未実装であり、**論文の全 7 実験を再現したとは言えません**。
