# Embedding-Level Cross-Lingual Speaker Verification
[English](README.md) | [中文](README_中文.md) | [日本語](README_日本語.md)

## 1. 研究概要
本リポジトリは **Statistical Modeling and Metric Learning for Embedding-Level Cross-Lingual Adaptation in Speaker Verification** に対応する。中国語音声で事前学習した話者エンコーダを固定し、英語 SITW の埋め込み空間で統計的手法・距離学習・スコア融合を比較する。論文の EER を固定値として出力・検証する機能は設けない。

## 2. 全体構成と利用方法
**推奨：抽出済み24個の Embedding と公式 Eval プロトコルを使用する。** Baseline と実験1–7を実施できる。必要に応じて、SITW 音声と公開済み6種類のモデルから埋め込みを再抽出する。さらに CN-Celeb の原データからエンコーダを学習することもできる。すべて `run.py` に接続する。

`音声 → MFCC/FBank → 固定 Encoder → 192次元埋め込み → 適応 → スコア → EER/minDCF`。学習・設定選択には Dev を用い、Eval は最終評価のみに使用する。

## 3. リポジトリ構成

```text
repository/
├── run.py
├── data/
│   ├── SITW_Dev_Labels.csv
│   ├── SITW_Embeddings/01_MFCC_FBank/  # optional custom path
│   ├── SITW_Eval_Protocol/             # optional custom path
│   └── manifests/                     # generated
├── preprocessing/
│   ├── prepare_sitw.py
│   ├── extract_all.py
│   └── sitw_embedding_utils.py
├── src/prepare_data.py, pretrain.py, extract_embeddings.py
├── speakerlab/                        # encoder/training implementation
├── experiments/                       # adaptation and evaluation
│   ├── audio/                         # original notebook-derived scripts
│   └── run_paper.py, paper_backend.py, paper_tables.py
├── pretrained/                        # optional Release files (local)
├── results/run_v2/                    # generated metrics and models
└── tests/
```
主実験は音声推論、CKPT、YAML に依存しない。`experiments/audio/` には元の Notebook 由来の処理と Colab 用コードを保存している。通常は移植した preprocessing の入口を使用する。

V3 の既定パスは変更していない。埋め込み `D:/SITW_Embeddings_v2`、公式プロトコル `D:/eval`、作業用 `D:/SITW_WORK_v2`、出力 `results/run_v2`。別の環境では `--embeddings`、`--protocol`、`--work`、`--out` を指定する（第22節）。既存データを移動する必要はない。

## 4. 実行環境
Conda Python 3.10 を推奨。CUDA に適合する PyTorch と torchaudio を先にインストールする。埋め込み実験は CPU でも可能だが時間を要する。従来の Windows 環境は PyTorch 2.4.1。以下のコマンドはプロジェクト直下で実行する。
```bash
git clone https://github.com/1940456253/Embedding-Level-Cross-Lingual-Speaker-Verification.git
cd Embedding-Level-Cross-Lingual-Speaker-Verification
conda create -n sitw-adapt python=3.10 -y
conda activate sitw-adapt
# Install matching torch and torchaudio first; see https://pytorch.org/get-started/locally/
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests
```
同梱の SpeakerLab 実装を用いるため別途 3D-Speaker 全体を導入する必要はない。元の NPZ は pickle オブジェクトを含む場合があるため、信頼できるデータのみ使用する。

最初に PyTorch 公式の案内に従い、CPU/CUDA に適合する torch と torchaudio を導入する。動作確認時の PyTorch は2.4.1であり、requirements.txt には対応する2.4.1の組を記載する。SITW 音声処理には soundfile が必要である。対象環境を有効化してからインストールする。旧 Colab 用コードでは IPython、psutil も必要となる場合があるが、推奨のローカル実行には不要である。

## 5. データセットの準備
CN-Celeb：[公式サイト](https://www.cnceleb.org/dataset)、[OpenSLR 82](https://www.openslr.org/82/)。必要な学習セットを取得し、分割 tar.gz は aa/ab/ac の順に結合して展開し、公式チェックサムを確認する。SITW：[SRI の紹介ページ](https://www.sri.com/publication/speech-natural-language-pubs/the-speakers-in-the-wild-sitw-speaker-recognition-database/)、[原論文](https://www.isca-archive.org/interspeech_2016/mclaren16_interspeech.html)。正規の提供元から Dev/Eval 音声とメタデータを入手する。現時点で有効な公開直リンクは未確認。論文の CN-Celeb2 という記載と YAML の2793クラス、公式 CN-Celeb2 の約2000人には差があるため、厳密な事前学習再現には元の学習 CSV の確認が必要。
```text
data/SITW/
├── dev/audio/*.flac
├── dev/keys/...
├── eval/audio/*.flac
├── eval/lists/enroll-core.lst
├── eval/lists/trial-core-core.lst
└── eval/keys/core-core.lst
```
事前学習を行う場合、話者別ディレクトリを入力し、階層に応じて `--speaker-depth` を指定する。評価データを学習に混入させない。
```bash
python src/prepare_data.py cn2 --audio-root data/CN-Celeb2/data --speaker-depth 1 --output data/manifests/cn2_train.csv
python src/prepare_data.py verify --manifest data/manifests/cn2_train.csv --split cn2
```


## 6. 音響特徴量
公開 YAML は16 kHz、80次元 Kaldi 互換 MFCC/FBank、時間平均正規化を指定する。Encoder の出力は192次元。源ドメイン学習は3秒のランダム切り出しまたはゼロパディングを用いる。`speakerlab/process/processor.py` と外部 YAML を参照。

## 7. 話者エンコーダの学習
V3 の学習起動スクリプトおよび入力検証は2793種類の話者 ID を要求する。厳密な学習データ構成は元の学習リストで確認する必要があり、CN-Celeb2 単独で2793話者とみなしてはならない。事前学習の全工程は未検証である。ダウンロードした YAML のローカルコピーでデータ・出力パス、拡張用データ、DataLoader の設定を確認する。起動スクリプトが上書きするのは学習 CSV と実験ディレクトリのみである。

```bash
python src/pretrain.py --encoder ecapa --feature mfcc --config "pretrained/Cnceleb2_Pretrained_model/ecapa/mfcc_ecapa_test_10epoch/MFCC+Ecapa_config.yaml" --train-csv data/manifests/cn2_train.csv --exp-dir work/pretrain/ecapa_mfcc --gpu 0
```

## 8. 事前学習済みモデル
既存の [Pretrained Release](https://github.com/1940456253/Embedding-Level-Cross-Lingual-Speaker-Verification/releases/tag/Pretrained) から6組の CKPT/YAML を取得し、`pretrained/` に展開する。本改訂では既存 Release を変更しない。次の接頭辞の `_config.yaml` と `_model.ckpt` を再帰検索し、それぞれ一つだけ配置する。

| Encoder | MFCC YAML / CKPT prefix | FBank YAML / CKPT prefix |
|---|---|---|
| ECAPA-TDNN | `MFCC+Ecapa` | `Fbank+Ecapa` |
| Res2Net | `MFCC+Res2net` | `Fbank+Res2net` |
| X-Vector | `MFCC+TDNN` | `Fbank+TDNN` |
実際の6組の重みを読み込み、合成入力で有限な192次元出力を確認済み。実音声での全件比較は未実施。

## 9. SITW データ準備と埋め込み抽出
`data/SITW_Dev_Labels.csv` は元の `train_npy.csv` から重複を除いて得た発話 ID と話者ラベルの対応表であり、元の順序を保持する。推定ラベルや音声自体ではない。公開許可が必要で、正規に取得した元 CSV でも代替可能。seed42 の分割と seed20260705 の抽出、検証用各話者最大6発話を再現し、Eval 全2883発話を含める。NPY は任意の音声キャッシュである。

6組を抽出する。30秒窓・30秒ホップ、残り2秒以上で末尾合わせ、未正規化チャンク平均後 L2 正規化。ECAPA Dev 選択時は短音声をパディングせず、最終抽出および Res2Net/X-Vector はゼロパディングする。ストリーミング移植版はデコード・バッチ処理の違いがあり得る。元 Notebook 由来コードは `experiments/audio/` にあるが、最初の生データ準備スクリプトは未入手。全量抽出は未検証である。

以下は追加モジュールのみを使い、run.py を変更しない。Dev のみの準備には Eval 音声は不要である。`--labels` に正規に取得した元の `train_npy.csv`、または元の順序を保った `ID,spk` CSV を指定できる。ファイル名から話者を推定しない。NPY 変換は音声ファイルを生成して Dev リストのパスを更新し、元音声を変更しない。抽出ごとに新規出力先を用いる。Dev のみは `--dev-only`（18 NPZ）、全24個を生成する場合は先に Dev/Eval の両方を準備する。Dev のみを更新した後は全データ準備を再実行してから全抽出を行う。

```bash
python preprocessing/prepare_sitw.py --sitw "C:/Speech_Data/sitw" --dev-only
python preprocessing/prepare_sitw.py --sitw "C:/Speech_Data/sitw"
# Optional alternative: Dev waveform conversion (updates the Dev CSV paths)
python preprocessing/prepare_sitw.py --sitw "C:/Speech_Data/sitw" --dev-only --npy-dir "C:/Speech_Data/sitw/dev_npy/audio"
# Optional alternative (replace the path; run instead of the preceding preparation commands)
python preprocessing/prepare_sitw.py --sitw "C:/Speech_Data/sitw" --labels "path/to/authorized/train_npy.csv" --out data/manifests
# Full extraction: all six systems, all four splits
python preprocessing/extract_all.py --models "D:/Cnceleb.T_Pretrained_model" --manifests data/manifests --device cuda --out data/SITW_Embeddings
# Dev only (18 NPZ)
python preprocessing/extract_all.py --models "D:/Cnceleb.T_Pretrained_model" --dev-only --device cuda --out data/SITW_Dev_Embeddings
# One system (use a fresh output directory)
python preprocessing/extract_all.py --models "D:/Cnceleb.T_Pretrained_model" --encoder ECAPA-TDNN --feature MFCC --device cuda --out data/SITW_ECAPA_MFCC
```

## 10. 抽出済み Embedding（推奨）
抽出済み24個の NPZ は許諾確認後、管理者が別途公開する。具体的なファイル名・ダウンロード URL は未確定のため記載しない。既定の `D:/SITW_Embeddings_v2` に展開するか、別のルートを `--embeddings` で指定する（第22節）。

| データ | 形状 | 話者数 | 用途 |
|---|---:|---:|---|
| Dev Train | 992×192 | 60 | 学習 |
| Dev Validation | 354×192 | 59 | 選択 |
| Dev All | 1958×192 | 119 | 最終学習 |
| Eval | 2883×192 | — | 評価 |


```text
SITW_Embeddings_v2/01_MFCC_FBank/
├── ECAPA-TDNN/{MFCC,FBank}/
├── Res2Net/{MFCC,FBank}/
└── X-Vector/{MFCC,FBank}/
# Example: ECAPA-TDNN/MFCC/
# ECAPA-TDNN_MFCC_Dev_Train.npz
# ECAPA-TDNN_MFCC_Dev_Validation.npz
# ECAPA-TDNN_MFCC_Dev_All.npz
# ECAPA-TDNN_MFCC_Eval.npz
```
残る612発話は Dev All に含まれる。元の形式は Dev 部分集合・ECAPA Dev All が `embs,spks,paths`、ECAPA Eval が `embs,utt_ids`、その他最終キャッシュが `embeddings,labels_or_ids`。ID で公式プロトコルに対応付ける。

## 11. 公式評価プロトコル
正規に入手した SITW Eval から次の3ファイルを配置する。推奨ルートでは音声不要。Core-Core は721,788試行（Target 3,658、Non-target 718,130）。登録モデル対応、ペア、正解ラベルを用い、ペア集合を検証して Key 順で評価する。
```text
eval/  # D:/eval by default
├── lists/enroll-core.lst
├── lists/trial-core-core.lst
└── keys/core-core.lst
```
自分で取得した SITW には `--protocol data/SITW/eval` を指定できる。公式リストと Embedding の再配布には許可が必要。

正規に取得した SITW Eval の公式配布物から3ファイルを用意する。既定は `D:/eval`。別の場所は `--protocol` で指定する（例 `--protocol "C:/Speech_Data/sitw/eval"`）。高速再現には元音声は不要である。

## 12. Baseline 評価
入力を確認し、余弦類似度と Dev All に基づく埋め込み標準化（標準偏差下限1e-5）を評価する。Adapter 学習は不要。出力 `results/run_v2/baseline/independent_scores_metrics.csv`。
```bash
python run.py --stage check
python run.py --stage baseline --device auto
```

以下のコマンドは元の Windows 既定パスを使用する。別の環境では第22節の明示的なパス指定を用いる。同一実験では work/out を統一し、入力を変更する場合は新規ディレクトリを使用する。

## 13. 実験1：単独手法
Dev Train で LDA/PLDA を学習し、Validation で設定選択、Dev All で再学習、Eval で評価。SupCon と Triplet を学習する。元 SupCon の最終 epoch（MFCC/FBank）は ECAPA 4/9、Res2Net 8/4、X-Vector 7/9。LDA 正則化 .001/.01/.05/.1/.25/.5、PLDA 16/32/48次元、正則化 .01/.05/.1、EM 30回。Triplet margin .1/.3/.5、seed1234/2027/3407、10 epoch。`paper_backend.py`、`bao_sitw_losses.py`、`bao_sitw_combinations.py`。出力 `all6_backend_eval.csv`、`combinations_v5_losses/V_Triplet_all6_eval.csv`。


```bash
python run.py --stage paper --experiments 1 --device cuda
```


## 14. 実験2：手法の組合せ
LDA→PLDA の逐次処理、LDA/PLDA/SupCon/Triplet の直接・標準化スコア融合、非適応スコア対照を比較。設定選択は Dev。A/I/G/M/N/V/R119、`bao_sitw_next.py`、`bao_sitw_complete.py`、`bao_sitw_control.py`。出力 `combinations_v1/`、`combinations_v2/`、`combinations_v3/`、`combinations_v5_baseline_control/`。


```bash
python run.py --stage paper --experiments 2 --device cuda
```


## 15. 実験3：少数話者
元の `F_subsets.json` に基づく10/20/40話者、3種の subset seed1234/2027/3407、別の59話者検証セット。各手法54条件。Adapter steps 0–100（10刻み）と200–1000（100刻み）、全119話者と比較。`bao_sitw_complete.py`、`bao_sitw_final.py`、`bao_sitw_control.py`、O/P/AC/R CSV。計算時間が長い。


```bash
python run.py --stage paper --experiments 3 --device cuda
```


## 16. 実験4：Adapter 構造
Residual MLP（192→384→192）、Plain MLP、GLU、Residual GLU と統計スコア融合を比較。`bao_sitw_architecture.py`、`bao_sitw_next.py`。出力 `combinations_v4_plain_mlp/Q_architecture_comparison.csv` と K/L 表。構造変更時は新しい出力先を用いる。


```bash
python run.py --stage paper --experiments 4 --device cuda
```


## 17. 実験5：損失関数
CE、AMSoftmax、AAMSoftmax、Triplet、GE2E、AngularProto、LogisticAL、AlternatingCE、SupCon、元 SupCon を比較。Dev で学習・選択する。`bao_sitw_losses.py` の GRID、SEEDS、EPOCHS=10、FINAL_SEED=1234。単独、LDA 融合、LDA+PLDA 融合を評価。`combinations_v5_losses/*_all6_eval.csv`、選択 JSON、学習軌跡、重みを出力。


```bash
python run.py --stage paper --experiments 5 --device cuda
```


## 18. 実験6：追加の融合
Z-score+SupCon、標準化と重み選択の融合、PLDA+SupCon/Triplet、LDA+PLDA+SupCon+Triplet を比較。元の設定に従い Dev のスコア尺度、等重み、0.1刻みの探索を使用。G/H/M/N/AF と依存する損失実験。`bao_sitw_next.py`、`bao_sitw_complete.py`、`bao_sitw_final.py`、`combinations_v6_final/AF_all6_eval.csv` 等。


```bash
python run.py --stage paper --experiments 6 --device cuda
```


## 19. 実験7：NPLDA
対象ドメインのみで学習する neural PLDA の変形であり、外部 NPLDA 論文の厳密な再現ではない。Dev EER または minDCF で選択し、LDA と距離学習との融合を評価。`bao_sitw_losses.py` の slope 2/10、anchor 0/.05。AB/AG と依存損失実験。出力 `combinations_v5_losses/AB_NPLDA_all6_eval.csv`、`combinations_v6_final/AG_all6_eval.csv`。


```bash
python run.py --stage paper --experiments 7 --device cuda
```


## 20. 評価指標
EER (%) は ROC 上で FPR と FNR が最も近い点での平均を100倍した値（元実装は補間なし）。正規化 minDCF は P(target)=0.01、等コストで min(FNR+99FPR)。`bao_sitw_audit.py::metrics`。埋め込み標準化とスコア標準化は区別する。両指標は小さいほど良いが順位は一致しない場合がある。

## 21. 出力と再開
`D:/SITW_WORK_v2` は入力コピーと自分で算出したスコアキャッシュ。`results/run_v2/independent_scores_metrics.csv` と `*_final_adapter.pt` を生成する。`results/run_v2/paper/` に CSV/JSON/NPZ/PT、`paper_completion/experiment_N.json`、`paper_tables/`、`paper_results.zip`（CSV/JSON）を保存する。完了マーカーと結果を併せて確認する。未完了の場合は表が部分的になる。同じ work/out/device で再開し、設定変更時は両方新規にする。元のスコアは不要。全実験を実行するには：
```bash
python run.py --stage paper --experiments 1 2 3 4 5 6 7 --device cuda
```


## 22. 独自データと設定
外部ディレクトリを指定できる。以下は Windows の例。同じ実行内で統一する。現実装は元の SITW サイズ、公式試行、192次元、固定少数話者集合を検査する。同じプロトコルで独自に抽出した埋め込みを利用可能。別データセットには検査や少数話者生成処理の変更が必要。パラメータ探索を変更する場合は新規 work/out を指定する。
```bash
python run.py --stage check --embeddings "D:/SITW_Embeddings_v2" --protocol "D:/eval" --work "D:/SITW_WORK_public" --out results/run_public
python run.py --stage paper --experiments 1 2 3 4 5 6 7 --device cuda --embeddings "D:/SITW_Embeddings_v2" --protocol "D:/eval" --work "D:/SITW_WORK_public" --out results/run_public
```

```bash
# Example with user-chosen local paths (Windows / Linux)
python run.py --stage check --embeddings data/SITW_Embeddings --protocol data/SITW_Eval_Protocol --work work/public --out results/public
python run.py --stage baseline --device auto --embeddings data/SITW_Embeddings --protocol data/SITW_Eval_Protocol --work work/public --out results/public
python run.py --stage paper --experiments 1 2 3 4 5 6 7 --device cuda --embeddings data/SITW_Embeddings --protocol data/SITW_Eval_Protocol --work work/public --out results/public
```

## 23. トラブル対処と検証状況
LST 不足：`--protocol` を確認。NPZ 不足：ルートと命名を確認。`numpy._core`：信頼済みオブジェクト配列の互換処理を入口に実装。CUDA 不可：`--device cpu`。キャッシュ不一致：新規 work/out。重み不足：外部 YAML/CKPT を確認。

`soundfile` 不足時は有効化した環境で `python -m pip install soundfile` を実行する。`torchaudio` 不足時は torch とバージョンおよび CPU/CUDA ビルドを合わせる（第4節）。torch のみを更新しない。

検証状況：Windows で V3 の Baseline と実験1–7が実行完了し、主要結果を抜き取り確認した（全論文表の照合ではない）。追加機能では Dev 1958件、Eval 2883件の読み込み、Dev 992/354/1958件のリスト作成、Dev 全音声の NPY 変換、実音声による ECAPA-TDNN/MFCC の小規模抽出（4 NPZ）を確認した。6条件すべての全量抽出と事前学習全工程は未検証であり、再抽出した埋め込みの厳密な数値一致は保証しない。追加コードは元 Notebook の処理を移植したものである。

## 24. 引用・謝辞・データ利用条件
本研究（出版後に書誌情報を追加）、CN-Celeb、McLaren ら *The Speakers in the Wild (SITW) Speaker Recognition Database*, Interspeech 2016、[3D-Speaker](https://github.com/alibaba-damo-academy/3D-Speaker) を引用する。元の著作権表記を保持する。公開前に Embedding、`SITW_Dev_Labels.csv`、公式プロトコル、話者部分集合の再配布許可を確認する。本コードアーカイブに音声、重み、公式プロトコルは含まない。第三者コードの新たなライセンスを推定しない。
