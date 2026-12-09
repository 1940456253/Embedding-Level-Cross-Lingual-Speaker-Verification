# Embedding-Level Cross-Lingual Speaker Verification

[English](README.md) | [简体中文](README_中文.md) | [日本語](README_日本語.md)

**Statistical Modeling and Metric Learning for Embedding-Level Cross-Lingual Adaptation in Speaker Verification**

## 1. 研究概要

本リポジトリは、話者照合における埋め込み空間での言語間ドメイン適応に関する研究の実装と実験用リソースを提供します。中国語の CN-Celeb.T 学習セットで事前学習した話者エンコーダを英語の Speakers in the Wild（SITW）コーパスに適用し、エンコーダのパラメータを固定したまま、6種類のエンコーダ・音響特徴量の組合せについて、統計的モデリング、距離学習アダプタ、スコア融合を評価します。

## 2. 全体構成とクイックスタート

**本リポジトリで提供する抽出済み話者埋め込みを使用する方法を推奨します。** 埋め込み空間での適応実験には、原音声の取得、エンコーダの再学習、事前学習済み重みの読み込みは不要です。第4節に従って環境を構築し、第11節の SITW Eval 公式プロトコル3ファイルを用意してください。

```text
音声 → MFCC / FBank → 固定した話者エンコーダ → 192次元埋め込み
     → 埋め込み空間での適応 → 照合スコア → EER / minDCF
```


| 利用方法 | 必要なリソース | 用途 |
|---|---|---|
| A. 埋め込み空間での適応（推奨） | 同梱 NPZ、公式 Eval プロトコル | Baseline・実験1–7 |
| B. 埋め込みの独自抽出 | 正規に取得した SITW 音声とラベル、6種類の CKPT/YAML | 原音声から埋め込みを生成 |
| C. ソースドメインでの学習 | CN-Celeb.T 学習データ、モデル設定、方法 B のリソース | エンコーダの新規学習 |

環境構築後、公式プロトコルを `data/SITW/eval/` に配置するか、実際のパスを `--protocol` で指定してください。リポジトリ直下で実行します。

```bash
python run.py --stage check --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
python run.py --stage baseline --device auto --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
python run.py --stage paper --experiments 1 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

本説明のコマンドは入出力パスを明示するため、特定のドライブ文字に依存しません。後続の実験でも作業・出力ディレクトリを統一してください。実験1–7の個別コマンドは第13–19節に示します。

## 3. リポジトリ構成


```text
.
├── SITW_Embeddings/
│   ├── 01_MFCC_FBank/          # 24 NPZ files used in this study
│   └── 02_AFSC_Extra/          # supplementary; not used in Experiments 1–7
├── data/
│   └── SITW_Dev_Labels.csv
├── preprocessing/
│   ├── prepare_sitw.py
│   ├── extract_all.py
│   └── sitw_embedding_utils.py
├── experiments/
│   ├── audio/
│   ├── F_subsets.json
│   ├── run_paper.py
│   ├── paper_backend.py
│   ├── paper_tables.py
│   └── bao_sitw_*.py
├── speakerlab/
├── src/
│   ├── prepare_data.py
│   ├── pretrain.py
│   ├── extract_embeddings.py
│   └── adapt.py
├── tests/
├── run.py
└── requirements.txt
```

主要なファイルを示しています。`preprocessing/` は SITW データ準備と埋め込み抽出、`speakerlab/` はエンコーダと学習処理、`experiments/` は適応および評価を担当します。`experiments/audio/` には Notebook を用いた音声抽出処理の実装が含まれます。ローカル環境では `preprocessing/` の利用を推奨します。実験の共通実行入口は `run.py` です。`work/`、`results/`、`data/manifests/` などは生成されるディレクトリであり、データリストは利用環境の音声パスに合わせて再生成してください。

## 4. 実行環境

Python 3.10 を推奨します。使用するデバイスに適した PyTorch と torchaudio の組合せを導入してください。依存関係ファイルでは両者を2.4.1に固定しています。以下は Conda と CUDA 12.1 対応ホイールを用いる例です。ハードウェアに応じて [PyTorch 公式インストールガイド](https://pytorch.org/get-started/previous-versions/) を参照してください。

```bash
git clone https://github.com/1940456253/Embedding-Level-Cross-Lingual-Speaker-Verification.git
cd Embedding-Level-Cross-Lingual-Speaker-Verification
conda create -n sitw-adapt python=3.10 -y
conda activate sitw-adapt
```

```bash
python -m pip install torch==2.4.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -c "import torch, torchaudio, soundfile; print(torch.__version__, torchaudio.__version__, torch.cuda.is_available())"
```

CPU のみを使用する場合、ホイールのインデックスを `https://download.pytorch.org/whl/cpu` に変更し、`--device cpu` を指定してください。一部の実験は CPU では計算時間が長くなります。必要な SpeakerLab の実装は同梱されているため、3D-Speaker 全体の追加インストールは不要です。一部の NumPy キャッシュはオブジェクト配列を含むため、信頼できる NPZ とチェックポイントのみを読み込んでください。

## 5. データセットの準備

データセット情報：[CN-Celeb 公式サイト](https://www.cnceleb.org/dataset) · [CN-Celeb データのダウンロード（OpenSLR 82）](https://www.openslr.org/82/) · [SITW dataset description](https://www.sri.com/publication/speech-natural-language-pubs/the-speakers-in-the-wild-sitw-speaker-recognition-database/) · [SITW paper](https://www.isca-archive.org/interspeech_2016/mclaren16_interspeech.html)。

SITW Dev および Eval は正規の配布元から取得してください。抽出済み埋め込みを使用する場合は Eval プロトコルのみが必要であり、独自抽出には音声も必要です。ローカルのディレクトリ構成例を以下に示します。

```text
data/SITW/
├── dev/audio/
└── eval/
    ├── audio/
    ├── lists/
    │   ├── enroll-core.lst
    │   └── trial-core-core.lst
    └── keys/core-core.lst
```

論文の表記に合わせて、**CN-Celeb.T** は、本研究のソースドメイン学習データを指します。**CN-Celeb1 の開発セットと CN-Celeb2 の全データ**から構成され、合計 **2,793 話者**を含みます。ソースドメインでの学習を行う場合は、配布元の手順に従ってこれらのデータを取得・展開し、CN-Celeb.T の音声を話者ごとに整理してください。CN-Celeb1 の評価セットはソースドメイン学習に使用しません。本リポジトリには原音声を含みません。

## 6. 音響特徴量

ECAPA-TDNN、Res2Net、X-Vector と MFCC、FBank の組合せによる6条件を使用します。提供する設定では16 kHz 音声、80次元の Kaldi 互換音響特徴量、時間方向の平均値正規化を用います。ソースドメインでの学習では3秒の切り出しまたはゼロパディングを行います。話者エンコーダの出力は192次元です。詳細は `speakerlab/process/processor.py` およびチェックポイントに対応する YAML を参照してください。

## 7. 話者エンコーダの学習（任意）

提供するソースドメイン学習設定と実行スクリプトは、**2,793 種類の話者 ID**を必要とし、第5節で定義した **CN-Celeb.T** に対応します。この学習データからリストを作成し、学習前に話者 ID を確認してください。既存の実装に合わせて、以下のコマンドでは `cn2` サブコマンド、`--split cn2` の値、およびリストのファイル名例 `cn2_train.csv` を使用します。いずれも本説明では CN-Celeb.T の学習処理に使用します。

話者ごとに整理した学習音声からリストを生成し、話者数を確認します。`--speaker-depth` は実際のディレクトリ階層に合わせてください。

```bash
python src/prepare_data.py cn2 --audio-root data/CN-Celeb/train --speaker-depth 1 --output data/manifests/cn2_train.csv
python src/prepare_data.py verify --manifest data/manifests/cn2_train.csv --split cn2
```

第8節の YAML を取得し、使用する設定ファイルを例示したパスにコピーしてください。データパス、データ拡張用リソース、出力先、DataLoader 設定を確認します。以下は ECAPA-TDNN + MFCC の例です。

```bash
python src/pretrain.py --encoder ecapa --feature mfcc --config "pretrained/MFCC+Ecapa_config.yaml" --train-csv data/manifests/cn2_train.csv --exp-dir work/pretrain/ecapa_mfcc --gpu 0
```

`--encoder ecapa|res2net|xvector` と `--feature mfcc|fbank` を指定し、対応する YAML と個別の実験ディレクトリを使用してください。実行入口は学習 CSV と実験ディレクトリを上書き指定し、その他の設定は YAML に従います。新規学習は適応実験の必須条件ではなく、全工程の動作検証は完了していません。

## 8. 事前学習済みモデル

**CN-Celeb.T** で事前学習した6種類の話者エンコーダおよび設定ファイルは [GitHub Releases](https://github.com/1940456253/Embedding-Level-Cross-Lingual-Speaker-Verification/releases) から取得できます。`pretrained/` などのローカルディレクトリに展開してください。抽出スクリプトは以下の接頭辞に対応する `_config.yaml` と `_model.ckpt` を再帰的に探索します。各ファイルは1つずつ配置してください。

| Encoder | MFCC | FBank |
|---|---|---|
| ECAPA-TDNN | `MFCC+Ecapa` | `Fbank+Ecapa` |
| Res2Net | `MFCC+Res2net` | `Fbank+Res2net` |
| X-Vector | `MFCC+TDNN` | `Fbank+TDNN` |

例えば `MFCC+Ecapa_config.yaml` と `MFCC+Ecapa_model.ckpt` です。同一システムの対象ドメインの全データ分割に対して、同じ固定チェックポイントを使用します。

## 9. SITW データ準備と埋め込み抽出

### 9.1 開発データと話者ラベル

`data/SITW_Dev_Labels.csv` は、本研究で使用した SITW Dev の発話 ID と話者ラベルの対応表です。各レコードは発話識別子（`ID`）と対応する話者識別子（`spk`）を含みます。本研究の開発データのレコード順序を保持しており、学習話者と検証話者が重複しない同一のデータ分割を独自に構築できます。本ファイルはメタデータのみを含み、音声波形は含みません。ファイル名から話者ラベルを推定するものではありません。

Dev のみを準備する場合（Eval 音声は不要）：

```bash
python preprocessing/prepare_sitw.py --sitw data/SITW --dev-only
```

すべてのデータ分割を準備する場合：

```bash
python preprocessing/prepare_sitw.py --sitw data/SITW
```

`--labels` には、正規に取得した `ID,spk` または `path,spk` 列を持つ CSV を本研究のレコード順序で指定できます。ラベルの矛盾や音声との対応関係を検査します。既定の出力先は `data/manifests/` です。Dev のリストは `ID,path,spk`、Eval は `ID,path` を含み、パスはローカルの音声ファイルを指します。

```bash
python preprocessing/prepare_sitw.py --sitw data/SITW --labels data/SITW_Dev_Labels.csv --out data/manifests
```

話者分割の乱数シードは42、検証発話の抽出シードは20260705で、検証話者1人につき最大6発話を選択します。データ規模は第10節を参照してください。Dev の準備が完了すると、学習992件、検証354件、全開発データ1,958件のリストが生成されます。

### 9.2 音声形式の変換（任意）

Dev 音声をモノラル（第1チャネル）、16 kHz、float32 の NPY 波形へ変換する場合：

```bash
python preprocessing/prepare_sitw.py --sitw data/SITW --dev-only --npy-dir data/dev_npy/audio
```

新しい音声ファイルを生成し、Dev のリストを更新します。原音声は変更しません。NPY 波形と埋め込み NPZ は異なるデータです。Dev のみを更新した後に24個すべての NPZ を生成する場合は、現在のデータに対応する `Eval.csv` が存在することを確認してください。必要に応じて全データ準備を先に実行します。`--dev-audio` で既存 NPY 波形を指定する場合、サンプリング周波数は16 kHzである必要があります。

### 9.3 話者埋め込みの抽出

音声を30秒の区間に30秒間隔で分割し、残りが2秒以上の場合は末尾に位置を合わせた区間を追加します。短い発話は原則として30秒までゼロパディングしますが、ECAPA-TDNN の Dev Train/Validation の抽出ではパディングしない設定を用います。固定したエンコーダで区間ごとの埋め込みを計算し、その平均を L2 正規化して192次元の発話単位埋め込みを得ます。

6種類のシステムと全4分割を抽出する場合：

```bash
python preprocessing/extract_all.py --models pretrained --manifests data/manifests --device cuda --out data/SITW_Embeddings
```

Dev のみを抽出する場合（18個の NPZ）：

```bash
python preprocessing/extract_all.py --models pretrained --dev-only --device cuda --out data/SITW_Dev_Embeddings
```

1種類のエンコーダ・特徴量の組合せのみを抽出する場合（4個の NPZ）：

```bash
python preprocessing/extract_all.py --models pretrained --encoder ECAPA-TDNN --feature MFCC --device cuda --out data/SITW_ECAPA_MFCC
```

抽出ごとに個別の出力先を使用してください。既存 NPZ は上書きされません。独自に抽出したデータを実験に使用する場合は、`--embeddings data/SITW_Embeddings` と新しい作業・出力ディレクトリを指定してください。本研究の適応実験の再現には、同梱の抽出済み埋め込みを推奨します。

## 10. 抽出済み話者埋め込み（推奨）

実験に必要な24個の NPZ は [`SITW_Embeddings/01_MFCC_FBank/`](SITW_Embeddings/01_MFCC_FBank) に含まれています。`--embeddings` には `01_MFCC_FBank` ではなく `SITW_Embeddings` を指定します。`02_AFSC_Extra/` の追加 AFSC リソースは実験1–7の対象外です。

| データ分割 | 行列形状 | 話者数 | 用途 |
|---|---:|---:|---|
| Dev Train | 992 × 192 | 60 | 適応学習 |
| Dev Validation | 354 × 192 | 59 | モデル・設定選択 |
| Dev All | 1,958 × 192 | 119 | 最終学習 |
| Eval | 2,883 × 192 | — | 公式評価 |

学習話者と検証話者は重複しません。検証用発話は利用可能な発話から抽出し、残りの612発話は Dev All に保持します。検証セットには7,756の試行対が含まれ、そのうち885がターゲット試行です。

```text
SITW_Embeddings/01_MFCC_FBank/
├── ECAPA-TDNN/
│   ├── MFCC/
│   │   ├── ECAPA-TDNN_MFCC_Dev_Train.npz
│   │   ├── ECAPA-TDNN_MFCC_Dev_Validation.npz
│   │   ├── ECAPA-TDNN_MFCC_Dev_All.npz
│   │   └── ECAPA-TDNN_MFCC_Eval.npz
│   └── FBank/
├── Res2Net/
│   ├── MFCC/
│   └── FBank/
└── X-Vector/
    ├── MFCC/
    └── FBank/
```

6種類のシステムそれぞれに `<Encoder>_<Feature>_<Split>.npz` 形式の4ファイルがあります。読み込み処理は配布データのフィールド形式（`embs,spks,paths`、`embs,utt_ids`、`embeddings,labels_or_ids`）に対応し、行番号ではなく発話 ID に基づいて評価試行を対応付けます。

## 11. 公式評価プロトコル

正規に取得した SITW Eval の公式配布物から、次の3ファイルを用意してください。これらのプロトコルファイルは本リポジトリに含まれません。抽出済み埋め込みを使用する場合、Eval の原音声は不要です。

```text
data/SITW/eval/
├── lists/
│   ├── enroll-core.lst
│   └── trial-core-core.lst
└── keys/
    └── core-core.lst
```

`enroll-core.lst` は登録モデルと発話の対応、`trial-core-core.lst` は評価試行対、`core-core.lst` はターゲット・非ターゲットの正解ラベルを定義します。Core-core の試行数は721,788（ターゲット3,658、非ターゲット718,130）です。試行対と正解ラベルの対応を検証し、Key の順序でスコアを計算します。`--protocol` には `lists/` と `keys/` を含むディレクトリを指定します。

## 12. Baseline 評価

入力確認では6種類のシステムに必要なデータを検証します。Baseline では余弦類似度と埋め込みの次元ごとの標準化を評価します。平均と標準偏差は Dev All から推定し、標準偏差の下限は1e-5とします。この段階ではアダプタの学習を行わず、入力データとプロトコルから評価指標を計算します。

```bash
python run.py --stage check --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
python run.py --stage baseline --device auto --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

出力先は `results/sitw/baseline/independent_scores_metrics.csv` です。以下の実験の詳細結果は `results/sitw/paper/` に保存されます。`paper` ステージでは必要な SupCon アダプタとスコアも生成し、同一の実行設定では再利用します。

## 13. 実験1：単独のドメイン適応手法

線形判別分析（LDA）、確率的線形判別分析（PLDA）、教師あり対照学習（SupCon）、Triplet 損失を比較します。統計モデルは Dev Train で推定し、Dev Validation でハイパーパラメータを選択した後、Dev All で再推定します。LDA の正則化係数は0.001、0.01、0.05、0.1、0.25、0.5、PLDA の次元数は16、32、48、正則化係数は0.01、0.05、0.1、EM の反復回数は30です。主実験の SupCon の最終学習エポック数（MFCC/FBank）は ECAPA-TDNN 4/9、Res2Net 8/4、X-Vector 7/9 です。Triplet のマージンは0.1、0.3、0.5、乱数シードは1234、2027、3407、最大10エポックです。

**実装ファイル:** `paper_backend.py`、`bao_sitw_losses.py`、`bao_sitw_combinations.py`

**主な出力:** `all6_backend_eval.csv`、`combinations_v5_losses/V_Triplet_all6_eval.csv`

```bash
python run.py --stage paper --experiments 1 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 14. 実験2：ドメイン適応手法の組合せ

LDA → PLDA の逐次適用、統計的手法と距離学習のスコアの直接融合・標準化後の融合を比較します。適応による効果を評価するため、非適応スコアを用いた対照条件も設定します。標準化統計量および調整可能な融合重みは Dev のみから決定します。

**実装ファイル:** `bao_sitw_next.py`、`bao_sitw_complete.py`、`bao_sitw_control.py`

**主な出力:** `combinations_v1/`、`combinations_v2/`、`combinations_v3/`、`combinations_v5_baseline_control/`

```bash
python run.py --stage paper --experiments 2 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 15. 実験3：少数話者による適応

学習話者数が10、20、40の場合の適応性能を評価します。`experiments/F_subsets.json` に定義された固定話者部分集合を使用し、乱数シードは1234、2027、3407です。各手法について54条件（6システム × 3種類の話者数 × 3部分集合）を評価します。検証用の59話者は学習話者と重複しません。アダプタの更新回数の候補は0–100（10刻み）および200–1000（100刻み）です。119話者による結果を全データ条件として比較します。本実験は計算量が大きくなります。

**実装ファイル:** `bao_sitw_complete.py`、`bao_sitw_final.py`、`bao_sitw_control.py`

**主な出力:** O/P/AC/R の結果表

```bash
python run.py --stage paper --experiments 3 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 16. 実験4：アダプタ構造

通常の MLP、通常の GLU、残差 GLU、残差 MLP（192 → 384 → 192）を比較し、各アダプタの単独性能と統計的手法とのスコア融合性能を評価します。

**実装ファイル:** `bao_sitw_architecture.py`、`bao_sitw_next.py`

**主な出力:** `combinations_v4_plain_mlp/Q_architecture_comparison.csv` および K/L の結果表

```bash
python run.py --stage paper --experiments 4 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 17. 実験5：学習目的関数

交差エントロピー（CE）、AM-Softmax、AAM-Softmax、Triplet、GE2E、Angular Prototypical、Logistic Affinity、交互分類、SupCon を比較し、主実験の SupCon 設定も評価します。候補となる目的関数とハイパーパラメータは `bao_sitw_losses.py` の `GRID` に定義されています。選択には3種類の乱数シードと最大10エポックを用い、最終学習はシード1234で行います。単独、LDA との融合、LDA + PLDA との融合を評価します。

**実装ファイル:** `bao_sitw_losses.py`

**主な出力:** `combinations_v5_losses/*_all6_eval.csv`、設定選択 JSON、学習履歴、モデル重み

```bash
python run.py --stage paper --experiments 5 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 18. 実験6：スコア融合戦略

埋め込みの次元ごとの標準化、Z-score + SupCon、スコア標準化、等重み融合、Dev による重み選択、PLDA と距離学習の融合、および LDA + PLDA + SupCon + Triplet の4手法融合を比較します。重みを選択する場合は0.1刻みとし、総和を1とします。

**実装ファイル:** `bao_sitw_next.py`、`bao_sitw_complete.py`、`bao_sitw_final.py`

**主な出力:** `combinations_v6_final/AF_all6_eval.csv` および関連する融合結果表

```bash
python run.py --stage paper --experiments 6 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 19. 実験7：ニューラル PLDA

本研究で採用した対象ドメイン学習型のニューラル PLDA（NPLDA）を評価します。EER と minDCF に基づく設定選択、LDA や距離学習とのスコア融合を比較します。探索範囲は slope が2、10、anchor が0、0.05です。本実装は本研究の実験設定に対応するものであり、他の NPLDA 実装との厳密な同一性を主張するものではありません。

**実装ファイル:** `bao_sitw_losses.py`、`bao_sitw_final.py`

**主な出力:** `combinations_v5_losses/AB_NPLDA_all6_eval.csv`、`combinations_v6_final/AG_all6_eval.csv`

```bash
python run.py --stage paper --experiments 7 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 20. 評価指標

- **EER（%）**：ROC 曲線上で FPR と FNR の絶対差が最小となる点を選択し、両者の平均値を100倍します。補間は行いません。
- **正規化 minDCF**：ターゲット事前確率0.01、誤りコストが等しい条件で、閾値に関する `FNR + 99 × FPR` の最小値を計算します。

いずれも値が小さいほど良い性能を示します。埋め込みの標準化とスコアの標準化は異なる処理です。実装は `experiments/bao_sitw_audit.py::metrics` を参照してください。

## 21. 実験結果と再開

全7実験を実行する場合：

```bash
python run.py --stage paper --experiments 1 2 3 4 5 6 7 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```


```text
results/sitw/
├── baseline/independent_scores_metrics.csv
├── independent_scores_metrics.csv
├── *_final_adapter.pt
├── *_adapter_training.csv
└── paper/
    ├── all6_backend_eval.csv
    ├── combinations_*/
    ├── paper_completion/experiment_N.json
    ├── paper_tables/
    └── paper_results.zip
```

`work/sitw/` は入力データのコピーと生成したスコアキャッシュ、`results/sitw/` は評価指標、選択設定、学習履歴、アダプタ重みを保存します。集計表は `paper_tables/` に出力され、結果のアーカイブも生成されます。`paper_completion/` の完了マーカーで実験の完了を確認できます。途中までの実行では一部の集計表のみが生成される場合があります。同じ入力、作業・出力ディレクトリ、デバイス設定で再開してください。データや設定を変更する場合は新しい作業・出力ディレクトリを使用します。外部で事前計算したスコアは不要です。

## 22. パスと実験設定の変更

| 引数 | 用途 | プログラムの既定値 |
|---|---|---|
| `--embeddings` | NPZ データのルート | `D:/SITW_Embeddings_v2` |
| `--protocol` | 公式 Eval プロトコルのルート | `D:/eval` |
| `--work` | 生成する中間データ | `D:/SITW_WORK_v2` |
| `--out` | 実験出力 | `results/run_v2` |
| `--device` | `auto`、`cuda`、`cpu` | `auto` |

本説明では引数を明示して既定値を上書きし、リポジトリ内のデータを直接使用します。独自に抽出した埋め込みを確認する例：

```bash
python run.py --stage check --embeddings data/SITW_Embeddings --protocol data/SITW/eval --work work/custom --out results/custom
```

評価プログラムは本研究のプロトコル（192次元埋め込み、固定 Dev 分割、少数話者部分集合、公式 core-core 試行）に対応しています。異なるデータセットで利用するには、データ検査、試行対生成、部分集合の定義を変更する必要があります。手法やハイパーパラメータを拡張する場合は該当する実験設定を変更し、独立した実行ディレクトリを使用してください。

## 23. トラブルシューティングと再現性の範囲

| 問題 | 対処方法 |
|---|---|
| NPZ が見つからない | `--embeddings` が `01_MFCC_FBank/` の親ディレクトリを指すか確認してください。 |
| LST が見つからない | 第11節の3ファイルと `--protocol` を確認してください。 |
| `soundfile` が不足 | 有効な環境で `python -m pip install soundfile` を実行してください。 |
| `torchaudio` の不足・非互換 | PyTorch とバージョンおよび CPU/CUDA ビルドを一致させてください。 |
| CUDA が利用できない | PyTorch のビルドを確認するか、`--device cpu` を指定してください。 |
| ファイルが既存・キャッシュが不一致 | 新しい作業・出力ディレクトリを使用してください。抽出時は新しい `--out` を指定します。 |
| 音声とラベルが不一致 | Dev 音声全体とラベル対応表を確認し、ファイル名から話者を推定しないでください。 |
| NumPy オブジェクト配列の互換性 | 信頼済みキャッシュの互換処理を備えた `run.py` を使用してください。 |

配布する埋め込みを用いて Baseline および実験1–7の実行を確認しています。SITW Dev/Eval のリスト生成、Dev 全音声の波形変換、および ECAPA-TDNN + MFCC による少数の実音声の埋め込み抽出についても動作を確認しています。6種類すべての独自再抽出後の厳密な数値一致、およびソースドメインでの新規学習の全工程については検証が完了していません。ソフトウェア、ハードウェア、確率的な学習処理により数値差が生じることがあります。

## 24. 引用・謝辞・データ利用条件

本実装を使用する際は、対応する論文 **Statistical Modeling and Metric Learning for Embedding-Level Cross-Lingual Adaptation in Speaker Verification** と、関連するデータセットおよびモデル実装を引用してください。対応論文の書誌情報は正式な出版版を参照してください。

- **CN-Celeb.T** の構築に用いる CN-Celeb データ：[公式サイト](https://www.cnceleb.org/dataset)、[OpenSLR 82](https://www.openslr.org/82/)。
- M. McLaren ら、[The Speakers in the Wild (SITW) Speaker Recognition Database](https://www.isca-archive.org/interspeech_2016/mclaren16_interspeech.html)、Interspeech 2016。
- [3D-Speaker](https://github.com/alibaba-damo-academy/3D-Speaker)：話者認識実装。

データセット、派生埋め込み、メタデータ、評価プロトコル、第三者の実装は、それぞれの利用条件と適用される許諾に従って使用してください。関連する著作者表示および著作権表示を保持してください。本リポジトリへの収録によって、第三者リソースに関する追加の権利が付与されるものではありません。
