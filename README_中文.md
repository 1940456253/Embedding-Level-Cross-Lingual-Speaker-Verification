# Embedding-Level Cross-Lingual Speaker Verification

[English](README.md) | [简体中文](README_中文.md) | [日本語](README_日本語.md)

**Statistical Modeling and Metric Learning for Embedding-Level Cross-Lingual Adaptation in Speaker Verification**

## 1. 研究介绍

本仓库提供说话人验证中嵌入空间跨语言域适应研究的实现代码与实验资源。研究将基于中文 CN-Celeb.T 训练集预训练的说话人编码器应用于英文 Speakers in the Wild（SITW）语料，在保持编码器参数冻结的条件下，针对六种编码器与声学特征组合，系统研究统计建模、度量学习 Adapter 以及评分融合方法。

## 2. 研究框架与快速开始

**推荐直接使用仓库提供的预提取 Embedding。** 运行嵌入空间域适应实验无需下载原始语音、重新训练编码器或加载预训练权重。只需按第4节配置环境，并按第11节准备三个 SITW Eval 官方协议文件。

```text
语音 → MFCC / FBank → 冻结的说话人编码器 → 192维 Embedding
     → 嵌入空间域适应 → 验证评分 → EER / minDCF
```


| 使用路线 | 所需资源 | 适用场景 |
|---|---|---|
| A. 嵌入空间域适应（推荐） | 仓库内 NPZ、官方 Eval 协议 | Baseline 与实验1–7 |
| B. 自行提取 Embedding | 合法获取的 SITW 音频与标签、六组 CKPT/YAML | 从原始语音生成向量 |
| C. 源域模型训练 | CN-Celeb.T 训练数据、模型配置及路线 B 所需资源 | 从头训练说话人编码器 |

完成环境配置后，将官方协议放在 `data/SITW/eval/`，或将 `--protocol` 指定为实际位置。在项目根目录执行：

```bash
python run.py --stage check --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
python run.py --stage baseline --device auto --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
python run.py --stage paper --experiments 1 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

本说明通过显式参数指定数据及输出目录，不依赖特定盘符。后续实验应保持相同的工作目录和结果目录；实验1–7 的独立运行命令见第13–19节。

## 3. 仓库结构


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

以上列出主要文件。`preprocessing/` 用于 SITW 数据准备与向量提取；`speakerlab/` 包含编码器和训练实现；`experiments/` 包含域适应及评价代码。`experiments/audio/` 保留面向 Notebook 的音频提取实验实现，本地使用推荐采用 `preprocessing/` 入口。`run.py` 为核心实验入口。`work/`、`results/` 和 `data/manifests/` 等目录可自动生成，数据清单须根据实际音频路径重新准备。

## 4. 环境配置

建议使用 Python 3.10，并安装与目标设备匹配的 PyTorch 和 torchaudio。依赖文件将两者固定为2.4.1。以下为 Conda 与 CUDA 12.1 构建的安装示例，请根据自身硬件参考 [PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/) 选择合适版本。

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

仅使用 CPU 时，将安装索引替换为 `https://download.pytorch.org/whl/cpu`，并指定 `--device cpu`；部分实验的 CPU 计算耗时较长。仓库已包含所需的 SpeakerLab 实现，无需额外安装完整 3D-Speaker。部分 NumPy 缓存包含对象数组，请仅加载可信来源的 NPZ 和模型权重。

## 5. 数据集准备

数据集资源：[CN-Celeb 官方网站](https://www.cnceleb.org/dataset) · [CN-Celeb 数据下载（OpenSLR 82）](https://www.openslr.org/82/) · [SITW dataset description](https://www.sri.com/publication/speech-natural-language-pubs/the-speakers-in-the-wild-sitw-speaker-recognition-database/) · [SITW paper](https://www.isca-archive.org/interspeech_2016/mclaren16_interspeech.html)。

请通过授权渠道获取 SITW Dev 和 Eval。直接使用预提取向量时，仅需 Eval 协议；自行提取向量时还需原始音频。推荐的数据目录示例如下：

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

按照论文中的定义，**CN-Celeb.T** 指本研究使用的源域训练集，由 **CN-Celeb1 的开发集与完整 CN-Celeb2 数据集**组成，共包含 **2,793 名说话人**。若需进行源域训练，请从数据提供方获取上述数据，按照说明合并及解压相应压缩包，并按说话人组织 CN-Celeb.T 音频。CN-Celeb1 的评估划分不用于源域训练。本仓库不提供原始语音。

## 6. 声学特征

六种实验配置由 ECAPA-TDNN、Res2Net、X-Vector 与 MFCC、FBank 组合而成。所提供的模型配置使用16 kHz 音频、80维 Kaldi 兼容特征以及时间维度均值归一化。源域训练采用3秒裁剪或补零；编码器输出192维说话人向量。具体处理见 `speakerlab/process/processor.py` 及模型权重对应的 YAML。

## 7. 说话人编码器训练（可选）

所提供的源域训练配置及训练入口要求 **2,793 个不同的说话人 ID**，对应第5节定义的 **CN-Celeb.T**。请据此构建训练清单，并在训练前核对说话人标识。为与现有实现一致，下列命令保留 `cn2` 子命令、`--split cn2` 参数值及示例文件名 `cn2_train.csv`；它们在这里均用于 CN-Celeb.T 训练流程。

从按说话人组织的训练目录生成数据清单，并验证说话人数量。`--speaker-depth` 需与实际目录层级匹配：

```bash
python src/prepare_data.py cn2 --audio-root data/CN-Celeb/train --speaker-depth 1 --output data/manifests/cn2_train.csv
python src/prepare_data.py verify --manifest data/manifests/cn2_train.csv --split cn2
```

根据第8节获取 YAML，将对应配置复制至示例路径，并检查数据路径、增强资源、输出目录和 DataLoader 设置。以 ECAPA-TDNN + MFCC 为例：

```bash
python src/pretrain.py --encoder ecapa --feature mfcc --config "pretrained/MFCC+Ecapa_config.yaml" --train-csv data/manifests/cn2_train.csv --exp-dir work/pretrain/ecapa_mfcc --gpu 0
```

通过 `--encoder ecapa|res2net|xvector` 和 `--feature mfcc|fbank` 选择配置，分别指定对应 YAML 与独立实验目录。训练入口覆盖训练 CSV 和实验目录，其余设置由 YAML 定义。从头训练并非域适应实验的必要步骤，目前尚未完成端到端验证。

## 8. 预训练模型

在 **CN-Celeb.T** 上预训练的六种说话人编码器及相应配置可从 [GitHub Releases](https://github.com/1940456253/Embedding-Level-Cross-Lingual-Speaker-Verification/releases) 获取。解压至本地目录，例如 `pretrained/`。提取脚本递归查找以下前缀对应的 `_config.yaml` 和 `_model.ckpt`，每种文件应仅有一份：

| Encoder | MFCC | FBank |
|---|---|---|
| ECAPA-TDNN | `MFCC+Ecapa` | `Fbank+Ecapa` |
| Res2Net | `MFCC+Res2net` | `Fbank+Res2net` |
| X-Vector | `MFCC+TDNN` | `Fbank+TDNN` |

例如 `MFCC+Ecapa_config.yaml` 与 `MFCC+Ecapa_model.ckpt`。同一系统的所有目标域数据划分均使用同一冻结权重。

## 9. SITW 数据准备与 Embedding 提取

### 9.1 开发集与说话人标签

`data/SITW_Dev_Labels.csv` 提供本研究所采用的 SITW Dev 音频与说话人标签映射。每条记录包含音频标识符（`ID`）及其对应的说话人标识符（`spk`）。该文件保留研究所用开发集的记录顺序，用于独立构建相同的说话人互斥训练集与验证集。文件仅包含标注元数据，不包含语音波形；说话人标签并非依据音频文件名推断。

仅准备 Dev（不需要 Eval 音频）：

```bash
python preprocessing/prepare_sitw.py --sitw data/SITW --dev-only
```

准备全部数据划分：

```bash
python preprocessing/prepare_sitw.py --sitw data/SITW
```

`--labels` 可指定合法获取的、保持研究所用记录顺序的 `ID,spk` 或 `path,spk` CSV。程序检查标签冲突与音频覆盖范围。默认生成目录为 `data/manifests/`；Dev 清单包含 `ID,path,spk`，Eval 清单包含 `ID,path`，其中路径指向本地音频。

```bash
python preprocessing/prepare_sitw.py --sitw data/SITW --labels data/SITW_Dev_Labels.csv --out data/manifests
```

说话人划分使用随机种子42，验证集抽样使用20260705，每位验证说话人最多保留6条音频。具体数据规模见第10节。完整 Dev 准备应生成992条训练、354条验证及1,958条全量开发集记录。

### 9.2 可选音频格式转换

将 Dev 音频转换为单声道（取第一声道）、16 kHz、Float32 NPY 波形：

```bash
python preprocessing/prepare_sitw.py --sitw data/SITW --dev-only --npy-dir data/dev_npy/audio
```

该命令生成新的音频文件并更新 Dev 清单，不修改原始音频。NPY 波形与 NPZ 说话人向量为不同的数据类型。仅更新 Dev 后，如需生成全部24个 NPZ，应确保存在与当前数据集对应的 `Eval.csv`；可先执行完整数据准备。若通过 `--dev-audio` 使用已有 NPY 音频，其采样率须为16 kHz。

### 9.3 说话人向量提取

音频采用30秒分块、30秒步长；剩余尾段不少于2秒时，追加一个与音频末尾对齐的分块。短音频通常补零至30秒，但 ECAPA-TDNN 的 Dev Train/Validation 提取采用不补零的约定。冻结编码器输出分块向量，随后对原始分块向量求平均并执行 L2 归一化，得到192维音频级向量。

提取全部六种系统及四种数据划分：

```bash
python preprocessing/extract_all.py --models pretrained --manifests data/manifests --device cuda --out data/SITW_Embeddings
```

仅提取 Dev（18个 NPZ）：

```bash
python preprocessing/extract_all.py --models pretrained --dev-only --device cuda --out data/SITW_Dev_Embeddings
```

提取单一编码器与特征组合（4个 NPZ）：

```bash
python preprocessing/extract_all.py --models pretrained --encoder ECAPA-TDNN --feature MFCC --device cuda --out data/SITW_ECAPA_MFCC
```

每次提取使用独立输出目录，程序不覆盖已有 NPZ。若要使用自行提取的数据运行实验，可指定 `--embeddings data/SITW_Embeddings`，并使用新的工作目录和结果目录。复现本文域适应实验时，推荐优先使用仓库提供的预提取向量。

## 10. 预提取 Embedding（推荐）

实验所需的24个 NPZ 已包含在 [`SITW_Embeddings/01_MFCC_FBank/`](SITW_Embeddings/01_MFCC_FBank) 中。`--embeddings` 应指向 `SITW_Embeddings` 根目录，而非 `01_MFCC_FBank`。`02_AFSC_Extra/` 中的附加 AFSC 资源不参与实验1–7。

| 数据划分 | 矩阵形状 | 说话人数 | 用途 |
|---|---:|---:|---|
| Dev Train | 992 × 192 | 60 | 域适应训练 |
| Dev Validation | 354 × 192 | 59 | 模型与参数选择 |
| Dev All | 1,958 × 192 | 119 | 最终拟合 |
| Eval | 2,883 × 192 | — | 官方评价 |

训练集与验证集的说话人不重叠。验证集由可用音频抽样获得，其余612条 Dev 音频保留于 Dev All。验证集包含7,756个控制试验对，其中885个为目标试验对。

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

六种系统各包含四个 `<Encoder>_<Feature>_<Split>.npz` 文件。读取程序兼容发布数据中不同的字段格式（`embs,spks,paths`、`embs,utt_ids`、`embeddings,labels_or_ids`），依据音频 ID 对齐官方试验对，而非仅依据矩阵行号。

## 11. 官方评价协议

从合法获取的 SITW Eval 官方数据中取得以下三个文件。仓库不包含这三个协议文件。使用预提取向量时，无需原始 Eval 音频。

```text
data/SITW/eval/
├── lists/
│   ├── enroll-core.lst
│   └── trial-core-core.lst
└── keys/
    └── core-core.lst
```

`enroll-core.lst` 定义注册模型与音频对应关系，`trial-core-core.lst` 定义验证试验对，`core-core.lst` 提供目标及非目标真实标签。Core-core 共721,788个试验对，其中目标3,658个、非目标718,130个。程序检查 Trial 和 Key 的配对集合，并按照 Key 顺序评分。`--protocol` 指向包含 `lists/` 和 `keys/` 的目录。

## 12. Baseline 评价

输入检查阶段验证六种系统的必要数据。Baseline 阶段计算余弦相似度及逐维 Embedding 标准化评分，均值与标准差在 Dev All 上估计，标准差下限为1e-5。此阶段不训练 Adapter，所有指标均根据输入数据和评价协议计算。

```bash
python run.py --stage check --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
python run.py --stage baseline --device auto --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

输出为 `results/sitw/baseline/independent_scores_metrics.csv`。后续实验详细结果保存于 `results/sitw/paper/`。`paper` 阶段还会生成依赖的 SupCon Adapter 和评分；运行配置一致时可以复用相应结果。

## 13. 实验1：单独域适应方法

比较线性判别分析（LDA）、概率线性判别分析（PLDA）、监督式对比学习（SupCon）和 Triplet 损失。使用 Dev Train 拟合统计模型，在 Dev Validation 上选择超参数，随后在 Dev All 上重新拟合。LDA 正则化参数为 0.001、0.01、0.05、0.1、0.25、0.5；PLDA 维度为16、32、48，正则化参数为0.01、0.05、0.1，EM 迭代30次。主实验 SupCon 的最终训练轮数（MFCC/FBank）分别为 ECAPA-TDNN 4/9、Res2Net 8/4、X-Vector 7/9。Triplet 搜索 margin 0.1、0.3、0.5，使用随机种子1234、2027、3407，最多训练10轮。

**对应实现:** `paper_backend.py`、`bao_sitw_losses.py`、`bao_sitw_combinations.py`

**主要输出:** `all6_backend_eval.csv`、`combinations_v5_losses/V_Triplet_all6_eval.csv`

```bash
python run.py --stage paper --experiments 1 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 14. 实验2：域适应方法组合

比较 LDA → PLDA 串联处理、统计建模与度量学习评分的直接融合及标准化融合，并引入未适应评分作为对照。评分标准化统计量及可调融合权重均基于 Dev 确定，不使用 Eval 选择参数。

**对应实现:** `bao_sitw_next.py`、`bao_sitw_complete.py`、`bao_sitw_control.py`

**主要输出:** `combinations_v1/`、`combinations_v2/`、`combinations_v3/`、`combinations_v5_baseline_control/`

```bash
python run.py --stage paper --experiments 2 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 15. 实验3：有限目标域训练数据

研究10、20、40位训练说话人条件下的域适应性能。使用 `experiments/F_subsets.json` 中固定的说话人子集，随机种子为1234、2027、3407。每种方法包含54个低资源实验条件（六个系统 × 三种规模 × 三个子集），59位验证说话人始终与训练说话人分离。Adapter 更新次数的候选值为0–100（间隔10）和200–1000（间隔100）。119位说话人的结果作为全量数据对照。本实验计算量较大。

**对应实现:** `bao_sitw_complete.py`、`bao_sitw_final.py`、`bao_sitw_control.py`

**主要输出:** O/P/AC/R 对应结果表

```bash
python run.py --stage paper --experiments 3 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 16. 实验4：Adapter 网络结构

比较普通 MLP、普通 GLU、残差 GLU 和残差 MLP（192 → 384 → 192），评价独立 Adapter 及其与统计建模评分的融合性能。

**对应实现:** `bao_sitw_architecture.py`、`bao_sitw_next.py`

**主要输出:** `combinations_v4_plain_mlp/Q_architecture_comparison.csv` 及 K/L 结果表

```bash
python run.py --stage paper --experiments 4 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 17. 实验5：训练目标函数

比较交叉熵（CE）、AM-Softmax、AAM-Softmax、Triplet、GE2E、Angular Prototypical、Logistic Affinity、交替分类和 SupCon，并包含主实验的 SupCon 设置。候选目标函数及超参数由 `bao_sitw_losses.py` 中的 `GRID` 定义。参数选择使用三个随机种子和最多10轮训练，最终拟合使用种子1234。分别评价独立评分、与 LDA 融合及与 LDA + PLDA 融合的结果。

**对应实现:** `bao_sitw_losses.py`

**主要输出:** `combinations_v5_losses/*_all6_eval.csv`、参数选择 JSON、训练记录及模型权重

```bash
python run.py --stage paper --experiments 5 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 18. 实验6：评分融合策略

研究逐维 Embedding 标准化、Z-score + SupCon、评分标准化、等权融合和基于 Dev 选择的融合权重，以及 PLDA 与度量学习的融合和 LDA + PLDA + SupCon + Triplet 四路融合。需要选择权重时，以0.1为步长搜索，权重之和为1。

**对应实现:** `bao_sitw_next.py`、`bao_sitw_complete.py`、`bao_sitw_final.py`

**主要输出:** `combinations_v6_final/AF_all6_eval.csv` 及相关融合结果表

```bash
python run.py --stage paper --experiments 6 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 19. 实验7：神经 PLDA

评价本研究采用的目标域神经 PLDA（NPLDA）变体，包括基于 EER 和 minDCF 的参数选择，以及与 LDA、度量学习评分的融合。搜索参数包括 slope 2、10 和 anchor 0、0.05。该实现对应本研究的实验设计，不等同于其他 NPLDA 实现的逐项复现。

**对应实现:** `bao_sitw_losses.py`、`bao_sitw_final.py`

**主要输出:** `combinations_v5_losses/AB_NPLDA_all6_eval.csv`、`combinations_v6_final/AG_all6_eval.csv`

```bash
python run.py --stage paper --experiments 7 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 20. 评价指标

- **EER（%）**：在 ROC 曲线上选取 FPR 与 FNR 绝对差最小的点，计算两者平均值并乘100，不进行插值。
- **归一化 minDCF**：目标先验为0.01、两类错误代价相等时，对不同阈值计算 `FNR + 99 × FPR` 的最小值。

两个指标均越低越好。Embedding 标准化与评分标准化是不同的操作。具体实现见 `experiments/bao_sitw_audit.py::metrics`。

## 21. 实验输出与断点续跑

一次执行全部七组实验：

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

`work/sitw/` 保存输入副本和生成的评分缓存；`results/sitw/` 保存评价指标、参数选择、训练记录及 Adapter 权重。程序在 `paper_tables/` 导出汇总表，并生成结果压缩包。`paper_completion/` 的完成标记用于识别已完成的实验；部分运行可能仅导出部分表格。保持输入、工作目录、输出目录和设备设置一致即可继续运行。变更数据或实验参数后，应使用新的工作目录和结果目录。无需外部预先计算的评分文件。

## 22. 自定义路径与实验设置

| 参数 | 用途 | 程序默认值 |
|---|---|---|
| `--embeddings` | NPZ 数据根目录 | `D:/SITW_Embeddings_v2` |
| `--protocol` | 官方 Eval 协议根目录 | `D:/eval` |
| `--work` | 自动生成的中间数据 | `D:/SITW_WORK_v2` |
| `--out` | 实验输出 | `results/run_v2` |
| `--device` | `auto`、`cuda` 或 `cpu` | `auto` |

本说明中的运行命令通过显式参数覆盖默认目录，直接使用仓库内的数据。例如，检查自行提取的向量：

```bash
python run.py --stage check --embeddings data/SITW_Embeddings --protocol data/SITW/eval --work work/custom --out results/custom
```

评价程序针对本研究协议设计，包括192维向量、固定 Dev 划分、少样本说话人子集及官方 core-core 试验对。若使用其他数据集，需相应调整数据检查、试验对生成及子集定义。扩展方法或超参数时，请修改相关实验配置，并使用独立运行目录。

## 23. 常见问题与复现范围

| 问题 | 处理方式 |
|---|---|
| 找不到 NPZ | 检查 `--embeddings` 是否指向 `01_MFCC_FBank/` 的上一级目录。 |
| 找不到 LST | 检查第11节的三个协议文件及 `--protocol`。 |
| 缺少 `soundfile` | 在当前环境执行 `python -m pip install soundfile`。 |
| 缺少或无法加载 `torchaudio` | 安装与 PyTorch 版本及 CPU/CUDA 构建匹配的版本。 |
| CUDA 不可用 | 检查 PyTorch 构建或指定 `--device cpu`。 |
| 文件已存在或缓存不匹配 | 使用新的工作目录和输出目录；向量提取时使用新的 `--out`。 |
| 音频与标签不匹配 | 检查完整 Dev 音频及标签映射，不应从文件名推断说话人。 |
| NumPy 对象数组兼容问题 | 使用包含可信缓存兼容处理的主入口 `run.py`。 |

Baseline 与实验1–7 已使用发布的向量数据成功执行。SITW Dev/Eval 清单准备、全量 Dev 波形转换，以及 ECAPA-TDNN + MFCC 的小规模真实音频提取均已进行功能验证。尚未建立全部六组模型重新提取后的严格数值一致性，也未完成源域从头训练的端到端验证。软件版本、硬件及随机训练过程可能带来数值差异。

## 24. 引用、致谢与数据使用

使用本研究实现时，请引用配套论文 **Statistical Modeling and Metric Learning for Embedding-Level Cross-Lingual Adaptation in Speaker Verification**，以及所涉及的数据集与模型实现。论文书目信息以正式发表版本为准。

- 用于构建 **CN-Celeb.T** 的 CN-Celeb 数据资源：[官方网站](https://www.cnceleb.org/dataset)与 [OpenSLR 82](https://www.openslr.org/82/)。
- M. McLaren 等，[The Speakers in the Wild (SITW) Speaker Recognition Database](https://www.isca-archive.org/interspeech_2016/mclaren16_interspeech.html)，Interspeech 2016。
- [3D-Speaker](https://github.com/alibaba-damo-academy/3D-Speaker)，说话人识别相关实现。

数据集、衍生向量、元数据、评价协议及第三方实现的使用应遵守各自适用的条款与授权，保留相应署名和版权声明。资源包含于本仓库并不意味着其第三方权利获得额外授权。
