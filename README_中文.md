# Embedding-Level Cross-Lingual Speaker Verification
[English](README.md) | [中文](README_中文.md) | [日本語](README_日本語.md)

## 1. 研究介绍
本项目对应 **Statistical Modeling and Metric Learning for Embedding-Level Cross-Lingual Adaptation in Speaker Verification**。研究重点是在冻结 Speaker Encoder 的前提下，利用中文源域训练模型提取英文 SITW 的说话人向量，比较统计建模、度量学习及评分融合。不需要重新训练 Encoder，也不使用硬编码论文 EER 作为通过条件。

## 2. 框架及三种使用路线
**推荐：直接使用24个预提取 Embeddings 和官方 Eval 协议**，运行 Baseline 与 Experiment 1–7。可选：下载 SITW 音频与六组预训练模型，自行提取。完整路线：从 CN-Celeb 训练六个 Encoder，再提取 SITW 向量。三条路线均进入 `run.py`。

`音频 → MFCC/FBank → 冻结 Encoder → 192维向量 → 域适应 → Scores → EER/minDCF`。仅使用 Dev 拟合和选择参数，Eval 只用于最终评分。

## 3. 项目目录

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
主实验不需要音频推理、CKPT 或 YAML。`experiments/audio/` 中四个脚本保留老师从 Notebook 整理的算法及原 Colab 背景，跨平台使用时运行新的 preprocessing 入口，而非直接执行旧脚本。

保留 V3 的原始默认路径：Embedding 为 `D:/SITW_Embeddings_v2`，协议为 `D:/eval`，自动生成工作目录为 `D:/SITW_WORK_v2`，输出为 `results/run_v2`。其他电脑通过 `--embeddings`、`--protocol`、`--work`、`--out` 指定实际位置（第22节）。已有数据无需搬动。

## 4. 环境配置
建议使用 Conda Python 3.10。首先安装与 CUDA 匹配的 PyTorch 和 torchaudio；Embedding 实验也支持 CPU，但较慢。此前 Windows 环境为 PyTorch 2.4.1。所有命令在项目根目录执行。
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
项目包含必要的 SpeakerLab 模型代码，不需要额外安装整套 3D-Speaker。仅使用可信 NPZ/CKPT，原始缓存可能包含 NumPy pickle 对象数组。

请先按照 PyTorch 官方安装说明，选择与 CPU/CUDA 匹配的 PyTorch 和 torchaudio。实际测试使用 PyTorch 2.4.1，requirements.txt 列出对应的 2.4.1 版本组合。可选 SITW 音频准备需要 soundfile。安装前先激活目标环境。旧 Colab 脚本可能还需要 IPython 和 psutil，本地推荐流程不依赖它们。

## 5. 数据集准备
CN-Celeb：[官方网站](https://www.cnceleb.org/dataset)、[OpenSLR 82](https://www.openslr.org/82/)。下载所需训练划分，分卷压缩包按 aa/ab/ac 顺序合并后解压并核对官方校验值。SITW：[SRI 数据集介绍](https://www.sri.com/publication/speech-natural-language-pubs/the-speakers-in-the-wild-sitw-speaker-recognition-database/)、[原论文](https://www.isca-archive.org/interspeech_2016/mclaren16_interspeech.html)。通过授权渠道获取 Dev/Eval 音频和标注，尚未确认有效的公开直接下载地址。论文称 CN-Celeb2，但 Release YAML 中类别数为2793，而官方 CN-Celeb2 约2000位说话人；如需精确复现预训练，须核实原训练 CSV，不能凭类别数推断训练数据组成。
```text
data/SITW/
├── dev/audio/*.flac
├── dev/keys/...
├── eval/audio/*.flac
├── eval/lists/enroll-core.lst
├── eval/lists/trial-core-core.lst
└── eval/keys/core-core.lst
```
可选预训练：对按说话人组织的音频目录生成 CSV，按实际目录调整 `--speaker-depth`，不要把测试数据扫描进训练集。
```bash
python src/prepare_data.py cn2 --audio-root data/CN-Celeb2/data --speaker-depth 1 --output data/manifests/cn2_train.csv
python src/prepare_data.py verify --manifest data/manifests/cn2_train.csv --split cn2
```


## 6. 声学特征
六组 YAML 指定16 kHz、80维 Kaldi 兼容 MFCC/FBank 与时间均值归一化。Encoder 输出192维向量。源域训练采用3秒随机裁剪或补零。具体实现见 `speakerlab/process/processor.py`；网络及特征参数由外部 YAML 读取。

## 7. Speaker Encoder 训练
原 V3 训练入口和数据验证器要求恰好2793个不同的说话人 ID。精确的源域训练范围需要核对原始训练清单，不能认为 CN-Celeb2 单独就有2793位说话人。可选的从零训练流程尚未完整验证。请使用下载 YAML 的本地副本，按实际情况检查数据/输出路径、增强数据资源和 DataLoader 设置；原训练入口仅覆盖训练 CSV 和实验目录。

```bash
python src/pretrain.py --encoder ecapa --feature mfcc --config "pretrained/Cnceleb2_Pretrained_model/ecapa/mfcc_ecapa_test_10epoch/MFCC+Ecapa_config.yaml" --train-csv data/manifests/cn2_train.csv --exp-dir work/pretrain/ecapa_mfcc --gpu 0
```

## 8. 预训练模型
从已有 [Pretrained Release](https://github.com/1940456253/Embedding-Level-Cross-Lingual-Speaker-Verification/releases/tag/Pretrained) 下载六组 CKPT 和 YAML，解压至 `pretrained/`。此次不改变已有 Release。程序递归查找下列前缀，分别对应 `_config.yaml`、`_model.ckpt`，每个文件只应存在一份。

| Encoder | MFCC YAML / CKPT prefix | FBank YAML / CKPT prefix |
|---|---|---|
| ECAPA-TDNN | `MFCC+Ecapa` | `Fbank+Ecapa` |
| Res2Net | `MFCC+Res2net` | `Fbank+Res2net` |
| X-Vector | `MFCC+TDNN` | `Fbank+TDNN` |
已用真实六组权重和合成输入验证输出192维且数值有限；尚未验证全部真实音频的提取一致性。

## 9. SITW 准备与 Embedding 提取
`data/SITW_Dev_Labels.csv` 来自老师 `train_npy.csv` 的去重 ID/说话人标签映射，保持原始顺序，并非自行推断标签或原始音频。公开前须确认授权；也可提供自己的合法 teacher-style CSV。脚本检查音频与标签一致，采用 seed42 划分、seed20260705 抽样，验证每人最多6条；Eval 包括全部2883条。NPY 是可选的音频缓存，不是 Embedding。

通过 Release 生成六组向量：30秒分块和步长、尾段至少2秒末尾对齐、先平均再 L2 归一化；ECAPA Dev 选择阶段短音频不补零，最终提取和 Res2Net/X-Vector 补零。流式实现避免旧版大内存缓存，解码及批次差异可能影响结果。原 Notebook 衍生代码在 `experiments/audio/`；老师最初的原始数据处理脚本未获取，全量提取尚未验证。

以下命令仅使用新增模块，不修改 run.py。只准备 Dev 时不需要 Eval 音频。`--labels` 可指定合法获取的原始 `train_npy.csv` 或按原顺序排列的 `ID,spk` CSV；标签不是从文件名推断的。NPY 转换会生成音频文件并将 Dev 清单指向这些文件，不修改原始音频。每次提取选择新的输出目录。只提取 Dev 时追加 `--dev-only`（18个 NPZ）；生成全部24个文件需先准备 Dev 和 Eval。若此前只更新了 Dev 清单，完整提取前重新运行完整数据准备。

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

## 10. 预提取 Embeddings（推荐）
24个预提取 NPZ 由维护者在确认授权后单独上传，可从项目获取；此处不假定尚未确定的压缩包名称或具体下载链接。解压到原始默认路径 `D:/SITW_Embeddings_v2`，或自行选择目录并使用 `--embeddings`（第22节）。

| 数据 | 形状 | 说话人数 | 用途 |
|---|---:|---:|---|
| Dev Train | 992×192 | 60 | 拟合 |
| Dev Validation | 354×192 | 59 | 参数选择 |
| Dev All | 1958×192 | 119 | 最终拟合 |
| Eval | 2883×192 | — | 测试 |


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
剩余612条 Dev 音频保留在 Dev All。原始 NPZ schema：Dev 子集及 ECAPA Dev All 使用 `embs,spks,paths`，ECAPA Eval 使用 `embs,utt_ids`，其他最终缓存使用 `embeddings,labels_or_ids`。程序按 ID 对齐协议。

## 11. 官方验证协议
从授权的 SITW Eval 数据中复制三个官方文件即可，无需原始音频。Core-Core 共721,788条 Trials（3,658 Target，718,130 Non-target）。Enrollment 文件映射注册模型与音频，Trial 文件定义配对，Key 文件提供真实标签；程序检查配对一致并按 Key 顺序评分。
```text
eval/  # D:/eval by default
├── lists/enroll-core.lst
├── lists/trial-core-core.lst
└── keys/core-core.lst
```
自行下载 SITW 时可传 `--protocol data/SITW/eval`。官方协议和 Embeddings 未确认许可前，不应直接再分发。

从合法获取的 SITW Eval 官方数据中取得三个文件；原默认目录是 `D:/eval`。其他位置通过 `--protocol` 指定，例如 `--protocol "C:/Speech_Data/sitw/eval"`。快速复现不需要原始音频。

## 12. Baseline 评价
检查全部输入，然后使用余弦相似度及基于 Dev All 的 Embedding 标准化（标准差下限 1e-5）自主计算 EER/minDCF。此阶段不训练 Adapter。结果 `results/run_v2/baseline/independent_scores_metrics.csv`。
```bash
python run.py --stage check
python run.py --stage baseline --device auto
```

以下命令沿用原 Windows 默认路径。新电脑没有相同目录时，请使用第22节的显式路径命令。同一轮实验保持相同 work/out，不同输入使用新目录。

## 13. Experiment 1：单独方法比较
Dev Train 拟合 LDA/PLDA，Validation 选择维度/正则化，Dev All 重新拟合，Eval 测试。训练 SupCon 和 Triplet：原 SupCon 最终 Epoch（MFCC/FBank）ECAPA 4/9、Res2Net 8/4、X-Vector 7/9。LDA 正则 .001/.01/.05/.1/.25/.5；PLDA 维度16/32/48、正则 .01/.05/.1、30次 EM。Triplet margin .1/.3/.5，seed 1234/2027/3407，每设置10 Epoch。对应 `paper_backend.py`、`bao_sitw_losses.py`、`bao_sitw_combinations.py`；输出 `all6_backend_eval.csv`、`combinations_v5_losses/V_Triplet_all6_eval.csv`。


```bash
python run.py --stage paper --experiments 1 --device cuda
```


## 14. Experiment 2：组合与融合
比较 LDA→PLDA 串联、LDA/PLDA/SupCon/Triplet 评分直接融合及标准化融合，包括未适配评分对照。参数选择使用 Dev。对应阶段 A/I/G/M/N/V/R119；`bao_sitw_next.py`、`bao_sitw_complete.py`、`bao_sitw_control.py`；输出 `combinations_v1/`、`combinations_v2/`、`combinations_v3/`、`combinations_v5_baseline_control/`。


```bash
python run.py --stage paper --experiments 2 --device cuda
```


## 15. Experiment 3：少样本
使用老师记录的 `F_subsets.json`，训练10/20/40位说话人，三个子集 seed 1234/2027/3407，另有独立59人 Validation。每方法54种组合；Adapter steps 为0–100（间隔10）及200–1000（间隔100），119人为全量条件。`bao_sitw_complete.py`、`bao_sitw_final.py`、`bao_sitw_control.py`，输出 O/P/AC/R CSV。此阶段耗时较长。


```bash
python run.py --stage paper --experiments 3 --device cuda
```


## 16. Experiment 4：Adapter 结构
比较原 Residual MLP（192→384→192）、Plain MLP、GLU、Residual GLU 及其统计评分融合。对应 `bao_sitw_architecture.py`、`bao_sitw_next.py`，输出 `combinations_v4_plain_mlp/Q_architecture_comparison.csv` 及 K/L。若自行调整结构，请使用新目录。


```bash
python run.py --stage paper --experiments 4 --device cuda
```


## 17. Experiment 5：损失函数
比较 CE、AMSoftmax、AAMSoftmax、Triplet、GE2E、AngularProto、LogisticAL、AlternatingCE、SupCon 和原 SupCon，使用 Dev 训练和验证选择。`bao_sitw_losses.py` 中 GRID、SEEDS、EPOCHS=10、FINAL_SEED=1234；各方法独立、与 LDA 融合、与 LDA+PLDA 融合。输出 `combinations_v5_losses/*_all6_eval.csv`、参数 JSON、轨迹及权重。


```bash
python run.py --stage paper --experiments 5 --device cuda
```


## 18. Experiment 6：额外融合
比较 Z-score+SupCon、标准化及选择权重的融合、PLDA+SupCon/Triplet 以及 LDA+PLDA+SupCon+Triplet 四路融合。按原设置验证评分尺度、等权及0.1网格权重。阶段 G/H/M/N/AF 及依赖损失；代码 `bao_sitw_next.py`、`bao_sitw_complete.py`、`bao_sitw_final.py`，输出 `combinations_v6_final/AF_all6_eval.csv` 等。


```bash
python run.py --stage paper --experiments 6 --device cuda
```


## 19. Experiment 7：NPLDA
目标域训练的神经 PLDA 变体，并非另一篇 NPLDA 论文的严格复现。按 Dev EER 或 minDCF 选择，比较与 LDA 及度量学习融合。`bao_sitw_losses.py` 中 slope 2/10、anchor 0/.05；阶段 AB/AG 及损失依赖，输出 `combinations_v5_losses/AB_NPLDA_all6_eval.csv`、`combinations_v6_final/AG_all6_eval.csv`。


```bash
python run.py --stage paper --experiments 7 --device cuda
```


## 20. 评价指标
EER (%) 为 ROC 中 FPR 与 FNR 最接近点的平均值乘100（原实现不插值）。归一化 minDCF 使用目标先验0.01、相等代价：min(FNR+99FPR)。`bao_sitw_audit.py::metrics`。Embedding 标准化与评分标准化是两种不同操作；两个指标均越低越好，但排名可能不同。

## 21. 输出与断点续跑
`D:/SITW_WORK_v2` 保存输入映射及自主生成评分缓存，`results/run_v2/independent_scores_metrics.csv` 和 `*_final_adapter.pt` 由评分阶段生成。`results/run_v2/paper/` 含每种方法 CSV/JSON/NPZ/PT、`paper_completion/experiment_N.json`、`paper_tables/` 和 `paper_results.zip`（CSV/JSON）。完成标记和结果文件一起核对；未完成实验可能只生成部分表格。保持相同工作目录、输出及设备可复用已完成阶段，改变设置时使用新的两个目录。无需老师历史 Scores。一次运行全部实验：
```bash
python run.py --stage paper --experiments 1 2 3 4 5 6 7 --device cuda
```


## 22. 自定义数据和参数
支持自定义路径，如下 Windows 外部数据示例；同一实验保持参数一致。目前论文运行器仍限制原 SITW 样本规模、官方 Trials、192维及固定少样本集合，支持相同协议下自己提取的 Embedding。不同数据集需修改尺寸检查和少样本生成逻辑。调整各实验代码中的网格并新建输出目录，不应覆盖已完成结果。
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

## 23. 常见问题与验证
缺少 LST：检查 `--protocol`；缺少 NPZ：核对根目录及命名；`numpy._core`：入口包含可信对象缓存的兼容补丁；CUDA 不可用：`--device cpu`；缓存冲突：使用新的 work/out；模型缺失：核对 YAML/CKPT 前缀。

缺少 `soundfile`：在已激活的环境中运行 `python -m pip install soundfile`。缺少 `torchaudio`：安装与 torch 版本及 CPU/CUDA 构建匹配的版本（第4节），不要单独升级 torch。

验证状态：Windows V3 的 Baseline 及 Experiment 1–7 均运行完成，主要结果已抽查，未逐项核对所有论文表格。新增模块成功读取1958条 Dev 和2883条 Eval 音频，生成992/354/1958条 Dev 清单，完成全量 Dev NPY 转换，并使用真实音频完成 ECAPA-TDNN+MFCC 小规模提取（生成4个 NPZ）。全部六组的全量提取与源域从零训练尚未完成端到端验证；新增提取逻辑由原 Notebook 移植，未确认重新提取向量与原始向量数值完全一致。

## 24. 引用、致谢与数据许可
引用本文（正式发表后补充书目信息）、CN-Celeb 数据集、McLaren 等 *The Speakers in the Wild (SITW) Speaker Recognition Database*, Interspeech 2016 及 [3D-Speaker](https://github.com/alibaba-damo-academy/3D-Speaker)。保留原作者声明。公开前确认作者及数据许可对 Embeddings、`SITW_Dev_Labels.csv`、官方协议、固定说话人子集的授权。此代码包不附原音频、权重或官方协议，不代表第三方代码自动获得新的许可。
