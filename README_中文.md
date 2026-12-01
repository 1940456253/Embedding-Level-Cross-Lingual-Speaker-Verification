# 说话人验证的嵌入层跨语言适配

语言：[English](./README.md) | **中文** | [日本語](./README_日本語.md)

本项目对应论文 *Statistical Modeling and Metric Learning for Embedding-Level Cross-Lingual Adaptation in Speaker Verification*，仅包含 CN-Celeb2 → SITW、MFCC/FBank 两种特征、ECAPA-TDNN/Res2Net/X-Vector 三个模型。可直接在 PyCharm 中打开项目根目录，将运行工作目录设为项目根目录，并给 `src/` 下的入口脚本设置参数。

## 环境和文件

沿用原说话人模型的 Python/PyTorch 环境：先安装与 CUDA/CPU 匹配的 `torch`、`torchaudio`，再执行 `pip install -r requirements.txt`。预训练需要 CUDA GPU；提取和适配可在 CPU 运行，但速度较慢。`configs/pretrain/` 有六份配置，`speakerlab/` 有模型及训练依赖，`src/` 包含数据检查、训练入口、embedding 提取及核心适配方法。**项目不包含数据、预训练权重、embedding 或历史结果。** 六组权重准备在 GitHub Releases 发布；当前压缩包里没有权重，请勿把空的 `checkpoints/` 当成已发布。

## 输入准备

音频须为 16 kHz。CSV 内 `path` 使用当前电脑上真实存在的音频绝对路径：

| 文件 | 必需列 | 用途 |
| --- | --- | --- |
| `data/cn2_train.csv` | `ID,path,spk` | CN-Celeb2 训练，六份配置要求 2,793 个说话人 |
| `data/sitw_dev.csv` | `ID,path,spk` | 带说话人标签的 SITW Dev，用于适配和参数选择 |
| `data/sitw_eval.csv` | `ID,path` | SITW Eval，`ID` 必须与官方列表中的音频文件名（无扩展名）一致 |
| `enroll-core.lst`、`core-core.lst` | SITW 官方协议 | Eval 注册语音映射与试验标签 |

`ID` 在每份 CSV 中不可重复。程序**不会从音频文件名猜测 SITW Dev 的说话人标签**；请用有权使用的 Dev 标签。论文使用特定的 119 位说话人、1,958 条 Dev 语音；若数据版本或清单不同，不能宣称复现论文数值。Eval 标签只用于最终计算指标，不能用于参数选择。

## 运行顺序

1. 先生成三个 CSV。CN-Celeb2 默认从 `音频根目录/说话人ID/.../音频.wav` 读取，目录不同可用 `--speaker-depth` 更改说话人层级，或自行准备 CSV。SITW Dev 需要老师原来的 `train_npy.csv`（列为 `spk,path`）加相应的 16 kHz NPY 音频；也可用 `utt2spk` 加合法取得的 Dev WAV/FLAC。SITW Eval 使用官方 core-core 协议及 Eval WAV/FLAC。不会从文件名猜测 Dev 说话人。

```bash
python src/prepare_data.py cn2 --audio-root CN2音频目录 --output data/cn2_train.csv
python src/prepare_data.py sitw-dev --audio-root SITW_DEV音频目录 --labels train_npy.csv或utt2spk --output data/sitw_dev.csv
python src/prepare_data.py sitw-eval --audio-root SITW_EVAL音频目录 --enroll-list SITW_EVAL目录/lists/enroll-core.lst --trial-key SITW_EVAL目录/keys/core-core.lst --output data/sitw_eval.csv
python src/prepare_data.py verify --split cn2 --manifest data/cn2_train.csv
python src/prepare_data.py verify --split dev --manifest data/sitw_dev.csv
python src/prepare_data.py verify --split eval --manifest data/sitw_eval.csv
```

2. 从 GitHub Releases 下载对应的六份 `embedding_model.ckpt`。如需自行从零训练，可对六种模型与特征组合分别运行（以下以 ECAPA + FBank 为例）：

```bash
python src/pretrain.py --encoder ecapa --feature fbank --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/ecapa_fbank --gpu 0
```

3. 对每个组合用**同一个权重**分别提取 Dev 和 Eval embedding：

```bash
python src/extract_embeddings.py --encoder ecapa --feature fbank --checkpoint checkpoints/ecapa_fbank/embedding_model.ckpt --split dev --manifest data/sitw_dev.csv --output outputs/embeddings/ecapa_fbank_dev.npz
python src/extract_embeddings.py --encoder ecapa --feature fbank --checkpoint checkpoints/ecapa_fbank/embedding_model.ckpt --split eval --manifest data/sitw_eval.csv --output outputs/embeddings/ecapa_fbank_eval.npz
```

将 `ecapa` 改为 `res2net` 或 `xvector`，将 `fbank` 改为 `mfcc`，完成全部六组。提取过程按 30 秒分块，短语音补零；尾部剩余不少于 2 秒时另取一个末尾对齐的块，再对原始块 embedding 求平均。

4. 运行 LDA、PLDA、监督对比学习、三元组损失适配及 SITW 官方 core-core 评估：

```bash
python src/adapt.py --embedding-root outputs/embeddings --enroll-list SITW_EVAL目录/lists/enroll-core.lst --trial-key SITW_EVAL目录/keys/core-core.lst --output outputs/adaptation
```

可加 `--encoder ecapa --feature fbank --max-epochs 1` 先检查单组流程。六组完整运行较耗时。输出包含分数、EER、MinDCF、Dev 选择的设置及适配器权重。

## 当前边界

本地命令行主流程实现了老师论文的**核心**统计和度量学习方法，但不声称已跑通论文全部七类扩展实验（包括架构、损失、少量说话人等消融）。老师原实验代码依赖旧 Colab 缓存及固定路径，不能直接当作新的从零入口。这里没有真实数据、六组权重和 PyTorch 运行环境，因此尚未完成端到端数值复现。公开前还需核查上游代码许可、模型权重再分发权和数据集条款。

## 从头复现实验：精确运行顺序

在 PyCharm 中打开本项目文件夹，选定已经安装匹配版本 `torch` 与 `torchaudio` 的解释器。每次运行 `src/*.py` 时将**工作目录设为项目根目录**；把下列命令中脚本名之后的文字放入 PyCharm 的运行参数。先运行 `pip install -r requirements.txt`。下列 `PATH_...` 要换成自己的真实路径，若含空格用英文双引号括起；Windows 可以使用 `C:\...` 的绝对路径。

**第 1 步：生成并检查三个数据 CSV。** 先下载并解压 CN-Celeb2、SITW Dev、SITW Eval。Dev 标签可来自老师使用的 `train_npy.csv`（`spk,path`），重复行会按音频 ID 合并；对应音频可以是 `.npy`（必须确认原数据为 16 kHz）、`.wav` 或 `.flac`。也可提供 `utt2spk`。Eval 使用官方 `enroll-core.lst` 和 `core-core.lst`，自动收集试验中用到的语音；缺少音频或 ID 冲突时会报错。**仅有无标签的 Dev 音频无法生成训练用说话人标签。**

```bash
python src/prepare_data.py cn2 --audio-root PATH_CN2_AUDIO --output data/cn2_train.csv
python src/prepare_data.py sitw-dev --audio-root PATH_SITW_DEV_AUDIO --labels PATH_TRAIN_NPY_CSV_OR_UTT2SPK --output data/sitw_dev.csv
python src/prepare_data.py sitw-eval --audio-root PATH_SITW_EVAL_AUDIO --enroll-list PATH_SITW_EVAL/lists/enroll-core.lst --trial-key PATH_SITW_EVAL/keys/core-core.lst --output data/sitw_eval.csv
python src/prepare_data.py verify --split cn2 --manifest data/cn2_train.csv
python src/prepare_data.py verify --split dev --manifest data/sitw_dev.csv
python src/prepare_data.py verify --split eval --manifest data/sitw_eval.csv
```

检查 `data/cn2_train.csv` 是否为 2,793 位说话人。若 CN2 的一级目录不是说话人 ID，生成时加 `--speaker-depth 2` 等，检查 CSV 后再训练。六组适配方法只使用 SITW Dev/Eval embedding；**CN-Celeb2 embedding 不需另外提取**，CN2 数据用于可选的从零预训练。

**第 2 步：取得六份预训练权重。** 如果六份 `embedding_model.ckpt` 已上传 GitHub Releases，分别下载并放在 `checkpoints/ecapa_mfcc/`、`ecapa_fbank/`、`res2net_mfcc/`、`res2net_fbank/`、`xvector_mfcc/`、`xvector_fbank/` 下。**目前压缩包内没有权重，Releases 尚未在此工程中配置。** 没有权重时可在 CUDA 机器上依次运行以下六条，从 CN-Celeb2 重新训练：

```bash
python src/pretrain.py --encoder ecapa --feature mfcc --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/ecapa_mfcc --gpu 0
python src/pretrain.py --encoder ecapa --feature fbank --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/ecapa_fbank --gpu 0
python src/pretrain.py --encoder res2net --feature mfcc --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/res2net_mfcc --gpu 0
python src/pretrain.py --encoder res2net --feature fbank --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/res2net_fbank --gpu 0
python src/pretrain.py --encoder xvector --feature mfcc --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/xvector_mfcc --gpu 0
python src/pretrain.py --encoder xvector --feature fbank --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/xvector_fbank --gpu 0
```

完整训练 10 个 epoch 后，各自的权重一般在 `outputs/pretrain/模型_特征/models/CKPT-EPOCH-10-00/embedding_model.ckpt`。如果后缀不是 `00`，以实际的 `CKPT-EPOCH-10-*` 目录为准。自行训练时，在下一步把 `--checkpoint` 换成对应文件的实际路径。**模型和特征必须逐一对应，不能交叉使用权重。**

**第 3 步：提取 12 个 embedding 文件。** 六个组合，每组先 Dev 后 Eval，且使用同一份权重。下面展示从 Releases 下载权重并按上面目录放置后的完整命令；自行训练时仅替换 `--checkpoint` 路径。每条完成后才运行下一条：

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

完成后 `outputs/embeddings/` 应有 12 个 `.npz`。每个文件包含 192 维 utterance embedding 和语音 ID；Dev 还包含说话人 ID。若 Dev 是 NPY，文件自身没有采样率信息，务必确认源数据确实为 16 kHz。Eval 必须保留官方文件名对应的 `ID`。

**第 4 步：运行核心适配与正式评估。** 在 12 个 NPZ 准备齐全后运行：

```bash
python src/adapt.py --embedding-root outputs/embeddings --enroll-list PATH_SITW_EVAL/lists/enroll-core.lst --trial-key PATH_SITW_EVAL/keys/core-core.lst --output outputs/adaptation --max-epochs 10
```

先做一次流程检查可附加 `--encoder ecapa --feature fbank --max-epochs 1`，但这**不是论文结果**。完整运行时，脚本对每组先用 Dev 的 60/59 位说话人分离数据选参数，再用全部 Dev 训练选定方法，最后只在 SITW Eval 官方 core-core 协议上计算分数。预训练模型保持冻结，Eval 标签不参与选择。

**第 5 步：检查结果。** 总表是 `outputs/adaptation/all6_metrics.csv`；每组还有 `模型_特征_metrics.csv`、`_scores.npz`、`_selected.json`、`_supcon.pt`、`_triplet.pt`。核对六组各自的 `Unadapted`、`LDA`、`PLDA`、`SUPCON`、`TRIPLET`、`LDA+SupCon`、`LDA+Triplet`，EER(%) 和 MinDCF 越低越好。该入口只覆盖论文的**核心方法比较**；LDA→PLDA、更多分数组合、说话人数消融、适配器架构/损失消融、NPLDA 等扩展实验尚未接入，不能把此 CSV 当作论文全部七组表格的直接复现。
