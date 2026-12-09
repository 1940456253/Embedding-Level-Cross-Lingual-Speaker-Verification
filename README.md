# Embedding-Level Cross-Lingual Speaker Verification

[English](README.md) | [简体中文](README_中文.md) | [日本語](README_日本語.md)

**Statistical Modeling and Metric Learning for Embedding-Level Cross-Lingual Adaptation in Speaker Verification**

## 1. Introduction

This repository provides the research implementation and experimental resources for embedding-level cross-lingual adaptation in speaker verification. Speaker encoders pretrained on the Chinese-language CN-Celeb.T training set are applied to the English-language Speakers in the Wild (SITW) corpus. The encoders remain frozen during target-domain adaptation. The study investigates statistical modeling, metric-learning adapters, and score fusion across six encoder–feature configurations.

## 2. Framework and quick start

**Recommended workflow: use the pre-extracted embeddings included in the repository.** No raw audio, source-domain training, or pretrained checkpoint is required to run the embedding-level experiments. Obtain the three official SITW Eval protocol files described in Section 11 and install the dependencies in Section 4.


```text
Speech → MFCC / FBank → Frozen speaker encoder → 192-D embedding
      → Embedding-level adaptation → Verification score → EER / minDCF
```


| Workflow | Required resources | Purpose |
|---|---|---|
| A. Embedding-level adaptation (recommended) | Bundled NPZ files; official Eval protocol | Baseline and Experiments 1–7 |
| B. Independent embedding extraction | Authorized SITW audio and labels; six pretrained checkpoints and YAMLs | Generate embeddings from speech |
| C. Source-domain training | CN-Celeb.T training data and model configurations; resources for workflow B | Train speaker encoders from scratch |

After cloning and installing the environment, place the official protocol under `data/SITW/eval/` or change `--protocol` to its actual location. From the repository root:

```bash
python run.py --stage check --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
python run.py --stage baseline --device auto --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
python run.py --stage paper --experiments 1 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```


The commands explicitly specify input and output paths, so no particular drive letter is required. Use the same work/output directories for all subsequent experiments. Sections 13–19 provide the individual experiment commands.

## 3. Repository structure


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


The tree lists the principal files. `preprocessing/` prepares SITW manifests and extracts embeddings; `speakerlab/` contains the encoder and training implementation; `experiments/` implements adaptation and evaluation. `experiments/audio/` contains notebook-oriented implementations for the audio extraction protocol; the recommended local interface is `preprocessing/`. The main experiment entry point is `run.py`. Generated directories such as `work/`, `results/`, and `data/manifests/` are not required inputs; regenerate manifests for the local dataset location.

## 4. Environment setup

Python 3.10 is recommended. Install a matched PyTorch/torchaudio pair for the intended device. The dependency specification pins both to 2.4.1. The following is an example using Conda and CUDA 12.1 wheels (choose a compatible build for your system using the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/)).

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

For CPU-only execution, replace the wheel index with `https://download.pytorch.org/whl/cpu` and use `--device cpu`. The embedding-level experiments can be computationally intensive on CPU. A separate 3D-Speaker installation is not required for the bundled implementation. Load only trusted NPZ and checkpoint files, because some distributed NumPy caches contain object arrays.

## 5. Dataset preparation

Dataset resources: [CN-Celeb official website](https://www.cnceleb.org/dataset) · [CN-Celeb data downloads (OpenSLR 82)](https://www.openslr.org/82/) · [SITW dataset description](https://www.sri.com/publication/speech-natural-language-pubs/the-speakers-in-the-wild-sitw-speaker-recognition-database/) · [SITW paper](https://www.isca-archive.org/interspeech_2016/mclaren16_interspeech.html).

Obtain SITW Dev and Eval from an authorized distribution. For the recommended workflow only the Eval lists and key are required; for extraction obtain the audio as well. An example local layout is:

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

Following the terminology in the paper, **CN-Celeb.T** denotes the source-domain training set comprising the development set of CN-Celeb1 and the complete CN-Celeb2 dataset, with **2,793 speakers** in total. Obtain these resources from the dataset provider, extract the archive parts according to the provider's instructions, and organize the CN-Celeb.T audio by speaker. Keep the CN-Celeb1 evaluation partition separate from source training. No raw speech is distributed in this repository.

## 6. Acoustic features

The six configurations combine ECAPA-TDNN, Res2Net, and X-Vector with MFCC and FBank. The supplied configurations use 16 kHz audio, 80-dimensional Kaldi-compatible acoustic features and temporal mean normalization. Source-domain training uses 3-second crops or zero padding. The encoder output dimension is 192. See `speakerlab/process/processor.py` and the configuration files accompanying the checkpoints.

## 7. Speaker encoder training (optional)

The supplied training configurations and launcher require **2,793 distinct speaker IDs**, corresponding to **CN-Celeb.T** as defined in Section 5. Prepare the training manifest from this partition and verify the speaker identities before training. The command-line selector `cn2`, the `--split cn2` value, and the example filename `cn2_train.csv` are retained to match the existing implementation; all refer here to the CN-Celeb.T training workflow.

Generate a manifest from the selected speaker-organized training directory (`--speaker-depth` must match its layout), then verify its speaker count:

```bash
python src/prepare_data.py cn2 --audio-root data/CN-Celeb/train --speaker-depth 1 --output data/manifests/cn2_train.csv
python src/prepare_data.py verify --manifest data/manifests/cn2_train.csv --split cn2
```

Download the model YAMLs (Section 8), copy the desired configuration to the indicated path, and review data paths, augmentation resources, output settings and DataLoader options. Example for ECAPA-TDNN with MFCC:

```bash
python src/pretrain.py --encoder ecapa --feature mfcc --config "pretrained/MFCC+Ecapa_config.yaml" --train-csv data/manifests/cn2_train.csv --exp-dir work/pretrain/ecapa_mfcc --gpu 0
```

Use `--encoder ecapa|res2net|xvector` and `--feature mfcc|fbank` with the corresponding YAML and a separate experiment directory. The launcher overrides the training CSV and experiment directory; other settings are specified by the YAML. Training from scratch is not necessary for the adaptation experiments and has not been validated end to end.

## 8. Pretrained models

The six speaker encoders pretrained on **CN-Celeb.T** and their configurations are available from [GitHub Releases](https://github.com/1940456253/Embedding-Level-Cross-Lingual-Speaker-Verification/releases). Unpack the files under a local directory such as `pretrained/`. The extraction interface searches recursively for exactly one `_config.yaml` and one `_model.ckpt` per prefix:

| Encoder | MFCC | FBank |
|---|---|---|
| ECAPA-TDNN | `MFCC+Ecapa` | `Fbank+Ecapa` |
| Res2Net | `MFCC+Res2net` | `Fbank+Res2net` |
| X-Vector | `MFCC+TDNN` | `Fbank+TDNN` |

For example, `MFCC+Ecapa_config.yaml` and `MFCC+Ecapa_model.ckpt`. Use the same frozen checkpoint for all target-domain splits of a given system.

## 9. SITW preparation and embedding extraction

### 9.1 Development data and speaker labels

`data/SITW_Dev_Labels.csv` provides the utterance-to-speaker mapping used in this study. Each record identifies an utterance (`ID`) and its speaker (`spk`). The mapping preserves the ordering of the study's development set and enables independent preparation of the same speaker-disjoint partitions. It contains metadata, not speech waveforms. Speaker identities are not inferred from filenames.

Prepare Dev alone, without Eval audio:

```bash
python preprocessing/prepare_sitw.py --sitw data/SITW --dev-only
```

For all splits, run:

```bash
python preprocessing/prepare_sitw.py --sitw data/SITW
```

The `--labels` option also accepts an authorized CSV with `ID,spk` or `path,spk` columns in the study's ordering; conflicting labels or incomplete audio coverage are rejected. The default output directory is `data/manifests/`. Dev manifests contain `ID,path,spk`; Eval contains `ID,path`. Paths refer to the local audio files.

```bash
python preprocessing/prepare_sitw.py --sitw data/SITW --labels data/SITW_Dev_Labels.csv --out data/manifests
```

The speaker split uses seed 42, and validation subsampling uses seed 20260705 with at most six utterances per speaker. See Section 10 for split sizes. A complete Dev preparation must yield 992 training, 354 validation and 1,958 full-development utterances.

### 9.2 Optional waveform conversion

Convert Dev audio to single-channel (first channel), 16 kHz float32 NPY waveforms:

```bash
python preprocessing/prepare_sitw.py --sitw data/SITW --dev-only --npy-dir data/dev_npy/audio
```

This writes new files and updates the Dev manifests; it does not modify the source audio. NPY waveforms are distinct from embedding NPZ files. If generating all 24 embeddings after a Dev-only preparation, ensure a current `Eval.csv` exists by preparing the full dataset first. Existing NPY audio may be used with `--dev-audio`; its sample rate must already be 16 kHz.

### 9.3 Embedding extraction

Audio is divided into 30-second chunks with a 30-second hop. When at least two seconds remain, an additional end-aligned chunk is included. Short utterances are zero-padded except for the ECAPA-TDNN Dev Train/Validation extraction convention. The encoder is frozen; raw chunk embeddings are averaged and L2-normalized to obtain a 192-dimensional utterance representation.

Extract all six systems and all four splits:

```bash
python preprocessing/extract_all.py --models pretrained --manifests data/manifests --device cuda --out data/SITW_Embeddings
```

To extract Dev only (18 NPZ files):

```bash
python preprocessing/extract_all.py --models pretrained --dev-only --device cuda --out data/SITW_Dev_Embeddings
```

To extract a single encoder–feature configuration (four NPZ files):

```bash
python preprocessing/extract_all.py --models pretrained --encoder ECAPA-TDNN --feature MFCC --device cuda --out data/SITW_ECAPA_MFCC
```

Each command writes to a separate output directory and refuses to overwrite existing NPZ files. Use `--embeddings data/SITW_Embeddings` with `run.py` if evaluating independently extracted data, and select new work/output directories. The bundled pre-extracted embeddings remain the recommended input for reproducing the reported adaptation experiments.

## 10. Pre-extracted embeddings (recommended)

The repository includes the 24 NPZ files required for the study under [`SITW_Embeddings/01_MFCC_FBank/`](SITW_Embeddings/01_MFCC_FBank). The root passed to `--embeddings` is `SITW_Embeddings`, not `01_MFCC_FBank`. Additional AFSC resources under `02_AFSC_Extra/` are not used by Experiments 1–7.

| Split | Matrix shape | Speakers | Role |
|---|---:|---:|---|
| Dev Train | 992 × 192 | 60 | Adaptation fitting |
| Dev Validation | 354 × 192 | 59 | Model/parameter selection |
| Dev All | 1,958 × 192 | 119 | Final fitting |
| Eval | 2,883 × 192 | — | Official evaluation |

The training and validation speakers do not overlap. Validation uses a subset of the available utterances; the remaining 612 Dev utterances are retained in Dev All. The validation set defines 7,756 controlled trials, including 885 target trials.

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

Each of the six system directories contains four files named `<Encoder>_<Feature>_<Split>.npz`. The loader accommodates the distributed schema conventions (`embs`, `spks`, `paths`; `embs`, `utt_ids`; or `embeddings`, `labels_or_ids`). Evaluation utterances are matched by ID, not merely row position.

## 11. Official evaluation protocol

Obtain the following files from the official, authorized SITW Eval distribution. They are not included in the repository. No raw Eval audio is necessary when using the bundled embeddings.

```text
data/SITW/eval/
├── lists/
│   ├── enroll-core.lst
│   └── trial-core-core.lst
└── keys/
    └── core-core.lst
```

`enroll-core.lst` maps enrollment models to utterances; `trial-core-core.lst` defines trials; `core-core.lst` provides ground-truth target/non-target labels. The core-core protocol contains 721,788 trials (3,658 target, 718,130 non-target). The implementation checks the trial/key pair sets and evaluates in key order. Point `--protocol` to the directory containing `lists/` and `keys/`.

## 12. Baseline evaluation

The check stage validates the required inputs for all six systems. The baseline stage calculates cosine similarity and component-wise embedding standardization, fitting the mean and standard deviation on Dev All with a standard-deviation floor of 1e-5. No adapter is trained in this stage. Results are computed from the supplied embeddings and protocol.

```bash
python run.py --stage check --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
python run.py --stage baseline --device auto --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

Output: `results/sitw/baseline/independent_scores_metrics.csv`. The following experiments use `results/sitw/paper/` for detailed results. The `paper` stage also generates the prerequisite SupCon adapters and scores; these are reused when the run configuration is unchanged.

## 13. Experiment 1 — Individual adaptation methods

Compare Linear Discriminant Analysis (LDA), Probabilistic LDA (PLDA), supervised contrastive learning (SupCon), and Triplet loss. Fit statistical models on Dev Train, select hyperparameters on Dev Validation, and refit on Dev All. The LDA regularization grid is {0.001, 0.01, 0.05, 0.1, 0.25, 0.5}; PLDA uses dimensions {16, 32, 48}, regularization {0.01, 0.05, 0.1}, and 30 EM iterations. The main SupCon adapters use the selected final epoch counts (MFCC/FBank): ECAPA-TDNN 4/9, Res2Net 8/4, X-Vector 7/9. Triplet explores margins 0.1, 0.3, 0.5 over seeds 1234, 2027, 3407 and up to 10 epochs.

**Implementation:** `paper_backend.py`, `bao_sitw_losses.py`, `bao_sitw_combinations.py`

**Representative outputs:** `all6_backend_eval.csv`, `combinations_v5_losses/V_Triplet_all6_eval.csv`

```bash
python run.py --stage paper --experiments 1 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 14. Experiment 2 — Combination of adaptation methods

Evaluate sequential LDA → PLDA, direct score fusion, and standardized-score fusion across statistical and metric-learning methods. Include unadapted-score controls to assess the contribution of adaptation. Fit normalization statistics and select any tunable weights using Dev, not Eval.

**Implementation:** `bao_sitw_next.py`, `bao_sitw_complete.py`, `bao_sitw_control.py`

**Representative outputs:** `combinations_v1/`, `combinations_v2/`, `combinations_v3/`, `combinations_v5_baseline_control/`

```bash
python run.py --stage paper --experiments 2 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 15. Experiment 3 — Limited target-domain training data

Study adaptation with 10, 20 and 40 training speakers, using the fixed subsets in `experiments/F_subsets.json` and seeds 1234, 2027, 3407. Each method is evaluated across 54 low-resource conditions (six systems × three sizes × three subsets). The 59-speaker validation partition remains separate. Candidate adapter updates are 0–100 in increments of 10 and 200–1000 in increments of 100. The 119-speaker condition provides the full-data comparison. This experiment is computationally intensive.

**Implementation:** `bao_sitw_complete.py`, `bao_sitw_final.py`, `bao_sitw_control.py`

**Representative outputs:** O/P/AC/R result tables

```bash
python run.py --stage paper --experiments 3 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 16. Experiment 4 — Adapter architectures

Compare plain MLP, plain GLU, residual GLU and residual MLP (192 → 384 → 192), both as standalone adapters and in combination with statistical scores.

**Implementation:** `bao_sitw_architecture.py`, `bao_sitw_next.py`

**Representative outputs:** `combinations_v4_plain_mlp/Q_architecture_comparison.csv`, K/L tables

```bash
python run.py --stage paper --experiments 4 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 17. Experiment 5 — Training objectives

Compare cross-entropy (CE), AM-Softmax, AAM-Softmax, Triplet, GE2E, Angular Prototypical, Logistic Affinity, alternating classification and SupCon, including the main SupCon configuration. Candidate objectives and hyperparameters are defined in `GRID` in `bao_sitw_losses.py`. Selection uses three seeds and up to 10 epochs; the final fit uses seed 1234. Evaluate standalone scores, fusion with LDA, and fusion with LDA + PLDA.

**Implementation:** `bao_sitw_losses.py`

**Representative outputs:** `combinations_v5_losses/*_all6_eval.csv`, selection JSON files, training histories and model states

```bash
python run.py --stage paper --experiments 5 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 18. Experiment 6 — Score-fusion strategies

Examine component-wise embedding standardization, Z-score + SupCon, score standardization, equal-weight and Dev-selected fusion weights, PLDA with metric-learning scores, and four-way LDA + PLDA + SupCon + Triplet fusion. Where weights are selected, the grid uses increments of 0.1 and weights sum to one.

**Implementation:** `bao_sitw_next.py`, `bao_sitw_complete.py`, `bao_sitw_final.py`

**Representative outputs:** `combinations_v6_final/AF_all6_eval.csv` and associated fusion tables

```bash
python run.py --stage paper --experiments 6 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 19. Experiment 7 — Neural PLDA

Evaluate the target-domain neural PLDA (NPLDA) variant used in this study, including selection by EER and minDCF and fusion with LDA and metric-learning scores. The search grid includes slopes 2 and 10 and anchor coefficients 0 and 0.05. This is a study-specific NPLDA implementation, not a claim of exact replication of an external implementation.

**Implementation:** `bao_sitw_losses.py`, `bao_sitw_final.py`

**Representative outputs:** `combinations_v5_losses/AB_NPLDA_all6_eval.csv`, `combinations_v6_final/AG_all6_eval.csv`

```bash
python run.py --stage paper --experiments 7 --device cuda --embeddings SITW_Embeddings --protocol data/SITW/eval --work work/sitw --out results/sitw
```

## 20. Evaluation metrics

- **EER (%)**: 100 times the mean of FPR and FNR at the ROC point where their absolute difference is smallest, without interpolation.
- **Normalized minDCF**: minimum of `FNR + 99 × FPR` over thresholds, with target prior 0.01 and equal error costs.

Both metrics are lower-is-better. Embedding standardization and score standardization are distinct operations. See `experiments/bao_sitw_audit.py::metrics` for the implementation.

## 21. Results and resuming experiments

To execute the entire experimental suite:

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

`work/sitw/` stores copied inputs and generated score caches; `results/sitw/` contains evaluation metrics, selected settings, training records and adapter weights. The runner exports aggregated tables under `paper_tables/` and a results archive. Completion markers in `paper_completion/` identify completed experiments. A partial run may produce only a subset of the tables. Reuse the same input, work, output and device settings to resume. Use fresh work and output directories after changing inputs or experimental settings. Previously computed external scores are not required.

## 22. Custom paths and experimental settings

| Argument | Purpose | Program default |
|---|---|---|
| `--embeddings` | Root of NPZ directory tree | `D:/SITW_Embeddings_v2` |
| `--protocol` | Official Eval protocol root | `D:/eval` |
| `--work` | Generated intermediate data | `D:/SITW_WORK_v2` |
| `--out` | Evaluation results | `results/run_v2` |
| `--device` | `auto`, `cuda`, or `cpu` | `auto` |

The explicit paths in this README override the defaults and use the distributed embeddings directly. For independently extracted embeddings, for example:

```bash
python run.py --stage check --embeddings data/SITW_Embeddings --protocol data/SITW/eval --work work/custom --out results/custom
```

The evaluation runner is designed for the study protocol (192-dimensional embeddings, fixed Dev partitions, specified few-speaker subsets and official core-core trials). Other datasets require corresponding changes to the dataset checks, trial construction and subset definitions. For methodological extensions, modify the relevant experiment configuration and use an independent run directory.

## 23. Troubleshooting and reproducibility scope

| Issue | Resolution |
|---|---|
| Missing NPZ | Verify `--embeddings` points to the parent of `01_MFCC_FBank/`. |
| Missing LST | Verify the three official files in Section 11 and `--protocol`. |
| Missing `soundfile` | Install it in the active environment with `python -m pip install soundfile`. |
| Missing or incompatible `torchaudio` | Install the matching PyTorch version and CPU/CUDA build. |
| CUDA unavailable | Check the installed PyTorch build or select `--device cpu`. |
| Existing files or cache mismatch | Choose new work and output directories. For extraction, use a new `--out`. |
| Audio/label mismatch | Check the complete Dev audio set and label mapping; do not infer speaker IDs from filenames. |
| NumPy object-array compatibility | Use the main `run.py` entry point, which includes compatibility handling for trusted NumPy caches. |

The baseline and Experiments 1–7 have been executed successfully with the distributed embedding data. SITW Dev/Eval manifest preparation and full Dev waveform conversion have been tested, as has real-audio ECAPA-TDNN/MFCC extraction on a small subset. Exact numerical equivalence after independently re-extracting all six systems and full source-domain retraining have not been established. Numerical results may vary with software, hardware and stochastic training.

## 24. Citation, acknowledgements and data usage

When using this implementation, please cite the accompanying study, **Statistical Modeling and Metric Learning for Embedding-Level Cross-Lingual Adaptation in Speaker Verification**, together with the relevant datasets and model implementations. Bibliographic details of the accompanying study should be taken from its published version when available.

- CN-Celeb resources used to construct **CN-Celeb.T**: [official website](https://www.cnceleb.org/dataset) and [OpenSLR 82](https://www.openslr.org/82/).
- M. McLaren et al., [The Speakers in the Wild (SITW) Speaker Recognition Database](https://www.isca-archive.org/interspeech_2016/mclaren16_interspeech.html), Interspeech 2016.
- [3D-Speaker](https://github.com/alibaba-damo-academy/3D-Speaker), for the speaker recognition implementation.

Use datasets, derived embeddings, metadata, protocol files, and third-party implementations in accordance with their respective terms and applicable permissions. Preserve relevant attribution and copyright notices. Inclusion in this repository does not itself grant additional rights to third-party resources.
