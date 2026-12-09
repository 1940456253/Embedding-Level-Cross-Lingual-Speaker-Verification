# Embedding-Level Cross-Lingual Speaker Verification
[English](README.md) | [中文](README_中文.md) | [日本語](README_日本語.md)

## 1. Introduction
This repository implements **Statistical Modeling and Metric Learning for Embedding-Level Cross-Lingual Adaptation in Speaker Verification**. The research concerns adapting frozen speaker embeddings from Chinese speech to English SITW, using supervised statistical backends and metric-learning adapters. It does not require updating the speaker encoder. No published EER is hard-coded as an expected result.

## 2. Framework and routes
**Recommended:** use the 24 pre-extracted embeddings and the official Eval protocol, then run Baseline and Experiments 1–7. Optional: obtain SITW audio and use the six pretrained models to extract your own embeddings. Full training: obtain CN-Celeb data, train six encoders, then extract SITW embeddings. All routes converge at `run.py`.

`Audio → MFCC/FBank → frozen encoder → 192-D embedding → adaptation → trial score → EER/minDCF`. Dev is used for fitting/selection; Eval is scored only after selection.

## 3. Repository structure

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
The main experiment path does not import audio inference or require CKPT/YAML. The four notebook-derived scripts in `experiments/audio/` retain the original algorithms and historical Colab context; use the portable preprocessing entry points instead of executing those scripts directly.

The original V3 defaults are unchanged: `D:/SITW_Embeddings_v2` (embeddings), `D:/eval` (official protocol), `D:/SITW_WORK_v2` (generated work), and `results/run_v2` (output). On another machine, set `--embeddings`, `--protocol`, `--work` and `--out` explicitly; see Section 22. Do not move existing data merely to use this repository.

## 4. Environment setup
Install Python 3.10 (recommended) with Conda. Use matching PyTorch/torchaudio wheels for your CUDA version; CPU is supported for the embedding experiments but may be slow. The existing Windows environment used PyTorch 2.4.1. Commands below are run from the repository root.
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
No separate 3D-Speaker installation is required for the bundled encoder code. Install only trusted checkpoints/NPZs; original caches can contain pickled NumPy object arrays.

Install the matching PyTorch/torchaudio pair first using the official CPU/CUDA wheel index. The tested PyTorch version was 2.4.1; requirements.txt records the corresponding 2.4.1 pair. `soundfile` is required for the optional SITW audio preparation. Activate the intended environment before installing packages. The legacy Colab-only scripts may additionally need IPython and psutil; they are not required for the local workflow.

## 5. Dataset preparation
CN-Celeb: [official corpus](https://www.cnceleb.org/dataset) and [OpenSLR 82](https://www.openslr.org/82/). Obtain the required source training split and extract the archive parts in order (for the split tar.gz, concatenate aa/ab/ac before extracting; verify the official checksums). SITW: [SRI dataset publication](https://www.sri.com/publication/speech-natural-language-pubs/the-speakers-in-the-wild-sitw-speaker-recognition-database/) and [original paper](https://www.isca-archive.org/interspeech_2016/mclaren16_interspeech.html). Obtain Dev/Eval audio and metadata through the authorized dataset provider; a working public direct archive link has not been verified. Do not confuse the paper’s CN-Celeb2 wording with the YAML class count: the supplied YAML lists 2793, while official CN-Celeb2 alone has about 2000 speakers. Confirm the actual source training manifest if exact pretraining reproduction is required.
```text
data/SITW/
├── dev/audio/*.flac
├── dev/keys/...
├── eval/audio/*.flac
├── eval/lists/enroll-core.lst
├── eval/lists/trial-core-core.lst
└── eval/keys/core-core.lst
```
For optional source training, select the speaker-organized audio directory (adjust `--speaker-depth` to the actual layout). Do not scan Eval or held-out source audio into training.
```bash
python src/prepare_data.py cn2 --audio-root data/CN-Celeb2/data --speaker-depth 1 --output data/manifests/cn2_train.csv
python src/prepare_data.py verify --manifest data/manifests/cn2_train.csv --split cn2
```


## 6. Acoustic features
The supplied YAMLs specify 16 kHz audio, 80-dimensional Kaldi-compatible MFCC/FBank and temporal mean normalization. The speaker encoder maps variable-length frame sequences to 192-dimensional vectors. Source training uses 3 s crops or zero-padding. See `speakerlab/process/processor.py`; feature and model dimensions are read from the Release YAMLs.

## 7. Speaker encoder training
The original V3 training launcher and manifest verifier require exactly 2,793 distinct speaker IDs. The exact source training split must be verified against the original training manifest; CN-Celeb2 alone must not be assumed to supply 2,793 speakers. Training from scratch is optional and has not been tested end to end. Use a local copy of the downloaded YAML and check all data/output paths, augmentation resources and DataLoader settings before training; the launcher overrides only the training CSV and experiment directory.

```bash
python src/pretrain.py --encoder ecapa --feature mfcc --config "pretrained/Cnceleb2_Pretrained_model/ecapa/mfcc_ecapa_test_10epoch/MFCC+Ecapa_config.yaml" --train-csv data/manifests/cn2_train.csv --exp-dir work/pretrain/ecapa_mfcc --gpu 0
```

## 8. Pretrained models
Download the six CKPT/YAML pairs from the existing [Pretrained Release](https://github.com/1940456253/Embedding-Level-Cross-Lingual-Speaker-Verification/releases/tag/Pretrained) and unpack under `pretrained/`. This release is not modified by this repository revision. The extractor discovers the following names recursively; each prefix must occur exactly once, followed by `_config.yaml` and `_model.ckpt`.

| Encoder | MFCC YAML / CKPT prefix | FBank YAML / CKPT prefix |
|---|---|---|
| ECAPA-TDNN | `MFCC+Ecapa` | `Fbank+Ecapa` |
| Res2Net | `MFCC+Res2net` | `Fbank+Res2net` |
| X-Vector | `MFCC+TDNN` | `Fbank+TDNN` |
All six supplied checkpoints have been loaded and tested for finite 192-D outputs on synthetic input; raw-audio extraction parity is not yet established.

## 9. SITW preparation and embedding extraction
From authorized SITW audio, prepare manifests. The bundled `data/SITW_Dev_Labels.csv` is a compact utterance-to-speaker map derived from the teacher’s `train_npy.csv` in original order; it is not the original audio or a fabricated annotation. Use only with redistribution permission, or supply your own authorized teacher-style CSV. The preparer checks exact audio coverage, reproduces the speaker split (seed 42; validation subsampling seed 20260705, max six per speaker), and includes all Eval audio, not just trial-used files. NPY is optional waveform storage, not an embedding.

Extract all six systems using the Release; the streaming implementation follows the teacher’s 30 s hop/chunk, tail ≥2 s, raw-vector mean then L2 normalization. ECAPA Dev selection keeps short utterances unpadded, while final extraction and Res2Net/X-Vector pad to 30 s. Different decoding, batch sizes and hardware can change results. `experiments/audio/` preserves the notebook-derived source; original raw preparation scripts were not available. 

The following commands use the optional add-on without changing `run.py`. Dev-only preparation does not require Eval audio. `--labels` accepts the original authorized `train_npy.csv` or an `ID,spk` CSV in the original order. The compact mapping is not inferred from filenames. NPY conversion writes audio files and regenerates Dev manifests with those paths; it does not alter source audio. Choose a new output directory for each extraction. To extract only Dev, add `--dev-only` (18 NPZ files); to extract all 24, prepare both Dev and Eval first. If a previous Dev-only command left an older Eval CSV, rerun full preparation before extracting all four splits.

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

## 10. Pre-extracted embeddings (recommended)
Obtain the 24 pre-extracted NPZ files from the maintainer via the repository when available and authorized. The maintainer will upload them separately; no asset name or download URL is assumed here. Extract under the original default `D:/SITW_Embeddings_v2`, or choose another root and pass `--embeddings` (Section 22).

| Split | Shape | Speakers | Use |
|---|---:|---:|---|
| Dev Train | 992×192 | 60 | fitting |
| Dev Validation | 354×192 | 59 | selection |
| Dev All | 1958×192 | 119 | final fit |
| Eval | 2883×192 | — | test |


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
The 612 remaining Dev utterances stay in Dev All. The original cache schemas differ: `embs,spks,paths` for Dev selection and ECAPA Dev All; `embs,utt_ids` for ECAPA Eval; `embeddings,labels_or_ids` for other final caches. IDs are matched to the protocol, never row number alone.

## 11. Official evaluation protocol
Copy only these official files from the authorized SITW Eval distribution. No raw audio is necessary for the quick route. Use official `core-core` (721,788 trials: 3,658 targets and 718,130 non-targets). `enroll-core.lst` maps enrollment models to utterances, `trial-core-core.lst` defines pairs, and `core-core.lst` supplies binary labels. The program validates the pair sets and uses key order.
```text
eval/  # D:/eval by default
├── lists/enroll-core.lst
├── lists/trial-core-core.lst
└── keys/core-core.lst
```
When using raw SITW, pass `--protocol data/SITW/eval` or copy the three files to the default location. Redistribution of official lists and embeddings requires permission; obtain them from the provider if not distributed.

Obtain the three files from your authorized official SITW Eval distribution; the original default is `D:/eval`. For other locations pass `--protocol`, for example `--protocol "C:/Speech_Data/sitw/eval"`. No raw audio is needed for the quick route.

## 12. Baseline evaluation
Run the input check and compute baseline cosine scores and embedding standardization (mean/std fitted on Dev All, epsilon floor 1e-5). No adapter training in this stage. Results: `results/run_v2/baseline/independent_scores_metrics.csv`. All values are computed from your input, not a reference table.
```bash
python run.py --stage check
python run.py --stage baseline --device auto
```

The following commands use the original Windows defaults. For a new machine without those directories, use the explicit path examples in Section 22. All experiments can reuse the same work/output pair; do not overwrite a completed run with different inputs.

## 13. Experiment 1 — individual methods
Fit LDA and PLDA on Dev Train, select regularization/dimension on Validation, refit on Dev All and evaluate. Train SupCon/Triplet adapters (the original SupCon final epochs are MFCC/FBank: ECAPA 4/9, Res2Net 8/4, X-Vector 7/9). LDA regularizers .001/.01/.05/.1/.25/.5; PLDA dims 16/32/48 and regs .01/.05/.1, 30 EM iterations. Triplet margins .1/.3/.5, three seeds 1234/2027/3407 and up to 10 epochs. See `paper_backend.py`, `bao_sitw_losses.py`, `bao_sitw_combinations.py`. Outputs `all6_backend_eval.csv`, `combinations_v5_losses/V_Triplet_all6_eval.csv`.


```bash
python run.py --stage paper --experiments 1 --device cuda
```


## 14. Experiment 2 — combinations
Compare sequential LDA→PLDA, direct and score-standardized fusion of LDA/PLDA/SupCon/Triplet, including unadapted-score controls. Fit on Dev; score normalization and weights selected without fitting Eval. Stages A/I/G/M/N/V/R119; see `bao_sitw_next.py`, `bao_sitw_complete.py`, `bao_sitw_control.py`. Outputs `combinations_v1/`, `combinations_v2/`, `combinations_v3/` and `combinations_v5_baseline_control/`.


```bash
python run.py --stage paper --experiments 2 --device cuda
```


## 15. Experiment 3 — few speakers
Use the teacher’s recorded `F_subsets.json`: 10/20/40 training speakers, three subset seeds 1234/2027/3407; fixed separate 59-speaker validation set. Compare statistical models, adapters, and fusions under low-resource fitting; evaluate 54 conditions per method. Adapter steps: 0–100 by 10, 200–1000 by 100. 119-speaker results form the full-data condition. See `bao_sitw_complete.py`, `bao_sitw_final.py`, `bao_sitw_control.py`; outputs O/P/AC/R CSVs. This stage is computationally expensive.


```bash
python run.py --stage paper --experiments 3 --device cuda
```


## 16. Experiment 4 — adapter architectures
Compare original residual MLP (192→384→192), plain MLP, GLU and residual GLU, including combinations with statistical scores. See `bao_sitw_architecture.py`, `bao_sitw_next.py`; outputs `combinations_v4_plain_mlp/Q_architecture_comparison.csv` and K/L tables. Keep original parameterization; adjust architecture only for a separate run.


```bash
python run.py --stage paper --experiments 4 --device cuda
```


## 17. Experiment 5 — loss functions
Compare CE, AMSoftmax, AAMSoftmax, Triplet, GE2E, AngularProto, LogisticAL, AlternatingCE, SupCon and original SupCon; train on Dev with candidate settings and select on Validation. `bao_sitw_losses.py`: GRID, SEEDS, EPOCHS (10), FINAL_SEED (1234). Margin/scale candidates are declared there; report alone, LDA fusion and LDA+PLDA fusion. Outputs `combinations_v5_losses/*_all6_eval.csv`, selected JSON, trajectories and model states.


```bash
python run.py --stage paper --experiments 5 --device cuda
```


## 18. Experiment 6 — additional fusions
Evaluate Z-score+SupCon, standardized and selected-weight fusions, PLDA+SupCon/Triplet, and four-way LDA+PLDA+SupCon+Triplet. Validation score scaling, equal weights and 0.1-grid selection where specified; see `bao_sitw_next.py`, `bao_sitw_complete.py`, `bao_sitw_final.py`. Stages G/H/M/N/AF and prerequisite losses. Output `combinations_v6_final/AF_all6_eval.csv` and corresponding fusion tables.


```bash
python run.py --stage paper --experiments 6 --device cuda
```


## 19. Experiment 7 — NPLDA
Target-only neural PLDA variant, not an exact reproduction of an external NPLDA paper. Select by Dev EER or minDCF, compare with LDA and metric learning, and evaluate after final fit. Grid in `bao_sitw_losses.py` (slope 2/10, anchor 0/.05); stages AB/AG and loss prerequisites. Outputs `combinations_v5_losses/AB_NPLDA_all6_eval.csv` and `combinations_v6_final/AG_all6_eval.csv`.


```bash
python run.py --stage paper --experiments 7 --device cuda
```


## 20. Evaluation metrics
EER (%) is 100 × the average of false acceptance and false rejection rates at the ROC point closest to equality (no interpolation in the original implementation). Normalized minDCF uses P(target)=0.01, equal costs: min(FNR + 99 FPR). See `bao_sitw_audit.py::metrics`. Embedding standardization and score standardization are different operations. Lower is better for both, but their rankings need not agree.

## 21. Outputs and resuming
`D:/SITW_WORK_v2` contains copied inputs and locally computed score caches. `results/run_v2/independent_scores_metrics.csv` and `*_final_adapter.pt` are generated by the scores stage. `results/run_v2/paper/` contains per-method CSV/JSON/NPZ/PT files, `paper_completion/experiment_N.json`, `paper_tables/` and `paper_results.zip` (CSV/JSON). Use completion markers plus output files to confirm each experiment; partial runs may export incomplete tables. Repeat with the same paths/device to reuse matching completed stages; use a fresh work AND output pair for changed settings. Runtime is substantial due to repeated fits and seeds. No old teacher scores are required. Run all stages in order with:
```bash
python run.py --stage paper --experiments 1 2 3 4 5 6 7 --device cuda
```


## 22. Custom data and parameters
All paths can be overridden; e.g. Windows external directories below. Use the same paths throughout a run. The current paper runner intentionally enforces the original SITW sizes, official trial counts, 192-D input and fixed recorded few-speaker subsets. It supports independently extracted embeddings for the same protocol; a different corpus/split requires adapting these checks and subset-generation logic. Adjust the method grids in the named experiment files and use fresh outputs rather than altering a completed run.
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

## 23. Troubleshooting and verification
Missing LST → check `--protocol`; missing NPZ → check root and filename; NumPy `_core` → the entry point supplies compatibility aliases for trusted older/newer object arrays; CUDA unavailable → `--device cpu` (slow); cache mismatch → use fresh work/out; missing model → check external YAML/CKPT prefix.

Missing `soundfile`: run `python -m pip install soundfile` in the active environment. Missing `torchaudio`: install the version and CPU/CUDA build matching torch (see Section 4); do not upgrade torch independently.

Validation status: Windows V3 Baseline and Experiments 1–7 completed; the main results were spot-checked, not every paper table. The add-on successfully read 1,958 Dev and 2,883 Eval utterances, generated the 992/354/1,958 Dev manifests, converted all Dev audio to NPY and generated four NPZ files in a real-audio ECAPA-TDNN/MFCC smoke test. Full extraction for all six systems and source training from scratch have not been verified end to end. The new extraction helper is adapted from the original notebook logic; exact numerical equivalence of new embeddings has not been established.

## 24. Citation, acknowledgements and data rights
Cite the accompanying research paper (bibliographic details to be updated after publication), the CN-Celeb corpus, McLaren et al., *The Speakers in the Wild (SITW) Speaker Recognition Database*, Interspeech 2016, and [3D-Speaker](https://github.com/alibaba-damo-academy/3D-Speaker). Preserve source attributions. Before public release, confirm authors’ permission and dataset terms for embeddings, `SITW_Dev_Labels.csv`, protocol lists and speaker subsets; no raw audio, model weights or protocol data are bundled with this code archive. No license grant is inferred from inclusion of third-party code.
