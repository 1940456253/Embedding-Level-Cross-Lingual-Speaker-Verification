# Embedding-Level Cross-Lingual Adaptation for Speaker Verification

Languages: **English** | [中文](./README_中文.md) | [日本語](./README_日本語.md)

Code for the CN-Celeb2 → SITW experiments associated with *Statistical Modeling and Metric Learning for Embedding-Level Cross-Lingual Adaptation in Speaker Verification*. Only MFCC/FBank and ECAPA-TDNN/Res2Net/X-Vector are included. PyCharm: open this folder as a project, select an environment with matching PyTorch/torchaudio, and run the Python files in `src/` with the arguments below (working directory: project root).

## What is included

`configs/pretrain/` has six training configurations. `speakerlab/` contains the three encoders, two feature extractors, and training dependencies. `src/` contains manifest validation, optional source pretraining, 30-second SITW embedding extraction, and LDA, PLDA, supervised contrastive and triplet adaptation with official core-core scoring. **No audio, speaker metadata, embeddings, or checkpoint weights are included.** Download the six pretrained encoder checkpoints separately from this project's GitHub Releases **once uploaded**; do not mistake an empty `checkpoints/` folder for a release. Do not upload licensed datasets or personally identifying manifests to the repository.

## Environment

Use the same Python/PyTorch environment as the original speaker model project. Install **matching** `torch` and `torchaudio` for your CPU/CUDA setup, then `pip install -r requirements.txt`. Source training requires one CUDA GPU. Embedding extraction can use CPU (slow). Adaptation can use CPU or GPU. The six supplied checkpoints have not been provided in this package, so checkpoint compatibility and full-scale numerical reproduction have not yet been tested.

## Inputs and paths

Put authorized CN-Celeb2 and SITW audio anywhere on your computer. Supply *absolute* audio paths in CSVs (Windows paths are supported when running on Windows). Do not mix SITW Dev and Eval. All audio must be 16 kHz; the extraction script takes the first channel, as in the original code.

| File | Required columns | Purpose |
| --- | --- | --- |
| `data/cn2_train.csv` | `ID,path,spk` | CN-Celeb2 training; exactly 2,793 speaker IDs for the six configurations |
| `data/sitw_dev.csv` | `ID,path,spk` | Labeled SITW Dev utterances used to train/select adaptation |
| `data/sitw_eval.csv` | `ID,path` | SITW Eval audio; `ID` must equal the filename stem in official lists |
| official SITW `enroll-core.lst`, `core-core.lst` | Official protocol | Eval enrollment mapping and target/non-target keys |

`ID` must be unique in each CSV. The code does **not** infer SITW Dev speaker identity from an audio filename. Use the speaker labels of your authorized SITW Dev dataset; do not use Eval labels during model selection. The manuscript used a specific set of 119 Dev speakers (1,958 utterances), 60-speaker training/59-speaker validation selection, and official Eval core-core trials. A different authorized Dev manifest will run but will not reproduce the paper's split/results.

## A. Prepare data

If CN-Celeb2 is laid out as `audio_root/speaker_id/.../file.wav`, generate a manifest. For SITW Dev, use the same `spk,path` CSV as the teacher's `train_npy.csv` together with the corresponding extracted `.npy` audio, or a two-column `utt2spk` file paired with authorized Dev WAV/FLAC. For SITW Eval, use the official audio and official `enroll-core.lst`/`core-core.lst`. No label is inferred from a filename:

```bash
python src/prepare_data.py cn2 --audio-root PATH_TO_CN2_AUDIO --output data/cn2_train.csv
python src/prepare_data.py sitw-dev --audio-root PATH_TO_SITW_DEV_AUDIO --labels PATH_TO_TRAIN_NPY_CSV_OR_UTT2SPK --output data/sitw_dev.csv
python src/prepare_data.py sitw-eval --audio-root PATH_TO_SITW_EVAL_AUDIO --enroll-list PATH_TO_SITW_EVAL/lists/enroll-core.lst --trial-key PATH_TO_SITW_EVAL/keys/core-core.lst --output data/sitw_eval.csv
python src/prepare_data.py verify --split cn2 --manifest data/cn2_train.csv
python src/prepare_data.py verify --split dev --manifest data/sitw_dev.csv
python src/prepare_data.py verify --split eval --manifest data/sitw_eval.csv
```

Check your speaker IDs before training; `--speaker-depth` adjusts the CN-Celeb2 folder level used as the speaker ID. NPY audio has no embedded sampling rate: use only the original 16 kHz SITW Dev NPY package, or prepare 16 kHz WAV/FLAC. The generator fails on missing labeled utterances or ambiguous audio stems; resolve these rather than silently dropping them.

## B. Get six encoders (or optionally train from scratch)

Download each matching `embedding_model.ckpt` from GitHub Releases once published and keep it under `checkpoints/` (or pass its absolute path). If training from scratch, use one of the six combinations:

```bash
python src/pretrain.py --encoder ecapa --feature fbank --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/ecapa_fbank --gpu 0
```

Change `--encoder` to `ecapa`, `res2net`, or `xvector`, and `--feature` to `mfcc` or `fbank`. After training, select the desired `outputs/pretrain/<condition>/models/CKPT-EPOCH-*/embedding_model.ckpt`. The training configurations retain their supplied hyperparameters; the launcher overrides only the machine-specific data/output paths.

## C. Extract embeddings from SITW audio

Run **twice per condition**, once for Dev and once for Eval, using the **same** checkpoint. Example:

```bash
python src/extract_embeddings.py --encoder ecapa --feature fbank --checkpoint checkpoints/ecapa_fbank/embedding_model.ckpt --split dev --manifest data/sitw_dev.csv --output outputs/embeddings/ecapa_fbank_dev.npz
python src/extract_embeddings.py --encoder ecapa --feature fbank --checkpoint checkpoints/ecapa_fbank/embedding_model.ckpt --split eval --manifest data/sitw_eval.csv --output outputs/embeddings/ecapa_fbank_eval.npz
```

Repeat for all six combinations. Extraction uses 30-second chunks, zero-padding for short utterances and an end-aligned chunk if at least 2 seconds remain; raw chunk embeddings are averaged. The NPZ file contains 192-dimensional utterance embeddings and IDs (plus speaker labels on Dev).

## D. Adapt and evaluate

```bash
python src/adapt.py --embedding-root outputs/embeddings --enroll-list PATH_TO_SITW_EVAL/lists/enroll-core.lst --trial-key PATH_TO_SITW_EVAL/keys/core-core.lst --output outputs/adaptation
```

For a quick single-condition check, add `--encoder ecapa --feature fbank --max-epochs 1`. Full running time can be substantial: all six conditions include PLDA grid search and neural adaptation. Outputs contain scores, EER/MinDCF, selected validation settings and adapter weights; nothing is selected by Eval labels.

## Exact reproduction order: six conditions

The commands below are run from the **project root**, in order. In PyCharm, set *Script path* to the stated `src/*.py`, *Working directory* to the project root, and paste the arguments after the script name into *Parameters*. Do not invoke adaptation before **all** requested `*_dev.npz` and `*_eval.npz` files exist. CN-Celeb2 audio is needed for optional encoder pretraining; the adaptation stage uses **SITW Dev and SITW Eval embeddings only** and does not ask you to extract CN-Celeb2 embeddings.

**Step 0 — Prepare your environment.** Install compatible `torch`/`torchaudio`, then the packages in `requirements.txt`. Make sure `python -c "import torch, torchaudio; print(torch.__version__, torchaudio.__version__)"` works in the *same interpreter* selected in PyCharm. The Python version, PyTorch build and CUDA driver must be mutually compatible. `python -m unittest discover -s tests` checks the manifest utilities, not model accuracy.

**Step 1 — Generate and validate CSVs.** Download authorized CN-Celeb2 and SITW Dev/Eval and arrange their 16 kHz audio. Obtain SITW Dev speaker labels (`spk,path` CSV as used by the teacher, or `utt2spk`); labels cannot be created from audio alone. Generate the three CSVs in this order. The Eval generator uses only utterances in the official core-core protocol, with `ID` equal to the filename stem:

```bash
python src/prepare_data.py cn2 --audio-root PATH_TO_CN2_AUDIO --output data/cn2_train.csv
python src/prepare_data.py sitw-dev --audio-root PATH_TO_SITW_DEV_AUDIO --labels PATH_TO_TRAIN_NPY_CSV_OR_UTT2SPK --output data/sitw_dev.csv
python src/prepare_data.py sitw-eval --audio-root PATH_TO_SITW_EVAL_AUDIO --enroll-list PATH_TO_SITW_EVAL/lists/enroll-core.lst --trial-key PATH_TO_SITW_EVAL/keys/core-core.lst --output data/sitw_eval.csv
python src/prepare_data.py verify --split cn2 --manifest data/cn2_train.csv
python src/prepare_data.py verify --split dev --manifest data/sitw_dev.csv
python src/prepare_data.py verify --split eval --manifest data/sitw_eval.csv
```

If using published pretrained weights, **Step 2 is optional**. If the six weights have not yet been uploaded to Releases, this direct route is not available: obtain the weights from the authors or run Step 2 yourself.

**Step 2 — Optional: pretrain all six encoders from scratch on CN-Celeb2.** Run each line on a CUDA machine. Outputs are separate so no condition overwrites another:

```bash
python src/pretrain.py --encoder ecapa --feature mfcc --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/ecapa_mfcc --gpu 0
python src/pretrain.py --encoder ecapa --feature fbank --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/ecapa_fbank --gpu 0
python src/pretrain.py --encoder res2net --feature mfcc --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/res2net_mfcc --gpu 0
python src/pretrain.py --encoder res2net --feature fbank --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/res2net_fbank --gpu 0
python src/pretrain.py --encoder xvector --feature mfcc --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/xvector_mfcc --gpu 0
python src/pretrain.py --encoder xvector --feature fbank --train-csv data/cn2_train.csv --exp-dir outputs/pretrain/xvector_fbank --gpu 0
```

Each run creates `outputs/pretrain/<encoder>_<feature>/models/CKPT-EPOCH-10-00/embedding_model.ckpt` if all 10 epochs finish normally. If checkpoint suffixes differ, inspect the actual `CKPT-EPOCH-10-*` directory. Alternatively, download the six matching encoder weights from Releases and put them at the six `checkpoints/<encoder>_<feature>/embedding_model.ckpt` paths used in Step 3. If you trained locally, substitute your actual `CKPT-EPOCH-10-*` path for each `--checkpoint` argument. Do **not** use a checkpoint from a different encoder or feature.

**Step 3 — Extract Dev and Eval embeddings for every condition.** These 12 commands use the *Release-weight path convention*. If you trained in Step 2, substitute your local checkpoint paths; all other parameters stay the same. Dev must contain speaker labels, whereas Eval must not be used for training. Run one command to completion before reusing the same output path:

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

After Step 3, verify there are exactly twelve `.npz` files in `outputs/embeddings/`, one Dev and one Eval for each encoder/feature pair. These files must be generated with their matching checkpoint and the same Dev/Eval CSVs across all six conditions.

**Step 4 — Run the core adaptation comparison and official Eval scoring.** Point to the *official* SITW Eval lists; your extracted `ID`s must match them. The script selects LDA/PLDA settings and neural adapter settings using only speaker-disjoint Dev data, retrains the selected methods on all supplied Dev speakers, then evaluates official Eval core-core trials:

```bash
python src/adapt.py --embedding-root outputs/embeddings --enroll-list PATH_TO_SITW_EVAL/lists/enroll-core.lst --trial-key PATH_TO_SITW_EVAL/keys/core-core.lst --output outputs/adaptation --max-epochs 10
```

One condition at a time can be requested with `--encoder ecapa --feature mfcc`, for example. The command does not modify the pretrained encoder. Do not use `--max-epochs 1` for a paper comparison; it is only a smoke test. The full six-condition run writes `all6_metrics.csv`, and for each condition `<encoder>_<feature>_metrics.csv`, `_scores.npz`, `_selected.json`, `_supcon.pt`, and `_triplet.pt` under `outputs/adaptation/`. Compare `Unadapted`, `LDA`, `PLDA`, `SUPCON`, `TRIPLET`, `LDA+SupCon`, and `LDA+Triplet` for the **same** encoder/feature. Lower EER (%) and MinDCF are better.

**Step 5 — Interpret the scope correctly.** The current command reproduces a *new run of the core method comparison*, **not** the paper's complete seven experiment tables or necessarily its exact printed numbers. In particular, it does not execute LDA→PLDA, all score combinations/weight searches, multiple speaker-count subsets, adapter-architecture and loss-function ablations, or NPLDA. The original experiments depended on prior Colab caches and additional selected settings. If the required Dev labels, protocol lists, or six source checkpoints are missing, stop at the corresponding step; do not substitute Eval labels or invent results.

## Reproducibility boundary

The local command-line pipeline implements the **core** methods from the supplied manuscript. The teacher's historical seven experiment suites include additional architecture, loss, speaker-count and score-combination ablations and are **not** claimed to be reproduced by `src/adapt.py`. The teacher's Colab scripts depend on pre-existing caches and paper-specific checks; they were not copied into the main runnable path. Numeric equality with published results requires the identical labeled 119-speaker Dev set, exact source checkpoints, audio/feature setup and trial ordering. No full audio-to-table run was possible here without datasets/weights and a PyTorch environment. See `README_中文.md` and `README_日本語.md` for the same workflow.

## Provenance

The three encoder implementations and base CN-Celeb2 configurations are retained from the supplied speaker pretraining package (based on 3D-Speaker; see original source file headers for upstream notices). The statistical and metric-learning routines in `src/teacher_methods.py` are adapted from the supplied Takenawa experiment code. Confirm copyright, third-party licenses, checkpoint redistribution permission and dataset terms before public release. This repository does not include a license grant for third-party material.
