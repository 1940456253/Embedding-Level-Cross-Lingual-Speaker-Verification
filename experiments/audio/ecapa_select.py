# Original cell 1
# ============================================================
# 0. Environment and imports
# ============================================================

import os
import sys
import json
import random
import hashlib
import subprocess
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader, Sampler
from sklearn.metrics import roc_curve
from IPython.display import display

try:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
except Exception as exc:
    print("Drive mount check skipped:", repr(exc))

assert Path("/content/drive/MyDrive").exists(), (
    "Google Drive is not mounted. Mount Drive and run this cell again."
)

BASE = Path(os.environ["SITW_DRIVE_ROOT"])
SITW_ROOT = Path("/content/SITW")
SITW_DATA_CSV = Path("/content/data/sitw_dev_finetune/train_npy.csv")

PACKAGE_NAMES = [
    "sitw_code_package.tar",
    "sitw_dev_npy_package.tar",
    "sitw_pretrained_final_ckpts_package.tar",
]

need_restore = not SITW_ROOT.exists() or not SITW_DATA_CSV.exists()
if need_restore:
    print("Restoring SITW environment under /content ...")
    for package_name in PACKAGE_NAMES:
        tar_path = BASE / package_name
        assert tar_path.exists(), f"Missing package: {tar_path}"
        subprocess.run(
            ["tar", "-xf", str(tar_path), "-C", "/content"],
            check=True,
        )
        print("Extracted:", tar_path.name)
else:
    print("Existing /content/SITW environment found; extraction skipped.")

assert SITW_ROOT.exists(), f"Missing SITW root: {SITW_ROOT}"
assert SITW_DATA_CSV.exists(), f"Missing SITW CSV: {SITW_DATA_CSV}"

os.chdir(SITW_ROOT)
if str(SITW_ROOT) not in sys.path:
    sys.path.insert(0, str(SITW_ROOT))

from speakerlab.utils.config import build_config
from speakerlab.utils.builder import build
from speakerlab.utils.utils import set_seed

assert torch.cuda.is_available(), "GPU runtime is required."
GPU = 0
torch.cuda.set_device(GPU)
device = torch.device("cuda", GPU)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
try:
    torch.use_deterministic_algorithms(True, warn_only=True)
except TypeError:
    torch.use_deterministic_algorithms(True)

print("cwd:", os.getcwd())
print("speakerlab:", SITW_ROOT / "speakerlab")
print("torch:", torch.__version__)
print("device:", device)

# Original cell 2
# ============================================================
# 1. Fixed experimental settings
# ============================================================

DATA_DIR = Path("/content/data/sitw_dev_finetune")
SRC_SITW_CSV = DATA_DIR / "train_npy.csv"

# Speaker-disjoint split
SPLIT_SEED = 42
TRAIN_SPEAKER_FRAC = 0.50

# Corrected controlled-small extraction
CHUNK_SECONDS = 30.0
CHUNK_HOP_SECONDS = 30.0
CHUNK_MIN_SECONDS = 2.0
EVAL_MAX_PATHS_PER_SPEAKER = 6

# Fixed controlled trials
EVAL_NONTARGETS_PER_ANCHOR = 20
EVAL_MAX_TARGET_PAIRS_PER_SPEAKER = 0
TRIAL_SEED = 20260705

# Selected adapter configuration
ADAPTER_HIDDEN_DIM = 384
ADAPTER_DROPOUT = 0.40
ADAPTER_EPOCHS = 10
ADAPTER_REPORT_EPOCHS = [8, 9, 10]
ADAPTER_SEEDS = [1234, 2027, 3407]

ADAPTER_LR = 1e-3
ADAPTER_WEIGHT_DECAY = 1e-4
SUPCON_TEMPERATURE = 0.07
TARGET_IDENTITY_LAMBDA = 0.05
P_SPEAKERS = 8
K_UTTERANCES = 4
BATCHES_PER_EPOCH = 100
GRAD_CLIP = 5.0
FUSION_ALPHA = 0.50

# AFSC: adapter conditions remain the same; only filter duration changes.
AFSC_FILTER_TRAIN_EPOCHS = [0, 1, 2, 3]
AFSC_FILTER_LR = 3e-2
AFSC_TRAIN_CROP_SECONDS = 3.0
AFSC_SEEDS = ADAPTER_SEEDS

# Set True only when intentionally recomputing everything.
FORCE_REEXTRACT = False
FORCE_RETRAIN_FBANK = False
FORCE_RETRAIN_AFSC = False

EXP_ROOT = BASE / "exp" / "speaker50_wide384_finetune_afsc_duration"
CACHE_DIR = EXP_ROOT / "cache"
FBANK_EXP_DIR = EXP_ROOT / "fbank_wide384_drop040"
AFSC_EXP_DIR = EXP_ROOT / "afsc_wide384_drop040_filter_duration"
for directory in [EXP_ROOT, CACHE_DIR, FBANK_EXP_DIR, AFSC_EXP_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

FBANK_CONFIG_PATH = (
    SITW_ROOT / "egs/cnceleb/sv-ecapa/conf/ecapa_tdnn_runtime_fbank.yaml"
)
AFSC_CONFIG_PATH = (
    SITW_ROOT / "egs/cnceleb/sv-ecapa/conf/ecapa_tdnn_runtime_afsc.yaml"
)

PRETRAINED_FBANK = (
    SITW_ROOT
    / "Pretrained_model/ecapa/fbank_ecapa_test_10epoch/"
      "models/CKPT-EPOCH-10-00/embedding_model.ckpt"
)
PRETRAINED_AFSC = (
    SITW_ROOT
    / "Pretrained_model/ecapa/afsc_ecapa_test_10epoch/"
      "models/CKPT-EPOCH-10-00/embedding_model.ckpt"
)

print("EXP_ROOT:", EXP_ROOT)
print("FBank checkpoint:", PRETRAINED_FBANK)
print("AFSC checkpoint :", PRETRAINED_AFSC)

# Original cell 3
# ============================================================
# 2. Speaker-disjoint split and runtime configs
# ============================================================

source_df = pd.read_csv(SRC_SITW_CSV)
assert {"spk", "path"} <= set(source_df.columns)

speakers = np.array(sorted(source_df["spk"].astype(str).unique()))
rng = np.random.default_rng(SPLIT_SEED)
rng.shuffle(speakers)

n_train_speakers = int(round(len(speakers) * TRAIN_SPEAKER_FRAC))
n_train_speakers = max(1, min(len(speakers) - 1, n_train_speakers))
train_speakers = set(speakers[:n_train_speakers].tolist())
eval_speakers = set(speakers[n_train_speakers:].tolist())

train_df = source_df[source_df["spk"].astype(str).isin(train_speakers)].copy()
eval_df = source_df[source_df["spk"].astype(str).isin(eval_speakers)].copy()

TRAIN_CSV = DATA_DIR / "train_npy_speaker50_wide_adapter.csv"
EVAL_CSV = DATA_DIR / "eval_npy_speaker50_wide_adapter.csv"
train_df.to_csv(TRAIN_CSV, index=False)
eval_df.to_csv(EVAL_CSV, index=False)

assert not (
    set(train_df["spk"].astype(str)) & set(eval_df["spk"].astype(str))
)
assert not (
    set(train_df["path"].astype(str)) & set(eval_df["path"].astype(str))
)

print("train speakers:", train_df["spk"].nunique())
print("eval speakers :", eval_df["spk"].nunique())
print("train paths   :", train_df["path"].nunique())
print("eval paths    :", eval_df["path"].nunique())


def write_runtime_config(config_path, model_type):
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)

    if model_type == "fbank":
        feature_block = """feature_extractor:
  obj: speakerlab.process.processor.FBank
  args:
    n_mels: <fbank_dim>
    sample_rate: <sample_rate>
    mean_nor: True
"""
        embedding_block = """embedding_model:
  obj: speakerlab.models.ecapa_tdnn.ECAPA_TDNN.ECAPA_TDNN
  args:
    input_size: <fbank_dim>
    lin_neurons: <embedding_size>
    channels: [1024, 1024, 1024, 1024, 3072]
"""
    elif model_type == "afsc":
        feature_block = """feature_extractor:
  obj: speakerlab.process.processor.SpecExtractor
  args:
    sample_rate: <sample_rate>
    mean_nor: False
"""
        embedding_block = """embedding_model:
  obj: speakerlab.models.afsc_ecapa.AFSC_ECAPA
  args:
    spec_dim: 257
    n_mels: <fbank_dim>
    mean_nor: True
    lin_neurons: <embedding_size>
    channels: [1024, 1024, 1024, 1024, 3072]
"""
    else:
        raise ValueError(model_type)

    text = f"""# Auto-generated runtime config

data:
noise:
reverb:
exp_dir:

num_epoch: 1
save_epoch_freq: 1
log_batch_freq: 200
wav_len: 3.0
sample_rate: 16000
aug_prob: 0
speed_pertub: False
lr: !!float 0.001
min_lr: !!float 0.001
batch_size: 64
num_workers: 0
fbank_dim: 80
embedding_size: 192
num_classes: 119

wav_reader:
  obj: speakerlab.process.processor.WavReader
  args:
    duration: <wav_len>
    sample_rate: <sample_rate>
    speed_pertub: <speed_pertub>

label_encoder:
  obj: speakerlab.process.processor.SpkLabelEncoder
  args:
    data_file: <data>

{feature_block}
augmentations:
  obj: speakerlab.process.processor.SpkVeriAug
  args:
    aug_prob: <aug_prob>
    noise_file: <noise>
    reverb_file: <reverb>

preprocessor:
  wav_reader: <wav_reader>
  label_encoder: <label_encoder>
  augmentations: <augmentations>
  feature_extractor: <feature_extractor>

{embedding_block}
classifier:
  obj: speakerlab.models.campplus.classifier.CosineClassifier
  args:
    input_dim: <embedding_size>
    out_neurons: <num_classes>
"""
    config_path.write_text(text, encoding="utf-8")
    print("Wrote runtime config:", config_path)


if not FBANK_CONFIG_PATH.exists():
    write_runtime_config(FBANK_CONFIG_PATH, "fbank")

for required_path in [
    TRAIN_CSV,
    EVAL_CSV,
    FBANK_CONFIG_PATH,
    PRETRAINED_FBANK,
]:
    assert required_path.exists(), f"Missing: {required_path}"

# Original cell 4
# ============================================================
# 3. Common model, audio, extraction, and EER utilities
# ============================================================


def strip_checkpoint_key(key):
    prefixes = ("module.", "embedding_model.", "model.0.", "0.")
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
    return key


def load_embedding_checkpoint(model, checkpoint_path, min_coverage=0.95):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "embedding_model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Unsupported checkpoint type: {type(checkpoint)}")

    model_state = model.state_dict()
    loadable = {}
    skipped = []
    for original_key, value in checkpoint.items():
        key = strip_checkpoint_key(original_key)
        lower_key = key.lower()
        if any(word in lower_key for word in ("classifier", "loss", "margin", "aam")):
            skipped.append(original_key)
            continue
        if key in model_state and hasattr(value, "shape") and model_state[key].shape == value.shape:
            loadable[key] = value
        else:
            skipped.append(original_key)

    missing, unexpected = model.load_state_dict(loadable, strict=False)
    coverage = len(loadable) / max(1, len(model_state))
    print("Loaded:", checkpoint_path)
    print("parameter-key coverage:", f"{100.0 * coverage:.2f}%")
    print("missing:", len(missing), "unexpected:", len(unexpected), "skipped:", len(skipped))
    if coverage < float(min_coverage):
        raise RuntimeError(f"Too few pretrained parameters loaded: {coverage:.3f}")


def build_pretrained_frontend(model_type, exp_dir):
    if model_type == "fbank":
        config_path = FBANK_CONFIG_PATH
        checkpoint_path = PRETRAINED_FBANK
    elif model_type == "afsc":
        config_path = AFSC_CONFIG_PATH
        checkpoint_path = PRETRAINED_AFSC
    else:
        raise ValueError(model_type)

    config = build_config(
        str(config_path),
        ["--data", str(TRAIN_CSV), "--exp_dir", str(exp_dir)],
        True,
    )
    model = build("embedding_model", config)
    feature_extractor = build("feature_extractor", config)
    load_embedding_checkpoint(model, checkpoint_path)
    model = model.to(device).eval()
    return config, model, feature_extractor


def load_audio(path, sample_rate=16000):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        wav_np = np.load(path)
        if np.issubdtype(wav_np.dtype, np.integer):
            info = np.iinfo(wav_np.dtype)
            scale = max(abs(info.min), abs(info.max))
            wav_np = wav_np.astype(np.float32) / float(scale)
        else:
            wav_np = wav_np.astype(np.float32)
        wav = torch.from_numpy(wav_np)
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        elif wav.ndim == 2:
            if wav.shape[0] > wav.shape[1] and wav.shape[1] <= 8:
                wav = wav.transpose(0, 1)
            if wav.shape[0] > 1:
                wav = wav[:1]
        else:
            raise RuntimeError(f"Unsupported NPY shape {tuple(wav.shape)}: {path}")
    else:
        wav, source_rate = torchaudio.load(str(path))
        wav = wav.float()
        if source_rate != sample_rate:
            try:
                wav, _ = torchaudio.sox_effects.apply_effects_tensor(
                    wav,
                    source_rate,
                    effects=[["rate", str(sample_rate)]],
                )
            except Exception:
                wav = torchaudio.functional.resample(wav, source_rate, sample_rate)
        if wav.shape[0] > 1:
            wav = wav[:1]

    if wav.ndim != 2 or wav.shape[1] == 0:
        raise RuntimeError(f"Invalid waveform shape {tuple(wav.shape)}: {path}")
    if not torch.isfinite(wav).all():
        raise RuntimeError(f"Waveform contains NaN or Inf: {path}")
    return wav.contiguous()


def make_segments(wav, sample_rate=16000):
    total_length = int(wav.shape[1])
    chunk_length = int(round(CHUNK_SECONDS * sample_rate))
    hop_length = int(round(CHUNK_HOP_SECONDS * sample_rate))
    min_length = int(round(CHUNK_MIN_SECONDS * sample_rate))

    if total_length <= chunk_length:
        return [wav.contiguous()]

    starts = list(range(0, total_length - chunk_length + 1, max(1, hop_length)))
    last_start = max(0, total_length - chunk_length)
    if not starts:
        starts = [0]
    elif starts[-1] != last_start:
        uncovered_tail = total_length - (starts[-1] + chunk_length)
        if uncovered_tail >= min_length:
            starts.append(last_start)

    return [wav[:, start:start + chunk_length].contiguous() for start in starts]


def unique_path_table(csv_path, max_paths_per_speaker=0, seed=0):
    table = pd.read_csv(csv_path)
    if not {"spk", "path"} <= set(table.columns):
        raise RuntimeError(f"Missing spk/path columns in {csv_path}")

    conflicts = table.groupby("path")["spk"].nunique()
    conflicts = conflicts[conflicts > 1]
    if len(conflicts):
        raise RuntimeError(f"A path has multiple speakers: {conflicts.head().to_dict()}")

    table = table.groupby("path", sort=False).agg({"spk": "first"}).reset_index()
    table["spk"] = table["spk"].astype(str)
    table["path"] = table["path"].astype(str)

    if int(max_paths_per_speaker) > 0:
        rng = np.random.default_rng(int(seed))
        selected = []
        for _, group in table.groupby("spk", sort=True):
            group = group.sort_values("path").reset_index(drop=True)
            if len(group) > int(max_paths_per_speaker):
                indices = rng.choice(
                    len(group),
                    size=int(max_paths_per_speaker),
                    replace=False,
                )
                group = group.iloc[np.sort(indices)].copy()
            selected.append(group)
        table = pd.concat(selected, ignore_index=True)

    return table.reset_index(drop=True)


@torch.no_grad()
def embed_waveform_segment(segment, model, feature_extractor):
    feature = feature_extractor(segment)
    if isinstance(feature, (tuple, list)):
        feature = feature[0]
    if not torch.is_tensor(feature):
        feature = torch.as_tensor(feature)
    feature = feature.float()
    if feature.ndim != 2:
        raise RuntimeError(f"Unexpected feature shape: {tuple(feature.shape)}")

    embedding = model(feature.unsqueeze(0).to(device))
    if isinstance(embedding, (tuple, list)):
        embedding = embedding[0]
    embedding = embedding.squeeze(0)
    if embedding.ndim != 1:
        raise RuntimeError(f"Unexpected embedding shape: {tuple(embedding.shape)}")
    return embedding.detach().cpu().float()


@torch.no_grad()
def extract_embeddings(
    csv_path,
    model,
    feature_extractor,
    cache_path=None,
    max_paths_per_speaker=0,
):
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists() and not FORCE_REEXTRACT:
            cached = np.load(cache_path, allow_pickle=True)
            print("Loaded cache:", cache_path)
            return cached["embs"], cached["spks"], cached["paths"]

    table = unique_path_table(
        csv_path,
        max_paths_per_speaker=max_paths_per_speaker,
        seed=TRIAL_SEED,
    )

    model.eval()
    embeddings = []
    output_speakers = []
    output_paths = []

    for index, row in table.iterrows():
        wav = load_audio(row["path"], sample_rate=16000)
        segment_embeddings = [
            embed_waveform_segment(segment, model, feature_extractor)
            for segment in make_segments(wav, sample_rate=16000)
        ]

        # Important: no segment-wise L2 normalization.
        embedding = torch.stack(segment_embeddings, dim=0).mean(dim=0, keepdim=True)
        embedding = F.normalize(embedding, p=2, dim=1).squeeze(0)

        embeddings.append(embedding.numpy())
        output_speakers.append(str(row["spk"]))
        output_paths.append(str(row["path"]))

        if index % 100 == 0:
            print(f"embedding extraction: {index}/{len(table)}")

    embeddings = np.stack(embeddings).astype(np.float32)
    output_speakers = np.asarray(output_speakers)
    output_paths = np.asarray(output_paths)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            embs=embeddings,
            spks=output_speakers,
            paths=output_paths,
        )
        print("Saved cache:", cache_path)

    return embeddings, output_speakers, output_paths


def controlled_pairs(labels, nontargets_per_anchor, max_target_pairs_per_speaker, seed):
    rng = np.random.default_rng(int(seed))
    labels = np.asarray(labels)

    target_pairs = []
    for speaker in sorted(set(labels.tolist())):
        indices = np.where(labels == speaker)[0]
        pairs = [
            (int(indices[a]), int(indices[b]))
            for a in range(len(indices) - 1)
            for b in range(a + 1, len(indices))
        ]
        if int(max_target_pairs_per_speaker) > 0 and len(pairs) > int(max_target_pairs_per_speaker):
            chosen = rng.choice(
                len(pairs),
                size=int(max_target_pairs_per_speaker),
                replace=False,
            )
            pairs = [pairs[int(i)] for i in np.sort(chosen)]
        target_pairs.extend(pairs)

    non_target_pairs = []
    seen = set()
    for i in range(len(labels)):
        candidates = np.where(labels != labels[i])[0]
        if len(candidates) == 0:
            continue
        k = int(nontargets_per_anchor)
        chosen = candidates if k <= 0 or k >= len(candidates) else rng.choice(candidates, size=k, replace=False)
        for j in chosen:
            j = int(j)
            pair = (i, j) if i < j else (j, i)
            if pair not in seen:
                seen.add(pair)
                non_target_pairs.append(pair)

    return target_pairs, non_target_pairs


def l2_normalize_np(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit_zscore(x, eps=1e-5):
    x = np.asarray(x, dtype=np.float32)
    mu = x.mean(axis=0, keepdims=True)
    sd = np.maximum(x.std(axis=0, keepdims=True), eps)
    return mu, sd


def apply_zscore(x, mu, sd):
    return (np.asarray(x, dtype=np.float32) - mu) / sd


def trial_scores_from_embeddings(embeddings):
    z = l2_normalize_np(embeddings)
    scores = []
    labels = []
    for i, j in TARGET_PAIRS:
        scores.append(float(np.dot(z[i], z[j])))
        labels.append(1)
    for i, j in NON_TARGET_PAIRS:
        scores.append(float(np.dot(z[i], z[j])))
        labels.append(0)
    return np.asarray(scores, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def eer_from_scores(scores, labels):
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    index = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = 0.5 * (fpr[index] + fnr[index])
    return {
        "eer_percent": float(100.0 * eer),
        "threshold": float(thresholds[index]),
        "target_pairs": int(labels.sum()),
        "non_target_pairs": int((labels == 0).sum()),
    }


def eer_from_embeddings(embeddings):
    scores, labels = trial_scores_from_embeddings(embeddings)
    return eer_from_scores(scores, labels)

# Original cell 5
# ============================================================
# 4. Wide Residual Adapter and training utilities
# ============================================================


class EmbeddingDataset(Dataset):
    def __init__(self, embeddings, labels):
        self.x = torch.as_tensor(embeddings, dtype=torch.float32)
        unique = sorted(set(map(str, labels)))
        self.label_to_id = {speaker: index for index, speaker in enumerate(unique)}
        self.y = torch.tensor(
            [self.label_to_id[str(speaker)] for speaker in labels],
            dtype=torch.long,
        )

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


class PKBatchSampler(Sampler):
    def __init__(self, labels, p, k, batches_per_epoch, seed=0):
        self.labels = np.asarray(labels)
        self.p = int(p)
        self.k = int(k)
        self.batches = int(batches_per_epoch)
        self.seed = int(seed)
        self.iteration = 0
        self.by_label = {
            label: np.where(self.labels == label)[0]
            for label in sorted(set(self.labels.tolist()))
        }
        if len(self.by_label) < self.p:
            raise ValueError(f"Need P={self.p} speakers, found {len(self.by_label)}")

    def __len__(self):
        return self.batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.iteration)
        self.iteration += 1
        labels = np.asarray(list(self.by_label.keys()), dtype=object)
        for _ in range(self.batches):
            chosen_labels = rng.choice(labels, self.p, replace=False)
            batch = []
            for label in chosen_labels:
                indices = self.by_label[label]
                chosen = rng.choice(indices, self.k, replace=(len(indices) < self.k))
                batch.extend(chosen.tolist())
            rng.shuffle(batch)
            yield batch


class WideResidualAdapter(nn.Module):
    def __init__(self, dim=192, hidden_dim=384, dropout=0.40, alpha_init=0.1):
        super().__init__()
        self.fc1 = nn.Linear(int(dim), int(hidden_dim))
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(int(hidden_dim), int(dim))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

    def residual(self, x):
        return self.fc2(self.dropout(self.activation(self.fc1(x))))

    def forward(self, x):
        return x + self.alpha * self.residual(x)


def supcon_loss(z, labels, temperature=0.07):
    z = F.normalize(z, dim=1)
    logits = z @ z.T / float(temperature)
    labels = labels.view(-1, 1)
    same = labels.eq(labels.T)
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positive = same & ~eye
    valid = positive.any(dim=1)
    if not valid.any():
        return z.sum() * 0.0

    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    exp_logits = torch.exp(logits) * (~eye).float()
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
    mean_positive = (
        (positive.float() * log_prob).sum(dim=1)
        / positive.float().sum(dim=1).clamp_min(1)
    )
    return -mean_positive[valid].mean()


@torch.no_grad()
def apply_adapter(adapter, embeddings):
    adapter.eval()
    tensor = torch.as_tensor(embeddings, dtype=torch.float32, device=device)
    output = adapter(tensor)
    return F.normalize(output, p=2, dim=1).cpu().numpy()


def evaluate_adapter(adapter, eval_embeddings, zscore_scores, trial_labels):
    adapted_embeddings = apply_adapter(adapter, eval_embeddings)
    adapter_scores, labels = trial_scores_from_embeddings(adapted_embeddings)
    assert np.array_equal(labels, trial_labels)

    fusion_scores = (
        FUSION_ALPHA * adapter_scores
        + (1.0 - FUSION_ALPHA) * zscore_scores
    )

    x = torch.as_tensor(eval_embeddings, dtype=torch.float32, device=device)
    adapter.eval()
    with torch.no_grad():
        y_raw = adapter(x)
        residual_ratio = (
            torch.linalg.vector_norm(y_raw - x, dim=1)
            / torch.linalg.vector_norm(x, dim=1).clamp_min(1e-12)
        ).mean().item()

    return {
        "adapter_scores": adapter_scores,
        "fusion_scores": fusion_scores,
        "adapter_stats": eer_from_scores(adapter_scores, labels),
        "fusion_stats": eer_from_scores(fusion_scores, labels),
        "score_correlation_with_zscore": float(np.corrcoef(adapter_scores, zscore_scores)[0, 1]),
        "residual_ratio_mean": float(residual_ratio),
        "alpha": float(adapter.alpha.detach().cpu().item()),
    }


def load_completed_adapter_run(seed_dir):
    history_path = seed_dir / "history.csv"
    score_path = seed_dir / "scores_all_epochs.npz"
    if not history_path.exists() or not score_path.exists():
        return None

    history = pd.read_csv(history_path)
    payload = np.load(score_path)
    expected_epochs = list(range(ADAPTER_EPOCHS + 1))
    epochs = payload["epochs"].astype(int).tolist()
    if epochs != expected_epochs:
        return None

    return {
        "history": history,
        "adapter_scores": {
            epoch: payload["adapter_score_matrix"][index]
            for index, epoch in enumerate(epochs)
        },
        "fusion_scores": {
            epoch: payload["fusion_score_matrix"][index]
            for index, epoch in enumerate(epochs)
        },
    }


def train_adapter_one_seed(
    run_name,
    output_root,
    run_seed,
    train_embeddings,
    train_labels,
    eval_embeddings,
    zscore_scores,
    trial_labels,
    force_retrain=False,
):
    run_seed = int(run_seed)
    seed_dir = Path(output_root) / run_name / f"seed_{run_seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    if not force_retrain:
        completed = load_completed_adapter_run(seed_dir)
        if completed is not None:
            print("Loaded completed adapter run:", seed_dir)
            return completed

    set_seed(run_seed)
    dataset = EmbeddingDataset(train_embeddings, train_labels)
    sampler = PKBatchSampler(
        dataset.y.numpy(),
        P_SPEAKERS,
        K_UTTERANCES,
        BATCHES_PER_EPOCH,
        seed=run_seed,
    )
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0)

    adapter = WideResidualAdapter(
        dim=train_embeddings.shape[1],
        hidden_dim=ADAPTER_HIDDEN_DIM,
        dropout=ADAPTER_DROPOUT,
    ).to(device)
    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=ADAPTER_LR,
        weight_decay=ADAPTER_WEIGHT_DECAY,
    )

    history = []
    adapter_scores_by_epoch = {}
    fusion_scores_by_epoch = {}

    evaluation = evaluate_adapter(adapter, eval_embeddings, zscore_scores, trial_labels)
    history.append({
        "seed": run_seed,
        "epoch": 0,
        "loss": np.nan,
        "supcon": np.nan,
        "target_identity": 0.0,
        "adapter_eer_percent": evaluation["adapter_stats"]["eer_percent"],
        "fusion_eer_percent": evaluation["fusion_stats"]["eer_percent"],
        "score_correlation_with_zscore": evaluation["score_correlation_with_zscore"],
        "residual_ratio_mean": evaluation["residual_ratio_mean"],
        "alpha": evaluation["alpha"],
    })
    adapter_scores_by_epoch[0] = evaluation["adapter_scores"]
    fusion_scores_by_epoch[0] = evaluation["fusion_scores"]

    for epoch in range(1, ADAPTER_EPOCHS + 1):
        adapter.train()
        total_loss = 0.0
        total_supcon = 0.0
        total_identity = 0.0
        total_count = 0

        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            output = adapter(x)
            loss_supcon = supcon_loss(output, y, SUPCON_TEMPERATURE)
            loss_identity = F.mse_loss(output, x)
            loss = loss_supcon + TARGET_IDENTITY_LAMBDA * loss_identity

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), GRAD_CLIP)
            optimizer.step()

            batch_size = len(x)
            total_count += batch_size
            total_loss += float(loss.item()) * batch_size
            total_supcon += float(loss_supcon.item()) * batch_size
            total_identity += float(loss_identity.item()) * batch_size

        evaluation = evaluate_adapter(adapter, eval_embeddings, zscore_scores, trial_labels)
        row = {
            "seed": run_seed,
            "epoch": epoch,
            "loss": total_loss / total_count,
            "supcon": total_supcon / total_count,
            "target_identity": total_identity / total_count,
            "adapter_eer_percent": evaluation["adapter_stats"]["eer_percent"],
            "fusion_eer_percent": evaluation["fusion_stats"]["eer_percent"],
            "score_correlation_with_zscore": evaluation["score_correlation_with_zscore"],
            "residual_ratio_mean": evaluation["residual_ratio_mean"],
            "alpha": evaluation["alpha"],
        }
        history.append(row)
        adapter_scores_by_epoch[epoch] = evaluation["adapter_scores"]
        fusion_scores_by_epoch[epoch] = evaluation["fusion_scores"]
        print(run_name, row)

        torch.save(
            {
                "seed": run_seed,
                "epoch": epoch,
                "hidden_dim": ADAPTER_HIDDEN_DIM,
                "dropout": ADAPTER_DROPOUT,
                "state_dict": {
                    key: value.detach().cpu()
                    for key, value in adapter.state_dict().items()
                },
            },
            seed_dir / f"adapter_epoch_{epoch:02d}.pt",
        )

    history_df = pd.DataFrame(history)
    history_df.to_csv(seed_dir / "history.csv", index=False)

    epochs = np.arange(ADAPTER_EPOCHS + 1, dtype=np.int64)
    np.savez_compressed(
        seed_dir / "scores_all_epochs.npz",
        epochs=epochs,
        adapter_score_matrix=np.stack([adapter_scores_by_epoch[int(e)] for e in epochs]),
        fusion_score_matrix=np.stack([fusion_scores_by_epoch[int(e)] for e in epochs]),
        zscore_scores=zscore_scores,
        labels=trial_labels,
    )

    del adapter
    torch.cuda.empty_cache()
    return {
        "history": history_df,
        "adapter_scores": adapter_scores_by_epoch,
        "fusion_scores": fusion_scores_by_epoch,
    }


def summarize_seed_runs(run_results, seeds, zscore_scores, trial_labels, output_dir):
    histories = []
    summary_rows = []
    for seed in seeds:
        history = run_results[int(seed)]["history"].copy()
        histories.append(history)

    all_history = pd.concat(histories, ignore_index=True)
    all_history.to_csv(Path(output_dir) / "all_seed_histories.csv", index=False)

    for epoch in range(ADAPTER_EPOCHS + 1):
        epoch_df = all_history[all_history["epoch"] == epoch]
        score_matrix = np.stack([
            run_results[int(seed)]["adapter_scores"][epoch]
            for seed in seeds
        ])
        ensemble_adapter_scores = score_matrix.mean(axis=0)
        ensemble_fusion_scores = (
            FUSION_ALPHA * ensemble_adapter_scores
            + (1.0 - FUSION_ALPHA) * zscore_scores
        )
        summary_rows.append({
            "epoch": epoch,
            "adapter_eer_mean": epoch_df["adapter_eer_percent"].mean(),
            "adapter_eer_std": epoch_df["adapter_eer_percent"].std(ddof=0),
            "fusion_eer_mean": epoch_df["fusion_eer_percent"].mean(),
            "fusion_eer_std": epoch_df["fusion_eer_percent"].std(ddof=0),
            "seed_ensemble_adapter_eer": eer_from_scores(
                ensemble_adapter_scores, trial_labels
            )["eer_percent"],
            "seed_ensemble_fusion_eer": eer_from_scores(
                ensemble_fusion_scores, trial_labels
            )["eer_percent"],
            "score_correlation_mean": epoch_df["score_correlation_with_zscore"].mean(),
            "residual_ratio_mean": epoch_df["residual_ratio_mean"].mean(),
            "alpha_mean": epoch_df["alpha"].mean(),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(Path(output_dir) / "epoch_summary.csv", index=False)
    return all_history, summary_df

# Original cell 7
# ============================================================
# 5. FBank extraction and Wide Adapter training
# ============================================================

fbank_config, fbank_model, fbank_feature_extractor = build_pretrained_frontend(
    "fbank",
    FBANK_EXP_DIR,
)
for parameter in fbank_model.parameters():
    parameter.requires_grad = False

fbank_train_embs, fbank_train_labels, fbank_train_paths = extract_embeddings(
    TRAIN_CSV,
    fbank_model,
    fbank_feature_extractor,
    cache_path=CACHE_DIR / "fbank_train_embeddings.npz",
    max_paths_per_speaker=0,
)
fbank_eval_embs, fbank_eval_labels, fbank_eval_paths = extract_embeddings(
    EVAL_CSV,
    fbank_model,
    fbank_feature_extractor,
    cache_path=CACHE_DIR / "fbank_eval_embeddings.npz",
    max_paths_per_speaker=EVAL_MAX_PATHS_PER_SPEAKER,
)

TARGET_PAIRS, NON_TARGET_PAIRS = controlled_pairs(
    fbank_eval_labels,
    nontargets_per_anchor=EVAL_NONTARGETS_PER_ANCHOR,
    max_target_pairs_per_speaker=EVAL_MAX_TARGET_PAIRS_PER_SPEAKER,
    seed=TRIAL_SEED,
)
REFERENCE_EVAL_PATHS = fbank_eval_paths.copy()
REFERENCE_EVAL_LABELS = fbank_eval_labels.copy()

fbank_z_mu, fbank_z_sd = fit_zscore(fbank_train_embs)
fbank_zscore_eval_embs = l2_normalize_np(
    apply_zscore(fbank_eval_embs, fbank_z_mu, fbank_z_sd)
)
fbank_zscore_scores, fbank_trial_labels = trial_scores_from_embeddings(
    fbank_zscore_eval_embs
)
fbank_baseline_scores, baseline_trial_labels = trial_scores_from_embeddings(
    fbank_eval_embs
)
assert np.array_equal(fbank_trial_labels, baseline_trial_labels)

print("FBank train embeddings:", fbank_train_embs.shape)
print("FBank eval embeddings :", fbank_eval_embs.shape)
print("target trials:", len(TARGET_PAIRS))
print("non-target trials:", len(NON_TARGET_PAIRS))
print("FBank baseline:", eer_from_scores(fbank_baseline_scores, fbank_trial_labels))
print("Target z-score:", eer_from_scores(fbank_zscore_scores, fbank_trial_labels))

raw_fbank_train = l2_normalize_np(fbank_train_embs)
raw_fbank_eval = l2_normalize_np(fbank_eval_embs)

fbank_runs = {}
for run_seed in ADAPTER_SEEDS:
    print("\n" + "=" * 90)
    print("FBank adapter seed:", run_seed)
    fbank_runs[int(run_seed)] = train_adapter_one_seed(
        run_name="wide_h384_drop040",
        output_root=FBANK_EXP_DIR,
        run_seed=run_seed,
        train_embeddings=raw_fbank_train,
        train_labels=fbank_train_labels,
        eval_embeddings=raw_fbank_eval,
        zscore_scores=fbank_zscore_scores,
        trial_labels=fbank_trial_labels,
        force_retrain=FORCE_RETRAIN_FBANK,
    )

fbank_history_df, fbank_summary_df = summarize_seed_runs(
    fbank_runs,
    ADAPTER_SEEDS,
    fbank_zscore_scores,
    fbank_trial_labels,
    FBANK_EXP_DIR,
)

print("\nFBank fixed report epochs")
display(fbank_summary_df[fbank_summary_df["epoch"].isin(ADAPTER_REPORT_EPOCHS)])

# Original cell 9
# ============================================================
# MFCC 1. Experimental settings and checkpoint discovery
# ============================================================

from pathlib import Path


MFCC_DIM = 80
FORCE_RETRAIN_MFCC = False

MFCC_EXP_DIR = (
    EXP_ROOT
    / "mfcc_wide384_drop040"
)
MFCC_EXP_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def find_pretrained_mfcc_checkpoint():
    """
    MFCC用ECAPA-TDNNのembedding_model.ckptを検索する。
    """

    candidates = [
        (
            SITW_ROOT
            / "Pretrained_model/ecapa/"
              "mfcc_ecapa_test_10epoch/"
              "models/CKPT-EPOCH-10-00/"
              "embedding_model.ckpt"
        ),
        (
            SITW_ROOT
            / "Pretrained_model/ecapa/"
              "ecapa_mfcc_test_10epoch/"
              "models/CKPT-EPOCH-10-00/"
              "embedding_model.ckpt"
        ),
        (
            SITW_ROOT
            / "Pretrained_model/ecapa/"
              "mfcc_ecapa/"
              "models/CKPT-EPOCH-10-00/"
              "embedding_model.ckpt"
        ),
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    search_root = (
        SITW_ROOT
        / "Pretrained_model"
    )

    matches = sorted(
        path
        for path in search_root.rglob(
            "embedding_model.ckpt"
        )
        if "mfcc" in str(path).lower()
    )

    if len(matches) == 1:
        return matches[0]

    if len(matches) == 0:
        print(
            "Available embedding checkpoints:"
        )

        for path in sorted(
            search_root.rglob(
                "embedding_model.ckpt"
            )
        ):
            print(" ", path)

        raise FileNotFoundError(
            "MFCC用のembedding_model.ckptが"
            "見つかりませんでした。"
        )

    print(
        "Multiple MFCC checkpoints were found:"
    )

    for path in matches:
        print(" ", path)

    raise RuntimeError(
        "MFCC checkpointを一意に決定できません。"
        "PRETRAINED_MFCCを手動で指定してください。"
    )


PRETRAINED_MFCC = (
    find_pretrained_mfcc_checkpoint()
)


# MFCC用ECAPAも80次元入力なので、
# モデル構造の生成には既存のFBank用YAMLを使う。
MFCC_ECAPA_CONFIG_PATH = Path(
    FBANK_CONFIG_PATH
)


print(
    "MFCC ECAPA config:",
    MFCC_ECAPA_CONFIG_PATH,
)
print(
    "MFCC checkpoint:",
    PRETRAINED_MFCC,
)
print(
    "MFCC output directory:",
    MFCC_EXP_DIR,
)

assert (
    "runtime_mfcc"
    not in str(MFCC_ECAPA_CONFIG_PATH)
), MFCC_ECAPA_CONFIG_PATH

assert PRETRAINED_MFCC.exists(), (
    f"Missing MFCC checkpoint: "
    f"{PRETRAINED_MFCC}"
)

# Original cell 10
# ============================================================
# MFCC 2. Kaldi-compatible MFCC feature extractor
# ============================================================


class KaldiMFCC:
    """
    Kaldi互換MFCC。

    出力形状:
        [number_of_frames, num_ceps]

    今回はECAPA-TDNNへの入力をFBank、AFSCと同じ
    80次元に合わせるため、num_ceps=80とする。
    """

    def __init__(
        self,
        num_ceps=80,
        num_mel_bins=80,
        sample_rate=16000,
        mean_nor=True,
    ):
        self.num_ceps = int(num_ceps)
        self.num_mel_bins = int(num_mel_bins)
        self.sample_rate = int(sample_rate)
        self.mean_nor = bool(mean_nor)

        if self.num_ceps <= 0:
            raise ValueError(
                "num_ceps must be positive."
            )

        if self.num_mel_bins <= 0:
            raise ValueError(
                "num_mel_bins must be positive."
            )

        if self.num_ceps > self.num_mel_bins:
            raise ValueError(
                "num_ceps must not exceed "
                "num_mel_bins."
            )

    def __call__(
        self,
        wav,
        dither=0.0,
    ):
        if not torch.is_tensor(wav):
            wav = torch.as_tensor(wav)

        wav = wav.float()

        if wav.ndim == 1:
            wav = wav.unsqueeze(0)

        if wav.ndim != 2:
            raise RuntimeError(
                "Unexpected waveform shape: "
                f"{tuple(wav.shape)}"
            )

        # 複数チャネルなら第1チャネルのみ使用
        if wav.shape[0] > 1:
            wav = wav[:1]

        if wav.shape[1] == 0:
            raise RuntimeError(
                "Empty waveform."
            )

        feature = (
            torchaudio.compliance.kaldi.mfcc(
                wav,
                sample_frequency=float(
                    self.sample_rate
                ),
                frame_length=25.0,
                frame_shift=10.0,
                num_mel_bins=(
                    self.num_mel_bins
                ),
                num_ceps=self.num_ceps,
                low_freq=20.0,
                high_freq=0.0,
                dither=float(dither),
                preemphasis_coefficient=0.97,
                window_type="povey",
                snip_edges=True,
                round_to_power_of_two=True,
                use_energy=False,
                raw_energy=True,
                cepstral_lifter=22.0,
                subtract_mean=False,
                htk_compat=False,
            )
        )

        if feature.ndim != 2:
            raise RuntimeError(
                "Unexpected MFCC shape: "
                f"{tuple(feature.shape)}"
            )

        if feature.shape[1] != self.num_ceps:
            raise RuntimeError(
                "MFCC dimension mismatch: "
                f"{tuple(feature.shape)}"
            )

        # 各MFCC係数について時間平均を除去
        if self.mean_nor:
            feature = (
                feature
                - feature.mean(
                    dim=0,
                    keepdim=True,
                )
            )

        if not torch.isfinite(
            feature
        ).all():
            raise RuntimeError(
                "MFCC contains NaN or Inf."
            )

        return feature.contiguous()

# Original cell 11
# ============================================================
# MFCC 3. Build pretrained MFCC ECAPA front end
# ============================================================


def build_pretrained_mfcc_frontend(
    exp_dir,
):
    """
    MFCC用の事前学習ECAPA-TDNNと
    MFCC特徴抽出器を構築する。

    ECAPAの構造生成には、
    既存のFBank用80次元YAMLを使用する。

    特徴抽出器はYAML内のFBankではなく、
    KaldiMFCCへ差し替える。
    """

    exp_dir = Path(exp_dir)
    exp_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config_path = Path(
        FBANK_CONFIG_PATH
    )

    checkpoint_path = Path(
        PRETRAINED_MFCC
    )

    # Colab再起動後にruntime YAMLが消えている場合
    if not config_path.exists():
        if (
            "write_runtime_config"
            not in globals()
        ):
            raise RuntimeError(
                "FBank runtime YAMLがありません。"
                "先にSpeaker-disjoint split and "
                "runtime configsセルを実行してください。"
            )

        write_runtime_config(
            config_path,
            "fbank",
        )

    if not config_path.exists():
        raise FileNotFoundError(
            "FBank runtime configがありません: "
            f"{config_path}"
        )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            "MFCC checkpointがありません: "
            f"{checkpoint_path}"
        )

    print(
        "MFCC ECAPA config:",
        config_path,
    )
    print(
        "MFCC checkpoint:",
        checkpoint_path,
    )

    config = build_config(
        str(config_path),
        [
            "--data",
            str(TRAIN_CSV),
            "--exp_dir",
            str(exp_dir),
        ],
        True,
    )

    model = build(
        "embedding_model",
        config,
    )

    feature_extractor = KaldiMFCC(
        num_ceps=MFCC_DIM,
        num_mel_bins=MFCC_DIM,
        sample_rate=16000,
        mean_nor=True,
    )

    load_embedding_checkpoint(
        model,
        checkpoint_path,
    )

    model = model.to(device)
    model.eval()

    return (
        config,
        model,
        feature_extractor,
    )

# Original cell 12
# ============================================================
# MFCC 4. Front-end smoke test
# ============================================================


mfcc_config, mfcc_model, mfcc_feature_extractor = (
    build_pretrained_mfcc_frontend(
        MFCC_EXP_DIR
    )
)


# 事前学習ECAPAは固定
for parameter in mfcc_model.parameters():
    parameter.requires_grad = False

mfcc_model.eval()


# 学習CSVの最初の音声で動作確認
mfcc_test_table = unique_path_table(
    TRAIN_CSV,
    max_paths_per_speaker=0,
    seed=0,
)

mfcc_test_path = (
    mfcc_test_table.iloc[0]["path"]
)

mfcc_test_wav = load_audio(
    mfcc_test_path,
    sample_rate=16000,
)

mfcc_test_feature = (
    mfcc_feature_extractor(
        mfcc_test_wav
    )
)

print(
    "Test audio:",
    mfcc_test_path,
)
print(
    "Waveform shape:",
    tuple(mfcc_test_wav.shape),
)
print(
    "MFCC feature shape:",
    tuple(mfcc_test_feature.shape),
)

assert (
    mfcc_test_feature.ndim == 2
)
assert (
    mfcc_test_feature.shape[1]
    == MFCC_DIM
)
assert torch.isfinite(
    mfcc_test_feature
).all()


with torch.inference_mode():
    mfcc_test_embedding = mfcc_model(
        mfcc_test_feature
        .unsqueeze(0)
        .to(device)
    )

    if isinstance(
        mfcc_test_embedding,
        (tuple, list),
    ):
        mfcc_test_embedding = (
            mfcc_test_embedding[0]
        )

print(
    "MFCC embedding shape:",
    tuple(mfcc_test_embedding.shape),
)

assert (
    mfcc_test_embedding.ndim == 2
)
assert (
    mfcc_test_embedding.shape[1]
    == 192
)
assert torch.isfinite(
    mfcc_test_embedding
).all()

print(
    "MFCC front-end smoke test passed."
)

# Original cell 13
# ============================================================
# MFCC 5. Extract train and evaluation embeddings
# ============================================================


MFCC_TRAIN_CACHE = (
    CACHE_DIR
    / "mfcc_train_embeddings.npz"
)

MFCC_EVAL_CACHE = (
    CACHE_DIR
    / "mfcc_eval_embeddings.npz"
)


mfcc_train_embs, mfcc_train_labels, mfcc_train_paths = (
    extract_embeddings(
        TRAIN_CSV,
        mfcc_model,
        mfcc_feature_extractor,
        cache_path=MFCC_TRAIN_CACHE,
        max_paths_per_speaker=0,
    )
)


mfcc_eval_embs, mfcc_eval_labels, mfcc_eval_paths = (
    extract_embeddings(
        EVAL_CSV,
        mfcc_model,
        mfcc_feature_extractor,
        cache_path=MFCC_EVAL_CACHE,
        max_paths_per_speaker=(
            EVAL_MAX_PATHS_PER_SPEAKER
        ),
    )
)


print(
    "MFCC train embeddings:",
    mfcc_train_embs.shape,
)
print(
    "MFCC eval embeddings :",
    mfcc_eval_embs.shape,
)


assert (
    mfcc_train_embs.ndim == 2
)
assert (
    mfcc_eval_embs.ndim == 2
)
assert (
    mfcc_train_embs.shape[1] == 192
)
assert (
    mfcc_eval_embs.shape[1] == 192
)


# FBankと完全に同じ評価音声であることを確認
if not np.array_equal(
    mfcc_eval_paths,
    REFERENCE_EVAL_PATHS,
):
    raise RuntimeError(
        "MFCCとFBankで評価pathの"
        "順序が異なります。"
    )


if not np.array_equal(
    mfcc_eval_labels.astype(str),
    REFERENCE_EVAL_LABELS.astype(str),
):
    raise RuntimeError(
        "MFCCとFBankで評価labelの"
        "順序が異なります。"
    )


print(
    "MFCC and FBank use identical "
    "evaluation paths and labels."
)

# Original cell 14
# ============================================================
# MFCC 6. Baseline and z-score evaluation
# ============================================================


mfcc_baseline_scores, mfcc_trial_labels = (
    trial_scores_from_embeddings(
        mfcc_eval_embs
    )
)


mfcc_baseline_stats = (
    eer_from_scores(
        mfcc_baseline_scores,
        mfcc_trial_labels,
    )
)


mfcc_z_mu, mfcc_z_sd = fit_zscore(
    mfcc_train_embs
)


mfcc_zscore_eval_embs = (
    l2_normalize_np(
        apply_zscore(
            mfcc_eval_embs,
            mfcc_z_mu,
            mfcc_z_sd,
        )
    )
)


mfcc_zscore_scores, mfcc_zscore_labels = (
    trial_scores_from_embeddings(
        mfcc_zscore_eval_embs
    )
)


if not np.array_equal(
    mfcc_trial_labels,
    mfcc_zscore_labels,
):
    raise RuntimeError(
        "MFCC baselineとz-scoreで"
        "trial labelsが異なります。"
    )


# FBankと同一trialであることを確認
if not np.array_equal(
    mfcc_trial_labels,
    fbank_trial_labels,
):
    raise RuntimeError(
        "MFCCとFBankでtrial labelsが"
        "異なります。"
    )


mfcc_zscore_stats = (
    eer_from_scores(
        mfcc_zscore_scores,
        mfcc_trial_labels,
    )
)


print(
    "MFCC baseline:",
    mfcc_baseline_stats,
)

print(
    "MFCC z-score:",
    mfcc_zscore_stats,
)

# Original cell 15
# ============================================================
# MFCC 7. Train Wide 384 Adapter for three seeds
# ============================================================


raw_mfcc_train = l2_normalize_np(
    mfcc_train_embs
)

raw_mfcc_eval = l2_normalize_np(
    mfcc_eval_embs
)


mfcc_runs = {}


for run_seed in ADAPTER_SEEDS:
    print(
        "\n" + "=" * 90
    )

    print(
        "MFCC adapter seed:",
        run_seed,
    )

    mfcc_runs[int(run_seed)] = (
        train_adapter_one_seed(
            run_name=(
                "wide_h384_drop040"
            ),
            output_root=(
                MFCC_EXP_DIR
            ),
            run_seed=run_seed,
            train_embeddings=(
                raw_mfcc_train
            ),
            train_labels=(
                mfcc_train_labels
            ),
            eval_embeddings=(
                raw_mfcc_eval
            ),
            zscore_scores=(
                mfcc_zscore_scores
            ),
            trial_labels=(
                mfcc_trial_labels
            ),
            force_retrain=(
                FORCE_RETRAIN_MFCC
            ),
        )
    )

# Original cell 16
# ============================================================
# MFCC 8. Summarize the three-seed results
# ============================================================
ADAPTER_REPORT_EPOCHS = [4, 8, 9, 10]

mfcc_history_df, mfcc_summary_df = (
    summarize_seed_runs(
        run_results=mfcc_runs,
        seeds=ADAPTER_SEEDS,
        zscore_scores=(
            mfcc_zscore_scores
        ),
        trial_labels=(
            mfcc_trial_labels
        ),
        output_dir=(
            MFCC_EXP_DIR
        ),
    )
)


mfcc_report_df = (
    mfcc_summary_df[
        mfcc_summary_df[
            "epoch"
        ].isin(
            ADAPTER_REPORT_EPOCHS
        )
    ]
    .copy()
    .reset_index(drop=True)
)


print(
    "MFCC fixed report epochs"
)

display(
    mfcc_report_df
)

print(
    "MFCC baseline:",
    eer_from_scores(
        mfcc_baseline_scores,
        mfcc_trial_labels,
    )["eer_percent"],
)

print(
    "MFCC z-score:",
    eer_from_scores(
        mfcc_zscore_scores,
        mfcc_trial_labels,
    )["eer_percent"],
)

for feature, summary in [("fbank", fbank_summary_df), ("mfcc", mfcc_summary_df)]:
    chosen = int(summary[summary.epoch.between(1,10)].sort_values(["fusion_eer_mean", "epoch"]).iloc[0].epoch)
    print("SupCon selection", feature, "selected", chosen)
