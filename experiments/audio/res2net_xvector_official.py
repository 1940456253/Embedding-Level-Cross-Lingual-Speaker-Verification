# Original cell 1
# ============================================================
# 0. Environment, Drive, package restoration, and imports
# ============================================================

import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import sys
import json
import math
import random
import shutil
import subprocess
import time
import gc
import inspect
import importlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader, Sampler
from sklearn.metrics import roc_curve
from tqdm.auto import tqdm
from IPython.display import display

try:
    from google.colab import drive
    if not Path('/content/drive/MyDrive').exists():
        drive.mount('/content/drive')
except Exception as exc:
    print('Drive mount check:', repr(exc))

assert Path('/content/drive/MyDrive').exists(), 'Google Drive is not mounted.'
assert torch.cuda.is_available(), 'GPU runtime is required.'

DEVICE = torch.device('cuda:0')
torch.cuda.set_device(0)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')

print('GPU:', torch.cuda.get_device_name(0))
print('Torch:', torch.__version__)
print('CUDA:', torch.version.cuda)

MYDRIVE = Path('/content/drive/MyDrive')
DRIVE_ROOT = Path(os.environ["SITW_DRIVE_ROOT"])
assert DRIVE_ROOT.exists(), 'Takenawa Drive root was not found: ' + str(DRIVE_ROOT)

CODE_TAR = DRIVE_ROOT / 'sitw_code_package.tar'
PRETRAINED_TAR = DRIVE_ROOT / 'sitw_pretrained_final_ckpts_package.tar'
DEV_NPY_TAR = DRIVE_ROOT / 'sitw_dev_npy_package.tar'
EVAL_SOURCE_TAR = DRIVE_ROOT / 'eval.tar'

for required in [CODE_TAR, PRETRAINED_TAR, DEV_NPY_TAR, EVAL_SOURCE_TAR]:
    assert required.exists(), f'Missing Takenawa-side resource: {required}'

OUTPUT_ROOT = DRIVE_ROOT / 'final_test_res2net_xvector_fixed_afsc_selected_adapters'
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

SITW_ROOT = Path('/content/SITW')
DEV_SOURCE_CSV = Path('/content/data/sitw_dev_finetune/train_npy.csv')
DEV_NPY_DIR = SITW_ROOT / 'dev_npy/audio'
EVAL_ROOT = Path('/content/eval')
EVAL_FLAC_DIR = EVAL_ROOT / 'audio'
EVAL_ENROLL_LIST = EVAL_ROOT / 'lists/enroll-core.lst'
EVAL_TRIAL_KEY = EVAL_ROOT / 'keys/core-core.lst'


def restore_tar_from_drive(tar_path, markers):
    tar_path = Path(tar_path)
    markers = [Path(marker) for marker in markers]
    if all(marker.exists() for marker in markers):
        print('Already restored:', tar_path.name)
        return
    if not tar_path.is_file():
        raise FileNotFoundError(f'Tar file not found: {tar_path}')
    print('Extracting directly from Drive:', tar_path)
    subprocess.run(['tar', '-xf', str(tar_path), '-C', '/content'], check=True)
    missing = [str(marker) for marker in markers if not marker.exists()]
    if missing:
        raise FileNotFoundError(f'{tar_path.name} did not create expected paths: {missing}')


restore_tar_from_drive(CODE_TAR, [SITW_ROOT / 'speakerlab'])
restore_tar_from_drive(PRETRAINED_TAR, [SITW_ROOT / 'Pretrained_model'])
restore_tar_from_drive(DEV_NPY_TAR, [DEV_SOURCE_CSV, DEV_NPY_DIR])
restore_tar_from_drive(EVAL_SOURCE_TAR, [EVAL_FLAC_DIR, EVAL_ENROLL_LIST, EVAL_TRIAL_KEY])

eval_flacs = sorted(EVAL_FLAC_DIR.glob('*.flac'))
if len(eval_flacs) != 2883:
    raise RuntimeError(f'Expected 2883 Eval FLAC files, found {len(eval_flacs)}')

os.chdir(SITW_ROOT)
if str(SITW_ROOT) not in sys.path:
    sys.path.insert(0, str(SITW_ROOT))

from speakerlab.utils.config import build_config
from speakerlab.utils.builder import build
from speakerlab.utils.utils import set_seed

print('Drive root      :', DRIVE_ROOT)
print('Output root     :', OUTPUT_ROOT)
print('SITW root       :', SITW_ROOT)
print('Dev NPY source  :', DEV_NPY_DIR)
print('Eval FLAC source:', EVAL_FLAC_DIR)
print('Eval FLAC count :', len(eval_flacs))

# Original cell 3
# ============================================================
# 1. Build all-Dev tuning CSV and official Eval core-core trials
# ============================================================

import soundfile as soundfile

SAMPLE_RATE = 16000
DATA_ROOT = Path('/content/data/sitw_final_res2net_xvector_fixed_afsc')
DATA_ROOT.mkdir(parents=True, exist_ok=True)

source_dev_df = pd.read_csv(DEV_SOURCE_CSV, dtype={'spk': str, 'path': str})
if not {'spk', 'path'} <= set(source_dev_df.columns):
    raise RuntimeError(f'Dev source CSV must contain spk/path columns: {DEV_SOURCE_CSV}')

train_rows = []
missing_dev_npy = []
for row in source_dev_df[['spk', 'path']].drop_duplicates('path').itertuples(index=False):
    original_path = Path(str(row.path))
    npy_path = DEV_NPY_DIR / original_path.name
    if not npy_path.is_file():
        missing_dev_npy.append(str(npy_path))
        continue
    train_rows.append({'spk': str(row.spk), 'path': str(npy_path), 'utt_id': npy_path.stem})

if missing_dev_npy:
    raise FileNotFoundError(
        f'Missing {len(missing_dev_npy)} Dev NPY files. First paths: {missing_dev_npy[:20]}'
    )

TRAIN_DF = pd.DataFrame(train_rows).drop_duplicates('path').reset_index(drop=True)
TRAIN_CSV = DATA_ROOT / 'train_all_dev.csv'
TRAIN_DF[['spk', 'path', 'utt_id']].to_csv(TRAIN_CSV, index=False)

EVAL_SCP = DATA_ROOT / 'eval_wav_flac.scp'
TRIALS_PATH = DATA_ROOT / 'trials_utt'

eval_flac_files = sorted(EVAL_FLAC_DIR.glob('*.flac'))
eval_flac_by_id = {path.stem: path for path in eval_flac_files}
if len(eval_flac_by_id) != len(eval_flac_files):
    raise RuntimeError('Duplicate Eval FLAC stems were found.')

EVAL_SCP.write_text(
    '\n'.join(f'{utt_id} {path}' for utt_id, path in sorted(eval_flac_by_id.items())) + '\n',
    encoding='utf-8',
)

model_to_utt = {}
for line in EVAL_ENROLL_LIST.read_text(encoding='utf-8').splitlines():
    if line.strip():
        model_id, audio_path = line.split(maxsplit=1)
        model_to_utt[model_id] = Path(audio_path).stem

trial_lines = []
required_eval_ids = set()
for line in EVAL_TRIAL_KEY.read_text(encoding='utf-8').splitlines():
    if not line.strip():
        continue
    model_id, test_audio, label = line.split()
    if model_id not in model_to_utt:
        raise KeyError(f'Enrollment model not found: {model_id}')
    enroll_utt = model_to_utt[model_id]
    test_utt = Path(test_audio).stem
    required_eval_ids.update([enroll_utt, test_utt])
    score_label = 'target' if label == 'tgt' else 'nontarget'
    trial_lines.append(f'{enroll_utt} {test_utt} {score_label}')

missing_eval_flac = sorted(required_eval_ids - set(eval_flac_by_id))
if missing_eval_flac:
    raise FileNotFoundError(
        f'Missing {len(missing_eval_flac)} Eval FLAC files required by trials. '
        f'First IDs: {missing_eval_flac[:20]}'
    )

TRIALS_PATH.write_text('\n'.join(trial_lines) + '\n', encoding='utf-8')
TRIAL_DF = pd.read_csv(
    TRIALS_PATH,
    sep=r'\s+',
    names=['enroll_utt', 'test_utt', 'label'],
)

sample_dev_path = sorted(DEV_NPY_DIR.glob('*.npy'))[0]
dev_sample = np.load(sample_dev_path, mmap_mode='r')
eval_info = soundfile.info(str(eval_flac_files[0]))

print('Dev sample            :', sample_dev_path.name, dev_sample.shape, dev_sample.dtype)
print('All-Dev utterances    :', len(TRAIN_DF))
print('All-Dev speakers      :', TRAIN_DF['spk'].nunique())
print('True Eval utterances  :', len(eval_flac_files))
print('Core-core trials      :', len(TRIAL_DF))
print(TRIAL_DF['label'].value_counts())
print('Eval sample           :', eval_flac_files[0].name, eval_info.frames, eval_info.samplerate)

# Original cell 5
# ============================================================
# 2. Immutable shared settings and model specifications
# ============================================================

@dataclass(frozen=True)
class SharedSettings:
    seed: int = 1234
    sample_rate: int = 16000
    adapter_hidden_dim: int = 384
    adapter_dropout: float = 0.40
    adapter_lr: float = 1e-3
    adapter_weight_decay: float = 1e-4
    supcon_temperature: float = 0.07
    identity_lambda: float = 0.05
    p_speakers: int = 8
    k_utterances: int = 4
    batches_per_epoch: int = 100
    grad_clip: float = 5.0
    fusion_alpha: float = 0.50
    chunk_seconds: float = 30.0
    chunk_hop_seconds: float = 30.0
    chunk_min_tail_seconds: float = 2.0
    eval_storage_dtype: Any = np.int16
    feature_batch_size: int = 32
    encoder_microbatch: int = 32
    feature_thread_workers: int = min(16, max(1, os.cpu_count() or 1))
    force_reextract: bool = False
    force_retrain_adapter: bool = False


@dataclass(frozen=True)
class ModelSpec:
    family: str
    label: str
    slug: str
    embedding_dim: int
    standard_model_class: str
    standard_model_args: Tuple[Tuple[str, Any], ...]
    afsc_module: str
    afsc_preferred_tokens: Tuple[str, ...]
    checkpoints: Tuple[Tuple[str, str], ...]
    adapter_epochs: Tuple[Tuple[str, int], ...]

    def standard_args_dict(self) -> Dict[str, Any]:
        return dict(self.standard_model_args)

    def checkpoint_map(self) -> Mapping[str, Path]:
        return MappingProxyType({key: Path(value) for key, value in self.checkpoints})

    def adapter_epoch_map(self) -> Mapping[str, int]:
        return MappingProxyType({key: int(value) for key, value in self.adapter_epochs})


SHARED = SharedSettings()

RES2NET_SPEC = ModelSpec(
    family='res2net',
    label='Res2Net',
    slug='res2net',
    embedding_dim=192,
    standard_model_class='speakerlab.models.res2net.Res2Net.Res2Net',
    standard_model_args=(
        ('feat_dim', '<fbank_dim>'),
        ('embedding_size', '<embedding_size>'),
        ('m_channels', 32),
    ),
    afsc_module='speakerlab.models.afsc_res2net',
    afsc_preferred_tokens=('afsc', 'res2'),
    checkpoints=(
        ('mfcc', '/content/SITW/Pretrained_model/res2net/mfcc_res2net_test_10epoch/models/CKPT-EPOCH-10-00/embedding_model.ckpt'),
        ('fbank', '/content/SITW/Pretrained_model/res2net/fbank_res2net_test_10epoch/models/CKPT-EPOCH-10-00/embedding_model.ckpt'),
    ),
    adapter_epochs=(('mfcc', 8), ('fbank', 4), ('afsc', 5)),
)

XVECTOR_SPEC = ModelSpec(
    family='xvector',
    label='X-Vector',
    slug='xvector',
    embedding_dim=192,
    standard_model_class='speakerlab.models.xvector.TDNN.Xvector',
    standard_model_args=(
        ('feat_dim', '<fbank_dim>'),
        ('embed_dim', '<embedding_size>'),
    ),
    afsc_module='speakerlab.models.afsc_tdnn',
    afsc_preferred_tokens=('afsc', 'tdnn'),
    checkpoints=(
        ('mfcc', '/content/SITW/Pretrained_model/TDNN/mfcc_tdnn_test_10epoch/models/CKPT-EPOCH-10-00/embedding_model.ckpt'),
        ('fbank', '/content/SITW/Pretrained_model/TDNN/fbank_tdnn_test_10epoch/models/CKPT-EPOCH-10-00/embedding_model.ckpt'),
    ),
    adapter_epochs=(('mfcc', 7), ('fbank', 9), ('afsc', 10)),
)

MODEL_SPECS = MappingProxyType({
    RES2NET_SPEC.slug: RES2NET_SPEC,
    XVECTOR_SPEC.slug: XVECTOR_SPEC,
})

for spec in MODEL_SPECS.values():
    for feature_name, checkpoint in spec.checkpoint_map().items():
        if not checkpoint.is_file():
            raise FileNotFoundError(f'{spec.label}/{feature_name}: {checkpoint}')

SETTINGS_AUDIT = {
    'seed': SHARED.seed,
    'test_audio_mode': 'fixed_30s_end_aligned_chunk_mean',
    'chunk_seconds': SHARED.chunk_seconds,
    'chunk_hop_seconds': SHARED.chunk_hop_seconds,
    'chunk_min_tail_seconds': SHARED.chunk_min_tail_seconds,
    'chunk_aggregation': 'raw_embedding_arithmetic_mean_then_l2_normalize',
    'afsc_filter_tuning': False,
    'checkpoint_loading': 'all existing shape-compatible model entries; no key-name exclusion',
    'models': {
        spec.slug: {
            'embedding_dim': spec.embedding_dim,
            'adapter_epochs': dict(spec.adapter_epochs),
            'checkpoints': dict(spec.checkpoints),
        }
        for spec in MODEL_SPECS.values()
    },
}
(OUTPUT_ROOT / 'final_test_settings.json').write_text(
    json.dumps(SETTINGS_AUDIT, indent=2), encoding='utf-8'
)
print(json.dumps(SETTINGS_AUDIT, indent=2))

# Original cell 7
# ============================================================
# 3. Audio, feature, checkpoint, and scoring utilities
# ============================================================

class KaldiMFCC:
    def __init__(self, num_ceps=80, num_mel_bins=80, sample_rate=16000, mean_nor=True):
        self.num_ceps = int(num_ceps)
        self.num_mel_bins = int(num_mel_bins)
        self.sample_rate = int(sample_rate)
        self.mean_nor = bool(mean_nor)
        if self.num_ceps > self.num_mel_bins:
            raise ValueError('num_ceps must not exceed num_mel_bins')

    def __call__(self, wav, dither=0.0):
        if not torch.is_tensor(wav):
            wav = torch.as_tensor(wav)
        wav = wav.float()
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        if wav.ndim != 2:
            raise RuntimeError(f'Unexpected waveform shape: {tuple(wav.shape)}')
        if wav.shape[0] > 1:
            wav = wav[:1]
        feature = torchaudio.compliance.kaldi.mfcc(
            wav,
            sample_frequency=float(self.sample_rate),
            frame_length=25.0,
            frame_shift=10.0,
            num_mel_bins=self.num_mel_bins,
            num_ceps=self.num_ceps,
            low_freq=20.0,
            high_freq=0.0,
            dither=float(dither),
            preemphasis_coefficient=0.97,
            window_type='povey',
            snip_edges=True,
            round_to_power_of_two=True,
            use_energy=False,
            raw_energy=True,
            cepstral_lifter=22.0,
            subtract_mean=False,
            htk_compat=False,
        )
        if self.mean_nor:
            feature = feature - feature.mean(dim=0, keepdim=True)
        return feature.contiguous()


def safe_torch_load(path, map_location='cpu'):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def extract_tensor_state_dict(checkpoint: Any) -> Mapping[str, torch.Tensor]:
    current = checkpoint
    visited = set()
    while isinstance(current, dict) and id(current) not in visited:
        visited.add(id(current))
        nested = None
        for key in ('state_dict', 'model', 'embedding_model'):
            value = current.get(key)
            if isinstance(value, dict):
                nested = value
                break
        if nested is not None:
            current = nested
            continue
        tensor_entries = {str(k): v for k, v in current.items() if torch.is_tensor(v)}
        if tensor_entries:
            return tensor_entries
        dict_values = [v for v in current.values() if isinstance(v, dict)]
        if len(dict_values) == 1:
            current = dict_values[0]
            continue
        break
    raise TypeError('Could not locate a tensor state_dict in checkpoint.')


def checkpoint_key_candidates(key: str) -> Tuple[str, ...]:
    prefixes = ('module.', 'embedding_model.', 'model.0.', 'model.', '0.')
    ordered = [str(key)]
    queue = [str(key)]
    while queue:
        current = queue.pop(0)
        for prefix in prefixes:
            if current.startswith(prefix):
                stripped = current[len(prefix):]
                if stripped not in ordered:
                    ordered.append(stripped)
                    queue.append(stripped)
    return tuple(ordered)


def load_checkpoint_shape_matched(model: nn.Module, checkpoint_path: Path, label: str):
    checkpoint = safe_torch_load(checkpoint_path, map_location='cpu')
    source_state = extract_tensor_state_dict(checkpoint)
    model_state = model.state_dict()
    loadable = {}
    source_for_model_key = {}
    unmatched_source = []

    for source_key, tensor in source_state.items():
        matched_key = None
        candidates = checkpoint_key_candidates(source_key)
        for candidate in candidates:
            if candidate in model_state and tuple(model_state[candidate].shape) == tuple(tensor.shape):
                matched_key = candidate
                break
        if matched_key is None:
            suffix_matches = [
                model_key
                for model_key, model_tensor in model_state.items()
                if tuple(model_tensor.shape) == tuple(tensor.shape)
                and any(candidate.endswith('.' + model_key) for candidate in candidates)
            ]
            if len(suffix_matches) == 1:
                matched_key = suffix_matches[0]
        if matched_key is None:
            unmatched_source.append(source_key)
            continue
        if matched_key in loadable:
            raise RuntimeError(
                f'Checkpoint collision: {source_for_model_key[matched_key]} and '
                f'{source_key} both map to {matched_key}'
            )
        loadable[matched_key] = tensor
        source_for_model_key[matched_key] = source_key

    incompatible = model.load_state_dict(loadable, strict=False)
    loaded_numel = sum(int(model_state[key].numel()) for key in loadable)
    model_numel = sum(int(value.numel()) for value in model_state.values())
    audit = {
        'checkpoint': str(checkpoint_path),
        'source_entries': len(source_state),
        'model_entries': len(model_state),
        'loaded_entries': len(loadable),
        'loaded_numel_fraction': float(loaded_numel / max(1, model_numel)),
        'missing_model_entries': list(incompatible.missing_keys),
        'unexpected_entries': list(incompatible.unexpected_keys),
        'unmatched_source_entries': unmatched_source,
    }
    print(f'[{label}] checkpoint:', checkpoint_path)
    print(f'[{label}] loaded entries:', len(loadable), '/', len(model_state))
    print(f'[{label}] loaded numel fraction:', f"{audit['loaded_numel_fraction']:.4f}")
    if incompatible.missing_keys or audit['loaded_numel_fraction'] < 0.999999:
        raise RuntimeError(
            f'{label}: checkpoint does not fully initialize the embedding model. '
            f'Missing={list(incompatible.missing_keys)}, '
            f'fraction={audit["loaded_numel_fraction"]:.6f}'
        )
    return audit


def _mono_numpy_view(array, path):
    array = np.asarray(array)
    if array.ndim == 1:
        mono = array
    elif array.ndim == 2:
        mono = array[:, 0] if array.shape[0] > array.shape[1] and array.shape[1] <= 8 else array[0]
    else:
        raise RuntimeError(f'Unsupported waveform shape {array.shape}: {path}')
    if mono.size == 0:
        raise RuntimeError(f'Empty waveform: {path}')
    return np.ascontiguousarray(mono)


def original_input_float_np(array):
    array = np.asarray(array)
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        scale = float(max(abs(int(info.min)), abs(int(info.max))))
        return array.astype(np.float32) / max(scale, 1.0)
    if np.issubdtype(array.dtype, np.floating):
        return array.astype(np.float32, copy=False)
    raise RuntimeError(f'Unsupported waveform dtype: {array.dtype}')


def load_dev_waveform_for_storage(path, storage_dtype):
    raw = np.load(path, allow_pickle=False)
    mono = _mono_numpy_view(raw, path)
    storage_dtype = np.dtype(storage_dtype)
    if np.issubdtype(storage_dtype, np.floating):
        result = original_input_float_np(mono).astype(storage_dtype, copy=False)
    else:
        if mono.dtype != storage_dtype:
            raise RuntimeError(f'Dev dtype mismatch: expected {storage_dtype}, got {mono.dtype}: {path}')
        result = mono
    return np.ascontiguousarray(result)


def load_eval_flac_int16(path, sample_rate=SAMPLE_RATE):
    waveform, source_rate = torchaudio.load(str(path))
    waveform = waveform[:1]
    if int(source_rate) != int(sample_rate):
        waveform = torchaudio.functional.resample(waveform, int(source_rate), int(sample_rate))
    mono = waveform.squeeze(0).cpu().numpy()
    result = np.clip(mono * 32767.0, -32768, 32767).astype(np.int16)
    return np.ascontiguousarray(result)


def audio_num_mono_samples(path):
    path = Path(path)
    if path.suffix.lower() == '.npy':
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        if array.ndim == 1:
            return int(array.shape[0])
        if array.ndim == 2:
            return int(array.shape[0] if array.shape[0] > array.shape[1] and array.shape[1] <= 8 else array.shape[1])
        raise RuntimeError(f'Unsupported NPY shape {array.shape}: {path}')
    info = soundfile.info(str(path))
    if info.frames <= 0 or info.samplerate <= 0:
        raise RuntimeError(f'Invalid audio metadata: {path}')
    if int(info.samplerate) == SAMPLE_RATE:
        return int(info.frames)
    return int(round(info.frames * SAMPLE_RATE / info.samplerate))


def fixed_chunk_layout(total, chunk_samples, hop_samples, min_tail_samples):
    total = int(total)
    if total <= 0:
        raise RuntimeError('Empty waveform')
    if total < chunk_samples:
        return [(0, True)]
    starts = list(range(0, total - chunk_samples + 1, max(1, hop_samples)))
    last_start = total - chunk_samples
    uncovered_tail = total - (starts[-1] + chunk_samples)
    if starts[-1] != last_start and uncovered_tail >= min_tail_samples:
        starts.append(last_start)
    return [(int(start), False) for start in starts]


def unique_path_table(csv_path):
    table = pd.read_csv(csv_path)
    if not {'spk', 'path'} <= set(table.columns):
        raise RuntimeError(f'Missing spk/path columns in {csv_path}')
    conflicts = table.groupby('path')['spk'].nunique()
    conflicts = conflicts[conflicts > 1]
    if len(conflicts):
        raise RuntimeError(f'A path has multiple speakers: {conflicts.head().to_dict()}')
    return table.groupby('path', sort=False).agg({'spk': 'first'}).reset_index()


def read_eval_scp(path):
    rows = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            utt_id, audio_path = line.split(maxsplit=1)
            rows.append((utt_id, audio_path))
    return rows


def l2_normalize_np(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit_zscore(x, eps=1e-5):
    x = np.asarray(x, dtype=np.float32)
    return x.mean(axis=0, keepdims=True), np.maximum(x.std(axis=0, keepdims=True), eps)


def apply_zscore(x, mu, sd):
    return (np.asarray(x, dtype=np.float32) - mu) / sd


def score_trials_from_embeddings(embeddings, utt_ids, trial_df=TRIAL_DF):
    z = l2_normalize_np(embeddings)
    utt_to_index = {str(u): i for i, u in enumerate(utt_ids)}
    missing = sorted((set(trial_df['enroll_utt']) | set(trial_df['test_utt'])) - set(utt_to_index))
    if missing:
        raise RuntimeError(f'Missing trial utterances: {missing[:10]}')
    enroll_idx = np.fromiter((utt_to_index[u] for u in trial_df['enroll_utt']), dtype=np.int64)
    test_idx = np.fromiter((utt_to_index[u] for u in trial_df['test_utt']), dtype=np.int64)
    scores = np.sum(z[enroll_idx] * z[test_idx], axis=1).astype(np.float32)
    labels = (trial_df['label'].to_numpy() == 'target').astype(np.int32)
    return scores, labels


def eer_from_scores(scores, labels):
    fpr, tpr, thresholds = roc_curve(np.asarray(labels), np.asarray(scores), pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {
        'eer_percent': float(50.0 * (fpr[idx] + fnr[idx])),
        'threshold': float(thresholds[idx]),
        'target_trials': int(np.asarray(labels).sum()),
        'nontarget_trials': int((np.asarray(labels) == 0).sum()),
    }


def min_dcf_from_scores(scores, labels, p_target=0.01, c_miss=1.0, c_fa=1.0):
    fpr, tpr, _ = roc_curve(np.asarray(labels), np.asarray(scores), pos_label=1)
    fnr = 1.0 - tpr
    dcf = c_miss * p_target * fnr + c_fa * (1.0 - p_target) * fpr
    normalizer = min(c_miss * p_target, c_fa * (1.0 - p_target))
    return float(np.min(dcf) / max(normalizer, 1e-12))


def metrics_from_scores(scores, labels):
    result = eer_from_scores(scores, labels)
    result['minDCF_p0.01'] = min_dcf_from_scores(scores, labels)
    return result

# Original cell 9
# ============================================================
# 4. Shared fixed-30-s NumPy audio store
# ============================================================


def available_ram_bytes():
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        with open('/proc/meminfo', 'r', encoding='utf-8') as file:
            for line in file:
                if line.startswith('MemAvailable:'):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 0


def ensure_ram_capacity(required_bytes, label, reserve_fraction=0.05):
    available = available_ram_bytes()
    if available:
        print(
            f'{label}: requires {required_bytes / (1024 ** 3):.2f} GiB; '
            f'available {available / (1024 ** 3):.2f} GiB'
        )
        if required_bytes > available * (1.0 - reserve_fraction):
            raise MemoryError(f'Insufficient host RAM for {label}')


def choose_dev_storage_dtype(dev_table):
    dtypes = []
    for path in tqdm(dev_table['path'], desc='Auditing Dev NPY dtypes'):
        dtypes.append(np.dtype(np.load(path, mmap_mode='r', allow_pickle=False).dtype))
    unique = sorted(set(dtypes), key=str)
    print('Dev source dtypes:', [str(dtype) for dtype in unique])
    if len(unique) == 1 and np.issubdtype(unique[0], np.integer):
        return unique[0], 'preserve_integer'
    if all(np.issubdtype(dtype, np.floating) for dtype in unique):
        return np.dtype(np.float32), 'float32'
    return np.dtype(np.float32), 'normalized_float32'


def build_shared_numpy_audio():
    dev_table = unique_path_table(TRAIN_CSV)
    eval_entries = read_eval_scp(EVAL_SCP)

    chunk = int(round(SHARED.chunk_seconds * SAMPLE_RATE))
    hop = int(round(SHARED.chunk_hop_seconds * SAMPLE_RATE))
    min_tail = int(round(SHARED.chunk_min_tail_seconds * SAMPLE_RATE))

    dev_storage_dtype, dev_storage_mode = choose_dev_storage_dtype(dev_table)
    eval_storage_dtype = np.dtype(SHARED.eval_storage_dtype)

    dev_layouts = []
    dev_total_chunks = 0
    for row in tqdm(dev_table.itertuples(index=False), total=len(dev_table), desc='Indexing Dev chunks'):
        layout = fixed_chunk_layout(audio_num_mono_samples(row.path), chunk, hop, min_tail)
        dev_layouts.append(layout)
        dev_total_chunks += len(layout)

    eval_layouts = []
    eval_total_chunks = 0
    for _, path in tqdm(eval_entries, desc='Indexing Eval chunks'):
        layout = fixed_chunk_layout(audio_num_mono_samples(path), chunk, hop, min_tail)
        eval_layouts.append(layout)
        eval_total_chunks += len(layout)

    required = (
        dev_total_chunks * chunk * dev_storage_dtype.itemsize
        + eval_total_chunks * chunk * eval_storage_dtype.itemsize
    )
    ensure_ram_capacity(required, 'shared fixed-30-s NumPy audio arrays')

    dev_x = np.empty((dev_total_chunks, chunk), dtype=dev_storage_dtype)
    eval_x = np.empty((eval_total_chunks, chunk), dtype=eval_storage_dtype)
    dev_indices = np.empty(dev_total_chunks, dtype=np.int64)
    eval_indices = np.empty(eval_total_chunks, dtype=np.int64)

    dev_cursor = 0
    for utt_index, row in enumerate(tqdm(
        dev_table.itertuples(index=False), total=len(dev_table), desc='Reading each Dev NPY once'
    )):
        waveform = load_dev_waveform_for_storage(row.path, dev_storage_dtype)
        for start, pad_short in dev_layouts[utt_index]:
            available = min(chunk, max(0, len(waveform) - start))
            if available:
                dev_x[dev_cursor, :available] = waveform[start:start + available]
            if available < chunk:
                dev_x[dev_cursor, available:] = 0
            if not pad_short and available != chunk:
                raise RuntimeError(f'Bad Dev chunk length for {row.path}: {available}')
            dev_indices[dev_cursor] = utt_index
            dev_cursor += 1

    eval_cursor = 0
    for utt_index, (utt_id, path) in enumerate(tqdm(eval_entries, desc='Reading each Eval FLAC once')):
        waveform = load_eval_flac_int16(path)
        for start, pad_short in eval_layouts[utt_index]:
            available = min(chunk, max(0, len(waveform) - start))
            if available:
                eval_x[eval_cursor, :available] = waveform[start:start + available]
            if available < chunk:
                eval_x[eval_cursor, available:] = 0
            if not pad_short and available != chunk:
                raise RuntimeError(f'Bad Eval chunk length for {path}: {available}')
            eval_indices[eval_cursor] = utt_index
            eval_cursor += 1

    if dev_cursor != dev_total_chunks or eval_cursor != eval_total_chunks:
        raise RuntimeError('Shared NumPy fill mismatch')

    bundle = {
        'dev': {
            'x': dev_x,
            'utterance_indices': dev_indices,
            'num_utterances': len(dev_table),
            'utterance_paths': dev_table['path'].astype(str).to_numpy(),
            'utterance_speaker_labels': dev_table['spk'].astype(str).to_numpy(),
            'storage_dtype': str(dev_storage_dtype),
            'storage_mode': dev_storage_mode,
        },
        'eval': {
            'x': eval_x,
            'utterance_indices': eval_indices,
            'num_utterances': len(eval_entries),
            'utt_ids': np.asarray([utt_id for utt_id, _ in eval_entries]),
            'paths': np.asarray([path for _, path in eval_entries]),
            'storage_dtype': str(eval_storage_dtype),
        },
    }
    print('Shared Dev chunks :', dev_x.shape, dev_x.dtype)
    print('Shared Eval chunks:', eval_x.shape, eval_x.dtype)
    print('AFSC crop arrays  : not created (filter tuning disabled)')
    return bundle


RAM_AUDIO_NP = build_shared_numpy_audio()

# Original cell 11
# ============================================================
# 5. Batched feature extraction and adapter utilities
# ============================================================

_FEATURE_MODE_BY_CLASS = {}
FEATURE_EXECUTOR = ThreadPoolExecutor(max_workers=SHARED.feature_thread_workers)


def normalize_feature_shape(feature):
    if isinstance(feature, (tuple, list)):
        feature = feature[0]
    if not torch.is_tensor(feature):
        feature = torch.as_tensor(feature)
    feature = feature.float().cpu()
    if feature.ndim == 3 and feature.shape[0] == 1:
        feature = feature.squeeze(0)
    if feature.ndim != 2:
        raise RuntimeError(f'Unexpected feature shape: {tuple(feature.shape)}')
    return feature.contiguous()


def normalize_batched_feature_shape(feature, batch_size):
    if isinstance(feature, (tuple, list)):
        feature = feature[0]
    if not torch.is_tensor(feature):
        feature = torch.as_tensor(feature)
    feature = feature.float().cpu()
    if feature.ndim == 4 and feature.shape[1] == 1:
        feature = feature.squeeze(1)
    if feature.ndim != 3 or feature.shape[0] != int(batch_size):
        raise RuntimeError(f'Not a batched feature tensor: {tuple(feature.shape)}')
    return feature.contiguous()


def numpy_audio_batch_to_float_tensor(batch_np):
    batch_np = np.asarray(batch_np)
    if not batch_np.flags.c_contiguous:
        batch_np = np.ascontiguousarray(batch_np)
    tensor = torch.from_numpy(batch_np)
    if tensor.dtype.is_floating_point:
        return tensor.to(dtype=torch.float32)
    if batch_np.dtype.kind in 'iu':
        info = np.iinfo(batch_np.dtype)
        scale = float(max(abs(int(info.min)), abs(int(info.max))))
        return tensor.to(dtype=torch.float32).div_(max(scale, 1.0))
    raise RuntimeError(f'Unsupported waveform dtype: {batch_np.dtype}')


def _extract_one_feature(args):
    waveform, feature_extractor = args
    return normalize_feature_shape(feature_extractor(waveform.unsqueeze(0)))


def extract_feature_batch(waveforms_float, feature_extractor):
    waveforms_float = waveforms_float.cpu()
    class_key = (feature_extractor.__class__.__module__, feature_extractor.__class__.__qualname__)
    mode = _FEATURE_MODE_BY_CLASS.get(class_key)
    if mode is None:
        mode = 'threaded'
        if not isinstance(feature_extractor, KaldiMFCC) and len(waveforms_float) >= 2:
            probe = waveforms_float[:2]
            try:
                native = normalize_batched_feature_shape(feature_extractor(probe), len(probe))
                singles = torch.stack([
                    normalize_feature_shape(feature_extractor(w.unsqueeze(0))) for w in probe
                ])
                if native.shape == singles.shape and torch.allclose(native, singles, rtol=1e-4, atol=1e-4):
                    mode = 'native'
            except Exception as exc:
                print('Native batch probe failed; using threaded singles:', repr(exc))
        _FEATURE_MODE_BY_CLASS[class_key] = mode
        print('Feature mode:', class_key, '->', mode)

    if mode == 'native':
        return normalize_batched_feature_shape(feature_extractor(waveforms_float), len(waveforms_float))
    results = list(FEATURE_EXECUTOR.map(
        _extract_one_feature,
        [(waveform, feature_extractor) for waveform in waveforms_float],
    ))
    frame_counts = {int(feature.shape[0]) for feature in results}
    feature_dims = {int(feature.shape[1]) for feature in results}
    if len(frame_counts) != 1 or len(feature_dims) != 1:
        raise RuntimeError(f'Nonuniform features: frames={frame_counts}, dims={feature_dims}')
    return torch.stack(results, dim=0).contiguous()


@torch.no_grad()
def model_forward_with_oom_fallback(model, features, embedding_dim, initial_microbatch):
    outputs = []
    start = 0
    microbatch = min(int(initial_microbatch), len(features))
    while start < len(features):
        end = min(start + microbatch, len(features))
        try:
            gpu_batch = features[start:end].to(DEVICE, dtype=torch.float32)
            output = model(gpu_batch)
            if isinstance(output, (tuple, list)):
                output = output[0]
            output = output.reshape(output.shape[0], -1)
            if output.shape[1] != int(embedding_dim):
                raise RuntimeError(f'Unexpected embedding shape: {tuple(output.shape)}')
            outputs.append(output.detach().float().cpu())
            del gpu_batch, output
            start = end
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if microbatch <= 1:
                raise
            microbatch = max(1, microbatch // 2)
            print('CUDA OOM: reducing encoder micro-batch to', microbatch)
    return torch.cat(outputs, dim=0), microbatch


@torch.no_grad()
def embeddings_from_shared_numpy(split, model, feature_extractor, embedding_dim, description):
    payload = RAM_AUDIO_NP[split]
    audio_np = payload['x']
    utterance_indices = np.asarray(payload['utterance_indices'], dtype=np.int64)
    num_utterances = int(payload['num_utterances'])
    sums = torch.zeros((num_utterances, embedding_dim), dtype=torch.float64)
    counts = torch.zeros(num_utterances, dtype=torch.int64)
    actual_microbatch = SHARED.encoder_microbatch
    model.eval()

    for start in tqdm(range(0, len(audio_np), SHARED.feature_batch_size), desc=description):
        end = min(start + SHARED.feature_batch_size, len(audio_np))
        waveforms = numpy_audio_batch_to_float_tensor(audio_np[start:end])
        features = extract_feature_batch(waveforms, feature_extractor)
        batch_embeddings, actual_microbatch = model_forward_with_oom_fallback(
            model, features, embedding_dim, actual_microbatch
        )
        idx = torch.from_numpy(utterance_indices[start:end])
        sums.index_add_(0, idx, batch_embeddings.double())
        counts.index_add_(0, idx, torch.ones_like(idx, dtype=torch.int64))
        del waveforms, features, batch_embeddings, idx

    if (counts == 0).any():
        raise RuntimeError('At least one utterance has no chunks.')
    raw_mean = (sums / counts[:, None]).float().numpy()
    return l2_normalize_np(raw_mean)


class EmbeddingDataset(Dataset):
    def __init__(self, embeddings, labels):
        self.x = torch.as_tensor(embeddings, dtype=torch.float32)
        unique = sorted(set(map(str, labels)))
        self.label_to_id = {speaker: i for i, speaker in enumerate(unique)}
        self.y = torch.tensor([self.label_to_id[str(s)] for s in labels], dtype=torch.long)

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
            raise ValueError(f'Need P={self.p} speakers, found {len(self.by_label)}')

    def __len__(self):
        return self.batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.iteration)
        self.iteration += 1
        labels = np.asarray(list(self.by_label.keys()), dtype=object)
        for _ in range(self.batches):
            selected = rng.choice(labels, self.p, replace=False)
            batch = []
            for label in selected:
                indices = self.by_label[label]
                batch.extend(rng.choice(indices, self.k, replace=(len(indices) < self.k)).tolist())
            rng.shuffle(batch)
            yield batch


class WideResidualAdapter(nn.Module):
    def __init__(self, dim, hidden_dim=384, dropout=0.40, alpha_init=0.1):
        super().__init__()
        self.fc1 = nn.Linear(int(dim), int(hidden_dim))
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(int(hidden_dim), int(dim))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

    def forward(self, x):
        residual = self.fc2(self.dropout(self.activation(self.fc1(x))))
        return x + self.alpha * residual


def supcon_loss(z, labels, temperature):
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


def train_adapter_epoch(adapter, loader, optimizer):
    adapter.train()
    totals = {'loss': 0.0, 'supcon': 0.0, 'identity': 0.0, 'count': 0}
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        output = adapter(x)
        loss_supcon = supcon_loss(output, y, SHARED.supcon_temperature)
        loss_identity = F.mse_loss(output, x)
        loss = loss_supcon + SHARED.identity_lambda * loss_identity
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), SHARED.grad_clip)
        optimizer.step()
        n = len(x)
        totals['count'] += n
        totals['loss'] += float(loss.item()) * n
        totals['supcon'] += float(loss_supcon.item()) * n
        totals['identity'] += float(loss_identity.item()) * n
    return {key: (value / totals['count'] if key != 'count' else value) for key, value in totals.items()}


@torch.no_grad()
def apply_adapter_batched(adapter, embeddings, batch_size=8192):
    x = torch.as_tensor(embeddings, dtype=torch.float32)
    outputs = []
    for start in range(0, len(x), int(batch_size)):
        y = adapter(x[start:start + int(batch_size)].to(DEVICE))
        outputs.append(F.normalize(y, p=2, dim=1).cpu())
    return torch.cat(outputs).numpy().astype(np.float32)

# Original cell 13
# ============================================================
# 6. Model-specific final test experiment
# ============================================================

@dataclass(frozen=True)
class ExperimentPaths:
    root: Path
    runtime_configs: Path
    checkpoints: Path
    cache: Path
    models: Path
    results: Path


class FinalTestExperiment:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        root = OUTPUT_ROOT / spec.slug
        self.paths = ExperimentPaths(
            root=root,
            runtime_configs=root / 'runtime_configs',
            checkpoints=root / 'base_checkpoints',
            cache=root / 'cache',
            models=root / 'models',
            results=root / 'results',
        )
        for directory in self.paths.__dict__.values():
            Path(directory).mkdir(parents=True, exist_ok=True)
        self.fbank_config = self.paths.runtime_configs / f'{spec.slug}_fbank.yaml'
        self.afsc_config = self.paths.runtime_configs / f'{spec.slug}_afsc.yaml'
        self._write_runtime_configs()
        self.drive_checkpoints = self._copy_checkpoints()

    @staticmethod
    def _yaml_scalar(value):
        if isinstance(value, str) and value.startswith('<') and value.endswith('>'):
            return value
        if isinstance(value, bool):
            return 'True' if value else 'False'
        if isinstance(value, str):
            return json.dumps(value)
        if isinstance(value, (list, tuple)):
            return json.dumps(list(value))
        return str(value)

    def _yaml_args_lines(self, arguments):
        return '\n'.join(f'    {name}: {self._yaml_scalar(value)}' for name, value in arguments.items())

    def _resolve_afsc_class_and_arguments(self):
        module = importlib.import_module(self.spec.afsc_module)
        candidates = []
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if obj.__module__ != module.__name__ or not issubclass(obj, nn.Module):
                continue
            if 'afsc' in name.lower():
                score = sum(token.lower() in name.lower() for token in self.spec.afsc_preferred_tokens)
                candidates.append((score, name, obj))
        if not candidates:
            raise RuntimeError(f'No AFSC nn.Module class found in {self.spec.afsc_module}')
        candidates.sort(key=lambda item: (-item[0], item[1]))
        top_score = candidates[0][0]
        top = [item for item in candidates if item[0] == top_score]
        if len(top) != 1:
            raise RuntimeError(f'Ambiguous AFSC classes: {[(x[0], x[1]) for x in candidates]}')
        cls = top[0][2]

        signature = inspect.signature(cls.__init__)
        parameter_names = {name.lower(): name for name in signature.parameters if name != 'self'}
        has_spectrum_dim = any(
            key in parameter_names for key in ('spec_dim', 'spectrum_dim', 'fft_dim', 'fft_bins', 'num_fft_bins')
        )
        values = {
            'spec_dim': 257, 'spectrum_dim': 257, 'fft_dim': 257,
            'fft_bins': 257, 'num_fft_bins': 257,
            'n_mels': '<fbank_dim>', 'num_mels': '<fbank_dim>',
            'fbank_dim': '<fbank_dim>', 'filter_dim': '<fbank_dim>',
            'num_filters': '<fbank_dim>', 'feat_dim': '<fbank_dim>',
            'feature_dim': '<fbank_dim>', 'input_size': '<fbank_dim>',
            'embedding_size': '<embedding_size>', 'embed_dim': '<embedding_size>',
            'embedding_dim': '<embedding_size>', 'emb_dim': '<embedding_size>',
            'lin_neurons': '<embedding_size>', 'nout': '<embedding_size>',
            'out_dim': '<embedding_size>', 'output_dim': '<embedding_size>',
            'mean_nor': True, 'mean_norm': True, 'mean_normalization': True,
            'm_channels': 32, 'base_channels': 32,
        }
        if 'input_dim' in parameter_names:
            values['input_dim'] = '<fbank_dim>' if has_spectrum_dim else 257
        if 'in_dim' in parameter_names:
            values['in_dim'] = '<fbank_dim>' if has_spectrum_dim else 257

        arguments = {}
        unknown_required = []
        for name, parameter in signature.parameters.items():
            if name == 'self' or parameter.kind in (
                inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD
            ):
                continue
            lower = name.lower()
            if lower in values:
                arguments[name] = values[lower]
            elif parameter.default is inspect.Parameter.empty:
                unknown_required.append(name)
        if unknown_required:
            raise RuntimeError(f'Unknown AFSC arguments: {unknown_required}')
        return f'{cls.__module__}.{cls.__name__}', arguments

    def _write_runtime_configs(self):
        standard_embedding = (
            'embedding_model:\n'
            f'  obj: {self.spec.standard_model_class}\n'
            '  args:\n'
            f'{self._yaml_args_lines(self.spec.standard_args_dict())}\n'
        )
        header = f'''# Auto-generated production-test config for {self.spec.label}

data:
noise:
reverb:
exp_dir:

num_epoch: 1
save_epoch_freq: 1
log_batch_freq: 200
wav_len: 3.0
sample_rate: {SAMPLE_RATE}
aug_prob: 0
speed_pertub: False
lr: !!float 0.001
min_lr: !!float 0.001
batch_size: 64
num_workers: 0
fbank_dim: 80
embedding_size: {self.spec.embedding_dim}
num_classes: {TRAIN_DF['spk'].nunique()}
'''
        reader = '''wav_reader:
  obj: speakerlab.process.processor.WavReader
  args:
    duration: <wav_len>
    sample_rate: <sample_rate>
    speed_pertub: <speed_pertub>

label_encoder:
  obj: speakerlab.process.processor.SpkLabelEncoder
  args:
    data_file: <data>
'''
        fbank_feature = '''feature_extractor:
  obj: speakerlab.process.processor.FBank
  args:
    n_mels: <fbank_dim>
    sample_rate: <sample_rate>
    mean_nor: True
'''
        afsc_feature = '''feature_extractor:
  obj: speakerlab.process.processor.SpecExtractor
  args:
    sample_rate: <sample_rate>
    mean_nor: False
'''
        common_tail = '''augmentations:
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

classifier:
  obj: speakerlab.models.campplus.classifier.CosineClassifier
  args:
    input_dim: <embedding_size>
    out_neurons: <num_classes>
'''
        self.fbank_config.write_text(
            header + '\n' + reader + '\n' + fbank_feature + '\n' + common_tail + '\n' + standard_embedding,
            encoding='utf-8',
        )
        print(f'[{self.spec.label}] wrote:', self.fbank_config)

    def _copy_checkpoints(self):
        copied = {}
        for feature_name, source in self.spec.checkpoint_map().items():
            destination = self.paths.checkpoints / f'{feature_name}_embedding_model.ckpt'
            if not destination.exists():
                shutil.copy2(source, destination)
            copied[feature_name] = destination
        return MappingProxyType(copied)

    def _build_frontend(self, feature_name):
        feature_name = str(feature_name).lower()
        config_path = self.afsc_config if feature_name == 'afsc' else self.fbank_config
        exp_dir = self.paths.models / feature_name / 'frontend_build'
        exp_dir.mkdir(parents=True, exist_ok=True)
        config = build_config(
            str(config_path),
            ['--data', str(TRAIN_CSV), '--exp_dir', str(exp_dir)],
            True,
        )
        model = build('embedding_model', config)
        if feature_name == 'mfcc':
            feature_extractor = KaldiMFCC(80, 80, SAMPLE_RATE, True)
        else:
            feature_extractor = build('feature_extractor', config)
        audit = load_checkpoint_shape_matched(
            model, self.spec.checkpoint_map()[feature_name], f'{self.spec.label}/{feature_name}'
        )
        model = model.to(DEVICE).eval()
        for parameter in model.parameters():
            parameter.requires_grad = False
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise RuntimeError('Encoder freezing failed.')
        raw_gap_names = [name for name, _ in model.named_parameters() if 'raw_gaps' in name]
        if feature_name == 'afsc':
            print(f'[{self.spec.label}/AFSC] frozen raw_gaps:', raw_gap_names)
        return model, feature_extractor, audit

    def _extract_embeddings(self, feature_name, split, model, feature_extractor):
        cache_path = self.paths.cache / f'{feature_name}_{split}_fixed_30s_chunk_mean.npz'
        if cache_path.exists() and not SHARED.force_reextract:
            with np.load(cache_path, allow_pickle=True) as payload:
                embeddings = payload['embeddings'].copy()
                labels_or_ids = payload['labels_or_ids'].astype(str)
            print(f'[{self.spec.label}/{feature_name}] loaded cache:', cache_path)
            return embeddings, labels_or_ids

        embeddings = embeddings_from_shared_numpy(
            split,
            model,
            feature_extractor,
            self.spec.embedding_dim,
            f'{self.spec.label}/{feature_name} {split} fixed-30-s embeddings',
        )
        labels_or_ids = (
            RAM_AUDIO_NP['dev']['utterance_speaker_labels'].astype(str)
            if split == 'dev'
            else RAM_AUDIO_NP['eval']['utt_ids'].astype(str)
        )
        np.savez_compressed(
            cache_path,
            embeddings=embeddings,
            labels_or_ids=labels_or_ids,
            audio_mode=np.asarray('fixed_30s_end_aligned_chunk_mean'),
        )
        print(f'[{self.spec.label}/{feature_name}] saved cache:', cache_path)
        return embeddings, labels_or_ids

    def _train_adapter(self, feature_name, train_embeddings, train_labels):
        epochs = self.spec.adapter_epoch_map()[feature_name]
        system_dir = self.paths.models / feature_name / f'adapter_{epochs}_epochs_seed_{SHARED.seed}'
        system_dir.mkdir(parents=True, exist_ok=True)
        bundle_path = system_dir / 'final_bundle.pt'
        if bundle_path.exists() and not SHARED.force_retrain_adapter:
            bundle = safe_torch_load(bundle_path, map_location='cpu')
            if int(bundle['embedding_dim']) != self.spec.embedding_dim or int(bundle['epochs']) != epochs:
                raise RuntimeError(f'Stale adapter bundle: {bundle_path}')
            print(f'[{self.spec.label}/{feature_name}] loaded adapter bundle:', bundle_path)
            return bundle_path

        set_seed(SHARED.seed)
        random.seed(SHARED.seed)
        np.random.seed(SHARED.seed)
        z_mu, z_sd = fit_zscore(train_embeddings)
        normalized_train = l2_normalize_np(train_embeddings)
        dataset = EmbeddingDataset(normalized_train, train_labels)
        sampler = PKBatchSampler(
            dataset.y.numpy(), SHARED.p_speakers, SHARED.k_utterances,
            SHARED.batches_per_epoch, seed=SHARED.seed,
        )
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=True)
        adapter = WideResidualAdapter(
            self.spec.embedding_dim, SHARED.adapter_hidden_dim, SHARED.adapter_dropout
        ).to(DEVICE)
        optimizer = torch.optim.AdamW(
            adapter.parameters(), lr=SHARED.adapter_lr, weight_decay=SHARED.adapter_weight_decay
        )

        history = []
        for epoch in range(1, epochs + 1):
            stats = train_adapter_epoch(adapter, loader, optimizer)
            row = {
                'model': self.spec.label,
                'feature': feature_name,
                'seed': SHARED.seed,
                'epoch': epoch,
                **stats,
                'alpha': float(adapter.alpha.detach().cpu().item()),
            }
            history.append(row)
            print(row)
            torch.save(
                {'epoch': epoch, 'adapter_state_dict': {k: v.detach().cpu() for k, v in adapter.state_dict().items()}},
                system_dir / f'adapter_epoch_{epoch:02d}.pt',
            )
            pd.DataFrame(history).to_csv(system_dir / 'training_history.csv', index=False)

        torch.save(
            {
                'model': self.spec.label,
                'model_slug': self.spec.slug,
                'feature': feature_name,
                'seed': SHARED.seed,
                'epochs': epochs,
                'embedding_dim': self.spec.embedding_dim,
                'base_checkpoint': str(self.spec.checkpoint_map()[feature_name]),
                'adapter_hidden_dim': SHARED.adapter_hidden_dim,
                'adapter_dropout': SHARED.adapter_dropout,
                'adapter_state_dict': {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                'z_mu': torch.from_numpy(z_mu),
                'z_sd': torch.from_numpy(z_sd),
                'train_utterances': int(len(train_embeddings)),
                'train_speakers': int(len(set(map(str, train_labels)))),
                'afsc_filter_tuned': False,
            },
            bundle_path,
        )
        del adapter, optimizer, dataset, loader
        gc.collect()
        torch.cuda.empty_cache()
        print(f'[{self.spec.label}/{feature_name}] saved adapter bundle:', bundle_path)
        return bundle_path

    def _evaluate(self, feature_name, bundle_path, dev_embeddings, eval_embeddings, utt_ids, checkpoint_audit):
        feature_result_dir = self.paths.results / feature_name
        feature_result_dir.mkdir(parents=True, exist_ok=True)

        baseline_scores, labels = score_trials_from_embeddings(eval_embeddings, utt_ids)
        pre_mu, pre_sd = fit_zscore(dev_embeddings)
        pre_z_embeddings = l2_normalize_np(apply_zscore(eval_embeddings, pre_mu, pre_sd))
        pre_z_scores, pre_z_labels = score_trials_from_embeddings(pre_z_embeddings, utt_ids)
        if not np.array_equal(labels, pre_z_labels):
            raise RuntimeError('Trial label mismatch before adapter.')

        bundle = safe_torch_load(bundle_path, map_location='cpu')
        adapter = WideResidualAdapter(
            int(bundle['embedding_dim']),
            int(bundle['adapter_hidden_dim']),
            float(bundle['adapter_dropout']),
        ).to(DEVICE)
        adapter.load_state_dict(bundle['adapter_state_dict'], strict=True)
        adapter.eval()
        z_mu = bundle['z_mu'].numpy().astype(np.float32)
        z_sd = bundle['z_sd'].numpy().astype(np.float32)
        z_embeddings = l2_normalize_np(apply_zscore(eval_embeddings, z_mu, z_sd))
        z_scores, z_labels = score_trials_from_embeddings(z_embeddings, utt_ids)
        adapted_embeddings = apply_adapter_batched(adapter, eval_embeddings)
        adapter_scores, adapter_labels = score_trials_from_embeddings(adapted_embeddings, utt_ids)
        if not (np.array_equal(labels, z_labels) and np.array_equal(labels, adapter_labels)):
            raise RuntimeError('Trial label mismatch after adapter.')
        fusion_scores = SHARED.fusion_alpha * adapter_scores + (1.0 - SHARED.fusion_alpha) * z_scores

        score_path = feature_result_dir / 'official_eval_scores.npz'
        np.savez_compressed(
            score_path,
            labels=labels,
            baseline_scores=baseline_scores,
            pretrained_zscore_scores=pre_z_scores,
            selected_zscore_scores=z_scores,
            adapter_scores=adapter_scores,
            fusion_scores=fusion_scores,
            utt_ids=utt_ids,
        )
        result = {
            'model': self.spec.label,
            'model_slug': self.spec.slug,
            'feature': feature_name,
            'seed': SHARED.seed,
            'adapter_epochs': self.spec.adapter_epoch_map()[feature_name],
            'embedding_dim': self.spec.embedding_dim,
            'eval_audio_mode': 'fixed_30s_end_aligned_chunk_mean',
            'afsc_filter_tuning': False,
            'encoder_frozen': True,
            'base_checkpoint': str(self.spec.checkpoint_map()[feature_name]),
            'checkpoint_audit': checkpoint_audit,
            'pretrained_baseline': metrics_from_scores(baseline_scores, labels),
            'pretrained_zscore': metrics_from_scores(pre_z_scores, labels),
            'post_adapter_zscore': metrics_from_scores(z_scores, labels),
            'post_adapter': metrics_from_scores(adapter_scores, labels),
            'post_fusion': metrics_from_scores(fusion_scores, labels),
            'adapter_zscore_score_correlation': float(np.corrcoef(adapter_scores, z_scores)[0, 1]),
            'score_path': str(score_path),
            'adapter_bundle': str(bundle_path),
        }
        (feature_result_dir / 'official_eval_metrics.json').write_text(
            json.dumps(result, indent=2), encoding='utf-8'
        )
        print(
            f'[{self.spec.label}/{feature_name}] baseline EER='
            f"{result['pretrained_baseline']['eer_percent']:.4f}% | "
            f"fusion EER={result['post_fusion']['eer_percent']:.4f}%"
        )
        del adapter, adapted_embeddings
        torch.cuda.empty_cache()
        return result

    def run_feature(self, feature_name):
        print('\n' + '=' * 110)
        print(
            f'[{self.spec.label}] {feature_name.upper()}: fixed encoder, '
            f'{self.spec.adapter_epoch_map()[feature_name]}-epoch adapter, official Eval'
        )
        if feature_name == 'afsc':
            print(f'[{self.spec.label}] AFSC filter tuning: DISABLED')
        model, feature_extractor, checkpoint_audit = self._build_frontend(feature_name)
        dev_embeddings, dev_labels = self._extract_embeddings(
            feature_name, 'dev', model, feature_extractor
        )
        bundle_path = self._train_adapter(feature_name, dev_embeddings, dev_labels)
        eval_embeddings, utt_ids = self._extract_embeddings(
            feature_name, 'eval', model, feature_extractor
        )
        result = self._evaluate(
            feature_name, bundle_path, dev_embeddings, eval_embeddings, utt_ids, checkpoint_audit
        )
        del model, feature_extractor, dev_embeddings, eval_embeddings
        gc.collect()
        torch.cuda.empty_cache()
        return result

    def run_all(self):
        results = {}
        for feature_name in ('fbank', 'mfcc'):
            results[feature_name] = self.run_feature(feature_name)
        rows = []
        for feature_name, result in results.items():
            rows.append({
                'model': self.spec.label,
                'feature': feature_name,
                'adapter_epochs': result['adapter_epochs'],
                'baseline_eer': result['pretrained_baseline']['eer_percent'],
                'zscore_eer': result['pretrained_zscore']['eer_percent'],
                'adapter_eer': result['post_adapter']['eer_percent'],
                'fusion_eer': result['post_fusion']['eer_percent'],
                'fusion_minDCF_p0.01': result['post_fusion']['minDCF_p0.01'],
                'afsc_filter_tuning': False,
            })
        summary = pd.DataFrame(rows).sort_values('fusion_eer').reset_index(drop=True)
        summary.to_csv(self.paths.results / 'official_eval_summary.csv', index=False)
        (self.paths.results / 'official_eval_summary.json').write_text(
            summary.to_json(orient='records', indent=2), encoding='utf-8'
        )
        (self.paths.root / 'completed_results.json').write_text(
            json.dumps(results, indent=2), encoding='utf-8'
        )
        display(summary)
        return results, summary

# Original cell 15
# ============================================================
# 7. Two isolated model objects
# ============================================================

RES2NET_FINAL_TEST = FinalTestExperiment(RES2NET_SPEC)
XVECTOR_FINAL_TEST = FinalTestExperiment(XVECTOR_SPEC)

print('Res2Net root:', RES2NET_FINAL_TEST.paths.root)
print('X-Vector root:', XVECTOR_FINAL_TEST.paths.root)

# Original cell 17
RES2NET_RESULTS, RES2NET_SUMMARY = RES2NET_FINAL_TEST.run_all()
RES2NET_SUMMARY

# Original cell 19
gc.collect()
torch.cuda.empty_cache()

XVECTOR_RESULTS, XVECTOR_SUMMARY = XVECTOR_FINAL_TEST.run_all()
XVECTOR_SUMMARY

# Original cell 21
# ============================================================
# 10. Combined result table
# ============================================================

COMBINED_SUMMARY = pd.concat(
    [RES2NET_SUMMARY, XVECTOR_SUMMARY],
    ignore_index=True,
).sort_values('fusion_eer').reset_index(drop=True)

COMBINED_SUMMARY.to_csv(OUTPUT_ROOT / 'combined_official_eval_summary.csv', index=False)
(OUTPUT_ROOT / 'combined_official_eval_summary.json').write_text(
    COMBINED_SUMMARY.to_json(orient='records', indent=2), encoding='utf-8'
)

display(COMBINED_SUMMARY)

print('Saved combined summary:', OUTPUT_ROOT / 'combined_official_eval_summary.csv')
