# Original cell 1
# ============================================================
# 0. Environment and imports
# ============================================================

import os
# Must be set before importing torch in a fresh runtime.  It reduces CUDA
# allocator fragmentation for variable-length full-utterance inference.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import sys
import gc
import json
import math
import random
import shutil
import hashlib
import inspect
import importlib
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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
    if not Path('/content/drive/MyDrive').exists():
        drive.mount('/content/drive')
except Exception as exc:
    print('Drive mount check skipped:', repr(exc))

assert Path('/content/drive/MyDrive').exists(), (
    'Google Drive is not mounted. Mount Drive and run this cell again.'
)

BASE = Path(os.environ["SITW_DRIVE_ROOT"])
SITW_ROOT = Path('/content/SITW')
SITW_DATA_CSV = Path('/content/data/sitw_dev_finetune/train_npy.csv')
PACKAGE_NAMES = (
    'sitw_code_package.tar',
    'sitw_dev_npy_package.tar',
    'sitw_pretrained_final_ckpts_package.tar',
)

if not SITW_ROOT.exists() or not SITW_DATA_CSV.exists():
    print('Restoring SITW environment under /content ...')
    for package_name in PACKAGE_NAMES:
        tar_path = BASE / package_name
        assert tar_path.is_file(), f'Missing package: {tar_path}'
        subprocess.run(['tar', '-xf', str(tar_path), '-C', '/content'], check=True)
        print('Extracted:', tar_path.name)
else:
    print('Existing /content/SITW environment found; extraction skipped.')

assert SITW_ROOT.is_dir(), f'Missing SITW root: {SITW_ROOT}'
assert SITW_DATA_CSV.is_file(), f'Missing SITW CSV: {SITW_DATA_CSV}'

os.chdir(SITW_ROOT)
if str(SITW_ROOT) not in sys.path:
    sys.path.insert(0, str(SITW_ROOT))

from speakerlab.utils.config import build_config
from speakerlab.utils.builder import build
from speakerlab.utils.utils import set_seed

assert torch.cuda.is_available(), 'GPU runtime is required.'
torch.cuda.set_device(0)

# Deterministic execution. The device is stored in the immutable environment object below.
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
try:
    torch.use_deterministic_algorithms(True, warn_only=True)
except TypeError:
    torch.use_deterministic_algorithms(True)

print('cwd:', os.getcwd())
print('speakerlab:', SITW_ROOT / 'speakerlab')
print('torch:', torch.__version__)
print('device:', torch.device('cuda', 0))

# Original cell 3
# ============================================================
# 1. Immutable settings and model specifications
# ============================================================

@dataclass(frozen=True)
class EnvironmentSettings:
    base: Path
    sitw_root: Path
    source_csv: Path
    device: torch.device
    sample_rate: int = 16000


@dataclass(frozen=True)
class SelectionSettings:
    split_seed: int = 42
    train_speaker_fraction: float = 0.50
    trial_seed: int = 20260705
    eval_max_paths_per_speaker: int = 6
    eval_nontargets_per_anchor: int = 20
    eval_max_target_pairs_per_speaker: int = 0

    adapter_seed: int = 1234
    adapter_epochs: int = 10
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

    afsc_filter_epochs: Tuple[int, ...] = (0, 1, 2, 3)
    afsc_filter_lr: float = 3e-2
    afsc_train_crop_seconds: float = 3.0

    # Match SITW_finetuning_Takenawa_all(1).ipynb test-time processing.
    embedding_chunk_seconds: float = 30.0
    embedding_chunk_hop_seconds: float = 30.0
    embedding_chunk_min_tail_seconds: float = 2.0
    embedding_feature_batch_size: int = 32
    embedding_model_microbatch: int = 32
    embedding_partial_save_every: int = 25
    embedding_audio_mode: str = 'fixed_30s_end_aligned_chunk_mean'

    force_reextract: bool = False
    force_retrain_adapters: bool = False
    force_retrain_afsc_trajectory: bool = False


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
    pretrained_mfcc_override: Optional[str] = None
    pretrained_fbank_override: Optional[str] = None
    pretrained_afsc_override: Optional[str] = None
    afsc_class_override: Optional[str] = None
    afsc_args_override: Optional[Tuple[Tuple[str, Any], ...]] = None

    def standard_args_dict(self) -> Dict[str, Any]:
        return dict(self.standard_model_args)

    def afsc_args_override_dict(self) -> Optional[Dict[str, Any]]:
        if self.afsc_args_override is None:
            return None
        return dict(self.afsc_args_override)


ENVIRONMENT = EnvironmentSettings(
    base=BASE,
    sitw_root=SITW_ROOT,
    source_csv=SITW_DATA_CSV,
    device=torch.device('cuda', 0),
)

SELECTION = SelectionSettings()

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
)

MODEL_SPECS = MappingProxyType({
    RES2NET_SPEC.slug: RES2NET_SPEC,
    XVECTOR_SPEC.slug: XVECTOR_SPEC,
})

print('Model specifications:', tuple(MODEL_SPECS))
print('Adapter epochs:', SELECTION.adapter_epochs)
print('AFSC shared trajectory:', SELECTION.afsc_filter_epochs)
print('Embedding audio mode:', SELECTION.embedding_audio_mode)
print('Chunk seconds / hop / min tail:', SELECTION.embedding_chunk_seconds, SELECTION.embedding_chunk_hop_seconds, SELECTION.embedding_chunk_min_tail_seconds)

# Original cell 5
# ============================================================
# 2. Shared result types, datasets, sampler, adapter, MFCC
# ============================================================

@dataclass(frozen=True)
class ExperimentPaths:
    root: Path

    @property
    def split_dir(self) -> Path:
        return self.root / 'splits'

    @property
    def runtime_config_dir(self) -> Path:
        return self.root / 'runtime_configs'

    @property
    def cache_dir(self) -> Path:
        return self.root / 'cache'

    @property
    def fbank_dir(self) -> Path:
        return self.root / 'fbank'

    @property
    def mfcc_dir(self) -> Path:
        return self.root / 'mfcc'

    @property
    def afsc_dir(self) -> Path:
        return self.root / 'afsc'

    @property
    def selected_epochs_json(self) -> Path:
        return self.root / 'selected_epochs.json'


@dataclass(frozen=True)
class TrialSet:
    target_pairs: Tuple[Tuple[int, int], ...]
    non_target_pairs: Tuple[Tuple[int, int], ...]
    eval_paths: Tuple[str, ...]
    eval_labels: Tuple[str, ...]


class EmbeddingDataset(Dataset):
    def __init__(self, embeddings: np.ndarray, labels: Sequence[str]):
        self.x = torch.as_tensor(embeddings, dtype=torch.float32)
        unique = sorted(set(map(str, labels)))
        label_to_id = {speaker: index for index, speaker in enumerate(unique)}
        self.y = torch.tensor(
            [label_to_id[str(speaker)] for speaker in labels],
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


class PKBatchSampler(Sampler):
    def __init__(
        self,
        labels: Sequence[int],
        p: int,
        k: int,
        batches_per_epoch: int,
        seed: int,
    ):
        self.labels = np.asarray(labels)
        self.p = int(p)
        self.k = int(k)
        self.batches_per_epoch = int(batches_per_epoch)
        self.seed = int(seed)
        self.iteration = 0
        self.by_label = {
            label: np.where(self.labels == label)[0]
            for label in sorted(set(self.labels.tolist()))
        }
        if len(self.by_label) < self.p:
            raise ValueError(f'Need P={self.p} speakers, found {len(self.by_label)}')

    def __len__(self) -> int:
        return self.batches_per_epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.iteration)
        self.iteration += 1
        label_values = np.asarray(list(self.by_label.keys()), dtype=object)
        for _ in range(self.batches_per_epoch):
            selected_labels = rng.choice(label_values, self.p, replace=False)
            batch: List[int] = []
            for label in selected_labels:
                candidates = self.by_label[label]
                selected = rng.choice(
                    candidates,
                    self.k,
                    replace=(len(candidates) < self.k),
                )
                batch.extend(selected.tolist())
            rng.shuffle(batch)
            yield batch


class WideResidualAdapter(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float,
        alpha_init: float = 0.1,
    ):
        super().__init__()
        self.fc1 = nn.Linear(int(dim), int(hidden_dim))
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(int(hidden_dim), int(dim))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.fc2(self.dropout(self.activation(self.fc1(x))))
        return x + self.alpha * residual


class KaldiMFCC:
    def __init__(
        self,
        num_ceps: int = 80,
        num_mel_bins: int = 80,
        sample_rate: int = 16000,
        mean_normalization: bool = True,
    ):
        self.num_ceps = int(num_ceps)
        self.num_mel_bins = int(num_mel_bins)
        self.sample_rate = int(sample_rate)
        self.mean_normalization = bool(mean_normalization)
        if self.num_ceps <= 0 or self.num_mel_bins <= 0:
            raise ValueError('MFCC dimensions must be positive.')
        if self.num_ceps > self.num_mel_bins:
            raise ValueError('num_ceps must not exceed num_mel_bins.')

    def __call__(self, waveform: torch.Tensor, dither: float = 0.0) -> torch.Tensor:
        waveform = torch.as_tensor(waveform).float()
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2:
            raise RuntimeError(f'Unexpected waveform shape: {tuple(waveform.shape)}')
        if waveform.shape[0] > 1:
            waveform = waveform[:1]
        if waveform.shape[1] == 0:
            raise RuntimeError('Empty waveform.')

        feature = torchaudio.compliance.kaldi.mfcc(
            waveform,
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
        if feature.ndim != 2 or feature.shape[1] != self.num_ceps:
            raise RuntimeError(f'Unexpected MFCC shape: {tuple(feature.shape)}')
        if self.mean_normalization:
            feature = feature - feature.mean(dim=0, keepdim=True)
        if not torch.isfinite(feature).all():
            raise RuntimeError('MFCC contains NaN or Inf.')
        return feature.contiguous()


class AFSCPathCropDataset(Dataset):
    """Training-only random crop dataset for the shared AFSC filter trajectory."""

    def __init__(
        self,
        table: pd.DataFrame,
        labels: np.ndarray,
        feature_extractor: Callable,
        audio_loader: Callable[[str], torch.Tensor],
        crop_length: int,
        seed: int,
    ):
        self.table = table.reset_index(drop=True)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.feature_extractor = feature_extractor
        self.audio_loader = audio_loader
        self.crop_length = int(crop_length)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, index: int):
        row = self.table.iloc[int(index)]
        waveform = self.audio_loader(str(row['path']))
        total = int(waveform.shape[1])
        if total <= 0:
            raise RuntimeError('Empty waveform.')
        if total < self.crop_length:
            repeats = (self.crop_length + total - 1) // total
            waveform = waveform.repeat(1, repeats)[:, :self.crop_length]
        elif total > self.crop_length:
            crop_seed = self.seed + 1000003 * self.epoch + 9176 * int(index)
            rng = np.random.default_rng(crop_seed)
            start = int(rng.integers(0, total - self.crop_length + 1))
            waveform = waveform[:, start:start + self.crop_length]
        feature = self.feature_extractor(waveform.contiguous())
        if isinstance(feature, (tuple, list)):
            feature = feature[0]
        return torch.as_tensor(feature).float(), int(self.labels[int(index)])

# Original cell 7
# ============================================================
# 3. Model-local data/model methods
# ============================================================

class DataAndModelMixin:
    env: EnvironmentSettings
    settings: SelectionSettings
    spec: ModelSpec
    paths: ExperimentPaths

    def _seed_everything(self, seed: int) -> None:
        set_seed(int(seed))
        random.seed(int(seed))
        np.random.seed(int(seed))
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))

    def _prepare_directories(self) -> None:
        for directory in (
            self.paths.root,
            self.paths.split_dir,
            self.paths.runtime_config_dir,
            self.paths.cache_dir,
            self.paths.fbank_dir,
            self.paths.mfcc_dir,
            self.paths.afsc_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def _prepare_speaker_split(self) -> None:
        source_df = pd.read_csv(self.env.source_csv)
        if not {'spk', 'path'} <= set(source_df.columns):
            raise RuntimeError(f'Missing spk/path columns in {self.env.source_csv}')

        speakers = np.asarray(sorted(source_df['spk'].astype(str).unique()))
        rng = np.random.default_rng(self.settings.split_seed)
        rng.shuffle(speakers)
        n_train = int(round(len(speakers) * self.settings.train_speaker_fraction))
        n_train = max(1, min(len(speakers) - 1, n_train))
        train_speakers = set(speakers[:n_train].tolist())
        eval_speakers = set(speakers[n_train:].tolist())

        train_df = source_df[source_df['spk'].astype(str).isin(train_speakers)].copy()
        eval_df = source_df[source_df['spk'].astype(str).isin(eval_speakers)].copy()
        train_df.to_csv(self.train_csv, index=False)
        eval_df.to_csv(self.eval_csv, index=False)

        if set(train_df['spk'].astype(str)) & set(eval_df['spk'].astype(str)):
            raise RuntimeError('Train/eval speaker overlap detected.')
        if set(train_df['path'].astype(str)) & set(eval_df['path'].astype(str)):
            raise RuntimeError('Train/eval path overlap detected.')

        self.train_speaker_count = int(train_df['spk'].nunique())
        print(f'[{self.spec.label}] train speakers:', self.train_speaker_count)
        print(f'[{self.spec.label}] eval speakers :', int(eval_df['spk'].nunique()))
        print(f'[{self.spec.label}] train paths   :', int(train_df['path'].nunique()))
        print(f'[{self.spec.label}] eval paths    :', int(eval_df['path'].nunique()))

    def _family_path_match(self, path: Path) -> bool:
        lower = str(path).lower()
        if self.spec.family == 'res2net':
            return 'res2net' in lower or 'res2' in lower
        if self.spec.family == 'xvector':
            explicit = any(token in lower for token in ('xvector', 'x-vector', 'x_vector'))
            tdnn_only = 'tdnn' in lower and 'ecapa' not in lower
            return explicit or tdnn_only
        raise ValueError(self.spec.family)

    def _find_pretrained_checkpoint(self, feature_name: str, override: Optional[str]) -> Path:
        if override is not None:
            path = Path(override)
            if not path.is_file():
                raise FileNotFoundError(f'Checkpoint override does not exist: {path}')
            return path

        root = self.env.sitw_root / 'Pretrained_model'
        candidates = sorted(root.rglob('embedding_model.ckpt'))
        matches = [
            path for path in candidates
            if feature_name.lower() in str(path).lower() and self._family_path_match(path)
        ]
        if not matches:
            raise FileNotFoundError(
                f'No {self.spec.label}/{feature_name} checkpoint found under {root}. '
                f'Set the corresponding override in {self.spec.slug} ModelSpec.'
            )

        def rank(path: Path) -> Tuple[int, str]:
            lower = str(path).lower()
            score = 0
            score += 8 if 'ckpt-epoch-10-00' in lower else 0
            score += 4 if 'test_10epoch' in lower else 0
            score += 2 if self.spec.slug in lower else 0
            score += 1 if feature_name.lower() + '_' in lower or '_' + feature_name.lower() in lower else 0
            return score, str(path)

        ranked = sorted(matches, key=lambda p: (-rank(p)[0], rank(p)[1]))
        best_score = rank(ranked[0])[0]
        best = [path for path in ranked if rank(path)[0] == best_score]
        if len(best) != 1:
            print(f'Ambiguous {self.spec.label}/{feature_name} checkpoints:')
            for path in ranked:
                print(' ', rank(path)[0], path)
            raise RuntimeError('Set an explicit checkpoint override in ModelSpec.')
        return best[0]

    @staticmethod
    def _yaml_scalar(value: Any) -> str:
        if isinstance(value, str) and value.startswith('<') and value.endswith('>'):
            return value
        if isinstance(value, bool):
            return 'True' if value else 'False'
        if isinstance(value, str):
            return json.dumps(value)
        if isinstance(value, (list, tuple)):
            return json.dumps(list(value))
        return str(value)

    def _yaml_args_lines(self, arguments: Mapping[str, Any]) -> str:
        return '\n'.join(
            f'    {name}: {self._yaml_scalar(value)}'
            for name, value in arguments.items()
        )

    def _resolve_afsc_class_and_arguments(self) -> Tuple[str, Dict[str, Any]]:
        module = importlib.import_module(self.spec.afsc_module)
        if self.spec.afsc_class_override:
            class_name = self.spec.afsc_class_override.rsplit('.', 1)[-1]
            cls = getattr(module, class_name)
        else:
            candidates = []
            for name, obj in inspect.getmembers(module, inspect.isclass):
                if obj.__module__ != module.__name__:
                    continue
                if not issubclass(obj, nn.Module):
                    continue
                if 'afsc' in name.lower():
                    score = sum(
                        token.lower() in name.lower()
                        for token in self.spec.afsc_preferred_tokens
                    )
                    candidates.append((score, name, obj))
            if not candidates:
                raise RuntimeError(f'No AFSC nn.Module class found in {self.spec.afsc_module}')
            candidates.sort(key=lambda item: (-item[0], item[1]))
            top_score = candidates[0][0]
            top = [item for item in candidates if item[0] == top_score]
            if len(top) != 1:
                print('AFSC class candidates:', [(score, name) for score, name, _ in candidates])
                raise RuntimeError('Set afsc_class_override explicitly in ModelSpec.')
            _, _, cls = top[0]

        override_args = self.spec.afsc_args_override_dict()
        if override_args is not None:
            arguments = override_args
        else:
            signature = inspect.signature(cls.__init__)
            parameter_names = {
                name.lower(): name
                for name, parameter in signature.parameters.items()
                if name != 'self'
                and parameter.kind not in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                )
            }
            has_spectrum_dim = any(
                key in parameter_names
                for key in ('spec_dim', 'spectrum_dim', 'fft_dim', 'fft_bins', 'num_fft_bins')
            )
            values = {
                'spec_dim': 257,
                'spectrum_dim': 257,
                'fft_dim': 257,
                'fft_bins': 257,
                'num_fft_bins': 257,
                'n_mels': '<fbank_dim>',
                'num_mels': '<fbank_dim>',
                'fbank_dim': '<fbank_dim>',
                'filter_dim': '<fbank_dim>',
                'num_filters': '<fbank_dim>',
                'feat_dim': '<fbank_dim>',
                'feature_dim': '<fbank_dim>',
                'input_size': '<fbank_dim>',
                'embedding_size': '<embedding_size>',
                'embed_dim': '<embedding_size>',
                'embedding_dim': '<embedding_size>',
                'emb_dim': '<embedding_size>',
                'lin_neurons': '<embedding_size>',
                'nout': '<embedding_size>',
                'out_dim': '<embedding_size>',
                'output_dim': '<embedding_size>',
                'mean_nor': True,
                'mean_norm': True,
                'mean_normalization': True,
                'm_channels': 32,
                'base_channels': 32,
            }
            if 'input_dim' in parameter_names:
                values['input_dim'] = '<fbank_dim>' if has_spectrum_dim else 257
            if 'in_dim' in parameter_names:
                values['in_dim'] = '<fbank_dim>' if has_spectrum_dim else 257

            arguments: Dict[str, Any] = {}
            unknown_required: List[str] = []
            for name, parameter in signature.parameters.items():
                if name == 'self' or parameter.kind in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                ):
                    continue
                lower = name.lower()
                if lower in values:
                    arguments[name] = values[lower]
                elif parameter.default is inspect.Parameter.empty:
                    unknown_required.append(name)
            if unknown_required:
                raise RuntimeError(
                    f'Unknown required AFSC arguments {unknown_required}; '
                    'set afsc_args_override in ModelSpec.'
                )

        return f'{cls.__module__}.{cls.__name__}', arguments

    def _write_runtime_configs(self) -> None:
        standard_args = self._yaml_args_lines(self.spec.standard_args_dict())
        standard_embedding_block = (
            'embedding_model:\n'
            f'  obj: {self.spec.standard_model_class}\n'
            '  args:\n'
            f'{standard_args}\n'
        )

        common_header = f'''# Auto-generated runtime config for {self.spec.label}

data:
noise:
reverb:
exp_dir:

num_epoch: 1
save_epoch_freq: 1
log_batch_freq: 200
wav_len: 3.0
sample_rate: {self.env.sample_rate}
aug_prob: 0
speed_pertub: False
lr: !!float 0.001
min_lr: !!float 0.001
batch_size: 64
num_workers: 0
fbank_dim: 80
embedding_size: {self.spec.embedding_dim}
num_classes: {self.train_speaker_count}
'''

        reader_and_label_block = '''wav_reader:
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
        fbank_feature_block = '''feature_extractor:
  obj: speakerlab.process.processor.FBank
  args:
    n_mels: <fbank_dim>
    sample_rate: <sample_rate>
    mean_nor: True
'''
        afsc_feature_block = '''feature_extractor:
  obj: speakerlab.process.processor.SpecExtractor
  args:
    sample_rate: <sample_rate>
    mean_nor: False
'''
        augmentation_and_preprocessor_block = '''augmentations:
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
'''
        classifier_block = '''classifier:
  obj: speakerlab.models.campplus.classifier.CosineClassifier
  args:
    input_dim: <embedding_size>
    out_neurons: <num_classes>
'''

        self.fbank_config_path.write_text(
            common_header
            + '\n' + reader_and_label_block
            + '\n' + fbank_feature_block
            + '\n' + augmentation_and_preprocessor_block
            + '\n' + standard_embedding_block
            + '\n' + classifier_block,
            encoding='utf-8',
        )
        print(f'[{self.spec.label}] wrote:', self.fbank_config_path)

    @staticmethod
    def _extract_tensor_state_dict(checkpoint: Any) -> Mapping[str, torch.Tensor]:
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

            tensor_entries = {
                str(key): value
                for key, value in current.items()
                if torch.is_tensor(value)
            }
            if tensor_entries:
                return tensor_entries

            dict_values = [value for value in current.values() if isinstance(value, dict)]
            if len(dict_values) == 1:
                current = dict_values[0]
                continue
            break
        raise TypeError('Could not locate a tensor state_dict in checkpoint.')

    @staticmethod
    def _checkpoint_key_candidates(key: str) -> Tuple[str, ...]:
        prefixes = ('module.', 'embedding_model.', 'model.0.', 'model.', '0.')
        ordered: List[str] = [str(key)]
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

    def _load_checkpoint_shape_matched(self, model: nn.Module, checkpoint_path: Path) -> Dict[str, Any]:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        source_state = self._extract_tensor_state_dict(checkpoint)
        model_state = model.state_dict()
        loadable: Dict[str, torch.Tensor] = {}
        source_for_model_key: Dict[str, str] = {}
        unmatched_source: List[str] = []

        for source_key, tensor in source_state.items():
            matched_key: Optional[str] = None
            for candidate in self._checkpoint_key_candidates(source_key):
                if candidate in model_state and tuple(model_state[candidate].shape) == tuple(tensor.shape):
                    matched_key = candidate
                    break
            if matched_key is None:
                suffix_matches = [
                    model_key for model_key, model_tensor in model_state.items()
                    if tuple(model_tensor.shape) == tuple(tensor.shape)
                    and any(
                        candidate.endswith('.' + model_key)
                        for candidate in self._checkpoint_key_candidates(source_key)
                    )
                ]
                if len(suffix_matches) == 1:
                    matched_key = suffix_matches[0]

            if matched_key is None:
                unmatched_source.append(source_key)
                continue
            if matched_key in loadable:
                raise RuntimeError(
                    f'Checkpoint key collision: {source_for_model_key[matched_key]} and '
                    f'{source_key} both map to {matched_key}'
                )
            loadable[matched_key] = tensor
            source_for_model_key[matched_key] = source_key

        if not loadable:
            raise RuntimeError(f'No shape-compatible parameters found in {checkpoint_path}')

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
        print(f'[{self.spec.label}] checkpoint:', checkpoint_path)
        print(f'[{self.spec.label}] loaded entries:', len(loadable), '/', len(model_state))
        print(f'[{self.spec.label}] loaded numel fraction:', f"{audit['loaded_numel_fraction']:.4f}")
        return audit

    def _build_frontend(self, feature_name: str, exp_dir: Path):
        feature_name = str(feature_name).lower()
        exp_dir.mkdir(parents=True, exist_ok=True)
        if feature_name == 'fbank':
            config_path = self.fbank_config_path
            checkpoint_path = self.checkpoints['fbank']
        elif feature_name == 'mfcc':
            config_path = self.fbank_config_path
            checkpoint_path = self.checkpoints['mfcc']
        elif feature_name == 'afsc':
            config_path = self.afsc_config_path
            checkpoint_path = self.checkpoints['afsc']
        else:
            raise ValueError(feature_name)

        config = build_config(
            str(config_path),
            ['--data', str(self.train_csv), '--exp_dir', str(exp_dir)],
            True,
        )
        model = build('embedding_model', config)
        if feature_name == 'mfcc':
            feature_extractor = KaldiMFCC(
                num_ceps=80,
                num_mel_bins=80,
                sample_rate=self.env.sample_rate,
                mean_normalization=True,
            )
        else:
            feature_extractor = build('feature_extractor', config)

        audit = self._load_checkpoint_shape_matched(model, checkpoint_path)
        model = model.to(self.env.device).eval()
        return config, model, feature_extractor, audit

    def _load_audio(self, path_string: str) -> torch.Tensor:
        """Load one mono waveform using the same numeric path as the test notebook.

        Dev NPY:
            integer -> float32 / exact integer dtype scale
            float   -> float32 without amplitude renormalization
        Other audio (including Eval FLAC):
            decode/resample -> int16 quantization -> float32 / 32768
        """
        path = Path(path_string)
        if path.suffix.lower() == '.npy':
            raw = np.load(path, allow_pickle=False)
            if raw.ndim == 1:
                mono = raw
            elif raw.ndim == 2:
                if raw.shape[0] > raw.shape[1] and raw.shape[1] <= 8:
                    mono = raw[:, 0]
                else:
                    mono = raw[0]
            else:
                raise RuntimeError(f'Unsupported NPY shape {raw.shape}: {path}')
            if mono.size == 0:
                raise RuntimeError(f'Empty waveform: {path}')
            if np.issubdtype(mono.dtype, np.integer):
                info = np.iinfo(mono.dtype)
                scale = float(max(abs(int(info.min)), abs(int(info.max))))
                mono_float = mono.astype(np.float32) / max(scale, 1.0)
            elif np.issubdtype(mono.dtype, np.floating):
                mono_float = mono.astype(np.float32, copy=False)
            else:
                raise RuntimeError(f'Unsupported NPY dtype {mono.dtype}: {path}')
            waveform = torch.from_numpy(np.ascontiguousarray(mono_float)).unsqueeze(0)
        else:
            decoded, source_rate = torchaudio.load(str(path))
            decoded = decoded[:1]
            if int(source_rate) != int(self.env.sample_rate):
                decoded = torchaudio.functional.resample(
                    decoded, int(source_rate), int(self.env.sample_rate)
                )
            mono = decoded.squeeze(0).cpu().numpy()
            int16_audio = np.clip(mono * 32767.0, -32768, 32767).astype(np.int16)
            mono_float = int16_audio.astype(np.float32) / 32768.0
            waveform = torch.from_numpy(np.ascontiguousarray(mono_float)).unsqueeze(0)
            del decoded, mono, int16_audio

        if waveform.ndim != 2 or waveform.shape[0] != 1 or waveform.shape[1] == 0:
            raise RuntimeError(f'Invalid waveform shape {tuple(waveform.shape)}: {path}')
        if not torch.isfinite(waveform).all():
            raise RuntimeError(f'Waveform contains NaN or Inf: {path}')
        return waveform.contiguous()

    def _unique_path_table(
        self,
        csv_path: Path,
        max_paths_per_speaker: int,
    ) -> pd.DataFrame:
        table = pd.read_csv(csv_path)
        if not {'spk', 'path'} <= set(table.columns):
            raise RuntimeError(f'Missing spk/path columns in {csv_path}')
        conflicts = table.groupby('path')['spk'].nunique()
        conflicts = conflicts[conflicts > 1]
        if len(conflicts):
            raise RuntimeError(f'A path has multiple speakers: {conflicts.head().to_dict()}')

        table = table.groupby('path', sort=False).agg({'spk': 'first'}).reset_index()
        table['spk'] = table['spk'].astype(str)
        table['path'] = table['path'].astype(str)
        if int(max_paths_per_speaker) > 0:
            rng = np.random.default_rng(self.settings.trial_seed)
            selected = []
            for _, group in table.groupby('spk', sort=True):
                group = group.sort_values('path').reset_index(drop=True)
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

    def _fixed_chunk_layout(self, total_samples: int) -> Tuple[Tuple[int, bool], ...]:
        """Exact layout used by the test notebook.

        - 30-s chunks with 30-s hop
        - a short utterance becomes one right-zero-padded chunk
        - an uncovered tail is represented by one end-aligned chunk only when
          the uncovered tail is at least 2 s
        """
        total = int(total_samples)
        chunk_samples = int(round(
            self.settings.embedding_chunk_seconds * self.env.sample_rate
        ))
        hop_samples = int(round(
            self.settings.embedding_chunk_hop_seconds * self.env.sample_rate
        ))
        min_tail_samples = int(round(
            self.settings.embedding_chunk_min_tail_seconds * self.env.sample_rate
        ))
        if total <= 0:
            raise RuntimeError('Empty waveform')
        if total < chunk_samples:
            return ((0, True),)
        starts = list(range(0, total - chunk_samples + 1, max(1, hop_samples)))
        last_start = total - chunk_samples
        uncovered_tail = total - (starts[-1] + chunk_samples)
        if starts[-1] != last_start and uncovered_tail >= min_tail_samples:
            starts.append(last_start)
        return tuple((int(chunk_start), False) for chunk_start in starts)

    @staticmethod
    def _normalize_single_feature(feature: Any) -> torch.Tensor:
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

    def _build_chunk_batch(
        self,
        waveform: torch.Tensor,
        layout_batch: Sequence[Tuple[int, bool]],
    ) -> torch.Tensor:
        if waveform.ndim != 2 or waveform.shape[0] != 1:
            raise RuntimeError(f'Expected mono [1, samples], got {tuple(waveform.shape)}')
        chunk_samples = int(round(
            self.settings.embedding_chunk_seconds * self.env.sample_rate
        ))
        chunks = torch.zeros(
            (len(layout_batch), chunk_samples), dtype=torch.float32
        )
        mono = waveform.squeeze(0)
        total = int(mono.numel())
        for chunk_index, (chunk_start, pad_short) in enumerate(layout_batch):
            available = min(chunk_samples, max(0, total - int(chunk_start)))
            if available > 0:
                chunks[chunk_index, :available] = mono[
                    int(chunk_start):int(chunk_start) + available
                ]
            if not pad_short and available != chunk_samples:
                raise RuntimeError(
                    f'Unexpected non-padded chunk length: {available}/{chunk_samples}'
                )
        return chunks

    def _extract_feature_batch(
        self,
        chunk_waveforms: torch.Tensor,
        feature_extractor: Callable,
    ) -> torch.Tensor:
        # The test notebook verifies native batching against single-item extraction
        # and falls back to singles.  Singles are used here unconditionally so the
        # numerical path is model-independent and deterministic.
        features = [
            self._normalize_single_feature(feature_extractor(chunk.unsqueeze(0)))
            for chunk in chunk_waveforms
        ]
        frame_counts = {int(feature.shape[0]) for feature in features}
        feature_dims = {int(feature.shape[1]) for feature in features}
        if len(frame_counts) != 1 or len(feature_dims) != 1:
            raise RuntimeError(
                f'Nonuniform fixed-chunk features: frames={frame_counts}, dims={feature_dims}'
            )
        return torch.stack(features, dim=0).contiguous()

    @torch.inference_mode()
    def _forward_feature_batch_with_oom_fallback(
        self,
        model: nn.Module,
        features: torch.Tensor,
        initial_microbatch: int,
    ) -> Tuple[torch.Tensor, int]:
        outputs: List[torch.Tensor] = []
        start_index = 0
        microbatch = min(max(1, int(initial_microbatch)), len(features))
        while start_index < len(features):
            end_index = min(start_index + microbatch, len(features))
            try:
                gpu_features = features[start_index:end_index].to(
                    device=self.env.device,
                    dtype=torch.float32,
                    non_blocking=False,
                )
                output = model(gpu_features)
                if isinstance(output, (tuple, list)):
                    output = output[0]
                output = torch.as_tensor(output).reshape(output.shape[0], -1)
                if output.shape[1] != int(self.spec.embedding_dim):
                    raise RuntimeError(
                        f'Unexpected embedding shape: {tuple(output.shape)}; '
                        f'expected dim {self.spec.embedding_dim}'
                    )
                outputs.append(output.detach().float().cpu())
                del gpu_features, output
                start_index = end_index
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                if microbatch <= 1:
                    raise RuntimeError(
                        'A single fixed 30-s chunk did not fit on the GPU.'
                    ) from exc
                microbatch = max(1, microbatch // 2)
                print(
                    f'[{self.spec.label}] CUDA OOM: reducing encoder micro-batch to '
                    f'{microbatch}'
                )
        return torch.cat(outputs, dim=0), microbatch

    @torch.inference_mode()
    def _embed_test_aligned_waveform(
        self,
        waveform: torch.Tensor,
        model: nn.Module,
        feature_extractor: Callable,
    ) -> Tuple[torch.Tensor, int]:
        """Return one file embedding using test-time fixed-30-s chunk averaging."""
        layout = self._fixed_chunk_layout(int(waveform.shape[1]))
        feature_batch_size = max(1, int(self.settings.embedding_feature_batch_size))
        actual_microbatch = max(1, int(self.settings.embedding_model_microbatch))
        embedding_sum = torch.zeros(self.spec.embedding_dim, dtype=torch.float64)
        chunk_count = 0

        for layout_start in range(0, len(layout), feature_batch_size):
            layout_batch = layout[layout_start:layout_start + feature_batch_size]
            chunk_waveforms = self._build_chunk_batch(waveform, layout_batch)
            features = self._extract_feature_batch(chunk_waveforms, feature_extractor)
            chunk_embeddings, actual_microbatch = self._forward_feature_batch_with_oom_fallback(
                model, features, actual_microbatch
            )
            embedding_sum += chunk_embeddings.double().sum(dim=0)
            chunk_count += int(len(chunk_embeddings))
            del chunk_waveforms, features, chunk_embeddings

        if chunk_count <= 0:
            raise RuntimeError('No fixed 30-s chunks were produced.')
        mean_embedding = (embedding_sum / float(chunk_count)).float()
        file_embedding = F.normalize(mean_embedding, p=2, dim=0)
        return file_embedding.detach().cpu(), int(chunk_count)

    @staticmethod
    def _load_embedding_cache(cache_path: Path):
        with np.load(cache_path, allow_pickle=True) as payload:
            return payload['embs'].copy(), payload['spks'].copy(), payload['paths'].copy()

    @staticmethod
    def _partial_cache_path(cache_path: Optional[Path]) -> Optional[Path]:
        if cache_path is None:
            return None
        return cache_path.with_name(cache_path.stem + '.partial.npz')

    def _save_partial_embedding_cache(
        self,
        partial_path: Optional[Path],
        embeddings: Sequence[np.ndarray],
        speakers: Sequence[str],
        paths: Sequence[str],
        chunk_counts: Sequence[int],
    ) -> None:
        if partial_path is None or not embeddings:
            return
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            partial_path,
            embs=np.stack(embeddings).astype(np.float32),
            spks=np.asarray(speakers),
            paths=np.asarray(paths),
            chunk_counts=np.asarray(chunk_counts, dtype=np.int32),
            audio_mode=np.asarray(self.settings.embedding_audio_mode),
        )

    def _extract_test_aligned_embeddings(
        self,
        csv_path: Path,
        model: nn.Module,
        feature_extractor: Callable,
        cache_path: Optional[Path],
        max_paths_per_speaker: int,
    ):
        if cache_path is not None and cache_path.is_file() and not self.settings.force_reextract:
            print(f'[{self.spec.label}] loaded test-aligned cache:', cache_path)
            return self._load_embedding_cache(cache_path)

        table = self._unique_path_table(csv_path, max_paths_per_speaker)
        table_paths = table['path'].astype(str).tolist()
        table_speakers = table['spk'].astype(str).tolist()
        partial_path = self._partial_cache_path(cache_path)

        embeddings: List[np.ndarray] = []
        speakers: List[str] = []
        paths: List[str] = []
        chunk_counts: List[int] = []
        start_index = 0

        if self.settings.force_reextract and partial_path is not None and partial_path.is_file():
            partial_path.unlink()
        elif partial_path is not None and partial_path.is_file():
            with np.load(partial_path, allow_pickle=True) as payload:
                partial_embeddings = payload['embs'].copy()
                partial_speakers = payload['spks'].copy()
                partial_paths = payload['paths'].copy()
                partial_chunk_counts = payload['chunk_counts'].copy()
                stored_mode = str(payload['audio_mode'].item())
            if stored_mode != self.settings.embedding_audio_mode:
                raise RuntimeError(
                    f'Partial cache audio mode mismatch: {stored_mode} != '
                    f'{self.settings.embedding_audio_mode}'
                )
            completed = len(partial_paths)
            if completed > len(table_paths):
                raise RuntimeError(f'Partial cache is longer than its source table: {partial_path}')
            if list(map(str, partial_paths)) != table_paths[:completed]:
                raise RuntimeError(f'Partial cache path order does not match: {partial_path}')
            if list(map(str, partial_speakers)) != table_speakers[:completed]:
                raise RuntimeError(f'Partial cache labels do not match: {partial_path}')
            embeddings = [row.astype(np.float32, copy=False) for row in partial_embeddings]
            speakers = list(map(str, partial_speakers))
            paths = list(map(str, partial_paths))
            chunk_counts = [int(value) for value in partial_chunk_counts]
            start_index = completed
            print(
                f'[{self.spec.label}] resumed partial test-aligned cache: '
                f'{start_index}/{len(table)} from {partial_path}'
            )

        model.to(self.env.device).eval()
        save_every = max(1, int(self.settings.embedding_partial_save_every))

        for position in range(start_index, len(table)):
            row = table.iloc[position]
            path_string = str(row['path'])
            waveform = self._load_audio(path_string)
            embedding, chunk_count = self._embed_test_aligned_waveform(
                waveform, model, feature_extractor
            )
            embeddings.append(embedding.numpy())
            speakers.append(str(row['spk']))
            paths.append(path_string)
            chunk_counts.append(int(chunk_count))
            del waveform, embedding

            completed = position + 1
            if completed % save_every == 0:
                self._save_partial_embedding_cache(
                    partial_path, embeddings, speakers, paths, chunk_counts
                )
            if position % 100 == 0:
                print(
                    f'[{self.spec.label}] fixed-30-s extraction: '
                    f'{position}/{len(table)}'
                )

        embedding_array = np.stack(embeddings).astype(np.float32)
        speaker_array = np.asarray(speakers)
        path_array = np.asarray(paths)
        chunk_count_array = np.asarray(chunk_counts, dtype=np.int32)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_path,
                embs=embedding_array,
                spks=speaker_array,
                paths=path_array,
                chunk_counts=chunk_count_array,
                audio_mode=np.asarray(self.settings.embedding_audio_mode),
                chunk_seconds=np.float32(self.settings.embedding_chunk_seconds),
                chunk_hop_seconds=np.float32(self.settings.embedding_chunk_hop_seconds),
                chunk_min_tail_seconds=np.float32(
                    self.settings.embedding_chunk_min_tail_seconds
                ),
                aggregation=np.asarray('raw_chunk_embedding_mean_then_l2'),
                short_audio_padding=np.asarray('right_zero_pad'),
            )
            if partial_path is not None and partial_path.is_file():
                partial_path.unlink()
            print(f'[{self.spec.label}] saved test-aligned cache:', cache_path)
            print(
                f'[{self.spec.label}] chunks per file: '
                f'min={int(chunk_count_array.min())}, '
                f'mean={float(chunk_count_array.mean()):.3f}, '
                f'max={int(chunk_count_array.max())}'
            )
        return embedding_array, speaker_array, path_array


# Original cell 9
# ============================================================
# 4. Model-local scoring and adapter methods
# ============================================================

class ScoringAndAdapterMixin:
    env: EnvironmentSettings
    settings: SelectionSettings
    spec: ModelSpec
    trials: Optional[TrialSet]

    @staticmethod
    def _l2_normalize_np(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        norms = np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
        return values / norms

    @staticmethod
    def _fit_zscore(values: np.ndarray, epsilon: float = 1e-5):
        values = np.asarray(values, dtype=np.float32)
        mean = values.mean(axis=0, keepdims=True)
        std = np.maximum(values.std(axis=0, keepdims=True), epsilon)
        return mean, std

    @staticmethod
    def _apply_zscore(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float32) - mean) / std

    def _build_controlled_pairs(self, labels: Sequence[str]):
        rng = np.random.default_rng(self.settings.trial_seed)
        labels_array = np.asarray(labels).astype(str)
        target_pairs: List[Tuple[int, int]] = []
        for speaker in sorted(set(labels_array.tolist())):
            indices = np.where(labels_array == speaker)[0]
            pairs = [
                (int(indices[a]), int(indices[b]))
                for a in range(len(indices) - 1)
                for b in range(a + 1, len(indices))
            ]
            maximum = int(self.settings.eval_max_target_pairs_per_speaker)
            if maximum > 0 and len(pairs) > maximum:
                selected = rng.choice(len(pairs), size=maximum, replace=False)
                pairs = [pairs[int(i)] for i in np.sort(selected)]
            target_pairs.extend(pairs)

        non_target_pairs: List[Tuple[int, int]] = []
        seen = set()
        for i in range(len(labels_array)):
            candidates = np.where(labels_array != labels_array[i])[0]
            if len(candidates) == 0:
                continue
            count = int(self.settings.eval_nontargets_per_anchor)
            if count <= 0 or count >= len(candidates):
                selected = candidates
            else:
                selected = rng.choice(candidates, size=count, replace=False)
            for j_value in selected:
                j = int(j_value)
                pair = (i, j) if i < j else (j, i)
                if pair not in seen:
                    seen.add(pair)
                    non_target_pairs.append(pair)
        return tuple(target_pairs), tuple(non_target_pairs)

    def _ensure_trials(self, eval_labels: Sequence[str], eval_paths: Sequence[str]) -> None:
        labels_tuple = tuple(map(str, eval_labels))
        paths_tuple = tuple(map(str, eval_paths))
        if self.trials is None:
            target_pairs, non_target_pairs = self._build_controlled_pairs(labels_tuple)
            self.trials = TrialSet(
                target_pairs=target_pairs,
                non_target_pairs=non_target_pairs,
                eval_paths=paths_tuple,
                eval_labels=labels_tuple,
            )
            print(f'[{self.spec.label}] target pairs:', len(target_pairs))
            print(f'[{self.spec.label}] non-target pairs:', len(non_target_pairs))
            return
        if paths_tuple != self.trials.eval_paths:
            raise RuntimeError(f'[{self.spec.label}] evaluation path order changed across features.')
        if labels_tuple != self.trials.eval_labels:
            raise RuntimeError(f'[{self.spec.label}] evaluation labels changed across features.')

    def _trial_scores(self, embeddings: np.ndarray):
        if self.trials is None:
            raise RuntimeError('Trials have not been initialized.')
        normalized = self._l2_normalize_np(embeddings)
        scores: List[float] = []
        labels: List[int] = []
        for i, j in self.trials.target_pairs:
            scores.append(float(np.dot(normalized[i], normalized[j])))
            labels.append(1)
        for i, j in self.trials.non_target_pairs:
            scores.append(float(np.dot(normalized[i], normalized[j])))
            labels.append(0)
        return np.asarray(scores, dtype=np.float32), np.asarray(labels, dtype=np.int32)

    @staticmethod
    def _eer_from_scores(scores: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        scores = np.asarray(scores, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int32)
        fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
        fnr = 1.0 - tpr
        index = int(np.nanargmin(np.abs(fpr - fnr)))
        eer = 0.5 * (fpr[index] + fnr[index])
        return {
            'eer_percent': float(100.0 * eer),
            'threshold': float(thresholds[index]),
            'target_pairs': int(labels.sum()),
            'non_target_pairs': int((labels == 0).sum()),
        }

    def _supcon_loss(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        normalized = F.normalize(embeddings, dim=1)
        logits = normalized @ normalized.T / float(self.settings.supcon_temperature)
        labels = labels.view(-1, 1)
        same = labels.eq(labels.T)
        eye = torch.eye(len(normalized), dtype=torch.bool, device=normalized.device)
        positive = same & ~eye
        valid = positive.any(dim=1)
        if not valid.any():
            return normalized.sum() * 0.0
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        exp_logits = torch.exp(logits) * (~eye).float()
        log_probability = logits - torch.log(
            exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12)
        )
        mean_positive = (
            (positive.float() * log_probability).sum(dim=1)
            / positive.float().sum(dim=1).clamp_min(1)
        )
        return -mean_positive[valid].mean()

    @torch.inference_mode()
    def _apply_adapter(self, adapter: nn.Module, embeddings: np.ndarray) -> np.ndarray:
        adapter.eval()
        tensor = torch.as_tensor(
            embeddings,
            dtype=torch.float32,
            device=self.env.device,
        )
        return F.normalize(adapter(tensor), p=2, dim=1).cpu().numpy()

    def _evaluate_adapter_epoch(
        self,
        adapter: nn.Module,
        eval_embeddings: np.ndarray,
        zscore_scores: np.ndarray,
        trial_labels: np.ndarray,
    ) -> Dict[str, Any]:
        adapted = self._apply_adapter(adapter, eval_embeddings)
        adapter_scores, labels = self._trial_scores(adapted)
        if not np.array_equal(labels, trial_labels):
            raise RuntimeError('Adapter and z-score trial labels differ.')
        fusion_scores = (
            self.settings.fusion_alpha * adapter_scores
            + (1.0 - self.settings.fusion_alpha) * zscore_scores
        )
        with torch.inference_mode():
            x = torch.as_tensor(eval_embeddings, dtype=torch.float32, device=self.env.device)
            raw_output = adapter(x)
            residual_ratio = (
                torch.linalg.vector_norm(raw_output - x, dim=1)
                / torch.linalg.vector_norm(x, dim=1).clamp_min(1e-12)
            ).mean().item()
        return {
            'adapter_scores': adapter_scores,
            'fusion_scores': fusion_scores,
            'adapter_eer_percent': self._eer_from_scores(adapter_scores, labels)['eer_percent'],
            'fusion_eer_percent': self._eer_from_scores(fusion_scores, labels)['eer_percent'],
            'score_correlation_with_zscore': float(np.corrcoef(adapter_scores, zscore_scores)[0, 1]),
            'residual_ratio_mean': float(residual_ratio),
            'alpha': float(adapter.alpha.detach().cpu().item()),
        }

    def _adapter_run_is_complete(self, output_dir: Path) -> bool:
        history_path = output_dir / 'history.csv'
        score_path = output_dir / 'scores_all_epochs.npz'
        selected_path = output_dir / 'selected_adapter_epoch.json'
        if not (history_path.is_file() and score_path.is_file() and selected_path.is_file()):
            return False
        history = pd.read_csv(history_path)
        return history['epoch'].astype(int).tolist() == list(range(self.settings.adapter_epochs + 1))

    def _train_adapter_once(
        self,
        feature_name: str,
        output_dir: Path,
        train_embeddings: np.ndarray,
        train_labels: Sequence[str],
        eval_embeddings: np.ndarray,
        zscore_scores: np.ndarray,
        trial_labels: np.ndarray,
    ) -> Dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        if self._adapter_run_is_complete(output_dir) and not self.settings.force_retrain_adapters:
            print(f'[{self.spec.label}/{feature_name}] loaded completed one-time adapter trajectory.')
            history = pd.read_csv(output_dir / 'history.csv')
            with (output_dir / 'selected_adapter_epoch.json').open('r', encoding='utf-8') as handle:
                selected = json.load(handle)
            return {'history': history, 'selected': selected}

        if output_dir.exists() and any(output_dir.iterdir()):
            shutil.rmtree(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        self._seed_everything(self.settings.adapter_seed)
        normalized_train = self._l2_normalize_np(train_embeddings)
        normalized_eval = self._l2_normalize_np(eval_embeddings)
        dataset = EmbeddingDataset(normalized_train, train_labels)
        sampler = PKBatchSampler(
            dataset.y.numpy(),
            p=self.settings.p_speakers,
            k=self.settings.k_utterances,
            batches_per_epoch=self.settings.batches_per_epoch,
            seed=self.settings.adapter_seed,
        )
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=True)

        adapter = WideResidualAdapter(
            dim=self.spec.embedding_dim,
            hidden_dim=2 * self.spec.embedding_dim,
            dropout=self.settings.adapter_dropout,
        ).to(self.env.device)
        optimizer = torch.optim.AdamW(
            adapter.parameters(),
            lr=self.settings.adapter_lr,
            weight_decay=self.settings.adapter_weight_decay,
        )

        history_rows: List[Dict[str, Any]] = []
        adapter_scores_by_epoch: List[np.ndarray] = []
        fusion_scores_by_epoch: List[np.ndarray] = []

        initial_eval = self._evaluate_adapter_epoch(
            adapter, normalized_eval, zscore_scores, trial_labels
        )
        history_rows.append({
            'feature': feature_name,
            'seed': self.settings.adapter_seed,
            'epoch': 0,
            'loss': np.nan,
            'supcon': np.nan,
            'identity': 0.0,
            'adapter_eer_percent': initial_eval['adapter_eer_percent'],
            'fusion_eer_percent': initial_eval['fusion_eer_percent'],
            'score_correlation_with_zscore': initial_eval['score_correlation_with_zscore'],
            'residual_ratio_mean': initial_eval['residual_ratio_mean'],
            'alpha': initial_eval['alpha'],
        })
        adapter_scores_by_epoch.append(initial_eval['adapter_scores'])
        fusion_scores_by_epoch.append(initial_eval['fusion_scores'])
        torch.save(adapter.state_dict(), output_dir / 'adapter_epoch_00.pt')

        for epoch in range(1, self.settings.adapter_epochs + 1):
            adapter.train()
            total_loss = 0.0
            total_supcon = 0.0
            total_identity = 0.0
            total_count = 0
            for base_embeddings, labels in loader:
                base_embeddings = base_embeddings.to(self.env.device, non_blocking=True)
                labels = labels.to(self.env.device, non_blocking=True)
                adapted_embeddings = adapter(base_embeddings)
                loss_supcon = self._supcon_loss(adapted_embeddings, labels)
                loss_identity = F.mse_loss(adapted_embeddings, base_embeddings)
                loss = loss_supcon + self.settings.identity_lambda * loss_identity

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), self.settings.grad_clip)
                optimizer.step()

                batch_size = int(len(base_embeddings))
                total_count += batch_size
                total_loss += float(loss.item()) * batch_size
                total_supcon += float(loss_supcon.item()) * batch_size
                total_identity += float(loss_identity.item()) * batch_size

            evaluation = self._evaluate_adapter_epoch(
                adapter, normalized_eval, zscore_scores, trial_labels
            )
            row = {
                'feature': feature_name,
                'seed': self.settings.adapter_seed,
                'epoch': epoch,
                'loss': total_loss / max(1, total_count),
                'supcon': total_supcon / max(1, total_count),
                'identity': total_identity / max(1, total_count),
                'adapter_eer_percent': evaluation['adapter_eer_percent'],
                'fusion_eer_percent': evaluation['fusion_eer_percent'],
                'score_correlation_with_zscore': evaluation['score_correlation_with_zscore'],
                'residual_ratio_mean': evaluation['residual_ratio_mean'],
                'alpha': evaluation['alpha'],
            }
            history_rows.append(row)
            adapter_scores_by_epoch.append(evaluation['adapter_scores'])
            fusion_scores_by_epoch.append(evaluation['fusion_scores'])
            torch.save(adapter.state_dict(), output_dir / f'adapter_epoch_{epoch:02d}.pt')

            pd.DataFrame(history_rows).to_csv(output_dir / 'history.csv', index=False)
            np.savez_compressed(
                output_dir / 'scores_all_epochs.npz',
                epochs=np.arange(len(history_rows), dtype=np.int32),
                adapter_score_matrix=np.stack(adapter_scores_by_epoch),
                fusion_score_matrix=np.stack(fusion_scores_by_epoch),
                labels=trial_labels,
            )
            print(
                f'[{self.spec.label}/{feature_name}] adapter epoch {epoch}: '
                f"fusion EER={row['fusion_eer_percent']:.4f}%"
            )

        history = pd.DataFrame(history_rows)
        selectable = history[history['epoch'].between(1, self.settings.adapter_epochs)].copy()
        selected_row = selectable.sort_values(
            ['fusion_eer_percent', 'epoch'], ascending=[True, True]
        ).iloc[0]
        selected = {
            'selection_metric': 'fusion_eer_percent',
            'selected_adapter_epoch': int(selected_row['epoch']),
            'selected_fusion_eer_percent': float(selected_row['fusion_eer_percent']),
            'selected_adapter_eer_percent': float(selected_row['adapter_eer_percent']),
            'checkpoint': str(
                output_dir / f"adapter_epoch_{int(selected_row['epoch']):02d}.pt"
            ),
        }
        with (output_dir / 'selected_adapter_epoch.json').open('w', encoding='utf-8') as handle:
            json.dump(selected, handle, ensure_ascii=False, indent=2)
        del adapter, optimizer, loader, sampler, dataset
        gc.collect()
        torch.cuda.empty_cache()
        return {'history': history, 'selected': selected}

    def _run_cached_feature(self, feature_name: str) -> Dict[str, Any]:
        feature_name = feature_name.lower()
        if feature_name not in ('fbank', 'mfcc'):
            raise ValueError(feature_name)
        feature_dir = self.paths.fbank_dir if feature_name == 'fbank' else self.paths.mfcc_dir
        cache_train = self.paths.cache_dir / f'{feature_name}_train_fixed_30s_end_aligned_chunk_mean.npz'
        cache_eval = self.paths.cache_dir / f'{feature_name}_eval_fixed_30s_end_aligned_chunk_mean.npz'

        _, model, feature_extractor, checkpoint_audit = self._build_frontend(
            feature_name, feature_dir / 'frontend'
        )
        for parameter in model.parameters():
            parameter.requires_grad = False
        model.eval()

        train_embeddings, train_labels, train_paths = self._extract_test_aligned_embeddings(
            self.train_csv,
            model,
            feature_extractor,
            cache_train,
            max_paths_per_speaker=0,
        )
        eval_embeddings, eval_labels, eval_paths = self._extract_test_aligned_embeddings(
            self.eval_csv,
            model,
            feature_extractor,
            cache_eval,
            max_paths_per_speaker=self.settings.eval_max_paths_per_speaker,
        )
        self._ensure_trials(eval_labels, eval_paths)

        baseline_scores, trial_labels = self._trial_scores(eval_embeddings)
        train_normalized = self._l2_normalize_np(train_embeddings)
        eval_normalized = self._l2_normalize_np(eval_embeddings)
        zscore_mean, zscore_std = self._fit_zscore(train_normalized)
        zscore_eval = self._l2_normalize_np(
            self._apply_zscore(eval_normalized, zscore_mean, zscore_std)
        )
        zscore_scores, zscore_labels = self._trial_scores(zscore_eval)
        if not np.array_equal(trial_labels, zscore_labels):
            raise RuntimeError('Baseline and z-score trial labels differ.')

        baseline_eer = self._eer_from_scores(
            baseline_scores, trial_labels
        )['eer_percent']
        zscore_eer = self._eer_from_scores(
            zscore_scores, trial_labels
        )['eer_percent']
        print(f'[{self.spec.label}/{feature_name}] baseline EER={baseline_eer:.4f}%')
        print(f'[{self.spec.label}/{feature_name}] z-score EER={zscore_eer:.4f}%')

        adapter_result = self._train_adapter_once(
            feature_name=feature_name,
            output_dir=feature_dir / 'adapter_once_10_epochs',
            train_embeddings=train_normalized,
            train_labels=train_labels,
            eval_embeddings=eval_normalized,
            zscore_scores=zscore_scores,
            trial_labels=trial_labels,
        )

        summary = {
            'feature': feature_name,
            'checkpoint': str(self.checkpoints[feature_name]),
            'checkpoint_audit': checkpoint_audit,
            'train_cache': str(cache_train),
            'eval_cache': str(cache_eval),
            'train_files': int(len(train_paths)),
            'eval_files': int(len(eval_paths)),
            'baseline_eer_percent': float(baseline_eer),
            'zscore_eer_percent': float(zscore_eer),
            **adapter_result['selected'],
        }
        with (feature_dir / 'summary.json').open('w', encoding='utf-8') as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)

        del model, feature_extractor
        gc.collect()
        torch.cuda.empty_cache()
        return summary

# Original cell 13
# ============================================================
# 6. Experiment object
# ============================================================

class EpochSelectionExperiment(ScoringAndAdapterMixin, DataAndModelMixin):
    def __init__(
        self,
        env: EnvironmentSettings,
        settings: SelectionSettings,
        spec: ModelSpec,
    ):
        self.env = env
        self.settings = settings
        self.spec = spec
        self.paths = ExperimentPaths(
            root=env.base / 'exp' / f'speaker50_{spec.slug}_epoch_selection_test_aligned_30s'
        )
        self.train_csv = self.paths.split_dir / 'train_speaker50.csv'
        self.eval_csv = self.paths.split_dir / 'eval_speaker50.csv'
        self.fbank_config_path = self.paths.runtime_config_dir / f'{spec.slug}_fbank.yaml'
        self.afsc_config_path = self.paths.runtime_config_dir / f'{spec.slug}_afsc.yaml'
        self.train_speaker_count = 0
        self.checkpoints: Dict[str, Path] = {}
        self.trials: Optional[TrialSet] = None

    def prepare(self) -> None:
        self._prepare_directories()
        self._prepare_speaker_split()
        self.checkpoints = {
            'mfcc': self._find_pretrained_checkpoint(
                'mfcc', self.spec.pretrained_mfcc_override
            ),
            'fbank': self._find_pretrained_checkpoint(
                'fbank', self.spec.pretrained_fbank_override
            ),
        }
        self._write_runtime_configs()
        print(f'[{self.spec.label}] output root:', self.paths.root)
        for feature_name, checkpoint in self.checkpoints.items():
            print(f'[{self.spec.label}] {feature_name} checkpoint:', checkpoint)

    def run_all(self) -> Dict[str, Any]:
        self.prepare()
        results = {feature: self._run_cached_feature(feature) for feature in ('fbank','mfcc')}
        selected = {feature: int(result['selected_adapter_epoch']) for feature, result in results.items()}
        print('Selected epochs:', selected)
        (self.paths.root/'selected_epochs_paper.json').write_text(json.dumps(selected,indent=2))
        return selected

# Original cell 15
# ============================================================
# 7. Two isolated model objects — assigned once, never repurposed
# ============================================================

RES2NET_EXPERIMENT = EpochSelectionExperiment(
    env=ENVIRONMENT,
    settings=SELECTION,
    spec=MODEL_SPECS['res2net'],
)

XVECTOR_EXPERIMENT = EpochSelectionExperiment(
    env=ENVIRONMENT,
    settings=SELECTION,
    spec=MODEL_SPECS['xvector'],
)

EXPERIMENTS = MappingProxyType({
    'res2net': RES2NET_EXPERIMENT,
    'xvector': XVECTOR_EXPERIMENT,
})

for name, experiment in EXPERIMENTS.items():
    print(name, '->', experiment.paths.root)

RES2NET_SELECTED_EPOCHS = RES2NET_EXPERIMENT.run_all()
gc.collect()
torch.cuda.empty_cache()
XVECTOR_SELECTED_EPOCHS = XVECTOR_EXPERIMENT.run_all()
