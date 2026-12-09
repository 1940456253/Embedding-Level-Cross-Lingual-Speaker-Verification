# Original cell 1
# ============================================================
# 0. Environment, Drive, and resource restoration
# ============================================================

import os
import sys
import json
import math
import random
import shutil
import subprocess
import time
import gc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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

device = torch.device('cuda:0')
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

OUTPUT_ROOT = (
    DRIVE_ROOT
    / 'final_all_dev_mfcc_fbank_afsc_a100_shared_numpy_afsc_crop_features'
)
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
        print("Already restored:", tar_path.name)
        return

    if not tar_path.is_file():
        raise FileNotFoundError(f"Tar file not found: {tar_path}")

    # Drive上のtarを /content へ直接展開する。
    print("Extracting directly from Drive:", tar_path)

    subprocess.run(
        [
            "tar",
            "-xf",
            str(tar_path),
            "-C",
            "/content",
        ],
        check=True,
    )

    missing = [
        str(marker)
        for marker in markers
        if not marker.exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"{tar_path.name} did not create expected paths: {missing}"
        )


restore_tar_from_drive(CODE_TAR, [SITW_ROOT / 'speakerlab'])
restore_tar_from_drive(PRETRAINED_TAR, [SITW_ROOT / 'Pretrained_model'])
restore_tar_from_drive(DEV_NPY_TAR, [DEV_SOURCE_CSV, DEV_NPY_DIR])
restore_tar_from_drive(
    EVAL_SOURCE_TAR,
    [EVAL_FLAC_DIR, EVAL_ENROLL_LIST, EVAL_TRIAL_KEY],
)

eval_flacs = sorted(EVAL_FLAC_DIR.glob('*.flac'))
if len(eval_flacs) != 2883:
    raise RuntimeError(
        f'Expected 2883 Eval FLAC files, found {len(eval_flacs)} in {EVAL_FLAC_DIR}'
    )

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


# Original cell 2
# ============================================================
# 1. Build all-Dev tuning CSV and Eval core-core trials
#    Dev uses existing NPY; Eval uses original FLAC from eval.tar.
# ============================================================

import soundfile as soundfile

SAMPLE_RATE = 16000
DATA_ROOT = Path('/content/data/sitw_final_all_dev_original_eval_flac')
DATA_ROOT.mkdir(parents=True, exist_ok=True)

if not DEV_NPY_DIR.is_dir():
    raise FileNotFoundError(f'Dev NPY directory not restored: {DEV_NPY_DIR}')
if not EVAL_FLAC_DIR.is_dir():
    raise FileNotFoundError(f'Eval FLAC directory not restored: {EVAL_FLAC_DIR}')

# Dev package CSV may contain multiple segment rows per original utterance.
source_dev_df = pd.read_csv(
    DEV_SOURCE_CSV,
    dtype={'spk': str, 'path': str},
)

if not {'spk', 'path'} <= set(source_dev_df.columns):
    raise RuntimeError(
        f'Dev source CSV must contain spk/path columns: {DEV_SOURCE_CSV}'
    )

train_rows = []
missing_dev_npy = []

for row in (
    source_dev_df[['spk', 'path']]
    .drop_duplicates('path')
    .itertuples(index=False)
):
    original_path = Path(str(row.path))
    npy_path = DEV_NPY_DIR / original_path.name

    if not npy_path.is_file():
        missing_dev_npy.append(str(npy_path))
        continue

    train_rows.append({
        'spk': str(row.spk),
        'path': str(npy_path),
        'utt_id': npy_path.stem,
    })

if missing_dev_npy:
    raise FileNotFoundError(
        f'Missing {len(missing_dev_npy)} Dev NPY files. '
        f'First paths: {missing_dev_npy[:20]}'
    )

train_df = (
    pd.DataFrame(train_rows)
    .drop_duplicates('path')
    .reset_index(drop=True)
)

TRAIN_CSV = DATA_ROOT / 'train_all_dev.csv'

train_df[
    ['spk', 'path', 'utt_id']
].to_csv(
    TRAIN_CSV,
    index=False,
)

# Eval FLAC + official core-core protocol.
EVAL_SCP = DATA_ROOT / 'eval_wav_flac.scp'
TRIALS_PATH = DATA_ROOT / 'trials_utt'

eval_flac_files = sorted(EVAL_FLAC_DIR.glob('*.flac'))

if len(eval_flac_files) != 2883:
    raise RuntimeError(
        f'Expected 2883 Eval FLAC files, found {len(eval_flac_files)}'
    )

eval_flac_by_id = {
    path.stem: path
    for path in eval_flac_files
}

if len(eval_flac_by_id) != len(eval_flac_files):
    raise RuntimeError('Duplicate Eval FLAC stems were found.')

EVAL_SCP.write_text(
    '\n'.join(
        f'{utt_id} {path}'
        for utt_id, path in sorted(eval_flac_by_id.items())
    ) + '\n',
    encoding='utf-8',
)

model_to_utt = {}

for line in EVAL_ENROLL_LIST.read_text(
    encoding='utf-8'
).splitlines():
    if not line.strip():
        continue

    model_id, audio_path = line.split(maxsplit=1)
    model_to_utt[model_id] = Path(audio_path).stem

trial_lines = []
required_eval_ids = set()

for line in EVAL_TRIAL_KEY.read_text(
    encoding='utf-8'
).splitlines():
    if not line.strip():
        continue

    model_id, test_audio, label = line.split()

    if model_id not in model_to_utt:
        raise KeyError(f'Enrollment model not found: {model_id}')

    enroll_utt = model_to_utt[model_id]
    test_utt = Path(test_audio).stem

    required_eval_ids.update([enroll_utt, test_utt])

    score_label = (
        'target'
        if label == 'tgt'
        else 'nontarget'
    )

    trial_lines.append(
        f'{enroll_utt} {test_utt} {score_label}'
    )

missing_eval_flac = sorted(
    required_eval_ids - set(eval_flac_by_id)
)

if missing_eval_flac:
    raise FileNotFoundError(
        f'Missing {len(missing_eval_flac)} Eval FLAC files '
        f'required by core-core trials. '
        f'First IDs: {missing_eval_flac[:20]}'
    )

TRIALS_PATH.write_text(
    '\n'.join(trial_lines) + '\n',
    encoding='utf-8',
)

TRIAL_DF = pd.read_csv(
    TRIALS_PATH,
    sep=r'\s+',
    names=['enroll_utt', 'test_utt', 'label'],
)

# Lightweight checks only. Full audio is decoded once in the RAM-building cell.
dev_sample = np.load(
    sorted(DEV_NPY_DIR.glob('*.npy'))[0],
    mmap_mode='r',
)

if (
    dev_sample.ndim not in (1, 2)
    or not np.issubdtype(dev_sample.dtype, np.number)
):
    raise RuntimeError(
        f'Unexpected Dev NPY sample: '
        f'shape={dev_sample.shape}, dtype={dev_sample.dtype}'
    )

print('Dev sample            :', sorted(DEV_NPY_DIR.glob('*.npy'))[0].name, 'shape=', dev_sample.shape, 'dtype=', dev_sample.dtype)

eval_info = soundfile.info(str(eval_flac_files[0]))

if eval_info.frames <= 0 or eval_info.samplerate <= 0:
    raise RuntimeError(
        f'Invalid Eval FLAC: {eval_flac_files[0]}'
    )

print('Final tuning utterances:', len(train_df))
print('Final tuning speakers  :', train_df['spk'].nunique())
print('True test utterances   :', len(eval_flac_files))
print('Core-core trials       :', len(TRIAL_DF))
print(TRIAL_DF['label'].value_counts())

print(
    'Eval sample           :', eval_flac_files[0].name,
    'frames=', eval_info.frames,
    'sample_rate=', eval_info.samplerate,
)


# Original cell 3
# ============================================================
# 2. Fixed final settings and shared-NumPy streaming configuration
# ============================================================

# Best settings selected by the preceding speaker-disjoint development experiment.
FINAL_SEED = 1234
MFCC_ADAPTER_EPOCHS = 4
FBANK_ADAPTER_EPOCHS = 9
AFSC_FILTER_EPOCHS = 0
AFSC_TOTAL_EPOCHS = 10

ADAPTER_HIDDEN_DIM = 384
ADAPTER_DROPOUT = 0.40
ADAPTER_LR = 1e-3
ADAPTER_WEIGHT_DECAY = 1e-4
SUPCON_TEMPERATURE = 0.07
TARGET_IDENTITY_LAMBDA = 0.05
P_SPEAKERS = 8
K_UTTERANCES = 4
BATCHES_PER_EPOCH = 100
GRAD_CLIP = 5.0
FUSION_ALPHA = 0.50

AFSC_FILTER_LR = 3e-2
AFSC_TRAIN_CROP_SECONDS = 3.0
AFSC_PREBUILT_CROP_EPOCHS = 0
if AFSC_PREBUILT_CROP_EPOCHS != AFSC_FILTER_EPOCHS:
    raise ValueError('AFSC_PREBUILT_CROP_EPOCHS must equal AFSC_FILTER_EPOCHS.')

# Bao/Takenawa path-level protocol: non-overlapping 30-s segments.
TRAIN_CHUNK_SECONDS = 30.0
TRAIN_CHUNK_HOP_SECONDS = 30.0
TRAIN_CHUNK_MIN_SECONDS = 2.0
EVAL_AUDIO_MODE = 'fixed_30s_end_aligned_shared_numpy'
TEST_CHUNK_SECONDS = 30.0
TEST_CHUNK_HOP_SECONDS = 30.0
TEST_CHUNK_MIN_SECONDS = 2.0

# Raw audio is held only once as NumPy. No persistent torch waveform tensor is created.
# MFCC/FBank/AFSC 30-s features are streamed batch by batch. Only the AFSC 3-s
# crop features for the two filter-training epochs are precomputed and retained.
# Integer NumPy data are converted per batch to float32 and divided by the exact
# integer dtype scale, matching the original load_audio() behavior.
EVAL_STORAGE_DTYPE = np.int16
FEATURE_BATCH_SIZE_30S = 32
FEATURE_BATCH_SIZE_3S = 128
AFSC_CROP_FEATURE_DTYPE = torch.float32
PRECOMPUTE_AFSC_CROP_FEATURES = True
FEATURE_THREAD_WORKERS = min(16, max(1, os.cpu_count() or 1))
FEATURE_INTRAOP_THREADS = 1
ENABLE_THREADED_FEATURE_FALLBACK = True
torch.set_num_threads(FEATURE_INTRAOP_THREADS)

ENCODER_HOST_BATCH_SIZE = FEATURE_BATCH_SIZE_30S
ENCODER_MODEL_MICROBATCH = 32
EVAL_STAGES_PER_SYSTEM = 2
REUSE_FIXED_FRONTEND_TEST_EMBEDDINGS = True

FORCE_REEXTRACT = False
FORCE_RETRAIN = False
FORCE_RETEST_PRETRAINED = False

MODEL_ROOT = OUTPUT_ROOT / 'models'
CACHE_ROOT = OUTPUT_ROOT / 'cache' / EVAL_AUDIO_MODE
RESULT_ROOT = OUTPUT_ROOT / 'results' / EVAL_AUDIO_MODE
PRETUNE_RESULT_ROOT = RESULT_ROOT / 'pre_finetuning'
POSTTUNE_RESULT_ROOT = RESULT_ROOT / 'post_finetuning'
for directory in [MODEL_ROOT, CACHE_ROOT, RESULT_ROOT, PRETUNE_RESULT_ROOT, POSTTUNE_RESULT_ROOT]:
    directory.mkdir(parents=True, exist_ok=True)

FBANK_CONFIG_PATH = SITW_ROOT / 'egs/cnceleb/sv-ecapa/conf/ecapa_tdnn_runtime_fbank.yaml'
AFSC_CONFIG_PATH = SITW_ROOT / 'egs/cnceleb/sv-ecapa/conf/ecapa_tdnn_runtime_afsc.yaml'

PRETRAINED_FBANK = (
    SITW_ROOT / 'Pretrained_model/ecapa/fbank_ecapa_test_10epoch/'
    'models/CKPT-EPOCH-10-00/embedding_model.ckpt'
)
PRETRAINED_AFSC = (
    SITW_ROOT / 'Pretrained_model/ecapa/afsc_ecapa_test_10epoch/'
    'models/CKPT-EPOCH-10-00/embedding_model.ckpt'
)


def find_pretrained_mfcc_checkpoint():
    candidates = [
        SITW_ROOT / 'Pretrained_model/ecapa/mfcc_ecapa_test_10epoch/models/CKPT-EPOCH-10-00/embedding_model.ckpt',
        SITW_ROOT / 'Pretrained_model/ecapa/ecapa_mfcc_test_10epoch/models/CKPT-EPOCH-10-00/embedding_model.ckpt',
        SITW_ROOT / 'Pretrained_model/ecapa/mfcc_ecapa/models/CKPT-EPOCH-10-00/embedding_model.ckpt',
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(
        p for p in (SITW_ROOT / 'Pretrained_model').rglob('embedding_model.ckpt')
        if 'mfcc' in str(p).lower()
    )
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError('MFCC pretrained checkpoint was not found.')
    print('MFCC checkpoint candidates:')
    for path in matches:
        print(' ', path)
    raise RuntimeError('Multiple MFCC checkpoints were found; specify one explicitly.')


PRETRAINED_MFCC = find_pretrained_mfcc_checkpoint()


def write_runtime_config(config_path, model_type):
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)

    if model_type == 'fbank':
        feature_block = '''feature_extractor:
  obj: speakerlab.process.processor.FBank
  args:
    n_mels: <fbank_dim>
    sample_rate: <sample_rate>
    mean_nor: True
'''
        embedding_block = '''embedding_model:
  obj: speakerlab.models.ecapa_tdnn.ECAPA_TDNN.ECAPA_TDNN
  args:
    input_size: <fbank_dim>
    lin_neurons: <embedding_size>
    channels: [1024, 1024, 1024, 1024, 3072]
'''
    elif model_type == 'afsc':
        feature_block = '''feature_extractor:
  obj: speakerlab.process.processor.SpecExtractor
  args:
    sample_rate: <sample_rate>
    mean_nor: False
'''
        embedding_block = '''embedding_model:
  obj: speakerlab.models.afsc_ecapa.AFSC_ECAPA
  args:
    spec_dim: 257
    n_mels: <fbank_dim>
    mean_nor: True
    lin_neurons: <embedding_size>
    channels: [1024, 1024, 1024, 1024, 3072]
'''
    else:
        raise ValueError(model_type)

    text = f'''# Auto-generated final-evaluation runtime config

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
'''
    config_path.write_text(text, encoding='utf-8')
    print('Wrote:', config_path)


if not FBANK_CONFIG_PATH.exists():
    write_runtime_config(FBANK_CONFIG_PATH, 'fbank')

for required in [TRAIN_CSV, EVAL_SCP, TRIALS_PATH, PRETRAINED_MFCC, PRETRAINED_FBANK]:
    assert Path(required).exists(), required

# Keep self-contained copies of the three frozen source checkpoints on Drive.
DRIVE_BASE_CKPT_DIR = MODEL_ROOT / 'base_checkpoints'
DRIVE_BASE_CKPT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_PRETRAINED_MFCC = DRIVE_BASE_CKPT_DIR / 'mfcc_embedding_model.ckpt'
DRIVE_PRETRAINED_FBANK = DRIVE_BASE_CKPT_DIR / 'fbank_embedding_model.ckpt'
DRIVE_PRETRAINED_AFSC = DRIVE_BASE_CKPT_DIR / 'afsc_embedding_model.ckpt'
for source, destination in [
    (PRETRAINED_MFCC, DRIVE_PRETRAINED_MFCC),
    (PRETRAINED_FBANK, DRIVE_PRETRAINED_FBANK),
]:
    if not destination.exists():
        shutil.copy2(source, destination)
        print('Copied base checkpoint to Drive:', destination)
    else:
        print('Drive base checkpoint exists:', destination)

SETTINGS = {
    'final_seed': FINAL_SEED,
    'mfcc_adapter_epochs': MFCC_ADAPTER_EPOCHS,
    'fbank_adapter_epochs': FBANK_ADAPTER_EPOCHS,
    'afsc_filter_epochs': AFSC_FILTER_EPOCHS,
    'afsc_total_epochs': AFSC_TOTAL_EPOCHS,
    'afsc_prebuilt_crop_epochs': AFSC_PREBUILT_CROP_EPOCHS,
    'adapter_hidden_dim': ADAPTER_HIDDEN_DIM,
    'adapter_dropout': ADAPTER_DROPOUT,
    'fusion_alpha': FUSION_ALPHA,
    'train_chunk_seconds': TRAIN_CHUNK_SECONDS,
    'train_chunk_hop_seconds': TRAIN_CHUNK_HOP_SECONDS,
    'train_chunk_min_seconds': TRAIN_CHUNK_MIN_SECONDS,
    'eval_audio_mode': EVAL_AUDIO_MODE,
    'test_chunk_seconds': TEST_CHUNK_SECONDS,
    'test_chunk_hop_seconds': TEST_CHUNK_HOP_SECONDS,
    'test_chunk_min_seconds': TEST_CHUNK_MIN_SECONDS,
    'eval_source': 'original_flac_from_eval_tar',
    'eval_storage_dtype': str(np.dtype(EVAL_STORAGE_DTYPE)),
    'feature_thread_workers': FEATURE_THREAD_WORKERS,
    'shared_raw_storage': 'numpy_only',
    'feature_batch_size_30s': FEATURE_BATCH_SIZE_30S,
    'feature_batch_size_3s': FEATURE_BATCH_SIZE_3S,
    'precompute_afsc_crop_features': PRECOMPUTE_AFSC_CROP_FEATURES,
    'afsc_crop_feature_dtype': str(AFSC_CROP_FEATURE_DTYPE),
    'encoder_host_batch_size': ENCODER_HOST_BATCH_SIZE,
    'encoder_model_microbatch': ENCODER_MODEL_MICROBATCH,
    'eval_stages_per_system': EVAL_STAGES_PER_SYSTEM,
    'reuse_fixed_frontend_test_embeddings': REUSE_FIXED_FRONTEND_TEST_EMBEDDINGS,
}
(OUTPUT_ROOT / 'final_settings.json').write_text(json.dumps(SETTINGS, indent=2), encoding='utf-8')
print(json.dumps(SETTINGS, indent=2))


# Original cell 4
def safe_torch_load(path, map_location='cpu'):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def strip_checkpoint_key(key):
    prefixes = ('module.', 'embedding_model.', 'model.0.', '0.')
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
    return key


def load_embedding_checkpoint(model, checkpoint_path, min_coverage=0.95):
    checkpoint = safe_torch_load(checkpoint_path, map_location='cpu')
    if isinstance(checkpoint, dict):
        for key in ('state_dict', 'model', 'embedding_model'):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise TypeError(f'Unsupported checkpoint type: {type(checkpoint)}')

    model_state = model.state_dict()
    loadable = {}
    skipped = []
    for original_key, value in checkpoint.items():
        key = strip_checkpoint_key(original_key)
        lower_key = key.lower()
        if any(word in lower_key for word in ('classifier', 'loss', 'margin', 'aam')):
            skipped.append(original_key)
            continue
        if key in model_state and hasattr(value, 'shape') and model_state[key].shape == value.shape:
            loadable[key] = value
        else:
            skipped.append(original_key)

    missing, unexpected = model.load_state_dict(loadable, strict=False)
    coverage = len(loadable) / max(1, len(model_state))
    print('Loaded:', checkpoint_path)
    print('parameter-key coverage:', f'{100.0 * coverage:.2f}%')
    print('missing:', len(missing), 'unexpected:', len(unexpected), 'skipped:', len(skipped))
    if coverage < float(min_coverage):
        raise RuntimeError(f'Too few pretrained parameters loaded: {coverage:.3f}')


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


def _config_and_checkpoint(model_type):
    model_type = str(model_type).lower()
    if model_type == 'mfcc':
        return FBANK_CONFIG_PATH, PRETRAINED_MFCC
    if model_type == 'fbank':
        return FBANK_CONFIG_PATH, PRETRAINED_FBANK
    if model_type == 'afsc':
        return AFSC_CONFIG_PATH, PRETRAINED_AFSC
    raise ValueError(model_type)


def build_feature_extractor_only(model_type, exp_dir):
    model_type = str(model_type).lower()
    config_path, _ = _config_and_checkpoint(model_type)
    exp_dir = Path(exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    config = build_config(
        str(config_path),
        ['--data', str(TRAIN_CSV), '--exp_dir', str(exp_dir)],
        True,
    )
    if model_type == 'mfcc':
        feature_extractor = KaldiMFCC(80, 80, SAMPLE_RATE, True)
    else:
        feature_extractor = build('feature_extractor', config)
    return config, feature_extractor


def build_pretrained_frontend(model_type, exp_dir):
    model_type = str(model_type).lower()
    _, checkpoint_path = _config_and_checkpoint(model_type)
    config, feature_extractor = build_feature_extractor_only(model_type, exp_dir)
    model = build('embedding_model', config)
    load_embedding_checkpoint(model, checkpoint_path)
    model = model.to(device).eval()
    return config, model, feature_extractor


def _mono_numpy_view(array, path):
    array = np.asarray(array)
    if array.ndim == 1:
        mono = array
    elif array.ndim == 2:
        if array.shape[0] > array.shape[1] and array.shape[1] <= 8:
            mono = array[:, 0]
        else:
            mono = array[0]
    else:
        raise RuntimeError(f'Unsupported waveform shape {array.shape}: {path}')
    if mono.size == 0:
        raise RuntimeError(f'Empty waveform: {path}')
    return np.ascontiguousarray(mono)


def original_input_float_np(array):
    """Match the original notebook's NPY -> float32 waveform conversion."""
    array = np.asarray(array)
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        scale = float(max(abs(int(info.min)), abs(int(info.max))))
        return array.astype(np.float32) / max(scale, 1.0)
    if np.issubdtype(array.dtype, np.floating):
        return array.astype(np.float32, copy=False)
    raise RuntimeError(f'Unsupported waveform dtype: {array.dtype}')


def load_dev_waveform_for_storage(path, storage_dtype):
    path = Path(path)
    raw = np.load(path, allow_pickle=False)
    mono = _mono_numpy_view(raw, path)
    storage_dtype = np.dtype(storage_dtype)
    if np.issubdtype(storage_dtype, np.floating):
        result = original_input_float_np(mono).astype(storage_dtype, copy=False)
    else:
        if mono.dtype != storage_dtype:
            raise RuntimeError(
                f'Dev dtype changed while loading: expected {storage_dtype}, '
                f'got {mono.dtype} in {path}'
            )
        result = mono
    result = np.ascontiguousarray(result)
    del raw, mono
    return result


def load_eval_flac_int16(path, sample_rate=SAMPLE_RATE):
    """Decode each Eval FLAC once and reproduce the preparation notebook's int16 path."""
    waveform, source_rate = torchaudio.load(str(path))
    waveform = waveform[:1]
    if int(source_rate) != int(sample_rate):
        waveform = torchaudio.functional.resample(
            waveform, int(source_rate), int(sample_rate)
        )
    mono = waveform.squeeze(0).cpu().numpy()
    result = np.clip(mono * 32767.0, -32768, 32767).astype(np.int16)
    del waveform, mono
    return np.ascontiguousarray(result)


def audio_num_mono_samples(path):
    path = Path(path)
    if path.suffix.lower() == '.npy':
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        if array.ndim == 1:
            return int(array.shape[0])
        if array.ndim == 2:
            if array.shape[0] > array.shape[1] and array.shape[1] <= 8:
                return int(array.shape[0])
            return int(array.shape[1])
        raise RuntimeError(f'Unsupported NPY shape {array.shape}: {path}')
    info = soundfile.info(str(path))
    if info.frames <= 0 or info.samplerate <= 0:
        raise RuntimeError(f'Invalid audio metadata: {path}')
    if int(info.samplerate) == int(SAMPLE_RATE):
        return int(info.frames)
    return int(round(info.frames * SAMPLE_RATE / info.samplerate))


def fixed_chunk_layout(total, chunk_samples, hop_samples, min_tail_samples):
    total = int(total)
    chunk_samples = int(chunk_samples)
    hop_samples = int(hop_samples)
    min_tail_samples = int(min_tail_samples)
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


def crop_or_repeat_np(waveform, target_length, seed):
    waveform = np.asarray(waveform)
    total = int(waveform.shape[0])
    target_length = int(target_length)
    if total <= 0:
        raise RuntimeError('Empty waveform')
    if total < target_length:
        repeats = (target_length + total - 1) // total
        return np.tile(waveform, repeats)[:target_length].copy()
    if total == target_length:
        return waveform.copy()
    rng = np.random.default_rng(int(seed))
    start = int(rng.integers(0, total - target_length + 1))
    return waveform[start:start + target_length].copy()


def unique_path_table(csv_path):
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
    return table.reset_index(drop=True)


def read_eval_scp(path):
    data = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            utt_id, audio_path = line.split(maxsplit=1)
            data.append((utt_id, audio_path))
    return data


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
        raise RuntimeError(
            f'Not a batched feature tensor: shape={tuple(feature.shape)}, batch={batch_size}'
        )
    return feature.contiguous()


RAM_AUDIO_NP = None
_FEATURE_MODE_BY_CLASS = {}
FEATURE_EXECUTOR = ThreadPoolExecutor(max_workers=FEATURE_THREAD_WORKERS)


def numpy_audio_batch_to_float_tensor(batch_np):
    """Zero-copy NumPy->Torch view first; dtype conversion is batch-local only."""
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
    raise RuntimeError(f'Unsupported NumPy waveform dtype: {batch_np.dtype}')


def _extract_one_feature(args):
    waveform, feature_extractor = args
    return normalize_feature_shape(feature_extractor(waveform.unsqueeze(0)))


def extract_feature_batch(waveforms_float, feature_extractor):
    if waveforms_float.ndim != 2 or waveforms_float.dtype != torch.float32:
        raise RuntimeError(
            f'Expected float32 [batch, samples], got '
            f'{tuple(waveforms_float.shape)} {waveforms_float.dtype}'
        )
    waveforms_float = waveforms_float.cpu()
    class_key = (
        feature_extractor.__class__.__module__,
        feature_extractor.__class__.__qualname__,
    )
    mode = _FEATURE_MODE_BY_CLASS.get(class_key)
    if mode is None:
        mode = 'threaded'
        if not isinstance(feature_extractor, KaldiMFCC) and len(waveforms_float) >= 2:
            probe = waveforms_float[:2]
            try:
                native = normalize_batched_feature_shape(
                    feature_extractor(probe), len(probe)
                )
                singles = torch.stack([
                    normalize_feature_shape(feature_extractor(w.unsqueeze(0)))
                    for w in probe
                ])
                if native.shape == singles.shape and torch.allclose(
                    native, singles, rtol=1e-4, atol=1e-4
                ):
                    mode = 'native'
            except Exception as exc:
                print('Native batch feature probe failed; using threaded singles:', repr(exc))
        _FEATURE_MODE_BY_CLASS[class_key] = mode
        print('Feature mode:', class_key, '->', mode)

    if mode == 'native':
        return normalize_batched_feature_shape(
            feature_extractor(waveforms_float), len(waveforms_float)
        )

    if ENABLE_THREADED_FEATURE_FALLBACK and FEATURE_THREAD_WORKERS > 1:
        results = list(FEATURE_EXECUTOR.map(
            _extract_one_feature,
            [(waveform, feature_extractor) for waveform in waveforms_float],
        ))
    else:
        results = [
            normalize_feature_shape(feature_extractor(waveform.unsqueeze(0)))
            for waveform in waveforms_float
        ]
    frame_counts = {int(feature.shape[0]) for feature in results}
    feature_dims = {int(feature.shape[1]) for feature in results}
    if len(frame_counts) != 1 or len(feature_dims) != 1:
        raise RuntimeError(
            f'Nonuniform features: frames={frame_counts}, dims={feature_dims}'
        )
    return torch.stack(results, dim=0).contiguous()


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


def numpy_gib(array):
    if array is None:
        return 0.0
    return np.asarray(array).nbytes / (1024 ** 3)


def ensure_ram_capacity(required_bytes, label, reserve_fraction=0.05):
    available = available_ram_bytes()
    required_bytes = int(required_bytes)
    if available:
        print(
            f'{label}: requires {required_bytes / (1024 ** 3):.2f} GiB; '
            f'currently available {available / (1024 ** 3):.2f} GiB'
        )
        if required_bytes > available * (1.0 - float(reserve_fraction)):
            raise MemoryError(
                f'Insufficient host RAM for {label}: need '
                f'{required_bytes / (1024 ** 3):.2f} GiB, available '
                f'{available / (1024 ** 3):.2f} GiB.'
            )


def canonical_model_type(name):
    lower = str(name).lower()
    for model_type in ('mfcc', 'fbank', 'afsc'):
        if model_type in lower:
            return model_type
    raise ValueError(f'Cannot infer model type from {name!r}')


@torch.no_grad()
def model_forward_with_oom_fallback(model, features, initial_microbatch):
    outputs = []
    start = 0
    microbatch = min(int(initial_microbatch), len(features))
    while start < len(features):
        end = min(start + microbatch, len(features))
        try:
            gpu_batch = features[start:end].to(
                device=device, dtype=torch.float32, non_blocking=False
            )
            output = model(gpu_batch)
            if isinstance(output, (tuple, list)):
                output = output[0]
            output = output.reshape(output.shape[0], -1)
            if output.shape[1] != 192:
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
def embeddings_from_shared_numpy(
    split,
    model,
    feature_extractor,
    description,
    feature_batch_size=FEATURE_BATCH_SIZE_30S,
    initial_microbatch=ENCODER_MODEL_MICROBATCH,
):
    if RAM_AUDIO_NP is None:
        raise RuntimeError('RAM_AUDIO_NP has not been built.')
    payload = RAM_AUDIO_NP[split]
    audio_np = payload['x']
    utterance_indices = np.asarray(payload['utterance_indices'], dtype=np.int64)
    num_utterances = int(payload['num_utterances'])
    if len(audio_np) != len(utterance_indices):
        raise RuntimeError(f'{split} audio/index length mismatch.')

    sums = torch.zeros((num_utterances, 192), dtype=torch.float64)
    counts = torch.zeros(num_utterances, dtype=torch.int64)
    actual_microbatch = int(initial_microbatch)
    model.eval()

    for start in tqdm(
        range(0, len(audio_np), int(feature_batch_size)),
        desc=description,
    ):
        end = min(start + int(feature_batch_size), len(audio_np))
        waveforms = numpy_audio_batch_to_float_tensor(audio_np[start:end])
        features = extract_feature_batch(waveforms, feature_extractor)
        batch_embeddings, actual_microbatch = model_forward_with_oom_fallback(
            model, features, actual_microbatch
        )
        idx = torch.from_numpy(utterance_indices[start:end])
        sums.index_add_(0, idx, batch_embeddings.double())
        counts.index_add_(0, idx, torch.ones_like(idx, dtype=torch.int64))
        del waveforms, features, batch_embeddings, idx

    if (counts == 0).any():
        missing = torch.where(counts == 0)[0].tolist()[:20]
        raise RuntimeError(f'Utterances without segments: {missing}')
    utterance_embeddings = (sums / counts[:, None]).float().numpy()
    return l2_normalize_np(utterance_embeddings)


def extract_dev_embeddings(model_type, model, feature_extractor, cache_path):
    cache_path = Path(cache_path)
    if cache_path.exists() and not FORCE_REEXTRACT:
        with np.load(cache_path, allow_pickle=True) as payload:
            embs = payload['embs'].copy()
            spks = payload['spks'].copy()
            paths = payload['paths'].copy()
        print('Loaded cache:', cache_path)
        return embs, spks, paths
    embeddings = embeddings_from_shared_numpy(
        'dev', model, feature_extractor,
        f'{model_type} Dev 30-s streaming embeddings',
    )
    speakers = RAM_AUDIO_NP['dev']['utterance_speaker_labels'].copy()
    paths = RAM_AUDIO_NP['dev']['utterance_paths'].copy()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, embs=embeddings, spks=speakers, paths=paths)
    print('Saved cache:', cache_path)
    return embeddings, speakers, paths


def extract_test_embeddings(system_name, model, feature_extractor, cache_path):
    cache_path = Path(cache_path)
    if cache_path.exists() and not FORCE_REEXTRACT:
        with np.load(cache_path, allow_pickle=False) as payload:
            embs = payload['embs'].copy()
            utt_ids = payload['utt_ids'].astype(str)
        print('Loaded fixed-30-s shared-NumPy test cache:', cache_path)
        return embs, utt_ids
    embeddings = embeddings_from_shared_numpy(
        'eval', model, feature_extractor,
        f'{system_name} Eval 30-s streaming embeddings',
    )
    utt_ids = RAM_AUDIO_NP['eval']['utt_ids'].copy()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        embs=embeddings,
        utt_ids=utt_ids,
        chunk_seconds=np.float32(TEST_CHUNK_SECONDS),
        chunk_hop_seconds=np.float32(TEST_CHUNK_HOP_SECONDS),
        chunk_min_seconds=np.float32(TEST_CHUNK_MIN_SECONDS),
    )
    print('Saved fixed-30-s shared-NumPy test cache:', cache_path)
    return embeddings, utt_ids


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
    missing = sorted(
        (set(trial_df['enroll_utt']) | set(trial_df['test_utt'])) - set(utt_to_index)
    )
    if missing:
        raise RuntimeError(f'Missing trial utterances: {missing[:10]}')
    enroll_idx = np.fromiter(
        (utt_to_index[u] for u in trial_df['enroll_utt']), dtype=np.int64
    )
    test_idx = np.fromiter(
        (utt_to_index[u] for u in trial_df['test_utt']), dtype=np.int64
    )
    scores = np.sum(z[enroll_idx] * z[test_idx], axis=1).astype(np.float32)
    labels = (trial_df['label'].to_numpy() == 'target').astype(np.int32)
    return scores, labels


def eer_from_scores(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {
        'eer_percent': float(50.0 * (fpr[idx] + fnr[idx])),
        'threshold': float(thresholds[idx]),
        'target_trials': int(labels.sum()),
        'nontarget_trials': int((labels == 0).sum()),
    }


def min_dcf_from_scores(scores, labels, p_target=0.01, c_miss=1.0, c_fa=1.0):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    dcf = c_miss * p_target * fnr + c_fa * (1.0 - p_target) * fpr
    normalizer = min(c_miss * p_target, c_fa * (1.0 - p_target))
    return float(np.min(dcf) / max(normalizer, 1e-12))


def metrics_from_scores(scores, labels):
    result = eer_from_scores(scores, labels)
    result['minDCF_p0.01'] = min_dcf_from_scores(scores, labels, p_target=0.01)
    return result


# Original cell 5
# ============================================================
# 4. Build one shared NumPy raw-audio store
# ============================================================


def choose_dev_storage_dtype(dev_table):
    dtypes = []
    for path in tqdm(dev_table['path'], desc='Auditing Dev NPY dtypes'):
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        dtypes.append(np.dtype(array.dtype))
    unique = sorted(set(dtypes), key=str)
    print('Dev source dtypes:', [str(dtype) for dtype in unique])
    if len(unique) == 1 and np.issubdtype(unique[0], np.integer):
        return unique[0], 'preserve_integer'
    if all(np.issubdtype(dtype, np.floating) for dtype in unique):
        return np.dtype(np.float32), 'float32'
    # Mixed integer/float sources are normalized exactly as the original loader
    # and stored as float32. This avoids silent int16 quantization.
    return np.dtype(np.float32), 'normalized_float32'


def build_shared_numpy_audio():
    dev_table = unique_path_table(TRAIN_CSV)
    eval_entries = read_eval_scp(EVAL_SCP)
    speakers = sorted(dev_table['spk'].astype(str).unique())
    speaker_to_id = {speaker: index for index, speaker in enumerate(speakers)}

    train_chunk = int(round(TRAIN_CHUNK_SECONDS * SAMPLE_RATE))
    train_hop = int(round(TRAIN_CHUNK_HOP_SECONDS * SAMPLE_RATE))
    train_min_tail = int(round(TRAIN_CHUNK_MIN_SECONDS * SAMPLE_RATE))
    eval_chunk = int(round(TEST_CHUNK_SECONDS * SAMPLE_RATE))
    eval_hop = int(round(TEST_CHUNK_HOP_SECONDS * SAMPLE_RATE))
    eval_min_tail = int(round(TEST_CHUNK_MIN_SECONDS * SAMPLE_RATE))
    crop_samples = int(round(AFSC_TRAIN_CROP_SECONDS * SAMPLE_RATE))

    dev_storage_dtype, dev_storage_mode = choose_dev_storage_dtype(dev_table)
    print('Dev RAM storage dtype:', dev_storage_dtype, 'mode:', dev_storage_mode)
    print('Eval RAM storage dtype:', np.dtype(EVAL_STORAGE_DTYPE))

    dev_layouts = []
    dev_total_chunks = 0
    for row in tqdm(
        dev_table.itertuples(index=False),
        total=len(dev_table),
        desc='Indexing Dev 30-s chunks',
    ):
        layout = fixed_chunk_layout(
            audio_num_mono_samples(row.path), train_chunk, train_hop, train_min_tail
        )
        dev_layouts.append(layout)
        dev_total_chunks += len(layout)

    eval_layouts = []
    eval_total_chunks = 0
    for _, path in tqdm(eval_entries, desc='Indexing Eval 30-s chunks'):
        layout = fixed_chunk_layout(
            audio_num_mono_samples(path), eval_chunk, eval_hop, eval_min_tail
        )
        eval_layouts.append(layout)
        eval_total_chunks += len(layout)

    required = (
        dev_total_chunks * train_chunk * dev_storage_dtype.itemsize
        + eval_total_chunks * eval_chunk * np.dtype(EVAL_STORAGE_DTYPE).itemsize
        + AFSC_PREBUILT_CROP_EPOCHS * len(dev_table) * crop_samples
          * dev_storage_dtype.itemsize
    )
    ensure_ram_capacity(required, 'shared NumPy raw-audio arrays')

    dev_x = np.empty((dev_total_chunks, train_chunk), dtype=dev_storage_dtype)
    eval_x = np.empty((eval_total_chunks, eval_chunk), dtype=EVAL_STORAGE_DTYPE)
    afsc_crop_x = np.empty(
        (AFSC_PREBUILT_CROP_EPOCHS, len(dev_table), crop_samples),
        dtype=dev_storage_dtype,
    )
    dev_utterance_indices = np.empty(dev_total_chunks, dtype=np.int64)
    eval_utterance_indices = np.empty(eval_total_chunks, dtype=np.int64)
    utterance_speaker_ids = np.empty(len(dev_table), dtype=np.int64)

    dev_cursor = 0
    for utt_index, row in enumerate(tqdm(
        dev_table.itertuples(index=False),
        total=len(dev_table),
        desc='Reading each Dev NPY once',
    )):
        waveform = load_dev_waveform_for_storage(row.path, dev_storage_dtype)
        speaker_id = int(speaker_to_id[str(row.spk)])
        utterance_speaker_ids[utt_index] = speaker_id

        for start, pad_short in dev_layouts[utt_index]:
            available = min(train_chunk, max(0, len(waveform) - start))
            if available > 0:
                dev_x[dev_cursor, :available] = waveform[start:start + available]
            if available < train_chunk:
                dev_x[dev_cursor, available:] = 0
            if not pad_short and available != train_chunk:
                raise RuntimeError(f'Bad Dev segment length for {row.path}: {available}')
            dev_utterance_indices[dev_cursor] = utt_index
            dev_cursor += 1

        for epoch_index in range(AFSC_PREBUILT_CROP_EPOCHS):
            epoch = epoch_index + 1
            crop_seed = FINAL_SEED + 1000003 * epoch + 9176 * int(utt_index)
            afsc_crop_x[epoch_index, utt_index] = crop_or_repeat_np(
                waveform, crop_samples, crop_seed
            )
        del waveform

    eval_cursor = 0
    for utt_index, (utt_id, path) in enumerate(tqdm(
        eval_entries, desc='Reading each Eval FLAC once'
    )):
        waveform = load_eval_flac_int16(path)
        for start, pad_short in eval_layouts[utt_index]:
            available = min(eval_chunk, max(0, len(waveform) - start))
            if available > 0:
                eval_x[eval_cursor, :available] = waveform[start:start + available]
            if available < eval_chunk:
                eval_x[eval_cursor, available:] = 0
            if not pad_short and available != eval_chunk:
                raise RuntimeError(f'Bad Eval segment length for {path}: {available}')
            eval_utterance_indices[eval_cursor] = utt_index
            eval_cursor += 1
        del waveform

    if dev_cursor != dev_total_chunks or eval_cursor != eval_total_chunks:
        raise RuntimeError(
            f'RAM fill mismatch: Dev {dev_cursor}/{dev_total_chunks}, '
            f'Eval {eval_cursor}/{eval_total_chunks}'
        )

    bundle = {
        'dev': {
            'x': dev_x,
            'utterance_indices': dev_utterance_indices,
            'num_utterances': len(dev_table),
            'utterance_paths': dev_table['path'].astype(str).to_numpy(),
            'utterance_speaker_labels': dev_table['spk'].astype(str).to_numpy(),
            'utterance_speaker_ids': utterance_speaker_ids,
            'storage_dtype': str(dev_storage_dtype),
            'storage_mode': dev_storage_mode,
        },
        'eval': {
            'x': eval_x,
            'utterance_indices': eval_utterance_indices,
            'num_utterances': len(eval_entries),
            'utt_ids': np.asarray([utt_id for utt_id, _ in eval_entries]),
            'paths': np.asarray([path for _, path in eval_entries]),
            'storage_dtype': str(np.dtype(EVAL_STORAGE_DTYPE)),
        },
        'afsc_crops': {
            'x': afsc_crop_x,
            'speaker_ids': utterance_speaker_ids.copy(),
            'num_utterances': len(dev_table),
            'storage_dtype': str(dev_storage_dtype),
            'raw_shape': tuple(afsc_crop_x.shape),
            'raw_dtype': str(afsc_crop_x.dtype),
            'raw_gib': float(numpy_gib(afsc_crop_x)),
            'released_after_feature_precompute': False,
        },
    }

    print('Shared Dev NumPy x :', dev_x.shape, dev_x.dtype, f'{numpy_gib(dev_x):.2f} GiB')
    print('Shared Eval NumPy x:', eval_x.shape, eval_x.dtype, f'{numpy_gib(eval_x):.2f} GiB')
    print('AFSC crop NumPy x  :', afsc_crop_x.shape, afsc_crop_x.dtype, f'{numpy_gib(afsc_crop_x):.2f} GiB')
    print('No persistent torch waveform tensor was created.')
    return bundle


RAM_AUDIO_NP = build_shared_numpy_audio()
print('Available host RAM after shared NumPy loading:', available_ram_bytes() / (1024 ** 3), 'GiB')


# Original cell 6
# ============================================================
# 4. Wide Residual Adapter and final-training utilities
# ============================================================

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
            selected_labels = rng.choice(labels, self.p, replace=False)
            batch = []
            for label in selected_labels:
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


def train_adapter_epoch(adapter, loader, optimizer):
    adapter.train()
    totals = {'loss': 0.0, 'supcon': 0.0, 'identity': 0.0, 'count': 0}
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        output = adapter(x)
        loss_supcon = supcon_loss(output, y, SUPCON_TEMPERATURE)
        loss_identity = F.mse_loss(output, x)
        loss = loss_supcon + TARGET_IDENTITY_LAMBDA * loss_identity
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), GRAD_CLIP)
        optimizer.step()
        n = len(x)
        totals['count'] += n
        totals['loss'] += float(loss.item()) * n
        totals['supcon'] += float(loss_supcon.item()) * n
        totals['identity'] += float(loss_identity.item()) * n
    return {k: (v / totals['count'] if k != 'count' else v) for k, v in totals.items()}


def train_final_adapter_system(
    system_name,
    train_embeddings,
    train_labels,
    epochs,
    base_checkpoint,
    seed=FINAL_SEED,
):
    """Train exactly one final adapter with the predeclared common seed."""
    system_dir = MODEL_ROOT / system_name
    system_dir.mkdir(parents=True, exist_ok=True)
    z_mu, z_sd = fit_zscore(train_embeddings)
    normalized_train = l2_normalize_np(train_embeddings)

    seed = int(seed)
    seed_dir = system_dir / f'seed_{seed}'
    seed_dir.mkdir(parents=True, exist_ok=True)
    final_bundle = seed_dir / 'final_bundle.pt'
    if final_bundle.exists() and not FORCE_RETRAIN:
        print('Loaded completed final bundle:', final_bundle)
        return final_bundle
    if seed_dir.exists() and FORCE_RETRAIN:
        shutil.rmtree(seed_dir)
        seed_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    dataset = EmbeddingDataset(normalized_train, train_labels)
    sampler = PKBatchSampler(
        dataset.y.numpy(), P_SPEAKERS, K_UTTERANCES, BATCHES_PER_EPOCH, seed=seed
    )
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=True)
    adapter = WideResidualAdapter(
        dim=normalized_train.shape[1],
        hidden_dim=ADAPTER_HIDDEN_DIM,
        dropout=ADAPTER_DROPOUT,
    ).to(device)
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=ADAPTER_LR, weight_decay=ADAPTER_WEIGHT_DECAY
    )

    history = []
    for epoch in range(1, int(epochs) + 1):
        stats = train_adapter_epoch(adapter, loader, optimizer)
        row = {
            'system': system_name, 'seed': seed, 'epoch': epoch, **stats,
            'alpha': float(adapter.alpha.detach().cpu().item()),
        }
        history.append(row)
        print(row)
        torch.save(
            {
                'system': system_name,
                'seed': seed,
                'epoch': epoch,
                'adapter_state_dict': {
                    k: v.detach().cpu() for k, v in adapter.state_dict().items()
                },
            },
            seed_dir / f'adapter_epoch_{epoch:02d}.pt',
        )
        pd.DataFrame(history).to_csv(seed_dir / 'training_history.csv', index=False)

    torch.save(
        {
            'system': system_name,
            'seed': seed,
            'epochs': int(epochs),
            'base_checkpoint': str(base_checkpoint),
            'adapter_hidden_dim': ADAPTER_HIDDEN_DIM,
            'adapter_dropout': ADAPTER_DROPOUT,
            'adapter_state_dict': {
                k: v.detach().cpu() for k, v in adapter.state_dict().items()
            },
            'z_mu': torch.from_numpy(z_mu),
            'z_sd': torch.from_numpy(z_sd),
            'train_utterances': int(len(train_embeddings)),
            'train_speakers': int(len(set(map(str, train_labels)))),
        },
        final_bundle,
    )
    print('Saved final bundle:', final_bundle)
    del adapter, dataset, loader
    torch.cuda.empty_cache()
    return final_bundle

def load_adapter_bundle(path):
    bundle = safe_torch_load(path, map_location='cpu')
    adapter = WideResidualAdapter(
        dim=192,
        hidden_dim=int(bundle['adapter_hidden_dim']),
        dropout=float(bundle['adapter_dropout']),
    ).to(device)
    adapter.load_state_dict(bundle['adapter_state_dict'], strict=True)
    adapter.eval()
    z_mu = bundle['z_mu'].cpu().numpy().astype(np.float32)
    z_sd = bundle['z_sd'].cpu().numpy().astype(np.float32)
    return bundle, adapter, z_mu, z_sd


@torch.no_grad()
def apply_adapter_batched(adapter, embeddings, batch_size=8192):
    x = torch.as_tensor(embeddings, dtype=torch.float32)
    outputs = []
    for start in range(0, len(x), int(batch_size)):
        y = adapter(x[start:start + int(batch_size)].to(device, non_blocking=True))
        outputs.append(F.normalize(y, p=2, dim=1).cpu())
    return torch.cat(outputs).numpy().astype(np.float32)


# Original cell 7
# ============================================================
# 6. Fixed-front-end system workflow: Dev -> train -> Eval -> pre/post scores
# ============================================================


def save_pretrained_result(system_name, base_checkpoint, dev_embeddings, test_embeddings, utt_ids):
    system_name = str(system_name).lower()
    eval_dir = PRETUNE_RESULT_ROOT / system_name
    eval_dir.mkdir(parents=True, exist_ok=True)
    z_mu, z_sd = fit_zscore(dev_embeddings)
    baseline_scores, labels = score_trials_from_embeddings(test_embeddings, utt_ids)
    z_embeddings = l2_normalize_np(apply_zscore(test_embeddings, z_mu, z_sd))
    zscore_scores, z_labels = score_trials_from_embeddings(z_embeddings, utt_ids)
    if not np.array_equal(labels, z_labels):
        raise RuntimeError('Trial labels differ between baseline and z-score.')
    score_path = eval_dir / 'test_1_pre_scores.npz'
    np.savez_compressed(
        score_path,
        labels=labels,
        baseline_scores=baseline_scores,
        zscore_scores=zscore_scores,
        utt_ids=utt_ids,
    )
    np.savez_compressed(eval_dir / 'pretrained_zscore_stats.npz', mu=z_mu, sd=z_sd)
    result = {
        'system': system_name,
        'stage': 'pre_finetuning',
        'test_number': 1,
        'test_count_for_system': EVAL_STAGES_PER_SYSTEM,
        'audio_embedding_extraction_runs_in_this_stage': 1,
        'seed': None,
        'eval_audio_mode': EVAL_AUDIO_MODE,
        'base_checkpoint': str(base_checkpoint),
        'pretrained_baseline': metrics_from_scores(baseline_scores, labels),
        'pretrained_zscore': metrics_from_scores(zscore_scores, labels),
        'dev_utterances': int(len(dev_embeddings)),
        'eval_utterances': int(len(test_embeddings)),
        'score_path': str(score_path),
    }
    (eval_dir / 'test_1_pre_metrics.json').write_text(
        json.dumps(result, indent=2), encoding='utf-8'
    )
    return result


def save_fixed_frontend_post_result(system_name, bundle_path, base_checkpoint, base_embeddings, utt_ids):
    system_name = str(system_name).lower()
    eval_dir = POSTTUNE_RESULT_ROOT / system_name
    eval_dir.mkdir(parents=True, exist_ok=True)
    bundle, adapter, z_mu, z_sd = load_adapter_bundle(bundle_path)
    z_embeddings = l2_normalize_np(apply_zscore(base_embeddings, z_mu, z_sd))
    zscore_scores, labels = score_trials_from_embeddings(z_embeddings, utt_ids)
    adapted_embeddings = apply_adapter_batched(adapter, base_embeddings)
    adapter_scores, adapter_labels = score_trials_from_embeddings(adapted_embeddings, utt_ids)
    if not np.array_equal(labels, adapter_labels):
        raise RuntimeError('Trial labels differ between z-score and adapter.')
    fusion_scores = FUSION_ALPHA * adapter_scores + (1.0 - FUSION_ALPHA) * zscore_scores
    score_path = eval_dir / 'test_2_post_scores.npz'
    np.savez_compressed(
        score_path,
        labels=labels,
        zscore_scores=zscore_scores,
        adapter_scores=adapter_scores,
        fusion_scores=fusion_scores,
        utt_ids=utt_ids,
    )
    result = {
        'system': system_name,
        'stage': 'post_finetuning',
        'test_number': 2,
        'test_count_for_system': EVAL_STAGES_PER_SYSTEM,
        'seed': int(bundle['seed']),
        'eval_audio_mode': EVAL_AUDIO_MODE,
        'base_checkpoint': str(base_checkpoint),
        'audio_embedding_extraction_runs_in_this_stage': 0,
        'reused_test_1_embeddings': True,
        'post_finetuning_zscore': metrics_from_scores(zscore_scores, labels),
        'post_finetuning_adapter': metrics_from_scores(adapter_scores, labels),
        'post_finetuning_fusion': metrics_from_scores(fusion_scores, labels),
        'adapter_zscore_score_correlation': float(
            np.corrcoef(adapter_scores, zscore_scores)[0, 1]
        ),
        'score_path': str(score_path),
    }
    (eval_dir / 'test_2_post_metrics.json').write_text(
        json.dumps(result, indent=2), encoding='utf-8'
    )
    del adapter, adapted_embeddings
    torch.cuda.empty_cache()
    return result


def run_fixed_frontend_system(system_name, model_type, adapter_epochs, base_checkpoint):
    system_name = str(system_name).lower()
    model_dir = MODEL_ROOT / system_name
    _, encoder, feature_extractor = build_pretrained_frontend(model_type, model_dir)
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    encoder.eval()

    dev_cache = CACHE_ROOT / f'pretrained_{system_name}_all_dev_embeddings.npz'
    dev_embeddings, dev_labels, _ = extract_dev_embeddings(
        system_name, encoder, feature_extractor, dev_cache
    )

    bundle_path = train_final_adapter_system(
        system_name=system_name,
        train_embeddings=dev_embeddings,
        train_labels=dev_labels,
        epochs=adapter_epochs,
        base_checkpoint=base_checkpoint,
    )

    test_cache = CACHE_ROOT / (
        f'pretrained_{system_name}_sitw_eval_{EVAL_AUDIO_MODE}.npz'
    )
    test_embeddings, utt_ids = extract_test_embeddings(
        system_name, encoder, feature_extractor, test_cache
    )

    pre_result = save_pretrained_result(
        system_name, base_checkpoint, dev_embeddings, test_embeddings, utt_ids
    )
    post_result = save_fixed_frontend_post_result(
        system_name, bundle_path, base_checkpoint, test_embeddings, utt_ids
    )

    del encoder, feature_extractor, dev_embeddings, test_embeddings
    gc.collect()
    torch.cuda.empty_cache()
    print(f'Completed {system_name}; shared raw NumPy arrays remain unchanged.')
    return bundle_path, pre_result, post_result


# Original cell 9
MFCC_BUNDLE, PRETUNE_MFCC_RESULT, MFCC_RESULT = run_fixed_frontend_system(
    system_name='mfcc',
    model_type='mfcc',
    adapter_epochs=MFCC_ADAPTER_EPOCHS,
    base_checkpoint=DRIVE_PRETRAINED_MFCC,
)
print(json.dumps(PRETUNE_MFCC_RESULT, indent=2))
print(json.dumps(MFCC_RESULT, indent=2))


# Original cell 11
FBANK_BUNDLE, PRETUNE_FBANK_RESULT, FBANK_RESULT = run_fixed_frontend_system(
    system_name='fbank',
    model_type='fbank',
    adapter_epochs=FBANK_ADAPTER_EPOCHS,
    base_checkpoint=DRIVE_PRETRAINED_FBANK,
)
print(json.dumps(PRETUNE_FBANK_RESULT, indent=2))
print(json.dumps(FBANK_RESULT, indent=2))

