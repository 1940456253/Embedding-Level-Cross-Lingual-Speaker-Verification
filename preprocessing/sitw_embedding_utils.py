"""Extract 192-D chunk-averaged utterance embeddings from local audio.

Run separately for each encoder/feature and each SITW split. The same frozen
checkpoint is used for Dev and Eval. Checkpoint files are supplied separately.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from speakerlab.utils.config import build_config
from speakerlab.utils.builder import build
sys.path.insert(0, str(PROJECT / 'src'))
from prepare_data import read_manifest


def load_encoder(config, checkpoint):
    model = build('embedding_model', config)
    try:
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    except TypeError:
        state = torch.load(checkpoint, map_location='cpu')
    if isinstance(state, dict):
        for key in ('state_dict', 'embedding_model', 'model'):
            if key in state and isinstance(state[key], dict):
                state = state[key]; break
    if not isinstance(state, dict):
        raise TypeError('Expected a PyTorch embedding_model state dict')
    prefixes = ('module.', 'embedding_model.', 'model.0.', '0.')
    clean = {}
    for key, value in state.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]; break
        if key in model.state_dict():
            clean[key] = value
    missing, unexpected = model.load_state_dict(clean, strict=False)
    if missing or unexpected or len(clean) != len(model.state_dict()):
        raise RuntimeError(f'Checkpoint/model mismatch: missing={missing}, unexpected={unexpected}')
    return model


def chunk_waveform(wav, sample_rate=16000, pad_short=True):
    """30 s nonoverlapping chunks; add end-aligned 30 s if tail >= 2 s."""
    length = 30*sample_rate
    if wav.numel() < length:
        return [F.pad(wav, (0, length-wav.numel())) if pad_short else wav]
    count = wav.numel()//length
    chunks = [wav[i*length:(i+1)*length] for i in range(count)]
    if wav.numel() - count*length >= 2*sample_rate:
        chunks.append(wav[-length:])
    return chunks


@torch.no_grad()
def extract_one(path, model, feature, device, pad_short=True):
    path=Path(path)
    if path.suffix.lower()=='.npy':
        raw=np.load(path,allow_pickle=False)
        if raw.ndim==1:
            mono=raw
        elif raw.ndim==2:
            mono=raw[:,0] if raw.shape[0]>raw.shape[1] and raw.shape[1]<=8 else raw[0]
        else:raise ValueError(f'Invalid NPY waveform shape: {path}: {raw.shape}')
        if np.issubdtype(mono.dtype,np.integer):
            info=np.iinfo(mono.dtype)
            mono=mono.astype(np.float32)/max(abs(int(info.min)),abs(int(info.max)))
        elif np.issubdtype(mono.dtype,np.floating):
            mono=mono.astype(np.float32)
        else:raise ValueError(f'Invalid NPY waveform dtype: {path}: {mono.dtype}')
        wav=torch.from_numpy(np.ascontiguousarray(mono))
        # NPY files have no sample-rate metadata; the source package must be 16 kHz.
    else:
        import soundfile as sf
        samples,sr=sf.read(str(path),dtype='float32',always_2d=True)
        wav=torch.from_numpy(samples[:,0].copy())
        if sr!=16000:wav=torchaudio.functional.resample(wav,sr,16000)
    if not wav.numel() or not torch.isfinite(wav).all():
        raise ValueError(f'Empty audio: {path}')
    embs = []
    for chunk in chunk_waveform(wav,pad_short=pad_short):
        feat = feature(chunk.unsqueeze(0)).unsqueeze(0).to(device)
        out = model(feat).detach().reshape(-1)
        if out.numel() != 192:
            raise ValueError(f'Expected 192-dimensional embedding, got {out.shape}')
        embs.append(out.cpu().numpy())
    # Mean raw chunk embeddings, then normalize once for cosine scoring.
    raw = np.mean(np.stack(embs), axis=0, dtype=np.float64).astype(np.float32)
    return raw / max(float(np.linalg.norm(raw)), 1e-12)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--encoder', choices=['ecapa','res2net','xvector'], required=True)
    p.add_argument('--feature', choices=['mfcc','fbank'], required=True)
    p.add_argument('--config', type=Path, required=True, help='YAML downloaded with the pretrained model')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True,
                   help='CSV: ID,path,spk for SITW Dev; ID,path for SITW Eval')
    p.add_argument('--split', choices=['dev','eval'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--no-pad-short', action='store_true', help='ECAPA Dev selection convention only')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    rows = read_manifest(args.manifest, ['ID','path','spk'] if args.split=='dev' else ['ID','path'])
    config = build_config(str(args.config.resolve()))
    model = load_encoder(config, args.checkpoint).to(args.device).eval()
    feature = build('feature_extractor', config)
    ids, embeddings = [], []
    for n, row in enumerate(rows, 1):
        ids.append(row['ID'])
        embeddings.append(extract_one(row['path'], model, feature, args.device, not args.no_pad_short))
        if n%100 == 0:
            print(f'{args.encoder}/{args.feature}/{args.split}: {n}/{len(rows)}',flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = dict(embeddings=np.stack(embeddings), utt_ids=np.asarray(ids))
    if args.split == 'dev':
        data['spks'] = np.asarray([r['spk'] for r in rows])
    np.savez_compressed(args.output, **data)
    print(f'{args.output}: {data["embeddings"].shape}')


if __name__ == '__main__':
    main()
