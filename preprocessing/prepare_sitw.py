"""Prepare full utterance manifests and reproduce the teacher's Dev split.

Label input is the original train_npy.csv or the compact ID,spk mapping derived
from it. No speaker is inferred from a filename. Original audio stays local.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from prepare_data import audio_index


def split_dev(table):
    if table.ID.duplicated().any() or table.spk.isna().any():
        raise ValueError('Duplicate utterances or missing speakers')
    speakers = np.array(sorted(table.spk.unique()))
    np.random.default_rng(42).shuffle(speakers)
    train = table[table.spk.isin(speakers[:round(len(speakers) * .5)])].copy()
    rest = table[~table.spk.isin(speakers[:round(len(speakers) * .5)])]
    rng = np.random.default_rng(20260705);
    selected = []
    for _, g in rest.groupby('spk', sort=True):
        g = g.sort_values('ID').reset_index(drop=True)
        if len(g) > 6: g = g.iloc[np.sort(rng.choice(len(g), 6, replace=False))]
        selected.append(g)
    val = pd.concat(selected, ignore_index=True)
    result = {'Dev_Train': train, 'Dev_Validation': val, 'Dev_All': table}
    for (name, t), (n, k) in zip(result.items(), [(992, 60), (354, 59), (1958, 119)]):
        if (len(t), t.spk.nunique()) != (n, k): raise ValueError(
            f'{name}: got {len(t)} rows/{t.spk.nunique()} speakers; expected {n}/{k}')
    return result


def labels_from_csv(path):
    t = pd.read_csv(path, dtype=str)
    if {'path', 'spk'} <= set(t):
        t['ID'] = t.path.map(lambda p: Path(p.replace('\\', '/')).stem)
    elif not {'ID', 'spk'} <= set(t):
        raise ValueError('Use ID,spk or path,spk CSV')
    if t[['ID', 'spk']].isna().any().any() or t.groupby('ID').spk.nunique().max() != 1:
        raise ValueError('Missing or conflicting Dev labels')
    return t[['ID', 'spk']].drop_duplicates('ID').reset_index(drop=True)


def prepare(dev_audio, eval_audio, labels, out, npy_dir=None):
    index = audio_index(dev_audio, {'.flac', '.wav', '.npy'})
    t = labels_from_csv(labels)
    if set(t.ID) != set(index): raise ValueError(
        f'Dev audio/label ID mismatch: missing {len(set(t.ID) - set(index))}, extra {len(set(index) - set(t.ID))}')
    t['path'] = t.ID.map(lambda u: str(index[u]))
    if npy_dir is not None:
        import soundfile as sf
        import torch
        import torchaudio
        npy_dir.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(t.itertuples(), 1):
            p = Path(r.path)
            if p.suffix == '.npy': raise ValueError('Use original FLAC/WAV for --npy-dir')
            wav, sr = sf.read(str(p), dtype='float32', always_2d=True)
            x = torch.from_numpy(wav[:, 0].copy())
            if sr != 16000: x = torchaudio.functional.resample(x, sr, 16000)
            np.save(npy_dir / (r.ID + '.npy'), x.numpy(), allow_pickle=False)
            if i % 100 == 0: print('Dev NPY', i, flush=True)
        t['path'] = t.ID.map(lambda u: str((npy_dir / (u + '.npy')).resolve()))
    tables = split_dev(t)
    if eval_audio is not None:
        ix = audio_index(eval_audio, {'.wav', '.flac', '.npy'})
        if len(ix) != 2883: raise ValueError(f'Expected all 2883 official Eval utterances; got {len(ix)}')
        tables['Eval'] = pd.DataFrame({'ID': sorted(ix), 'path': [str(ix[u]) for u in sorted(ix)]})
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / (name + '.csv'), index=False);
        print(name, len(table), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sitw', type=Path, help='Folder containing dev/audio and optionally eval/audio')
    p.add_argument('--dev-audio', type=Path);
    p.add_argument('--eval-audio', type=Path)
    p.add_argument('--dev-only', action='store_true', help='Prepare SITW Dev without Eval audio')
    p.add_argument('--labels', type=Path, default=ROOT / 'data' / 'SITW_Dev_Labels.csv')
    p.add_argument('--out', type=Path, default=ROOT / 'data' / 'manifests')
    p.add_argument('--npy-dir', type=Path, help='Optional: convert Dev audio to mono 16 kHz float32 NPY')
    a = p.parse_args()
    if not a.dev_audio and not a.sitw: p.error('Specify --dev-audio or --sitw')
    dev = a.dev_audio or a.sitw / 'dev/audio'
    ev = None if a.dev_only else (a.eval_audio or (a.sitw / 'eval/audio' if a.sitw else None))
    prepare(dev, ev, a.labels, a.out, a.npy_dir)


if __name__ == '__main__': main()
