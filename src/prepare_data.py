"""Create CN-Celeb2/SITW manifests from authorized audio and metadata.

SITW speaker labels are read from the supplied Dev CSV/utt2spk. Eval is built
from the official core-core trial and enrollment lists. Never infer labels.
"""
import argparse
import csv
from pathlib import Path


def read_manifest(path, required):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f'{path}: required columns {required}')
        rows = list(reader)
    if not rows:
        raise ValueError(f'{path}: empty manifest')
    ids = [r['ID'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f'{path}: duplicate utterance IDs')
    for r in rows:
        if not Path(r['path']).is_file():
            raise FileNotFoundError(r['path'])
    return rows


def scan_cn2(args):
    root = args.audio_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = sorted(p for p in root.rglob('*') if p.suffix.lower() in ('.wav', '.flac'))
    if not files:
        raise ValueError('No WAV/FLAC found under CN-Celeb2 audio root')
    rows = []
    for path in files:
        relative = path.relative_to(root)
        if len(relative.parts) < args.speaker_depth + 1:
            raise ValueError(f'Cannot infer speaker from: {relative}')
        speaker = relative.parts[args.speaker_depth - 1]
        rows.append(dict(ID=relative.with_suffix('').as_posix().replace('/', '_'),
                         path=str(path.resolve()), spk=speaker))
    if len({r['ID'] for r in rows}) != len(rows):
        raise ValueError('Manifest utterance ID collision; supply a CSV explicitly')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['ID', 'path', 'spk'])
        w.writeheader(); w.writerows(rows)
    print(f'{len(rows)} files, {len({r["spk"] for r in rows})} speakers -> {args.output}')
    print('Check speaker IDs/count before training; the six supplied configs expect 2793 classes.')


def audio_index(root, suffixes):
    root=root.resolve()
    if not root.is_dir():raise FileNotFoundError(root)
    files=sorted(p for p in root.rglob('*') if p.suffix.lower() in suffixes)
    index={}
    for path in files:
        if path.stem in index:
            raise ValueError(f'Duplicate audio stem {path.stem}: {index[path.stem]} and {path}')
        index[path.stem]=path.resolve()
    if not index:raise ValueError(f'No matching audio under {root}')
    return index


def write_manifest(path,rows,columns):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader();writer.writerows(rows)
    print(f'{path}: {len(rows)} utterances')


def read_speaker_labels(path):
    """Use teacher's SITW Dev train_npy.csv (spk,path) or Kaldi utt2spk."""
    labels={}
    if path.suffix.lower()=='.csv':
        with path.open(newline='',encoding='utf-8-sig') as f:
            reader=csv.DictReader(f)
            if not {'spk','path'}.issubset(reader.fieldnames or []):
                raise ValueError(f'{path}: Dev labels need spk,path columns')
            pairs=((Path(r['path']).stem,r['spk']) for r in reader)
            for utt,spk in pairs:
                if not utt or not spk or (utt in labels and labels[utt]!=spk):
                    raise ValueError(f'Empty/conflicting Dev label: {utt}')
                labels[utt]=spk
    else:
        with path.open(encoding='utf-8-sig') as f:
            for line in f:
                if not line.strip() or line.lstrip().startswith('#'):continue
                fields=line.split()
                if len(fields)!=2:raise ValueError(f'Expected utt spk: {line.strip()}')
                utt,spk=fields
                if utt in labels and labels[utt]!=spk:raise ValueError(f'Conflicting Dev label: {utt}')
                labels[utt]=spk
    if not labels:raise ValueError(f'No Dev labels in {path}')
    return labels


def prepare_sitw_dev(args):
    index=audio_index(args.audio_root,{'.wav','.flac','.npy'})
    labels=read_speaker_labels(args.labels)
    missing=sorted(set(labels)-set(index))
    if missing:raise ValueError(f'{len(missing)} labeled Dev IDs missing audio; first: {missing[:5]}')
    rows=[dict(ID=utt,path=str(index[utt]),spk=labels[utt]) for utt in sorted(labels)]
    write_manifest(args.output,rows,['ID','path','spk'])
    print(f'{len(set(labels.values()))} labeled Dev speakers. Unlabeled audio is not included.')


def prepare_sitw_eval(args):
    index=audio_index(args.audio_root,{'.wav','.flac'})
    enrollment={}
    with args.enroll_list.open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip() or line.lstrip().startswith('#'):continue
            parts=line.split()
            if len(parts)!=2:raise ValueError(f'Invalid enrollment line: {line.strip()}')
            model,utt=parts[0],Path(parts[1]).stem
            if model in enrollment and enrollment[model]!=utt:raise ValueError(f'Ambiguous model: {model}')
            enrollment[model]=utt
    needed=set();labels=set()
    with args.trial_key.open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip() or line.lstrip().startswith('#'):continue
            parts=line.split()
            if len(parts)!=3 or parts[0] not in enrollment:
                raise ValueError(f'Invalid/unknown Eval trial: {line.strip()}')
            if parts[2] not in ('tgt','target','imp','nontgt','nontarget'):
                raise ValueError(f'Unknown Eval label: {parts[2]}')
            needed.update((enrollment[parts[0]],Path(parts[1]).stem));labels.add(parts[2])
    missing=sorted(needed-set(index))
    if missing:raise ValueError(f'{len(missing)} official Eval IDs missing audio; first: {missing[:5]}')
    if not needed or len(labels)<2:raise ValueError('No valid target and non-target Eval trials')
    rows=[dict(ID=utt,path=str(index[utt])) for utt in sorted(needed)]
    write_manifest(args.output,rows,['ID','path'])
    print('Generated from the official protocol; no Eval speaker labels used for adaptation.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('cn2', help='Scan speaker-organized CN-Celeb2 audio')
    s.add_argument('--audio-root', type=Path, required=True)
    s.add_argument('--speaker-depth', type=int, default=1,
                   help='1: first path component is speaker ID; adjust to your layout')
    s.add_argument('--output', type=Path, required=True)
    d=sub.add_parser('sitw-dev',help='Build Dev CSV from teacher-style spk,path metadata or utt2spk')
    d.add_argument('--audio-root',type=Path,required=True)
    d.add_argument('--labels',type=Path,required=True,
                   help='Dev train_npy.csv (spk,path) or Kaldi utt2spk')
    d.add_argument('--output',type=Path,required=True)
    e=sub.add_parser('sitw-eval',help='Build Eval CSV from the official core-core protocol')
    e.add_argument('--audio-root',type=Path,required=True)
    e.add_argument('--enroll-list',type=Path,required=True)
    e.add_argument('--trial-key',type=Path,required=True)
    e.add_argument('--output',type=Path,required=True)
    v = sub.add_parser('verify', help='Check training, SITW Dev, or SITW Eval CSV')
    v.add_argument('--manifest', type=Path, required=True)
    v.add_argument('--split', choices=['cn2', 'dev', 'eval'], required=True)
    args = p.parse_args()
    if args.command == 'cn2':
        scan_cn2(args)
    elif args.command == 'sitw-dev':
        prepare_sitw_dev(args)
    elif args.command == 'sitw-eval':
        prepare_sitw_eval(args)
    else:
        req = ['ID','path','spk'] if args.split != 'eval' else ['ID','path']
        rows = read_manifest(args.manifest, req)
        print(f'{len(rows)} audio files verified in {args.manifest}')
        if args.split == 'cn2' and len({r['spk'] for r in rows}) != 2793:
            raise ValueError('Expected 2793 CN-Celeb2 training speakers for supplied model configurations')


if __name__ == '__main__':
    main()
