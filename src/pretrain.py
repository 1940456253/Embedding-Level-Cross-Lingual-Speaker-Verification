"""Single-GPU training launcher for one of the six supplied configurations."""
import argparse
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--encoder', choices=['ecapa','res2net','xvector'], required=True)
    p.add_argument('--feature', choices=['mfcc','fbank'], required=True)
    p.add_argument('--config', type=Path, required=True, help='YAML downloaded with the pretrained model')
    p.add_argument('--train-csv', type=Path, required=True)
    p.add_argument('--exp-dir', type=Path, required=True)
    p.add_argument('--gpu', default='0')
    args = p.parse_args()
    from prepare_data import read_manifest
    rows = read_manifest(args.train_csv, ['ID','path','spk'])
    if len({r['spk'] for r in rows}) != 2793:
        raise ValueError('Config expects 2793 CN-Celeb2 training speakers')
    conf = args.config.resolve()
    if not conf.is_file(): raise FileNotFoundError(conf)
    exp = args.exp_dir.resolve()
    cmd = [sys.executable, '-m', 'speakerlab.bin.train_singleGPU',
           '--config', str(conf), '--gpu', args.gpu,
           f'--data={args.train_csv.resolve()}', f'--exp_dir={exp}']
    print('Starting:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT, check=True)


if __name__ == '__main__':
    main()
