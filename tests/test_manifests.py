"""Small dependency-free checks; run with python -m unittest discover -s tests."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from prepare_data import (scan_cn2, read_manifest, prepare_sitw_dev,
                          prepare_sitw_eval)


class ManifestTests(unittest.TestCase):
    def test_cn2_scan(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for speaker in ('s1','s2'):
                path=root/'audio'/speaker/'clip.wav'
                path.parent.mkdir(parents=True)
                path.touch()
            output=root/'train.csv'
            scan_cn2(SimpleNamespace(audio_root=root/'audio',speaker_depth=1,output=output))
            rows=read_manifest(output,['ID','path','spk'])
            self.assertEqual({r['spk'] for r in rows},{'s1','s2'})

    def test_duplicate_id_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); audio=root/'a.wav'; audio.touch()
            csv_path=root/'dev.csv'
            with csv_path.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['ID','path','spk'])
                writer.writeheader()
                writer.writerows([dict(ID='same',path=str(audio),spk='s1')]*2)
            with self.assertRaises(ValueError):
                read_manifest(csv_path,['ID','path','spk'])

    def test_sitw_dev_from_teacher_csv(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);audio=root/'audio';audio.mkdir()
            for stem in ('u1','u2'):(audio/(stem+'.npy')).touch()
            labels=root/'train_npy.csv'
            with labels.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['spk','path'])
                w.writeheader();w.writerow(dict(spk='s1',path='/old/u1.npy'))
                w.writerow(dict(spk='s2',path='/old/u2.npy'))
            dest=root/'dev.csv'
            prepare_sitw_dev(SimpleNamespace(audio_root=audio,labels=labels,output=dest))
            rows=read_manifest(dest,['ID','path','spk'])
            self.assertEqual([r['ID'] for r in rows],['u1','u2'])

    def test_sitw_eval_uses_protocol(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);audio=root/'audio';audio.mkdir()
            for stem in ('e1','e2','e3'):(audio/(stem+'.flac')).touch()
            enroll=root/'enroll-core.lst';enroll.write_text('m1 e1.flac\n')
            trials=root/'core-core.lst';trials.write_text('m1 e2.flac tgt\nm1 e3.flac imp\n')
            dest=root/'eval.csv'
            prepare_sitw_eval(SimpleNamespace(audio_root=audio,enroll_list=enroll,
                                               trial_key=trials,output=dest))
            rows=read_manifest(dest,['ID','path'])
            self.assertEqual({r['ID'] for r in rows},{'e1','e2','e3'})


if __name__=='__main__':unittest.main()
