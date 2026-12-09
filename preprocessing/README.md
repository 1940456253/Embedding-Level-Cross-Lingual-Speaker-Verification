# Optional SITW preparation (V3 add-on)

All original V3 files, including run.py, remain unchanged. Existing embeddings and official Eval protocol are still the default research entry point. This add-on is optional and is not invoked by run.py.

## Prepare Dev from legally obtained SITW audio

Use the original SITW Dev audio (FLAC/WAV) or 16 kHz NPY files and the original speaker annotations. The bundled data/SITW_Dev_Labels.csv is derived from the original teacher train_npy.csv (one ID/spk per utterance, preserving order). Confirm permission to redistribute this mapping before public release; alternatively supply the original authorized CSV via --labels.

From the project root:

```cmd
python preprocessing/prepare_sitw.py --dev-audio D:\SITW\dev\audio --dev-only
```

To additionally create mono 16 kHz float32 NPY files, append `--npy-dir data/dev_npy`. The three CSV manifests under data/manifests contain Dev_Train (992 utterances / 60 speakers), Dev_Validation (354 / 59), and Dev_All (1958 / 119). Validation uses at most six utterances per speaker, with the original split seeds.

Download and unpack the existing six CKPT/YAML pairs from https://github.com/1940456253/Embedding-Level-Cross-Lingual-Speaker-Verification/releases.

```cmd
python preprocessing/extract_all.py --models D:\Cnceleb.T_Pretrained_model --dev-only --device cuda --out data/SITW_Embeddings
```

This generates 18 Dev NPZ files in a separate directory, never overwriting existing NPZ files. To generate all 24 NPZ files, prepare both Dev and Eval with `python preprocessing/prepare_sitw.py --sitw D:\SITW`, then repeat extraction without --dev-only into a fresh output directory. The complete SITW folder should contain dev/audio and eval/audio. The independent experiment entry point can read the new embeddings with --embeddings and the original three official Eval lists with --protocol. Use a fresh --work and --out when changing embeddings.

The new extraction helper is adapted from the teacher's extraction logic. Manifest IDs and split counts have been checked; full audio extraction and numerical equivalence have not been verified. Do not replace verified embeddings until the optional pipeline is tested. The original README files are unchanged and some older instructions are superseded by this add-on and the verified V3 run.py commands.
