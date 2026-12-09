"""MFCC/FBank preprocessing shared by the six CN-Celeb2 models.

The feature calls match the supplied training configurations (Kaldi-compatible
torchaudio, 80 channels, dither=0, per-utterance temporal mean normalization).
"""

import pickle
import random

import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.compliance.kaldi as kaldi

from speakerlab.process.augmentation import NoiseReverbCorrupter
from speakerlab.utils.fileio import load_data_csv


class WavReader:
    def __init__(self, sample_rate=16000, duration=3.0, speed_pertub=False, lm=True):
        self.sample_rate = sample_rate
        self.duration = duration
        self.speed_pertub = speed_pertub
        self.lm = lm

    def __call__(self, wav_path):
        wav, sr = torchaudio.load(wav_path)
        if sr != self.sample_rate:
            raise ValueError(f"Expected {self.sample_rate} Hz, got {sr}: {wav_path}")
        wav = wav[0]
        speed_idx = 0
        if self.speed_pertub and self.lm:
            speed_idx = random.randrange(3)
            if speed_idx:
                speed = (1.0, 0.9, 1.1)[speed_idx]
                new_sr = int(self.sample_rate * speed)
                wav = torchaudio.functional.resample(wav, self.sample_rate, new_sr)
                wav = torchaudio.functional.resample(wav, new_sr, self.sample_rate)
        length = int(self.duration * self.sample_rate)
        if len(wav) >= length:
            start = random.randint(0, len(wav) - length)
            wav = wav[start:start + length]
        else:
            wav = F.pad(wav, (0, length - len(wav)))
        return wav, speed_idx


class SpkLabelEncoder:
    def __init__(self, data_file):
        self.lab2ind = {}
        for row in load_data_csv(data_file).values():
            self.lab2ind.setdefault(row['spk'], len(self.lab2ind))

    def __call__(self, spk, speed_idx=0):
        return self.lab2ind[spk] + len(self.lab2ind) * speed_idx

    def __len__(self):
        return len(self.lab2ind)

    def save(self, path, device=None):
        with open(path, 'wb') as stream:
            pickle.dump(self.lab2ind, stream)

    def load(self, path, device=None):
        with open(path, 'rb') as stream:
            self.lab2ind = pickle.load(stream)


class SpkVeriAug:
    def __init__(self, aug_prob=0.0, noise_file=None, reverb_file=None):
        self.aug_prob = aug_prob
        if aug_prob:
            self.add_noise = NoiseReverbCorrupter(noise_prob=1.0, noise_file=noise_file)
            self.add_rir = NoiseReverbCorrupter(reverb_prob=1.0, reverb_file=reverb_file)
            self.add_both = NoiseReverbCorrupter(noise_prob=1.0, reverb_prob=1.0,
                                                  noise_file=noise_file, reverb_file=reverb_file)

    def __call__(self, wav):
        if random.random() < self.aug_prob:
            wav = random.choice((self.add_noise, self.add_rir, self.add_both))(wav, 16000)
        return wav


class FBank:
    def __init__(self, n_mels, sample_rate, mean_nor=False):
        self.n_mels, self.sample_rate, self.mean_nor = n_mels, sample_rate, mean_nor

    def __call__(self, wav, dither=0):
        if self.sample_rate != 16000:
            raise ValueError('This project expects 16 kHz audio')
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        feat = kaldi.fbank(wav[:1], num_mel_bins=self.n_mels,
                           sample_frequency=self.sample_rate, dither=dither)
        return feat - feat.mean(0, keepdim=True) if self.mean_nor else feat


class MFCC:
    def __init__(self, n_mfcc, sample_rate, mean_nor=False):
        self.n_mfcc, self.sample_rate, self.mean_nor = n_mfcc, sample_rate, mean_nor

    def __call__(self, wav, dither=0):
        if self.sample_rate != 16000:
            raise ValueError('This project expects 16 kHz audio')
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        feat = kaldi.mfcc(wav[:1], num_mel_bins=self.n_mfcc,
                          num_ceps=self.n_mfcc, sample_frequency=self.sample_rate,
                          dither=dither)
        return feat - feat.mean(0, keepdim=True) if self.mean_nor else feat
