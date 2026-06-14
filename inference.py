import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio
import librosa
from scipy.special import expit as sigmoid
from torchvision import models

warnings.filterwarnings("ignore")

SAMPLE_RATE = 32000
WINDOW_SEC = 5
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SEC
FILE_SAMPLES = 60 * SAMPLE_RATE
N_WINDOWS = 12
BATCH_FILES = 16

N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 320
F_MIN = 50
F_MAX = 14000

OFFICIAL_NUM_CLASSES = 234          # 竞赛要求物种数

def read_60s(path):
    import soundfile as sf
    y, _ = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if len(y) < FILE_SAMPLES:
        y = np.pad(y, (0, FILE_SAMPLES - len(y)))
    else:
        y = y[:FILE_SAMPLES]
    return y

def create_efficientnet_model(num_classes):
    model = models.efficientnet_b0(weights=None)
    model.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model

def load_audio_librosa(file_path, target_sr=SAMPLE_RATE):
    wav, orig_sr = librosa.load(file_path, sr=None, mono=True)
    if orig_sr != target_sr:
        wav = librosa.resample(wav, orig_sr=orig_sr, target_sr=target_sr)
    return wav

def extract_mel_spectrogram(wav, sr=SAMPLE_RATE):
    mel_spec = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr, n_mels=N_MELS, n_fft=N_FFT,
        hop_length=HOP_LENGTH, f_min=F_MIN, f_max=F_MAX
    )
    db = torchaudio.transforms.AmplitudeToDB()
    wav_tensor = torch.from_numpy(wav).float().unsqueeze(0)
    mel = mel_spec(wav_tensor)
    mel_db = db(mel)
    return mel_db

def normalize_mel(mel, mean, std):
    return (mel - mean) / std

def sliding_windows(wav, window_sec, overlap_sec, sr=SAMPLE_RATE):
    window_samples = int(window_sec * sr)
    step_samples = int((window_sec - overlap_sec) * sr) if overlap_sec < window_sec else window_samples
    windows = []
    for start in range(0, len(wav), step_samples):
        end = min(start + window_samples, len(wav))
        seg = wav[start:end]
        if len(seg) < window_samples:
            seg = np.pad(seg, (0, window_samples - len(seg)))
        windows.append(seg)
    return windows

class BirdCLEFInference:
    def __init__(self, model_path, taxonomy_path=None):
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

        # 模型原始输出维度
        raw_num_classes = checkpoint['model_state_dict']['classifier.1.weight'].shape[0]
        print(f"模型原始类别数: {raw_num_classes}")

        # 加载物种名称
        if 'label_list' in checkpoint:
            self.label_list = checkpoint['label_list']
            if len(self.label_list) != raw_num_classes:
                print(f"警告: label_list 长度 ({len(self.label_list)}) 与模型类别数 ({raw_num_classes}) 不一致")
                self.label_list = self.label_list[:raw_num_classes] if len(self.label_list) >= raw_num_classes else self.label_list + ['unknown'] * (raw_num_classes - len(self.label_list))
        else:
            # 回退到 taxonomy
            print("未找到 label_list，尝试从 taxonomy.csv 重建...")
            if taxonomy_path is None:
                possible = [Path("./birdclef-2026/taxonomy.csv"), Path("../birdclef-2026/taxonomy.csv")]
                for p in possible:
                    if p.exists():
                        taxonomy_path = p
                        break
            if taxonomy_path is None:
                raise FileNotFoundError("找不到 taxonomy.csv")
            tax = pd.read_csv(taxonomy_path)
            if 'common_name' in tax.columns:
                all_names = tax['common_name'].astype(str).tolist()
            else:
                all_names = tax.iloc[:, 3].astype(str).tolist()
            self.label_list = all_names[:raw_num_classes]

        # 截断至234（如果需要）
        if raw_num_classes > OFFICIAL_NUM_CLASSES:
            print(f"模型类别数 {raw_num_classes} > 官方要求 {OFFICIAL_NUM_CLASSES}，将丢弃末尾的 {raw_num_classes - OFFICIAL_NUM_CLASSES} 个类别。")
            self.num_classes = OFFICIAL_NUM_CLASSES
            self.label_list = self.label_list[:OFFICIAL_NUM_CLASSES]
        else:
            self.num_classes = raw_num_classes

        self.idx_to_label = {i: name for i, name in enumerate(self.label_list)}

        # Mel 统计量
        self.mel_mean = checkpoint['mel_mean']
        self.mel_std  = checkpoint['mel_std']
        if self.mel_mean.dim() == 1:
            self.mel_mean = self.mel_mean.view(-1, 1)
        if self.mel_std.dim() == 1:
            self.mel_std = self.mel_std.view(-1, 1)

        # 模型（仍为原始维度结构，但推理时只取前234维）
        self.model = create_efficientnet_model(raw_num_classes)   # 保持原始结构
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"推理时将只使用前 {self.num_classes} 个类别。")

    def predict_audio(self, audio_path, window_sec=WINDOW_SEC, overlap_sec=WINDOW_SEC / 2, threshold=0.5):
        wav = load_audio_librosa(audio_path, SAMPLE_RATE)
        windows = sliding_windows(wav, window_sec, overlap_sec, SAMPLE_RATE)
        window_probs = []
        with torch.no_grad():
            for seg in windows:
                mel = extract_mel_spectrogram(seg, SAMPLE_RATE)
                mel = normalize_mel(mel, self.mel_mean.to(mel.device), self.mel_std.to(mel.device))
                mel = mel.unsqueeze(0).to(self.device)
                logits = self.model(mel)                     # 原始输出维度 (1, raw_num_classes)
                logits = logits[:, :self.num_classes]        # 截断至234维
                prob = torch.sigmoid(logits).squeeze(0).cpu().numpy()
                window_probs.append(prob)
        avg_probs = np.mean(window_probs, axis=0)
        result = [(self.idx_to_label[i], float(avg_probs[i])) for i in range(self.num_classes) if avg_probs[i] > threshold]
        result.sort(key=lambda x: x[1], reverse=True)
        return result

    def predict_audio_simple(self, audio_path, threshold=0.5):
        return self.predict_audio(audio_path, threshold=threshold)

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("用法: python inference.py <模型.pth> <音频文件> [阈值]")
        sys.exit(1)
    infer = BirdCLEFInference(sys.argv[1])
    results = infer.predict_audio(sys.argv[2], threshold=float(sys.argv[3]) if len(sys.argv) > 3 else 0.5)
    for sp, conf in results[:20]:
        print(f"{sp}: {conf:.4f}")