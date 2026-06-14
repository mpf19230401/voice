import os
import torch
import torch.nn as nn
import torchaudio
import pandas as pd
import numpy as np
import librosa  # 新增
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score

# ===================== 配置参数 =====================
CSV_FILE = "./birdclef-2026/train_soundscapes_labels.csv"
AUDIO_DIR = "./birdclef-2026/train_soundscapes"
TAX_FILE = "./birdclef-2026/taxonomy.csv"

BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Mel 参数
SAMPLE_RATE = 32000
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 320
F_MIN = 50
F_MAX = 14000

# 数据增强开关
USE_TIME_MASKING = True

# ===================== 辅助函数 =====================
def time_to_seconds(t: str) -> int:
    parts = list(map(int, t.split(':')))
    if len(parts) == 2:
        return parts[0]*60 + parts[1]
    elif len(parts) == 3:
        return parts[0]*3600 + parts[1]*60 + parts[2]
    else:
        raise ValueError(f"时间格式错误: {t}")

# ===================== 数据集定义 =====================
class SoundDataset(Dataset):
    def __init__(self, df, audio_dir, label_map, is_train=True, mel_stats=None):
        self.df = df.reset_index(drop=True)
        self.audio_dir = audio_dir
        self.label_map = label_map
        self.num_classes = len(label_map)
        self.is_train = is_train
        self.sr = SAMPLE_RATE
        self.mel_stats = mel_stats  # (mean, std) 均为 CPU 张量

        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sr,
            n_mels=N_MELS,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            f_min=F_MIN,
            f_max=F_MAX
        )
        self.db = torchaudio.transforms.AmplitudeToDB()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        file_path = os.path.join(self.audio_dir, row["filename"])
        start_sec = time_to_seconds(row["start"])
        end_sec = time_to_seconds(row["end"])
        duration = end_sec - start_sec

        # 多标签目标向量
        labels = str(row["primary_label"]).split(";")
        target = torch.zeros(self.num_classes, dtype=torch.float32)
        for l in labels:
            if l in self.label_map:
                target[self.label_map[l]] = 1.0

        # ---------- 使用 librosa 加载音频片段 ----------
        try:
            wav, orig_sr = librosa.load(
                file_path,
                sr=None,               # 不重采样，保留原始采样率
                offset=start_sec,
                duration=duration
            )
        except Exception as e:
            print(f"加载失败 {file_path}: {e}")
            # 返回零张量作为占位（避免中断训练）
            wav = np.zeros(int(duration * self.sr), dtype=np.float32)
            orig_sr = self.sr

        # 重采样到目标采样率
        if orig_sr != self.sr:
            wav = librosa.resample(wav, orig_sr=orig_sr, target_sr=self.sr)

        # 确保长度正确（librosa 返回的长度可能由于浮点误差略有偏差）
        expected_len = int(duration * self.sr)
        if len(wav) < expected_len:
            wav = np.pad(wav, (0, expected_len - len(wav)))
        else:
            wav = wav[:expected_len]

        # 转换为 torch 张量，并增加 channel 维度 (1, T)
        wav = torch.from_numpy(wav).float().unsqueeze(0)

        # 计算 Mel 谱
        mel = self.mel_spec(wav)
        mel = self.db(mel)                     # (1, n_mels, time)

        # 数据增强（仅训练时）
        if self.is_train and USE_TIME_MASKING:
            time_frames = mel.shape[-1]
            if time_frames > 20:
                mask_len = int(time_frames * 0.1)
                mask_len = max(1, min(mask_len, time_frames // 4))
                t0 = torch.randint(0, time_frames - mask_len, (1,)).item()
                mel[:, :, t0:t0+mask_len] = mel.mean()

        # 归一化（mean/std 应为 CPU 张量，mel 也在 CPU）
        if self.mel_stats is not None:
            mean, std = self.mel_stats
            mel = (mel - mean) / std

        return mel, target

# ===================== collate_fn (动态 padding) =====================
def collate_fn(batch):
    mels, targets = zip(*batch)
    max_time = max(mel.shape[-1] for mel in mels)
    padded_mels = []
    for mel in mels:
        pad_len = max_time - mel.shape[-1]
        if pad_len > 0:
            mel = torch.nn.functional.pad(mel, (0, pad_len))
        padded_mels.append(mel)
    return torch.stack(padded_mels, 0), torch.stack(targets, 0)

# ===================== 模型定义 =====================
def create_model(num_classes):
    model = models.efficientnet_b0(weights=None)
    model.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model

# ===================== 评估函数 (mAP) =====================
def evaluate_map(model, loader, device):
    model.eval()
    all_targets = []
    all_preds = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            probs = torch.sigmoid(logits)
            all_preds.append(probs.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    y_true = np.vstack(all_targets)
    y_pred = np.vstack(all_preds)

    ap_list = []
    for i in range(y_true.shape[1]):
        if y_true[:, i].sum() == 0:
            continue
        ap = average_precision_score(y_true[:, i], y_pred[:, i])
        ap_list.append(ap)

    mAP = np.mean(ap_list) if ap_list else 0.0
    print(f"Evaluated {len(ap_list)} / {y_true.shape[1]} classes, mAP = {mAP:.6f}")
    return mAP

# ===================== 计算训练集 Mel 统计量 =====================
def compute_mel_stats(dataset, batch_size=16, device='cpu'):
    """返回 CPU 上的 mean, std，形状 (n_mels, 1)"""
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn, num_workers=0)  # 临时设0避免多进程问题
    sum_ = None
    sum_sq = None
    total_frames = 0

    dataset.is_train = False   # 临时关闭增强
    for mels, _ in loader:
        mels = mels.to(device)   # 移到 GPU 加速计算
        B, C, M, T = mels.shape
        mels_flat = mels.view(B*T, M)
        if sum_ is None:
            sum_ = mels_flat.sum(dim=0)
            sum_sq = (mels_flat ** 2).sum(dim=0)
        else:
            sum_ += mels_flat.sum(dim=0)
            sum_sq += (mels_flat ** 2).sum(dim=0)
        total_frames += B * T

    mean = sum_ / total_frames
    var = (sum_sq / total_frames) - (mean ** 2)
    std = torch.sqrt(var + 1e-8)
    mean = mean.view(N_MELS, 1)
    std = std.view(N_MELS, 1)
    dataset.is_train = True
    # 返回 CPU 张量
    return mean.cpu(), std.cpu()

# ===================== 训练一个 epoch =====================
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

# ===================== 主程序 =====================
def main():
    print("1. 加载 taxonomy...")
    tax = pd.read_csv(TAX_FILE, header=None)
    tax.columns = ["primary_label", "id", "scientific", "common", "class"]
    label_list = tax["primary_label"].astype(str).tolist()
    label_map = {l: i for i, l in enumerate(label_list)}
    num_classes = len(label_map)
    print(f"类别数: {num_classes}")

    print("2. 读取标签文件并划分训练/验证集...")
    df = pd.read_csv(CSV_FILE)
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    print(f"训练样本: {len(train_df)}, 验证样本: {len(val_df)}")

    print("3. 创建临时数据集用于计算 Mel 统计量...")
    temp_dataset = SoundDataset(train_df, AUDIO_DIR, label_map, is_train=False, mel_stats=None)
    print("   计算训练集 Mel 谱图的均值和标准差（可能需要一段时间）...")
    mel_mean, mel_std = compute_mel_stats(temp_dataset, batch_size=BATCH_SIZE, device=DEVICE)
    print(f"   Mel 均值范围: [{mel_mean.min().item():.2f}, {mel_mean.max().item():.2f}]")
    print(f"   Mel 标准差范围: [{mel_std.min().item():.2f}, {mel_std.max().item():.2f}]")

    print("4. 创建正式数据集（带归一化）...")
    train_dataset = SoundDataset(train_df, AUDIO_DIR, label_map, is_train=True, mel_stats=(mel_mean, mel_std))
    val_dataset   = SoundDataset(val_df,   AUDIO_DIR, label_map, is_train=False, mel_stats=(mel_mean, mel_std))

    # 正式训练使用多进程可加快，但若遇到问题可改 num_workers=0
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                              collate_fn=collate_fn, num_workers=4, pin_memory=True)

    print("5. 创建模型...")
    model = create_model(num_classes).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    best_map = 0.0
    best_epoch = -1

    print("6. 开始训练...")
    for epoch in range(1, EPOCHS+1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_map = evaluate_map(model, val_loader, DEVICE)
        scheduler.step(val_map)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:2d} | Loss: {train_loss:.4f} | Val mAP: {val_map:.6f} | LR: {current_lr:.2e}")

        if val_map > best_map:
            best_map = val_map
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_map': best_map,
                'mel_mean': mel_mean,
                'mel_std': mel_std,
                'label_map': label_map,
            }, "best_model.pth")
            print(f"   -> 保存新最佳模型 (mAP={best_map:.6f})")

    print(f"\n训练完成！最佳验证 mAP = {best_map:.6f} (Epoch {best_epoch})")
    print("模型已保存为 best_model.pth")

if __name__ == "__main__":
    main()