import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio
import librosa
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score
from tqdm import tqdm
import timm
from safetensors.torch import load_file
import warnings
warnings.filterwarnings('ignore')
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# ===================== 配置参数 =====================
BASE_PATH = "./birdclef-2026"              # 改为你的实际数据集路径
AUDIO_LONG_DIR  = os.path.join(BASE_PATH, "train_soundscapes")
AUDIO_SHORT_DIR = os.path.join(BASE_PATH, "train_audio")
CSV_FILE        = os.path.join(BASE_PATH, "train_soundscapes_labels.csv")
SAMPLE_SUB      = os.path.join(BASE_PATH, "sample_submission.csv")
CACHE_DIR       = os.path.join(BASE_PATH, "mel_cache")   # Mel 频谱缓存目录

BATCH_SIZE      = 32            # 根据 GPU 显存调整
EPOCHS          = 30
LEARNING_RATE   = 5e-5          # 较低的学习率，配合预训练模型
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED            = 42

# Mel 参数
SAMPLE_RATE = 32000
N_MELS      = 128
N_FFT       = 1024
HOP_LENGTH  = 320
F_MIN       = 50
F_MAX       = 14000
FIXED_SEC   = 5.0                     # 统一片段长度（秒）
FIXED_SAMPLES = int(SAMPLE_RATE * FIXED_SEC)

# 数据增强
USE_TIME_MASKING = True

# 固定随机种子
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ===================== 1. 获取物种列表 =====================
sub = pd.read_csv(SAMPLE_SUB)
ALL_SPECIES = sub.columns[1:].tolist()
NUM_CLASSES = len(ALL_SPECIES)
SPECIES_TO_IDX = {sp: i for i, sp in enumerate(ALL_SPECIES)}
print(f"预测物种数: {NUM_CLASSES}")

# ===================== 2. 构建样本列表 =====================
def time_to_seconds(t_str):
    parts = list(map(int, str(t_str).split(':')))
    if len(parts) == 2: return parts[0]*60 + parts[1]
    elif len(parts) == 3: return parts[0]*3600 + parts[1]*60 + parts[2]
    return 0.0

# ---------- 长音频标注片段 ----------
long_csv = pd.read_csv(CSV_FILE)
long_csv['start_sec'] = long_csv['start'].apply(time_to_seconds)
long_csv['end_sec']   = long_csv['end'].apply(time_to_seconds)

file_annots = {}
for _, row in long_csv.iterrows():
    fname = row['filename']
    start_s = int(row['start_sec'] * SAMPLE_RATE)
    end_s   = int(row['end_sec'] * SAMPLE_RATE)
    labels_str = str(row['primary_label'])
    labels = [x.strip() for x in labels_str.split(';') if x.strip()]
    vec = np.zeros(NUM_CLASSES, dtype=np.float32)
    for sp in labels:
        if sp in SPECIES_TO_IDX:
            vec[SPECIES_TO_IDX[sp]] = 1.0
    if fname not in file_annots:
        file_annots[fname] = []
    file_annots[fname].append((start_s, end_s, vec))

samples = []
for fname, annots in file_annots.items():
    max_end = max(e for _, e, _ in annots)
    total_samples = max_end + FIXED_SAMPLES
    for offset in range(0, total_samples, FIXED_SAMPLES):
        seg_start = offset
        seg_end = offset + FIXED_SAMPLES
        seg_start_sec = seg_start / SAMPLE_RATE
        seg_end_sec   = seg_end / SAMPLE_RATE
        combined = np.zeros(NUM_CLASSES, dtype=np.float32)
        for a_start, a_end, a_vec in annots:
            a_start_sec = a_start / SAMPLE_RATE
            a_end_sec   = a_end / SAMPLE_RATE
            if a_start_sec < seg_end_sec and a_end_sec > seg_start_sec:
                combined = np.maximum(combined, a_vec)
        if combined.sum() == 0:
            continue           # 丢弃纯背景片段
        samples.append({
            'type': 'long_slice',
            'file': os.path.join(AUDIO_LONG_DIR, fname),
            'start_sample': seg_start,
            'end_sample': seg_end,
            'label': combined,
            'group': fname
        })

# ---------- 短音频文件 ----------
for sp_folder in os.listdir(AUDIO_SHORT_DIR):
    folder_path = os.path.join(AUDIO_SHORT_DIR, sp_folder)
    if not os.path.isdir(folder_path): continue
    if sp_folder not in SPECIES_TO_IDX: continue
    species_idx = SPECIES_TO_IDX[sp_folder]
    for audio_file in os.listdir(folder_path):
        if not audio_file.lower().endswith(('.ogg','.wav','.mp3')): continue
        fpath = os.path.join(folder_path, audio_file)
        label_vec = np.zeros(NUM_CLASSES, dtype=np.float32)
        label_vec[species_idx] = 1.0
        samples.append({
            'type': 'short_file',
            'file': fpath,
            'start_sample': None,
            'end_sample': None,
            'label': label_vec,
            'group': fpath
        })

print(f"总样本数: {len(samples)}")

# ===================== 3. 划分训练/验证集（按文件分组） =====================
groups = [s['group'] for s in samples]
stratify_labels = np.array([np.argmax(s['label']) if s['label'].sum()>0 else -1 for s in samples])
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
train_idx, val_idx = next(gss.split(samples, groups=groups))
train_samples = [samples[i] for i in train_idx]
val_samples   = [samples[i] for i in val_idx]
print(f"训练样本: {len(train_samples)}, 验证样本: {len(val_samples)}")

# ===================== 4. 音频处理工具 =====================
def load_audio_segment(sample_dict):
    if sample_dict['type'] == 'long_slice':
        offset = sample_dict['start_sample'] / SAMPLE_RATE
        duration = (sample_dict['end_sample'] - sample_dict['start_sample']) / SAMPLE_RATE
        try:
            wav, _ = librosa.load(sample_dict['file'], sr=SAMPLE_RATE, mono=True,
                                  offset=offset, duration=duration)
        except:
            wav = np.zeros(FIXED_SAMPLES, dtype=np.float32)
        if len(wav) < FIXED_SAMPLES:
            wav = np.pad(wav, (0, FIXED_SAMPLES-len(wav)))
        else:
            wav = wav[:FIXED_SAMPLES]
    else:  # short_file
        try:
            wav, _ = librosa.load(sample_dict['file'], sr=SAMPLE_RATE, mono=True)
        except:
            wav = np.zeros(FIXED_SAMPLES, dtype=np.float32)
        if len(wav) < FIXED_SAMPLES:
            wav = np.pad(wav, (0, FIXED_SAMPLES-len(wav)))
        else:
            start = (len(wav) - FIXED_SAMPLES) // 2
            wav = wav[start:start+FIXED_SAMPLES]
    return wav.astype(np.float32)

def generate_mel(wav_np):
    wav = torch.from_numpy(wav_np).unsqueeze(0)
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE, n_mels=N_MELS, n_fft=N_FFT,
        hop_length=HOP_LENGTH, f_min=F_MIN, f_max=F_MAX
    )(wav)
    mel_db = torchaudio.transforms.AmplitudeToDB()(mel).squeeze(0)
    return mel_db

# ===================== 5. 缓存数据集 =====================
class BirdClefCachedDataset(Dataset):
    def __init__(self, sample_list, cache_dir, mel_stats=None, is_train=True):
        self.samples = sample_list
        self.cache_dir = cache_dir
        self.mel_stats = mel_stats
        self.is_train = is_train
        os.makedirs(cache_dir, exist_ok=True)
        self.index = []

    def build_cache(self):
        for s in tqdm(self.samples, desc="缓存 Mel 频谱"):
            if s['type'] == 'long_slice':
                fname = os.path.basename(s['file'])
                cache_name = f"long_{fname}_{s['start_sample']}.pt"
            else:
                stem = os.path.splitext(os.path.basename(s['file']))[0]
                cache_name = f"short_{stem}.pt"
            cache_path = os.path.join(self.cache_dir, cache_name)
            if not os.path.exists(cache_path):
                wav = load_audio_segment(s)
                mel = generate_mel(wav)
                torch.save(mel, cache_path)
            label = torch.tensor(s['label'], dtype=torch.float32)
            self.index.append((cache_path, label))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        path, label = self.index[idx]
        mel = torch.load(path)
        # 时间掩码增强（仅训练时）
        if self.is_train and USE_TIME_MASKING:
            T = mel.shape[-1]
            if T > 20:
                mask_len = int(T * 0.1)
                mask_len = min(mask_len, T // 4)
                t0 = random.randint(0, T - mask_len)
                mel[:, t0:t0+mask_len] = mel.mean()
        # 标准化
        if self.mel_stats is not None:
            mean, std = self.mel_stats
            mel = (mel - mean) / (std + 1e-8)
        return mel.unsqueeze(0), label

# ===================== 6. 计算 Mel 统计量 =====================
def compute_mel_stats(index, batch_size=32):
    class SimpleLoader(Dataset):
        def __init__(self, index): self.index = index
        def __len__(self): return len(index)
        def __getitem__(self, idx):
            path, _ = self.index[idx]
            mel = torch.load(path).unsqueeze(0)
            return mel, 0
    loader = DataLoader(SimpleLoader(index), batch_size=batch_size, shuffle=False, num_workers=0)
    sum_, sum_sq, total_frames = 0.0, 0.0, 0
    for mel, _ in tqdm(loader, desc="计算 Mel 统计量", leave=False):
        B, C, M, T = mel.shape
        mel_flat = mel.view(B*T, M)
        sum_ += mel_flat.sum(dim=0)
        sum_sq += (mel_flat ** 2).sum(dim=0)
        total_frames += B * T
    mean = sum_ / total_frames
    var = (sum_sq / total_frames) - (mean ** 2)
    std = torch.sqrt(var)
    return mean.view(N_MELS, 1), std.view(N_MELS, 1)

# ===================== 7. 模型定义（EfficientNet-B2） =====================
def create_model(num_classes):
    # 自动从镜像下载预训练权重
    model = timm.create_model('efficientnet_b2', pretrained=True)
    # 修改第一层卷积：3通道 -> 1通道
    old_conv = model.conv_stem
    new_conv = nn.Conv2d(1, old_conv.out_channels, kernel_size=old_conv.kernel_size,
                         stride=old_conv.stride, padding=old_conv.padding, bias=False)
    with torch.no_grad():
        new_conv.weight.data = old_conv.weight.data.mean(dim=1, keepdim=True)
    model.conv_stem = new_conv
    # 替换分类头
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes)
    )
    return model

# ===================== 8. 评估函数 =====================
def compute_map(y_true, y_pred):
    ap_list = np.zeros(NUM_CLASSES, dtype=np.float64)
    for i in range(NUM_CLASSES):
        if y_true[:, i].sum() == 0:
            ap_list[i] = 0.0
        else:
            ap_list[i] = average_precision_score(y_true[:, i], y_pred[:, i])
    return np.mean(ap_list)

def evaluate(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            logits = model(x)
            probs = torch.sigmoid(logits)
            all_preds.append(probs.cpu().numpy())
            all_labels.append(y.numpy())
    y_true = np.vstack(all_labels)
    y_pred = np.vstack(all_preds)
    mAP = compute_map(y_true, y_pred)
    non_zero = (y_true.sum(axis=0) > 0).sum()
    print(f"验证集 {non_zero}/{NUM_CLASSES} 类有正样本, mAP={mAP:.6f}")
    return mAP

# ===================== 主程序 =====================
if __name__ == "__main__":
    # 创建缓存目录
    train_cache_dir = os.path.join(CACHE_DIR, "train")
    val_cache_dir   = os.path.join(CACHE_DIR, "val")

    train_ds = BirdClefCachedDataset(train_samples, train_cache_dir, is_train=True)
    val_ds   = BirdClefCachedDataset(val_samples, val_cache_dir, is_train=False)

    print("构建训练集缓存...")
    train_ds.build_cache()
    print("构建验证集缓存...")
    val_ds.build_cache()

    print("计算 Mel 全局均值与标准差...")
    mel_mean, mel_std = compute_mel_stats(train_ds.index, batch_size=BATCH_SIZE)
    train_ds.mel_stats = (mel_mean, mel_std)
    val_ds.mel_stats   = (mel_mean, mel_std)

    # DataLoader（Windows 下使用 num_workers=0）
    def collate_fn(batch):
        mels, labels = zip(*batch)
        max_time = max(m.shape[-1] for m in mels)
        padded = []
        for m in mels:
            pad_len = max_time - m.shape[-1]
            if pad_len > 0:
                m = torch.nn.functional.pad(m, (0, pad_len))
            padded.append(m)
        return torch.stack(padded, 0), torch.stack(labels, 0)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              collate_fn=collate_fn, num_workers=0, pin_memory=True)

    # 模型
    model = create_model(NUM_CLASSES).to(DEVICE)

    # 计算 pos_weight（基于训练集正负比例）
    train_labels = np.vstack([s['label'] for s in train_samples])
    pos_counts = train_labels.sum(axis=0)
    neg_counts = len(train_samples) - pos_counts
    pos_weight = torch.tensor(neg_counts / (pos_counts + 1e-6), dtype=torch.float32).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    best_map = 0.0
    best_epoch = -1
    for epoch in range(1, EPOCHS+1):
        model.train()
        total_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} Train", ncols=100)
        for x, y in loop:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        print("开始验证...")
        val_map = evaluate(model, val_loader)
        scheduler.step(val_map)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:2d} | Loss: {total_loss/len(train_loader):.4f} | Val mAP: {val_map:.6f} | LR: {current_lr:.2e}")

        if val_map > best_map:
            best_map = val_map
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_map': best_map,
                'mel_mean': mel_mean,
                'mel_std': mel_std,
                'label_list': ALL_SPECIES
            }, os.path.join(BASE_PATH, "best_model.pth"))
            print(f"  -> 保存最佳模型 (mAP={best_map:.6f})")

    print(f"\n训练结束。最佳 mAP = {best_map:.6f} (epoch {best_epoch})")