import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score, roc_auc_score
import timm
import warnings
warnings.filterwarnings('ignore')

# ===================== 配置（需与训练时完全一致） =====================
BASE_PATH = "./birdclef-2026"              # 你的数据集路径
AUDIO_LONG_DIR  = os.path.join(BASE_PATH, "train_soundscapes")
AUDIO_SHORT_DIR = os.path.join(BASE_PATH, "train_audio")
CSV_FILE        = os.path.join(BASE_PATH, "train_soundscapes_labels.csv")
SAMPLE_SUB      = os.path.join(BASE_PATH, "sample_submission.csv")
CACHE_DIR       = os.path.join(BASE_PATH, "mel_cache")   # 与训练相同的缓存目录

BATCH_SIZE      = 32
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED            = 42

# Mel 参数（必须与训练时完全相同）
SAMPLE_RATE = 32000
N_MELS      = 128
N_FFT       = 1024
HOP_LENGTH  = 320
F_MIN       = 50
F_MAX       = 14000
FIXED_SEC   = 5.0
FIXED_SAMPLES = int(SAMPLE_RATE * FIXED_SEC)

# 检查点路径
CHECKPOINT_PATH = os.path.join(BASE_PATH, "best_model.pth")

# 固定随机种子（保证数据划分可复现）
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ===================== 1. 加载标签列表和模型配置 =====================
checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
ALL_SPECIES = checkpoint['label_list']          # 物种名称列表，顺序与训练一致
mel_mean = checkpoint['mel_mean'].cpu()        # (128, 1) 张量
mel_std  = checkpoint['mel_std'].cpu()         # (128, 1) 张量
NUM_CLASSES = len(ALL_SPECIES)
SPECIES_TO_IDX = {sp: i for i, sp in enumerate(ALL_SPECIES)}
print(f"物种数量: {NUM_CLASSES}")

# ===================== 2. 重新构建样本列表（与训练完全相同的逻辑） =====================
def time_to_seconds(t_str):
    parts = list(map(int, str(t_str).split(':')))
    if len(parts) == 2:
        return parts[0]*60 + parts[1]
    elif len(parts) == 3:
        return parts[0]*3600 + parts[1]*60 + parts[2]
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
        combined = np.zeros(NUM_CLASSES, dtype=np.float32)
        for a_start, a_end, a_vec in annots:
            a_start_sec = a_start / SAMPLE_RATE
            a_end_sec   = a_end / SAMPLE_RATE
            seg_start_sec = seg_start / SAMPLE_RATE
            seg_end_sec   = seg_end / SAMPLE_RATE
            if a_start_sec < seg_end_sec and a_end_sec > seg_start_sec:
                combined = np.maximum(combined, a_vec)
        if combined.sum() == 0:
            continue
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
    if not os.path.isdir(folder_path):
        continue
    if sp_folder not in SPECIES_TO_IDX:
        continue
    species_idx = SPECIES_TO_IDX[sp_folder]
    for audio_file in os.listdir(folder_path):
        if not audio_file.lower().endswith(('.ogg','.wav','.mp3')):
            continue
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

# ===================== 3. 划分验证集（与训练时相同的划分） =====================
groups = [s['group'] for s in samples]
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
train_idx, val_idx = next(gss.split(samples, groups=groups))
val_samples = [samples[i] for i in val_idx]
print(f"验证样本数: {len(val_samples)}")

# ===================== 4. 加载缓存的 Mel 频谱（复用训练时生成的缓存） =====================
class CachedValDataset(Dataset):
    """仅用于推理，不进行增强，不参与缓存构建（假设缓存已存在）"""
    def __init__(self, sample_list, cache_dir, mel_mean, mel_std):
        self.mel_mean = mel_mean
        self.mel_std = mel_std
        self.index = []
        for s in sample_list:
            if s['type'] == 'long_slice':
                fname = os.path.basename(s['file'])
                cache_name = f"long_{fname}_{s['start_sample']}.pt"
            else:
                stem = os.path.splitext(os.path.basename(s['file']))[0]
                cache_name = f"short_{stem}.pt"
            cache_path = os.path.join(cache_dir, cache_name)
            if not os.path.exists(cache_path):
                raise FileNotFoundError(f"缓存文件缺失: {cache_path}，请先运行训练脚本生成缓存。")
            label = torch.tensor(s['label'], dtype=torch.float32)
            self.index.append((cache_path, label))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        path, label = self.index[idx]
        mel = torch.load(path)
        # 标准化
        mel = (mel - self.mel_mean) / (self.mel_std + 1e-8)
        return mel.unsqueeze(0), label

val_cache_dir = os.path.join(CACHE_DIR, "val")
val_ds = CachedValDataset(val_samples, val_cache_dir, mel_mean, mel_std)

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

val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                        collate_fn=collate_fn, num_workers=0, pin_memory=True)

# ===================== 5. 加载模型 =====================
def create_model(num_classes):
    model = timm.create_model('efficientnet_b2', pretrained=False)
    # 修改第一层为单通道
    old_conv = model.conv_stem
    new_conv = nn.Conv2d(1, old_conv.out_channels,
                         kernel_size=old_conv.kernel_size,
                         stride=old_conv.stride,
                         padding=old_conv.padding,
                         bias=False)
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

model = create_model(NUM_CLASSES).to(DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print("模型加载成功")

# ===================== 6. 推理并计算指标 =====================
all_preds, all_labels = [], []
with torch.no_grad():
    for x, y in val_loader:
        x = x.to(DEVICE)
        logits = model(x)
        probs = torch.sigmoid(logits)
        all_preds.append(probs.cpu().numpy())
        all_labels.append(y.numpy())

y_true = np.vstack(all_labels)
y_pred = np.vstack(all_preds)

# 宏平均 AP (cMAP)
ap_list = np.zeros(NUM_CLASSES, dtype=np.float64)
for i in range(NUM_CLASSES):
    if y_true[:, i].sum() == 0:
        ap_list[i] = 0.0
    else:
        ap_list[i] = average_precision_score(y_true[:, i], y_pred[:, i])
cMAP = np.mean(ap_list)

# 宏平均 ROC-AUC
auc_list = np.zeros(NUM_CLASSES, dtype=np.float64)
for i in range(NUM_CLASSES):
    if y_true[:, i].sum() == 0 or y_true[:, i].sum() == len(y_true):
        auc_list[i] = np.nan
    else:
        try:
            auc_list[i] = roc_auc_score(y_true[:, i], y_pred[:, i])
        except ValueError:
            auc_list[i] = np.nan
valid_auc = auc_list[~np.isnan(auc_list)]
macro_auc = np.mean(valid_auc) if len(valid_auc) > 0 else 0.0

non_zero = (y_true.sum(axis=0) > 0).sum()
print(f"验证集 {non_zero}/{NUM_CLASSES} 类有正样本")
print(f"宏平均 AP (cMAP)   : {cMAP:.6f}")
print(f"宏平均 ROC-AUC     : {macro_auc:.6f} （计算了 {len(valid_auc)} 个类别）")

# ===================== 7. 计算准确率相关的指标 =====================
# 将概率转换为二值预测，阈值 = 0.5
y_pred_binary = (y_pred >= 0.5).astype(int)

# 子集准确率：预测标签集合与真实标签集合完全一致的样本比例
exact_match = (y_pred_binary == y_true).all(axis=1).mean()
print(f"子集准确率 (Exact Match)   : {exact_match:.6f}")

# Hamming 分数：所有标签中预测正确的比例（最常用的多标签准确率）
hamming_score = (y_pred_binary == y_true).mean()
print(f"Hamming 分数              : {hamming_score:.6f}")

# 样本平均准确率：每个样本上正确标签比例的平均值
sample_accuracy = (y_pred_binary == y_true).mean(axis=1).mean()
print(f"样本平均准确率            : {sample_accuracy:.6f}")

# 可选：按类别打印准确率（每类预测正确的比例）
class_accuracy = (y_pred_binary == y_true).mean(axis=0)
print("各类准确率（前10类示例）:")
for i in range(min(10, NUM_CLASSES)):
    print(f"  {ALL_SPECIES[i]}: {class_accuracy[i]:.4f}")