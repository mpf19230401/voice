import numpy as np
import pandas as pd
import librosa
from scipy.stats import skew, kurtosis
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ======================== 1. 特征提取核心函数 ========================
def extract_features(audio, sr=32000, n_mfcc=20, n_fft=2048, hop_length=512, use_pyin=False):
    """
    从音频数组中提取 155 维手工特征。
    参数:
        audio   : 1D numpy 数组
        sr      : 采样率
        use_pyin: 是否使用慢但更准的 pyin（推荐 False 使用 yin 加速）
    返回:
        特征向量 (155,) 或 None（若音频太短）
    """
    if len(audio) < n_fft:
        return None

    # ---- MFCC (7*20=140 维) ----
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length)
    mfcc_stats = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        skew(mfcc, axis=1, bias=False),
        kurtosis(mfcc, axis=1, bias=False),
        np.median(mfcc, axis=1),
        np.max(mfcc, axis=1),
        np.min(mfcc, axis=1)
    ])

    # ---- 音量 ----
    rms = librosa.feature.rms(y=audio, frame_length=n_fft, hop_length=hop_length)[0]
    volume_mean = np.mean(rms)
    volume_std  = np.std(rms)

    # ---- 音高 ----
    if use_pyin:
        try:
            f0, voiced_flag, _ = librosa.pyin(audio, fmin=librosa.note_to_hz('C2'),
                                              fmax=librosa.note_to_hz('C7'), sr=sr)
            f0_voiced = f0[voiced_flag] if voiced_flag is not None else np.array([])
        except:
            f0_voiced = np.array([])
    else:
        f0 = librosa.yin(audio, fmin=librosa.note_to_hz('C2'),
                         fmax=librosa.note_to_hz('C7'), sr=sr)
        f0_voiced = f0[f0 > 0]

    if len(f0_voiced) > 0:
        pitch_mean = np.mean(f0_voiced)
        pitch_std  = np.std(f0_voiced)
        pitch_max  = np.max(f0_voiced)
        pitch_min  = np.min(f0_voiced)
    else:
        pitch_mean = pitch_std = pitch_max = pitch_min = 0.0

    # ---- 音色 ----
    # 频谱质心
    spec_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    cent_mean = np.mean(spec_centroid)
    cent_std  = np.std(spec_centroid)
    # 频谱带宽
    spec_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    band_mean = np.mean(spec_bandwidth)
    band_std  = np.std(spec_bandwidth)
    # 频谱平坦度
    spec_flatness = librosa.feature.spectral_flatness(y=audio, n_fft=n_fft, hop_length=hop_length)[0]
    flat_mean = np.mean(spec_flatness)

    # ---- 节奏 / 语速 ----
    # 过零率
    zcr = librosa.feature.zero_crossing_rate(audio, frame_length=n_fft, hop_length=hop_length)[0]
    zcr_mean = np.mean(zcr)
    zcr_std  = np.std(zcr)
    # 频谱滚降
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length)[0]
    rolloff_mean = np.mean(rolloff)
    rolloff_std  = np.std(rolloff)

    # ---- 组装 (140 + 15 = 155 维) ----
    feature_vector = np.concatenate([
        mfcc_stats,
        [volume_mean, volume_std],
        [pitch_mean, pitch_std, pitch_max, pitch_min],
        [cent_mean, cent_std],
        [band_mean, band_std],
        [flat_mean],
        [zcr_mean, zcr_std],
        [rolloff_mean, rolloff_std]
    ])
    return feature_vector.astype(np.float32)


# ======================== 2. 批量特征提取（带进度条）========================
def build_features(base_path, max_short_files=None, use_pyin=False):
    """
    从长音频和短音频批量提取特征。
    参数:
        base_path       : 数据集根目录 (包含 train_soundscapes/ 和 train_audio/)
        max_short_files : 限制短音频使用数量 (None = 全部)
        use_pyin        : 音高提取方法 (False 速度更快)
    返回:
        X : 特征矩阵 (n_samples, 155)
        y : 多热标签矩阵 (n_samples, num_classes)
    """
    AUDIO_LONG  = base_path / "train_soundscapes"
    AUDIO_SHORT = base_path / "train_audio"

    # ----- 读取物种列表 -----
    sample_sub = pd.read_csv(base_path / "sample_submission.csv")
    all_species = sample_sub.columns[1:].tolist()
    NUM_CLASSES = len(all_species)
    species_to_idx = {sp: i for i, sp in enumerate(all_species)}
    print(f"物种总数: {NUM_CLASSES}")

    # ----- 辅助函数 -----
    def labels_to_multihot(label_str):
        if pd.isna(label_str):
            return np.zeros(NUM_CLASSES, dtype=np.float32)
        labels = [x.strip() for x in str(label_str).split(';') if x.strip()]
        vec = np.zeros(NUM_CLASSES, dtype=np.float32)
        for lbl in labels:
            if lbl in species_to_idx:
                vec[species_to_idx[lbl]] = 1.0
        return vec

    def time_str_to_sec(t):
        try:
            parts = str(t).strip().split(':')
            if len(parts) == 3:
                return float(parts[0])*3600 + float(parts[1])*60 + float(parts[2])
            elif len(parts) == 2:
                return float(parts[0])*60 + float(parts[1])
        except:
            return np.nan

    # ========== 处理长音频 ==========
    print("\n>>> 1/2：处理长音频（标注文件）...")
    long_labels = pd.read_csv(base_path / "train_soundscapes_labels.csv")
    long_labels['start_sec'] = long_labels['start'].apply(time_str_to_sec)
    long_labels['end_sec']   = long_labels['end'].apply(time_str_to_sec)
    long_labels.dropna(subset=['start_sec', 'end_sec'], inplace=True)
    long_labels['label_vec'] = long_labels['primary_label'].apply(labels_to_multihot)

    long_features = []
    long_label_list = []

    # 外层进度条：按标注文件名遍历
    file_groups = list(long_labels.groupby('filename'))
    for fname, group in tqdm(file_groups, desc="长音频文件处理", unit="file"):
        fpath = AUDIO_LONG / fname
        if not fpath.exists():
            continue
        audio, _ = librosa.load(str(fpath), sr=32000, mono=True)
        clip_samples = int(5.0 * 32000)   # 5秒片段

        for start in range(0, len(audio), clip_samples):
            end = start + clip_samples
            if end > len(audio):
                break
            clip = audio[start:end]
            clip_start_sec = start / 32000
            clip_end_sec   = end / 32000

            # 合并重叠标签
            combined = np.zeros(NUM_CLASSES, dtype=np.float32)
            for _, row in group.iterrows():
                if row['start_sec'] < clip_end_sec and row['end_sec'] > clip_start_sec:
                    combined = np.maximum(combined, row['label_vec'])

            if combined.sum() == 0:       # 跳过纯背景片段
                continue

            feat = extract_features(clip, sr=32000, use_pyin=use_pyin)
            if feat is not None:
                long_features.append(feat)
                long_label_list.append(combined)

    print(f"长音频有效片段数: {len(long_features)}")

    # ========== 处理短音频 ==========
    print("\n>>> 2/2：处理短音频（每个文件一个物种）...")
    # 第一步：扫描所有短音频文件路径
    short_paths = []
    short_labels = []
    for sp_folder in AUDIO_SHORT.iterdir():
        if not sp_folder.is_dir():
            continue
        folder_species = sp_folder.name
        if folder_species not in species_to_idx:
            continue
        label_idx = species_to_idx[folder_species]
        for audio_path in sp_folder.glob("*"):
            if audio_path.suffix.lower() not in ['.ogg', '.wav', '.mp3']:
                continue
            short_paths.append(str(audio_path))
            lbl = np.zeros(NUM_CLASSES, dtype=np.float32)
            lbl[label_idx] = 1.0
            short_labels.append(lbl)

    # 可选限制数量
    if max_short_files and len(short_paths) > max_short_files:
        indices = np.random.choice(len(short_paths), max_short_files, replace=False)
        short_paths = [short_paths[i] for i in indices]
        short_labels = [short_labels[i] for i in indices]

    print(f"将处理短音频文件数: {len(short_paths)}")

    # 第二部：提取特征（内层进度条显示文件处理进度）
    short_features = []
    short_labels_clean = []
    target_len = int(5.0 * 32000)

    for fpath, lbl in tqdm(zip(short_paths, short_labels), total=len(short_paths),
                           desc="短音频特征提取", unit="file"):
        audio, _ = librosa.load(fpath, sr=32000, mono=True)
        # 统一长度
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)), mode='constant')
        else:
            start = (len(audio) - target_len) // 2
            audio = audio[start:start + target_len]

        feat = extract_features(audio, sr=32000, use_pyin=use_pyin)
        if feat is not None:
            short_features.append(feat)
            short_labels_clean.append(lbl)

    # ========== 合并与保存 ==========
    X = np.vstack([long_features, short_features]).astype(np.float32)
    y = np.vstack([long_label_list, short_labels_clean]).astype(np.float32)
    print(f"\n✅ 特征提取完成！")
    print(f"   特征矩阵 X 尺寸: {X.shape}")
    print(f"   标签矩阵 y 尺寸: {y.shape}")
    return X, y, all_species


# ======================== 3. 主程序入口 ========================
if __name__ == "__main__":
    # 请修改为你的实际数据集路径
    BASE_PATH = Path("C:/Users/axwy/Desktop/voice-bigwork/birdclef-2026")

    # 参数设置：
    #   max_short_files = 500   # 先测试 500 条，确认无误后改为 None 或 5000 等
    #   use_pyin = False        # False 会用较快的 yin 提取音高，速度提升 5 倍
    X, y, species = build_features(
        base_path=BASE_PATH,
        max_short_files=None,      # 【可调】限制短音频数量，None=全部
        use_pyin=False            # 【可调】False=快速模式
    )

    # 保存特征矩阵和标签矩阵
    np.save(BASE_PATH / "X_handcrafted.npy", X)
    np.save(BASE_PATH / "y_handcrafted.npy", y)
    print(f"特征数据已保存至: {BASE_PATH / 'X_handcrafted.npy'}")
    print(f"标签数据已保存至: {BASE_PATH / 'y_handcrafted.npy'}")