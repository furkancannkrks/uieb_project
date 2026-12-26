import os
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

RAW_DIR = "data/raw"
GT_DIR = "data/reference"
LIMIT = 100  # İlk deneme için 100; tüm set (890 görsel) için None yap


def contrast_stretch_channel(ch, low_pct=1, high_pct=99):
    """Week 3.1: Piecewise-linear contrast stretching (r1, r2 -> 0, 255)."""
    r1, r2 = np.percentile(ch, (low_pct, high_pct))
    if r2 <= r1:
        return ch.copy()
    stretched = (ch.astype(np.float32) - r1) * (255.0 / (r2 - r1))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def rgb_contrast_stretch(img):
    """Week 3.1 + Week 7: Her RGB kanalını ayrı gererek renk dengesini düzeltir."""
    return np.stack([contrast_stretch_channel(img[:, :, c]) for c in range(3)], axis=2)


def rgb_hist_eq(img):
    """Week 3.1 + Week 7: R, G, B kanallarına ayrı Histogram Equalization."""
    return np.stack([cv2.equalizeHist(img[:, :, c]) for c in range(3)], axis=2)


def lab_l_hist_eq(img):
    """Week 7: CIE Lab uzayında sadece L (Luminance) kanalına Histogram Equalization."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def lab_gamma(img, gamma=0.8):
    """Week 3.1 + Week 7: Lab L kanalında Power-Law (Gamma) dönüşümü."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l_norm = lab[:, :, 0].astype(np.float32) / 255.0
    lab[:, :, 0] = np.clip((l_norm ** gamma) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def homomorphic_channel(ch, gamma_l=0.7, gamma_h=1.3, c=1.0, d0=30.0):
    """Week 5: Log -> 2D DFT -> Homomorphic H(u,v) -> IDFT -> Exp + Min-Max ölçekleme."""
    rows, cols = ch.shape
    log_img = np.log1p(ch.astype(np.float64) / 255.0)
    dft = np.fft.fftshift(np.fft.fft2(log_img))

    u = np.arange(rows) - rows / 2.0
    v = np.arange(cols) - cols / 2.0
    V, U = np.meshgrid(v, u)
    D2 = U**2 + V**2
    H = (gamma_h - gamma_l) * (1.0 - np.exp(-c * (D2 / (d0**2)))) + gamma_l

    filtered = np.real(np.fft.ifft2(np.fft.ifftshift(dft * H)))
    exp_img = np.expm1(filtered)
    return cv2.normalize(exp_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def lab_homomorphic(img):
    """Week 5 + Week 7: Lab L kanalında Homomorphic Filtering."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = homomorphic_channel(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def laplacian_sharpen_lab(img, alpha=0.15):
    """Week 3.2 + Week 7: Lab L kanalında hafif Laplacian keskinleştirme."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l_f = lab[:, :, 0].astype(np.float32)
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    lap = cv2.filter2D(l_f, cv2.CV_32F, kernel)
    sharp = np.clip(l_f - alpha * lap, 0, 255).astype(np.uint8)
    lab[:, :, 0] = sharp
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def pipeline_cs_gamma(img):
    """Adım 1: RGB Contrast Stretch -> Adım 2: Lab L Gamma."""
    return lab_gamma(rgb_contrast_stretch(img), gamma=0.85)


def pipeline_cs_homo_sharp(img):
    """Adım 1: RGB Contrast Stretch -> Adım 2: Lab Homomorphic -> Adım 3: Hafif Laplacian."""
    step1 = rgb_contrast_stretch(img)
    step2 = lab_homomorphic(step1)
    return laplacian_sharpen_lab(step2, alpha=0.1)


METHODS = {
    "0_Baseline_Raw": lambda x: x,
    "1_RGB_HistEq": rgb_hist_eq,
    "2_Lab_L_HistEq": lab_l_hist_eq,
    "3_RGB_ContrastStretch": rgb_contrast_stretch,
    "4_Lab_Gamma_0.8": lambda x: lab_gamma(x, gamma=0.8),
    "5_Lab_Homomorphic": lab_homomorphic,
    "6_Pipe_CS+Gamma": pipeline_cs_gamma,
    "7_Pipe_CS+Homo+Sharp": pipeline_cs_homo_sharp,
}


def main():
    raw_files = set(os.listdir(RAW_DIR))
    gt_files = set(os.listdir(GT_DIR))
    common = sorted(raw_files & gt_files)

    if LIMIT is not None:
        common = common[:LIMIT]

    print(f"Raw: {len(raw_files)} | GT: {len(gt_files)} | Test edilen eşleşen çift: {len(common)}\n")
    if not common:
        print("HATA: Eşleşen dosya bulunamadı. Klasör yollarını ve alt klasörleri kontrol et.")
        return

    scores = {name: {"psnr": [], "ssim": []} for name in METHODS}

    for idx, fname in enumerate(common, 1):
        raw_bgr = cv2.imread(os.path.join(RAW_DIR, fname))
        gt_bgr = cv2.imread(os.path.join(GT_DIR, fname))
        if raw_bgr is None or gt_bgr is None:
            continue
        if raw_bgr.shape != gt_bgr.shape:
            gt_bgr = cv2.resize(gt_bgr, (raw_bgr.shape[1], raw_bgr.shape[0]))

        raw = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
        gt = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)

        for name, fn in METHODS.items():
            out = fn(raw)
            scores[name]["psnr"].append(psnr(gt, out, data_range=255))
            scores[name]["ssim"].append(ssim(gt, out, channel_axis=2, data_range=255))

        if idx % 25 == 0 or idx == len(common):
            print(f"İşlenen: {idx}/{len(common)}")

    print(f"\n{'Yöntem':<24} | {'Ort. PSNR (dB)':>14} | {'Ort. SSIM':>10}")
    print("-" * 56)
    for name in METHODS:
        mean_p = np.mean(scores[name]["psnr"])
        mean_s = np.mean(scores[name]["ssim"])
        print(f"{name:<24} | {mean_p:>14.3f} | {mean_s:>10.4f}")


if __name__ == "__main__":
    main()