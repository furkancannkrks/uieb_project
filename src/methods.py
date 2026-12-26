"""Classical underwater image enhancement methods for the UIEB project.

Every enhancement function takes ONLY the raw image (RGB, uint8, HxWx3) and returns
an RGB uint8 image of the same size. No function ever receives the Ground Truth or
any statistic derived from it (no data leakage). All parameters are fixed constants;
the only image-dependent quantities are computed from the raw input itself (e.g. the
percentiles used by contrast stretching).

Pipelines are described as lists of "steps" (plain dicts) so that they can be pickled
to worker processes, serialised to JSON and rendered as readable labels.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

# ----------------------------------------------------------------------------------
# 1) Point / histogram operations
# ----------------------------------------------------------------------------------


def identity(img: np.ndarray) -> np.ndarray:
    """Baseline: raw image without processing."""
    return img.copy()


def _contrast_stretch_channel(ch: np.ndarray, low: float, high: float) -> np.ndarray:
    """Piecewise-linear contrast stretching: [r1, r2] -> [0, 255] with clipping.

    r1, r2 are the low/high percentiles of the channel itself (raw-image statistic).
    """
    r1, r2 = np.percentile(ch, (low, high))
    if r2 <= r1:
        return ch.copy()
    stretched = (ch.astype(np.float32) - r1) * (255.0 / (r2 - r1))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def rgb_contrast_stretch(img: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    """Per-channel RGB contrast stretching (also acts as a simple white balance)."""
    return np.stack([_contrast_stretch_channel(img[:, :, c], low, high) for c in range(3)], axis=2)


def rgb_hist_eq(img: np.ndarray) -> np.ndarray:
    """Histogram equalization applied independently to R, G and B."""
    return np.stack([cv2.equalizeHist(img[:, :, c]) for c in range(3)], axis=2)


def lab_l_hist_eq(img: np.ndarray) -> np.ndarray:
    """Histogram equalization on the CIE Lab L channel only (a, b untouched)."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def hsv_v_hist_eq(img: np.ndarray) -> np.ndarray:
    """Histogram equalization on the HSV V channel only (H, S untouched)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def lab_gamma(img: np.ndarray, gamma: float = 0.8) -> np.ndarray:
    """Power-law (gamma) transform s = 255 * (r/255)^gamma on the Lab L channel."""
    lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.LUT(lab[:, :, 0], lut)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def hsv_saturation(img: np.ndarray, factor: float = 1.05) -> np.ndarray:
    """Scale the HSV saturation channel by a constant factor (float HSV, clipped to [0, 1])."""
    f = img.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0.0, 1.0)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------------
# 2) Frequency-domain operations
# ----------------------------------------------------------------------------------


def _homomorphic_l(L: np.ndarray, gamma_l: float, gamma_h: float, c: float, d0_ratio: float) -> np.ndarray:
    """log -> 2D DFT -> Gaussian high-frequency-emphasis H(u,v) -> IDFT -> exp,
    followed by mean/std alignment to the ORIGINAL L channel (instead of NORM_MINMAX).
    """
    rows, cols = L.shape
    f = L.astype(np.float64) / 255.0
    log_img = np.log1p(f)

    # Pad (reflect) to an FFT-friendly size to reduce wrap-around artefacts.
    pr, pc = cv2.getOptimalDFTSize(rows), cv2.getOptimalDFTSize(cols)
    padded = cv2.copyMakeBorder(log_img, 0, pr - rows, 0, pc - cols, cv2.BORDER_REFLECT)
    F = np.fft.fftshift(np.fft.fft2(padded))

    u = np.arange(pr) - pr / 2.0
    v = np.arange(pc) - pc / 2.0
    V, U = np.meshgrid(v, u)
    D2 = U ** 2 + V ** 2
    d0 = max(d0_ratio * min(rows, cols), 1.0)
    H = (gamma_h - gamma_l) * (1.0 - np.exp(-c * D2 / (d0 ** 2))) + gamma_l

    g = np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))[:rows, :cols]
    out = np.expm1(g)

    # Global brightness/contrast of the raw L are preserved; only local structure changes.
    mu_o, sd_o = f.mean(), f.std()
    mu, sd = out.mean(), out.std()
    out = (out - mu) / (sd + 1e-8) * sd_o + mu_o
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def lab_homomorphic(img: np.ndarray, gamma_l: float = 0.9, gamma_h: float = 1.2,
                    c: float = 1.0, d0_ratio: float = 0.05) -> np.ndarray:
    """Corrected (soft) homomorphic filtering on the Lab L channel."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = _homomorphic_l(lab[:, :, 0], gamma_l, gamma_h, c, d0_ratio)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


# ----------------------------------------------------------------------------------
# 3) Spatial filtering: sharpening and denoising
# ----------------------------------------------------------------------------------

_LAPLACIAN_KERNEL = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)


def lab_laplacian_sharpen(img: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    """g = f - alpha * Laplacian(f) on the Lab L channel (centre coefficient negative)."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l_f = lab[:, :, 0].astype(np.float32)
    lap = cv2.filter2D(l_f, cv2.CV_32F, _LAPLACIAN_KERNEL)
    lab[:, :, 0] = np.clip(l_f - alpha * lap, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def nlm_denoise(img: np.ndarray, h: float = 3.0, h_color: float = 3.0,
                template: int = 7, search: int = 21) -> np.ndarray:
    """Non-Local Means (OpenCV colored variant; works internally in Lab)."""
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    out = cv2.fastNlMeansDenoisingColored(bgr, None, h, h_color, template, search)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def gaussian_denoise(img: np.ndarray, ksize: int = 3, sigma: float = 0.8) -> np.ndarray:
    """Light Gaussian low-pass smoothing."""
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)


def median_denoise(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Median filter (salt-and-pepper / impulse noise)."""
    return cv2.medianBlur(img, ksize)


# ----------------------------------------------------------------------------------
# 4) Step / pipeline machinery
# ----------------------------------------------------------------------------------

# Canonical pipeline order ("slot"): pre-denoise -> CS -> post-denoise -> gamma -> sat -> sharpen
SLOT_PRE_DENOISE, SLOT_CS, SLOT_POST_DENOISE, SLOT_TONE, SLOT_SAT, SLOT_SHARP = 0, 10, 20, 30, 40, 50


def _fmt(x: float) -> str:
    return f"{x:g}"


# op -> (function, default slot, label function)
OPS = {
    "identity": (identity, 0, lambda p: "Raw"),
    "rgb_he": (rgb_hist_eq, 0, lambda p: "RGB_HistEq"),
    "lab_he": (lab_l_hist_eq, 0, lambda p: "Lab_L_HistEq"),
    "hsv_he": (hsv_v_hist_eq, 0, lambda p: "HSV_V_HistEq"),
    "cs": (rgb_contrast_stretch, SLOT_CS, lambda p: f"RGB_CS({_fmt(p['low'])},{_fmt(p['high'])})"),
    "lab_gamma": (lab_gamma, SLOT_TONE, lambda p: f"Lab_Gamma({p['gamma']:.2f})"),
    "lab_homo": (lab_homomorphic, SLOT_TONE,
                 lambda p: f"Lab_Homomorphic(gL={_fmt(p['gamma_l'])},gH={_fmt(p['gamma_h'])})"),
    "lab_laplacian": (lab_laplacian_sharpen, SLOT_SHARP, lambda p: f"Lab_Laplacian(a={p['alpha']:.2f})"),
    "nlm": (nlm_denoise, SLOT_POST_DENOISE, lambda p: f"NLM(h={_fmt(p['h'])})"),
    "gaussian": (gaussian_denoise, SLOT_POST_DENOISE,
                 lambda p: f"Gaussian({p['ksize']}x{p['ksize']},s={_fmt(p['sigma'])})"),
    "median": (median_denoise, SLOT_POST_DENOISE, lambda p: f"Median({p['ksize']}x{p['ksize']})"),
    "hsv_sat": (hsv_saturation, SLOT_SAT, lambda p: f"HSV_Sat(x{p['factor']:.2f})"),
}

DENOISE_OPS = ("nlm", "gaussian", "median")


def step(op: str, slot: int | None = None, **params) -> dict:
    """Create a pipeline step. `slot` defines its position in the canonical order."""
    if op not in OPS:
        raise KeyError(op)
    return {"op": op, "params": params, "slot": OPS[op][1] if slot is None else slot}


def apply_pipeline(img: np.ndarray, steps: list[dict]) -> np.ndarray:
    """Apply steps sequentially to the RAW image only."""
    out = img
    for s in steps:
        out = OPS[s["op"]][0](out, **s["params"])
    return out


def step_label(s: dict) -> str:
    return OPS[s["op"]][2](s["params"])


def pipeline_label(steps: list[dict]) -> str:
    return " -> ".join(step_label(s) for s in steps)


def pipeline_key(steps: list[dict]) -> str:
    return json.dumps([[s["op"], s["params"]] for s in steps], sort_keys=True)


def insert_step(steps: list[dict], new: dict) -> list[dict]:
    """Insert a step respecting canonical slot order (stable)."""
    return sorted([*steps, new], key=lambda s: s["slot"])


# ----------------------------------------------------------------------------------
# 5) Experiment definitions
# ----------------------------------------------------------------------------------

BASELINE_NAME = "Baseline_Raw"


def single_methods() -> dict[str, list[dict]]:
    """Part A: single-method ablation (fixed, un-tuned parameters)."""
    return {
        BASELINE_NAME: [step("identity")],
        "RGB_HistEq": [step("rgb_he")],
        "Lab_L_HistEq": [step("lab_he")],
        "HSV_V_HistEq": [step("hsv_he")],
        "RGB_CS(1,99)": [step("cs", low=1.0, high=99.0)],
        "Lab_Gamma(0.80)": [step("lab_gamma", gamma=0.8)],
        "Lab_Homomorphic_v2": [step("lab_homo", gamma_l=0.9, gamma_h=1.2, c=1.0, d0_ratio=0.05)],
    }


CS_PERCENTILES = [(0.2, 99.8), (0.5, 99.5), (1.0, 99.0), (2.0, 98.0)]
GAMMAS = [0.85, 0.90, 0.95, 1.05, 1.10]  # 0.85 kept as reference to the pre-test
LAPLACIAN_ALPHAS = [0.05, 0.10, 0.15]
SAT_FACTORS = [0.80, 0.85, 0.90, 0.95, 1.05, 1.10]


def cs_grid() -> list[list[dict]]:
    return [[step("cs", low=lo, high=hi)] for lo, hi in CS_PERCENTILES]


def denoise_variants() -> list[dict]:
    """Each denoiser both before (pre) and after (post) contrast stretching."""
    base = [
        ("nlm", dict(h=3.0, h_color=3.0, template=7, search=21)),
        ("gaussian", dict(ksize=3, sigma=0.8)),
        ("median", dict(ksize=3)),
    ]
    out = []
    for op, p in base:
        out.append(step(op, slot=SLOT_PRE_DENOISE, **p))
        out.append(step(op, slot=SLOT_POST_DENOISE, **p))
    return out


def family_steps() -> dict[str, list[dict]]:
    """Part B: candidate add-on steps grouped by family (added on top of CS*)."""
    return {
        "Gamma": [step("lab_gamma", gamma=g) for g in GAMMAS],
        "Sharpen": [step("lab_laplacian", alpha=a) for a in LAPLACIAN_ALPHAS],
        "Denoise": denoise_variants(),
        "Saturation": [step("hsv_sat", factor=f) for f in SAT_FACTORS],
    }


def describe_step_position(s: dict) -> str:
    if s["op"] in DENOISE_OPS:
        return "before CS" if s["slot"] < SLOT_CS else "after CS"
    return ""
