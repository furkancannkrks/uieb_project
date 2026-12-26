# UIEB – Klasik Yöntemlerle Sualtı Görüntü İyileştirme

Lisans düzeyi **Image Processing** dersi projesi. Amaç, sualtı görüntülerindeki renk kayması (kırmızının
soğurulması, mavi-yeşil baskınlık), düşük kontrast ve bulanıklığı **yalnızca klasik görüntü işleme
yöntemleriyle** (derin öğrenme, DCP, Retinex vb. olmadan) iyileştirmek ve sonuçları Ground Truth'a göre
PSNR / SSIM ile nesnel olarak karşılaştırmaktır.

## Veri seti

**UIEB – Underwater Image Enhancement Benchmark** (890 ham görüntü + referans/Ground Truth).

> C. Li, C. Guo, W. Ren, R. Cong, J. Hou, S. Kwong, D. Tao, "An Underwater Image Enhancement Benchmark
> Dataset and Beyond," *IEEE Transactions on Image Processing*, vol. 29, pp. 4376–4389, 2019 (2020).
> https://li-chongyi.github.io/proj_benchmark.html

Beklenen klasör yapısı (veri git'e dahil değildir):

```
data/raw/        # 890 ham görüntü
data/reference/  # aynı dosya adlarıyla 890 referans görüntü
```

## Kullanılan yöntemler (ders kapsamı)

| Grup | Yöntemler |
|---|---|
| Nokta / histogram | Kanal bazlı RGB Contrast Stretching, Power-Law (Gamma, Lab L), Histogram Equalization (RGB / CIE Lab L / HSV V) |
| Renk uzayı | RGB, CIE Lab, HSV (S kanalı doygunluk ölçekleme) |
| Frekans alanı | Log → 2D DFT → Gaussian yüksek-frekans vurgulu Homomorphic filtre → IDFT → exp (Lab L) |
| Uzamsal filtre | Laplacian keskinleştirme, Gaussian, Median, Non-Local Means gürültü giderme |

## Deney protokolü (sızıntı ve aşırı uyum önlemleri)

- Sıralı dosya listesi `seed=42` ile deterministik karıştırılır → **150 tuning / 740 held-out test** (`results/split.csv`).
- İyileştirme fonksiyonları **yalnızca ham görüntüyü** alır; GT sadece metrik hesabı ve görselleştirmede okunur.
- Tüm parametre taramaları ve Final pipeline seçimi (greedy forward selection) **yalnızca tuning** alt kümesinde yapılır.
  Bir adım ancak (ΔPSNR ≥ +0.05 dB ve ΔSSIM ≥ −0.002) veya (ΔSSIM ≥ +0.003 ve ΔPSNR ≥ −0.05 dB) ise eklenir.
- Nihai metrikler held-out test (740) ve tüm set (890) için ayrı raporlanır.
- `Avg_Time_ms`: tek çekirdekte (`cv2.setNumThreads(1)`), 50 test görseli üzerinde warmup sonrası ayrı bir zamanlama geçişi.

## Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install opencv-python numpy scikit-image matplotlib
```

## Çalıştırma

```powershell
# Uçtan uca tüm deneyler (tuning -> final seçimi -> test/full metrikleri -> figürler -> summary.md)
.\.venv\Scripts\python.exe run_experiments.py

# Duman testi (30 tuning + 30 test görseli, çıktı: results_limit30/)
.\.venv\Scripts\python.exe run_experiments.py --limit 30

# Sadece tekil yöntemlerin hızlı değerlendirmesi
.\.venv\Scripts\python.exe -m src.evaluate --limit 50

# benchmark.py ile tutarlılık kontrolü (ilk 100 sıralı görsel)
.\.venv\Scripts\python.exe -m src.evaluate --check-benchmark
```

Seçenekler: `--workers K` (paralel süreç sayısı, varsayılan CPU−1), `--timing-n 50`, `--skip-figures`, `--out DIR`.

## Proje yapısı

```
benchmark.py          # ilk ön test betiği (referans)
run_experiments.py    # ana giriş noktası
src/methods.py        # klasik yöntemler + pipeline tanımları
src/evaluate.py       # eşleştirme, split, PSNR/SSIM, zamanlama, CSV
src/visualize.py      # 300 DPI figürler
results/
  tuning_grid.csv, metrics_test_740.csv, metrics_full_890.csv, per_image_full_890.csv,
  split.csv, final_pipeline.json, summary.md, figures/*.png
```

## Özet sonuçlar

<!-- RESULTS_START -->
**Final pipeline:** `RGB_CS(0.5,99.5) -> HSV_Sat(x0.85)`

Held-out test (n = 740):

| Method | Mean_PSNR | Std_PSNR | Mean_SSIM | Std_SSIM | Delta_PSNR | Delta_SSIM | Avg_Time_ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline_Raw | 17.301 | 4.567 | 0.7656 | 0.1285 | 0.000 | 0.0000 | 0.29 |
| RGB_HistEq | 16.428 | 3.262 | 0.7826 | 0.1204 | -0.872 | 0.0169 | 2.19 |
| Lab_L_HistEq | 16.516 | 2.931 | 0.7554 | 0.1108 | -0.785 | -0.0102 | 5.28 |
| HSV_V_HistEq | 16.729 | 3.265 | 0.7589 | 0.1168 | -0.571 | -0.0068 | 2.39 |
| RGB_CS(1,99) | 21.541 | 4.979 | 0.8680 | 0.0861 | 4.240 | 0.1023 | 17.82 |
| Lab_Gamma(0.80) | 16.608 | 3.459 | 0.7620 | 0.1205 | -0.693 | -0.0037 | 5.08 |
| Lab_Homomorphic_v2 | 17.202 | 4.120 | 0.7861 | 0.1164 | -0.099 | 0.0204 | 79.07 |
| RGB_CS(0.5,99.5) | 21.685 | 5.625 | 0.8676 | 0.0873 | 4.385 | 0.1019 | 17.94 |
| RGB_CS(0.5,99.5) -> Lab_Gamma(0.95) | 22.004 | 5.447 | 0.8720 | 0.0797 | 4.703 | 0.1064 | 22.67 |
| RGB_CS(0.5,99.5) -> Lab_Laplacian(a=0.05) | 21.575 | 5.398 | 0.8633 | 0.0854 | 4.274 | 0.0976 | 25.06 |
| RGB_CS(0.5,99.5) -> NLM(h=3) | 21.412 | 5.277 | 0.8252 | 0.0919 | 4.112 | 0.0595 | 1084.95 |
| RGB_CS(0.5,99.5) -> HSV_Sat(x0.85) | 22.152 | 5.166 | 0.8828 | 0.0776 | 4.852 | 0.1172 | 31.47 |

Full set (n = 890):

| Method | Mean_PSNR | Std_PSNR | Mean_SSIM | Std_SSIM | Delta_PSNR | Delta_SSIM | Avg_Time_ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline_Raw | 17.356 | 4.508 | 0.7676 | 0.1281 | 0.000 | 0.0000 | 0.29 |
| RGB_HistEq | 16.473 | 3.272 | 0.7848 | 0.1190 | -0.883 | 0.0172 | 2.19 |
| Lab_L_HistEq | 16.569 | 2.947 | 0.7586 | 0.1092 | -0.787 | -0.0090 | 5.28 |
| HSV_V_HistEq | 16.754 | 3.274 | 0.7609 | 0.1152 | -0.602 | -0.0068 | 2.39 |
| RGB_CS(1,99) | 21.566 | 4.974 | 0.8692 | 0.0848 | 4.210 | 0.1016 | 17.82 |
| Lab_Gamma(0.80) | 16.696 | 3.450 | 0.7640 | 0.1206 | -0.659 | -0.0036 | 5.08 |
| Lab_Homomorphic_v2 | 17.265 | 4.093 | 0.7883 | 0.1159 | -0.091 | 0.0207 | 79.07 |
| RGB_CS(0.5,99.5) | 21.715 | 5.628 | 0.8689 | 0.0858 | 4.359 | 0.1013 | 17.94 |
| RGB_CS(0.5,99.5) -> Lab_Gamma(0.95) | 22.029 | 5.426 | 0.8734 | 0.0781 | 4.674 | 0.1058 | 22.67 |
| RGB_CS(0.5,99.5) -> Lab_Laplacian(a=0.05) | 21.606 | 5.400 | 0.8648 | 0.0839 | 4.250 | 0.0971 | 25.06 |
| RGB_CS(0.5,99.5) -> NLM(h=3) | 21.442 | 5.280 | 0.8268 | 0.0908 | 4.087 | 0.0592 | 1084.95 |
| RGB_CS(0.5,99.5) -> HSV_Sat(x0.85) | 22.200 | 5.166 | 0.8844 | 0.0758 | 4.844 | 0.1167 | 31.47 |

<!-- RESULTS_END -->

Ayrıntılı tablolar, parametre taraması ve teknik bulgular: [`results/summary.md`](results/summary.md).
