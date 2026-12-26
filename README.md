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
_(`python run_experiments.py` çalıştırıldığında otomatik doldurulur.)_
<!-- RESULTS_END -->

Ayrıntılı tablolar, parametre taraması ve teknik bulgular: [`results/summary.md`](results/summary.md).
