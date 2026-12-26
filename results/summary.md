# UIEB – Klasik Görüntü İyileştirme: Sonuç Özeti

## Deney protokolü

- Veri: UIEB (Li et al., IEEE TIP 2019), eşleşen ham/GT çiftleri: 890.
- Bölme: sıralı dosya listesi → `seed=42` ile deterministik karıştırma → **150 tuning** / **740 held-out test** (`split.csv`).
- Tüm parametre seçimleri yalnızca tuning alt kümesinde yapıldı; iyileştirme fonksiyonları GT görmez.
- Greedy forward selection kuralı (mevcut pipeline'a göre, tuning): (ΔPSNR ≥ +0.05 dB **ve** ΔSSIM ≥ -0.002) **veya** (ΔSSIM ≥ +0.003 **ve** ΔPSNR ≥ -0.05 dB); en fazla 3 ek adım. Aday sıralaması: J = PSNR/0.05 + SSIM/0.003.
- `Avg_Time_ms`: ayrı tek çekirdek zamanlama geçişi (`cv2.setNumThreads(1)`, 50 test görseli, warmup sonrası, I/O hariç).
- Delta sütunları aynı alt kümedeki Baseline (Raw) ortalamasına göredir. Std = örneklem std (ddof=1).

## Önerilen Final Pipeline

**`RGB_CS(0.5,99.5) -> HSV_Sat(x0.85)`**

- Held-out test (740): PSNR **22.152 dB** (Δ +4.852), SSIM **0.8828** (Δ +0.1172).
- Tüm set (890): PSNR **22.200 dB** (Δ +4.844), SSIM **0.8844** (Δ +0.1167).
- Test görsellerinin %87.4'inde PSNR, %88.0'inde SSIM Raw'a göre arttı.

## Held-out test sonuçları (n = 740)

| Method | Role | Mean_PSNR | Std_PSNR | Mean_SSIM | Std_SSIM | Delta_PSNR | Delta_SSIM | Avg_Time_ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline_Raw | Baseline | 17.301 | 4.567 | 0.7656 | 0.1285 | 0.000 | 0.0000 | 0.29 |
| RGB_HistEq | Single | 16.428 | 3.262 | 0.7826 | 0.1204 | -0.872 | 0.0169 | 2.19 |
| Lab_L_HistEq | Single | 16.516 | 2.931 | 0.7554 | 0.1108 | -0.785 | -0.0102 | 5.28 |
| HSV_V_HistEq | Single | 16.729 | 3.265 | 0.7589 | 0.1168 | -0.571 | -0.0068 | 2.39 |
| RGB_CS(1,99) | Single | 21.541 | 4.979 | 0.8680 | 0.0861 | 4.240 | 0.1023 | 17.82 |
| Lab_Gamma(0.80) | Single | 16.608 | 3.459 | 0.7620 | 0.1205 | -0.693 | -0.0037 | 5.08 |
| Lab_Homomorphic_v2 | Single | 17.202 | 4.120 | 0.7861 | 0.1164 | -0.099 | 0.0204 | 79.07 |
| RGB_CS(0.5,99.5) | Backbone (CS*) | 21.685 | 5.625 | 0.8676 | 0.0873 | 4.385 | 0.1019 | 17.94 |
| RGB_CS(0.5,99.5) -> Lab_Gamma(0.95) | Family-best (Gamma) | 22.004 | 5.447 | 0.8720 | 0.0797 | 4.703 | 0.1064 | 22.67 |
| RGB_CS(0.5,99.5) -> Lab_Laplacian(a=0.05) | Family-best (Sharpen) | 21.575 | 5.398 | 0.8633 | 0.0854 | 4.274 | 0.0976 | 25.06 |
| RGB_CS(0.5,99.5) -> NLM(h=3) | Family-best (Denoise) | 21.412 | 5.277 | 0.8252 | 0.0919 | 4.112 | 0.0595 | 1084.95 |
| RGB_CS(0.5,99.5) -> HSV_Sat(x0.85) | Family-best (Saturation); Greedy step 1; FINAL | 22.152 | 5.166 | 0.8828 | 0.0776 | 4.852 | 0.1172 | 31.47 |

## Tüm set sonuçları (n = 890)

| Method | Role | Mean_PSNR | Std_PSNR | Mean_SSIM | Std_SSIM | Delta_PSNR | Delta_SSIM | Avg_Time_ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline_Raw | Baseline | 17.356 | 4.508 | 0.7676 | 0.1281 | 0.000 | 0.0000 | 0.29 |
| RGB_HistEq | Single | 16.473 | 3.272 | 0.7848 | 0.1190 | -0.883 | 0.0172 | 2.19 |
| Lab_L_HistEq | Single | 16.569 | 2.947 | 0.7586 | 0.1092 | -0.787 | -0.0090 | 5.28 |
| HSV_V_HistEq | Single | 16.754 | 3.274 | 0.7609 | 0.1152 | -0.602 | -0.0068 | 2.39 |
| RGB_CS(1,99) | Single | 21.566 | 4.974 | 0.8692 | 0.0848 | 4.210 | 0.1016 | 17.82 |
| Lab_Gamma(0.80) | Single | 16.696 | 3.450 | 0.7640 | 0.1206 | -0.659 | -0.0036 | 5.08 |
| Lab_Homomorphic_v2 | Single | 17.265 | 4.093 | 0.7883 | 0.1159 | -0.091 | 0.0207 | 79.07 |
| RGB_CS(0.5,99.5) | Backbone (CS*) | 21.715 | 5.628 | 0.8689 | 0.0858 | 4.359 | 0.1013 | 17.94 |
| RGB_CS(0.5,99.5) -> Lab_Gamma(0.95) | Family-best (Gamma) | 22.029 | 5.426 | 0.8734 | 0.0781 | 4.674 | 0.1058 | 22.67 |
| RGB_CS(0.5,99.5) -> Lab_Laplacian(a=0.05) | Family-best (Sharpen) | 21.606 | 5.400 | 0.8648 | 0.0839 | 4.250 | 0.0971 | 25.06 |
| RGB_CS(0.5,99.5) -> NLM(h=3) | Family-best (Denoise) | 21.442 | 5.280 | 0.8268 | 0.0908 | 4.087 | 0.0592 | 1084.95 |
| RGB_CS(0.5,99.5) -> HSV_Sat(x0.85) | Family-best (Saturation); Greedy step 1; FINAL | 22.200 | 5.166 | 0.8844 | 0.0758 | 4.844 | 0.1167 | 31.47 |

<details><summary>Tuning alt kümesi (n = 150) – aynı yöntemler</summary>

| Method | Role | Mean_PSNR | Std_PSNR | Mean_SSIM | Std_SSIM | Delta_PSNR | Delta_SSIM |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline_Raw | Baseline | 17.626 | 4.208 | 0.7773 | 0.1264 | 0.000 | 0.0000 |
| RGB_HistEq | Single | 16.691 | 3.324 | 0.7959 | 0.1116 | -0.935 | 0.0186 |
| Lab_L_HistEq | Single | 16.829 | 3.024 | 0.7742 | 0.0997 | -0.797 | -0.0031 |
| HSV_V_HistEq | Single | 16.875 | 3.324 | 0.7707 | 0.1068 | -0.752 | -0.0066 |
| RGB_CS(1,99) | Single | 21.689 | 4.964 | 0.8756 | 0.0780 | 4.062 | 0.0983 |
| Lab_Gamma(0.80) | Single | 17.133 | 3.379 | 0.7739 | 0.1208 | -0.493 | -0.0034 |
| Lab_Homomorphic_v2 | Single | 17.576 | 3.954 | 0.7993 | 0.1132 | -0.050 | 0.0220 |
| RGB_CS(0.5,99.5) | Backbone (CS*) | 21.860 | 5.661 | 0.8753 | 0.0780 | 4.234 | 0.0980 |
| RGB_CS(0.5,99.5) -> Lab_Gamma(0.95) | Family-best (Gamma) | 22.153 | 5.337 | 0.8803 | 0.0695 | 4.527 | 0.1030 |
| RGB_CS(0.5,99.5) -> Lab_Laplacian(a=0.05) | Family-best (Sharpen) | 21.758 | 5.426 | 0.8721 | 0.0756 | 4.132 | 0.0948 |
| RGB_CS(0.5,99.5) -> NLM(h=3) | Family-best (Denoise) | 21.590 | 5.311 | 0.8350 | 0.0850 | 3.964 | 0.0577 |
| RGB_CS(0.5,99.5) -> HSV_Sat(x0.85) | Family-best (Saturation); Greedy step 1; FINAL | 22.435 | 5.180 | 0.8921 | 0.0660 | 4.808 | 0.1148 |

</details>

## Parametre taraması (tuning, n = 150)

### Contrast Stretching yüzdelikleri

| Method | Mean_PSNR | Mean_SSIM | Delta_PSNR | Delta_SSIM | Score_J | Selected |
|---|---:|---:|---:|---:|---:|---:|
| RGB_CS(0.2,99.8) | 20.973 | 0.8679 | 3.347 | 0.0906 | 708.780 |  |
| RGB_CS(0.5,99.5) | 21.860 | 0.8753 | 4.234 | 0.0980 | 728.966 | yes |
| RGB_CS(1,99) | 21.689 | 0.8756 | 4.062 | 0.0983 | 725.632 |  |
| RGB_CS(2,98) | 20.889 | 0.8649 | 3.262 | 0.0876 | 706.059 |  |

### CS* + Gamma

| Method | Position | Mean_PSNR | Mean_SSIM | dPSNR_vs_Ref | dSSIM_vs_Ref | Passes_Rule | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|
| RGB_CS(0.5,99.5) -> Lab_Gamma(0.85) |  | 21.396 | 0.8824 | -0.464 | 0.0071 | no |  |
| RGB_CS(0.5,99.5) -> Lab_Gamma(0.90) |  | 21.959 | 0.8847 | 0.099 | 0.0094 | yes |  |
| RGB_CS(0.5,99.5) -> Lab_Gamma(0.95) |  | 22.153 | 0.8803 | 0.293 | 0.0050 | yes | yes |
| RGB_CS(0.5,99.5) -> Lab_Gamma(1.05) |  | 20.949 | 0.8559 | -0.912 | -0.0194 | no |  |
| RGB_CS(0.5,99.5) -> Lab_Gamma(1.10) |  | 20.190 | 0.8412 | -1.670 | -0.0341 | no |  |

### CS* + Sharpen

| Method | Position | Mean_PSNR | Mean_SSIM | dPSNR_vs_Ref | dSSIM_vs_Ref | Passes_Rule | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|
| RGB_CS(0.5,99.5) -> Lab_Laplacian(a=0.05) |  | 21.758 | 0.8721 | -0.102 | -0.0032 | no | yes |
| RGB_CS(0.5,99.5) -> Lab_Laplacian(a=0.10) |  | 21.643 | 0.8711 | -0.217 | -0.0042 | no |  |
| RGB_CS(0.5,99.5) -> Lab_Laplacian(a=0.15) |  | 21.467 | 0.8673 | -0.393 | -0.0080 | no |  |

### CS* + Denoise

| Method | Position | Mean_PSNR | Mean_SSIM | dPSNR_vs_Ref | dSSIM_vs_Ref | Passes_Rule | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLM(h=3) -> RGB_CS(0.5,99.5) | before CS | 21.469 | 0.7967 | -0.391 | -0.0786 | no |  |
| RGB_CS(0.5,99.5) -> NLM(h=3) | after CS | 21.590 | 0.8350 | -0.270 | -0.0403 | no | yes |
| Gaussian(3x3,s=0.8) -> RGB_CS(0.5,99.5) | before CS | 21.090 | 0.8239 | -0.770 | -0.0514 | no |  |
| RGB_CS(0.5,99.5) -> Gaussian(3x3,s=0.8) | after CS | 21.012 | 0.8208 | -0.848 | -0.0545 | no |  |
| Median(3x3) -> RGB_CS(0.5,99.5) | before CS | 20.735 | 0.7930 | -1.125 | -0.0822 | no |  |
| RGB_CS(0.5,99.5) -> Median(3x3) | after CS | 20.674 | 0.7903 | -1.187 | -0.0850 | no |  |

### CS* + Saturation (HSV S kanalı)

| Method | Position | Mean_PSNR | Mean_SSIM | dPSNR_vs_Ref | dSSIM_vs_Ref | Passes_Rule | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|
| RGB_CS(0.5,99.5) -> HSV_Sat(x0.80) |  | 22.356 | 0.8928 | 0.496 | 0.0175 | yes |  |
| RGB_CS(0.5,99.5) -> HSV_Sat(x0.85) |  | 22.435 | 0.8921 | 0.574 | 0.0168 | yes | yes |
| RGB_CS(0.5,99.5) -> HSV_Sat(x0.90) |  | 22.396 | 0.8895 | 0.536 | 0.0142 | yes |  |
| RGB_CS(0.5,99.5) -> HSV_Sat(x0.95) |  | 22.209 | 0.8840 | 0.349 | 0.0088 | yes |  |
| RGB_CS(0.5,99.5) -> HSV_Sat(x1.05) |  | 21.391 | 0.8662 | -0.470 | -0.0091 | no |  |
| RGB_CS(0.5,99.5) -> HSV_Sat(x1.10) |  | 20.922 | 0.8561 | -0.938 | -0.0192 | no |  |

### Greedy forward selection kaydı

| Round | Family | Candidate | ΔPSNR | ΔSSIM | Accepted |
|---:|---|---:|---:|---:|---:|
| 1 | Gamma | RGB_CS(0.5,99.5) -> Lab_Gamma(0.95) | 0.293 | 0.0050 | passes |
| 1 | Sharpen | RGB_CS(0.5,99.5) -> Lab_Laplacian(a=0.05) | -0.102 | -0.0032 | no |
| 1 | Denoise | RGB_CS(0.5,99.5) -> NLM(h=3) | -0.270 | -0.0403 | no |
| 1 | Saturation | RGB_CS(0.5,99.5) -> HSV_Sat(x0.85) | 0.574 | 0.0168 | yes |
| 2 | Gamma | RGB_CS(0.5,99.5) -> Lab_Gamma(0.95) -> HSV_Sat(x0.85) | -0.167 | -0.0044 | no |
| 2 | Sharpen | RGB_CS(0.5,99.5) -> HSV_Sat(x0.85) -> Lab_Laplacian(a=0.05) | -0.080 | -0.0036 | no |
| 2 | Denoise | RGB_CS(0.5,99.5) -> NLM(h=3) -> HSV_Sat(x0.85) | -0.195 | -0.0387 | no |

## Teknik bulgular

1. **Kanal bazlı RGB Contrast Stretching en güçlü tekil yöntemdir** (test: 21.54 dB / 0.8680; Raw: 17.30 dB / 0.7656). Her kanalın kendi yüzdeliklerine göre gerilmesi, suyun bastırdığı kırmızı kanalı açarak aynı anda kontrast artırımı ve basit beyaz dengesi sağlar.
2. **Histogram eşitleme**: RGB-HE 16.43 dB / 0.7826, Lab-L-HE 16.52 dB / 0.7554, HSV-V-HE 16.73 dB / 0.7589. Lab/HSV yalnızca parlaklığı eşitler, mavi-yeşil renk kaymasını (a*/b*, H) korur; RGB-HE ise kanalları bağımsız eşitleyerek renk dengesini düzeltir ama histogramı zorla düzleştirdiği için aşırı doygunluk/gürültü üretir. CS bu iki ucun arasında doğrusal ve daha 'nazik' bir eşlemedir.
3. **Gamma (CS* sonrası, tuning, CS*'ye göre Δ)**: γ=0.85: -0.464 dB / +0.0071, γ=0.90: +0.099 dB / +0.0094, γ=0.95: +0.293 dB / +0.0050, γ=1.05: -0.912 dB / -0.0194, γ=1.10: -1.670 dB / -0.0341. γ<1 orta tonları aydınlatır, γ>1 koyulaştırır. UIEB referansları ortalamada ham görüntülerden daha aydınlık olduğundan γ>1 belirgin biçimde kaybettirir; γ çok küçüldüğünde ise (ör. 0.85) global ton GT'nin ortalamasını aşar ve PSNR (piksel bazlı MSE) düşerken SSIM (yapı/kontrast terimleri, ortalama farkına daha az duyarlı) aynı kalabilir veya artabilir – ön testte görülen PSNR↓/SSIM↑ ayrışmasının sebebi budur.
4. **Denoising (CS öncesi vs. sonrası, tuning, CS*'ye göre Δ)**: NLM(h=3) (before CS): -0.391 dB / -0.0786; NLM(h=3) (after CS): -0.270 dB / -0.0403; Gaussian(3x3,s=0.8) (before CS): -0.770 dB / -0.0514; Gaussian(3x3,s=0.8) (after CS): -0.848 dB / -0.0545; Median(3x3) (before CS): -1.125 dB / -0.0822; Median(3x3) (after CS): -1.187 dB / -0.0850. Hiçbir gürültü giderme varyantı CS*'yi ve seçim eşiklerini geçemedi (özellikle SSIM belirgin düştü). Gürültü gidermenin kaybettirmesinin iki temel teknik nedeni vardır: (a) UIEB ham görüntülerindeki ana bozulma sensör gürültüsü değil, suyun dalga boyuna bağlı renk soğurulması ve kontrast kaybıdır; dolayısıyla Gaussian, Median ve NLM gibi uzamsal yumuşatma filtreleri gürültü yerine gerçek doku detaylarını (kum, mercan, bitki) bulanıklaştırarak özellikle SSIM'in yapı terimini düşürür; (b) UIEB referansları (GT) fiziksel çekim değil, 12 farklı iyileştirme algoritmasının (ör. Dive+) insan seçimli çıktılarıdır ve bazı GT'lerdeki `Dive+` filigranı fark haritalarında (`|GT − Çıktı|`) lokal hata olarak görünmektedir. Aile içi en az kaybettiren varyant `RGB_CS(0.5,99.5) -> NLM(h=3)` (after CS) olmuştur; CS öncesi yumuşatma, ham görüntüde dinamik aralığı çok dar olan (özellikle kırmızı) kanallarda sabit filtre gücünün göreli olarak daha fazla detay silmesi ve ardından gelen germenin bu kaybı büyütmesi nedeniyle daha zararlıdır.
5. **HSV doygunluk** (S×k): x0.80: +0.496 dB / +0.0175, x0.85: +0.574 dB / +0.0168, x0.90: +0.536 dB / +0.0142, x0.95: +0.349 dB / +0.0088, x1.05: -0.470 dB / -0.0091, x1.10: -0.938 dB / -0.0192. **Laplacian keskinleştirme**: a=0.05: -0.102 dB / -0.0032, a=0.10: -0.217 dB / -0.0042, a=0.15: -0.393 dB / -0.0080. Keskinleştirme yüksek frekanslı gürültüyü de büyüttüğü için piksel tabanlı metriklerde kazanç sınırlıdır.
6. **Düzeltilmiş Homomorphic (Lab L, γL=0.9, γH=1.2, ortalama/std hizalama)**: 17.20 dB / 0.7861 (Δ -0.099 dB / +0.0204). Ön testteki çöküş (13.90 dB) NORM_MINMAX'ın uç değerlere göre tüm aralığı yeniden ölçeklemesinden kaynaklanıyordu; ortalama/std hizalamasıyla bu bozulma giderildi. Buna rağmen yöntem Raw'ın çok üstüne çıkamaz, çünkü: (i) yalnızca L kanalını işler, UIEB'deki asıl hata kaynağı olan mavi-yeşil **renk kaymasına** (a*/b*) dokunmaz; (ii) aydınlatma/yansıma ayrıştırması lokal kontrastı artırır ama global ton/dinamik aralık sorununu çözmez; (iii) ortalama/std hizalaması bilinçli olarak global parlaklığı Raw'da tutar. Benzer şekilde tek başına Lab Gamma (16.61 dB) de renk kaymasını düzeltmediği için Raw'ın altında kalır.
7. **Final pipeline** test setinde Raw'a göre ortalama +4.85 dB PSNR ve +0.1172 SSIM kazandırır. Tuning ve held-out test ortalamaları: 22.43 dB vs. 22.15 dB (fark -0.28 dB; tek bir parametre seti seçildiği için bu fark alt küme içeriği kaynaklıdır, Raw'daki fark ile birlikte okunmalıdır: Raw tuning 17.63 dB vs. test 17.30 dB). Başarısız örnekler (`failure_cases.png`) tipik olarak ham görüntünün zaten GT'ye yakın olduğu (yüksek Raw PSNR) veya GT'nin yerel/uzamsal değişen bir renk düzeltmesi içerdiği sahnelerdir; tek bir global, kanal bazlı doğrusal eşleme bu durumda aşırı kontrast ya da yanlış renk dengesi üretir. GT'lerin bir kısmında görülen 'Dive+' filigranı, referansların gerçek ölçüm değil, iyileştirme yazılımı çıktısı olduğunu da hatırlatır.

## Görseller (`figures/`)

| Dosya | İçerik |
|---|---|
| `metrics_comparison.png` | Test setinde tüm yöntemlerin PSNR/SSIM bar grafiği (± std) |
| `ablation_pipeline.png` | Baseline → CS → kabul edilen adımlar → Final aşamalı grafik |
| `rgb_vs_lab_histeq.png` | RGB-HE vs. Lab-L-HE renk kayması + RGB histogramları (`910_img_.png`) |
| `best_cases.png` | En yüksek PSNR artışı: `208_img_.png`, `531_img_.png`, `628_img_.png` |
| `median_cases.png` | Ortanca: `2882.png`, `276_img_.png` |
| `failure_cases.png` | En düşük PSNR değişimi: `203_img_.png`, `94_img_.png` |
| `histogram_shift.png` | Raw / Final / GT R-G-B histogramları (`12422.png`) |
