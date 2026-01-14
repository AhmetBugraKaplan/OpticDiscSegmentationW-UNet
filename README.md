# Optic Disc Segmentation with Lightweight U-Net + Deep Supervision

Bu repo, **REFUGE2** veri seti kullanılarak fundus görüntülerinde **Optik Disk segmentasyonu** gerçekleştiren, **hafif (lightweight) ve yüksek performanslı** bir **U-Net tabanlı derin öğrenme** modelini içermektedir. Çalışma, bilimsel araştırma ve akademik kullanım amacıyla geliştirilmiştir.

---

## 📌 Proje Özeti

* **Problem**: Fundus görüntülerinde Optik Disk segmentasyonu
* **Veri Seti**: REFUGE2 (Retinal Fundus Glaucoma Challenge – 2nd Edition)
* **Model**: Hafif U-Net (≈483K parametre)
* **Yaklaşım**:

  * Deep Supervision (Ara katmanlardan yardımcı çıktılar)
  * Combined Loss (Binary Cross Entropy + Dice Loss)
  * Test-Time Augmentation (TTA)
  * Pretrained backbone KULLANILMADI

Amaç, **düşük hesaplama maliyeti** ile **yüksek segmentasyon performansı** elde ederek klinik ortamlarda uygulanabilir bir çözüm sunmaktır.

---

## 🧠 Model Özellikleri

* Encoder–Decoder mimarisi (U-Net)
* Batch Normalization + ReLU
* Dropout (overfitting önleme)
* Deep Supervision (2 adet auxiliary output)
* Binary segmentation (Optik Disk vs Arka Plan)

**Toplam Parametre Sayısı**: ~483.000

---

## 🗂️ Veri Seti Yapısı

Proje aşağıdaki klasör yapısını bekler:

```
veriseti/
└── refuge2/
    ├── train/
    │   ├── images/
    │   └── mask/
    ├── val/
    │   ├── images/
    │   └── mask/
    └── test/
        ├── images/
        └── mask/
```

> Maskelerde **0 ve 128 → Optik Disk**, **255 → Arka Plan** olarak işlenir.

---

## 🔄 Veri Artırma (Augmentation)

Sadece **train** seti için uygulanır:

* Random Crop (p=0.3, ratio=0.85)
* Horizontal Flip (p=0.5)
* Vertical Flip (p=0.5)
* Rotation (0°, 90°, 180°, 270°)
* Color Jitter (brightness, contrast, saturation, hue)

---

## ⚙️ Eğitim Ayarları

| Parametre               | Değer                     |
| ----------------------- | ------------------------- |
| Image Size              | 256×256                   |
| Batch Size              | 4                         |
| Epoch                   | 75 (Early Stopping aktif) |
| Learning Rate           | 5e-4                      |
| Optimizer               | Adam                      |
| Loss                    | 0.5 × BCE + 0.5 × Dice    |
| Deep Supervision Weight | 0.3                       |
| Seed                    | 42                        |
| AMP                     | GPU varsa aktif           |

---

## 📊 Değerlendirme Metrikleri

* Accuracy
* IoU (Intersection over Union)
* Dice Coefficient (ana metrik)
* Precision
* Recall

---

## 🚀 Test-Time Augmentation (TTA)

Inference aşamasında:

* Original
* Horizontal Flip
* Vertical Flip
* Horizontal + Vertical Flip

Tahminler ortalanarak daha **stabil ve doğru** sonuçlar elde edilir.

---

## 📈 Sonuçlar (Test Seti)

| Metric   | Without TTA | With TTA   |
| -------- | ----------- | ---------- |
| Dice     | 0.8994      | **0.9108** |
| IoU      | 0.8342      | **0.8482** |
| Accuracy | 99.66%      | **99.72%** |

---

## ▶️ Çalıştırma

```bash
python mainv3.py
```

> Eğitim tamamlandığında model, grafikler ve CSV sonuçları `model/runs/` klasörüne kaydedilir.

---

## 📁 Üretilen Çıktılar

* `best_unet_improved.pth` – En iyi model
* `training_curves.png` – Loss & Dice grafikleri
* `segmentation_examples.png` – Örnek segmentasyonlar
* `training_history.csv` – Epoch bazlı eğitim sonuçları
* `final_results.csv` – Test sonuçları

<img width="4164" height="1464" alt="training_curves" src="https://github.com/user-attachments/assets/02921440-c46e-4cfb-902b-2804b8e75612" />

<img width="4699" height="4765" alt="segmentation_examples" src="https://github.com/user-attachments/assets/6e0bacbf-031f-4048-93e4-0165ecdd8d40" />

---

## 📄 Akademik Referans

Bu proje aşağıdaki akademik çalışmaya dayanmaktadır:

**Derin Denetim ve Test Zamanı Artırımı ile Güçlendirilmiş Hafif U-Net Kullanarak Optik Disk Segmentasyonu**


REFUGE2 veri seti üzerinde geliştirilmiştir.
