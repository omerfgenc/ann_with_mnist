# MNIST El Yazısı Rakam Tanıma — Yapay Sinir Ağı (ANN) Ders Notları & Canlı Demo

**[Canlı ANN demosunu aç](https://omerfgenc.github.io/ann_with_mnist/)**

Bu proje, **MNIST** el yazısı rakam veri seti (`0–9`) üzerinde sıfırdan bir **Yapay Sinir Ağı (Artificial Neural Network — ANN)** tasarlayıp eğitmeyi, temel derin öğrenme kavramlarını adım adım öğrenmeyi ve eğitilen `ann_best_model.keras` modelini modern bir web arayüzüyle canlıya almayı amaçlar.

---

## İçindekiler

1. [Yapay Sinir Ağı (ANN) Nedir?](#1-yapay-sinir-ağı-ann-nedir)
2. [Temel Kavramlar — Ders Notları](#2-temel-kavramlar--ders-notları)
3. [MNIST Veri Seti ve Ön İşleme (Preprocessing)](#3-mnist-veri-seti-ve-ön-i̇şleme-preprocessing)
4. [Tasarlanan Sinir Ağı Mimarisi (`ann.py`)](#4-tasarlanan-sinir-ağı-mimarisi-annpy)
5. [Eğitim Stratejisi, Callback'ler ve Öğrenilmiş Ağırlıklar](#5-eğitim-stratejisi-callbackler-ve-öğrenilmiş-ağırlıklar)
6. [Web Arayüzü & Yerelde Çalıştırma](#6-web-arayüzü--yerelde-çalıştırma)
7. [Proje Dosya Yapısı](#7-proje-dosya-yapısı)

---

## 1. Yapay Sinir Ağı (ANN) Nedir?

**Yapay Sinir Ağı (ANN)**, insan beynindeki biyolojik nöronların çalışma prensibinden esinlenerek geliştirilmiş bir makine öğrenmesi modelidir. Temel amacı, verilen girdiler ($x$) ile beklenen çıktılar ($y$) arasındaki karmaşık ve doğrusal olmayan ilişkileri öğrenmektir.

Tek bir yapay nöron (algılayıcı) şu matematiksel işlemi gerçekleştirir:

$$z = \sum_{i=1}^{n} (w_i \cdot x_i) + b, \qquad \hat{y} = f(z)$$

- **$x_i$ (Girdiler):** Modele verilen özellikler (örneğin bir görseldeki her bir pikselin parlaklık değeri).
- **$w_i$ (Ağırlıklar / Weights):** Her bir girdinin sonuca ne kadar etki edeceğini belirleyen, eğitim sırasında güncellenen katsayılar.
- **$b$ (Bias / Sapma):** Aktivasyon eşik değerini kaydırarak modelin daha esnek öğrenmesini sağlayan sabit terim.
- **$f(z)$ (Aktivasyon Fonksiyonu):** Nöronun ürettiği değeri doğrusal olmayan bir forma dönüştürerek ağın karmaşık örüntüleri öğrenebilmesini sağlar.

---

## 2. Temel Kavramlar — Ders Notları

### 2.1. Katmanlar (Layers)
Çok Katmanlı Algılayıcı (Multi-Layer Perceptron — **MLP**) yapısında üç ana katman türü bulunur:
- **Girdi Katmanı (Input Layer):** Ham veriyi alır. Bu projede `28×28` piksellik görüntüler düzleştirilerek **784 nöronluk** bir vektör olarak verilir.
- **Gizli Katmanlar (Hidden Layers):** Verideki kenarlar, kıvrımlar ve rakam parçaları gibi soyut özellikleri çıkaran ara katmanlardır (`Dense(256)` ve `Dense(128)`).
- **Çıkış Katmanı (Output Layer):** Nihai tahmini üretir. `0–9` arası 10 rakam sınıfı olduğu için **10 nöron** içerir.

### 2.2. Aktivasyon Fonksiyonları (`ReLU` ve `Softmax`)
Eğer aktivasyon fonksiyonu kullanmasaydık, üst üste eklenen tüm katmanlar matematiksel olarak tek bir doğrusal denkleme indirgenirdi ve ağ karmaşık şekilleri öğrenemezdi.

![ReLU ve Softmax Aktivasyon Fonksiyonları](assets/activation_functions.png)

- **ReLU (Rectified Linear Unit):** $f(x) = \max(0, x)$. Negatif değerleri sıfırlar, pozitif değerleri olduğu gibi geçirir. Hesaplama açısından çok hızlıdır ve derin ağlarda *vanishing gradient* (gradyan kaybolması) sorununu azaltır. Gizli katmanlarda kullanılır.
- **Softmax:** Çıkış katmanında kullanılır. 10 nörondan gelen ham skorları ($z_i$) toplamı `1.0` (%100) olacak şekilde **olasılık dağılımına** dönüştürür:
  $$P(y = i) = \frac{e^{z_i}}{\sum_{j=0}^{9} e^{z_j}}$$

### 2.3. İleri Yayılım, Kayıp Fonksiyonu ve Geri Yayılım
1. **İleri Yayılım (Forward Propagation):** Girdi verisi katmanlardan geçerek çıkışta bir tahmin olasılığı ($\hat{y}$) üretir.
2. **Kayıp Fonksiyonu (Loss Function — `Categorical Crossentropy`):** Modelin tahmini ($\hat{y}$) ile gerçek etiket ($y$) arasındaki hatayı ölçer. Çok sınıflı sınıflandırma problemlerinde standart olarak `categorical_crossentropy` kullanılır.
3. **Geri Yayılım (Backpropagation) & Optimizasyon (`Adam`):** Hesaplanan hata, türev zincir kuralı (chain rule) ile sondan başa doğru katmanlara dağıtılır. **Adam** optimizasyon algoritması, öğrenme oranını (learning rate) her parametre için dinamik olarak uyarlayarak ağırlıkları hatayı azaltacak yönde günceller.

### 2.4. Aşırı Öğrenmeyi Önleme (`Dropout`)
Model eğitim verisini ezberlemeye (**Overfitting**) başlarsa, daha önce hiç görmediği test verilerinde başarısız olur. Bunu önlemek için **Dropout(0.3)** kullanılır: her eğitim adımında gizli katmandaki nöronların rastgele **%30'u geçici olarak kapatılır**. Böylece ağ tekil nöronlara bağımlı kalmaz ve daha genellenebilir özellikler öğrenir.

---

## 3. MNIST Veri Seti ve Ön İşleme (Preprocessing)

**MNIST**, 60.000 eğitim ve 10.000 test görüntüsünden oluşan, `28×28` piksel boyutunda gri tonlamalı (grayscale) el yazısı rakam veri setidir. `ann.py` içerisinde veriler modele girmeden önce 3 temel işlemden geçirilir:

1. **Düzleştirme (Flatten):** `28×28` boyutundaki 2 boyutlu matrisler, `Dense` katmanına girebilmesi için `784` uzunluğunda 1 boyutlu vektöre dönüştürülür.
2. **Normalizasyon:** `[0, 255]` aralığındaki piksel değerleri `255.0`'a bölünerek `[0.0, 1.0]` aralığına ölçeklenir. Bu işlem gradyan inişinin çok daha hızlı ve kararlı yakınsamasını sağlar.
3. **One-Hot Encoding (`to_categorical`):** Örneğin `3` etiketi `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]` şeklinde 10 elemanlı bir vektöre dönüştürülür.

> **Not:** Canlı tahmin arayüzünde (hem `ann.py` Tkinter uygulamasında hem de web uygulamasında) kullanıcının çizdiği rakam; boş siyah kenarlıklarından kırpılır, en-boy oranı korunarak `20×20` kutuya sığdırılır ve `28×28` siyah tuvalin tam ortasına yerleştirilerek MNIST standardına birebir uygun hale getirilir.

---

## 4. Tasarlanan Sinir Ağı Mimarisi (`ann.py`)

Bu projede Keras `Sequential` API kullanılarak **3 tam bağlantılı (Dense)** katmandan oluşan aşağıdaki mimari tasarlanmıştır:

![MNIST Yapay Sinir Ağı Mimarisi](assets/ann_architecture.png)

| Katman Sırası | Katman Türü | Çıkış Boyutu | Aktivasyon / Oran | Eğitilebilir Parametre Sayısı |
| :--- | :--- | :--- | :--- | :--- |
| **Girdi** | Flatten (`28×28`) | `(784,)` | Normalizasyon `[0, 1]` | `0` |
| **1. Gizli Katman** | `Dense(256)` | `(256,)` | `ReLU` | `784 × 256 + 256 = 200,960` |
| **Düzenlileştirme 1** | `Dropout(0.3)` | `(256,)` | %30 rastgele kapatma | `0` |
| **2. Gizli Katman** | `Dense(128)` | `(128,)` | `ReLU` | `256 × 128 + 128 = 32,896` |
| **Düzenlileştirme 2** | `Dropout(0.3)` | `(128,)` | %30 rastgele kapatma | `0` |
| **Çıkış Katmanı** | `Dense(10)` | `(10,)` | `Softmax` | `128 × 10 + 10 = 1,290` |
| **Toplam** | — | — | — | **`235,146` parametre** |

---

## 5. Eğitim Stratejisi, Callback'ler ve Öğrenilmiş Ağırlıklar

Model `epochs=10`, `batch_size=64` ve `validation_split=0.2` (eğitim verisinin %20'si doğrulama için ayrılır) parametreleriyle eğitilir. Eğitim sırasında iki önemli **Callback** kullanılır:

- **`EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)`:** Doğrulama kaybı (`val_loss`) art arda 3 epoch boyunca iyileşmezse eğitimi erken durdurur ve en iyi ağırlıkları geri yükler.
- **`ModelCheckpoint("ann_best_model.keras", monitor="val_loss", save_best_only=True)`:** Sadece doğrulama kaybının en düşük olduğu en başarılı modeli diske kaydeder.

Aşağıda, eğitilmiş `ann_best_model.keras` dosyasının ilk gizli katmanındaki (`Dense(256)`) ilk 32 nöronun `28×28` piksel bazında öğrendiği gerçek ağırlık haritaları görülmektedir:

![Öğrenilmiş Ağırlıklar](assets/learned_weights.png)

Eğitim tamamlandıktan sonra `ann.py` betiği hem **Train / Validation Accuracy** ve **Train / Validation Loss** grafiklerini çizer, hem de masaüstü üzerinden çizim yapabileceğiniz etkileşimli **Tkinter** penceresini başlatır.

---

## 6. Canlı Web Arayüzü & GitHub Pages

Eğitilen `ann_best_model.keras` modelinin ağırlıkları [weights.json](weights.json) dosyasına aktarılmıştır. [index.html](index.html) bu ağırlıkları doğrudan tarayıcıda saf JavaScript (`ReLU → ReLU → Softmax`) ile çalıştırır; böylece hiçbir sunucu gerekmeden **GitHub Pages** üzerinden canlıya alınabilir.

### Çizim ve inceleme

Kare alana bir rakam çizin. Fare düğmesini bıraktığınızda veya kalemi kaldırdığınızda en olası üç rakam çizim alanının üzerinde alt alta sıralanır. Her rakamın olasılığı bir çubuk ve yüzdeyle gösterilir. **Temizle** ile yeni bir rakama başlayabilirsiniz. Çizimin altında test doğruluğu, test kaybı ve toplam parametre sayısı yer alır.

- **Veri setini gör** penceresi 10.000 MNIST test görselini sayfa başına 60 örnekle gösterir. Rakama göre filtreleyebilir ve seçtiğiniz örneği özgün piksel değerleriyle modelde deneyebilirsiniz.
- **Model mimarisi** penceresinde bir aşamayı seçerek işlevini, giriş ve çıkış boyutlarını ve parametre sayısını görebilirsiniz. Şekiller temsilîdir.

Arayüz `assets/app.js`, `assets/style.css`, `assets/architecture.js` ve `assets/model.js` dosyalarını kullanır. `assets/mnist-test.bin`, Keras MNIST test kümesinin gzip ile sıkıştırılmış kopyasıdır. İlk 10.000 bayt sınıf etiketlerini, devamındaki 10.000 × 784 bayt aynı sıradaki piksel değerlerini içerir. Dosya güncel tarayıcılarda `DecompressionStream` ile açılır. Yazı tipi Inter, [SIL OFL lisansıyla](assets/Inter-LICENSE.txt) yerelde sunulur.

### Yerelde Önizlemek İçin

```bash
python3 -m http.server 8000
```

Tarayıcıdan `http://127.0.0.1:8000` adresini açarak çizim yapabilirsiniz.

---

## 7. Proje Dosya Yapısı

```text
ANN_with_mnist_dataset/
├── ann.py                  # Model eğitimi, değerlendirme grafikleri ve Tkinter masaüstü uygulaması
├── ann_best_model.keras    # Eğitimden kaydedilen en iyi Keras modeli
├── weights.json            # Tarayıcıda sıfır-sunucu tahmin için ann_best_model.keras ağırlıkları
├── index.html              # GitHub Pages uyumlu rakam tanıma arayüzü
├── assets/                 # Arayüz kodu, MNIST test verisi, yazı tipi ve diyagramlar
└── .gitignore
```
