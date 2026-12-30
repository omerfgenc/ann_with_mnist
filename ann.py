# %% Veri hazirligi ve processing
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from keras.datasets import mnist
from keras.utils import to_categorical
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.models import Sequential, load_model
from keras.layers import Dense, Dropout
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# Dosyanın bulunduğu dizini belirleme
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

MODEL_PATH = os.path.join(BASE_DIR, "ann_best_model.keras")

(x_train, y_train), (x_test, y_test) = mnist.load_data()

plt.figure(figsize=(10, 5))
for i in range(5):
    plt.subplot(2, 3, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")
plt.show()

x_train = x_train.reshape((x_train.shape[0], x_train.shape[1] * x_train.shape[2])).astype("float32") / 255
x_test = x_test.reshape((x_test.shape[0], x_test.shape[1] * x_test.shape[2])).astype("float32") / 255

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)


# %% ANN modelinin olusturulmasi ve derlenmesi
model = Sequential()
model.add(Dense(256, activation="relu", input_shape=(28 * 28,)))
model.add(Dropout(0.3))  # Her adımda nöronların %30'unu rastgele kapatır

model.add(Dense(128, activation="relu"))
model.add(Dropout(0.3))

model.add(Dense(10, activation="softmax"))

model.summary()

model.compile(optimizer="adam",
              loss="categorical_crossentropy",
              metrics=["accuracy"])


# %% Callback'lerin tanimlanmasi ve ANN egitilmesi
early_stopping = EarlyStopping(monitor="val_loss",
                               patience=3,
                               restore_best_weights=True)

checkpoint = ModelCheckpoint(MODEL_PATH,
                             monitor="val_loss",
                             save_best_only=True)

history = model.fit(x_train, y_train,
                    epochs=10,
                    batch_size=64,
                    validation_split=0.2,
                    callbacks=[early_stopping, checkpoint])


# %% model evaluation, gorsellestirme ve sonuclari kaydetme

# 1. Test Accuracy ve Test Loss
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc * 100:.2f}%")

# 2. Accuracy grafiği (Training & Validation)
plt.figure()
plt.plot(history.history["accuracy"], marker="o", label="Training Accuracy")
plt.plot(history.history["val_accuracy"], marker="o", label="Validation Accuracy")
plt.title("ANN Accuracy on MNIST Dataset")
plt.xlabel("Epochs")
plt.ylabel("Acc")
plt.legend()
plt.savefig(os.path.join(BASE_DIR, "ann_accuracy.png"), dpi=150, bbox_inches="tight")
plt.show()

# 3. Loss grafiği (Training & Validation)
plt.figure()
plt.plot(history.history["loss"], marker="o", label="Training Loss")
plt.plot(history.history["val_loss"], marker="o", label="Validation Loss")
plt.title("ANN Loss on MNIST Dataset")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.savefig(os.path.join(BASE_DIR, "ann_loss.png"), dpi=150, bbox_inches="tight")
plt.show()

# 4. Tahminler (One-hot'tan normal sınıf etiketlerine çevirme)
y_pred_probs = model.predict(x_test)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)

# 5. Confusion Matrix grafiği
cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(8, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=range(10))
disp.plot(ax=ax, cmap="Blues", values_format="d")
plt.title("Confusion Matrix - ANN on MNIST")
plt.savefig(os.path.join(BASE_DIR, "ann_confusion_matrix.png"), dpi=150, bbox_inches="tight")
plt.show()

# 6. Classification Report
report = classification_report(y_true, y_pred, target_names=[str(i) for i in range(10)], digits=4)
print("\nClassification Report:\n", report)

# 7. Test skorları ve Classification Report'u .txt olarak kaydetme
metrics_path = os.path.join(BASE_DIR, "ann_evaluation_report.txt")
with open(metrics_path, "w", encoding="utf-8") as f:
    f.write(f"Test Loss: {test_loss:.6f}\n")
    f.write(f"Test Accuracy: {test_acc * 100:.2f}%\n\n")
    f.write("Classification Report:\n")
    f.write(report)

# 8. Eğitim geçmişini (.json) kaydetme (sonradan tekrar grafik çizmek için)
with open(os.path.join(BASE_DIR, "ann_history.json"), "w", encoding="utf-8") as f:
    json.dump(history.history, f, indent=2)


# 9. GitHub Pages / tarayıcı çıkarımı için weights.json dışa aktarımı
def export_ann_weights_to_json(model_path, output_path):
    """En iyi ANN modelinin Dense ağırlıklarını weights.json formatında kaydeder."""
    best_model = load_model(model_path)
    dense_layers = [layer for layer in best_model.layers if isinstance(layer, Dense)]
    weights_data = {}
    for idx, layer in enumerate(dense_layers, start=1):
        w, b = layer.get_weights()
        weights_data[f"W{idx}"] = w.tolist()
        weights_data[f"b{idx}"] = b.tolist()
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(weights_data, f, separators=(",", ":"))


weights_json_path = os.path.join(BASE_DIR, "weights.json")
export_ann_weights_to_json(MODEL_PATH, weights_json_path)
print(f"Tarayıcı ağırlıkları güncellendi: {weights_json_path}")

print(f"\nTüm dosyalar şu dizine kaydedildi: {BASE_DIR}")


# %% Etkileşimli Rakam Çizim ve Tahmin Arayüzü
import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from keras.models import load_model
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "ann_best_model.keras")
model = load_model(MODEL_PATH)

CANVAS_SIZE = 280  # Çizim alanı boyutu (28'in 10 katı)
BRUSH_SIZE = 18    # Kalem kalınlığı

class DigitPredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MNIST Rakam Tahmin Arayüzü")
        self.root.resizable(False, False)

        # Ana çerçeve
        main_frame = tk.Frame(root, padx=15, pady=15)
        main_frame.pack()

        # Sol taraf: Çizim alanı
        left_frame = tk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, padx=(0, 20))

        tk.Label(left_frame, text="Buraya 0-9 arası bir rakam çiz", font=("Arial", 11, "bold")).pack(pady=(0, 8))

        self.canvas = tk.Canvas(left_frame, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black", cursor="cross")
        self.canvas.pack()

        # Arka planda aynı çizimi tutacak PIL görüntüsü (MNIST gibi siyah zemin, beyaz yazı)
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)

        # Mouse olayları
        self.last_x, self.last_y = None, None
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.stop_draw)

        # Butonlar
        btn_frame = tk.Frame(left_frame)
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Tahmin Et", command=self.predict_digit,
                  bg="#2e7d32", fg="white", font=("Arial", 10, "bold"), width=12).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Temizle", command=self.clear_canvas,
                  bg="#c62828", fg="white", font=("Arial", 10, "bold"), width=12).pack(side=tk.LEFT, padx=5)

        # Sağ taraf: İlk 3 tahmin paneli
        right_frame = tk.Frame(main_frame, width=220)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y)

        tk.Label(right_frame, text="İlk 3 Tahmin", font=("Arial", 12, "bold")).pack(pady=(0, 15))

        self.result_labels = []
        for i in range(3):
            lbl = tk.Label(right_frame, text=f"{i+1}.  —   (%0.0)",
                           font=("Consolas", 13, "bold" if i == 0 else "normal"),
                           fg="#1565c0" if i == 0 else "#424242",
                           anchor="w", width=18)
            lbl.pack(pady=8)
            self.result_labels.append(lbl)

    def start_draw(self, event):
        self.last_x, self.last_y = event.x, event.y

    def paint(self, event):
        if self.last_x is not None and self.last_y is not None:
            r = BRUSH_SIZE // 2
            # Ekrana çiz
            self.canvas.create_line(self.last_x, self.last_y, event.x, event.y,
                                    width=BRUSH_SIZE, fill="white", capstyle=tk.ROUND, smooth=True)
            # PIL görüntüsüne çiz
            self.draw.line([self.last_x, self.last_y, event.x, event.y], fill=255, width=BRUSH_SIZE)
            self.draw.ellipse([event.x - r, event.y - r, event.x + r, event.y + r], fill=255)
        self.last_x, self.last_y = event.x, event.y

    def stop_draw(self, event):
        self.last_x, self.last_y = None, None
        # İstersen elini her kaldırdığında otomatik tahmin etsin:
        self.predict_digit()

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)
        for i, lbl in enumerate(self.result_labels):
            lbl.config(text=f"{i+1}.  —   (%0.0)")

    def preprocess_image(self):
        # Çizimin etrafındaki boş siyah kenarlıkları kırp
        bbox = self.image.getbbox()
        if bbox is None:
            return None

        cropped = self.image.crop(bbox)

        # En-boy oranını koruyarak en fazla 20x20 kutuya sığdır (MNIST standardı)
        w, h = cropped.size
        scale = 20.0 / max(w, h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

        # 28x28 siyah tuvalin tam ortasına yerleştir
        final_img = Image.new("L", (28, 28), color=0)
        paste_x = (28 - new_w) // 2
        paste_y = (28 - new_h) // 2
        final_img.paste(resized, (paste_x, paste_y))

        # ANN giriş formatına çevir: (1, 784) ve 0-1 aralığı
        img_array = np.array(final_img).astype("float32") / 255.0
        img_array = img_array.reshape(1, 28 * 28)
        return img_array

    def predict_digit(self):
        processed = self.preprocess_image()
        if processed is None:
            return

        probs = model.predict(processed, verbose=0)[0]
        # En yüksek 3 sınıfın indekslerini büyükten küçüğe sırala
        top_3_idx = np.argsort(probs)[::-1][:3]

        for i, digit in enumerate(top_3_idx):
            confidence = probs[digit] * 100
            self.result_labels[i].config(text=f"{i+1}.  {digit}   (%{confidence:5.1f})")

# Arayüzü başlat
root = tk.Tk()
app = DigitPredictorApp(root)
root.mainloop()




