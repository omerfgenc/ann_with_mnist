import base64
import io
import os
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
KERAS_MODEL_PATH = BASE_DIR / "ann_best_model.keras"
WEIGHTS_JSON_PATH = BASE_DIR / "weights.json"
INDEX_PATH = BASE_DIR / "index.html"

app = FastAPI(
    title="Neural Vision — Digit Recognition API",
    description="MNIST Handwritten Digit Recognition API powered by ann_best_model.keras",
    version="1.0.0",
)

app.mount("/assets", StaticFiles(directory=BASE_DIR / "assets"), name="assets")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    preprocessed: bool = False
    image: str  # Base64 PNG data URL (transparent background, drawn strokes)


class ModelRunner:
    """Loads ann_best_model.keras via Keras if available, otherwise uses weights.json."""

    def __init__(self) -> None:
        self.engine = "uninitialized"
        self.keras_model = None
        self.weights = None
        self._load()

    def _load(self) -> None:
        if KERAS_MODEL_PATH.exists():
            try:
                from keras.models import load_model  # type: ignore

                self.keras_model = load_model(KERAS_MODEL_PATH)
                self.engine = "Keras (ann_best_model.keras)"
                return
            except Exception:
                pass

        if WEIGHTS_JSON_PATH.exists():
            import json

            with open(WEIGHTS_JSON_PATH, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.weights = {k: np.array(v, dtype=np.float32) for k, v in raw.items()}
            self.engine = "NumPy (ann_best_model.keras)"
            return

        raise RuntimeError("Model dosyası (ann_best_model.keras / weights.json) bulunamadı.")

    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, x)

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        shifted = x - np.max(x, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=-1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.keras_model is not None:
            return self.keras_model.predict(x, verbose=0)[0]

        assert self.weights is not None
        h1 = self._relu(x @ self.weights["W1"] + self.weights["b1"])
        h2 = self._relu(h1 @ self.weights["W2"] + self.weights["b2"])
        logits = h2 @ self.weights["W3"] + self.weights["b3"]
        return self._softmax(logits)[0]


runner = ModelRunner()


def preprocess_canvas_image(data_url: str, preprocessed: bool = False) -> np.ndarray | None:
    """Extracts stroke alpha mask and applies MNIST 20x20-in-28x28 centering."""
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw_bytes = base64.b64decode(encoded)
        img = Image.open(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image data: {exc}")

    if img.mode == "RGBA":
        # Use alpha channel directly (strokes=255, empty=0)
        mask = img.split()[3]
    else:
        mask = img.convert("L")

    # Use the exact 28 × 28 mask previewed in the browser.
    if preprocessed:
        if mask.size != (28, 28):
            raise HTTPException(status_code=400, detail="Expected a 28 × 28 MNIST sample.")
        return (np.asarray(mask, dtype=np.float32) / 255.0).reshape(1, 784)

    bbox = mask.getbbox()
    if bbox is None:
        return None

    cropped = mask.crop(bbox)
    w, h = cropped.size
    scale = 20.0 / max(w, h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    final_img = Image.new("L", (28, 28), color=0)
    paste_x = (28 - new_w) // 2
    paste_y = (28 - new_h) // 2
    final_img.paste(resized, (paste_x, paste_y))

    arr = np.array(final_img, dtype="float32") / 255.0
    return arr.reshape(1, 28 * 28)


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "model_name": "ANN_MNIST_MLP",
        "version": "1.0.0",
        "engine": runner.engine,
        "parameters": 235146,
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    processed = preprocess_canvas_image(req.image, req.preprocessed)
    if processed is None:
        raise HTTPException(status_code=400, detail="Canvas is empty. Please draw a digit first.")

    probs = runner.predict(processed)
    best_digit = int(np.argmax(probs))
    best_conf = round(float(probs[best_digit]) * 100.0, 2)

    return {
        "prediction": best_digit,
        "confidence": best_conf,
        "probabilities": [round(float(p) * 100.0, 2) for p in probs],
        "engine": runner.engine,
    }


@app.get("/")
def serve_index():
    if not INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    html = INDEX_PATH.read_text(encoding="utf-8")
    return HTMLResponse(html.replace("<head>", '<head><meta name="mnist-api" content="api/">'))


@app.get("/weights.json")
def serve_weights():
    if not WEIGHTS_JSON_PATH.exists():
        raise HTTPException(status_code=404, detail="weights.json not found")
    return FileResponse(str(WEIGHTS_JSON_PATH))


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
