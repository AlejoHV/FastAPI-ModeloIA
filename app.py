from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import numpy as np
from PIL import Image
import tensorflow as tf
import pickle
import io
import os

IMG_SIZE = (128, 128)
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")

model = tf.keras.models.load_model(os.path.join(ARTIFACTS_DIR, "modelo_caras.keras"))
with open(os.path.join(ARTIFACTS_DIR, "label_encoder.pkl"), "rb") as f:
    label_encoder = pickle.load(f)

app = FastAPI()

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    if image.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=400, detail="Formato no soportado")

    contents = await image.read()
    try:
        pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Imagen inválida")

    resized = pil_image.resize(IMG_SIZE)
    arr = np.array(resized) / 255.0
    arr = np.expand_dims(arr, axis=0)

    preds = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    face_type = label_encoder.inverse_transform([idx])[0]

    return JSONResponse({
        "face_type": face_type,
        "probabilities": preds.tolist()
    })