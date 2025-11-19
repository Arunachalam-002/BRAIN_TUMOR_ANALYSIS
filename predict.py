# predict.py (single model)
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Paths
MODEL_PATH = "E:/DL PROJECT/brain_tumor_app/model/efficientnetb3_best.h5"
IMG_SIZE = (224, 224)
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

# Load model
print("🔄 Loading model...")
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

def predict_tumor(img_path):
    # Preprocess image
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    preds = model.predict(img_array, verbose=0)
    idx = np.argmax(preds)
    tumor_class = CLASSES[idx]
    confidence = float(preds[0][idx] * 100)

    return tumor_class, round(confidence, 2), preds[0]

if __name__ == "__main__":
    img_path = input("Enter the image path: ").strip()
    if not os.path.exists(img_path):
        raise FileNotFoundError("❌ Image not found! Please check your path.")

    print(f"🧠 Predicting tumor type for: {img_path}")
    tumor, conf, probs = predict_tumor(img_path)
    print(f"\n✅ Prediction: {tumor} ({conf}%)")
    print("📊 Class probabilities:")
    for i, c in enumerate(CLASSES):
        print(f"  - {c}: {probs[i]*100:.2f}%")
