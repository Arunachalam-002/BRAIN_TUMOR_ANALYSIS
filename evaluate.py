# evaluate.py
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix

# --------------------------
# Config
# --------------------------
IMG_SIZE = (224, 224)   # 👈 make sure this matches your training size
BATCH_SIZE = 32
MODEL_PATH = "model/efficientnetb3_best.h5"  # 👈 change if using different model
TEST_DIR = "data/Training"   # 👈 update this to your test dataset folder

# --------------------------
# Load Test Data
# --------------------------
test_datagen = ImageDataGenerator(rescale=1./255)

test_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# --------------------------
# Load Model
# --------------------------
print("[INFO] Loading model...")
model = load_model(MODEL_PATH)

# --------------------------
# Predictions
# --------------------------
print("[INFO] Running predictions...")
pred_probs = model.predict(test_gen, verbose=1)
y_pred = np.argmax(pred_probs, axis=1)
y_true = test_gen.classes

# --------------------------
# Class Labels
# --------------------------
labels = list(test_gen.class_indices.keys())

# --------------------------
# Classification Report
# --------------------------
print("\n[INFO] Classification Report:\n")
print(classification_report(y_true, y_pred, target_names=labels))

# --------------------------
# Confusion Matrix
# --------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", 
            xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()
