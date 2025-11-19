# train_model_optimized.py
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization, Input
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, LearningRateScheduler
from tensorflow.keras import regularizers
from sklearn.utils.class_weight import compute_class_weight

# -------------------------
# Paths
# -------------------------
train_dir = "E:/DL PROJECT/brain_tumor_app/data/Training"
model_save_path = "E:/DL PROJECT/brain_tumor_app/model/brain_tumor_model_optimized.h5"

# -------------------------
# Parameters
# -------------------------
IMG_SIZE = (300, 300)
BATCH_SIZE = 32
NUM_CLASSES = 4
EPOCHS_STAGE1 = 10
EPOCHS_STAGE2 = 20

# -------------------------
# Data Augmentation
# -------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.25,
    brightness_range=[0.7, 1.3],
    horizontal_flip=True,
    vertical_flip=True,
    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

print("\n📘 Class indices:", train_data.class_indices)

# -------------------------
# Compute class weights
# -------------------------
labels = train_data.classes
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels
)
class_weights = dict(enumerate(class_weights))
print("⚖️ Class weights:", class_weights)

# -------------------------
# Base Model (EfficientNetB3)
# -------------------------
base_model = EfficientNetB3(
    weights="imagenet",
    include_top=False,
    input_tensor=Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
)

# Stage 1: Freeze all layers
base_model.trainable = False

# -------------------------
# Classification Head
# -------------------------
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
x = Dense(512, activation="relu", kernel_regularizer=regularizers.l2(0.001))(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
output = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

# -------------------------
# Compile Model (Stage 1)
# -------------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# -------------------------
# Callbacks
# -------------------------
checkpoint = ModelCheckpoint(model_save_path, monitor="val_accuracy", save_best_only=True, verbose=1)
early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

# Cosine Decay Learning Rate
def cosine_decay(epoch):
    initial_lr = 1e-4
    min_lr = 1e-6
    return min_lr + 0.5 * (initial_lr - min_lr) * (1 + np.cos(np.pi * epoch / EPOCHS_STAGE1))

cosine_scheduler = LearningRateScheduler(cosine_decay)

# -------------------------
# Stage 1: Train Head
# -------------------------
print("\n🚀 Stage 1: Training classification head only...\n")
history_stage1 = model.fit(
    
    train_data,
    validation_data=val_data,
    epochs=EPOCHS_STAGE1,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop, cosine_scheduler]
)

print("✅ Stage 1 complete. Model partially trained.")

# -------------------------
# Stage 2: Fine-tuning
# -------------------------
print("\n🚀 Stage 2: Fine-tuning top layers...\n")
for layer in base_model.layers[-100:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history_stage2 = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS_STAGE2,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop]
)

print(f"🎯 Training complete. Final model saved at: {model_save_path}")
