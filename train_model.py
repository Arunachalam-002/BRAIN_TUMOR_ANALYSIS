# train_model.py

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, LearningRateScheduler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import regularizers

# -------------------------
# Paths
# -------------------------
train_dir = "E:/DL PROJECT/brain_tumor_app/data/Training"
model_save_path = "E:/DL PROJECT/brain_tumor_app/model/brain_tumor_model.h5"

# -------------------------
# Parameters
# -------------------------
img_size = (224, 224)
batch_size = 32
num_classes = 4
epochs_stage1 = 20
epochs_stage2 = 15

# -------------------------
# Data Generators with Augmentation + Validation Split
# -------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.15,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True,   # okay for MRI
    validation_split=0.2
)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

print("Class indices:", train_data.class_indices)

# -------------------------
# Compute Class Weights
# -------------------------
labels = train_data.classes
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels
)
class_weights = dict(enumerate(class_weights))
print("Class weights:", class_weights)

# -------------------------
# Base Model (EfficientNetB3)
# -------------------------
base_model = EfficientNetB3(
    weights="imagenet",
    include_top=False,
    input_tensor=Input(shape=(224, 224, 3))
)

# Freeze base layers initially
base_model.trainable = False

# -------------------------
# Custom Classification Head
# -------------------------
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
x = Dense(512, activation="relu", kernel_regularizer=regularizers.l2(0.001))(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
output = Dense(num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

# -------------------------
# Compile Model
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
early_stop = EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)

# Cosine Decay Learning Rate
def cosine_decay(epoch):
    initial_lr = 1e-4
    min_lr = 1e-6
    return min_lr + 0.5 * (initial_lr - min_lr) * (1 + np.cos(np.pi * epoch / epochs_stage1))

cosine_scheduler = LearningRateScheduler(cosine_decay)

# -------------------------
# Training (Stage 1 - Train head only)
# -------------------------
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=epochs_stage1,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop, cosine_scheduler]
)

print("✅ Stage 1 complete. Model saved to:", model_save_path)

# -------------------------
# Fine-tuning (Stage 2 - Unfreeze deeper layers)
# -------------------------
for layer in base_model.layers[-100:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history_finetune = model.fit(
    train_data,
    validation_data=val_data,
    epochs=epochs_stage2,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop]
)

print("✅ Stage 2 fine-tuning complete. Final model saved to:", model_save_path)
