# 1. Import library yang diperlukan
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import kagglehub

# Download latest version
path = kagglehub.dataset_download("drgfreeman/rockpaperscissors")

print("Path to dataset files:", path)

# 2. Persiapan Data menggunakan ImageDataGenerator
# Pastikan folder dataset "rockpaperscissors" berada di direktori yang sama dengan script ini
dataset_path = path + "/rps-cv-images"

# Menyiapkan generator untuk preprocessing dan augmentasi data (scaling pixel 0-1)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2 # Membagi data 80% untuk training, 20% untuk validasi
)

# Generator Data Latih (Training)
train_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

# Generator Data Validasi (Testing)
validation_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# 3. Membangun Arsitektur Model CNN
model = Sequential([
    # Layer Konvolusi dan Pooling 1
    Conv2D(32, (3,3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2,2),
    
    # Layer Konvolusi dan Pooling 2
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    
    # Layer Konvolusi dan Pooling 3
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    
    # Flatten (Meratakan fitur 2D menjadi 1D)
    Flatten(),
    
    # Fully Connected Layer
    Dense(512, activation='relu'),
    Dense(3, activation='softmax') # 3 kelas (Batu, Gunting, Kertas)
])

# Melihat ringkasan arsitektur model
model.summary()

# 4. Kompilasi Model
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# 5. Melatih Model (Model Fitting)
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=10
)

# 6. Evaluasi Model pada Data Validasi
val_loss, val_acc = model.evaluate(validation_generator)
print(f'Validation loss: {val_loss}, Validation accuracy: {val_acc}')

# 7. Memprediksi Gambar Baru
predictions = model.predict(validation_generator)
print(predictions) # Output berupa probabilitas prediksi tiap kelas