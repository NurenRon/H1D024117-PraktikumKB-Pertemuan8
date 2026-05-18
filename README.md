# 🧠 Praktikum 8: Klasifikasi Gambar "Rock Paper Scissors" dengan CNN (TensorFlow & Keras)

Repositori ini berisi implementasi dari **Praktikum 8 Mata Kuliah Kecerdasan Buatan**.  
Program ini mengimplementasikan **Convolutional Neural Network (CNN)** menggunakan library **TensorFlow** dan **Keras** untuk menyelesaikan permasalahan **Klasifikasi Gambar (*Image Classification*)**.

Model AI yang dibangun mampu mengenali dan membedakan 3 kategori gambar tangan:

- ✊ Rock (Batu)
- ✋ Paper (Kertas)
- ✌️ Scissors (Gunting)

berdasarkan hasil ekstraksi fitur visual dari piksel gambar.

---

# 🛠️ Prasyarat (Prerequisites)

Sangat disarankan menjalankan project ini menggunakan:

- **Google Colab**
- GPU Runtime (T4 GPU)

karena proses *training* CNN membutuhkan komputasi yang cukup besar.

Namun, apabila ingin menjalankan program di komputer lokal, install terlebih dahulu seluruh library berikut:

```bash
pip install tensorflow pandas numpy matplotlib scikit-learn kagglehub
```

---

# 🚀 Cara Menjalankan Program

## 📌 Opsi 1 — Menggunakan Google Colab (Direkomendasikan)

### 1. Buka Google Colab

Masuk ke:

```text
https://colab.research.google.com/
```

---

### 2. Aktifkan GPU

Pilih menu:

```text
Runtime > Change runtime type > Hardware Accelerator > T4 GPU
```

---

### 3. Salin Kode Program

Salin seluruh kode dari repository ini ke dalam Notebook Google Colab.

---

### 4. Jalankan Program

Program akan otomatis:

- Mengunduh dataset dari Kaggle menggunakan `kagglehub`
- Melakukan preprocessing gambar
- Membagi data training dan validation
- Melatih model CNN selama 10 epoch

---

### 5. Tunggu Hingga Training Selesai

Setelah proses selesai, sistem akan menampilkan:

- Accuracy Training
- Accuracy Validation
- Loss Training
- Loss Validation

---

# 📖 Penjelasan Kode Program

Program dibagi menjadi beberapa tahapan utama berikut:

---

# 1️⃣ Persiapan Dataset (*Kagglehub*)

Program menggunakan library `kagglehub` untuk mengunduh dataset secara otomatis dari Kaggle.

Dataset yang digunakan adalah:

```text
Rock Paper Scissors Image Dataset
```

Dataset kemudian diarahkan ke folder:

```text
/rps-cv-images
```

yang berisi 3 kelas utama:

- `rock`
- `paper`
- `scissors`

---

# 2️⃣ Preprocessing Data (*ImageDataGenerator*)

Tahapan preprocessing menggunakan `ImageDataGenerator` dari Keras untuk:

## ✅ Normalisasi Gambar

Nilai piksel dibagi dengan `255` agar berada pada rentang:

```text
0 - 1
```

---

## ✅ Labeling Otomatis

Nama folder otomatis dijadikan label kelas oleh Keras.

Contoh:

| Folder | Label |
|---|---|
| rock | Rock |
| paper | Paper |
| scissors | Scissors |

---

## ✅ Split Dataset

Dataset dibagi menjadi:

- **80% Training Data**
- **20% Validation Data**

menggunakan parameter:

```python
validation_split=0.2
```

---

## ✅ Resize Gambar

Seluruh gambar diubah menjadi ukuran:

```text
150 x 150 piksel
```

agar seragam dan mudah diproses CNN.

---

# 3️⃣ Arsitektur CNN (*Convolutional Neural Network*)

Model dibangun menggunakan `Sequential Model`.

---

## 🔹 Conv2D Layer

Model memiliki:

- 32 Filter
- 64 Filter
- 128 Filter

Lapisan ini bertugas mengekstrak fitur gambar seperti:

- Tepi tangan
- Bentuk jari
- Pola visual

menggunakan fungsi aktivasi:

```text
ReLU
```

---

## 🔹 MaxPooling2D Layer

Digunakan setelah Conv2D untuk:

- Mengurangi ukuran fitur gambar
- Mempercepat komputasi
- Mengurangi risiko overfitting

---

## 🔹 Flatten Layer

Mengubah data fitur 2D menjadi 1D agar dapat diproses oleh Dense Layer.

---

## 🔹 Dense Layer

Model menggunakan:

- Dense Layer 512 neuron
- Output Layer 3 neuron

Output Layer menggunakan aktivasi:

```text
Softmax
```

untuk menentukan probabilitas kelas:

- Rock
- Paper
- Scissors

---

# 4️⃣ Kompilasi dan Training

## ⚙️ Kompilasi Model

Model dikompilasi menggunakan:

| Komponen | Digunakan |
|---|---|
| Optimizer | Adam |
| Loss Function | categorical_crossentropy |

---

## ⚙️ Training Model

Training dilakukan menggunakan:

```python
model.fit()
```

dengan konfigurasi:

| Parameter | Nilai |
|---|---|
| Epoch | 10 |
| Batch Size | Default Keras |

Setiap epoch akan menampilkan:

- Accuracy
- Validation Accuracy
- Loss
- Validation Loss

---

# 5️⃣ Evaluasi Model

Setelah training selesai, model akan diuji menggunakan data validasi.

Hasil evaluasi meliputi:

- ✅ Validation Accuracy
- ✅ Validation Loss

---

## 📌 Prediksi Gambar

Model juga dapat melakukan prediksi menggunakan:

```python
model.predict()
```

Output berupa probabilitas masing-masing kelas gambar.

---

# 📚 Teknologi yang Digunakan

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-Learn
- Kagglehub

---

# 🎯 Tujuan Praktikum

Praktikum ini bertujuan untuk:

- Memahami dasar CNN
- Memahami klasifikasi gambar
- Mengimplementasikan TensorFlow & Keras
- Melakukan preprocessing citra digital
- Melatih model AI berbasis Computer Vision

---

# ✨ Penutup

Project ini dibuat sebagai pemenuhan tugas:

> **Praktikum Kecerdasan Buatan — Praktikum 8**

Semoga project ini dapat membantu memahami implementasi dasar:

- **Computer Vision**
- **Image Classification**
- **Convolutional Neural Network (CNN)**

menggunakan TensorFlow dan Keras 🚀
