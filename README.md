# Real-Time sEMG Gesture Recognition for Robotic Arm Control

This repository presents an end-to-end Machine Learning and Signal Processing pipeline designed to classify human hand gestures using surface Electromyography (sEMG) signals. The primary objective is to translate neuromuscular intentions into discrete control commands for **prosthetic hands and robotic arms**.

The project also contains a **RAG Knowledge Assistant**: a chatbot that answers questions about this project using this README and the evaluation reports as its knowledge base.

---

## 🎯 Project Goal & System Overview

- **Signal Input:** 8-channel surface EMG signals recorded while a person performs hand and wrist gestures.
- **Signal Processing:** Bandpass filter (20–450 Hz) and 50 Hz notch filter to remove noise.
- **Feature Extraction:** Root Mean Square (RMS) and Mean Absolute Value (MAV) per channel in sliding windows → 8 channels × 2 features = **16 features per window**.
- **Classification:** Random Forest classifier that predicts one of 6 gestures.
- **Deployment:** REST API built with FastAPI, packaged with Docker, with a web dashboard and a RAG chatbot.

```
raw sEMG (8 channels, 1000 Hz)
  → bandpass 20–450 Hz → notch 50 Hz          (src/processing/filters.py)
  → 100 ms windows, RMS + MAV per channel     (src/processing/features.py)
  → Random Forest (100 trees)                 (src/processing/train_model.py)
  → FastAPI: /predict, /predict-raw, /rag/ask (src/api/main.py)
```

---

## ✋ Supported Gestures

| Code | Gesture | Description |
|------|---------|-------------|
| 1 | Rest | Relaxed hand, almost no muscle activity |
| 2 | Fist | All fingers closed |
| 3 | Flexion | Wrist bent towards the palm |
| 4 | Extension | Wrist bent backwards |
| 5 | Radial Deviation | Wrist tilted towards the thumb side |
| 6 | Ulnar Deviation | Wrist tilted towards the little-finger side |

Class `0` in the raw data marks the signal between gestures (no gesture performed). It is removed before training.

---

## 📁 Dataset

- **Real data:** `data/raw/real_semg.txt` contains the columns `time`, `channel1` … `channel8` and `class`.
- **Sampling rate:** 1000 Hz (one sample per millisecond). The Nyquist frequency is therefore 500 Hz.
- **Signal scale:** raw values are very small (roughly −0.01 to +0.01), because sEMG amplitudes are in the microvolt to millivolt range.
- **Synthetic data:** `src/processing/genrate_data.py` generates a test signal (35 Hz + 90 Hz "muscle" components, an on/off activation pattern every 2 seconds, 50 Hz powerline noise and white noise). It was used to develop and check the filters before using real data.

---

## 🔧 Signal Processing (`src/processing/filters.py`)

Raw sEMG contains noise that would confuse the classifier. **Filters applied to the raw signal:** (1) a 4th-order Butterworth **bandpass filter from 20 Hz to 450 Hz**, then (2) a **50 Hz notch filter** against powerline noise. Both are applied with zero-phase filtering (`filtfilt`).

### 1. Bandpass filter (20–450 Hz)
- Most of the useful sEMG energy lies between 20 Hz and 450 Hz.
- **Below 20 Hz:** motion artifacts (cable and electrode movement) and baseline drift → removed.
- **Above 450 Hz:** mostly electronic noise → removed.
- Implementation: **4th-order Butterworth** filter, `scipy.signal.butter(4, [20/500, 450/500], btype="band")`. Butterworth was chosen because its passband is maximally flat, so the muscle signal inside 20–450 Hz is not distorted.

### 2. Notch filter (50 Hz)
- European mains electricity runs at 50 Hz and couples into the electrodes as a strong hum (powerline interference).
- Implementation: IIR notch filter, `scipy.signal.iirnotch(50/500, Q=30)`. The quality factor Q = 30 makes the notch narrow (about 1.7 Hz wide), so neighbouring EMG frequencies are kept. In the USA it would be set to 60 Hz.

### Zero-phase filtering
Both filters are applied with `scipy.signal.filtfilt`, which runs the filter forward and backward. This removes the phase delay, so muscle activations are not shifted in time. `filtfilt` needs the whole signal, which is fine for offline training; a real-time device would use a causal filter instead.

The filtered signals are saved as `filtered_channel1` … `filtered_channel8` in `data/processed/real_filtered_semg.csv`.

---

## 📊 Feature Extraction (`src/processing/features.py`)

### Sliding window
- **Window size:** 100 samples = **100 ms** at 1000 Hz.
- **Step size:** 50 samples = **50 % overlap** between windows. A new prediction is available every 50 ms.
- **Window label:** majority vote, i.e. the most frequent class inside the window.

### Features per channel

**Root Mean Square (RMS)** – the mean power of the signal. Higher RMS means a stronger muscle contraction.
$$RMS = \sqrt{\frac{1}{N} \sum_{i=1}^{N} x_i^2}$$

**Mean Absolute Value (MAV)** – the average rectified amplitude. Cheaper to compute than RMS and a robust measure of muscle activity.
$$MAV = \frac{1}{N} \sum_{i=1}^{N} |x_i|$$

8 channels × 2 features = **16 features**, ordered `RMS_ch1, MAV_ch1, RMS_ch2, MAV_ch2, …, RMS_ch8, MAV_ch8`.

Time-domain features were chosen because they need no FFT and can be computed on a small embedded device with very low latency.

The feature table is saved in `data/processed/real_features_semg.csv`.

---

## 🧠 Model Training (`src/processing/train_model.py`)

- **Algorithm:** `RandomForestClassifier(n_estimators=100, random_state=42)` from scikit-learn.
- **Why Random Forest:** works well on small tabular datasets, needs no feature scaling, is robust to noisy features (many trees vote), and predicts in microseconds.
- **Data:** 441 labelled windows (class 0 removed).
- **Split:** `train_test_split(test_size=0.2, stratify=y, random_state=42)` → 80 % training, 20 % test (89 windows). Stratified, so every gesture has the same share in both sets.
- **Saved model:** `src/models/gesture_rf_model.pkl` (joblib), loaded once when the API starts.

### Results

| Metric | Value |
|--------|-------|
| Test accuracy (single 80/20 split) | **87.64 %** |
| 5-fold cross-validation accuracy | ~85.5 % |
| Macro F1-score | 0.876 |

| Gesture | Precision | Recall | F1 |
|---------|-----------|--------|----|
| Rest | 1.00 | 1.00 | 1.00 |
| Fist | 0.93 | 1.00 | 0.97 |
| Flexion | 0.88 | 0.88 | 0.88 |
| Extension | 0.79 | 0.79 | 0.79 |
| Radial Deviation | 0.80 | 0.80 | 0.80 |
| Ulnar Deviation | 0.86 | 0.80 | 0.83 |

- **Easiest gesture to classify:** Rest is recognised perfectly because it has almost no muscle activity.
- **Hardest gestures to classify:** the **wrist movements** Extension (F1 0.79), Radial Deviation (0.80) and Ulnar Deviation (0.83), because they activate overlapping forearm muscles, so their sEMG patterns look similar. Most classification errors happen between these classes.
- The test set is small (89 windows), so one wrong window changes the accuracy by about 1.1 %. Cross-validation gives a more stable estimate.

Full report: `reports/classification_report.txt`

![Confusion Matrix](reports/confusion_matrix.png)

---

## 🌐 API Reference (`src/api/main.py`)

The API runs on port **8000**. Pages:
- `/` – web dashboard with the gesture predictor and the chatbot
- `/docs` – Swagger UI (interactive API documentation)
- `/redoc` – ReDoc documentation

### `POST /predict` – predict from pre-extracted features
For edge devices that compute RMS and MAV themselves (smallest payload).

```json
{"features": [0.00045, 0.00035, 0.00021, 0.00018, 0.00030, 0.00025, 0.00015, 0.00012,
              0.00018, 0.00015, 0.00022, 0.00018, 0.00055, 0.00045, 0.00028, 0.00022]}
```
- Exactly 16 values, every value between **0.0 and 0.01**. Otherwise HTTP 400 ("Out of bounds!").
- Response: `{"status": "success", "gesture_code": 2, "gesture_name": "Fist ✊"}`

### `POST /predict-raw` – predict from a raw signal window
```json
{"raw_signals": [[ch1, ch2, ch3, ch4, ch5, ch6, ch7, ch8], ...]}
```
- Matrix of N samples × **8 channels**, values between **−0.01 and +0.01**. Otherwise HTTP 400.
- The server computes RMS and MAV per channel, builds the 16 features and runs the model.
- Response also contains `"extracted_features_count": 16`.

### `POST /rag/ask` – ask the documentation assistant
```json
{"question": "How is RMS calculated?"}
```
Response: `{"status": "success", "question": "...", "answer": "..."}`

---

## 📚 RAG Knowledge Assistant (`rag/rag_engine.py`)

The chatbot uses **Retrieval-Augmented Generation (RAG)**: it first searches the project documentation and then lets an LLM answer only from what it found.

1. **Documents:** this `README.md` and all `.md` / `.txt` files in `reports/`.
2. **Chunking:** LangChain `RecursiveCharacterTextSplitter`, chunks of 500 characters with 50 characters overlap.
3. **Retrieval:** **BM25** keyword search (`BM25Retriever`, `rank_bm25`), top 3 chunks. BM25 needs no neural embeddings, so the Docker image stays small (no PyTorch).
4. **Generation:** the chunks and the question go to an LLM on the **Groq** API with temperature 0.2. The prompt tells the model to answer only from the context, which reduces hallucinations.
5. **Model:** `openai/gpt-oss-20b` by default, configurable with the environment variable `GROQ_MODEL`. (Llama 3.3 70B was used before, but Groq removed it.)

Because this README is the assistant's main knowledge source, every technical detail of the project is documented here.

---

## 🐳 Quick Start with Docker

You do not need to install Python. Pull and run the pre-built image from Docker Hub:

### 1. Get a free API key
Create a free Groq API key (needed for the chatbot) at [Groq Console](https://console.groq.com/keys).

### 2. Run the container
```bash
docker run -d -p 8000:8000 -e GROQ_API_KEY="YOUR_GROQ_API_KEY" --name semg_app sina22sas/semg-ai-engine:v3
```

### 3. Open the app
Go to http://localhost:8000 for the dashboard, or http://localhost:8000/docs for Swagger UI.

### Build the image yourself
```bash
docker build -t semg-ai-engine .
docker run -d -p 8000:8000 -e GROQ_API_KEY="YOUR_GROQ_API_KEY" semg-ai-engine
```
The image is based on `python:3.11-slim`. The API key is passed as an environment variable and is never stored in the image (`.env` is excluded by `.dockerignore`).

---

## 💻 Run Locally without Docker

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
set GROQ_API_KEY=your_key        # Windows  (Linux/macOS: export GROQ_API_KEY=your_key)
uvicorn src.api.main:app --reload
```

Re-run the full training pipeline (scripts use relative paths, so run them from `src/processing`):
```bash
cd src/processing
python filters.py       # raw → filtered signal
python features.py      # filtered signal → 16 features per window
python train_model.py   # features → model + reports
```
The training scripts additionally need `scipy` and `matplotlib`.

---

## 🗂️ Project Structure

```
data/raw/              raw sEMG recordings (real + synthetic)
data/processed/        filtered signals and feature tables
src/processing/        filters, feature extraction, training, synthetic data generator
src/models/            trained Random Forest model (.pkl)
src/api/main.py        FastAPI app, dashboard and endpoints
src/visualization/     plotting scripts for raw, filtered and feature signals
rag/rag_engine.py      RAG assistant (BM25 + Groq LLM)
reports/               classification report, confusion matrix, figures
Dockerfile             container definition
```

---

## ⚠️ Known Limitations & Next Steps

- **Optimistic accuracy:** windows overlap by 50 %, so with a random split almost identical windows can be in both training and test set. A split by time blocks gives a lower but more honest accuracy (~74 %).
- **No filtering in `/predict-raw`:** the model is trained on filtered signals, but `/predict-raw` computes features from the unfiltered input. Applying the same filters in the API (which needs at least ~30 samples per request) would make training and serving consistent.
- **Offline filtering:** `filtfilt` is non-causal; a real-time prosthesis controller would need a causal filter.
- **Single recording:** the model is trained on one dataset; other people or electrode positions would need recalibration.
- **Possible improvements:** more time-domain features (Waveform Length, Zero Crossings, Slope Sign Changes), other classifiers (SVM, LDA, Logistic Regression), longer windows (200 ms).
