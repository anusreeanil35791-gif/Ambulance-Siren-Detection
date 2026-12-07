# Ambulance Siren Detection Using Machine Learning

## Overview

This project implements an automated ambulance siren detection system using audio signal processing and machine learning. The system analyzes incoming audio, extracts relevant acoustic features, and uses a Support Vector Machine (SVM) classifier to identify ambulance sirens and distinguish them from other environmental sounds.

The project was developed during an internship at the **CSIR – National Aerospace Laboratories (NAL), Aerospace Electronics and Systems Division**.

## Features

- Real-time audio capture using a microphone.
- Band-pass filtering to isolate relevant frequency components.
- MFCC (Mel-Frequency Cepstral Coefficients) feature extraction.
- MFCC delta and delta-delta feature extraction.
- Kruskal–Wallis statistical test for significant feature selection.
- SVM-based audio classification.
- Real-time prediction output with confidence scores.

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn, Support Vector Machine (SVM)
- **Audio Processing:** Librosa, SciPy
- **Numerical Processing:** NumPy
- **Model Serialization:** Joblib
- **Hardware:** Raspberry Pi, Microphone

## Project Structure

```text
Ambulance_Siren_Detection/
│
├── model/
│   ├── label_encoder.pkl
│   ├── signicant_indices.npy
│   ├── siren_model_utils.py
│   └── siren_svm_model.pkl
│
├── realtime_detector.py
├── train_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Working Principle

### 1. Audio Preprocessing
The input audio is passed through a band-pass filter to retain the selected frequency range and reduce unwanted frequency components.

### 2. Feature Extraction
MFCC features are extracted from the audio signal. First-order and second-order delta coefficients are also calculated to capture changes in the audio characteristics.

### 3. Feature Selection
The Kruskal–Wallis statistical test is used to identify statistically significant features for classification.

### 4. Model Training
The selected features are used to train an SVM classifier with an RBF kernel. The trained model, label encoder, and selected feature indices are saved using Joblib and NumPy.

### 5. Real-Time Detection
The system captures audio through a microphone, extracts features, and passes them to the trained classifier. The predicted class and confidence score are displayed in the terminal.

## Installation and Setup

Clone the repository:

```bash
git clone <https://github.com/anusreeanil35791-gif/Ambulance-Siren-Detection.git>
cd Ambulance_Siren_Detection
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

To start real-time ambulance siren detection:

```bash
python realtime_detector.py
```

To stop the program, press `Ctrl + C`.

## Model Training

The training script is provided as `train_model.py`.

The original audio dataset is not included in this repository. To train the model from scratch, provide your own WAV audio dataset in a folder named `data5/`, following the filename-label conventions used in the training script.

Run:

```bash
python train_model.py
```

The trained model files will be saved in the `model/` directory.

**Note:** The included trained model can be used for inference without downloading the original training dataset.

## Hardware Implementation

The project was developed with Raspberry Pi as the target platform for audio acquisition and real-time siren detection.

## Future Improvements

- Improve classification accuracy using a larger and more diverse audio dataset.
- Optimize inference for resource-constrained embedded platforms.
- Integrate detection output with traffic signal control systems.
- Evaluate performance under different real-world traffic and environmental noise conditions.

## Author

**Anusree Anil**

Electronics and Communication Engineering

