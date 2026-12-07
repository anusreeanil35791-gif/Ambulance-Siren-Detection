import joblib
import numpy as np

clf=joblib.load("model/siren_svm_model.pkl")
le = joblib.load("model/label_encoder.pkl")

significant_indices=np.load("model/signicant_indices.npy")
print("significant_indices",significant_indices)