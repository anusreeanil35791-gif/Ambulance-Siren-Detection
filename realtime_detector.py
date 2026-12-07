import sounddevice as sd
import numpy as np
import librosa
import queue
import time
from model.siren_model_utils import le,clf,significant_indices
from scipy.signal import butter, lfilter

sr=22050
duration =5
block_size=int(sr*duration)
q=queue.Queue()

def bandpass_filter(data, sr, lowcut=1000, highcut=1500, order=5):
    nyquist = 0.5 * sr
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='bandpass')
    return lfilter(b, a, data)


def mfcc_extract(audio,sr,indices):
    
    y_filt = bandpass_filter(audio,sr)
    mfcc = librosa.feature.mfcc(y=y_filt,sr=sr,n_mfcc=44)
    mfcc_delta= librosa.feature.delta(mfcc)
    mfcc_delta2=librosa.feature.delta(mfcc,order=2)
    combined = np.vstack([mfcc,mfcc_delta,mfcc_delta2])
    mfcc_mean= np.mean(combined.T,axis=0)
    return mfcc_mean[indices].reshape(1,-1)

def audio_callback(indata,frames,time_info,status):
    q.put(indata.copy())

def realtime_siren_det():
    
    print("listening...")
    with sd.InputStream(samplerate=sr, channels=1, blocksize=block_size, callback= audio_callback):
        try:
            while True:
                audio=q.get().flatten()
                features =mfcc_extract(audio,sr,significant_indices)
                pred= clf.predict(features)[0]
                prob= clf.predict_proba(features)[0][1]
                pred_label= le.inverse_transform([pred])[0]
                print(f"pred label:'{pred_label}',prob:{prob:.3f}")
                if pred_label == "ambulance" :
                    print(f"[{time.strftime('%H:%M:%S')}]Siren Detected - confidence:{prob:.3f}")
                else:
                    print(f"[{time.strftime('%H:%M:%S')}]No siren - confidence:{prob:.4f}")
                
        except KeyboardInterrupt: 
            print("stopped")

            
if __name__=="__main__":
    realtime_siren_det()