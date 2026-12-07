import librosa 
import numpy as np
import os 
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter
from scipy.stats import kruskal
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

def bandpass_filter(data, sr, lowcut=1000, highcut=1500, order=5):
    nyquist = 0.5 * sr
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='bandpass')
    return lfilter(b, a, data)

def mfcc_extract(file_path, n_mfcc=44, lowcut= 1000, highcut= 1500):
    y,sr = librosa.load(file_path, sr=None)
    y_filt = bandpass_filter(y,sr,lowcut,highcut)
    mfcc = librosa.feature.mfcc(y=y_filt,sr=sr,n_mfcc=n_mfcc)
    mfcc_delta= librosa.feature.delta(mfcc)
    mfcc_delta2=librosa.feature.delta(mfcc,order=2)
    combined = np.vstack([mfcc,mfcc_delta,mfcc_delta2])
    return combined.T
 



audio_folder="data5"
audio_files = [f for f in os.listdir(audio_folder) if f.endswith('.wav') ]




X=[]
y=[]

for file in audio_files:
    mfcc= mfcc_extract(os.path.join(audio_folder,file))
    mfcc_mean =np.mean(mfcc, axis=0)
    X.append(mfcc_mean)

    fname_lower =file.lower()
    if 'og_ambulance' in fname_lower:
        y.append('ambulance')

    elif 'nonambulance airplaine' in fname_lower:
        y.append('nonambulance airplane')
    elif 'nonambulance helicopter' in fname_lower:
        y.append('nonambulance helicopter')
    elif 'nonambulance_carhorn ' in fname_lower:
        y.append('nonambulance_carhorn')
    elif 'nonambulance engine' in fname_lower:
        y.append('nonambulance engine')
    elif 'whitenoise' in fname_lower:
        y.append('whitenoise')
    elif 'ind_siren' in fname_lower:
        y.append('ind_siren')
    else:
        y.append('unknown')

    #label assingned
    # print(f"{file} → {y[-1]}")

X = np.array(X)
y = np.array(y)


print("Total files:", len(y))
mask =y != 'unknown'

X= X[mask]
y= y[mask]

p_val=[]
n_mfcc= X.shape[1]


unique_cls= np.unique(y)
grp={cls: X[y==cls] for cls in unique_cls}

for i in range(n_mfcc):
    samples=[grp[cls][:,i]for cls in unique_cls]
    stat,p =kruskal(*samples)
    p_val.append(p)

p_val=np.array(p_val)
sig_indices= np.where(p_val<0.05)[0]

le =LabelEncoder()
y_enc =le.fit_transform(y)


X_sel=X[:,sig_indices]
# X_sel = X
X_train,X_test,y_train,y_test=train_test_split(X_sel,y_enc,test_size=0.2,random_state=42)
clf=SVC(kernel='rbf',probability=True)
clf.fit(X_train,y_train)

print("train:",clf.score(X_train,y_train))
print("test:",clf.score(X_test,y_test))

os.makedirs("model", exist_ok=True)
joblib.dump(clf,"model/siren_svm_model.pkl")
joblib.dump(le,"model/label_encoder.pkl")
np.save("model/signicant_indices.npy",sig_indices)
print("model saved")

# mfcc plotting

# for cls in unique_cls:
#     cls_data = X[y==cls]
#     mean_mfcc = np.mean(cls_data,axis=0)
#     plt.plot(mean_mfcc,label=cls)

# plt.legend()
# plt.title("")
# plt.show()