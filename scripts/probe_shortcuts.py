"""Probe for trivial shortcuts: can silence/duration alone predict the label?

RTCFake was built by concatenating clips before transmission and re-segmenting on
timestamps, which can imprint systematic boundary artifacts. Published work shows
leading-silence duration alone reaches ~98% AUC on some deepfake sets.

If a shortcut exists it changes everything: the baseline's deterministic first-4s crop
would be feeding on it, and it would explain a clean-good/noisy-bad profile exactly
(noise destroys a silence cue). Uses TRAINING data only.
"""
import csv, random, sys, warnings
import numpy as np, soundfile as sf
warnings.filterwarnings("ignore")
ROOT = "/mnt/rtc-sdd/data/rtcfake"; WAV = f"{ROOT}/data/wav/train"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 600

def feats(x, sr=16000):
    n, hop = 400, 160
    if len(x) < n * 4: return None
    idx = np.arange(0, len(x) - n, hop)
    e = np.array([np.sqrt((x[i:i+n]**2).mean() + 1e-12) for i in idx])
    db = 20*np.log10(e + 1e-12); peak = db.max()
    voiced = db > peak - 35
    lead = int(np.argmax(voiced)) * hop / sr if voiced.any() else len(x)/sr
    trail = (len(voiced) - 1 - int(np.argmax(voiced[::-1]))) * hop / sr if voiced.any() else 0
    trail = len(x)/sr - trail
    return dict(dur=len(x)/sr, lead_sil=lead, trail_sil=max(0.0, trail),
                rms=float(np.sqrt((x**2).mean())), voiced_frac=float(voiced.mean()),
                dc=float(x.mean()), peak=float(np.abs(x).max()))

rows = []
for line in open(f"{ROOT}/data/train_label.txt"):
    p = line.split()
    if len(p) == 2: rows.append((p[0], 1 if p[1].lower()=="spoof" else 0))
random.seed(0)
X, Y, G = [], [], []
for uid, y in random.sample(rows, N):
    try: x, _ = sf.read(f"{WAV}/{uid}", dtype="float32")
    except Exception: continue
    if x.ndim > 1: x = x.mean(1)
    f = feats(x)
    if f: X.append(f); Y.append(y); G.append(uid.split("/")[0])
keys = list(X[0].keys())
Xa = np.array([[d[k] for k in keys] for d in X]); Ya = np.array(Y); Ga = np.array(G)
print(f"probed {len(Ya)} training clips ({100*Ya.mean():.1f}% spoof)\n")

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def auc(cols, label, mask=None):
    m = np.ones(len(Ya), bool) if mask is None else mask
    if m.sum() < 50 or len(np.unique(Ya[m])) < 2: return
    idx = [keys.index(c) for c in cols]
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    p = cross_val_predict(pipe, Xa[m][:, idx], Ya[m], cv=5, method="predict_proba")[:, 1]
    a = roc_auc_score(Ya[m], p)
    flag = "  <-- SHORTCUT" if a > 0.80 else ("  <- weak cue" if a > 0.65 else "")
    print(f"  {label:<42} AUC {a:.4f}{flag}")

print("single features, all training data:")
for k in keys: auc([k], k)
print("\ncombined:")
auc(keys, "all 7 features")
auc(["lead_sil", "trail_sil", "dur"], "silence + duration only")
print("\nsplit by offline/online:")
for g in ("offline", "online"):
    auc(["lead_sil", "trail_sil", "dur"], f"silence+duration, {g}", Ga == g)
print("\n  AUC 0.5 = no signal, 1.0 = perfect. >0.80 means a trivial shortcut exists.")
