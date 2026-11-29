"""Per-stage diagnostic: what does each stage of the chain do on its own?"""
import csv, random, sys, warnings
import numpy as np, soundfile as sf
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import rtc_chain as R
warnings.filterwarnings("ignore")
ROOT="/mnt/rtc-sdd/data/rtcfake"; WAV=f"{ROOT}/data/wav"

def feats(x, sr=16000):
    rms=float(np.sqrt(np.mean(x.astype(np.float64)**2))+1e-12)
    n,hop=1024,512
    fr=[x[i:i+n]*np.hanning(n) for i in range(0,max(1,len(x)-n),hop)]
    S=np.abs(np.fft.rfft(np.stack(fr),axis=1)).mean(0)+1e-12
    f=np.fft.rfftfreq(n,1/sr); tot=S.sum()
    return dict(rms=rms, hf6=float(S[f>6000].sum()/tot),
                crest=float(np.abs(x).max()/rms), dur=len(x)/sr)

pairs=[(r["offline_id"],r["online_id"]) for r in
       csv.DictReader(open(f"{ROOT}/data/meta/train_offline_online_pairs.csv")) if r["online_id"]]
random.seed(2); rng=np.random.default_rng(2)
files=[p[0] for p in random.sample(pairs,40)]

stages = {
  "ns only":        lambda x: R.noise_suppression(x, 1.0, rng),
  "agc/drc only":   lambda x: R.agc_drc(x, rng=rng),
  "opus 24k":       lambda x: R.opus_codec(x, 24000),
  "opus 48k":       lambda x: R.opus_codec(x, 48000),
  "opus 64k":       lambda x: R.opus_codec(x, 64000),
  "plc only":       lambda x: R.packet_loss(x, 0.03, rng=rng),
  "vad only":       lambda x: R.vad_trim(x, rng),
}
print(f"{'stage':<16}{'ΔRMS%':>9}{'Δcrest%':>10}{'Δhf6%':>9}{'Δdur%':>9}")
print("-"*54)
print(f"{'TARGET (real)':<16}{95.9:>9.1f}{-16.2:>10.1f}{-29.6:>9.1f}{-0.4:>9.1f}")
print("-"*54)
for name, fn in stages.items():
    d=[]
    for p in files:
        x,_=sf.read(f"{WAV}/{p}", dtype="float32")
        if len(x)<4000: continue
        a=feats(x); b=feats(fn(x))
        d.append({k:(b[k]-a[k])/abs(a[k])*100 for k in a})
    m={k:np.median([q[k] for q in d]) for k in d[0]}
    print(f"{name:<16}{m['rms']:>9.1f}{m['crest']:>10.1f}{m['hf6']:>9.1f}{m['dur']:>9.1f}")
