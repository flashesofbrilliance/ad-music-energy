"""Bet 0 guardrails: shuffled-label control, prompt paraphrase spread, middle-band regression (E1b),
and bootstrap intervals. Recomputes CLAP embeddings for 200 extremes + 200 middle tracks."""
import glob, json, os, sys
import numpy as np, pandas as pd, librosa, torch
from transformers import ClapModel, ClapProcessor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

D = sys.argv[1]; rng = np.random.default_rng(0)
avg = pd.read_csv(f"{D}/annotations/annotations averaged per song/song_level/static_annotations_averaged_songs_1_2000.csv", skipinitialspace=True)
audio = {int(os.path.basename(p)[:-4]): p for p in glob.glob(f"{D}/**/*.mp3", recursive=True)}
avg = avg[avg.song_id.isin(audio)].sort_values("arousal_mean").reset_index(drop=True)
ext = pd.concat([avg.head(100).assign(y=0), avg.tail(100).assign(y=1)]).reset_index(drop=True)
mid_i = len(avg) // 2
mid = avg[(avg.arousal_mean>=3.5)&(avg.arousal_mean<=6.5)].sample(200, random_state=0).reset_index(drop=True)

dev = "mps" if torch.backends.mps.is_available() else "cpu"
name = "laion/clap-htsat-unfused"
model, proc = ClapModel.from_pretrained(name).to(dev).eval(), ClapProcessor.from_pretrained(name)
def emb(ids):
    out = []
    for sid in ids:
        wav, _ = librosa.load(audio[sid], sr=48000, mono=True, offset=15, duration=10)
        with torch.no_grad():
            e = model.get_audio_features(**proc(audios=[wav], sampling_rate=48000, return_tensors="pt").to(dev))
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy()[0])
    return np.stack(out)
X, y = emb(ext.song_id), ext.y.values
Xm, ym = emb(mid.song_id), mid.arousal_mean.values

clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
cv = StratifiedKFold(5, shuffle=True, random_state=0)
pred = cross_val_predict(clf(), X, y, cv=cv)
acc = (pred == y).mean()
boot = [((pred == y)[i]).mean() for i in [rng.integers(0, len(y), len(y)) for _ in range(2000)]]
shuf = [(cross_val_predict(clf(), X, rng.permutation(y), cv=cv) == y).mean() for _ in range(5)]

paras = [("mellow, calm, relaxed background music", "upbeat, energetic, lively background music"),
         ("slow quiet music", "fast loud music"),
         ("low energy song", "high energy song"),
         ("soft gentle ambient track", "driving exciting dance track")]
zs = {}
for lo, hi in paras:
    with torch.no_grad():
        T = torch.nn.functional.normalize(model.get_text_features(**proc(text=[lo, hi], return_tensors="pt", padding=True).to(dev)), dim=-1).cpu().numpy()
    zs[f"{lo} | {hi}"] = float(((X @ T.T).argmax(1) == y).mean())

reg = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
pm = cross_val_predict(reg, Xm, ym, cv=KFold(5, shuffle=True, random_state=0))
rho = spearmanr(pm, ym).correlation
out = dict(extremes_acc=float(acc), acc_95ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
           shuffled_label_acc=[round(float(s), 3) for s in shuf], zero_shot_by_prompt=zs,
           zero_shot_spread=float(max(zs.values()) - min(zs.values())),
           middle_band=dict(n=len(ym), arousal_range=[float(ym.min()), float(ym.max())], spearman=float(rho)))
print(json.dumps(out, indent=1))
json.dump(out, open(f"{D}/../guardrails_mid.json", "w"), indent=1)
