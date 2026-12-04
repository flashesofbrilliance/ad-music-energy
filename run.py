"""Upbeat vs mellow on DEAM: CLAP zero-shot vs CLAP embeddings + logistic regression."""
import glob, json, os, sys
import numpy as np, pandas as pd, librosa, torch
from transformers import ClapModel, ClapProcessor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

D = sys.argv[1]
A = f"{D}/annotations"
avg = pd.read_csv(f"{A}/annotations averaged per song/song_level/static_annotations_averaged_songs_1_2000.csv", skipinitialspace=True)
raters = pd.read_csv(f"{A}/annotations per each rater/song_level/static_annotations_songs_1_2000.csv", skipinitialspace=True)

audio = {int(os.path.basename(p)[:-4]): p for p in glob.glob(f"{D}/**/*.mp3", recursive=True)}
avg = avg[avg.song_id.isin(audio)].sort_values("arousal_mean")
lo, hi = avg.head(100), avg.tail(100)
sel = pd.concat([lo.assign(y=0), hi.assign(y=1)]).reset_index(drop=True)
print("arousal cutoffs (1-9 scale): mellow <=", lo.arousal_mean.max(), " upbeat >=", hi.arousal_mean.min())

# Rater agreement: share of individual ratings on the same side of the scale midpoint (5) as the label
r = raters[raters.SongId.isin(sel.song_id)].merge(sel[["song_id", "y"]], left_on="SongId", right_on="song_id")
side = np.where(r.Arousal > 5, 1, np.where(r.Arousal < 5, 0, -1))
agree = float((side == r.y).mean())
print(f"individual rater agreement with label: {agree:.1%} over {len(r)} ratings")

dev = "mps" if torch.backends.mps.is_available() else "cpu"
name = "laion/clap-htsat-unfused"
model, proc = ClapModel.from_pretrained(name).to(dev).eval(), ClapProcessor.from_pretrained(name)

embs = []
for sid in sel.song_id:
    wav, _ = librosa.load(audio[sid], sr=48000, mono=True, offset=15, duration=10)  # 10s mid-clip
    with torch.no_grad():
        x = proc(audios=[wav], sampling_rate=48000, return_tensors="pt").to(dev)
        e = model.get_audio_features(**x)
    embs.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy()[0])
X = np.stack(embs); y = sel.y.values

prompts = ["mellow, calm, relaxed background music", "upbeat, energetic, lively background music"]
with torch.no_grad():
    t = proc(text=prompts, return_tensors="pt", padding=True).to(dev)
    T = torch.nn.functional.normalize(model.get_text_features(**t), dim=-1).cpu().numpy()
zs = (X @ T.T).argmax(1)
zs_acc = float((zs == y).mean())

clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
pred = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
lr_acc = float((pred == y).mean())

miss = sel[pred != y][["song_id", "arousal_mean", "valence_mean", "y"]].head(6).to_dict("records")
out = dict(n=len(y), rater_agreement=agree, zero_shot=zs_acc, embed_lr=lr_acc,
           cutoffs=[float(lo.arousal_mean.max()), float(hi.arousal_mean.min())], misses=miss)
print(json.dumps(out, indent=1))
json.dump(out, open(f"{D}/../results.json", "w"), indent=1)
