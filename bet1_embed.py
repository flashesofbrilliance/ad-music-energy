"""Bet 1: CLAP embeddings for every DEAM and PMEmo track, cached to npz.
usage: bet1_embed.py deam <deam_dir> <out.npz> | pmemo <PMEmo2019_dir> <out.npz>
DEAM: 10 s window from 15 s in (as Bet 0). PMEmo: 10 s window centred in the chorus clip."""
import glob, os, sys
import numpy as np, pandas as pd, librosa, torch
from transformers import ClapModel, ClapProcessor

kind, D, out = sys.argv[1:4]
if kind == "deam":
    audio = {int(os.path.basename(p)[:-4]): p for p in glob.glob(f"{D}/**/*.mp3", recursive=True)}
    ids = sorted(audio); win = lambda p: dict(offset=15, duration=10)
else:
    audio = {int(os.path.basename(p)[:-4]): p for p in glob.glob(f"{D}/chorus/*.mp3")}
    ids = sorted(audio)
    def win(p):
        d = librosa.get_duration(path=p)
        return dict(offset=max(0.0, (d - 10) / 2), duration=10)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
name = "laion/clap-htsat-unfused"
model, proc = ClapModel.from_pretrained(name).to(dev).eval(), ClapProcessor.from_pretrained(name)
E, ok, bad = [], [], []
for n, sid in enumerate(ids):
    try:
        wav, _ = librosa.load(audio[sid], sr=48000, mono=True, **win(audio[sid]))
        if len(wav) < 48000: raise ValueError("clip shorter than 1 s")
        with torch.no_grad():
            e = model.get_audio_features(**proc(audios=[wav], sampling_rate=48000, return_tensors="pt").to(dev))
        E.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy()[0]); ok.append(sid)
    except Exception as ex:
        bad.append((sid, str(ex)[:80]))
    if n % 100 == 0: print(kind, n, len(ids), flush=True)
np.savez(out, ids=np.array(ok), X=np.stack(E))
print(f"{kind}: embedded {len(ok)} of {len(ids)}; failed {len(bad)}", bad[:5])
