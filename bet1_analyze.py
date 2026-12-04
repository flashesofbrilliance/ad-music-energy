"""Bet 1 analysis on cached CLAP embeddings, following PREREGISTRATION_bet1.md.
usage: bet1_analyze.py <deam_dir> <deam_emb.npz> <pmemo_dir> <pmemo_emb.npz> <deam_metadata_dir> <out.json>"""
import glob, json, sys
import numpy as np, pandas as pd, torch
from transformers import ClapModel, ClapProcessor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold, KFold, GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

deam_dir, deam_npz, pm_dir, pm_npz, meta_dir, out_path = sys.argv[1:7]
B = 2000
rng = np.random.default_rng(0)
clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
cv = lambda: StratifiedKFold(5, shuffle=True, random_state=0)

# ---------- data
A = f"{deam_dir}/annotations/annotations averaged per song/song_level"
ann = pd.concat([pd.read_csv(f"{A}/static_annotations_averaged_songs_1_2000.csv", skipinitialspace=True),
                 pd.read_csv(f"{A}/static_annotations_averaged_songs_2000_2058.csv", skipinitialspace=True)]).drop_duplicates("song_id")
z = np.load(deam_npz); de = pd.DataFrame({"song_id": z["ids"]}); XD_all = z["X"]
de = de.merge(ann[["song_id", "arousal_mean"]], on="song_id", how="left"); keep = de.arousal_mean.notna().values
de, XD = de[keep].reset_index(drop=True), XD_all[keep]
meta = []
for f in glob.glob(f"{meta_dir}/**/*.csv", recursive=True):
    m = pd.read_csv(f, encoding="latin-1", usecols=lambda c: c.lower() in ("id", "song_id", "artist"))
    m.columns = ["id" if c.lower() == "song_id" else c.lower() for c in m.columns]; meta.append(m[["id", "artist"]])
meta = pd.concat(meta).drop_duplicates("id").rename(columns={"id": "song_id"})
de = de.merge(meta, on="song_id", how="left"); art = de.artist.fillna("").str.strip().str.lower()
de["group"] = np.where(art == "", "id" + de.song_id.astype(str), art)
z = np.load(pm_npz); pe = pd.DataFrame({"musicId": z["ids"]}); XP_all = z["X"]
pa = pd.read_csv(f"{pm_dir}/annotations/static_annotations.csv").rename(columns={"Arousal(mean)": "arousal"})
pe = pe.merge(pa[["musicId", "arousal"]], on="musicId", how="left"); keep = pe.arousal.notna().values
pe, XP = pe[keep].reset_index(drop=True), XP_all[keep]
print("DEAM tracks", len(de), "artists known", int((art != "").sum()), "| PMEmo tracks", len(pe))

# ---------- labels
def e20(a):
    o = np.argsort(a, kind="stable"); k = int(round(0.2 * len(a)))
    idx = np.concatenate([o[:k], o[-k:]]); y = np.r_[np.zeros(k, int), np.ones(k, int)]
    return idx, y, [float(a[o[k - 1]]), float(a[o[-k]])]
def med(a):
    o = np.argsort(a, kind="stable"); y = np.zeros(len(a), int); y[o[len(a) // 2:]] = 1
    return np.arange(len(a)), y, [float(np.median(a))]
dE, dy, dcut = e20(de.arousal_mean.values); pE, py, pcut = e20(pe.arousal.values)
dM, dym, dmc = med(de.arousal_mean.values); pM, pym, pmc = med(pe.arousal.values)

# ---------- zero-shot text embeddings
dev = "mps" if torch.backends.mps.is_available() else "cpu"
name = "laion/clap-htsat-unfused"
model, proc = ClapModel.from_pretrained(name).to(dev).eval(), ClapProcessor.from_pretrained(name)
paras = [("mellow, calm, relaxed background music", "upbeat, energetic, lively background music"),
         ("slow quiet music", "fast loud music"), ("low energy song", "high energy song"),
         ("soft gentle ambient track", "driving exciting dance track")]
TT = {}
for lo, hi in paras:
    with torch.no_grad():
        TT[f"{lo} | {hi}"] = torch.nn.functional.normalize(model.get_text_features(**proc(text=[lo, hi], return_tensors="pt", padding=True).to(dev)), dim=-1).cpu().numpy()
PRIMARY = list(TT)[0]

# ---------- helpers
def ci(correct):
    n = len(correct); bs = np.array([correct[rng.integers(0, n, n)].mean() for _ in range(B)])
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
def gap_ci(c1, c0):
    n = len(c1); d = np.array([(lambda i: c1[i].mean() - c0[i].mean())(rng.integers(0, n, n)) for _ in range(B)])
    return [round(float(np.percentile(d, 2.5)) * 100, 2), round(float(np.percentile(d, 97.5)) * 100, 2)]
def acc(c): return round(float(c.mean()), 4)
def zs(X, y):
    per = {k: (X @ T.T).argmax(1) == y for k, T in TT.items()}
    return per
SEEDS = range(5)
def refit_boot(X, y, reps=200):
    """Bootstrap the TRAINING rows inside each fold and refit; test folds stay untouched. Captures fit variance."""
    accs = []
    for _ in range(reps):
        ok = np.zeros(len(y), bool)
        for tr, te in cv().split(X, y):
            b = rng.choice(tr, len(tr), replace=True); ok[te] = clf().fit(X[b], y[b]).predict(X[te]) == y[te]
        accs.append(ok.mean())
    return [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)]
def block(X, y, groups=None):
    seed_accs = [acc(cross_val_predict(clf(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=s)) == y) for s in SEEDS]
    pred = cross_val_predict(clf(), X, y, cv=cv()); c = pred == y
    per = zs(X, y); p = per[PRIMARY]
    shuf = [acc(cross_val_predict(clf(), X, rng.permutation(y), cv=cv()) == y) for _ in range(5)]
    r = dict(n=int(len(y)), lr_acc=acc(c), lr_ci=ci(c), lr_acc_by_seed=seed_accs, lr_acc_seed_mean=round(float(np.mean(seed_accs)), 4), lr_ci_refit=refit_boot(X, y), zs_primary_acc=acc(p), zs_primary_ci=ci(p),
             zs_best_of_4=max(acc(v) for v in per.values()), zs_worst_of_4=min(acc(v) for v in per.values()),
             zs_by_prompt={k: acc(v) for k, v in per.items()},
             gap_pts=round((c.mean() - p.mean()) * 100, 2), gap_ci_pts=gap_ci(c, p), shuffled_label_acc=shuf)
    return r, c
def mid(X, a, lo, hi, tag):
    s = (a >= lo) & (a <= hi); Xs, as_ = X[s], a[s]
    p = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=10.0)), Xs, as_, cv=KFold(5, shuffle=True, random_state=0))
    n = len(as_); rhos = [spearmanr(p[i], as_[i]).correlation for i in [rng.integers(0, n, n) for _ in range(B)]]
    return dict(band=[lo, hi], n=int(n), spearman=round(float(spearmanr(p, as_).correlation), 4),
                spearman_ci=[round(float(np.percentile(rhos, 2.5)), 4), round(float(np.percentile(rhos, 97.5)), 4)])

R = dict(date="2026-12-04", model=name, bootstrap_resamples=B, primary_prompt=PRIMARY,
         dataset_sizes=dict(deam=len(de), pmemo=len(pe)),
         cutpoints=dict(deam_e20_arousal_1to9=dcut, pmemo_e20_arousal_0to1=pcut, deam_median=dmc, pmemo_median=pmc))
# DEAM E20
R["deam_e20"], cD = block(XD[dE], dy)
# artist-grouped sensitivity
g = de.group.values[dE]; ug = sorted(set(g)); gs = []
for sd in SEEDS:
    fold_of = dict(zip(ug, np.random.default_rng(sd).permutation(len(ug)) % 5)); f = np.array([fold_of[x] for x in g]); pg = np.zeros(len(dy), int)
    for k in range(5):
        tr, te = f != k, f == k; pg[te] = clf().fit(XD[dE][tr], dy[tr]).predict(XD[dE][te])
    gs.append(pg == dy)
R["deam_e20_artist_grouped"] = dict(lr_acc_by_seed=[acc(c) for c in gs], lr_acc_seed_mean=round(float(np.mean([c.mean() for c in gs])), 4),
    lr_ci=ci(gs[0]), n_groups=len(ug), artists_in_more_than_one_track=int(sum(1 for x in ug if (g == x).sum() > 1 and not x.startswith("id"))))
# DEAM MED
R["deam_med"], _ = block(XD[dM], dym)
# DEAM mid band
R["deam_mid_band"] = mid(XD, de.arousal_mean.values, 3.5, 6.5, "deam")
R["deam_narrow_band_4p7_5p1_as_is"] = mid(XD, de.arousal_mean.values, 4.7, 5.1, "deam")
# PMEmo within
R["pmemo_e20_within"], cP = block(XP[pE], py)
R["pmemo_med_within"], _ = block(XP[pM], pym)
# transfer DEAM E20 -> PMEmo E20 and PMEmo MED
m = clf().fit(XD[dE], dy)
for tag, idx, y in (("e20", pE, py), ("med", pM, pym)):
    c = m.predict(XP[idx]) == y; p = zs(XP[idx], y)[PRIMARY]
    R[f"deam_to_pmemo_{tag}"] = dict(n=int(len(y)), lr_acc=acc(c), lr_ci=ci(c), zs_primary_acc=acc(p), zs_primary_ci=ci(p),
        zs_best_of_4=max(acc(v) for v in zs(XP[idx], y).values()), gap_pts=round((c.mean() - p.mean()) * 100, 2), gap_ci_pts=gap_ci(c, p))
R["drop_pts_deam_e20_5fold_minus_transfer"] = round((R["deam_e20"]["lr_acc"] - R["deam_to_pmemo_e20"]["lr_acc"]) * 100, 2)
# transfer mid band: ridge on all DEAM arousal, score PMEmo band (0.375..0.625 = 3.5..6.5 mapped from 1..9)
s = (pe.arousal.values >= 0.375) & (pe.arousal.values <= 0.625)
rp = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(XD, de.arousal_mean.values).predict(XP[s]); a = pe.arousal.values[s]
rhos = [spearmanr(rp[i], a[i]).correlation for i in [rng.integers(0, len(a), len(a)) for _ in range(B)]]
R["deam_to_pmemo_mid_band"] = dict(band=[0.375, 0.625], n=int(s.sum()), spearman=round(float(spearmanr(rp, a).correlation), 4),
    spearman_ci=[round(float(np.percentile(rhos, 2.5)), 4), round(float(np.percentile(rhos, 97.5)), 4)])

# ---------- pre-registered verdicts
d, t, dm = R["deam_e20"], R["deam_to_pmemo_e20"], R["deam_mid_band"]
def v(p, f): return "pass" if p else ("fail" if f else "partial")
R["verdicts"] = dict(
    P1=v(min(d["lr_ci"][0], d["lr_ci_refit"][0]) >= .90, d["lr_acc_seed_mean"] < .85),
    P2=v(d["gap_ci_pts"][0] >= 10, d["gap_ci_pts"][0] <= 0),
    P3=v(all(.45 <= s <= .55 for s in d["shuffled_label_acc"]), any(s < .40 or s > .60 for s in d["shuffled_label_acc"])),
    P4=v(t["lr_acc"] >= .85 and t["lr_ci"][0] >= .80, t["lr_acc"] < .70 or t["lr_acc"] <= t["zs_primary_acc"]),
    P5_beats_zero_shot=bool(R["deam_med"]["lr_ci"][0] > R["deam_med"]["zs_primary_ci"][1]),
    P6=v(dm["spearman"] >= .50, dm["spearman"] < .30), P7="reported only")
print(json.dumps(R, indent=1)); json.dump(R, open(out_path, "w"), indent=1)
