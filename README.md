# Upbeat or mellow? A small test on music energy

Can an off-the-shelf audio model tell upbeat music from mellow music? A simple classifier trained on its embeddings can, on public music: **about 92%** on the clearest fifth of 1,802 tracks, against 65% for asking the same model directly. It holds up less well on a different dataset (**71%**, under the 85% line set in advance), which is why music from real ads is the next check.

This is a test on public data. It's a first step toward labeling background music in video ads, not a finished tool.

- **Bet 0** (below): the first small check, on the 100 calmest vs the 100 most energetic DEAM tracks.
- **Bet 1** ([jump](#bet-1-2026-12-04-all-of-deam-then-deam-to-pmemo)): all of DEAM, more seeds, refit intervals, artist-grouped folds, and a second dataset (PMEmo).

## Results at a glance: which number to quote

| Test | Trained classifier | Asking the model directly (zero-shot, one fixed prompt) | Quote it as |
|---|---|---|---|
| Clearest fifth of all 1,802 DEAM tracks (Bet 1, headline) | **92.4%** | 65.3% | The main result |
| All 1,802 DEAM tracks, split at the median | 79.4% | 59.5% | The harder, everyday case |
| Trained on DEAM, tested on a second dataset (PMEmo) | **71.2%** | 52.3% | Under the 85% line set in advance: a miss |
| 100 calmest vs 100 most energetic tracks (Bet 0) | about 98% | 72.5% (best of 4 prompts) | The easiest slice only; not the headline |

The 98% from Bet 0 is real but comes from the 200 most extreme tracks, one model and one seed. Bet 1 replaced it as the headline. Pass lines for Bet 1 were committed before any run ([PREREGISTRATION_bet1.md](PREREGISTRATION_bet1.md)).

## Bet 0: the first check (200 tracks)

> Bet 0 was the first, smallest check, kept here unchanged as a record. Its numbers are the easiest slice; use the table above for the headline.

| Method | Accuracy (200 tracks) |
|---|---|
| CLAP zero-shot, best of 4 prompts | 72.5% |
| CLAP zero-shot, worst of 4 prompts | 51.5% |
| CLAP embeddings + logistic regression, 5-fold | **about 98%** (one model, one seed; resampling interval 95 to 99.5%, not retrained) |
| Same classifier trained on shuffled labels (5 runs) | 49 to 59% (chance) |

- **Human ceiling:** on these same extreme tracks, individual raters agreed with the consensus label 92% of the time. The classifier predicts the consensus, which is why it can score above a single rater.
- **Mid-range tracks:** on 200 tracks with energy ratings between 3.5 and 6.5 (out of 9), a ridge regression on the same embeddings ranks tracks with Spearman 0.60.
- **A test I got wrong first:** my first mid-range test used tracks rated 4.7 to 5.1 and scored 0.11. That band is too narrow for anyone to rank reliably, so I reran it on a wider band. Both results are in `results/`.

## Method

- **Data:** [DEAM](https://cvml.unige.ch/databases/DEAM/) (MediaEval Database for Emotional Analysis in Music), 1,802 Creative Commons tracks with listener ratings of arousal (energy) and valence. Not included here; download it from the source.
- **Labels:** the 100 lowest-arousal tracks are "mellow", the 100 highest are "upbeat" (cutoffs 2.8 and 6.7 on a 1 to 9 scale).
- **Audio:** one 10-second window per track, from 15 seconds in, at 48 kHz.
- **Model:** [LAION-CLAP](https://huggingface.co/laion/clap-htsat-unfused) (`laion/clap-htsat-unfused`) for both zero-shot and embeddings.
- **Splits:** every DEAM item is a different song, so no song appears in both training and test data.

## Limits

- **Bet 0 was one seed, no refit.** Its interval resamples one model's predictions without retraining. Bet 1 repeats it with five seeds and refit intervals.

- **General music, not ads.** DEAM is mostly Free Music Archive tracks. Ad beds are mixed under voice-over and often edited; accuracy there is untested.
- **Extremes are easy.** The ~98% is on clearly calm vs clearly energetic tracks. The mid-range result (0.60) is the more honest picture of hard cases.
- **One window per track.** Songs that change energy partway through are judged on 10 seconds.
- **Energy only.** Mood (positive or negative) and whether the music fits the ad are separate questions this doesn't answer.

## Bet 1 (2026-12-04): all of DEAM, then DEAM to PMEmo

Bet 0 above is unchanged. Bet 1 asks whether it holds beyond 200 hand-picked extremes and on a second dataset. Pass lines were written and committed before any run: [PREREGISTRATION_bet1.md](PREREGISTRATION_bet1.md). Full numbers: [results/results_bet1.json](results/results_bet1.json). Same model, classifier and zero-shot prompt as Bet 0. Intervals are 95% bootstrap over tracks; "refit" intervals also resample the training rows and refit.

**Short version:** the classifier still beats zero-shot by a wide margin, but 97.5 to 98% was the easiest slice. On the top and bottom fifth of all DEAM it is 92.4%, on every DEAM track split at the median 79.4%, and trained on DEAM and tested on a different dataset (PMEmo) 71.2%.

| Test | n | Classifier | Zero-shot (primary prompt) | Gap, points | Pre-registered line |
|---|---|---|---|---|---|
| DEAM, lowest vs highest 20% by arousal, 5-fold | 720 | **92.4%** (interval 90.4 to 94.3; refit 90.8 to 93.2; mean of 5 fold seeds 92.6%) | 65.3% | 27.1 (23.3 to 30.8) | P1 pass (lower bound 90.4 clears 90 narrowly), P2 pass |
| Same, shuffled labels, 5 runs | 720 | 47 to 52% | | | P3 pass |
| Same, folds grouped by artist (629 groups; 39 artists span more than one track) | 720 | 92.4% mean over 5 seeds (91.5 to 93.3 per seed) | | | reported only |
| DEAM, all 1,802 tracks split at the median | 1,802 | 79.4% (77.5 to 81.4) | 59.5% | 19.9 (17.3 to 22.6) | reported only; beats zero-shot |
| DEAM mid-band, arousal 3.5 to 6.5 (Spearman) | 1,323 | 0.60 (0.57 to 0.64) | | | P6 pass |
| DEAM narrow band 4.7 to 5.1 (Spearman), reported as is | 228 | 0.05 (-0.08 to 0.18) | | | not a pass line |
| **Train DEAM, test PMEmo**, lowest vs highest 20% | 306 | **71.2%** (66.0 to 76.5) | 52.3% | 19.0 (14.7 to 23.2) | **P4 partial** (needed 85% point, 80% lower bound) |
| Train DEAM, test PMEmo, all tracks split at the median | 767 | 60.5% (57.1 to 63.9) | 51.0% | 9.5 (7.2 to 11.6) | reported only |
| Train DEAM, test PMEmo mid-band (Spearman) | 274 | 0.18 (0.06 to 0.29) | | | P7 reported only |
| PMEmo alone, lowest vs highest 20%, 5-fold | 306 | 96.7% (94.8 to 98.7) | 52.3% | 44.4 | reference for the drop |

**Out-of-dataset drop:** 21.1 points (DEAM 5-fold 92.4% to DEAM-to-PMEmo 71.2%). The same classifier trained inside PMEmo scores 96.7%, so the labels are learnable there; the loss comes from moving between datasets, not from PMEmo being unlabelable.

**What this says**
- The Bet 0 pattern holds: a trained classifier on CLAP embeddings beats zero-shot by 19 to 27 points on every within-dataset test, and the shuffled-label control sits at chance.
- The 97.5 to 98% should be quoted as "on the 100 calmest vs 100 most energetic of 1,802 tracks". On the wider fifth it is 92.4%, and all-tracks it is 79.4%.
- The result does not carry over to a second dataset at the level Bet 0 suggested. 71.2% is above chance and above zero-shot, which is at chance on PMEmo (52%), and well below the 85% line.
- Mid-range ranking holds on all of DEAM (0.60, matching Bet 0's 0.60 on 200 tracks). The narrow 4.7 to 5.1 band is still near zero, as in Bet 0; I report it rather than replace it.
- Artist grouping did not lower accuracy (92.4% vs 92.6%), so artist overlap within DEAM is not what produces the number.

**Not a clean transfer test:** PMEmo is chart songs (the metadata I looked at includes pop and hip-hop) cut to chorus excerpts, with vocals; DEAM is mostly Free Music Archive tracks. Labels in each dataset are cut by that dataset's own quantiles (no scale mapping), and the datasets were annotated separately. Part of the 21-point drop may be label-scale mismatch rather than audio difference; this run cannot separate them.

### Datasets checked (2026-12-04)

| Candidate | Licence | Audio | Used |
|---|---|---|---|
| DEAM, official source (cvml.unige.ch) | Creative Commons BY-NC (per the dataset manual); research use fine, commercial use not | 1,802 MP3 clips, downloaded, all 1,802 embedded | Yes (same source as Bet 0) |
| `Rehead/DEAM_continuous_annotations` (Hugging Face) | No licence tag; re-hosts DEAM, so DEAM's BY-NC terms apply | 100 parquet shards, 16 GB of full-length audio; reachable, not downloaded | No (official source is 1.3 GB and matches Bet 0) |
| `csdhbg/PMEmo2019` (Hugging Face) | No licence tag on the Hugging Face copy; the PMEmo authors describe it as available to the research community for benchmarking. The songs are commercial chart tracks. Use for research only; do not redistribute | 794 chorus MP3 clips in a 680 MB zip, downloaded, 794 of 794 embedded; 767 have annotations | Yes (transfer test) |
| `rkstgr/mtg-jamendo` | Apache-2.0 on the Hugging Face card; the underlying Jamendo tracks carry their own Creative Commons licences | 230 tar files, 258 GB; reachable, not downloaded | No (mood tags, no arousal rating; too large for this check) |
| `google/MusicCaps` | CC BY-SA 4.0 (captions) | Not included; the file lists YouTube IDs only | No |

PMEmo was fetched from a third-party Hugging Face re-upload. Its arousal scale is 0 to 1; DEAM's is 1 to 9.

### Reproduce Bet 1

```bash
# DEAM and PMEmo unzipped into ./deam and ./pmemo; DEAM metadata.zip into ./deam_meta
venv/bin/python bet1_embed.py deam deam out/deam_emb.npz
venv/bin/python bet1_embed.py pmemo pmemo/PMEmo2019 out/pmemo_emb.npz
venv/bin/python bet1_analyze.py deam out/deam_emb.npz pmemo/PMEmo2019 out/pmemo_emb.npz deam_meta results/results_bet1.json
```

## Next

1. Test on music separated from real ad audio (voice-over removed). Bet 1's 71% on a second dataset says this is where the result is earned or lost.
2. Separate label-scale mismatch from audio difference in the DEAM to PMEmo drop.
3. Add valence (positive vs negative mood) as a second axis.
4. Check whether music labels predict ad results, using tests where the same ad ran with two different soundtracks.

## Run it

Setup once, then Bet 0, then Bet 1.

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt
# download and unzip DEAM_audio.zip and DEAM_Annotations.zip into ./data
venv/bin/python run.py data
venv/bin/python guardrails.py data
venv/bin/python guardrails_mid.py data
```

Bet 0 runs in a few minutes on a laptop (Apple Silicon uses the GPU through MPS). For Bet 1, see [Reproduce Bet 1](#reproduce-bet-1); embedding all 1,802 DEAM tracks takes longer.

### Score your own tracks

There is no one-line command for this yet. The steps, using the code that is here:

1. **Embed** each track the same way the tests do: one 10-second window from 15 seconds in, mono, 48 kHz, through `laion/clap-htsat-unfused`, L2-normalised. `bet1_embed.py` shows the exact calls; it expects DEAM or PMEmo folder layouts, so copy its loop for your own folder.
2. **Train** a logistic regression on the DEAM embeddings (`out/deam_emb.npz` from Reproduce Bet 1) with the lowest vs highest 20% arousal labels, as `bet1_analyze.py` builds them.
3. **Predict** on your embeddings. Read the output as "closer to DEAM's calm or energetic extremes", not as a calibrated score.

Expect it to be weaker than the headline on audio unlike DEAM: on PMEmo it scored 71%. Music under voice-over is untested.

## License

Code: MIT. DEAM data and the CLAP model keep their own licenses.
