# Bet 1 pre-registration: full DEAM, then DEAM to PMEmo

Written 2026-12-04, before any Bet 1 number was computed. Commit hash of this file is the timestamp of record.
Bet 0 (200 DEAM tracks) is unchanged; Bet 1 adds numbers beside it.

## Question

Does the Bet 0 result (CLAP embeddings + logistic regression separates upbeat from mellow far better than CLAP zero-shot) hold on (a) all of DEAM instead of 200 hand-picked extremes, and (b) a different dataset, trained on DEAM and tested on PMEmo?

## Method, kept from Bet 0

- Model `laion/clap-htsat-unfused`, audio embeddings L2-normalised.
- Classifier: StandardScaler + LogisticRegression(C=0.1, max_iter=2000).
- Track-level stratified 5-fold, `random_state=0`. Every DEAM item is one clip of one song.
- Zero-shot: the Bet 0 primary prompt pair ("mellow, calm, relaxed background music" vs "upbeat, energetic, lively background music"), plus the same 3 other prompt pairs. The primary pair is fixed in advance; best and worst of 4 are reported but the gap is computed against the primary pair (picking the best prompt on the test labels flatters zero-shot).
- Shuffled-label control: 5 shuffles, same pipeline.
- Mid-range check: ridge regression on embeddings against mean arousal, 5-fold out-of-fold predictions, Spearman, on tracks with arousal in the middle band.

## Changes from Bet 0 (all stated here, none after the fact)

- Labels. Bet 0 took the 100 lowest and 100 highest of 1,802 DEAM tracks. Bet 1 uses relative cut points inside each dataset:
  - **E20**: lowest 20% of mean arousal = mellow, highest 20% = upbeat, middle 60% dropped. About 360 + 360 on DEAM, about 150 + 150 on PMEmo. The 200 Bet 0 tracks are inside this set.
  - **MED**: every track, split at the dataset median. This is the hard version: no gap between classes.
- Mid-range band. DEAM: arousal 3.5 to 6.5 on the 1 to 9 scale, as in Bet 0, now on all tracks that fall in it. PMEmo: the same fraction of its scale, arousal 0.375 to 0.625 on 0 to 1 (3.5 to 6.5 mapped linearly from 1 to 9).
- Audio window. DEAM: 10 s from 15 s in, as in Bet 0. PMEmo clips are chorus excerpts of 11 to 88 s (median 36 s), so the window is the 10 s centred in the clip (a 15 s offset would run off the end of some). Correction 2026-12-04, before any run: the first draft said 25 to 35 s, which was wrong; measured from PMEmo `metadata.csv`.
- Intervals. 95% bootstrap over tracks (2,000 resamples) of the out-of-fold predictions. Gaps are paired bootstrap on the same resamples.
- Sensitivity run (reported, not a pass line): DEAM E20 with artist-grouped 5-fold (GroupKFold by artist from DEAM metadata), because track-level splits can leak an artist across folds. Tracks with no artist in the metadata get their own group.

## Amendment 2026-12-04 (before any Bet 1 number exists), after a falsification pass on Bet 0

Three weaknesses in Bet 0 were raised: its "3 runs" shared one fold seed; its bootstrap never refit the model; its 200 tracks were selected extremes with artist overlap across folds unchecked; and the narrow mid band (arousal 4.7 to 5.1, Spearman 0.115) was replaced by a wider one. Bet 1 therefore adds:

- **Seeds.** Every 5-fold accuracy is also run with fold seeds 0 to 4; the mean and each seed are reported. The seed 0 run stays the Bet 0 comparison.
- **Refit bootstrap.** 200 resamples that bootstrap the training rows inside each fold and refit, test folds untouched, alongside the original test-resample bootstrap. P1 uses the lower of the two lower bounds and the seed mean for its fail line.
- **Artist-grouped folds** across the same 5 seeds (groups assigned to folds at random per seed), with the count of artists appearing in more than one E20 track. Reported, not a pass line.
- **Narrow band as-is.** DEAM arousal 4.7 to 5.1 reported next to the 3.5 to 6.5 band, no filtering.

Pass lines are unchanged.

## Out-of-dataset test

Train on all of DEAM E20, test on all of PMEmo E20 (labels cut inside PMEmo by its own arousal quantiles; no scale mapping between datasets, which is itself a limit). Also report, for the drop: PMEmo within-dataset 5-fold on E20, and the zero-shot score on PMEmo E20. The "out-of-dataset drop" is DEAM E20 5-fold accuracy minus DEAM-to-PMEmo accuracy, in points.

## Pass lines (fixed now)

| # | Test | Pass | Fail |
|---|---|---|---|
| P1 | DEAM E20, 5-fold LR accuracy | lower 95% bound >= 90% | point estimate < 85% |
| P2 | DEAM E20, LR minus primary zero-shot | lower bound of gap >= 10 points | gap interval includes 0 |
| P3 | DEAM E20 shuffled labels | all 5 runs within 45% to 55% | any run outside 40% to 60% |
| P4 | DEAM to PMEmo E20 accuracy | point >= 85% and lower bound >= 80% | point < 70%, or LR not above zero-shot |
| P5 | DEAM MED (all tracks) LR accuracy | reported only; no pass line (no prior). Lower bound > primary zero-shot MED upper bound counts as "still beats zero-shot" | none |
| P6 | DEAM mid-band Spearman, full set | >= 0.50 | < 0.30 |
| P7 | DEAM to PMEmo mid-band Spearman (ridge trained on DEAM arousal, scored on PMEmo mid-band) | reported only | none |

Between a pass line and a fail line the label is "partial", and the README says so in those words.

## What would make me stop and not claim

- Any dataset whose licence forbids research use, or whose audio does not load for most tracks: dropped, recorded in the README.
- A shuffled-label control above 60%: the pipeline leaks, nothing from that run is reported as a result until found.
- PMEmo labels turning out to be a different quantity from arousal: reported as a null on the transfer, not patched.

## Not claimed whatever the numbers are

- Nothing here is ad audio. DEAM and PMEmo are music, not music under voice-over.
- Energy only, not mood fit.
