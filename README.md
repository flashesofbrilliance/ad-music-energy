# Upbeat or mellow? A small test on music energy

Can an off-the-shelf audio model tell upbeat music from mellow music? Asked directly, it gets 72.5% right, and the answer moves with the wording of the prompt. A simple classifier trained on the same model's embeddings gets about 98% on the clearest calm vs energetic tracks.

This is a one-day test on public data. It's a first step toward labeling background music in video ads, not a finished tool.

## Results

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

- **Not yet repeated.** All results use one random seed, and the interval resamples one model's predictions without retraining. A multi-seed, retrained run is next.

- **General music, not ads.** DEAM is mostly Free Music Archive tracks. Ad beds are mixed under voice-over and often edited; accuracy there is untested.
- **Extremes are easy.** The ~98% is on clearly calm vs clearly energetic tracks. The mid-range result (0.60) is the more honest picture of hard cases.
- **One window per track.** Songs that change energy partway through are judged on 10 seconds.
- **Energy only.** Mood (positive or negative) and whether the music fits the ad are separate questions this doesn't answer.

## Next

1. Test on music separated from real ad audio (voice-over removed).
2. Add valence (positive vs negative mood) as a second axis.
3. Check whether music labels predict ad results, using tests where the same ad ran with two different soundtracks.

## Run it

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt
# download and unzip DEAM_audio.zip and DEAM_Annotations.zip into ./data
venv/bin/python run.py data
venv/bin/python guardrails.py data
venv/bin/python guardrails_mid.py data
```

Runs in a few minutes on a laptop (Apple Silicon uses the GPU through MPS).

## License

Code: MIT. DEAM data and the CLAP model keep their own licenses.
