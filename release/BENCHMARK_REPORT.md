# Pitch benchmark

## The design

For each tracker, the headline score is the mean pitch F1 across $C$ corpora and eight
recording conditions:

$$
\mathrm{Score} = \frac{1}{8C}\sum_{c=1}^{C}\sum_{p=1}^{8} F_{c,p}(\theta),
\qquad F = \frac{2H}{P+V}.
$$

The counts include all eligible test frames in each corpus and condition:

- $H$: voiced predictions with a pitch error below 50 cents (half a semitone).
- $P$: frames predicted as voiced.
- $V$: voiced reference frames.

The pitch score excludes voiced reference frames whose pitch cannot be verified or falls
outside the corpus search range. Pitch precision $H/P$ is the fraction of voiced predictions
with the correct pitch. Pitch recall $H/V$ is the fraction of voiced reference frames detected
with the correct pitch. Pitch F1 is their harmonic mean and is zero when $P+V=0$.

Each corpus and condition has equal weight, so larger datasets do not contribute more to
the headline score.

Each tracker uses one confidence threshold $\theta$ for all test corpora and conditions.
The benchmark chooses this threshold on separate calibration clips. All trackers receive
identical rendered audio. Trackers without continuous confidence retain their own voicing
decision.

The paired bootstrap resamples calibration and test clips within each corpus and repeats
threshold selection. Each draw uses the same clips for all trackers and conditions. Its
intervals apply to the fixed corpora and speakers. Independent resampling approximates the
systematic window selection in [select.py](prepare/corpora/select.py).

The adapters align predictions to a shared 16 ms frame grid and extend the first and last
predictions to the clip edges. A failed clip counts as missed voiced frames. If an entire
run for one corpus and condition fails, the tracker is unranked.

The full factorial design measures the performance loss caused by three recording factors,
both separately and together:

| Factor | Effect on the audio |
|---|---|
| Scene | Added background sound, including noise, competing speech and music |
| Room | Reverberation from room impulse responses |
| Microphone | Filtering that changes the frequency response |

Each factor can be on or off, giving $2^3=8$ versions of every clip. Comparing these versions
shows how much each factor affects the score and whether its effect changes when another
factor is present. For example, microphone filtering may cause a larger loss in background
sound than in quiet audio. This is an interaction. These comparisons help users choose a
tracker for their recording conditions. Clean audio provides an additional reference.

V1 combines six metrics into one score and chooses thresholds on the same clips it scores.
V2 uses pitch F1 and chooses thresholds on separate calibration clips.

## Datasets

### Evaluation corpora

The speech corpora with electroglottography (EGG) use reference labels computed from their
laryngograph recordings by three estimators. At least two must detect voicing, and at least
two pitch estimates must agree for the reference pitch to be accepted. An energy gate on
the microphone signal can exclude quiet onsets and tails. The consensus code is in
[build_consensus_labels.py](prepare/scripts/build_consensus_labels.py).

- [KEELE](https://zenodo.org/records/3921794) - 10 speakers reading the North Wind passage with a laryngograph
- [FDA](https://www.cstr.ed.ac.uk/research/projects/fda/) - Bagshaw/CSTR, 50 sentences x 2 speakers, studio 20 kHz with a laryngograph
- [APLAWD](https://www.commsp.ee.ic.ac.uk/~sap/uploads/data/aplawdw.zip) - 151 utterances x 10 British-RP speakers, speech + laryngograph (Brookes's APLAWDW repackaging)
- [AVID](https://zenodo.org/records/10524873) - Aalto Vocal Intensity Database: 50 speakers, calibrated ~15 min recordings, speech + EGG
- [OSF Glottis](https://osf.io/5yn2f/) - Harvard sentences with EGG and intraoral pressure, sampled from 25–47 minute sessions
- [Saarbruecken Voice Database](https://zenodo.org/records/16874898) - German connected-speech phrases with EGG, healthy-control subset only
- SpeechSynth - synthetic Mandarin speech with a known pitch contour imposed by WORLD resynthesis. [speechsynth.py](prepare/corpora/speechsynth.py) generates it from the [LightSpeech checkpoint](https://github.com/lars76/fastspeech2-clean/releases/download/models/lightspeech_new.pt) of [fastspeech2-clean](https://github.com/lars76/fastspeech2-clean)
- [Vocadito](https://zenodo.org/records/5578807) - Solo vocal recordings ([Bittner et al., 2021](https://arxiv.org/abs/2110.05580))
- [URMP](https://huggingface.co/datasets/Eredis02/URMP) - Classical chamber pieces with manually corrected per-track f0 ([Li et al., IEEE TMM 2019](https://ieeexplore.ieee.org/document/8411155))
- [Bach10-mf0-synth](https://zenodo.org/records/1481156/files/Bach10-mf0-syth.tar.gz) - Resynthesized Bach10 with exact f0 ([Duan et al., IEEE TASLP 2010](https://ieeexplore.ieee.org/document/5445037))

Background scenes add one or two sources: synthetic colored noise,
[DEMAND](https://zenodo.org/records/1227121) ambience,
[AISHELL-3](https://www.openslr.org/93/) speech or
[MIR-1K](http://mirlab.org/dataset/public/MIR-1K.zip) accompaniment.
The target-to-background ratio is drawn from three ranges: −6 to 2 dB, 2 to 8 dB, and
8 to 20 dB. Room conditions use measured impulse responses from
[RIRS_NOISES](https://www.openslr.org/28/) and
[OpenAIR](https://webfiles.york.ac.uk/OPENAIR/IRs/).
Microphone conditions apply high-pass and low-pass filtering, with an upper cutoff
between 3.4 and 7.5 kHz. Each clip uses the same sampled sources and parameters across
the eight factor combinations. Only the enabled factors change. The rendering code is in
[stages.py](prepare/stages.py), with settings in [constants.py](prepare/constants.py).

Background gain is adjusted after room and microphone filtering to preserve the selected
target-to-background ratio. Diffuse noise and ambience are added after reverberation.
Point sources pass through the room response. Microphone filtering also delays different
frequencies by different amounts.

<!-- dataset-stats -->
### Sample size

| Corpus | Test clips | Calibration clips / groups | Mean clip length (s) |
|---|---:|---:|---:|
| APLAWD | 16 | 24 / 4 | 0.9 |
| AVID | 26 | 14 / 13 | 9.9 |
| Bach10Synth | 23 | 17 / 4 | 9.2 |
| FDA | 40 | 0 / 0 | 3.3 |
| KEELE | 20 | 13 / 4 | 9.7 |
| OSFGlottis | 25 | 15 / 5 | 10.0 |
| SVD | 26 | 14 / 14 | 1.9 |
| SpeechSynth | 26 | 14 / 14 | 1.9 |
| URMP | 25 | 15 / 11 | 9.9 |
| Vocadito | 24 | 16 / 8 | 9.7 |

Each source clip is counted once, before rendering the recording conditions. Calibration clips in `valid/` come from separate speakers or recording groups and are used only to select the confidence threshold. Corpora without calibration clips use the threshold selected on the other corpora.

### Pitch distribution

| Corpus | Voiced (%) | f0 p5 / p50 / p95 (Hz) | Search range (Hz) | Out of range (%) | f0 by band |
|---|---:|---:|---:|---:|---:|
| APLAWD | 63 | 106-162-293 | 65-400 | 0.2 | low 91%, mid 9% |
| AVID | 49 | 98-168-324 | 65-400 | 1.3 | bass 2%, low 85%, mid 13% |
| Bach10Synth | 93 | 111-296-519 | 65-1200 | 0.0 | low 39%, mid 61% |
| FDA | 42 | 91-203-297 | 65-400 | 0.0 | low 79%, mid 21% |
| KEELE | 58 | 80-181-319 | 65-400 | 1.1 | bass 5%, low 81%, mid 14% |
| OSFGlottis | 29 | 102-204-261 | 65-400 | 0.1 | low 93%, mid 6% |
| SVD | 74 | 87-177-273 | 65-400 | 0.5 | bass 2%, low 89%, mid 8% |
| SpeechSynth | 49 | 112-211-275 | 65-400 | 0.0 | low 90%, mid 10% |
| URMP | 80 | 110-332-887 | 33-1200 | 0.8 | low 28%, mid 60%, high 9%, vhigh 2% |
| Vocadito | 69 | 114-234-366 | 80-1000 | 0.3 | low 62%, mid 38% |

Pitch bands across voiced frames, with equal weight per corpus: bass 1.1%, low 73.8%, mid 23.9%, high 1.0%, vhigh 0.2%.

Statistics describe the test clips. p5, p50 and p95 are the 5th, 50th and 95th pitch percentiles. Out of range is the percentage of verified voiced reference frames outside the search range. These frames are excluded from pitch F1. Bands: bass <80 Hz, low 80–260, mid 260–650, high 650–1050, vhigh ≥1050 Hz. Bands under 1% are omitted.

Trackers use the search range to restrict pitch candidates where supported. Otherwise, predictions outside the range are clamped to its nearest boundary.

<!-- /dataset-stats -->

<!-- report -->
## Results

### Overall performance

| Tracker | Pitch F1@50c ↑ [95% CI] | Voicing F1 ↑ | Beats ↑ | Loses to ↓ | Undetermined |
|---|---:|---:|---:|---:|---:|
| HSPE | **0.826** [0.812, 0.838] | **0.868** | **11** | **0** | 0 |
| HSPE-Realtime | 0.810 [0.797, 0.822] | 0.857 | 10 | 1 | 0 |
| AstraF0 | 0.785 [0.768, 0.801] | 0.841 | 7 | 2 | 2 |
| SwiftF0 | 0.781 [0.768, 0.795] | 0.844 | 7 | 2 | 2 |
| RMVPE | 0.768 [0.752, 0.783] | 0.837 | 7 | 2 | 2 |
| FCPE | 0.728 [0.712, 0.742] | 0.812 | 6 | 5 | 0 |
| PESTO | 0.680 [0.663, 0.697] | 0.850 | 5 | 6 | 0 |
| SHS | 0.657 [0.640, 0.672] | 0.773 | 3 | 7 | 1 |
| Praat | 0.651 [0.634, 0.667] | 0.815 | 3 | 7 | 1 |
| Harvest | 0.600 [0.584, 0.614] | 0.782 | 2 | 9 | 0 |
| DIO | 0.560 [0.541, 0.577] | 0.710 | 1 | 10 | 0 |
| pYIN | 0.506 [0.482, 0.525] | 0.656 | 0 | 11 | 0 |

Voicing F1 measures voiced/unvoiced detection, regardless of pitch accuracy.

Brackets show 95% confidence intervals. Beats and loses to count statistically significant wins and losses after adjusting for all pairwise comparisons. Undetermined means the data do not resolve the difference.

### Performance by dataset

| Tracker | APLAWD ↑ | AVID ↑ | Bach10Synth ↑ | FDA ↑ | KEELE ↑ | OSFGlottis ↑ | SVD ↑ | SpeechSynth ↑ | URMP ↑ | Vocadito ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HSPE | **0.800** | 0.752 | **0.924** | **0.768** | 0.790 | **0.763** | **0.800** | **0.870** | **0.893** | **0.898** |
| HSPE-Realtime | 0.775 | 0.762 | 0.915 | 0.746 | **0.805** | 0.736 | 0.781 | 0.849 | 0.865 | 0.866 |
| AstraF0 | 0.777 | **0.792** | 0.835 | 0.760 | 0.801 | 0.736 | 0.777 | 0.855 | 0.646 | 0.867 |
| SwiftF0 | 0.732 | 0.739 | 0.905 | 0.707 | 0.769 | 0.703 | 0.761 | 0.809 | 0.838 | 0.847 |
| RMVPE | 0.727 | 0.759 | 0.841 | 0.719 | 0.772 | 0.714 | 0.755 | 0.842 | 0.689 | 0.862 |
| FCPE | 0.687 | 0.696 | 0.859 | 0.654 | 0.720 | 0.661 | 0.688 | 0.767 | 0.763 | 0.786 |
| PESTO | 0.612 | 0.649 | 0.832 | 0.586 | 0.640 | 0.619 | 0.664 | 0.694 | 0.747 | 0.759 |
| SHS | 0.594 | 0.615 | 0.815 | 0.574 | 0.627 | 0.608 | 0.600 | 0.688 | 0.745 | 0.706 |
| Praat | 0.598 | 0.628 | 0.753 | 0.608 | 0.664 | 0.599 | 0.620 | 0.688 | 0.652 | 0.696 |
| Harvest | 0.559 | 0.546 | 0.791 | 0.499 | 0.582 | 0.471 | 0.591 | 0.591 | 0.674 | 0.695 |
| DIO | 0.541 | 0.516 | 0.690 | 0.486 | 0.575 | 0.486 | 0.550 | 0.603 | 0.542 | 0.610 |
| pYIN | 0.308 | 0.405 | 0.779 | 0.385 | 0.405 | 0.511 | 0.419 | 0.527 | 0.671 | 0.653 |

Pitch F1 averaged over the 8 scored conditions within each corpus, using the same threshold as the overall score. Rows follow the overall ranking.

### Performance by recording condition

| Tracker | Clean ↑ | level ↑ | scene ↑ | room ↑ | mic ↑ | scene+room ↑ | scene+mic ↑ | room+mic ↑ | scene+room+mic ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HSPE | 0.945 | 0.949 | **0.785** | **0.869** | 0.950 | **0.704** | **0.783** | **0.870** | **0.698** |
| HSPE-Realtime | 0.947 | 0.951 | 0.764 | 0.857 | 0.951 | 0.676 | 0.760 | 0.856 | 0.666 |
| AstraF0 | 0.944 | 0.944 | 0.772 | 0.791 | 0.940 | 0.651 | 0.754 | 0.796 | 0.629 |
| SwiftF0 | **0.949** | **0.956** | 0.754 | 0.784 | **0.956** | 0.636 | 0.751 | 0.783 | 0.628 |
| RMVPE | 0.943 | 0.945 | 0.749 | 0.786 | 0.944 | 0.604 | 0.740 | 0.785 | 0.591 |
| FCPE | 0.935 | 0.943 | 0.716 | 0.744 | 0.933 | 0.566 | 0.671 | 0.739 | 0.513 |
| PESTO | 0.868 | 0.899 | 0.663 | 0.674 | 0.899 | 0.496 | 0.654 | 0.673 | 0.485 |
| SHS | 0.894 | 0.895 | 0.606 | 0.675 | 0.896 | 0.468 | 0.592 | 0.672 | 0.454 |
| Praat | 0.925 | 0.925 | 0.557 | 0.706 | 0.923 | 0.433 | 0.541 | 0.704 | 0.416 |
| Harvest | 0.826 | 0.827 | 0.558 | 0.611 | 0.824 | 0.418 | 0.544 | 0.612 | 0.404 |
| DIO | 0.880 | 0.880 | 0.436 | 0.637 | 0.880 | 0.303 | 0.421 | 0.634 | 0.288 |
| pYIN | 0.678 | 0.678 | 0.407 | 0.605 | 0.679 | 0.348 | 0.394 | 0.604 | 0.336 |

Pitch F1 averaged equally over the corpora. Clean (`identity`) is the unmodified audio and is excluded from the overall score. `level` applies only level normalization. All scored conditions use the same normalization.

### Factor effects and interactions

| Tracker | scene | room | mic | scene x room | scene x mic | room x mic | scene x room x mic |
|---|---:|---:|---:|---:|---:|---:|---:|
| HSPE | -0.167 | -0.081 | -0.001 | -0.003 | -0.004 | -0.002 | -0.003 |
| HSPE-Realtime | -0.187 | -0.093 | -0.004 | 0.003 | -0.007 | -0.003 | -0.006 |
| AstraF0 | -0.166 | -0.136 | -0.010 | 0.025 | -0.021 | 0.003 | -0.013 |
| SwiftF0 | -0.178 | -0.147 | -0.003 | 0.052 | -0.005 | -0.003 | -0.006 |
| RMVPE | -0.194 | -0.153 | -0.006 | 0.012 | -0.010 | -0.003 | -0.003 |
| FCPE | -0.223 | -0.175 | -0.028 | 0.043 | -0.041 | -0.002 | -0.014 |
| PESTO | -0.211 | -0.196 | -0.005 | 0.058 | -0.010 | -0.001 | -0.001 |
| SHS | -0.255 | -0.180 | -0.007 | 0.084 | -0.013 | -0.002 | 0.004 |
| Praat | -0.328 | -0.172 | -0.009 | 0.095 | -0.015 | -0.001 | -0.001 |
| Harvest | -0.238 | -0.177 | -0.008 | 0.074 | -0.014 | 0.002 | -0.004 |
| DIO | -0.395 | -0.189 | -0.008 | 0.112 | -0.013 | -0.001 | 0.002 |
| pYIN | -0.270 | -0.066 | -0.006 | 0.016 | -0.012 | -0.000 | 0.002 |

The scene, room and mic columns show the change in pitch F1 when that factor is enabled, averaged over all settings of the other factors. Negative values mean a loss. For pair interactions, a negative value means the combined loss exceeds the sum of the separate losses. A positive value means the combined loss is smaller. Pair interactions are averaged over both settings of the third factor. The three-factor interaction shows how the scene × room interaction changes when mic is enabled.

### Pitch accuracy

| Tracker | <10c ↑ | <25c ↑ | <50c ↑ | <200c ↑ | Octave up ↓ | Octave down ↓ |
|---|---:|---:|---:|---:|---:|---:|
| HSPE | **75.5** | **88.8** | **93.8** | **97.5** | **0.20** | **0.11** |
| HSPE-Realtime | 71.5 | 87.2 | 92.8 | 96.7 | 0.25 | 0.23 |
| AstraF0 | 69.8 | 85.1 | 91.7 | 96.1 | 0.26 | 0.16 |
| SwiftF0 | 67.7 | 84.8 | 91.4 | 95.6 | 0.34 | 0.42 |
| RMVPE | 68.5 | 83.3 | 89.8 | 94.6 | 0.76 | 0.52 |
| FCPE | 66.0 | 82.1 | 89.3 | 94.8 | 0.73 | 1.02 |
| PESTO | 38.3 | 71.3 | 81.5 | 87.7 | 3.39 | 0.80 |
| SHS | 58.7 | 79.0 | 85.9 | 91.5 | 1.43 | 1.65 |
| Praat | 57.1 | 70.7 | 78.0 | 85.1 | 0.40 | 4.47 |
| Harvest | 56.2 | 71.8 | 81.0 | 90.6 | 0.64 | 0.68 |
| DIO | 53.5 | 70.2 | 79.5 | 88.6 | 1.67 | 1.07 |
| pYIN | 52.2 | 71.5 | 82.4 | 92.8 | 0.53 | 1.77 |

Percentages among frames where both the tracker and reference are voiced and the reference pitch is verified and within the search range. Counts are pooled across all scored conditions and corpora at each tracker's selected threshold. Octave up and down count errors 1100–1300 cents above and below the reference pitch, respectively.

## Properties

Frame alignment and runtime do not contribute to the overall score.

### Frame alignment (chirp probe, ms)

| Tracker | Worst measured alignment error (ms) ↓ |
|---|---:|
| Praat | **0.01** |
| DIO | 0.05 |
| Harvest | 0.21 |
| RMVPE | 0.30 |
| SHS | 0.41 |
| AstraF0 | 0.72 |
| pYIN | 0.80 |
| SwiftF0 | 0.92 |
| FCPE | 1.34 |
| PESTO | 2.34 |
| HSPE | 2.43 |
| HSPE-Realtime | 10.23 |

Largest absolute time offset measured across chirp bands. A larger offset (for example, above 2 ms) can indicate an algorithm error or a model that learned to place pitch estimates too early or too late from misaligned training labels.

### Speed

| Tracker | Speed (× real time, one core) ↑ |
|---|---:|
| SHS | **860.8** ± 26.6 |
| Praat | 452.0 ± 1.8 |
| AstraF0 | 320.0 ± 1.9 |
| HSPE-Realtime | 270.6 ± 2.2 |
| SwiftF0 | 151.7 ± 0.4 |
| DIO | 121.0 ± 4.9 |
| HSPE | 65.7 ± 0.5 |
| pYIN | 42.3 ± 1.1 |
| FCPE | 33.0 ± 0.3 |
| PESTO | 14.4 ± 0.0 |
| RMVPE | 11.8 ± 0.2 |
| Harvest | 9.4 ± 0.1 |

Audio duration divided by the median CPU time over five rounds: 20× means 20 seconds of audio processed per second of CPU time. Every tracker runs pinned to one CPU core, with the thread limits set to 1, after a warm-up, and the order of the trackers is shuffled in each round. The value after ± is the standard deviation over the rounds. A tracker without five successful rounds shows -. Speed is measured separately by [speed.py](speed.py), including for trackers with incomplete accuracy results. CPU: AMD Ryzen 5 5600 6-Core Processor.

<!-- /report -->
