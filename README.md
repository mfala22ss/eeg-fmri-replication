# EEG fingerprint of fMRI at rest: a replication on NeuroBOLT

Can EEG at one scalp electrode (Pz) predict the fMRI signal, moment by moment, in people resting with their eyes closed?

**[Open the live presentations](https://mfala22ss.github.io/EEG-To-FMRI/)** that explain this work slide by slide, in the browser.

> **Please cite this work.** If you use the code, figures, results or text, or if an idea here inspired your own work, cite:
>
> Alenezi, M. (2026). *EEG fingerprint of fMRI at rest: a replication on NeuroBOLT*. GitHub. https://github.com/mfala22ss/eeg-fmri-replication
>
> Forms for LaTeX (BibTeX, biblatex), APA, MLA, Chicago, Harvard, IEEE, Vancouver and RIS are ready to copy at the end of [LICENSE](LICENSE). What the licences require is set out under [Licence](#8-licence).

**Contents:** [1. Introduction](#1-introduction) | [2. Hypothesis](#2-hypothesis) | [3. Results in brief](#3-results-in-brief) | [4. The study in full](#4-the-study-in-full) | [5. Every file, explained](#5-every-file-explained) | [6. Replicate it](#6-replicate-it) | [7. Related repositories](#7-related-repositories) | [8. Licence](#8-licence) | [9. References](#9-references)

# 1. Introduction

**EEG** records the brain's electrical activity through electrodes on the scalp. It is fast, but it cannot say exactly where a signal comes from. **fMRI** records blood oxygen across the whole brain. It shows where, but slowly: one image about every two seconds.

Meir-Hasson and colleagues (2014) proposed an EEG "finger-print": a weighted sum of recent EEG rhythms at one electrode that follows the fMRI signal of a chosen region. This study repeats that method on NeuroBOLT: 22 people, 29 scans, both signals recorded together.

## Why this question

EEG is portable and common; fMRI is costly and needs a person lying still in a magnet. If one electrode could stand in for a region of the scan, the region could be followed outside the scanner. That is only useful if the prediction belongs to **that region**, and not to the whole brain rising and falling at once. So control regions are scored beside the target.

# 2. Hypothesis

> The strength of EEG rhythms at Pz over the last 12 seconds predicts the fMRI signal of the posterior cingulate, better than chance, in time and in people the model has not seen.

The main test was fixed before any result was seen: Pz to posterior cingulate, mean correlation on held-out time, against the fMRI shifted in time. If the finger-print is specific to its target, it should also score higher there than in the control regions.

# 3. Results in brief

**The prediction works, but it is not specific to one brain region.** The model beats chance on the posterior cingulate (r = 0.288 within a scan, 0.218 on a new person), and predicts the whole brain better than its target (0.442 and 0.359).

Scores are mean correlations (r) between predicted and measured fMRI on data the model did not see. Chance was measured by shifting the fMRI in time, 100 times.

| Target | Own model per scan | One model, tested on a new person |
|---|---:|---:|
| Posterior cingulate (main test) | 0.288 | 0.218 |
| Whole brain (control) | 0.442 | 0.359 |
| Visual cortex (control) | 0.404 | 0.340 |
| Auditory cortex (control) | 0.430 | 0.382 |

Every p value is 0.0099, the smallest that 100 shifts can give. Two simpler models did worse on the posterior cingulate: ten bands at one fixed delay (0.201) and the theta/alpha ratio (0.134).

# 4. The study in full

## 4.1 Method

1. Take EEG at Pz and measure its power in ten frequency bands, every half second.
2. Predict each fMRI image from the 12 seconds of EEG before it, using ridge regression with 240 weights.
3. Score on held-out time, then on held-out people.
4. Compare with control regions, simpler models and time-shifted data.

The main test was fixed before any result was seen.

## 4.2 One scan, up close

![One scan: measured and predicted fMRI, with EEG band power](figures/example_scan.png)

One scan. The top panel shows measured fMRI in the posterior cingulate (blue) and the prediction from EEG (red). The middle panel is the whole-brain signal. The bottom panel is the strength of ten EEG bands 4 to 8 seconds earlier. The match here is weak (r = 0.14).

## 4.3 What the result means

Every region scored above chance, and the three controls scored higher than the target. The EEG at Pz therefore follows something shared across the brain. Alertness is one candidate, and head movement or heartbeat is another. The [cleaning study](https://github.com/mfala22ss/EEG-To-FMRI/tree/eeg-fmri-cleaning-and-timing) tests the second.

## 4.4 Limits

- All 22 people share one scanner, cap and cleaning pipeline, so a shared artefact is not ruled out here.
- r = 0.218 is about 5% of the signal's variance.
- One electrode mixes many brain sources.

# 5. Every file, explained

| File | What it does and how |
|---|---|
| `download.sh` | Fetches the 29 NeuroBOLT scans from Hugging Face. Skips finished files, so it can be restarted |
| `efp_prepare.py` | Reads each EEG file, measures band power over time per channel, reads the fMRI regions, and works out when each image was taken from the scanner markers. Writes one `.npz` per scan |
| `efp_model.py` | Fits one ridge model per scan and scores it on held-out time, beside two simpler models, control regions and time-shifted data |
| `efp_transfer.py` | Fits one shared model with each person left out in turn, then on everyone, and **saves the frozen model** |
| `efp_function.py` | Turns the frozen weights into a function of frequency and delay. Used by later scripts |
| `efp_printout.py` | For one scan, prints every fMRI image beside the EEG that goes with it |
| `efp_apply_psiconnect.py` | Runs the frozen model on one PsiConnect recording, to look at, not to score |
| `export_psiconnect_one_mat.py` | Saves one PsiConnect person as a MATLAB file |
| `EfpKernel.lean`, `LeanWebDownload.lean` | The model written as mathematics in Lean 4. **First version, not compiled** |

<details>
<summary><b>Result tables</b></summary>

| File | One row is, or what it holds |
|---|---|
| `scans.csv` | one scan: sampling rate, length, scanner markers, and whether EEG and fMRI line up |
| `efp_scans.csv` | one scan: its own model's score for each target, beside its chance level |
| `efp_results.csv` | one test: mean r and p for the per-scan models |
| `efp_fingerprint.csv` | one band: average weight at each of 24 delays |
| `transfer_scans.csv` | one scan: score from the model that never saw that person |
| `transfer_results.csv` | one target: mean r and p for left-out people |
| `model/common_fingerprint.npz` | the frozen shared model: 240 weights for each of four targets |
| `model/bands.json` | the ten frequency bands, in Hz |
| `model/pipeline_cache.json` | recording facts and small example pieces, kept so slides can be drawn without the raw data |

</details>

**Top level**

| File | What it is |
|---|---|
| `figures/example_scan.png` | The picture in section 4.2 |
| `LICENSE`, `LICENSE-CC-BY-4.0.txt`, `CITATION.cff` | MIT licence for code, CC BY 4.0 for documents and figures, and the citation GitHub reads |

Some script headers still say UNTESTED. That line was written before the script was run; `results/` holds what came out.

# 6. Replicate it

Python 3.13 with numpy, scipy, pandas, matplotlib, nilearn, nibabel and h5py. Replace `/path/to/datasets` near the top of each script with your own data folder.

```bash
bash download.sh          # about 1.4 GB
python efp_prepare.py     # band power, region signals, image times
python efp_model.py       # one model per scan
python efp_transfer.py    # one shared model, each person left out
python efp_function.py    # print the shared model's weights
```

Compare your `results/efp_results.csv` and `results/transfer_results.csv` with the table in section 3.

`EfpKernel.lean` states the model as mathematics in Lean 4. It was never compiled, so treat it as a draft.

# 7. Related repositories

- [eeg-fmri-replication](https://github.com/mfala22ss/eeg-fmri-replication): fit the model on NeuroBOLT.
- [eeg-fmri-retest](https://github.com/mfala22ss/EEG-To-FMRI/tree/eeg-fmri-retest): test the frozen model on new people.
- [eeg-fmri-cleaning-and-timing](https://github.com/mfala22ss/EEG-To-FMRI/tree/eeg-fmri-cleaning-and-timing): what survives cleaning, and when the fMRI follows.
- [neurobolt-timing](https://github.com/mfala22ss/neurobolt-timing): the timing result in one script.
- [eeg-to-fmri](https://github.com/mfala22ss/EEG-To-FMRI): the whole project as one paper, with 110 slides explained. [Open the presentations](https://mfala22ss.github.io/EEG-To-FMRI/).

# 8. Licence

**What you must do.** The MIT licence for the code requires you to keep the copyright notice, "Copyright (c) 2026 Meshaal Alenezi", in every copy or substantial part. CC BY 4.0 for the documents, figures and slides requires you to credit Meshaal Alenezi, link to the licence and say what you changed.

**What you are asked to do.** Cite this repository in any paper, thesis, talk, post or software that uses it or builds on its ideas, methods or findings. Copyright does not cover ideas, so this part is a request based on normal academic practice, not a condition of the licence.


Free to use with credit to Meshaal Alenezi. Code is [MIT](LICENSE); documents and figures are [CC BY 4.0](LICENSE-CC-BY-4.0.txt). To cite: Meshaal Alenezi (2026). https://github.com/mfala22ss/eeg-fmri-replication. The datasets keep their own terms and are not included.

# 9. References

1. Meir-Hasson, Y., et al. (2014). An EEG Finger-Print of fMRI deep regional activation. NeuroImage 102, 128-141. https://doi.org/10.1016/j.neuroimage.2013.11.004
2. Meir-Hasson, Y., et al. (2016). One-class fMRI-inspired EEG model for self-regulation training. PLoS ONE 11, e0154968. https://doi.org/10.1371/journal.pone.0154968
3. Li, Y., et al. (2024). NeuroBOLT: resting-state EEG-to-fMRI synthesis with multi-dimensional feature mapping. https://arxiv.org/abs/2410.05341
