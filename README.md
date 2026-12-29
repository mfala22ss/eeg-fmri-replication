# EEG fingerprint of fMRI at rest: a replication on NeuroBOLT

Can EEG at one scalp electrode (Pz) predict the fMRI signal, moment by moment, in people resting with their eyes closed? This repeats the EEG Finger-Print method of Meir-Hasson et al. (2014) on NeuroBOLT: 22 people, 29 scans, EEG and fMRI recorded together.

**Result: the prediction works, but it is not specific to one brain region.** The model predicts the whole brain better than its intended target, the posterior cingulate.

## Results

Scores are mean correlations (r) between predicted and measured fMRI on data the model did not see. Chance was measured by shifting the fMRI in time, 100 times.

| Target | Own model per scan | One model, tested on a new person |
|---|---:|---:|
| Posterior cingulate (main test) | 0.288 | 0.218 |
| Whole brain (control) | 0.442 | 0.359 |
| Visual cortex (control) | 0.404 | 0.340 |
| Auditory cortex (control) | 0.430 | 0.382 |

Every p value is 0.0099, the smallest that 100 shifts can give. Two simpler models did worse on the posterior cingulate: ten bands at one fixed delay (0.201) and the theta/alpha ratio (0.134).

![One scan: measured and predicted fMRI, with EEG band power](figures/example_scan.png)

One scan. The top panel shows measured fMRI in the posterior cingulate (blue) and the prediction from EEG (red). The middle panel is the whole-brain signal. The bottom panel is the strength of ten EEG bands 4 to 8 seconds earlier. The match here is weak (r = 0.14).

## Method

1. Take EEG at Pz and measure its power in ten frequency bands, every half second.
2. Predict each fMRI image from the 12 seconds of EEG before it, using ridge regression with 240 weights.
3. Score on held-out time, then on held-out people.
4. Compare with control regions, simpler models and time-shifted data.

The main test was fixed before any result was seen.

## Run it

Python 3.13 with numpy, scipy, pandas, matplotlib, nilearn, nibabel and h5py. Replace `/path/to/datasets` near the top of each script with your own data folder.

```bash
bash download.sh          # about 1.4 GB
python efp_prepare.py     # band power, region signals, image times
python efp_model.py       # one model per scan
python efp_transfer.py    # one shared model, each person left out
python efp_function.py    # print the shared model's weights
```

`model/common_fingerprint.npz` is the frozen shared model. `EfpKernel.lean` states the estimator in Lean 4; its header says it was not compiled.

## Limits

- All 22 people share one scanner, cap and cleaning pipeline, so a shared artefact is not ruled out here.
- r = 0.218 is about 5% of the signal's variance.
- One electrode mixes many brain sources.

## Related repositories

- [eeg-fmri-replication](https://github.com/mfala22ss/eeg-fmri-replication): fit the model on NeuroBOLT.
- [eeg-fmri-retest](https://github.com/mfala22ss/eeg-fmri-retest): test the frozen model on new people.
- [eeg-fmri-cleaning-and-timing](https://github.com/mfala22ss/eeg-fmri-cleaning-and-timing): what survives cleaning, and when the fMRI follows.
- [neurobolt-timing](https://github.com/mfala22ss/neurobolt-timing): the timing result in one script.
- [eeg-to-fmri](https://github.com/mfala22ss/eeg-to-fmri): slides explaining all of it.

## Licence

Free to use with credit to Meshaal Alenezi. Code is [MIT](LICENSE); documents and figures are [CC BY 4.0](LICENSE-CC-BY-4.0.txt). To cite: Meshaal Alenezi (2026). https://github.com/mfala22ss/eeg-fmri-replication. The datasets keep their own terms and are not included.

## References

1. Meir-Hasson, Y., et al. (2014). An EEG Finger-Print of fMRI deep regional activation. NeuroImage 102, 128-141. https://doi.org/10.1016/j.neuroimage.2013.11.004
2. Meir-Hasson, Y., et al. (2016). One-class fMRI-inspired EEG model for self-regulation training. PLoS ONE 11, e0154968. https://doi.org/10.1371/journal.pone.0154968
3. Li, Y., et al. (2024). NeuroBOLT: resting-state EEG-to-fMRI synthesis with multi-dimensional feature mapping. https://arxiv.org/abs/2410.05341
