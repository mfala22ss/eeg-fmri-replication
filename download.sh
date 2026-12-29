#!/bin/bash
# Fetch the NeuroBOLT simultaneous EEG-fMRI rest dataset (about 1.4 GB) from Hugging Face.
# Source: https://huggingface.co/datasets/NeurdyLab/NeuroBOLT  (licence Apache-2.0)
# Resumable: finished files are skipped, partial files are continued.
# Data goes outside ~/Desktop because Brain-md is inside iCloud Drive.
#
# Run:  bash download.sh
# Status: UNTESTED (written 2026-10-01).

set -euo pipefail

BASE="https://huggingface.co/datasets/NeurdyLab/NeuroBOLT/resolve/main"
DEST="/path/to/datasets/neurobolt"
SCANS="sub01-scan01 sub02-scan01 sub03-scan02 sub04-scan01 sub05-scan01 sub06-scan01
sub07-scan01 sub07-scan02 sub08-scan01 sub08-scan02 sub09-scan01 sub09-scan02 sub10-scan02
sub11-scan01 sub12-scan01 sub12-scan02 sub13-scan01 sub13-scan02 sub14-scan01 sub14-scan02
sub15-scan01 sub16-scan01 sub17-scan02 sub18-scan01 sub19-scan02 sub20-scan01 sub20-scan02
sub21-scan01 sub22-scan01"

mkdir -p "$DEST/EEG_set" "$DEST/fMRI_difumo64"

fetch() {
    # $1 = path inside the dataset
    if [ -f "$DEST/$1.done" ]; then return; fi
    curl --fail --location --silent --show-error --continue-at - \
         --output "$DEST/$1" "$BASE/$1"
    touch "$DEST/$1.done"
}

count=0
for scan in $SCANS; do
    fetch "EEG_set/${scan}_eeg.set"
    fetch "EEG_set/${scan}_eeg.fdt"
    fetch "fMRI_difumo64/${scan}_difumo64_roi.pkl"
    count=$((count + 1))
    echo "$(date '+%H:%M:%S')  $scan done ($count of 29)"
done
du -sh "$DEST"
