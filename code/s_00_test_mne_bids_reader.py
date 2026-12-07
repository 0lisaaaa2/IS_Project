"""Reproduce issues with mne-bids PR #1512 on HBN BIDS eye-tracking data."""

import json
import shutil
import tempfile
from pathlib import Path

from mne.io.constants import FIFF
from mne_bids import BIDSPath, read_raw_bids
import mne_bids.physio.eyetracking as bids_et

ROOT = Path(__file__).resolve().parent.parent / "data/hbn_local/HBN_AUGMENTED/EEG/R11"
KW = dict(subject="NDARHT518WEM", task="symbolSearch", datatype="eeg",
          recording="eye1", suffix="physio", extension=".tsv.gz")

# --- Teil A: Daten unverändert einlesen ---------------------------------------
print("=== Teil A: unverändert ===")
try:
    read_raw_bids(BIDSPath(root=ROOT, **KW), verbose="error")
except KeyError as err:
    print(f"KeyError: {err}")          # erwartet: 'mm'

# --- Teil B: Kopie mit Workaround -------------------------------------------
print("\n=== Teil B: mit Workaround (Kopie) ===")
bids_et.UNITS_BIDS_TO_FIFF_MAP.setdefault("mm", FIFF.FIFF_UNIT_M)
bids_et.UNITS_BIDS_TO_FIFF_MAP.setdefault("us", FIFF.FIFF_UNIT_S)
bids_et.UNITS_BIDS_TO_FIFF_MAP.setdefault("n/a", FIFF.FIFF_UNIT_NONE)

tmp = Path(tempfile.mkdtemp())
eeg_dir = ROOT / "sub-NDARHT518WEM" / "eeg"
dst_dir = tmp / "sub-NDARHT518WEM" / "eeg"
dst_dir.mkdir(parents=True)
shutil.copy(ROOT / "dataset_description.json", tmp)
for f in eeg_dir.glob("*task-symbolSearch*"):
    if f.suffix != ".set":                      # EEG wird nicht gebraucht
        shutil.copy(f, dst_dir)

no_units = set()
for js in dst_dir.glob("*_physio.json"):        # fehlende Units als "n/a" ergänzen
    side = json.loads(js.read_text())
    for col in side["Columns"]:
        entry = side.setdefault(col, {})
        if "Units" not in entry:
            entry["Units"] = "n/a"
            no_units.add(col)
    js.write_text(json.dumps(side, indent=1))
print("Spalten ohne Units:", sorted(no_units))

raw = read_raw_bids(BIDSPath(root=tmp, **KW), verbose="error")
print(raw)
print("Kanäle:", raw.ch_names[:4], "…", len(raw.ch_names))

ann = raw.annotations
print("Annotationen:", sorted(set(ann.description)))
idx = [i for i, d in enumerate(ann.description) if d == "message"][:3]
print("Messages (Punkt 3):", [(round(ann.onset[i], 3), ann.extras[i]) for i in idx])
print("Erste Onset (Punkt 4):", ann.onset.min())

side = json.loads(next(dst_dir.glob("*eye1_physio.json")).read_text())
print("StartTime im JSON:", side["StartTime"])

for d in ["symbolSearch_start", "newPage", "trialResponse"]:
    onsets = [round(o, 2) for o, dd in zip(ann.onset, ann.description) if dd == d]
    print(d, onsets[:3], "… letzte:", onsets[-1:])

shutil.rmtree(tmp)