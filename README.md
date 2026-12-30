# NEO Grasp Decoding

Cross-participant grasp and relaxation **cue classification** for eight-channel intracranial EEG. The code separates calibration from daily evaluation. It supports personal, pooled and leave-one-participant-out models, few-shot adaptation, and optional frozen [Universal Brain](https://github.com/facebookresearch/universal-brain) features.

This is a code-only research release. Supply your own authorized recordings and optional checkpoints. The labels describe instructions. Actual movement onset and asynchronous intent require separate measurements.

## Run the CPU example

Use Python 3.12 with NumPy and SciPy. From the repository root:

```bash
python -m pip install -e .
python -m neo_grasp demo
```

The demo synthesizes signals in memory, fits two spectral ridge heads and reports fixed-window and continuous scores. It needs no downloads at runtime. The numbers test the software only.

## Run a study

Install the BDF reader and logistic probes with `python -m pip install -e ".[bdf]"`. Set up this input layout outside the repository:

```text
DATA/
  subjects_train_sample.csv
  <username>/<id>/*.bdf
```

The CSV has columns `username,id,paradigm`. Use pseudonymous participant keys and a session directory ID. Each participant has one CALIBRATION and one DAILY session. Calibration files are sorted by acquisition time. Include exactly one Daily file containing grasp cues per participant. Files without flex cues are skipped.

- Recordings use 1,000 Hz channels CH001 through CH008, read in volts by MNE. BDF annotations alternate flex and rest, at least three seconds apart. Other annotation names are ignored.
- For the neural branch, supply a separate contact CSV with columns `subject_id,channel,A_x_mm,A_y_mm,A_z_mm`. Match subject_id to username. Supply CH1 through CH8 in MNI152 RAS millimeters. Coordinates are mapped through MNI305 to an approximate template head frame.
- Use at least two participants and enough valid calibration pairs for every requested budget. The full study protocol uses 36 participants. All calibration samples from the other participants train the source model.

```bash
python -m neo_grasp run --data /path/to/DATA --pairs 0 1 2 5 10 15
```

For frozen features, use a compatible PyTorch environment and `python -m pip install -e ".[brain]"`. Provide a local [Base checkpoint](https://huggingface.co/facebook/universal-brain-base) or XTiny directory with its configuration and weights. The encoder uses the upstream iEEG processor. The neural dependencies may obtain the public fsaverage template on first use. For offline use, point MNE's SUBJECTS_DIR at an existing complete template installation.

```bash
python -m neo_grasp run --data /path/to/DATA --contacts /path/to/contacts.csv \
  --checkpoint /path/to/checkpoint --device cuda:0 --pairs 0 5 --flatten
```

Omit `--flatten` to skip the expensive concatenated-token logistic baseline. The default device is CPU. The real-data pipeline keeps windows in memory. Redirect stdout to a CSV outside this repository to retain only aggregate results.

## Protocol

1. Split at runs of at least 50 ms constant across all channels. Apply causal high-pass, notch and low-pass filters, decimate to 500 Hz, and allow two seconds for filter warm-up. Drop both cues of a pair if either fixed window is invalid.
2. Estimate normalization from calibration only. For k-shot transfer use the earliest k valid pairs and truncate calibration statistics at the last selected window. At zero shots, use the median donor scale.
3. Train on one second per cue, from +2 to +3 s. Extract log power and log covariance across eight bands. Optional encoder features average 16 tokens per window. The flatten baseline concatenates them.
4. For ridge transfer, center each donor separately and weight participants equally. Fit the target residual with a penalty proportional to feature dimension. Standardize branch scores by donor dispersion and average the two spectral branches (dual) or both plus the encoder (fusion).
5. Score each participant independently and average across participants. ROC AUC is the primary metric. Balanced accuracy (bAcc) at score zero is secondary. Both are fractions. Each cue has equal weight, divided across its windows.

### Reading the output

| Field | Meaning |
| --- | --- |
| personal / personal-k | Only the target's full calibration or earliest k pairs |
| pooled | All calibration participants, including the target |
| transfer-0 / transfer-k / transfer-full | Other participants, followed by zero, k or all target calibration pairs |
| fixed | A single +2 to +3 s test window per cue |
| stream | Trailing 1 s windows every 250 ms. For scoring, use the last cue strictly before the window end. Include transition windows. |
| stream-10s | Subtract the mean of at most 40 previous raw scores, resetting at recording gaps. Unscored frames still contribute to history. |

Run `python -m unittest discover -s tests` for generated-input checks. No recordings, participant tables, fitted parameters, checkpoints or study scores are distributed.
