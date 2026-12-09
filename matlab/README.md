# MATLAB version

This folder contains an independent MATLAB implementation and a plotting script for Figures 2–5. It is not a byte-for-byte port of the Python training run: MATLAB and PyTorch differ in network initialization, GRU implementation, training, resampling and metric details. Do not present a MATLAB rerun as the source of the previously reported Python scores without comparing the outputs.

## Requirements

- MATLAB R2024a or newer, Signal Processing Toolbox, Deep Learning Toolbox and Audio Toolbox. MATLAB's `stoi` is available from R2024a and uses `stoi(processed, reference, fs)`.
- PESQ is optional. To calculate it, configure MATLAB `pyenv` to use a Python environment containing `numpy` and the `pesq` package. Otherwise the program records PESQ as `NaN` and computes STOI and SI-SDR normally. No PESQ scores are invented or substituted.
- Approximately 400 training utterances are used, followed by all available test recordings. Training may take considerable time and memory.

## Data and execution

The MATLAB code expects **extracted** WAV folders named `clean_trainset_28spk_wav`, `noisy_trainset_28spk_wav`, `clean_testset_wav`, and `noisy_testset_wav` inside the same dataset directory. The four original ZIPs can be restored from the Git LFS parts using the project's Python `dataset_parts.py restore` command, then extracted into a folder called `VoiceBank_DEMAND`. Alternatively, pass the path to any existing extracted dataset folder.

In MATLAB, set the current folder to this `matlab` directory and run:

```matlab
run_speech_enhancement('path/to/VoiceBank_DEMAND', 'path/to/matlab_results');
```

Outputs include per-recording and mean CSVs, Figures 2–5, model files, and five noisy/enhanced pairs. Existing files at those paths may be overwritten. For optional PESQ, configure `pyenv` before running; MATLAB and Python must have compatible architectures.

To reproduce graphs from the existing **Python** results without retraining, run:

```matlab
plot_results('../results/scores.csv', '../matlab_figures');
```

This uses the already recorded data, not new MATLAB model results. MATLAB's plots may look different from the original Python figures. The initial noise estimate uses the first ten frames; real-time latency was not measured.

MATLAB has not been run or validated on this machine because its startup previously failed. Check toolbox availability with `ver` and treat these scripts as an unverified port until tested in your MATLAB installation.
