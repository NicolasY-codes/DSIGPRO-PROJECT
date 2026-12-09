# Speech enhancement on VoiceBank+DEMAND

Python experiment comparing noisy input, spectral subtraction, a Wiener filter, a direct-mask GRU, and a Wiener-guided residual GRU. The experiment trains on the first 400 training files in filename order for 15 epochs and evaluates 824 test recordings with PESQ, STOI and SI-SDR.

## Dataset and attribution

This repository is prepared to include four original VoiceBank+DEMAND ZIP archives in split parts tracked by Git LFS. The parts are unchanged byte segments; reconstructing them produces the original archives. They total approximately 5.6 GB before Git LFS overhead.

Valentini-Botinhao, Cassia (2017), *Noisy speech database for training speech enhancement algorithms and TTS models, 2016*, University of Edinburgh, Centre for Speech Technology Research, [DOI: 10.7488/ds/2117](https://doi.org/10.7488/ds/2117). The [dataset metadata](https://datashare.ed.ac.uk/items/6ed35425-bf14-4d2b-93a1-0a4984952757/full) states Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The dataset contains speech from CSTR VCTK and noise from DEMAND; see the source record for details. No changes were made to the audio archives, only splitting them into byte segments.

## Run

Install Python 3.13 and Git LFS, clone this repository with LFS enabled, then run:

```bash
git lfs pull
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install -r requirements.txt
python dataset_parts.py restore
python run_experiment.py
python plot_additional_results.py
```

The restore step verifies each reconstructed ZIP using SHA-256 and refuses to overwrite existing ZIP files. Alternatively, use `python run_experiment.py --data-dir PATH` to read the four original ZIP files from another directory. The script reads them without extraction. Running the experiment overwrites its existing result CSVs, figures, model checkpoints and example WAVs.

## Results and interpretation

| Method | PESQ | STOI | SI-SDR (dB) |
|---|---:|---:|---:|
| Noisy | 1.967 | 0.921 | 8.45 |
| Wiener | 2.174 | 0.917 | 11.44 |
| Spectral subtraction | 2.148 | 0.922 | 9.85 |
| Ablated GRU | 1.824 | 0.825 | 4.63 |
| Proposed GRU | 2.004 | 0.903 | 9.44 |

See `results/` for figures and per-recording scores. The standalone Wiener filter scored higher than the proposed model in mean PESQ and SI-SDR in this run. This Python implementation is not an exact MATLAB reproduction. Its first-ten-frame noise estimate uses future frames, and latency and computational cost were not measured. The 400-file training subset is selected by filename, limiting generalization.

An independent MATLAB implementation and instructions are in [`matlab/`](matlab/README.md). That port has not been tested on this machine and is not expected to reproduce the Python scores exactly.

Git LFS usage is billed against the repository owner's storage and bandwidth quota; every clone or download of the dataset consumes bandwidth. Check current limits and billing before publishing or cloning.
