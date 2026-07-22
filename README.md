# isac_fas_sim: From-Zero Codex Start Package

This package gives Codex a clean implementation plan for a variable-timescale near-field OFDM-ISAC simulator with multi-port fluid antennas.

Use these files in your repository:

```text
AGENTS.md
README.md
pyproject.toml
configs/default.yaml
docs/FORMULATION.md
docs/CODEX_MILESTONES.md
docs/CODEX_PROMPTS.md
docs/CHANNEL_IMPLEMENTATION.md
docs/reference/corrected_variable_timescale_isac_model.pdf
```

The implementation source of truth is `docs/FORMULATION.md`. The PDF is a mathematical reference. If there is a conflict, follow `docs/FORMULATION.md` and `AGENTS.md`.

Core rules:

1. The top manager outputs discrete candidate-port indices and a holding duration.
2. The first implementation does not use a continuous-port actor.
3. The CSI-aware scheduler uses compressed CSI summary features, not full complex CSI vectors.
4. The FD SDP solver and evaluator still use full complex CSI.
5. Switching delay and switching energy are protocol-level quantities only. They never enter active SINR, active SCNR, active rate, FD objective, or FD SINR threshold.

## Practical full-model training

`train/train_full_model.py` now defaults to a moving near-field setup: 16 RBs,
8 users, 4 sensing targets, 128 active FAs, 16 RF chains, a 4-wavelength FAS
candidate aperture, 1.2 m/s users, and 0.5 m/s targets. It uses
`--fd-backend large_array` by default, which builds PSD FD covariance matrices
from full complex CSI without running a CVXPY SDP at every step. It keeps fixed
large-array beam directions but optimizes the scalar communication/sensing power
allocation with a linear program, including SINR slack variables, instead of
using a fixed communication/sensing split. The top-action search includes local
port mutations so training can explore lower-delay relocations instead of only
all-random port jumps. Use `--fd-backend sdp` only for small validation cases
such as `--num-fa 8 --num-rb 1`.

Example:

```powershell
python -m train.train_full_model --episodes 200 --steps-per-episode 4 --num-fa 128 --num-rb 16 --fd-backend large_array --top-local-candidates 4
```
