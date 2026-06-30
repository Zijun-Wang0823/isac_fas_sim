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
