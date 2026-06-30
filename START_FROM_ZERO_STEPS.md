# START_FROM_ZERO_STEPS.md

## 1. Create the repository on Windows PowerShell

```powershell
mkdir isac_fas_sim
cd isac_fas_sim
git init
mkdir configs, core, channels, policies, solvers, envs, train, tests, docs
mkdir docs\reference
New-Item core\__init__.py -ItemType File
New-Item channels\__init__.py -ItemType File
New-Item policies\__init__.py -ItemType File
New-Item solvers\__init__.py -ItemType File
New-Item envs\__init__.py -ItemType File
New-Item train\__init__.py -ItemType File
New-Item tests\__init__.py -ItemType File
```

## 2. Copy files from this package

Copy:

```text
AGENTS.md -> AGENTS.md
README.md -> README.md
pyproject.toml -> pyproject.toml
configs/default.yaml -> configs/default.yaml
docs/FORMULATION.md -> docs/FORMULATION.md
docs/CODEX_MILESTONES.md -> docs/CODEX_MILESTONES.md
docs/CODEX_PROMPTS.md -> docs/CODEX_PROMPTS.md
docs/CHANNEL_IMPLEMENTATION.md -> docs/CHANNEL_IMPLEMENTATION.md
docs/reference/corrected_variable_timescale_isac_model.pdf -> docs/reference/corrected_variable_timescale_isac_model.pdf
```

## 3. Create Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

If editable install fails before code exists, use:

```powershell
pip install numpy scipy cvxpy pyyaml pytest torch
```

## 4. Start Codex

Open the repository in VS Code or your Codex environment.

Give Codex the Milestone 0 prompt from `docs/CODEX_PROMPTS.md`.

Then run milestones one by one.

## 5. Commit after each milestone

```powershell
git add .
git commit -m "milestone 0 project skeleton"
```

Repeat with the correct milestone number.
