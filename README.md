# Fail2Scene: From Navigation Failures to Training Scenes

Fail2Scene is a closed-loop framework for improving vision-language navigation agents by diagnosing their own decision-level failures and turning verified failure mechanisms into new training scenes. It builds on [SAGE](SAGE/README.md), the ICML 2026 framework for learning physics-grounded abstracted experience, and contains the H100 training and evaluation pipeline used by the working ICLR 2027 project.

Instead of training on a fixed environment collection, Fail2Scene asks what the current policy is failing on, verifies each diagnosis against re-observable simulator evidence, compiles the surviving mechanisms into scene specifications, and trains the next policy on the resulting curriculum.

> **Research status (2026-09-07):** `final` is a reproducible research snapshot, not a frozen paper artifact. The paper title and submission metadata are not final. Held-out evaluation, multi-seed runs, several component ablations, and the final A-EQA transfer measurement remain incomplete.

## The closed loop

```text
navigation rollout
        ↓
decision-level contrast and regret
        ↓
analyst diagnosis → critic re-observation
        ↓
verified failure mechanisms and persistent ledger
        ↓
designer scene specification → realization gates
        ↓
diagnostic curriculum / matched random curriculum
        ↓
policy training → evaluation → commit or rollback
        └──────────────────────────────────────────↺
```

Four role-separated agents operate during curriculum construction:

- **Analyst:** explains high-regret navigation decisions and groups recurring failures.
- **Critic:** re-observes the cited visual and spatial evidence before accepting a diagnosis.
- **Designer:** converts verified mechanisms into checkable scene specifications.
- **Orchestrator:** controls retries, training, evaluation, rollback, and the cross-round mechanism ledger.

The trained navigator keeps its original frontier-and-memory decision interface at evaluation time. Renderers and pathfinders construct or verify diagnostic evidence; they are not privileged inputs to the deployed policy.

## Current evidence

The following values come from the current ICLR 2027 working results on the **discovery split**. They are descriptive point estimates from one training run per policy and should not be read as held-out or multi-seed conclusions.

| Policy | Curriculum | Houses | Snapshot SR | Snapshot SPL | Distance SR | Distance SPL | Steps |
|---|---|---:|---:|---:|---:|---:|---:|
| $\pi_0$ | none | 0 | 16.55 | 7.57 | 42.45 | 22.28 | 5.95 |
| $\pi_{D5}$ | failure-diagnostic, round 5 | 216 | 53.22 | 34.27 | 69.44 | 48.30 | 9.45 |
| $\pi_{R5}$ | matched random, round 5 | 216 | 36.85 | 19.10 | 61.72 | 42.40 | 10.53 |

Across rounds 1–5, the diagnostic-minus-random margin in snapshot SR is `+1.05 → +10.41 → +10.79 → +14.81 → +16.37` percentage points. Snapshot SPL rises from 7.57 for $\pi_0$ to 34.27 for $\pi_{D5}$ while the diagnostic-family step count falls from 13.03 in round 1 to 9.45 in round 5. These observations motivate the current hypothesis that the loop improves search efficiency rather than merely extending trajectories.

Open evidence gaps are explicit:

- The held-out split contains unattempted tasks from the same 36 GOAT-Bench validation scenes; its complete round-by-round table is not yet available.
- Each reported policy currently has one training run; seed variance remains to be measured.
- NoCritic, SingleAgent, NoLedger, and NoRollback ablations are pending.
- A-EQA has not yet been re-measured on $\pi_{D5}$.
- Training and evaluation use different simulators, so cross-simulator effects remain a limitation.
- Backend substitutability is a design goal, not yet an experimentally established claim.

## Repository layout

```text
SAGE/                         SAGE source, navigation evaluation, and RL training
  Evolution/                 vendored verl-based policy optimization
  cfg/                       GOAT-Bench and A-EQA evaluation configurations
  tools/stage_a/             failure-analysis extensions
navforge-pipeline/            self-contained H100 workflow
  bin/                       doctor, train, evaluate, report, and attribution commands
  tools/stage_a/             diagnostic, verification, and curriculum utilities
  patches/                   named and reversible SAGE changes
  docs/                      protocols, exclusions, and baseline notes
  env/                       tested environment snapshots
code/                         earlier NavForge scene and diagnostic tools
configs/                      legacy experiment configuration
REPRODUCE*.md                 earlier reproduction guides
HANDOFF_2026-07-27.md         historical handoff notes
```

Runtime data, checkpoints, model weights, simulator assets, and generated runs are intentionally excluded from Git.

## H100 quick start

### 1. Clone the final snapshot

```bash
git clone --branch final https://github.com/FrankZxShen/Fail2Scene.git
cd Fail2Scene
```

### 2. Prepare SAGE

See [SAGE/README.md](SAGE/README.md) for the baseline installation and [navforge-pipeline/env/NOTES.md](navforge-pipeline/env/NOTES.md) for the captured H100 environment details.

At minimum, prepare:

- HM3D train/validation scenes;
- the Qwen3-VL-2B-Instruct base model;
- a Python 3.9 evaluation environment with Habitat;
- a Python 3.10 training environment with the vendored `verl` package;
- separate GPUs for evaluation and the vLLM endpoint.

Install the training package:

```bash
cd SAGE/Evolution
pip install -e .
cd ../..
```

### 3. Configure the pipeline

```bash
cd navforge-pipeline
cp setup.env.example setup.env
# Fill SAGE_SRC, HM3D_DIR, BASE_MODEL, PY_EVAL, PY_TRAIN,
# and the GPU assignments.
bin/doctor.sh
```

`setup.env`, `data/`, and `runs/` are ignored by Git. Experiment products are written under `navforge-pipeline/runs/` rather than into the SAGE source tree.

### 4. Evaluate and train

```bash
# Evaluate the incoming policy.
bin/eval.sh pi0 discovery 1

# Place paired curricula under data/arm_D1 and data/arm_R1, then train.
ITER=1 bin/train.sh D
ITER=1 bin/train.sh R

# Evaluate the trained policies and report results.
bin/eval.sh piD discovery 1
bin/eval.sh piR discovery 1
bin/report.sh discovery

# Export decision-level attribution evidence.
bin/attrib.sh
```

Read [navforge-pipeline/README.md](navforge-pipeline/README.md) before launching a run. In particular, keep `save_visualization: true`, use the documented single-process evaluation path, and preserve the diagnostic/random arm budget constraints.

## Reproducibility notes

- The source snapshot imported into this branch came from `h100_package.tar.gz` dated 2026-09-07.
- Archive SHA-256: `9ab9506eebd5b9da6f26c21ba86912394dc5c3cfd6962449e7faabcafc87355f`.
- Before import, the package was checked for unsafe archive paths, embedded Git repositories, files over 90 MB, common credential patterns, Python syntax errors, malformed JSON/JSONL, and shell syntax errors.
- Five generated `SAGE/Evolution/verl.egg-info/` files are excluded; source and reproducibility files are retained.
- Generated metrics are stored in `experiment_log.jsonl` when the trainer logger includes `file`.

## Relationship to SAGE

SAGE contributes the Genesis–Evolution–Navigation backbone: sandbox experience synthesis, reinforcement-learning-based policy distillation, and embodied evaluation. Fail2Scene changes the data-selection loop around that backbone. It diagnoses the deployed policy's decision failures and uses verified mechanisms to decide which training scenes should be produced next.

For the original framework and setup, see [SAGE/README.md](SAGE/README.md). For the local change boundary, see [navforge-pipeline/docs/SAGE_BASELINE.md](navforge-pipeline/docs/SAGE_BASELINE.md) and [navforge-pipeline/patches/README.md](navforge-pipeline/patches/README.md).

## Citation

Please cite the SAGE paper when using the baseline implementation:

```bibtex
@inproceedings{shen2026sage,
  title     = {Plan in Sandbox, Navigate in Open Worlds: Learning Physics-Grounded Abstracted Experience for Embodied Navigation},
  author    = {Shen, Zhixuan and Du, Jiawei and Guo, Ziyu and Luo, Han and Peng, Lilan and Zhou, Joey Tianyi and Luo, Haonan and Li, Tianrui},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year      = {2026}
}
```

The Fail2Scene citation will be added after the ICLR 2027 submission metadata is finalized.

## License

The SAGE source is distributed under the [MIT License](SAGE/LICENSE). The vendored Evolution/verl component is distributed under the [Apache License 2.0](SAGE/Evolution/LICENSE). Review both license files before redistribution.
