# RL-Coursework

PPO and a context-conditioned variant (CCAC) for ad hoc teamwork in the Assistax Scratch Itch task, with partner preferences visible or hidden. Imperial College London, BIOE70077.

See `NOTICE.md` for what comes from Assistax and what is new.

| Folder | Contents |
|---|---|
| `src/adapted/` | CCAC |
| `src/aht/` | Pipeline, evaluation and analysis modules (one folder because they import each other) |
| `src/analysis/` | Adaptation check and preference probe, copied from the notebooks |
| `notebooks/` | Kaggle notebooks used to produce results; `exploratory/` holds earlier work |
| `configs/` | Run manifest and reference files |
| `results/` | `2x2/` tables and figures, `experiment_d/`, `probe/`, `runs/<cell>/` run records |

## Running
1. On Kaggle (Tesla T4, internet on), open `notebooks/full-pipeline.ipynb`.
2. Attach `src/adapted/ippo_ccac.py` as a dataset.
3. Set `MODE` and `CELL` in the settings cell, then Run All.

The notebooks write their own copies of the modules when run. The copy of `analysis.py` in `src/aht/` includes the task/preference correction that the notebook applies as a patch cell.

`pilot-trial.ipynb` is an earlier pilot.

## Not included
- Model weights (`*.safetensors`) and the partner zoo (size).
- Saved probe trajectories (`traj_*.npz`).
