# Copied from context-extension.ipynb (probe cells), joined in order. Notebook paths assume Kaggle.

# %% CELL 1: look inside the saved episodes (run this first)
from pathlib import Path
import numpy as np

traj_files = sorted(Path("/kaggle/input").rglob("traj_ccac_hidden_seed*.npz"))
d = np.load(traj_files[0], allow_pickle=False)
for k in d.files:
    print(f"{k:30} shape={d[k].shape} dtype={d[k].dtype}")

# %% CELL 2: the probe (ridge, scaling fitted inside each fold, dummy baseline)
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, GridSearchCV

ALPHAS = np.logspace(-2, 6, 17)

def probe(X, y, episode, partner, n_splits=5):
    """One row per time point. No partner is ever in both fit and test.
    Predictions are averaged per episode before scoring."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    episode, partner = np.asarray(episode), np.asarray(partner)
    pred, dummy = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in GroupKFold(n_splits).split(X, y, partner):
        model = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                             {"ridge__alpha": ALPHAS}, cv=GroupKFold(4),
                             scoring="neg_mean_squared_error")
        model.fit(X[tr], y[tr], groups=partner[tr])
        pred[te] = model.predict(X[te])
        dummy[te] = y[tr].mean()
    t = pd.DataFrame(dict(e=episode, y=y, p=pred, d=dummy)).groupby("e").mean()
    sse, sse_dummy = ((t.y - t.p) ** 2).sum(), ((t.y - t.d) ** 2).sum()
    return dict(skill=1 - sse / sse_dummy,            # >0 means better than guessing the mean
                mae=(t.y - t.p).abs().mean(), mae_dummy=(t.y - t.d).abs().mean(),
                spearman=t.p.corr(t.y, method="spearman"),
                n_episodes=len(t), n_partners=len(np.unique(partner)), y_std=t.y.std())

# %% CELL 3: controls
def controls(X, y, episode, partner, seed=0):
    """Positive: plant a noisy copy of the answer in X. Negative: shuffle answers across partners."""
    rng = np.random.default_rng(seed)
    y, partner = np.asarray(y, float), np.asarray(partner)
    z = (y - y.mean()) / y.std()
    eps, ep_idx = np.unique(episode, return_inverse=True)
    rows = [dict(control="real", **probe(X, y, episode, partner))]
    for noise in (0.25, 1.0, 2.0):   # noise is per episode, so averaging over time cannot remove it
        planted = z + noise * rng.standard_normal(len(eps))[ep_idx]
        rows.append(dict(control=f"planted_noise_{noise}",
                         **probe(np.column_stack([X, planted]), y, episode, partner)))
    ids, p_idx = np.unique(partner, return_inverse=True)
    per_partner = np.array([y[p_idx == i].mean() for i in range(len(ids))])
    rows.append(dict(control="shuffled_labels",
                     **probe(X, rng.permutation(per_partner)[p_idx], episode, partner)))
    return pd.DataFrame(rows)

# %% CELL 4: rebuild what the policy saw, and check it against the saved actions
import json
from safetensors.numpy import load_file

INPUT = Path("/kaggle/input")
K = 8
TARGETS = ["w_speed", "w_force", "w_touch"]   # assumed column order of `prefs`
ALPHAS = np.logspace(-2, 6, 9)                # smaller grid than cell 2, to run faster

wdir = next(p.parent for p in INPUT.rglob("all_params.safetensors") if p.parent.name == "ccac_hidden")
W = load_file(str(wdir / "all_params.safetensors"))
cfg = json.loads(next(wdir.rglob("hyperparameters_used.json")).read_text())
act = (lambda x: np.maximum(x, 0)) if cfg["network"]["activation"] == "relu" else np.tanh
last = int(np.load(wdir / "eval_updates.npy")[-1]) - 1 if (wdir / "eval_updates.npy").is_file() else -1

def weight(name, seed):
    key = next(k for k in W if k.endswith(name))
    return W[key][seed, last, 0].astype(np.float64)   # (seed, checkpoint, robot)

def dense(x, layer, seed):
    return x @ weight(layer + "/kernel", seed) + weight(layer + "/bias", seed)

def load_seed(seed, every=25):
    d = np.load(next(INPUT.rglob(f"traj_ccac_hidden_seed{seed}.npz")), allow_pickle=False)
    obs, action, mask = d["obs"].astype(np.float64), d["action"].astype(np.float64), d["mask"]
    T, E = mask.shape
    steps = np.arange(K, T, every)
    raw, now, taken, ep = [], [], [], []
    for t in steps:
        ok = np.flatnonzero(mask[t])
        h_obs = obs[t-K:t, ok].transpose(1, 0, 2).reshape(len(ok), -1)      # oldest first
        h_act = action[t-K:t, ok].transpose(1, 0, 2).reshape(len(ok), -1)
        raw.append(np.hstack([h_obs, h_act, np.ones((len(ok), K))]))
        now.append(obs[t, ok]); taken.append(action[t, ok]); ep.append(ok)
    raw, now, taken, ep = map(np.concatenate, (raw, now, taken, ep))
    context = act(dense(act(dense(raw, "context_dense_1", seed)), "context_dense_2", seed))
    action_size = (np.abs(action).mean(-1) * mask).sum(0) / mask.sum(0)     # natural positive control
    return dict(raw=raw, context=context, now=now, taken=taken, ep=ep,
                partner=d["who"][ep], prefs=d["prefs"], action_size=action_size, who=d["who"])

def mismatch(s, seed, context):
    """Spread of (saved action - policy mean), in units of the policy's own std. About 1 if rebuilt right."""
    h = np.hstack([s["now"], context])
    for layer in ("actor_dense_1", "actor_dense_2"):
        h = act(dense(h, layer, seed))
    return ((s["taken"] - dense(h, "actor_output", seed)) / np.exp(weight("log_std", seed))).std()

data = {seed: load_seed(seed) for seed in range(5)}
for seed, s in data.items():
    print(f"seed {seed}: rows={len(s['ep'])} partners={len(np.unique(s['who']))} "
          f"mismatch={mismatch(s, seed, s['context']):.2f} zero_context={mismatch(s, seed, s['context']*0):.2f}")
    print("   prefs min", s["prefs"].min(0).round(3), "max", s["prefs"].max(0).round(3))

# %% CELL 5: run the probe with its controls
results = []
for seed, s in data.items():
    for inputs in ("context", "raw"):
        for j, target in enumerate(TARGETS + ["action_size"]):
            per_episode = s["prefs"][:, j] if j < 3 else s["action_size"]
            y = per_episode[s["ep"]]
            table = controls(s[inputs], y, s["ep"], s["partner"])
            results.append(table.assign(seed=seed, input=inputs, target=target))
    print("finished seed", seed)

results = pd.concat(results)
results.to_csv("/kaggle/working/probe_controls.csv", index=False)
summary = results.groupby(["input", "target", "control"])[["skill", "spearman"]].agg(["mean", "std"])
print(summary.round(3).to_string())

import tarfile, yaml
import numpy as np, pandas as pd
from scipy import stats
from huggingface_hub import hf_hub_download

path_zoo = hf_hub_download("leohink/assistax-zoo", "zoo.tar.gz", repo_type="dataset")
ranges = {}
with tarfile.open(path_zoo, "r:gz") as tf:
    for m in tf:
        parts = m.name.split("/")
        if len(parts) >= 2 and parts[-2] == "config" and parts[-1].endswith(".yaml"):
            cfg = yaml.safe_load(tf.extractfile(m).read())
            pref = (cfg.get("ENV_KWARGS") or {}).get("preference_rewards") or {}
            pr = pref.get("preference_ranges")
            if pr:
                ranges[parts[-1][:-5]] = dict(
                    speed_range_min=float(pr["speed_range"][0]), speed_range_max=float(pr["speed_range"][1]),
                    force_range_min=float(pr["force_range"][0]), force_range_max=float(pr["force_range"][1]))
idx = pd.DataFrame.from_dict(ranges, orient="index")
print(len(idx), "partners with ranges")
print(idx.describe().round(3))

results7 = []
for seed, s in data.items():
    p = idx.loc[s["who"].astype(str)]
    for inputs in ("context", "raw"):
        for target in ("speed_range_min", "speed_range_max", "force_range_min", "force_range_max"):
            y = p[target].to_numpy()[s["ep"]]
            t = controls(s[inputs], y, s["ep"], s["partner"])
            results7.append(t.assign(seed=seed, input=inputs, target=target))
    print("finished seed", seed)
results7 = pd.concat(results7)
results7.to_csv("/kaggle/working/probe_ranges.csv", index=False)
print(results7.groupby(["input", "target", "control"])["skill"].agg(["mean", "std"]).round(3).to_string())
