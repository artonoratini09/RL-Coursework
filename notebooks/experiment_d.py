# Experiment D: does the visible-preference PPO policy use what it is told?
# Evaluation only, no training. Same weights, partners, episodes and reward in every mode;
# only the 7 preference values in the robot's observation change.
# Assembled with Claude from the full-pipeline notebook cells plus the experiment code.
import os, sys, json, re, shutil, subprocess, hashlib, tarfile
from pathlib import Path

CELL = "ppo_visible"
GPU_ID = "0"
K = Path("/kaggle")
ROOT = K / "tmp/assistax"
ZOO_DIR = ROOT / "zoo"
PYTHON = ROOT / ".venv-gpu/bin/python"
SRC = K / "working/aht_src"
WORK = K / "working"
MANIFEST = WORK / "manifest.json"
LOGS = WORK / "logs"
for p in (SRC, LOGS):
    p.mkdir(parents=True, exist_ok=True)

# pipeline modules: the copies saved with the original run, checked against the full-pipeline hashes
EXPECTED = {"manifest.py": "214e254564", "hide_prefs.py": "7a43514236", "launch.py": "570ca38480", "eval_from_weights.py": "f114d6e093"}
for name, want in EXPECTED.items():
    f = next((K / "input").rglob("aht_src/" + name))
    got = hashlib.sha256(f.read_bytes()).hexdigest()[:10]
    print(name, got, "same as full-pipeline" if got == want else "DIFFERS from full-pipeline " + want)
    shutil.copy2(f, SRC / name)
sys.path.insert(0, str(SRC))

import manifest as M
man, MANIFEST_SHA = M.write_manifest(MANIFEST, total_timesteps=16_646_144, num_envs=1024)
print("manifest sha256:", MANIFEST_SHA)

# environment (same steps as full-pipeline)
subprocess.run(["git", "clone", "-q", man["repository"]["url"], str(ROOT)], check=True)
subprocess.run(["git", "-C", str(ROOT), "checkout", "-q", "--detach", man["repository"]["commit"]], check=True)
print("Pinned Assistax commit:", man["repository"]["commit"])
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
subprocess.run(["uv", "sync", "--frozen", "--python", "3.11", "--extra", "cuda12"], cwd=ROOT, check=True,
               env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(ROOT / ".venv-gpu")})
r = subprocess.run([str(PYTHON), "-c", "import jax; print('BACKEND', jax.default_backend(), jax.devices())"],
                   capture_output=True, text=True, cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": GPU_ID})
print(r.stdout, r.stderr[-1000:])
assert r.returncode == 0 and re.search(r"BACKEND (gpu|cuda)", r.stdout), "JAX is NOT using the GPU"

archive = K / "tmp/zoo.tar.gz"
subprocess.run(["wget", "-q", "-O", str(archive), man["zoo"]["url"]], check=True)
with tarfile.open(archive, "r:gz") as tar:
    for m_ in tar.getmembers():
        p_ = Path(m_.name)
        if p_.is_absolute() or ".." in p_.parts:
            raise RuntimeError(f"unsafe archive path: {m_.name}")
    tar.extractall(path=ROOT, filter="data")
print("zoo:", len(list((ZOO_DIR / "config").glob("*.yaml"))), "configs")

# experiment
import yaml, numpy as np, pandas as pd
from scipy import stats
import launch

(SRC / "eval_prefmode.py").write_text('''
import os, sys, json, runpy
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax.numpy as jnp
from assistax.wrappers.aht import LoadAgentWrapper as W

MODE = os.environ["PREF_MODE"]
C = json.loads(os.environ["PREF_CONSTS"])
KEYS = ["w_speed", "w_force", "w_touch", "speed_range_min", "speed_range_max",
        "force_range_min", "force_range_max"]
reset0, step0 = W.reset, W.step

def change(self, obs, state):
    if MODE == "true":
        return obs
    pref = self.pref_configs["human"]
    idx = state.ag_idx["human"]
    def new(o):
        vec = o[-7:]
        if MODE == "swapped":
            j = (idx + 1) % pref["w_speed"].shape[0]
            vec = jnp.array([pref[k][j] for k in KEYS])
        elif MODE == "frozen":
            vec = jnp.array(C["frozen"])
        else:  # change two inputs only
            start = 3 if MODE in ("slow", "fast") else 5
            vec = vec.at[start:start + 2].set(jnp.array(C[MODE]))
        return jnp.concatenate([o[:-7], vec])
    return {a: new(o) for a, o in obs.items()}

def reset(self, key):
    obs, state = reset0(self, key)
    return change(self, obs, state), state

def step(self, key, state, actions, reset_state=None):
    obs, state, *rest = step0(self, key, state, actions, reset_state)
    return (change(self, obs, state), state, *rest)

W.reset, W.step = reset, step
sys.argv[0] = os.path.join(os.environ["AHT_SRC"], "eval_from_weights.py")
runpy.run_path(sys.argv[0], run_name="__main__")
''')

WDIR = next(p.parent for p in (K / "input").rglob("all_params.safetensors") if p.parent.name == CELL)
split = json.loads((WDIR / "partner_split.json").read_text())
train = []
for al in split["algorithms"]:
    for u in split["seen"]["uuids"][al]:
        pr = yaml.safe_load((ZOO_DIR / "config" / f"{u}.yaml").read_text())["ENV_KWARGS"]["preference_rewards"]
        w, rg = pr["preference_weights"], pr["preference_ranges"]
        train.append([w["speed_preference"], w["force_preference"], w["touch_penalty"],
                      *rg["speed_range"], *rg["force_range"]])
train = np.array(train, float)
speed_mid, force_mid = train[:, 3:5].mean(1), train[:, 5:7].mean(1)
consts = dict(frozen=train.mean(0).tolist(),
              slow=train[speed_mid.argmin(), 3:5].tolist(), fast=train[speed_mid.argmax(), 3:5].tolist(),
              gentle=train[force_mid.argmin(), 5:7].tolist(), firm=train[force_mid.argmax(), 5:7].tolist())
print(json.dumps(consts, indent=1))

ENVV = launch.build_env(SRC, GPU_ID)
OUT = WORK / "D"; OUT.mkdir(exist_ok=True)
(OUT / "consts.json").write_text(json.dumps(consts, indent=1))

def per_seed(mode, split_name):
    d = np.load(OUT / f"{mode}.npz")
    m = lambda k: d[f"{split_name}__{k}"].mean((1, 2))   # over checkpoints and episodes
    out = dict(total=m("return_total"), pref=m("total_pref_reward_sum"),
               speed=m("ee_speed_mean"), force=m("ee_force_mean"))
    out["task"] = out["total"] - out["pref"]
    return out

MODES = ["true", "frozen", "swapped", "slow", "fast", "gentle", "firm"]
done = []
for mode in MODES:
    launch.run_logged([PYTHON, SRC / "eval_prefmode.py", "--repo", ROOT, "--weights-dir", WDIR, "--meta-dir", WDIR,
                       "--out", OUT / f"{mode}.npz", "--manifest", MANIFEST, "--cell", CELL,
                       "--zoo-path", ZOO_DIR, "--max-ckpts", "3"],
                      {**ENVV, "PREF_MODE": mode, "PREF_CONSTS": json.dumps(consts)},
                      LOGS / f"D_{mode}.log", 90, f"D_{mode}", ROOT)
    done.append(mode)
    rows = []
    for split_name in ("seen", "heldout"):
        base = per_seed("true", split_name)
        for md in done:
            for metric, v in per_seed(md, split_name).items():
                diff = v - base[metric]
                h = stats.t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / len(diff) ** .5
                rows.append(dict(split=split_name, mode=md, metric=metric, mean=v.mean(),
                                 diff_vs_true=diff.mean(), lo=diff.mean() - h, hi=diff.mean() + h))
    res = pd.DataFrame(rows)
    res.to_csv(WORK / "D_results.csv", index=False)   # rewritten after every mode
    print("done:", mode, flush=True)
    print(res[res["mode"] == mode].round(3).to_string(index=False), flush=True)

print(res.round(3).to_string(index=False))

