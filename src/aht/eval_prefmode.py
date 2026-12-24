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
