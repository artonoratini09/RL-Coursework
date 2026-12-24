"""Hide the partner preference vector from the robot's observation.

Single source of truth, imported by BOTH the patched training driver and the
eval-from-weights script, so training and evaluation cannot disagree.

The partners still see their preferences (they are evaluated inside the wrapper
before the cut). Only the robot loses the last `_num_pref_obs` observation
dimensions. The reward is unchanged.
"""
import jax.numpy as jnp


def hide_partner_prefs():
    from assistax.wrappers.aht import LoadAgentWrapper as W
    from gymnax.environments import spaces

    if getattr(W, "_prefs_hidden", False):  # idempotent: never stack the cut twice
        return
    reset0, step0 = W.reset, W.step

    def cut(self, obs):
        n = self._num_pref_obs
        return {a: o[..., :-n] for a, o in obs.items()} if n else obs

    def reset(self, key):
        obs, state = reset0(self, key)
        return cut(self, obs), state

    def step(self, key, state, actions, reset_state=None):
        obs, *rest = step0(self, key, state, actions, reset_state)
        return (cut(self, obs), *rest)

    def observation_space(self, agent):
        n = self._env.observation_space(agent).shape[0] - self._num_pref_obs
        return spaces.Box(-jnp.inf, jnp.inf, shape=(n,))

    W.reset, W.step, W.observation_space = reset, step, observation_space
    W._prefs_hidden = True
    print("Partner preference values hidden from the robot")
