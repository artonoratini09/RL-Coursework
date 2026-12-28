"""
Context-Conditioned Independent Proximal Policy Optimization (CCAC).

Based on ippo_ff_nps.py.

Key features:
- Independent actor-critic parameters for each agent.
- Trainable context encoder shared by actor and critic within each agent.
- Context from the previous K observable observation-action pairs.
- PPO with GAE.
- History is stored in each transition and shuffled with its corresponding sample.
- Episode histories reset independently for each environment.
- Optional zoo loading and crossplay evaluation.
- No explicit preference parameters, reward values, or simulator diagnostics
  are supplied to the context encoder.
"""

import functools
import os
from typing import Sequence, NamedTuple, Any, Dict, Optional

import jax
import jax.numpy as jnp
import flax.linen as nn
from flax import struct
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
import optax
import distrax
import assistax
import hydra
from omegaconf import OmegaConf

from assistax.wrappers.baselines import (
    get_space_dim,
    LogEnvState,
    LogWrapper,
    LogCrossplayWrapper,
)
from assistax.wrappers.aht import (
    ZooManager,
    LoadAgentWrapper,
    LoadEvalAgentWrapper,
)


# ================================ CCAC CONFIGURATION ================================

DEFAULT_HISTORY_LENGTH = 8
DEFAULT_CONTEXT_DIM = 32
DEFAULT_CONTEXT_HIDDEN_DIM = 64


def get_ccac_dimensions(config):
    """Return CCAC dimensions, allowing optional config overrides."""
    history_length = int(
        config.get("CCAC_HISTORY_LENGTH", DEFAULT_HISTORY_LENGTH)
    )
    context_dim = int(
        config.get("CCAC_CONTEXT_DIM", DEFAULT_CONTEXT_DIM)
    )
    context_hidden_dim = int(
        config.get("CCAC_CONTEXT_HIDDEN_DIM", DEFAULT_CONTEXT_HIDDEN_DIM)
    )

    if history_length < 1:
        raise ValueError("CCAC_HISTORY_LENGTH must be at least 1.")
    if context_dim < 1 or context_hidden_dim < 1:
        raise ValueError("CCAC context dimensions must be positive.")

    return history_length, context_dim, context_hidden_dim


# ================================ NETWORK ARCHITECTURE ================================

@functools.partial(
    nn.vmap,
    in_axes=0,
    out_axes=0,
    variable_axes={"params": 0},
    split_rngs={"params": True},
    axis_name="agents",
)
class CCACActorCritic(nn.Module):
    """
    Independent actor-critic networks with a trainable context encoder.

    Each agent has its own:
      - Context encoder
      - Actor network
      - Critic network
      - Action log standard deviation

    Inputs:
      obs:         (envs, obs_dim)
      done:        (envs,)
      avail_actions: (envs, act_dim)
      history_obs: (envs, K, obs_dim)
      history_actions: (envs, K, act_dim)
      history_mask: (envs, K)

    The context is calculated exclusively from previous interactions.
    """

    config: Dict
    history_length: int
    context_dim: int
    context_hidden_dim: int

    @nn.compact
    def __call__(self, x):
        (
            obs,
            done,
            avail_actions,
            history_obs,
            history_actions,
            history_mask,
        ) = x

        if self.config["network"]["activation"] == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh

        # ===== CONTEXT ENCODER =====

        # Mask padded history entries.
        mask_obs = history_mask[..., None]
        masked_obs = history_obs * mask_obs
        masked_actions = history_actions * mask_obs

        # Flatten the fixed-length interaction history.
        flat_history_obs = jnp.reshape(
            masked_obs,
            (masked_obs.shape[0], -1),
        )
        flat_history_actions = jnp.reshape(
            masked_actions,
            (masked_actions.shape[0], -1),
        )

        # Include the validity mask so the encoder can distinguish
        # missing history from genuine zero-valued observations.
        context_input = jnp.concatenate(
            [
                flat_history_obs,
                flat_history_actions,
                history_mask,
            ],
            axis=-1,
        )

        context = nn.Dense(
            self.context_hidden_dim,
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
            name="context_dense_1",
        )(context_input)
        context = activation(context)

        context = nn.Dense(
            self.context_dim,
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
            name="context_dense_2",
        )(context)
        context = activation(context)

        # Both actor and critic receive current observation + context.
        conditioned_obs = jnp.concatenate(
            [obs, context],
            axis=-1,
        )

        # ===== ACTOR NETWORK =====

        actor_mean = nn.Dense(
            self.config["network"]["actor_hidden_dim"],
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
            name="actor_dense_1",
        )(conditioned_obs)
        actor_mean = activation(actor_mean)

        actor_mean = nn.Dense(
            self.config["network"]["actor_hidden_dim"],
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
            name="actor_dense_2",
        )(actor_mean)
        actor_mean = activation(actor_mean)

        actor_mean = nn.Dense(
            self.config["ACT_DIM"],
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
            name="actor_output",
        )(actor_mean)

        actor_log_std = self.param(
            "log_std",
            nn.initializers.zeros,
            (self.config["ACT_DIM"],),
        )

        pi = (actor_mean, jnp.exp(actor_log_std))

        # ===== CRITIC NETWORK =====

        critic = nn.Dense(
            self.config["network"]["critic_hidden_dim"],
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
            name="critic_dense_1",
        )(conditioned_obs)
        critic = activation(critic)

        critic = nn.Dense(
            self.config["network"]["critic_hidden_dim"],
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
            name="critic_dense_2",
        )(critic)
        critic = activation(critic)

        critic = nn.Dense(
            1,
            kernel_init=orthogonal(1.0),
            bias_init=constant(0.0),
            name="critic_output",
        )(critic)

        return pi, jnp.squeeze(critic, axis=-1)


# ================================ DATA STRUCTURES ================================

class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: Any
    avail_actions: jnp.ndarray

    # History at the time the action was selected.
    history_obs: jnp.ndarray
    history_actions: jnp.ndarray
    history_mask: jnp.ndarray


class RunnerState(NamedTuple):
    train_state: TrainState
    env_state: LogEnvState
    last_obs: Dict[str, jnp.ndarray]
    last_done: jnp.ndarray
    update_step: int
    rng: jnp.ndarray
    ag_idx: Optional[int] = None
    prev_contact_force: Optional[jnp.ndarray] = None

    # Shape:
    # history_obs:     (agents, envs, K, obs_dim)
    # history_actions: (agents, envs, K, act_dim)
    # history_mask:    (agents, envs, K)
    history_obs: Optional[jnp.ndarray] = None
    history_actions: Optional[jnp.ndarray] = None
    history_mask: Optional[jnp.ndarray] = None


class UpdateState(NamedTuple):
    train_state: TrainState
    traj_batch: Transition
    advantages: jnp.ndarray
    targets: jnp.ndarray
    rng: jnp.ndarray


class UpdateBatch(NamedTuple):
    traj_batch: Transition
    advantages: jnp.ndarray
    targets: jnp.ndarray


class EvalInfo(NamedTuple):
    env_state: Optional[LogEnvState]
    done: Optional[jnp.ndarray]
    action: Optional[jnp.ndarray]
    value: Optional[jnp.ndarray]
    reward: Optional[jnp.ndarray]
    log_prob: Optional[jnp.ndarray]
    obs: Optional[jnp.ndarray]
    info: Optional[jnp.ndarray]
    avail_actions: Optional[jnp.ndarray]
    ag_idx: Optional[jnp.ndarray]
    env_metrics: Optional[Dict[str, jnp.ndarray]]


@struct.dataclass
class EvalInfoLogConfig:
    env_state: bool = True
    done: bool = True
    action: bool = True
    value: bool = True
    reward: bool = True
    log_prob: bool = True
    obs: bool = True
    info: bool = True
    avail_actions: bool = True
    env_metrics: bool = True


# ================================ UTILITY FUNCTIONS ================================

def batchify(qty: Dict[str, jnp.ndarray], agents: Sequence[str]):
    return jnp.stack(tuple(qty[a] for a in agents))


def unbatchify(qty: jnp.ndarray, agents: Sequence[str]):
    return dict(zip(agents, qty))


def initialise_history(num_agents, num_envs, history_length, obs_dim, act_dim):
    """Create empty per-agent, per-environment interaction histories."""
    history_obs = jnp.zeros(
        (num_agents, num_envs, history_length, obs_dim),
        dtype=jnp.float32,
    )
    history_actions = jnp.zeros(
        (num_agents, num_envs, history_length, act_dim),
        dtype=jnp.float32,
    )
    history_mask = jnp.zeros(
        (num_agents, num_envs, history_length),
        dtype=jnp.float32,
    )
    return history_obs, history_actions, history_mask


def append_history(
    history_obs,
    history_actions,
    history_mask,
    obs,
    action,
    done,
):
    """
    Append the interaction (obs_t, action_t) to history.

    The action is appended after it has been selected. Therefore it is
    available to the policy only at the next timestep.

    Histories are reset independently for terminated environments.
    """
    next_obs = jnp.concatenate(
        [history_obs[:, :, 1:, :], obs[:, :, None, :]],
        axis=2,
    )
    next_actions = jnp.concatenate(
        [history_actions[:, :, 1:, :], action[:, :, None, :]],
        axis=2,
    )
    next_mask = jnp.concatenate(
        [
            history_mask[:, :, 1:],
            jnp.ones_like(history_mask[:, :, :1]),
        ],
        axis=2,
    )

    # done has shape (agents, envs).
    reset_mask = done[..., None, None]

    next_obs = jnp.where(reset_mask, jnp.zeros_like(next_obs), next_obs)
    next_actions = jnp.where(
        reset_mask,
        jnp.zeros_like(next_actions),
        next_actions,
    )
    next_mask = jnp.where(
        done[..., None],
        jnp.zeros_like(next_mask),
        next_mask,
    )

    return next_obs, next_actions, next_mask


def build_network_input(
    obs,
    done,
    avail_actions,
    history_obs,
    history_actions,
    history_mask,
):
    return (
        obs,
        done,
        avail_actions,
        history_obs,
        history_actions,
        history_mask,
    )


# ================================ TRAINING FUNCTION ================================

def make_train(
    config,
    save_train_state=False,
    load_zoo=False,
    dynamic_preferences=False,
):
    """
    Create a CCAC training function.

    The original IPPO training interface is retained.

    Important difference from the original dynamic-preference
    implementation: explicit preference values are never appended to
    the CCAC policy observation. If dynamic_preferences is enabled,
    the preference reward calculation can still be used, but the
    context encoder does not receive the preference vector.
    """

    history_length, context_dim, context_hidden_dim = (
        get_ccac_dimensions(config)
    )

    # ===== ENVIRONMENT SETUP =====

    if dynamic_preferences:
        env_kwargs = {
            k: v
            for k, v in config["ENV_KWARGS"].items()
            if k != "preference_rewards"
        }
    else:
        env_kwargs = config["ENV_KWARGS"]

    if load_zoo:
        zoo = ZooManager(config["ZOO_PATH"])
        env = assistax.make(config["ENV_NAME"], **env_kwargs)
        env = LoadAgentWrapper.load_from_zoo(env, zoo, load_zoo)
    else:
        env = assistax.make(config["ENV_NAME"], **env_kwargs)

    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"]
        // config["NUM_STEPS"]
        // config["NUM_ENVS"]
    )

    # Deliberately do not add the seven explicit preference values.
    config["OBS_DIM"] = get_space_dim(
        env.observation_space(env.agents[0])
    )
    config["ACT_DIM"] = get_space_dim(
        env.action_space(env.agents[0])
    )

    env = LogWrapper(env, replace_info=True)

    print(f"Num updates: {config['NUM_UPDATES']}")
    print(f"Env: {config['ENV_NAME']}")
    print(f"CCAC history length: {history_length}")
    print(f"CCAC context dimension: {context_dim}")

    def linear_schedule(initial_lr):
        def _linear_schedule(count):
            frac = (
                1.0
                - (
                    count
                    // (
                        config["NUM_MINIBATCHES"]
                        * config["UPDATE_EPOCHS"]
                    )
                )
                / config["NUM_UPDATES"]
            )
            return initial_lr * frac

        return _linear_schedule

    def train(rng, lr, ent_coef, clip_eps, pref_weights=None):

        # ===== NETWORK INITIALISATION =====

        network = CCACActorCritic(
            config=config,
            history_length=history_length,
            context_dim=context_dim,
            context_hidden_dim=context_hidden_dim,
        )

        rng, network_rng = jax.random.split(rng)

        init_x = (
            jnp.zeros((env.num_agents, 1, config["OBS_DIM"])),
            jnp.zeros((env.num_agents, 1)),
            jnp.zeros((env.num_agents, 1, config["ACT_DIM"])),
            jnp.zeros(
                (
                    env.num_agents,
                    1,
                    history_length,
                    config["OBS_DIM"],
                )
            ),
            jnp.zeros(
                (
                    env.num_agents,
                    1,
                    history_length,
                    config["ACT_DIM"],
                )
            ),
            jnp.zeros((env.num_agents, 1, history_length)),
        )

        network_params = network.init(network_rng, init_x)

        # ===== OPTIMISER =====

        if config["ANNEAL_LR"]:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(
                    learning_rate=linear_schedule(lr),
                    eps=config["ADAM_EPS"],
                ),
            )
        else:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(lr, eps=config["ADAM_EPS"]),
            )

        if config["SCALE_CLIP_EPS"]:
            clip_eps /= env.num_agents

        if config["RATIO_CLIP_EPS"]:
            clip_eps_min = 1.0 - clip_eps
            clip_eps_max = 1.0 / (1.0 - clip_eps)
        else:
            clip_eps_min = 1.0 - clip_eps
            clip_eps_max = 1.0 + clip_eps

        train_state = TrainState.create(
            apply_fn=network.apply,
            params=network_params,
            tx=tx,
        )

        # ===== ENVIRONMENT INITIALISATION =====

        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])

        obsv, env_state = jax.vmap(env.reset)(reset_rng)

        init_dones = jnp.zeros(
            (env.num_agents, config["NUM_ENVS"]),
            dtype=bool,
        )

        # Keep the original optional reward calculation.
        # No preference vector is appended to observations.
        if dynamic_preferences and pref_weights is not None:
            from assistax.wrappers.training import compute_preference_reward

        init_prev_cf = (
            jnp.zeros((config["NUM_ENVS"],))
            if dynamic_preferences
            else None
        )

        history_obs, history_actions, history_mask = initialise_history(
            env.num_agents,
            config["NUM_ENVS"],
            history_length,
            config["OBS_DIM"],
            config["ACT_DIM"],
        )

        # ===== MAIN TRAINING LOOP =====

        def _update_step(runner_state, unused):

            # ----- TRAJECTORY COLLECTION -----

            def _env_step(runner_state, unused):

                rng = runner_state.rng

                obs_batch = batchify(
                    runner_state.last_obs,
                    env.agents,
                )

                avail_actions = jax.vmap(
                    env.get_avail_actions
                )(runner_state.env_state.env_state)

                avail_actions = jax.lax.stop_gradient(
                    batchify(avail_actions, env.agents)
                )

                # The network sees history up to t-1 only.
                ac_in = build_network_input(
                    obs_batch,
                    runner_state.last_done,
                    avail_actions,
                    runner_state.history_obs,
                    runner_state.history_actions,
                    runner_state.history_mask,
                )

                (actor_mean, actor_std), value = (
                    runner_state.train_state.apply_fn(
                        runner_state.train_state.params,
                        ac_in,
                    )
                )

                actor_std = jnp.expand_dims(actor_std, axis=1)
                pi = distrax.MultivariateNormalDiag(
                    actor_mean,
                    actor_std,
                )

                rng, act_rng = jax.random.split(rng)
                action, log_prob = pi.sample_and_log_prob(
                    seed=act_rng
                )

                env_act = unbatchify(action, env.agents)

                # ----- ENVIRONMENT STEP -----

                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(
                    _rng,
                    config["NUM_ENVS"],
                )

                obsv, env_state, reward, done, info = jax.vmap(
                    env.step
                )(
                    rng_step,
                    runner_state.env_state,
                    env_act,
                )

                # ----- OPTIONAL PREFERENCE REWARD -----

                new_prev_cf = runner_state.prev_contact_force

                if dynamic_preferences and pref_weights is not None:

                    brax_info = env_state.env_state.info
                    var_names = config["ENV_KWARGS"][
                        "preference_rewards"
                    ]["variable_names"]

                    pref_reward, new_cf, _ = compute_preference_reward(
                        speed=brax_info[var_names["speed"]],
                        force=brax_info[var_names["force"]],
                        prev_contact_force=(
                            runner_state.prev_contact_force
                        ),
                        **pref_weights,
                    )

                    new_prev_cf = jnp.where(
                        done["__all__"],
                        jnp.zeros_like(new_cf),
                        new_cf,
                    )

                    reward = {
                        agent: reward[agent] + pref_reward
                        for agent in reward
                    }

                # ----- STORE TRANSITION -----

                done_batch = batchify(done, env.agents)

                info = jax.tree_util.tree_map(
                    lambda x: x.swapaxes(0, 1),
                    info,
                )

                transition = Transition(
                    done=done_batch,
                    action=action,
                    value=value,
                    reward=batchify(reward, env.agents),
                    log_prob=log_prob,
                    obs=obs_batch,
                    info=info,
                    avail_actions=avail_actions,

                    # Store the actual history used for this action.
                    history_obs=runner_state.history_obs,
                    history_actions=runner_state.history_actions,
                    history_mask=runner_state.history_mask,
                )

                # Append (obs_t, action_t) for use at t+1.
                next_history_obs, next_history_actions, next_history_mask = (
                    append_history(
                        runner_state.history_obs,
                        runner_state.history_actions,
                        runner_state.history_mask,
                        obs_batch,
                        action,
                        done_batch,
                    )
                )

                runner_state = RunnerState(
                    train_state=runner_state.train_state,
                    env_state=env_state,
                    last_obs=obsv,
                    last_done=done_batch,
                    update_step=runner_state.update_step,
                    rng=rng,
                    prev_contact_force=new_prev_cf,
                    history_obs=next_history_obs,
                    history_actions=next_history_actions,
                    history_mask=next_history_mask,
                )

                return runner_state, transition

            runner_state, traj_batch = jax.lax.scan(
                _env_step,
                runner_state,
                None,
                config["NUM_STEPS"],
            )

            # ----- BOOTSTRAP VALUE -----

            last_obs_batch = batchify(
                runner_state.last_obs,
                env.agents,
            )

            bootstrap_avail_actions = jnp.ones(
                (
                    env.num_agents,
                    config["NUM_ENVS"],
                    config["ACT_DIM"],
                ),
                dtype=jnp.uint8,
            )

            bootstrap_input = build_network_input(
                last_obs_batch,
                runner_state.last_done,
                bootstrap_avail_actions,
                runner_state.history_obs,
                runner_state.history_actions,
                runner_state.history_mask,
            )

            _, last_val = runner_state.train_state.apply_fn(
                runner_state.train_state.params,
                bootstrap_input,
            )

            # ----- GENERALIZED ADVANTAGE ESTIMATION -----

            def _calculate_gae(traj_batch, last_val):

                def _get_advantages(gae_and_next_value, transition):

                    gae, next_value = gae_and_next_value

                    done = transition.done
                    value = transition.value
                    reward = transition.reward

                    delta = (
                        reward
                        + config["GAMMA"] * next_value * (1 - done)
                        - value
                    )

                    gae = (
                        delta
                        + config["GAMMA"]
                        * config["GAE_LAMBDA"]
                        * (1 - done)
                        * gae
                    )

                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val),
                    traj_batch,
                    reverse=True,
                    unroll=config["ADVANTAGE_UNROLL_DEPTH"],
                )

                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(
                traj_batch,
                last_val,
            )

            # ----- PPO UPDATE -----

            def _update_epoch(update_state, unused):

                def _update_minbatch(train_state, batch_info):

                    def _loss_fn(params, traj_batch, gae, targets):

                        ac_in = build_network_input(
                            traj_batch.obs,
                            traj_batch.done,
                            traj_batch.avail_actions,
                            traj_batch.history_obs,
                            traj_batch.history_actions,
                            traj_batch.history_mask,
                        )

                        (actor_mean, actor_std), value = (
                            train_state.apply_fn(params, ac_in)
                        )

                        actor_std = jnp.expand_dims(
                            actor_std,
                            axis=1,
                        )

                        pi = distrax.MultivariateNormalDiag(
                            actor_mean,
                            actor_std,
                        )

                        log_prob = pi.log_prob(traj_batch.action)

                        # Value loss.
                        value_losses = jnp.square(value - targets)
                        value_loss = 0.5 * value_losses.mean(axis=-1)

                        # PPO clipped policy objective.
                        logratio = log_prob - traj_batch.log_prob
                        ratio = jnp.exp(logratio)

                        gae = (
                            (gae - gae.mean(axis=-1, keepdims=True))
                            / (gae.std(axis=-1, keepdims=True) + 1e-8)
                        )

                        loss_actor1 = ratio * gae
                        loss_actor2 = (
                            jnp.clip(
                                ratio,
                                clip_eps_min,
                                clip_eps_max,
                            )
                            * gae
                        )

                        loss_actor = -jnp.minimum(
                            loss_actor1,
                            loss_actor2,
                        )
                        loss_actor = loss_actor.mean(axis=-1)

                        entropy = pi.entropy().mean(axis=-1)

                        approx_kl = (
                            (ratio - 1) - logratio
                        ).mean(axis=-1)

                        clip_frac_min = jnp.mean(
                            ratio < clip_eps_min,
                            axis=-1,
                        )
                        clip_frac_max = jnp.mean(
                            ratio > clip_eps_max,
                            axis=-1,
                        )

                        total_loss = (
                            loss_actor.sum()
                            + config["VF_COEF"] * value_loss.sum()
                            - ent_coef * entropy.sum()
                        )

                        return total_loss, (
                            value_loss,
                            loss_actor,
                            entropy,
                            approx_kl,
                            clip_frac_min,
                            clip_frac_max,
                        )

                    grad_fn = jax.value_and_grad(
                        _loss_fn,
                        has_aux=True,
                    )

                    total_loss, grads = grad_fn(
                        train_state.params,
                        batch_info.traj_batch,
                        batch_info.advantages,
                        batch_info.targets,
                    )

                    train_state = train_state.apply_gradients(
                        grads=grads
                    )

                    loss_info = {
                        "total_loss": total_loss[0],
                        "actor_loss": total_loss[1][1],
                        "critic_loss": total_loss[1][0],
                        "entropy": total_loss[1][2],
                        "approx_kl": total_loss[1][3],
                        "clip_frac_min": total_loss[1][4],
                        "clip_frac_max": total_loss[1][5],
                    }

                    return train_state, loss_info

                # ----- MINIBATCH CONSTRUCTION -----

                batch_size = (
                    config["NUM_STEPS"] * config["NUM_ENVS"]
                )
                minibatch_size = (
                    batch_size // config["NUM_MINIBATCHES"]
                )

                assert (
                    batch_size % minibatch_size == 0
                ), "Batch size must be divisible by minibatch size."

                batch = UpdateBatch(
                    traj_batch=update_state.traj_batch,
                    advantages=update_state.advantages,
                    targets=update_state.targets,
                )

                rng = update_state.rng
                rng, _rng = jax.random.split(rng)

                permutation = jax.random.permutation(
                    _rng,
                    batch_size,
                )

                # (step, agent, env, ...) -> (step, env, agent, ...)
                batch = jax.tree_util.tree_map(
                    lambda x: x.swapaxes(1, 2),
                    batch,
                )

                # Flatten step and environment dimensions.
                # Fortran order preserves the original time/environment
                # sample correspondence used by the source implementation.
                batch = jax.tree_util.tree_map(
                    lambda x: x.reshape(
                        (batch_size, *x.shape[2:]),
                        order="F",
                    ),
                    batch,
                )

                shuffled_batch = jax.tree_util.tree_map(
                    lambda x: jnp.take(
                        x,
                        permutation,
                        axis=0,
                    ),
                    batch,
                )

                minibatches = jax.tree_util.tree_map(
                    lambda x: jnp.reshape(
                        x,
                        (
                            config["NUM_MINIBATCHES"],
                            -1,
                            *x.shape[1:],
                        ),
                    ),
                    shuffled_batch,
                )

                # (minibatch, sample, agent, ...)
                # -> (minibatch, agent, sample, ...)
                minibatches = jax.tree_util.tree_map(
                    lambda x: x.swapaxes(1, 2),
                    minibatches,
                )

                train_state, loss_info = jax.lax.scan(
                    _update_minbatch,
                    update_state.train_state,
                    minibatches,
                )

                update_state = UpdateState(
                    train_state=train_state,
                    traj_batch=update_state.traj_batch,
                    advantages=update_state.advantages,
                    targets=update_state.targets,
                    rng=rng,
                )

                return update_state, loss_info

            runner_rng, update_rng = jax.random.split(
                runner_state.rng
            )

            update_state = UpdateState(
                train_state=runner_state.train_state,
                traj_batch=traj_batch,
                advantages=advantages,
                targets=targets,
                rng=update_rng,
            )

            update_state, loss_info = jax.lax.scan(
                _update_epoch,
                update_state,
                None,
                config["UPDATE_EPOCHS"],
            )

            # ----- METRICS -----

            update_step = runner_state.update_step + 1

            metric = traj_batch.info
            metric = jax.tree_util.tree_map(
                lambda x: x.mean(axis=(0, 2)),
                metric,
            )

            loss_info = jax.tree_util.tree_map(
                lambda x: x.mean(axis=(0, 1)),
                loss_info,
            )

            metric = {
                **metric,
                **loss_info,
                "update_step": update_step,
                "env_step": (
                    update_step
                    * config["NUM_STEPS"]
                    * config["NUM_ENVS"]
                ),
            }

            if save_train_state:
                metric.update(
                    {"train_state": update_state.train_state}
                )

            runner_state = RunnerState(
                train_state=update_state.train_state,
                env_state=runner_state.env_state,
                last_obs=runner_state.last_obs,
                last_done=runner_state.last_done,
                update_step=update_step,
                rng=runner_rng,
                prev_contact_force=runner_state.prev_contact_force,
                history_obs=runner_state.history_obs,
                history_actions=runner_state.history_actions,
                history_mask=runner_state.history_mask,
            )

            return runner_state, metric

        # ===== INITIALISE RUNNER =====

        rng, _rng = jax.random.split(rng)

        runner_state = RunnerState(
            train_state=train_state,
            env_state=env_state,
            last_obs=obsv,
            last_done=init_dones,
            update_step=0,
            rng=_rng,
            prev_contact_force=init_prev_cf,
            history_obs=history_obs,
            history_actions=history_actions,
            history_mask=history_mask,
        )

        # ===== EXECUTE TRAINING =====

        runner_state, metric = jax.lax.scan(
            _update_step,
            runner_state,
            None,
            config["NUM_UPDATES"],
        )

        return {
            "runner_state": runner_state,
            "metrics": metric,
        }

    return train


# ================================ EVALUATION FUNCTION ================================

def make_evaluation(config, load_zoo=False, crossplay=False):
    """
    Create an evaluation function for CCAC.

    Evaluation starts with empty interaction histories. Histories are
    updated online during each episode and reset between episodes.
    """

    history_length, context_dim, context_hidden_dim = (
        get_ccac_dimensions(config)
    )

    if load_zoo:
        zoo = ZooManager(config["ZOO_PATH"])
        env = assistax.make(
            config["ENV_NAME"],
            **config["ENV_KWARGS"],
        )

        if crossplay:
            env = LoadEvalAgentWrapper.load_from_zoo(
                env,
                zoo,
                load_zoo,
            )
        else:
            env = LoadAgentWrapper.load_from_zoo(
                env,
                zoo,
                load_zoo,
            )
    else:
        env = assistax.make(
            config["ENV_NAME"],
            **config["ENV_KWARGS"],
        )

    config["OBS_DIM"] = int(
        get_space_dim(env.observation_space(env.agents[0]))
    )
    config["ACT_DIM"] = int(
        get_space_dim(env.action_space(env.agents[0]))
    )

    if crossplay:
        env = LogCrossplayWrapper(
            env,
            replace_info=True,
            crossplay_info=crossplay,
        )
    else:
        env = LogWrapper(env, replace_info=True)

    max_steps = env.episode_length

    def run_evaluation(
        rngs,
        train_state,
        log_eval_info=EvalInfoLogConfig(),
    ):

        if crossplay:
            rng_reset, rng_env = jax.random.split(rngs[0])
        else:
            rng_reset, rng_env = jax.random.split(rngs)

        rngs_reset = jax.random.split(
            rng_reset,
            config["NUM_EVAL_EPISODES"],
        )

        init_dones = jnp.zeros(
            (
                env.num_agents,
                config["NUM_EVAL_EPISODES"],
            ),
            dtype=bool,
        )

        init_history = initialise_history(
            env.num_agents,
            config["NUM_EVAL_EPISODES"],
            history_length,
            config["OBS_DIM"],
            config["ACT_DIM"],
        )

        # ----- INITIAL EVALUATION RESET -----

        if crossplay:
            init_obsv, init_env_state = jax.vmap(
                env.reset,
                in_axes=(0, None),
            )(rngs_reset, None)

            init_runner_state = RunnerState(
                train_state=train_state,
                env_state=init_env_state,
                last_obs=init_obsv,
                last_done=init_dones,
                update_step=0,
                rng=rng_env,
                ag_idx=init_env_state.env_state.ag_idx,
                history_obs=init_history[0],
                history_actions=init_history[1],
                history_mask=init_history[2],
            )
        else:
            init_obsv, init_env_state = jax.vmap(
                env.reset
            )(rngs_reset)

            init_runner_state = RunnerState(
                train_state=train_state,
                env_state=init_env_state,
                last_obs=init_obsv,
                last_done=init_dones,
                update_step=0,
                rng=rng_env,
                history_obs=init_history[0],
                history_actions=init_history[1],
                history_mask=init_history[2],
            )

        # ----- RUN ONE EVALUATION EPISODE BATCH -----

        def _run_episode(runner_state, episode_rng):

            rng_reset, rng_env = jax.random.split(episode_rng)

            rngs_reset = jax.random.split(
                rng_reset,
                config["NUM_EVAL_EPISODES"],
            )

            init_dones = jnp.zeros(
                (
                    env.num_agents,
                    config["NUM_EVAL_EPISODES"],
                ),
                dtype=bool,
            )

            # Reset the environment and interaction history.
            if crossplay:
                obsv, env_state = jax.vmap(
                    env.reset,
                    in_axes=(0, None),
                )(rngs_reset, runner_state.ag_idx)

                ag_idx = env_state.env_state.ag_idx
            else:
                obsv, env_state = jax.vmap(
                    env.reset
                )(rngs_reset)

                ag_idx = None

            empty_history = initialise_history(
                env.num_agents,
                config["NUM_EVAL_EPISODES"],
                history_length,
                config["OBS_DIM"],
                config["ACT_DIM"],
            )

            runner_state = RunnerState(
                train_state=runner_state.train_state,
                env_state=env_state,
                last_obs=obsv,
                last_done=init_dones,
                update_step=runner_state.update_step,
                rng=rng_env,
                ag_idx=ag_idx,
                history_obs=empty_history[0],
                history_actions=empty_history[1],
                history_mask=empty_history[2],
            )

            # ----- EVALUATION ENVIRONMENT STEP -----

            def _env_step(runner_state, unused):

                rng = runner_state.rng

                obs_batch = batchify(
                    runner_state.last_obs,
                    env.agents,
                )

                avail_actions = jax.vmap(
                    env.get_avail_actions
                )(runner_state.env_state.env_state)

                avail_actions = jax.lax.stop_gradient(
                    batchify(avail_actions, env.agents)
                )

                ac_in = build_network_input(
                    obs_batch,
                    runner_state.last_done,
                    avail_actions,
                    runner_state.history_obs,
                    runner_state.history_actions,
                    runner_state.history_mask,
                )

                (actor_mean, actor_std), value = (
                    runner_state.train_state.apply_fn(
                        runner_state.train_state.params,
                        ac_in,
                    )
                )

                actor_std = jnp.expand_dims(actor_std, axis=1)

                pi = distrax.MultivariateNormalDiag(
                    actor_mean,
                    actor_std,
                )

                rng, act_rng = jax.random.split(rng)

                action, log_prob = pi.sample_and_log_prob(
                    seed=act_rng
                )

                env_act = unbatchify(action, env.agents)

                # Environment step.
                rng, _rng = jax.random.split(rng)

                rng_step = jax.random.split(
                    _rng,
                    config["NUM_EVAL_EPISODES"],
                )

                obsv, env_state, reward, done, info = jax.vmap(
                    env.step
                )(
                    rng_step,
                    runner_state.env_state,
                    env_act,
                )

                done_batch = batchify(done, env.agents)

                info = jax.tree_util.tree_map(
                    lambda x: x.swapaxes(0, 1),
                    info,
                )

                eval_info = EvalInfo(
                    env_state=(
                        env_state
                        if log_eval_info.env_state
                        else None
                    ),
                    done=(
                        done
                        if log_eval_info.done
                        else None
                    ),
                    action=(
                        action
                        if log_eval_info.action
                        else None
                    ),
                    value=(
                        value
                        if log_eval_info.value
                        else None
                    ),
                    reward=(
                        reward
                        if log_eval_info.reward
                        else None
                    ),
                    log_prob=(
                        log_prob
                        if log_eval_info.log_prob
                        else None
                    ),
                    obs=(
                        obs_batch
                        if log_eval_info.obs
                        else None
                    ),
                    info=(
                        info
                        if log_eval_info.info
                        else None
                    ),
                    avail_actions=(
                        avail_actions
                        if log_eval_info.avail_actions
                        else None
                    ),
                    ag_idx=(
                        runner_state.ag_idx
                        if crossplay
                        else None
                    ),
                    env_metrics=(
                        env_state.env_state.metrics
                        if log_eval_info.env_metrics
                        else None
                    ),
                )

                next_history = append_history(
                    runner_state.history_obs,
                    runner_state.history_actions,
                    runner_state.history_mask,
                    obs_batch,
                    action,
                    done_batch,
                )

                runner_state = RunnerState(
                    train_state=runner_state.train_state,
                    env_state=env_state,
                    last_obs=obsv,
                    last_done=done_batch,
                    update_step=runner_state.update_step,
                    rng=rng,
                    ag_idx=(
                        runner_state.ag_idx
                        if crossplay
                        else None
                    ),
                    history_obs=next_history[0],
                    history_actions=next_history[1],
                    history_mask=next_history[2],
                )

                return runner_state, eval_info

            runner_state, episode_eval_info = jax.lax.scan(
                _env_step,
                runner_state,
                None,
                max_steps,
            )

            return runner_state, episode_eval_info

        # ----- EVALUATION EXECUTION -----

        if crossplay:
            runner_state, all_episode_eval_infos = jax.lax.scan(
                _run_episode,
                init_runner_state,
                rngs,
            )
        else:
            runner_state, all_episode_eval_infos = _run_episode(
                init_runner_state,
                rngs,
            )

        return all_episode_eval_infos

    return env, run_evaluation
