# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import gymnasium as gym
import numpy as np
import pytest

from mbrl.util import create_handler_from_str


def _freeze_dmcontrol_gym_env(env_name: str):
    handler = create_handler_from_str(env_name)
    env = handler.make_env_from_str(env_name)
    env.reset(seed=0)

    seen_obses = []
    seen_rewards = []
    actions = []
    num_steps = 100

    with handler.freeze(env):
        for _ in range(num_steps):
            action = env.action_space.sample()
            next_obs, reward, terminated, truncated, _ = env.step(action)
            seen_obses.append(next_obs)
            seen_rewards.append(reward)
            actions.append(action)
            if terminated or truncated:
                break

    for a in actions:
        next_obs, reward, _, _, _ = env.step(a)
        ref_obs = seen_obses.pop(0)
        ref_reward = seen_rewards.pop(0)
        np.testing.assert_array_almost_equal(next_obs, ref_obs)
        assert reward == pytest.approx(ref_reward)


def _get_and_set_state(env_name):
    """ Test that state getter and setter can run without error """
    handler = create_handler_from_str(env_name)
    env = handler.make_env_from_str(env_name)
    env.reset()
    state = handler.get_current_state(env)
    handler.set_env_state(state, env)
    # test if we can restore the state multiple times
    handler.set_env_state(state, env)


def _transfer_state(env_name):
    """ Test that states can be transferred between envs """
    handler = create_handler_from_str(env_name)
    env1 = handler.make_env_from_str(env_name)
    env1.reset()
    state = handler.get_current_state(env1)
    env2 = handler.make_env_from_str(env_name)
    env2.reset()
    handler.set_env_state(state, env2)


def test_freeze():
    _freeze_dmcontrol_gym_env("dmcontrol___walker--walk")
    _freeze_dmcontrol_gym_env("dmcontrol___ball_in_cup--catch")


def test_get_and_set_state():
    _get_and_set_state("dmcontrol___walker--walk")
    _get_and_set_state("dmcontrol___ball_in_cup--catch")


def test_transfer_state():
    _transfer_state("dmcontrol___walker--walk")
    _transfer_state("dmcontrol___ball_in_cup--catch")


@pytest.mark.parametrize(
    "env_name", ["dmcontrol___walker--walk", "dmcontrol___ball_in_cup--catch"]
)
def test_set_env_state_restores_physics_and_step_counters(env_name):
    """ Test that a restored state brings back the physics and both step counters """
    handler = create_handler_from_str(env_name)
    env = handler.make_env_from_str(env_name)
    env.reset(seed=0)
    for _ in range(3):
        env.step(env.action_space.sample())
    physics_state, elapsed_steps, step_count = handler.get_current_state(env)
    assert elapsed_steps == 3
    for _ in range(5):
        env.step(env.action_space.sample())

    handler.set_env_state((physics_state, elapsed_steps, step_count), env)

    restored_physics, restored_elapsed, restored_count = handler.get_current_state(env)
    np.testing.assert_array_equal(restored_physics, physics_state)
    assert restored_elapsed == elapsed_steps
    assert restored_count == step_count
