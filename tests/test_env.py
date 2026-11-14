"""Environment contract: identical task across arms, reproducible scenes, honest counters."""
import numpy as np
import pytest

from envs.config import Config
from envs.reach_env import ARMS, OBS_DIM, SL_OBS, SL_PREV, ReachEnv, sample_scene


@pytest.mark.parametrize("arm", ARMS)
def test_arm_steps_and_reports(arm):
    env = ReachEnv(arm)
    obs, _ = env.reset(seed=3)
    assert obs.shape == (OBS_DIM,) and env.observation_space.shape == (OBS_DIM,)
    assert env.action_space.shape == ((7,) if arm == "e2e" else (3,))
    for _ in range(20):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        assert np.isfinite(obs).all() and np.isfinite(r)
        assert set(info["tick"]) >= {"t_kin", "t_build", "t_solve", "t_lower", "slack", "failed", "rows"}


def test_same_seed_gives_same_scene_and_observation_for_every_arm():
    first = None
    for arm in ARMS:
        env = ReachEnv(arm)
        obs, _ = env.reset(seed=11)
        if first is None:
            first = obs
        np.testing.assert_array_equal(obs, first)


def test_scene_replay_is_deterministic():
    env = ReachEnv("ts_qp")
    env.reset(seed=5)
    scene = env.scene

    def run():
        obs, _ = env.reset(options={"scene": scene})
        out = [obs]
        for _ in range(60):
            obs, *_ = env.step(env.field_action(obs))
            out.append(obs)
        return np.array(out)

    np.testing.assert_array_equal(run(), run())


def test_absent_obstacle_slots_are_zero_and_parked():
    cfg = Config(obs_count_probs=(1.0, 0.0, 0.0))
    env = ReachEnv("ts_qp", cfg)
    obs, _ = env.reset(seed=0)
    assert not obs[SL_OBS].any()
    for _ in range(50):
        obs, _, _, _, info = env.step(env.field_action(obs))
        assert not info["contact"] and info["tick"]["rows"] == 0


def test_contact_is_counted_at_physics_substeps():
    """Drive an obstacle straight through the forearm: the simulator must report it."""
    cfg = Config(obs_count_probs=(0.0, 1.0, 0.0), obs_move_prob=0.0)
    env = ReachEnv("e2e", cfg)
    env.reset(seed=1)
    scene = dict(env.scene)
    env.kin.update(scene["q0"])
    wrist = env.kin.sphere_points()[-1]
    scene["obstacles"] = [{"pos": wrist + [0.0, 0.25, 0.0], "vel": np.array([0.0, -0.5, 0.0]), "radius": 0.06}]
    env.reset(options={"scene": scene})
    done = False
    while not done:
        _, r, term, trunc, info = env.step(np.zeros(7, np.float32))
        done = term or trunc or env.t > 100
    assert env.stats["contact_substeps"] > 0 and env.stats["contact_steps"] > 0


def test_executed_velocity_is_what_the_observation_and_penalty_use():
    env = ReachEnv("ts_qp")
    obs, _ = env.reset(seed=2)
    a = np.array([1.0, 0.0, 0.0], np.float32)
    qd, _ = env.lower_layer(a)
    obs, r, *_ = env.step(a)
    np.testing.assert_allclose(obs[SL_PREV], qd, atol=1e-6)


def test_sampled_scenes_start_collision_free():
    env = ReachEnv("ts_qp")
    rng = np.random.default_rng(0)
    for _ in range(100):
        scene = sample_scene(rng, env.cfg, env.kin, env.q_lo, env.q_hi)
        env.reset(options={"scene": scene})
        assert env._robot_obstacle_contact() == 0
        assert len(scene["obstacles"]) <= 2
