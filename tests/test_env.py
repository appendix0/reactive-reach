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
    env = ReachEnv("ts_qp", Config(policy_repeat=1))
    obs, _ = env.reset(seed=2)
    a = np.array([1.0, 0.0, 0.0], np.float32)
    qd, _ = env.lower_layer(a)
    obs, r, *_ = env.step(a)
    np.testing.assert_allclose(env.unscale(obs)[SL_PREV], qd, atol=1e-5)


def test_sampled_scenes_start_collision_free():
    env = ReachEnv("ts_qp")
    rng = np.random.default_rng(0)
    for _ in range(100):
        scene = sample_scene(rng, env.cfg, env.kin, env.q_lo, env.q_hi)
        env.reset(options={"scene": scene})
        assert env._robot_obstacle_contact() == 0
        assert len(scene["obstacles"]) <= 2


def test_normalised_observation_is_order_one_and_inverts():
    env, raw_env = ReachEnv("ts_qp"), ReachEnv("ts_qp", Config(normalize_obs=False))
    obs, _ = env.reset(seed=4)
    raw, _ = raw_env.reset(seed=4)
    present = np.repeat(raw[SL_OBS].reshape(-1, 8)[:, 7] > 0, 8)
    keep = np.ones(OBS_DIM, bool)
    keep[SL_OBS] = present
    np.testing.assert_allclose(env.unscale(obs)[keep], raw[keep], atol=1e-5)
    for _ in range(200):
        obs, _, term, trunc, _ = env.step(env.field_action(obs))
        assert np.abs(obs).max() < 4.0
        if term or trunc:
            break
    assert term                                   # the field still reaches the target


def test_progress_term_rewards_closing_distance():
    env = ReachEnv("ts_qp", Config(obs_count_probs=(1.0, 0.0, 0.0)))
    base = ReachEnv("ts_qp", Config(w_progress=0.0, obs_count_probs=(1.0, 0.0, 0.0)))
    o1, _ = env.reset(seed=6)
    o2, _ = base.reset(seed=6)
    a = env.field_action(o1)
    _, r1, *_ = env.step(a)
    _, r2, *_ = base.step(a)
    assert r1 > r2


def test_command_is_held_while_the_lower_layer_runs_every_tick():
    env = ReachEnv("ts_qp")
    obs, _ = env.reset(seed=8)
    _, _, _, _, info = env.step(env.field_action(obs))
    assert len(info["ticks"]) == env.cfg.policy_repeat == 4
    assert env.t == 4 and all(t["t_solve"] > 0 for t in info["ticks"])


def test_visual_model_does_not_change_the_dynamics():
    plain, visual = ReachEnv("ts_qp"), ReachEnv("ts_qp", visual=True)
    a, _ = plain.reset(seed=12)
    b, _ = visual.reset(seed=12)
    for _ in range(40):
        np.testing.assert_array_equal(a, b)
        a, *_ = plain.step(plain.field_action(a))
        b, *_ = visual.step(visual.field_action(b))


def test_success_bonus_is_paid_only_on_success_as_evaluated():
    """Reward and evaluation share one definition: held for 0.5 s with no contact in the episode."""
    cfg = Config(obs_count_probs=(1.0, 0.0, 0.0), target_speed=(0.0, 0.0))
    clean, touched = ReachEnv("ts_qp", cfg), ReachEnv("ts_qp", cfg)
    for env in (clean, touched):
        env.reset(seed=21)
    touched.stats["contact_substeps"] = 1        # as if the arm had brushed an obstacle earlier
    rewards = {}
    for name, env in (("clean", clean), ("touched", touched)):
        obs, done, last = env._obs(), False, None
        while not done:
            obs, r, term, trunc, info = env.step(env.field_action(obs))
            done, last = term or trunc, (r, info)
        rewards[name] = last
    (r_clean, i_clean), (r_touched, i_touched) = rewards["clean"], rewards["touched"]
    assert i_clean["episode_stats"]["success"] and i_touched["episode_stats"]["held"]
    assert not i_touched["episode_stats"]["success"]
    assert r_clean - r_touched == pytest.approx(clean.cfg.success_bonus, abs=1e-6)
