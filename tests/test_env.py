import numpy as np
from sb3.env.gym_interface import make_f1tenth_env

def main():
    cfg = {
        "seed": 0,
        "timestep": 0.03,
        "lidar": {"enabled": True, "downsample": False},
        "include_velocity_in_obs": True,
        "algorithm": {"type": "ppo"},
        "env": {
            "env_id": "f1tenth_gym:f1tenth-v0",
            "map_path": "f1tenth_gym/maps/Spielberg/Spielberg_map.yaml",
            "num_agents": 1,
            "max_episode_steps": 1500,
            "render_mode": None,         
            "sensor_noise": {"lidar": 0.0, "speed": 0.0},
            "domain_randomization": False,
        },
    }

    env = make_f1tenth_env(
        config=cfg,
        n_envs=1,
        use_subproc=False,
        norm_obs=False,
        norm_reward=False,
    )

    obs = env.reset()
    print("Reset observation:", obs)
    print("Observation shape:", obs.shape)

    # 4) Sample a random action and step once
    action = env.action_space.sample()
    print("Sampled action:", action)

    batched_action = action.reshape(1, -1)   # from (2,) → (1,2)
    step_out = env.step(batched_action)
    if len(step_out) == 5:
        obs2, rew2, done2, trunc2, info2 = step_out
    else:
        obs2, rew2, done2, info2 = step_out
        trunc2 = False

    print("Next observation:", obs2)
    print("Next obs shape:", obs2.shape)
    print("Reward:", rew2)
    print("Terminated:", done2, "Truncated:", trunc2)
    print("Info after step:", info2)

    env.close()

if __name__ == "__main__":
    main()
