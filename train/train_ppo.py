import os
import sys
import yaml
import random
import numpy as np
import torch
import torch.nn as nn
import argparse
import wandb
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import VecNormalize

from sb3.env.gym_interface import make_f1tenth_env
from sb3.custom_policy import CustomRecurrentPolicy
from stable_baselines3.common.vec_env import VecNormalize, VecMonitor  # add VecMonitor
try:
    import gymnasium as gym
except ImportError:
    import gym

class WandbCallback(BaseCallback):
    """Log train‐episode stats to WandB."""
    def _on_step(self) -> bool:
        # infos is a list of length n_envs; each may contain "episode"
        for info in self.locals.get("infos", []):
            ep = info.get("episode")
            if ep:
                wandb.log({
                    "train/episode_reward": ep["r"],
                    "train/episode_length": ep["l"],
                }, step=self.num_timesteps)
        return True

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def create_result_dir(name: str):
    path = os.path.join("results", name)
    os.makedirs(path, exist_ok=True)
    return path

def main(config_path, override_policy_type=None, override_exp_name=None):
    # 1) load config
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # optional overrides
    if override_policy_type:
        cfg["policy_type"] = override_policy_type
        print(f"Overriding policy_type to: {override_policy_type}")
    if override_exp_name:
        cfg["experiment_name"] = override_exp_name
        print(f"Overriding experiment_name to: {override_exp_name}")

    # 2) init wandb
    run = wandb.init(
        project="f1tenth_rl",
        name=cfg.get("experiment_name", "f1tenth_ppo"),
        config=cfg
    )

    # 3) seed
    seed_everything(cfg.get("seed", 0))

    # 4) save a copy of config
    results_dir = create_result_dir(cfg["experiment_name"])
    with open(os.path.join(results_dir, "config.yaml"), "w") as out:
        yaml.safe_dump(cfg, out)

    # 5) build the vec‐env
    env = make_f1tenth_env(
        cfg,
        n_envs=cfg["env"].get("n_envs", 1),
        use_subproc=cfg["env"].get("use_subproc", False),
        norm_obs=False,
        norm_reward=False
        )
    max_steps = int(cfg["env"].get("max_episode_steps", 1000))
    env = VecMonitor(env)

    # unwrap to get a “raw” env to inspect its observation_space
    base = env
    while hasattr(base, "venv"):
        base = base.venv
    if hasattr(base, "envs"):
        base = base.envs[0]

    obs_dim = base.observation_space.shape[-1]

    # 6) pick policy
    policy_type = cfg.get("policy_type", "mlp").lower()
    if policy_type == "mlp":
        policy = "MlpPolicy"
        policy_kwargs = dict(
            net_arch=cfg["model"].get("mlp_net_arch", [256, 256]),
            activation_fn=nn.ReLU,
        )
    else:
        policy = CustomRecurrentPolicy
        policy_kwargs = dict(
            model_config={
                **cfg["model"],
                "obs_dim": obs_dim
            }
        )

    # 7) algorithm hyperparams
    alg_cfg = cfg.get("algorithm", {})
    ppo_cfg = alg_cfg.get("ppo", {})
    total_steps = alg_cfg.get("total_timesteps", cfg.get("total_timesteps", 3_000_000))

    # 8) instantiate
    if policy_type == "mlp":
        print(">>> Creating PPO with MLP…")
        model = PPO(
            policy,
            env,
            device="cpu",  # SB3 recommends CPU for MLP PPO
            learning_rate=float(ppo_cfg.get("learning_rate", 3e-4)),
            n_steps=int(ppo_cfg.get("rollout_steps", 4096)),
            batch_size=int(ppo_cfg.get("batch_size", 64)),
            n_epochs=int(ppo_cfg.get("epochs", 4)),
            gamma=float(alg_cfg.get("gamma", 0.99)),
            gae_lambda=float(alg_cfg.get("gae_lambda", 0.95)),
            clip_range=float(ppo_cfg.get("clip", 0.2)),
            clip_range_vf=None,
            normalize_advantage=True,
            ent_coef=float(ppo_cfg.get("entropy_coef", 0.0)),
            vf_coef=0.5,
            max_grad_norm=float(ppo_cfg.get("max_grad_norm", 0.5)),
            use_sde=False,
            sde_sample_freq=int(ppo_cfg.get("sde_sample_freq", -1)),
            target_kl=None,
            tensorboard_log=os.path.join(results_dir, "tensorboard"),
            policy_kwargs=policy_kwargs,
            seed=int(cfg.get("seed", 0)),
            verbose=1,
        )
    else:
        print(">>> Creating RecurrentPPO with CustomRecurrentPolicy…")
        model = RecurrentPPO(
            policy,
            env,
            device="cuda",
            learning_rate=float(ppo_cfg.get("learning_rate", 1e-4)),
            n_steps=int(ppo_cfg.get("rollout_steps", 4096)),
            batch_size=int(ppo_cfg.get("batch_size", 64)),
            n_epochs=int(ppo_cfg.get("epochs", 4)),
            gamma=float(alg_cfg.get("gamma", 0.995)),
            clip_range=float(ppo_cfg.get("clip", 0.1)),
            ent_coef=float(ppo_cfg.get("entropy_coef", 0.01)),
            tensorboard_log=os.path.join(results_dir, "tensorboard"),
            policy_kwargs=policy_kwargs,
            seed=int(cfg.get("seed", 0)),
            verbose=1,
        )


    # 9) callbacks
    checkpoint_cb = CheckpointCallback(
        save_freq=ppo_cfg.get("rollout_steps", 1024) * 10,
        save_path=results_dir,
        name_prefix=policy_type
    )
    wandb_cb     = WandbCallback()

    # 10) train
    model.learn(
        total_timesteps=total_steps,
        callback=[checkpoint_cb, wandb_cb]
    )
        # if you wrapped your env with VecNormalize, dump its statistics now
    from stable_baselines3.common.vec_env import VecNormalize
    if isinstance(env, VecNormalize):
        env.save(os.path.join(results_dir, "vec_normalize.pkl"))

    model.save(os.path.join(results_dir, f"final_{policy_type}_model"))

    env.close()
    wandb.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config_path", nargs="?", default="sb3/configs/default.yaml")
    parser.add_argument("--policy_type", choices=["mlp", "recurrent"])
    parser.add_argument("--experiment_name")
    args = parser.parse_args()
    main(args.config_path, args.policy_type, args.experiment_name)
