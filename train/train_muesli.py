import os
import sys
import yaml
import random
import numpy as np
import torch
import torch.nn as nn
import argparse
from torch.utils.tensorboard import SummaryWriter
import nni

# Import your custom muesli classes.
from sb.muesli_agent import Agent, Target, params
from sb3.env.gym_interface_sb3 import make_vec_env_sb3

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def create_result_dir(experiment_name: str) -> str:
    results_dir = os.path.join("results", experiment_name)
    os.makedirs(results_dir, exist_ok=True)
    return results_dir

def main(config_path: str = None):
    # Load configuration
    config_path = config_path or "sb3/configs/default.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    experiment_name = config.get("experiment_name", "default_experiment")
    results_dir = create_result_dir(experiment_name)
    seed_everything(config.get("seed", 42))
    
    # First set required muesli parameters from config
    muesli_config = config.get("muesli", {})
    params.update(muesli_config)
    
    # Store algorithm settings before we modify the config
    algo_settings = config.get("algorithm", {})
    if not isinstance(algo_settings, dict):
        algo_settings = {"total_episodes": 1000, "success_threshold": 200}
    
    # Make sure we have the correct environment ID
    if "env" not in config:
        config["env"] = {}
    if "env_id" not in config["env"]:
        config["env"]["env_id"] = "f1tenth_gym:f1tenth-v0"
    
    # FIX: Move lidar config from observations to top level for F110EnvWrapper
    if "observations" in config and "lidar" in config["observations"]:
        config["lidar"] = config["observations"]["lidar"]
    else:
        config["lidar"] = {"enabled": True, "downsample": False}
        
    # FIX: Make algorithm a string for F110EnvWrapper, but save settings first
    config["algorithm"] = "muesli"  # String that F110EnvWrapper expects
    
    # Create environment using your F1TENTH wrapper
    env = make_vec_env_sb3(config, n_envs=1, use_subproc=False)
    
    # Create global writer for logging
    tensorboard_log = os.path.join(results_dir, "tensorboard")
    writer = SummaryWriter(tensorboard_log)
    # Set global writer in muesli_agent
    import oldgym.muesli_agent as ma
    ma.writer = writer
    ma.global_i = 0
    
    # Initialize optimized_params for NNI (if available)
    optimized_params = nni.get_next_parameter() if "NNI_EXP_ID" in os.environ else {}
    
    # Pass your environment to the agent
    agent = Agent(env=env)
    target = Target()
    target.load_state_dict(agent.state_dict())
    
    # Use the saved algo_settings instead of config["algorithm"]
    total_episodes = algo_settings.get("total_episodes", 1000)
    success_threshold = algo_settings.get("success_threshold", 200)
    score_arr = []
    
    for ep in range(total_episodes):
        # Self-play to generate trajectory and evaluate performance.
        game_score, last_reward, last_frame = agent.self_play_mu(target)
        score_arr.append(game_score)
        writer.add_scalar("Selfplay/GameScore", game_score, ep)
        
        # Optionally report intermediate HPO results:
        if optimized_params:
            nni.report_intermediate_result(game_score)
        
        # Check if learning should stop:
        if game_score > success_threshold and np.mean(score_arr[-20:]) > success_threshold:
            print("Successfully learned")
            if optimized_params:
                nni.report_final_result(game_score)
            break
        
        # Update weights based on collected trajectories.
        agent.update_weights_mu(target)
        writer.add_scalar("WeightsUpdate/Episode", ep, ep)
    
    torch.save(target.state_dict(), os.path.join(results_dir, "weights_target.pt"))
    writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="sb3/configs/default.yaml")
    args = parser.parse_args()
    main(args.config)