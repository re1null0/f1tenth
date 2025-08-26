import os
import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import time
import wandb
from sb3_contrib import RecurrentPPO
from sb3.env.gym_interface import make_f1tenth_env  # or wherever your gym_interface lives
from stable_baselines3.common.vec_env import VecNormalize

def load_config(path):
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg

def evaluate(
    model_path: str,
    config_path: str,
    map_path: str,
    model_type: str = "unknown",
    num_episodes: int = 5,
    render: bool = True,
    vecnorm_path: str = None
):
    # 1) Load your YAML config (it already defines an "env:" section)
    cfg = load_config(config_path)

    # 2) **Ensure** the "env" key exists and then populate everything
    cfg.setdefault("env", {})
    cfg["env"].update({
        "n_envs":      1,
        "use_subproc": False,
        "map_path":    map_path,
        "render_mode": "human" if render else None,#getitfromcfg
    })

    # 3) Now call make_f1tenth_env **once**, with exactly the args it supports
    env = make_f1tenth_env(cfg, n_envs=1, use_subproc=False)
    env = setup_vecnormalize(env, vecnorm_path, model_path)

    # 4) Proceed with wandb, model loading, episode loops, etc.
    run = wandb.init( project="f1tenth_rl_evaluation",
                      name=f"eval_{model_type}_{datetime.now():%Y%m%d_%H%M%S}",
                      config=cfg)
    
    if model_type.lower()=="mlp":
        from stable_baselines3 import PPO
        model = PPO.load(model_path, env=env, device="cpu")
    else:
        model = RecurrentPPO.load(model_path, env=env, device="cpu")
    model.set_random_seed(cfg.get("seed",0))

    # 6) Run your episodes (do your per‐step rendering inside run_evaluation_episode)
    all_rewards, all_steps, all_params = [], [], []
    for ep in range(1, num_episodes + 1):
        seed = ep + cfg.get("seed", 0)
        params = get_episode_params(env, seed) if cfg.get("domain_randomization") else {}
        results = run_evaluation_episode(env, model, seed, render=render)
        all_rewards.append(results["reward"])
        all_steps.append(results["steps"])
        if params:
            all_params.append(params)

        wandb.log({
            "eval/episode": ep,
            "eval/reward": results["reward"],
            "eval/steps": results["steps"],
            "eval/time": results["time"],
            **params
        })

    env.close()

    # 7) Summarize
    wandb.summary["eval/mean_reward"] = np.mean(all_rewards)
    wandb.summary["eval/std_reward"]  = np.std(all_rewards)
    wandb.summary["eval/mean_steps"]  = np.mean(all_steps)
    wandb.summary["eval/std_steps"]   = np.std(all_steps)
    wandb.finish()

    return all_rewards, all_steps, all_params


def save_evaluation_data(model_type, all_rewards, all_steps, all_params=None, save_dir="graphs"):
    """Save evaluation data to CSV and generate basic plots."""
    # Create directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Create DataFrame
    data = {
        "episode": list(range(1, len(all_rewards) + 1)),
        "reward": all_rewards,
        "steps": all_steps,
        "model_type": [model_type] * len(all_rewards)
    }
    
    # Add randomization parameters if available
    if all_params is not None:
        for param_name in all_params[0].keys():
            data[param_name] = [params[param_name] for params in all_params]
    
    df = pd.DataFrame(data)
    table = wandb.Table(dataframe=df)
    wandb.log({
        "evaluation/table": table,
        "evaluation/mean_reward": df["reward"].mean(),
        "evaluation/std_reward": df["reward"].std(),
        "evaluation/mean_steps": df["steps"].mean(),
        "evaluation/std_steps": df["steps"].std()
    })
    
    # Save to CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_file = os.path.join(save_dir, f"eval_{model_type}_{timestamp}.csv")
    df.to_csv(csv_file, index=False)
    
    
    print(f"Evaluation data saved to {csv_file}")
    wandb.finish()
    return all_rewards, all_steps, all_params, csv_file


def get_episode_params(env, seed):
    """Extract the domain randomization parameters from the environment."""
    # For VecEnv, we need to access the underlying environment
    if hasattr(env, 'venv'):
        venv = env.venv
        while hasattr(venv, 'venv'):
            venv = venv.venv
        if hasattr(venv, 'envs'):
            base_env = venv.envs[0]
    else:
        base_env = env
    
    # Access parameters - adjust based on your actual environment structure
    if hasattr(base_env, 'params'):
        return base_env.params
    elif hasattr(base_env, 'env') and hasattr(base_env.env, 'params'):
        return base_env.env.params
    else:
        # If we can't find parameters, return default values
        return {
            'mu': 1.0,
            'C_Sf': 4.75,
            'C_Sr': 4.75,
            'm': 3.75,
            'I': 0.045
        }

def setup_vecnormalize(eval_env, vecnorm_path, model_path):
    """Sets up VecNormalize for the evaluation environment if needed."""
    if vecnorm_path is None and model_path is not None:
        model_dir = os.path.dirname(model_path)
        potential_vecnorm_path = os.path.join(model_dir, "vec_normalize.pkl")
        if os.path.exists(potential_vecnorm_path):
            vecnorm_path = potential_vecnorm_path
            print(f"Found VecNormalize statistics at {vecnorm_path}")

    if vecnorm_path is not None and os.path.exists(vecnorm_path):
        print(f"Loading VecNormalize statistics from {vecnorm_path}")
        try:
            base_env = eval_env.venv
        except AttributeError:
            base_env = eval_env
        
        eval_env = VecNormalize.load(vecnorm_path, base_env)
        eval_env.training = False
        eval_env.norm_reward = False
        print("Environment wrapped with VecNormalize (training=False, norm_reward=False)")
    
    return eval_env

def run_evaluation_episode(eval_env, model, seed=None, render=False):
    """Runs a single evaluation episode, logs per-step WandB metrics, and returns total reward, steps, and elapsed time."""
    # 1) seed & reset
    if seed is not None:
        eval_env.seed(seed)

    reset_res = eval_env.reset()
    # reset returns either (obs,) or (obs, info)
    if isinstance(reset_res, tuple):
        obs, _ = reset_res
    else:
        obs = reset_res

    if render:
        eval_env.render()

    episode_start = True
    lstm_states = None
    done = False
    steps = 0
    total_reward = 0.0
    start_time = time.time()

    # Fix: Better way to find the F110EnvWrapper with observer
    raw_wrapper = eval_env
    
    # Unwrap VecNormalize if present
    if hasattr(raw_wrapper, "venv"):
        raw_wrapper = raw_wrapper.venv
    
    # Unwrap to get to the actual environment list
    if hasattr(raw_wrapper, "envs"):
        raw_wrapper = raw_wrapper.envs[0]
    
    # Now unwrap gym wrappers (TimeLimit, RecordEpisodeStatistics, etc.)
    while hasattr(raw_wrapper, "env") and not hasattr(raw_wrapper, "observer"):
        raw_wrapper = raw_wrapper.env
    
    # Verify we found the observer
    if not hasattr(raw_wrapper, "observer"):
        print("Warning: Could not find observer. Using fallback metrics.")
        observer = None
    else:
        observer = raw_wrapper.observer

    while not done:
        if hasattr(model.policy, "_initial_state"):
            action, lstm_states = model.predict(
                obs, 
                state=lstm_states,
                episode_start=episode_start,
                deterministic=True
            )
            episode_start = False
        else:
            action, _ = model.predict(obs, deterministic=True)

        # 3) step
        step_res = eval_env.step(action)
        if render:
            eval_env.render()

        # unpack 4- or 5-tuple
        if len(step_res) == 5:
            obs, reward, terminated, truncated, info = step_res
            done = terminated or truncated
        else:
            obs, reward, done, info = step_res

        # 4) pull raw dict for logging (with fallback)
        if observer is not None:
            try:
                raw_dict = observer.observe()["agent_0"]
                speed = float(raw_dict["std_state"][2])
                lateral_error = float(raw_dict.get("frenet_pose", [0,0,0])[1])
                collision = bool(raw_dict["collision"])
            except Exception as e:
                print(f"Warning: Error accessing observer data: {e}")
                speed = 0.0
                lateral_error = 0.0
                collision = False
        else:
            # Fallback: use info or default values
            speed = info.get("speed", 0.0)
            lateral_error = info.get("lateral_error", 0.0)
            collision = info.get("collision", False)

        # 5) accumulate & log
        steps += 1
        total_reward += float(reward)
        wandb.log({
            "step/in_episode": steps,
            "step/speed": speed,
            "step/lateral_error": lateral_error,
            "step/collision": int(collision),
            "step/reward": float(reward),
        })

    elapsed = time.time() - start_time
    return {
        "reward": total_reward,
        "steps": steps,
        "time": elapsed,
    }


def extract_position_velocity(obs, env, info=None):
    """Extracts position and velocity data from observation and info."""
    try:
        # Handle different observation formats
        if isinstance(obs, np.ndarray):
            if obs.ndim > 1:
                # 2D array like [[s, ey, v, ...]]
                s = float(obs[0, 0])
                ey = float(obs[0, 1])
                velocity = float(obs[0, 2]) if obs.shape[1] > 2 else 0.0
            else:
                # 1D array like [s, ey, v, ...]
                s = float(obs[0])
                ey = float(obs[1])
                velocity = float(obs[2]) if len(obs) > 2 else 0.0
        else:
            # Some other format, try to extract info
            print(f"Warning: Unexpected observation format: {type(obs)}")
            return None, None
        
        position = (s, ey)  # Default to frenet coordinates
        
        # Try to get track to convert to cartesian
        track = None
        if hasattr(env, 'track'):
            track = env.track
        elif hasattr(env, 'get_attr'):
            try:
                track = env.get_attr("track", indices=[0])[0]
            except:
                pass
            
        if track is not None:
            try:
                x_pos, y_pos, _ = track.frenet_to_cartesian(s, ey, 0)
                position = (x_pos, y_pos)
            except Exception as e:
                print(f"Warning: Couldn't convert to cartesian: {e}")
        
        # Try to get position from info if available
        if info and "poses_x" in info and "poses_y" in info:
            position = (info["poses_x"][0], info["poses_y"][0])
            
        return position, velocity
    except Exception as e:
        print(f"Error in extract_position_velocity: {e}")
        return None, None

if __name__ == "__main__":
    import argparse, os, sys

    parser = argparse.ArgumentParser(description='Evaluate and log RL models on F1TENTH')
    parser.add_argument('--model-path',     type=str, required=True,
                        help='Path to the trained model file (.zip or .pkl)')
    parser.add_argument('--config-path',    type=str, required=True,
                        help='Path to the YAML config used for training')
    parser.add_argument('--map-path',       type=str, required=True,
                        help='Path to the track map YAML')
    parser.add_argument('--model-type',     choices=['mlp','bilstm'], required=True,
                        help='Type of model: "mlp" or "bilstm"')
    parser.add_argument('--num-episodes',   type=int, default=5,
                        help='Number of episodes to run')
    parser.add_argument('--vecnorm-path',   type=str, default=None,
                        help='(Optional) path to VecNormalize .pkl')
    parser.add_argument('--no-render', action='store_true',
                        help="don't call env.render() during evaluation")


    args = parser.parse_args()

    evaluate(
        model_path=args.model_path,
        config_path=args.config_path,
        map_path=args.map_path,
        model_type=args.model_type,
        num_episodes=args.num_episodes,
        vecnorm_path=args.vecnorm_path,
        render=not args.no_render  # Use the command line arg
    )

