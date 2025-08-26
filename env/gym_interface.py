import os
import math
import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box
from gymnasium.spaces import flatten_space
from gymnasium.wrappers import RecordEpisodeStatistics, TimeLimit
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from sb3.env.reward_functions import bilstm_reward_function
from f1tenth_gym.envs.observation import DirectObservation

class F110EnvWrapper(gym.Env):
    """F1TENTH environment wrapper that handles observation processing and reward calculation."""
    def __init__(self, config, seed=0, render_mode=None):
        super().__init__()
        self.config = config
        env_cfg = config.get("env", {})
        self.render_mode = render_mode or env_cfg.get("render_mode", None)

        # sensor-noise now pulled from env_cfg
        noise = env_cfg.get("sensor_noise", {})
        self.lidar_noise_std = noise.get("lidar", 0.0)
        self.speed_noise_std = noise.get("speed", 0.0)

        # domain randomization also from env_cfg
        params = None
        if env_cfg.get("domain_randomization", False):
            rng = np.random.RandomState(seed)
            ranges = env_cfg.get("randomization_ranges", {})
            mu    = rng.uniform(*ranges.get("mu", [1.0,1.0]))
            C_Sf  = rng.uniform(*ranges.get("C_Sf",[5.0,5.0]))
            C_Sr  = rng.uniform(*ranges.get("C_Sr",[5.0,5.0]))
            m     = rng.uniform(*ranges.get("m", [3.5,3.5]))
            I     = rng.uniform(*ranges.get("I", [0.05,0.05]))
            params = dict(mu=mu, C_Sf=C_Sf, C_Sr=C_Sr, m=m, I=I)

        # valid gym render_modes: "human", "rgb_array", etc.
        raw = gym.make(
            env_cfg.get("env_id", "f1tenth_gym:f1tenth-v0"),
            seed=seed,
            map=env_cfg["map_path"],
            params=params,
            num_agents=env_cfg.get("num_agents", 1),
            timestep=env_cfg.get("timestep", 0.03),
            render_mode=self.render_mode,
        )

        # now actually enforce your max_episode_steps
        max_steps = env_cfg.get("max_episode_steps", None)
        if max_steps is not None:
            raw = TimeLimit(raw, max_episode_steps=max_steps)

        # wrap the gym env
        self.env = raw

        self._max_episode_steps = config.get("max_episode_steps", None)
        self.current_step = 0
        self.last_linear_velocity    = None
        self.last_steering_angle     = None
        self.last_frenet_arc_length  = None
        self.timestep                = config.get("timestep", 0.03)

        # Set up observation space (keep this as is)
        lidar_enabled    = config.get("lidar", {}).get("enabled", True)
        lidar_downsample = config.get("lidar", {}).get("downsample", False)
        full_dim         = 1080
        lidar_dim        = 108 if (lidar_enabled and lidar_downsample) else (full_dim if lidar_enabled else 0)
        state_dim        = 1 if config.get("include_velocity_in_obs", True) else 0
        frenet_dim       = 2   # s and d
        obs_dim          = state_dim + frenet_dim + lidar_dim
        self.observer = DirectObservation(self.env.unwrapped)
        from gymnasium.spaces.utils import flatten, flatten_space
        self._dict_space      = self.observer.space()["agent_0"]
        self.observation_space = flatten_space(self._dict_space)
        self._flatten = lambda obs: flatten(self._dict_space, obs)


        # Determine action space: continuous for PPO/A2C, discrete for DQN
        self.discrete_actions = None
        algo = config.get("algorithm", "ppo")
        if isinstance(algo, dict):
            algo_type = algo.get("type", "ppo").lower()
        else:
            algo_type = str(algo).lower()
            
        if algo_type == "dqn":
            # Define a discrete action set (steering, velocity pairs) for DQN
            self.discrete_actions = np.array([
                [-0.4, 5.0],   # steer left, medium speed
                [ 0.0, 5.0],   # go straight, medium speed
                [ 0.4, 5.0],   # steer right, medium speed
                [ 0.0, 2.0],   # go straight, slow speed
                [ 0.0, 8.0]    # go straight, fast speed
            ], dtype=np.float32)
            self.action_space = gym.spaces.Discrete(len(self.discrete_actions))
        else:
            # Continuous action space (steering, velocity)
            self.action_space = self.env.action_space
            
        if isinstance(self.action_space, Box):
            flat_low  = self.action_space.low.flatten()
            flat_high = self.action_space.high.flatten()
            self.action_space = Box(
                low=flat_low,
                high=flat_high,
                dtype=self.action_space.dtype
            )
            
        # Variables for tracking last values and cumulative metrics
        self.last_speed = 0.0
        self.last_steer = 0.0
        self.total_abs_speed = 0.0
        self.total_abs_steer_change = 0.0

    def _unwrap(self, obs_dict):
        return obs_dict.get("agent_0", obs_dict)

    def _extract_speed(self, obs_dict):
        """
        Now pulls speed straight out of the DirectObservation payload.
        std_state[2] is the “speed” field in your DirectObservation standard_state.
        If that’s ever missing, we fall back to state[2].
        """
        obs = self._unwrap(obs_dict)
        # DirectObservation always gives you std_state:
        if "std_state" in obs and obs["std_state"].shape[0] > 2:
            return float(obs["std_state"][2])
        # Fallback: state vector might also have velocity as the 3rd entry
        if "state" in obs and obs["state"].shape[0] > 2:
            return float(obs["state"][2])
        # No other legacy keys any more
        return 0.0

    def _extract_lidar(self, obs_dict):
        """
        Pulls the LiDAR scan straight out of the 'scan' key your DirectObservation
        has guaranteed on every step.
        """
        obs = self._unwrap(obs_dict)
        if "scan" in obs:
            return np.array(obs["scan"], dtype=np.float32)
        # if somehow it's missing, return zeros of the correct length
        default_beams = self.env.unwrapped.sim.agents[0].scan_simulator.num_beams
        return np.zeros(default_beams, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        self.current_step           = 0
        self.last_linear_velocity   = None
        self.last_steering_angle    = None
        self.last_frenet_arc_length = None
        obs_raw, info = self.env.reset(seed=seed, options=options)
        single = self.observer.observe()["agent_0"]
        return self._flatten(single), info



    # def step(self, action):
    #     self.current_step += 1
        
    #     # reshape action to (n_agents, action_dim) if needed
    #     n_agents = getattr(self.env.unwrapped, "num_agents",
    #                 getattr(self.env,          "num_agents", 1))
    #     actual_action = np.array(action)
    #     if actual_action.ndim == 1:
    #         actual_action = np.tile(actual_action, (n_agents, 1))

    #     result = self.env.step(actual_action)
    #     if len(result) == 5:
    #         obs_dict, env_reward, terminated, truncated, info = result
    #     else:
    #         obs_dict, env_reward, done, info = result
    #         terminated, truncated = done, False

    #     # we already have dict-of-keys from `env.step`, unwrap agent_0
    #     obs_dict = self._unwrap(obs_dict)

    #     # --- pull everything straight from DirectObservation ---
    #     linear_velocity = float(obs_dict["std_state"][2])

    #     # collision is a scalar float 0.0 or 1.0
    #     collision = bool(obs_dict.get("collision", False))

    #     # frenet_pose is [s, d, heading]
    #     if "frenet_pose" in obs_dict:
    #         s, d, heading = obs_dict["frenet_pose"]
    #     else:
    #         s, d, heading = 0.0, 0.0, 0.0

    #     linear_acceleration  = 0.0
    #     steering_angle_speed = 0.0
    #     if self.last_linear_velocity is not None:
    #         linear_acceleration = abs(linear_velocity - self.last_linear_velocity) / self.timestep
    #     if self.last_steering_angle is not None:
    #         # assume action[:,0] is steering
    #         steering_angle_speed = abs(actual_action[0,0] - self.last_steering_angle) / self.timestep

    #     # progress along track
    #     if self.last_frenet_arc_length is None:
    #         progress_reward = 0.0
    #     else:
    #         progress_reward = s - self.last_frenet_arc_length
    #     self.last_frenet_arc_length = s

    #     safety_distance_reward     = 0.5 - abs(d)
    #     linear_velocity_reward     = abs(linear_velocity) - 1.0
    #     collision_punishment       = -1.0 if collision else 0.0
    #     angular_velocity_punishment= 0.0
    #     acceleration_punishment    = -linear_acceleration
    #     steering_speed_punishment  = -steering_angle_speed

    #     # single-agent weights
    #     reward = (
    #           20.0   * progress_reward
    #         +  0.0   * safety_distance_reward
    #         +  1.0   * linear_velocity_reward
    #         +1000.0  * collision_punishment
    #         +  0.0   * angular_velocity_punishment
    #         +  0.0   * acceleration_punishment
    #         +  0.05  * steering_speed_punishment
    #     )

    #     self.last_linear_velocity = linear_velocity
    #     self.last_steering_angle  = float(actual_action[0,0])
    #     # now flatten via the same flatten fn you built in __init__
    #     return self._flatten(obs_dict), reward, terminated, truncated, info
    def step(self, action):
        self.current_step += 1

        # our policy is outputting [steer, throttle], but F1TenthEnv wants [speed, steer]
        a = np.array(action)
        if a.ndim == 1:
            a = a[None, :]                    # make it (1,2) for a single agent
        steer    = a[:, 0:1]                  # shape (n_agents,1)
        throttle = a[:, 1:2]
        # swap into [speed, steering_angle]
        actual_action = np.concatenate([throttle, steer], axis=1)

        # now call into the real simulator 
        result = self.env.step(actual_action)
        if len(result) == 5:
            obs_dict, _, terminated, truncated, info = result
        else:
            obs_dict, _, done, info = result
            terminated, truncated = done, False

        # 3) pull out your agent_0 dict
        obs = self._unwrap(obs_dict)

        # 4) extract quantities
        linear_velocity = float(obs["std_state"][2])
        frenet = obs.get("frenet_pose", np.zeros(3, dtype=np.float32))
        frenet_arc_length, frenet_lateral_offset, _ = frenet
        collision = bool(obs.get("collision", False))

        # 5) compute penalties
        # Fix action interpretation - actual_action is [throttle, steer] after swap
        throttle_value = actual_action[0, 0]  # This is throttle, not steering!
        steer_value = actual_action[0, 1]     # This is steering
    
        # 5) compute penalties correctly
        throttle_change_penalty = 0.0
        steering_change_penalty = 0.0
    
        if self.last_linear_velocity is not None:
            linear_acceleration = abs(linear_velocity - self.last_linear_velocity) / self.timestep
            throttle_change_penalty = -linear_acceleration * 0.1  # Negative penalty
    
        if self.last_steering_angle is not None:
            steering_change = abs(steer_value - self.last_steering_angle) / self.timestep
            steering_change_penalty = -steering_change * 0.05  # Negative penalty
    
        # 6) compute reward terms with better collision penalty
        progress_reward = (frenet_arc_length - self.last_frenet_arc_length) if self.last_frenet_arc_length is not None else 0.0
        safety_distance_reward = 0.5 - abs(frenet_lateral_offset)
        linear_velocity_reward = np.tanh(abs(linear_velocity)/5.0)  
        collision_punishment = -100.0 if collision else 0.0  # Much higher penalty!
    
        # 7) total reward with corrected components
        reward = (
            progress_reward * 20.0 +
            safety_distance_reward * 0.0 +
            linear_velocity_reward * 1.0 +
            collision_punishment +           # -100 instead of -50
            throttle_change_penalty +        # Renamed and fixed
            steering_change_penalty          # Actually penalize steering changes
        )
    
        # 8) update history with correct values
        self.last_frenet_arc_length = frenet_arc_length
        self.last_linear_velocity = linear_velocity
        self.last_steering_angle = steer_value  # Track actual steering, not throttle!

        # 9) flatten and return
        flat_obs = self._flatten(obs)
        return flat_obs, reward, terminated, truncated, info

    
    def _process_obs(self, obs_dict):
        """
        Delegate all observation flattening (including Frenet,
        lidar, velocity, etc.) to the `DirectObservation` class in observation.py.
        """
        # unwrap nested dict if needed
        obs_dict = self._unwrap(obs_dict)

        # Instantiate your DirectObservation once per call (it's lightweight)
        proc = DirectObservation(self.config)
        return proc.process(obs_dict)

    def _extract_position(self, obs_dict):
        # we assume obs_dict is already the agent_0 sub‐dict
        # 1) try frenet
        if "frenet_pose" in obs_dict and len(obs_dict["frenet_pose"]) >= 2:
            s, d = obs_dict["frenet_pose"][:2]
            return float(s), float(d)

        # 2) try Cartesian from state vector
        #    (DirectObservation.state is a flat numpy array: [x, y, ...])
        if "state" in obs_dict and obs_dict["state"].shape[0] >= 2:
            x, y = obs_dict["state"][0], obs_dict["state"][1]
            return float(x), float(y)

        # 3) try std_state if that’s more reliable
        if "std_state" in obs_dict and obs_dict["std_state"].shape[0] >= 2:
            x, y = obs_dict["std_state"][0], obs_dict["std_state"][1]
            return float(x), float(y)

        # fallback
        return 0.0, 0.0


    # Add this helper so you don’t repeat the unwrap logic everywhere
    def _unwrap(self, obs_dict):
        return obs_dict.get("agent_0", obs_dict)

    def render(self, mode=None):
        """
        Forward render() to the underlying env so that
        the gymnasium render_mode controls PyQt/GL output.
        """
        return self.env.render()
    
class DebugRewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.reward_history = []
        
    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        
        # Log detailed reward breakdown
        if hasattr(self.env, 'last_reward_components'):
            components = self.env.last_reward_components
            print(f"Step {self.env.current_step}:")
            print(f"  Progress: {components.get('progress', 0):.3f}")
            print(f"  Velocity: {components.get('velocity', 0):.3f}")
            print(f"  Collision: {components.get('collision', 0):.3f}")
            print(f"  Steering: {components.get('steering', 0):.3f}")
            print(f"  Total: {reward:.3f}")
            
        return obs, reward, done, truncated, info

def make_f1tenth_env(config, n_envs=1, use_subproc=True, norm_obs=True, norm_reward=True,render_mode=None):
    env_cfg = config.get("env", {})
    def make_env(rank):
        def _init():
            # 1) Create the wrapped env (wrapper calls gym.make internally)
            env = F110EnvWrapper(config,
                                  seed=config.get("seed", 0) + rank,
                                  render_mode=render_mode)
            # 2) record episode statistics
            env = RecordEpisodeStatistics(env)
            return env
        return _init

    vec_env_cls = SubprocVecEnv if use_subproc and n_envs > 1 else DummyVecEnv
    env = vec_env_cls([make_env(i) for i in range(n_envs)])

    if norm_obs or norm_reward:
        env = VecNormalize(
            env,
            norm_obs=norm_obs,
            norm_reward=norm_reward,
            gamma=config.get("gamma", 0.99),
            training=False,
        )
    return env

#trainepisodes2mil,adjustupdatetimesteps->2-3mil,updateepisodesshouldbelonger