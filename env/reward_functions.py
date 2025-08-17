import numpy as np

def bilstm_reward_function(obs_dict, action, info):
    """
    Enhanced reward function designed for BiLSTM models.
    Takes advantage of temporal awareness by rewarding consistent progress.
    
    Args:
        obs_dict: Dictionary containing environment observations
        action: The action taken by the agent
        info: Additional information from environment
    """
    # Base reward components
    progress_reward = info.get('progress', 0.0) * 100  # Reward for making progress along track
    speed_reward = obs_dict.get('speed', 0.0) * 0.5    # Reward for maintaining speed
    
    # Penalties
    collision_penalty = -100.0 if info.get('collision', False) else 0.0
    
    # Extract steering info
    steering = action[0] if isinstance(action, np.ndarray) and len(action) > 0 else 0.0
    
    # === BiLSTM-specific reward components ===
    
    # 1. Temporal consistency rewards
    steering_consistency = 0.0
    speed_consistency = 0.0
    progress_consistency = 0.0
    
    if 'action_history' in info and len(info['action_history']) > 1:
        # Reward smooth steering (penalize oscillations)
        prev_steering = info['action_history'][-1][0]
        steering_diff = abs(steering - prev_steering)
        # Use a more gradual penalty that only punishes large changes
        steering_consistency = -max(0, steering_diff - 0.05) * 5.0  # Allow small adjustments
        
        # Reward consistent speed progress
        if 'speed_history' in info and len(info['speed_history']) > 1:
            speed_diff = obs_dict.get('speed', 0.0) - info['speed_history'][-1]
            # Reward acceleration up to target speed, then reward maintaining speed
            if speed_diff > 0 and obs_dict.get('speed', 0.0) < info.get('target_speed', 3.0):
                speed_consistency = speed_diff * 2.0
            else:
                # Less harsh penalty for small speed variations
                speed_consistency = -min(abs(speed_diff), 0.3) * 1.0
        
        # Reward consistent progress (avoiding loops/getting stuck)
        if 'progress_history' in info and len(info['progress_history']) > 1:
            progress_diff = info.get('progress', 0.0) - info['progress_history'][-1]
            # Reduce both the base multiplier and the weight
            progress_consistency = progress_diff * 50.0  # Down from 200.0
    
    # 2. Look-ahead planning reward
    # Reward for maintaining good racing line with respect to upcoming turns
    look_ahead_reward = 0.0
    if 'track_curvature' in info and 'lidar' in obs_dict:
        upcoming_curvature = info['track_curvature']
        # If approaching a turn, reward appropriate speed adjustment and positioning
        if abs(upcoming_curvature) > 0.1:  # Sharp turn ahead
            ideal_speed = 3.0 / (1.0 + 5.0 * abs(upcoming_curvature))  # Slower for sharper turns
            speed_appropriateness = -abs(obs_dict.get('speed', 0.0) - ideal_speed) * 5.0
            look_ahead_reward = speed_appropriateness
    
    # 3. Completion rewards
    lap_completion_reward = 1000.0 if info.get('lap_completed', False) else 0.0
    
    # Combine all reward components
    reward = (
        progress_reward * 1.0 +          # Base progress
        speed_reward * 0.5 +             # Base speed 
        collision_penalty +              # Collision penalty
        steering_consistency * 0.3 +     # steering consistency->velocity
        speed_consistency * 0.2 +        # Speed consistency 
        progress_consistency * 1.5 +     # Consistent progress (most important)
        look_ahead_reward * 0.4 +        # Planning ahead for turns
        lap_completion_reward            # Lap completion bonus
    )
    #abs value of change in ssteering angle -> 
    return reward