import torch
from torch import nn
from torch.distributions import Normal
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from sb3.models import get_model
import torch.nn.functional as F
from torch.nn import LayerNorm

class CustomRecurrentPolicy(RecurrentActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        # Extract custom model configuration from kwargs (passed via policy_kwargs)
        model_config = kwargs.pop("model_config", {})
        super().__init__(*args, **kwargs)
        obs_dim = self.observation_space.shape[0]
        print(f"DEBUG - Observation space dim from environment: {obs_dim}")
        # Print action space info
        print(f"DEBUG - Action space shape: {self.action_space.shape}")
        
        # Update action_dim to match environment
        action_dim = self.action_space.shape[0]  # Will be 4 based on the error
        model_config["action_dim"] = action_dim  # Override config value
        
        print(f"DEBUG - Setting action_dim to {action_dim}")
        model_type = model_config.get("type", "basic_lstm")
        # Print the configured obs_dim vs actual obs_dim
        config_obs_dim = model_config.get("obs_dim", 1082)
        print(f"DEBUG - Model config obs_dim: {config_obs_dim} vs Environment obs_dim: {obs_dim}")
        
        # If there's a mismatch, update the model_config to match reality
        if obs_dim != config_obs_dim:
            print(f"WARNING: Updating model_config obs_dim from {config_obs_dim} to {obs_dim}")
            model_config["obs_dim"] = obs_dim
            
        self.custom_model = get_model(model_type, obs_dim, action_dim, model_config)
    def forward(self, obs, state, mask):
        # Try both signatures
        try:
            out = self.custom_model(obs, state)
        except TypeError:
            out = self.custom_model(obs)

        if len(out) == 3:
            action_mean, value, new_state = out
        elif len(out) == 2:
            action_mean, value = out
            new_state = state
        else:
            raise RuntimeError(f"custom_model returned {len(out)} values, expected 2 or 3")

        # log_std support
        if hasattr(self.custom_model, 'log_std'):
            log_std = self.custom_model.log_std.expand_as(action_mean)
        else:
            log_std = torch.zeros_like(action_mean)   # uses the top‐level import

        distribution = Normal(action_mean, torch.exp(log_std))
        action = distribution.sample()
        log_prob = distribution.log_prob(action).sum(dim=-1, keepdim=True).squeeze(-1)

        return action, value, log_prob, new_state


    def _get_action_dist_params(self, obs, hidden_state):
        print("CALLED: _get_action_dist_params")
        # Use your custom model instead of the GRU
        policy_output, value, new_hidden = self.custom_model(obs, hidden_state)
        # The line below might need adjustment based on your SB3 version
        return policy_output, value, new_hidden

class ImprovedBiLSTMNetwork(nn.Module):
    """Improved BiLSTM architecture with layer normalization and attention"""
    
    def __init__(self, model_config):
        super(ImprovedBiLSTMNetwork, self).__init__()
        
        # Extract configuration
        config_obs_dim = model_config.get("obs_dim", 1082)
        # Check if obs_dim is coming from environment
        actual_obs_dim = model_config.get("actual_obs_dim", config_obs_dim)
        # Use the actual dimension for network setup
        self.lstm_input_size = actual_obs_dim
        print(f"DEBUG - ImprovedBiLSTMNetwork using input size: {self.lstm_input_size}")
        
        action_dim = model_config.get("action_dim", 2)
        bilstm_config = model_config.get("bilstm", {})
        
        # LSTM parameters
        self.hidden_dim = bilstm_config.get("hidden_dim", 64)
        self.num_layers = bilstm_config.get("num_layers", 2)
        self.bidirectional = bilstm_config.get("bidirectional", True)
        self.sequence_length = bilstm_config.get("sequence_length", 32)
        self.dropout = bilstm_config.get("lstm_dropout", 0.1)
        
        # Bidirectional factor (2 if bidirectional, 1 otherwise)
        self.bi_factor = 2 if self.bidirectional else 1
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=self.lstm_input_size,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=self.bidirectional,
            dropout=self.dropout if self.num_layers > 1 else 0
        )
        
        # Layer normalization (helps prevent hidden state drift)
        self.layer_norm = LayerNorm(self.hidden_dim * self.bi_factor)
        
        # Attention mechanism
        self.attention_w = nn.Linear(self.hidden_dim * self.bi_factor, 1, bias=False)
        
        # Policy head (actor)
        self.policy_head = nn.Sequential(
            nn.Linear(self.hidden_dim * self.bi_factor, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
        
        # Value head (critic)
        self.value_head = nn.Sequential(
            nn.Linear(self.hidden_dim * self.bi_factor, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # Learnable initial states
        self.h0 = nn.Parameter(torch.zeros(self.num_layers * self.bi_factor, 1, self.hidden_dim))
        self.c0 = nn.Parameter(torch.zeros(self.num_layers * self.bi_factor, 1, self.hidden_dim))
        
        # Add an adapter layer if dimensions don't match expected
        expected_dim = model_config.get("obs_dim", 1082)
        actual_dim = self.lstm_input_size  # From environment

        if expected_dim != actual_dim:
            print(f"Adding adapter layer to convert {actual_dim} -> {expected_dim} features")
            self.adapter = nn.Linear(actual_dim, expected_dim)
            self.lstm_input_size = expected_dim
        else:
            self.adapter = None

    def forward(self, x, hidden=None):
        batch_size = x.shape[0]
        
        # Debug: print shape information
        if not hasattr(self, 'debug_counter'):
            self.debug_counter = 0
        self.debug_counter += 1
        
        if self.debug_counter % 100 == 0:
            print(f"Input shape: {x.shape} - Expected: [batch, {self.lstm_input_size}]")
        
        # Handle RecurrentPPO's hidden state format
        if hidden is not None:
            if self.debug_counter % 100 == 0:
                print(f"Hidden type: {type(hidden)}")
            
            # Extract hidden state from RecurrentPPO RNNStates object
            if hasattr(hidden, 'pi'):
                # It's a RecurrentPPO RNNStates object
                hidden_pi = hidden.pi[0] if len(hidden.pi) > 0 else None
                
                # Initialize default hidden state
                h0 = self.h0.repeat(1, batch_size, 1)
                c0 = self.c0.repeat(1, batch_size, 1)
                
                # Only set if we have valid hidden states
                if hidden_pi is not None:
                    # RNNStates typically has ((h, c),) structure for LSTM
                    if isinstance(hidden_pi, tuple) and len(hidden_pi) >= 2:
                        h_in, c_in = hidden_pi
                        
                        # Now reshape to match our LSTM dimensions
                        if h_in is not None:
                            # Don't repeat if h_in already has the correct first dimension
                            if h_in.shape[0] == self.num_layers * self.bi_factor:
                                h0 = h_in
                            else:
                                # Print to debug the shape we're getting
                                print(f"h_in shape: {h_in.shape}, expected first dim: {self.num_layers * self.bi_factor}")
                                # Create a new tensor with the right shape instead of repeating
                                h0 = torch.zeros(self.num_layers * self.bi_factor, batch_size, self.hidden_dim, 
                                                 device=h_in.device, dtype=h_in.dtype)
                                # Copy values from h_in to h0 (first layer only if shapes don't match)
                                layers_to_copy = min(h_in.shape[0], self.num_layers * self.bi_factor)
                                h0[:layers_to_copy] = h_in[:layers_to_copy]
                        
                        if c_in is not None:
                            # Same approach for c_in
                            if c_in.shape[0] == self.num_layers * self.bi_factor:
                                c0 = c_in
                            else:
                                c0 = torch.zeros(self.num_layers * self.bi_factor, batch_size, self.hidden_dim,
                                                 device=c_in.device, dtype=c_in.dtype)
                                layers_to_copy = min(c_in.shape[0], self.num_layers * self.bi_factor)
                                c0[:layers_to_copy] = c_in[:layers_to_copy]
                
                hidden = (h0, c0)
            elif isinstance(hidden, tuple) and len(hidden) > 0:
                # Assume it's a standard PyTorch LSTM hidden state format
                if self.debug_counter % 100 == 0:
                    print(f"Assuming standard PyTorch hidden state format")
                # Just keep it as is
    
        # Apply dimension adapter if needed
        if self.adapter is not None:
            x = self.adapter(x)
            if self.debug_counter % 100 == 0:
                print(f"After adapter shape: {x.shape}")
    
        # Reshape for sequence processing
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
    
        # Initialize hidden state if not provided or invalid
        if hidden is None:
            h0 = self.h0.repeat(1, batch_size, 1)
            c0 = self.c0.repeat(1, batch_size, 1)
            hidden = (h0, c0)
    
        # Process through LSTM
        lstm_out, new_hidden = self.lstm(x, hidden)
        
        # Apply layer normalization
        lstm_out = self.layer_norm(lstm_out)
        
        # Apply attention mechanism
        attention_scores = self.attention_w(lstm_out)
        attention_weights = F.softmax(attention_scores, dim=1)
        context_vector = torch.sum(lstm_out * attention_weights, dim=1)
        
        # Generate policy and value outputs
        policy_output = self.policy_head(context_vector)
        value_output = self.value_head(context_vector).squeeze(-1)
        
        # Convert back to RecurrentPPO-compatible format
        from sb3_contrib.common.recurrent.type_aliases import RNNStates
        
        # Extract h and c from new_hidden
        h, c = new_hidden

        # Format for RecurrentPPO buffer - it expects a specific shape
        if self.bidirectional:
            # For bidirectional LSTM, reshape to combine directions
            h_combined = h.reshape(self.num_layers, 2, batch_size, self.hidden_dim)
            c_combined = c.reshape(self.num_layers, 2, batch_size, self.hidden_dim)
            
            # Take only the last layer
            h_last_layer = h_combined[-1]  # Shape: (2, batch, hidden)
            c_last_layer = c_combined[-1]  # Shape: (2, batch, hidden)
            
            # Concatenate the two directions instead of averaging
            h_last = h_last_layer.transpose(0, 1).reshape(1, batch_size, 2 * self.hidden_dim).contiguous()
            c_last = c_last_layer.transpose(0, 1).reshape(1, batch_size, 2 * self.hidden_dim).contiguous()
        else:
            # Keep as is for non-bidirectional
            h_last = h[-1:].contiguous()  # Shape: (1, batch, hidden)
            c_last = c[-1:].contiguous()  # Shape: (1, batch, hidden)

        # Keep h_last and c_last as separate tensors (don't combine them)
        formatted_hidden = RNNStates(
            pi=(h_last.detach(), c_last.detach()),  # TWO tensors in the tuple
            vf=(h_last.detach(), c_last.detach())   # TWO tensors in the tuple
        )

        if self.debug_counter % 100 == 0:
            print(f"Final hidden state shapes - h: {h_last.shape}, c: {c_last.shape}")
        
        return policy_output, value_output, formatted_hidden