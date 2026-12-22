import yaml
import os

def load_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def merge_args_into_config(args, config):
    """
    Override config values with command line args if provided.
    Simple implementation: assume args structure matches flat config or specific keys.
    """
    # This can be expanded. For now we assume config is the source of truth
    # and args only provides the config path.
    return config
