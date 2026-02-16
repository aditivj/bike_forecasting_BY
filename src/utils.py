import yaml
import logging
import os

def load_params(path="params.yaml"):
    """Centralized YAML loader."""
    with open(path, "r") as f:
        return yaml.safe_load(f)

def setup_logger(name, log_file):
    """Unified logging configuration for all modules."""
    os.makedirs('logs', exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # File Handler
    fh = logging.FileHandler(os.path.join('logs', log_file))
    fh.setFormatter(formatter)
    
    # Console Handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    
    if not logger.handlers:
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger