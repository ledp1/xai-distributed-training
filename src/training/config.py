"""Training configuration."""

from dataclasses import dataclass
from typing import Optional
import os


@dataclass
class TrainingConfig:
    """Configuration for distributed training."""
    
    # Model
    model_config_path: Optional[str] = None
    
    # Training hyperparameters
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 1000
    max_steps: int = 100000
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    
    # Optimization
    optimizer: str = "adamw"  # adamw, adam, sgd
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    
    # Mixed precision
    use_mixed_precision: bool = True
    
    # Distributed training
    num_devices: Optional[int] = None  # Auto-detect if None
    data_parallel_axis: str = "batch"
    
    # Data
    data_path: str = "data"
    seq_length: int = 2048
    num_workers: int = 4
    prefetch_factor: int = 2
    
    # Checkpointing
    save_dir: str = "checkpoints"
    save_steps: int = 1000
    save_total_limit: int = 3
    resume_from_checkpoint: Optional[str] = None
    
    # Logging
    log_dir: str = "logs"
    log_steps: int = 10
    eval_steps: int = 500
    use_wandb: bool = False
    wandb_project: str = "xai-training"
    wandb_entity: Optional[str] = None
    
    # Evaluation
    eval_batch_size: int = 4
    eval_dataset_size: Optional[int] = None
    
    def __post_init__(self):
        """Set defaults based on environment."""
        if self.num_devices is None:
            try:
                import jax
                self.num_devices = len(jax.devices())
            except:
                self.num_devices = 1
        
        # Create directories
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
