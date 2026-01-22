"""Model configuration for reasoning transformer."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """Configuration for ReasoningTransformer model."""
    
    vocab_size: int = 50257
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    d_ff: int = 3072
    max_seq_len: int = 2048
    dropout_rate: float = 0.1
    use_bias: bool = False
    layer_norm_epsilon: float = 1e-5
    activation: str = "gelu"
    
    # Reasoning-specific parameters
    use_chain_of_thought: bool = True
    reasoning_layers: Optional[int] = None  # None = use all layers
    
    def __post_init__(self):
        """Validate configuration."""
        if self.reasoning_layers is None:
            self.reasoning_layers = self.n_layers
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.reasoning_layers <= self.n_layers, "reasoning_layers cannot exceed n_layers"
