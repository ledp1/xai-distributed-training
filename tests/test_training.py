"""Tests for training framework."""

import jax
import jax.numpy as jnp
import pytest

from src.model import ModelConfig
from src.training import TrainingConfig, DistributedTrainer


def test_trainer_initialization():
    """Test trainer can be initialized."""
    model_config = ModelConfig(
        vocab_size=100,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=128,
    )
    training_config = TrainingConfig(
        batch_size=2,
        max_steps=10,
        seq_length=32,
    )
    
    trainer = DistributedTrainer(
        model_config=model_config,
        training_config=training_config,
    )
    
    assert trainer.state is not None
    assert trainer.model is not None


def test_training_step():
    """Test single training step."""
    model_config = ModelConfig(
        vocab_size=100,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=128,
    )
    training_config = TrainingConfig(
        batch_size=2,
        max_steps=10,
        seq_length=32,
    )
    
    trainer = DistributedTrainer(
        model_config=model_config,
        training_config=training_config,
    )
    
    # Create dummy batch
    batch = {
        'input_ids': jnp.ones((2, 32), dtype=jnp.int32),
        'labels': jnp.ones((2, 32), dtype=jnp.int32),
    }
    
    rng = jax.random.PRNGKey(0)
    
    # Test loss computation
    loss, metrics = trainer._compute_loss(
        trainer.state.params,
        trainer.model,
        batch,
        rng,
        training=True,
    )
    
    assert loss is not None
    assert 'loss' in metrics
    assert 'accuracy' in metrics
