"""Tests for model architecture."""

import jax
import jax.numpy as jnp
import pytest

from src.model import ReasoningTransformer, ModelConfig


def test_model_initialization():
    """Test model can be initialized."""
    config = ModelConfig(
        vocab_size=100,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=128,
    )
    model = ReasoningTransformer(config=config)
    
    rng = jax.random.PRNGKey(42)
    dummy_input = jnp.ones((2, 32), dtype=jnp.int32)
    
    variables = model.init(rng, dummy_input, training=False)
    assert 'params' in variables


def test_model_forward():
    """Test model forward pass."""
    config = ModelConfig(
        vocab_size=100,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=128,
    )
    model = ReasoningTransformer(config=config)
    
    rng = jax.random.PRNGKey(42)
    dummy_input = jnp.ones((2, 32), dtype=jnp.int32)
    
    variables = model.init(rng, dummy_input, training=False)
    output = model.apply(
        {'params': variables['params']},
        dummy_input,
        training=False,
    )
    
    assert output.shape == (2, 32, 100)  # (batch, seq, vocab)


def test_model_generation():
    """Test text generation."""
    config = ModelConfig(
        vocab_size=100,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=128,
    )
    model = ReasoningTransformer(config=config)
    
    rng = jax.random.PRNGKey(42)
    dummy_input = jnp.ones((1, 10), dtype=jnp.int32)
    
    variables = model.init(rng, dummy_input, training=False)
    
    generated = model.generate(
        variables['params'],
        dummy_input,
        max_length=20,
        rng=rng,
    )
    
    assert generated.shape[1] == 20
    assert generated.shape[0] == 1
