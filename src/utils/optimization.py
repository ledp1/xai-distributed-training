"""Performance optimization utilities."""

import jax
import jax.numpy as jnp
from typing import Dict, Any, Tuple, Optional
from flax.core import freeze, unfreeze


def apply_mixed_precision(
    params: Dict[str, Any],
    compute_dtype: jnp.dtype = jnp.float16,
    param_dtype: jnp.dtype = jnp.float32,
) -> Dict[str, Any]:
    """Apply mixed precision to model parameters.
    
    Args:
        params: Model parameters
        compute_dtype: Dtype for computation (typically float16)
        param_dtype: Dtype for storing parameters (typically float32)
    
    Returns:
        Parameters with mixed precision applied
    """
    def cast_tree(tree, dtype):
        """Recursively cast tree to dtype."""
        if isinstance(tree, dict):
            return {k: cast_tree(v, dtype) for k, v in tree.items()}
        elif isinstance(tree, (list, tuple)):
            return type(tree)(cast_tree(item, dtype) for item in tree)
        elif hasattr(tree, 'dtype'):
            return tree.astype(dtype)
        else:
            return tree
    
    # Cast parameters to param_dtype (keep as float32)
    params = cast_tree(params, param_dtype)
    
    return params


def gradient_accumulation(
    grads: Dict[str, Any],
    accumulated_grads: Optional[Dict[str, Any]],
    accumulation_steps: int,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], bool]:
    """Accumulate gradients over multiple steps.
    
    Args:
        grads: Current step gradients
        accumulated_grads: Previously accumulated gradients
        accumulation_steps: Number of steps to accumulate over
    
    Returns:
        Tuple of (updated accumulated grads, normalized grads, should_update)
    """
    if accumulated_grads is None:
        accumulated_grads = jax.tree_map(lambda x: jnp.zeros_like(x), grads)
    
    # Add current gradients
    accumulated_grads = jax.tree_map(
        lambda acc, curr: acc + curr,
        accumulated_grads,
        grads,
    )
    
    # Check if we should update
    step_count = accumulated_grads.get('_step_count', 0) + 1
    should_update = (step_count % accumulation_steps == 0)
    
    if should_update:
        # Normalize by accumulation steps
        normalized_grads = jax.tree_map(
            lambda x: x / accumulation_steps,
            accumulated_grads,
        )
        # Reset accumulated gradients
        accumulated_grads = jax.tree_map(lambda x: jnp.zeros_like(x), grads)
        accumulated_grads['_step_count'] = 0
        return accumulated_grads, normalized_grads, True
    else:
        accumulated_grads['_step_count'] = step_count
        return accumulated_grads, None, False


def compile_with_xla(
    fn,
    static_argnums=None,
    static_argnames=None,
):
    """Compile function with XLA optimizations."""
    return jax.jit(
        fn,
        static_argnums=static_argnums,
        static_argnames=static_argnames,
        backend='gpu' if jax.devices()[0].platform == 'gpu' else 'cpu',
    )


def shard_data_parallel(
    batch: Dict[str, jnp.ndarray],
    num_devices: int,
) -> Dict[str, jnp.ndarray]:
    """Shard batch for data parallel training."""
    def shard_array(arr):
        """Shard array across devices."""
        batch_size = arr.shape[0]
        per_device = batch_size // num_devices
        shards = []
        for i in range(num_devices):
            start = i * per_device
            end = start + per_device
            shards.append(arr[start:end])
        return jnp.array(shards)
    
    return {k: shard_array(v) for k, v in batch.items()}
