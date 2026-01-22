"""Transformer-based reasoning model implementation using JAX/Flax."""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Optional, Tuple
import numpy as np

from .config import ModelConfig


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism."""
    
    config: ModelConfig
    
    def setup(self):
        self.d_k = self.config.d_model // self.config.n_heads
        
        self.q_proj = nn.Dense(
            self.config.d_model,
            use_bias=self.config.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )
        self.k_proj = nn.Dense(
            self.config.d_model,
            use_bias=self.config.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )
        self.v_proj = nn.Dense(
            self.config.d_model,
            use_bias=self.config.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )
        self.out_proj = nn.Dense(
            self.config.d_model,
            use_bias=self.config.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )
        self.dropout = nn.Dropout(rate=self.config.dropout_rate)
    
    def __call__(
        self,
        x: jnp.ndarray,
        mask: Optional[jnp.ndarray] = None,
        training: bool = False,
    ) -> jnp.ndarray:
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape for multi-head attention
        q = q.reshape(batch_size, seq_len, self.config.n_heads, self.d_k).transpose(0, 2, 1, 3)
        k = k.reshape(batch_size, seq_len, self.config.n_heads, self.d_k).transpose(0, 2, 1, 3)
        v = v.reshape(batch_size, seq_len, self.config.n_heads, self.d_k).transpose(0, 2, 1, 3)
        
        # Scaled dot-product attention
        scores = jnp.einsum('bhqd,bhkd->bhqk', q, k) / jnp.sqrt(self.d_k)
        
        # Apply mask if provided
        if mask is not None:
            scores = jnp.where(mask, scores, -1e9)
        
        attn_weights = nn.softmax(scores, axis=-1)
        attn_weights = self.dropout(attn_weights, deterministic=not training)
        
        # Apply attention to values
        attn_output = jnp.einsum('bhqk,bhkd->bhqd', attn_weights, v)
        
        # Reshape and project
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, self.config.d_model)
        output = self.out_proj(attn_output)
        output = self.dropout(output, deterministic=not training)
        
        return output


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""
    
    config: ModelConfig
    
    def setup(self):
        self.ff1 = nn.Dense(
            self.config.d_ff,
            use_bias=self.config.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )
        self.ff2 = nn.Dense(
            self.config.d_model,
            use_bias=self.config.use_bias,
            kernel_init=nn.initializers.xavier_uniform(),
        )
        self.dropout = nn.Dropout(rate=self.config.dropout_rate)
        
        # Activation function
        if self.config.activation == "gelu":
            self.activation = nn.gelu
        elif self.config.activation == "relu":
            self.activation = nn.relu
        else:
            raise ValueError(f"Unsupported activation: {self.config.activation}")
    
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        x = self.ff1(x)
        x = self.activation(x)
        x = self.dropout(x, deterministic=not training)
        x = self.ff2(x)
        x = self.dropout(x, deterministic=not training)
        return x


class TransformerBlock(nn.Module):
    """Single transformer block with attention and feed-forward."""
    
    config: ModelConfig
    
    def setup(self):
        self.attention = MultiHeadAttention(config=self.config)
        self.ff = FeedForward(config=self.config)
        self.norm1 = nn.LayerNorm(epsilon=self.config.layer_norm_epsilon)
        self.norm2 = nn.LayerNorm(epsilon=self.config.layer_norm_epsilon)
    
    def __call__(
        self,
        x: jnp.ndarray,
        mask: Optional[jnp.ndarray] = None,
        training: bool = False,
    ) -> jnp.ndarray:
        # Pre-norm architecture
        residual = x
        x = self.norm1(x)
        x = self.attention(x, mask=mask, training=training)
        x = residual + x
        
        residual = x
        x = self.norm2(x)
        x = self.ff(x, training=training)
        x = residual + x
        
        return x


class ReasoningTransformer(nn.Module):
    """Transformer model optimized for reasoning tasks with chain-of-thought capabilities."""
    
    config: ModelConfig
    
    def setup(self):
        self.embedding = nn.Embed(
            num_embeddings=self.config.vocab_size,
            features=self.config.d_model,
            embedding_init=nn.initializers.normal(stddev=0.02),
        )
        self.pos_embedding = nn.Embed(
            num_embeddings=self.config.max_seq_len,
            features=self.config.d_model,
            embedding_init=nn.initializers.normal(stddev=0.02),
        )
        
        self.blocks = [
            TransformerBlock(config=self.config)
            for _ in range(self.config.n_layers)
        ]
        
        self.norm = nn.LayerNorm(epsilon=self.config.layer_norm_epsilon)
        self.dropout = nn.Dropout(rate=self.config.dropout_rate)
        
        # Output head
        self.head = nn.Dense(
            self.config.vocab_size,
            use_bias=False,
            kernel_init=nn.initializers.normal(stddev=0.02),
        )
    
    def __call__(
        self,
        input_ids: jnp.ndarray,
        mask: Optional[jnp.ndarray] = None,
        training: bool = False,
    ) -> jnp.ndarray:
        batch_size, seq_len = input_ids.shape
        
        # Create causal mask if not provided
        if mask is None:
            mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))
            mask = jnp.broadcast_to(mask[None, None, :, :], (batch_size, 1, seq_len, seq_len))
        
        # Token embeddings
        x = self.embedding(input_ids)
        
        # Position embeddings
        positions = jnp.arange(seq_len)[None, :]
        pos_emb = self.pos_embedding(positions)
        x = x + pos_emb
        
        x = self.dropout(x, deterministic=not training)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x, mask=mask, training=training)
        
        # Final layer norm
        x = self.norm(x)
        
        # Output logits
        logits = self.head(x)
        
        return logits
    
    def generate(
        self,
        params: dict,
        input_ids: jnp.ndarray,
        max_length: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        rng: Optional[jax.random.PRNGKey] = None,
    ) -> jnp.ndarray:
        """Generate text using the model."""
        if rng is None:
            rng = jax.random.PRNGKey(0)
        
        def step(carry, _):
            input_ids, rng = carry
            logits = self.apply({'params': params}, input_ids, training=False)
            
            # Get logits for last token
            next_token_logits = logits[:, -1, :] / temperature
            
            # Top-k sampling
            if top_k > 0:
                top_k_logits, top_k_indices = jax.lax.top_k(next_token_logits, top_k)
                # Create mask for top-k
                top_k_mask = jnp.full_like(next_token_logits, -jnp.inf)
                top_k_mask = top_k_mask.at[jnp.arange(len(top_k_indices))[:, None], top_k_indices].set(top_k_logits)
                next_token_logits = top_k_mask
            
            # Sample
            probs = nn.softmax(next_token_logits, axis=-1)
            rng, sample_rng = jax.random.split(rng)
            next_token = jax.random.categorical(sample_rng, probs, axis=-1)
            
            # Append to input_ids
            next_token = next_token[:, None]
            input_ids = jnp.concatenate([input_ids, next_token], axis=1)
            
            return (input_ids, rng), next_token
        
        # Run generation loop
        (output_ids, _), _ = jax.lax.scan(step, (input_ids, rng), None, length=max_length - input_ids.shape[1])
        
        return output_ids
