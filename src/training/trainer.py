"""Distributed training framework using JAX."""

import jax
import jax.numpy as jnp
import optax
from flax import jax_utils
from flax.training import train_state, checkpoints
from flax.training.common_utils import shard
import numpy as np
from typing import Dict, Optional, Tuple, Any
from tqdm import tqdm
import os
import pickle

from ..model import ReasoningTransformer, ModelConfig
from .config import TrainingConfig


class TrainState(train_state.TrainState):
    """Extended train state with step counter."""
    step: int


class DistributedTrainer:
    """High-performance distributed trainer for reasoning models."""
    
    def __init__(
        self,
        model_config: ModelConfig,
        training_config: TrainingConfig,
    ):
        self.model_config = model_config
        self.training_config = training_config
        
        # Initialize model
        self.model = ReasoningTransformer(config=model_config)
        
        # Setup JAX devices
        self.num_devices = training_config.num_devices
        self.devices = jax.devices()[:self.num_devices]
        print(f"Using {len(self.devices)} devices: {self.devices}")
        
        # Initialize optimizer
        self.optimizer = self._create_optimizer()
        
        # Initialize model parameters
        self.state = None
        self._initialize_state()
    
    def _create_optimizer(self) -> optax.GradientTransformation:
        """Create optimizer with learning rate schedule."""
        # Learning rate schedule with warmup
        lr_schedule = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=self.training_config.learning_rate,
            warmup_steps=self.training_config.warmup_steps,
            decay_steps=self.training_config.max_steps - self.training_config.warmup_steps,
            end_value=self.training_config.learning_rate * 0.1,
        )
        
        # Optimizer
        if self.training_config.optimizer == "adamw":
            optimizer = optax.adamw(
                learning_rate=lr_schedule,
                b1=self.training_config.beta1,
                b2=self.training_config.beta2,
                eps=self.training_config.eps,
                weight_decay=self.training_config.weight_decay,
            )
        elif self.training_config.optimizer == "adam":
            optimizer = optax.adam(
                learning_rate=lr_schedule,
                b1=self.training_config.beta1,
                b2=self.training_config.beta2,
                eps=self.training_config.eps,
            )
        else:
            raise ValueError(f"Unsupported optimizer: {self.training_config.optimizer}")
        
        # Gradient clipping
        optimizer = optax.chain(
            optax.clip_by_global_norm(self.training_config.max_grad_norm),
            optimizer,
        )
        
        return optimizer
    
    def _initialize_state(self):
        """Initialize or load training state."""
        rng = jax.random.PRNGKey(42)
        
        # Create dummy input
        dummy_input = jnp.ones((1, self.training_config.seq_length), dtype=jnp.int32)
        
        # Initialize parameters
        variables = self.model.init(rng, dummy_input, training=False)
        params = variables['params']
        
        # Create train state
        self.state = TrainState.create(
            apply_fn=self.model.apply,
            params=params,
            tx=self.optimizer,
            step=0,
        )
        
        # Replicate across devices
        self.state = jax_utils.replicate(self.state, devices=self.devices)
        
        # Load checkpoint if specified
        if self.training_config.resume_from_checkpoint:
            self.load_checkpoint(self.training_config.resume_from_checkpoint)
    
    @staticmethod
    def _compute_loss(
        params: Dict,
        model: ReasoningTransformer,
        batch: Dict[str, jnp.ndarray],
        rng: jax.random.PRNGKey,
        training: bool = True,
    ) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
        """Compute loss and metrics."""
        input_ids = batch['input_ids']
        labels = batch['labels']
        
        # Forward pass
        logits = model.apply(
            {'params': params},
            input_ids,
            training=training,
            rngs={'dropout': rng} if training else {},
        )
        
        # Shift labels for next-token prediction
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        
        # Compute cross-entropy loss
        loss = optax.softmax_cross_entropy_with_integer_labels(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_labels.reshape(-1),
        )
        loss = loss.mean()
        
        # Compute accuracy
        predictions = jnp.argmax(shift_logits, axis=-1)
        accuracy = (predictions == shift_labels).mean()
        
        metrics = {
            'loss': loss,
            'accuracy': accuracy,
        }
        
        return loss, metrics
    
    def _train_step(
        self,
        state: TrainState,
        batch: Dict[str, jnp.ndarray],
        rng: jax.random.PRNGKey,
    ) -> Tuple[TrainState, Dict[str, jnp.ndarray]]:
        """Single training step."""
        rng, dropout_rng = jax.random.split(rng)
        
        def loss_fn(params):
            loss, metrics = self._compute_loss(
                params,
                self.model,
                batch,
                dropout_rng,
                training=True,
            )
            return loss, metrics
        
        # Compute gradients
        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
        (loss, metrics), grads = grad_fn(state.params)
        
        # Update parameters
        state = state.apply_gradients(grads=grads)
        state = state.replace(step=state.step + 1)
        
        return state, metrics
    
    def _eval_step(
        self,
        state: TrainState,
        batch: Dict[str, jnp.ndarray],
        rng: jax.random.PRNGKey,
    ) -> Dict[str, jnp.ndarray]:
        """Single evaluation step."""
        _, metrics = self._compute_loss(
            state.params,
            self.model,
            batch,
            rng,
            training=False,
        )
        return metrics
    
    def train(
        self,
        train_dataset,
        eval_dataset: Optional[Any] = None,
    ):
        """Main training loop."""
        # Compile training step
        p_train_step = jax.pmap(
            self._train_step,
            axis_name='batch',
            devices=self.devices,
        )
        
        # Compile evaluation step
        p_eval_step = jax.pmap(
            self._eval_step,
            axis_name='batch',
            devices=self.devices,
        )
        
        # Training RNG
        rng = jax.random.PRNGKey(0)
        rngs = jax.random.split(rng, len(self.devices))
        
        # Training loop
        step = int(jax_utils.unreplicate(self.state.step))
        progress_bar = tqdm(
            range(step, self.training_config.max_steps),
            desc="Training",
            initial=step,
        )
        
        accumulated_grads = None
        accumulated_steps = 0
        
        for step in progress_bar:
            # Get batch
            try:
                batch = next(train_dataset)
            except StopIteration:
                break
            
            # Shard batch across devices
            batch = shard(batch, devices=self.devices)
            
            # Training step
            self.state, metrics = p_train_step(self.state, batch, rngs)
            
            # Update RNGs
            rngs = jax.random.split(rngs[0], len(self.devices))
            
            # Logging
            if step % self.training_config.log_steps == 0:
                metrics = jax_utils.unreplicate(metrics)
                lr = self.optimizer.learning_rate(step)
                progress_bar.set_postfix({
                    'loss': f"{metrics['loss']:.4f}",
                    'acc': f"{metrics['accuracy']:.4f}",
                    'lr': f"{lr:.2e}",
                })
                
                if self.training_config.use_wandb:
                    import wandb
                    wandb.log({
                        'train/loss': float(metrics['loss']),
                        'train/accuracy': float(metrics['accuracy']),
                        'train/learning_rate': float(lr),
                        'step': step,
                    })
            
            # Evaluation
            if eval_dataset is not None and step % self.training_config.eval_steps == 0:
                eval_metrics = self.evaluate(eval_dataset)
                if self.training_config.use_wandb:
                    import wandb
                    wandb.log({
                        'eval/loss': float(eval_metrics['loss']),
                        'eval/accuracy': float(eval_metrics['accuracy']),
                        'step': step,
                    })
            
            # Checkpointing
            if step % self.training_config.save_steps == 0:
                self.save_checkpoint(step)
        
        # Final checkpoint
        self.save_checkpoint(step)
    
    def evaluate(self, eval_dataset) -> Dict[str, float]:
        """Evaluate model on dataset."""
        p_eval_step = jax.pmap(
            self._eval_step,
            axis_name='batch',
            devices=self.devices,
        )
        
        rng = jax.random.PRNGKey(0)
        rngs = jax.random.split(rng, len(self.devices))
        
        all_metrics = []
        eval_size = self.training_config.eval_dataset_size or len(eval_dataset)
        
        for i, batch in enumerate(eval_dataset):
            if i >= eval_size:
                break
            
            batch = shard(batch, devices=self.devices)
            metrics = p_eval_step(self.state, batch, rngs)
            metrics = jax_utils.unreplicate(metrics)
            all_metrics.append(metrics)
        
        # Average metrics
        avg_metrics = {
            k: np.mean([m[k] for m in all_metrics])
            for k in all_metrics[0].keys()
        }
        
        return avg_metrics
    
    def save_checkpoint(self, step: int):
        """Save training checkpoint."""
        state = jax_utils.unreplicate(self.state)
        checkpoints.save_checkpoint(
            ckpt_dir=self.training_config.save_dir,
            target=state,
            step=step,
            keep=self.training_config.save_total_limit,
            overwrite=True,
        )
        print(f"Saved checkpoint at step {step}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint."""
        state = checkpoints.restore_checkpoint(
            ckpt_dir=checkpoint_path,
            target=self.state,
        )
        self.state = jax_utils.replicate(state, devices=self.devices)
        step = int(jax_utils.unreplicate(self.state.step))
        print(f"Loaded checkpoint from step {step}")
