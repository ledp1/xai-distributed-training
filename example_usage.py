#!/usr/bin/env python3
"""Example usage of the distributed training framework."""

import jax
import jax.numpy as jnp
from src.model import ModelConfig, ReasoningTransformer
from src.training import TrainingConfig, DistributedTrainer
from src.data import create_dataloader, create_tokenizer


def main():
    """Example training setup."""
    print("🚀 x.ai Distributed Training Framework")
    print("=" * 50)
    
    # Check available devices
    devices = jax.devices()
    print(f"Available devices: {devices}")
    print(f"Number of devices: {len(devices)}")
    
    # Model configuration
    model_config = ModelConfig(
        vocab_size=50257,
        d_model=768,
        n_layers=12,
        n_heads=12,
        d_ff=3072,
        max_seq_len=2048,
        dropout_rate=0.1,
        use_chain_of_thought=True,
    )
    
    print("\n📊 Model Configuration:")
    print(f"  - Vocabulary size: {model_config.vocab_size}")
    print(f"  - Model dimension: {model_config.d_model}")
    print(f"  - Number of layers: {model_config.n_layers}")
    print(f"  - Number of heads: {model_config.n_heads}")
    print(f"  - FFN dimension: {model_config.d_ff}")
    print(f"  - Max sequence length: {model_config.max_seq_len}")
    
    # Training configuration
    training_config = TrainingConfig(
        batch_size=8,
        learning_rate=3e-4,
        max_steps=1000,  # Reduced for example
        seq_length=2048,
        save_steps=100,
        log_steps=10,
        eval_steps=100,
        use_wandb=False,  # Set to True if you have WandB set up
    )
    
    print("\n⚙️  Training Configuration:")
    print(f"  - Batch size: {training_config.batch_size}")
    print(f"  - Learning rate: {training_config.learning_rate}")
    print(f"  - Max steps: {training_config.max_steps}")
    print(f"  - Sequence length: {training_config.seq_length}")
    print(f"  - Number of devices: {training_config.num_devices}")
    
    # Initialize trainer
    print("\n🔧 Initializing trainer...")
    trainer = DistributedTrainer(
        model_config=model_config,
        training_config=training_config,
    )
    print("✅ Trainer initialized!")
    
    # Create tokenizer
    print("\n📝 Creating tokenizer...")
    tokenizer = create_tokenizer(vocab_size=model_config.vocab_size)
    print("✅ Tokenizer created!")
    
    # Create data loaders
    print("\n📦 Creating data loaders...")
    print("   (Using dummy dataset for demonstration)")
    train_loader = create_dataloader(
        data_path="data",
        tokenizer=tokenizer,
        batch_size=training_config.batch_size,
        seq_length=training_config.seq_length,
        shuffle=True,
    )
    
    eval_loader = create_dataloader(
        data_path="data",
        tokenizer=tokenizer,
        batch_size=training_config.eval_batch_size,
        seq_length=training_config.seq_length,
        shuffle=False,
    )
    print("✅ Data loaders created!")
    
    # Example: Run a few training steps
    print("\n🏋️  Running example training steps...")
    print("   (This is a demonstration - replace with actual training loop)")
    
    # Uncomment to actually train:
    # trainer.train(train_loader, eval_loader)
    
    print("\n✨ Setup complete!")
    print("\nTo start training, run:")
    print("  python train.py --data_path /path/to/your/data")
    print("\nOr with custom config:")
    print("  python train.py --config config.yaml")


if __name__ == "__main__":
    main()
