#!/usr/bin/env python3
"""Training script for reasoning transformer model."""

import argparse
import yaml
from pathlib import Path

from src.model import ModelConfig, ReasoningTransformer
from src.training import TrainingConfig, DistributedTrainer
from src.data import create_dataloader, create_tokenizer


def main():
    parser = argparse.ArgumentParser(description="Train reasoning transformer")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="data",
        help="Path to training data",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    
    args = parser.parse_args()
    
    # Load configs
    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        model_config = ModelConfig(**config.get('model', {}))
        training_config = TrainingConfig(**config.get('training', {}))
    else:
        # Default configs
        model_config = ModelConfig(
            vocab_size=50257,
            d_model=768,
            n_layers=12,
            n_heads=12,
            d_ff=3072,
            max_seq_len=2048,
        )
        training_config = TrainingConfig(
            batch_size=8,
            learning_rate=3e-4,
            max_steps=100000,
            data_path=args.data_path,
        )
    
    if args.resume:
        training_config.resume_from_checkpoint = args.resume
    
    # Initialize trainer
    trainer = DistributedTrainer(
        model_config=model_config,
        training_config=training_config,
    )
    
    # Create tokenizer
    tokenizer = create_tokenizer(vocab_size=model_config.vocab_size)
    
    # Create data loaders
    train_loader = create_dataloader(
        data_path=training_config.data_path,
        tokenizer=tokenizer,
        batch_size=training_config.batch_size,
        seq_length=training_config.seq_length,
        shuffle=True,
    )
    
    eval_loader = create_dataloader(
        data_path=training_config.data_path,
        tokenizer=tokenizer,
        batch_size=training_config.eval_batch_size,
        seq_length=training_config.seq_length,
        shuffle=False,
    )
    
    # Initialize wandb if enabled
    if training_config.use_wandb:
        import wandb
        wandb.init(
            project=training_config.wandb_project,
            entity=training_config.wandb_entity,
            config={
                'model': model_config.__dict__,
                'training': training_config.__dict__,
            },
        )
    
    # Train
    print("Starting training...")
    trainer.train(train_loader, eval_loader)
    print("Training complete!")


if __name__ == "__main__":
    main()
