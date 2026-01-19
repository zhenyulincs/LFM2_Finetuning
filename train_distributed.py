"""
Distributed Training Script for Multi-GPU DDP
This script is launched by torchrun for distributed training.

IMPORTANT: Unsloth must be imported FIRST before transformers, peft, or trl
to ensure all optimizations are properly applied.
"""

# Import Unsloth FIRST before any other ML libraries
try:
    from unsloth import FastLanguageModel
    import torch
except ImportError:
    print("Warning: Unsloth not available, training may be slower")

import argparse
import json
import os
import pathlib
from dataclasses import asdict, dataclass
from typing import Optional

# Now safe to import modules that depend on transformers/peft/trl
from dataset_processor import DatasetProcessor
from model_loader import ModelLoader
from model_trainer import ModelTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config JSON file")
    args = parser.parse_args()

    # Load config from JSON
    with open(args.config, "r") as f:
        config_dict = json.load(f)

    # Recreate TrainingConfig from dict
    @dataclass
    class TrainingConfig:
        model_name: str
        dataset_name: str
        max_seq_length: int
        load_in_4bit: bool
        max_samples: Optional[int] = None
        lora_r: int = 16
        lora_alpha: int = 16
        lora_dropout: float = 0.0
        lora_bias: str = "none"
        use_rslora: bool = False
        optim: str = "adamw_8bit"
        batch_size: int = 2
        gradient_accumulation_steps: int = 1
        packing: bool = True
        use_gradient_checkpointing: str = "unsloth"
        learning_rate: float = 2e-4
        lr_scheduler_type: str = "cosine"
        warmup_ratio: float = 0.05
        weight_decay: float = 0.01
        num_train_epochs: int = 3
        logging_steps: int = 10
        seed: int = 42
        experiment_name: Optional[str] = None
        enable_wandb: bool = False
        skip_eval: bool = False

    config = TrainingConfig(**config_dict)

    print("="*80)
    print("CLAUDE CODE TOOL CALL FINETUNING - DISTRIBUTED TRAINING")
    print(f"Process rank: {os.environ.get('RANK', '0')} / {os.environ.get('WORLD_SIZE', '1')}")
    print("="*80)

    # Get paths
    sample_suffix = f"_samples-{config.max_samples}" if config.max_samples else "_samples-all"
    dataset_cache_path = (
        pathlib.Path("/dataset_cache")
        / "datasets"
        / (config.dataset_name.replace("/", "--") + sample_suffix)
    )
    checkpoint_path = pathlib.Path("/checkpoints") / "experiments" / config.experiment_name

    paths = {
        "dataset_cache": dataset_cache_path,
        "checkpoints": checkpoint_path,
    }

    # Initialize Weights & Biases if enabled
    if config.enable_wandb:
        try:
            import wandb
            # Only rank 0 should init wandb
            if int(os.environ.get("RANK", "0")) == 0:
                wandb.init(
                    project="claude-tool-call-finetune",
                    name=config.experiment_name,
                    config=asdict(config),
                )
        except ImportError:
            print("Warning: wandb not installed.")
            config.enable_wandb = False

    # Step 1: Load model and tokenizer
    print("\n[1/4] Setting up model and tokenizer...")
    model_loader = ModelLoader(config)
    model, tokenizer = model_loader.load_model_and_tokenizer()

    # Step 2: Load and process dataset
    print("\n[2/4] Loading and processing dataset...")
    dataset_processor = DatasetProcessor(config, paths, tokenizer)
    train_dataset, eval_dataset = dataset_processor.load_and_process()

    # Step 3: Setup model with LoRA
    print("\n[3/4] Configuring model for training...")
    model = model_loader.setup_for_training(model)

    # Step 4: Train the model
    print("\n[4/4] Training model...")
    trainer = ModelTrainer(config, paths)
    experiment_name = trainer.train(model, tokenizer, train_dataset, eval_dataset)

    if config.enable_wandb:
        try:
            import wandb
            if int(os.environ.get("RANK", "0")) == 0:
                wandb.finish()
        except (ImportError, NameError):
            pass

    return experiment_name

if __name__ == "__main__":
    main()
