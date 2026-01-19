"""
LLM Finetuning Script for Claude Code Tool Call Format Conversion using Modal GPU
This script finetunes a model using Unsloth on Modal to convert various tool call formats
to the Claude Code XML-based tool call template.

Default model: Qwen2.5-1.5B-Instruct (excellent function calling support, stable with Unsloth)

Usage:
    modal run finetuning.py                                   # Train on full dataset (52k+ samples)
    modal run finetuning.py --num-train-epochs 5              # Train for 5 epochs
    modal run finetuning.py --max-samples 1000                # Quick test with 1k samples
    modal run finetuning.py --model-name "unsloth/Llama-3.2-1B-Instruct-bnb-4bit"
"""

import pathlib
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import modal

app = modal.App("claude-tool-call-finetune")

# ============================================================================
# MODAL CONTAINER IMAGE CONFIGURATION
# ============================================================================

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .uv_pip_install(
        "torch",
        "transformers",
        "accelerate",
        "datasets",
        "peft",
        "trl",
        "huggingface_hub",
        "hf-transfer",
        "lxml",
        "numpy",
        "unsloth[cu128-torch270] @ git+https://github.com/unslothai/unsloth.git",
    )
    .env({"HF_HOME": "/model_cache", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_file("dataset_processor.py", "/root/dataset_processor.py")
    .add_local_file("model_loader.py", "/root/model_loader.py")
    .add_local_file("model_trainer.py", "/root/model_trainer.py")
    .add_local_file("model_tester.py", "/root/model_tester.py")
    .add_local_file("train_distributed.py", "/root/train_distributed.py")
)

with train_image.imports():
    from unsloth import FastLanguageModel
    import torch

# ============================================================================
# MODAL VOLUME CONFIGURATION
# ============================================================================

model_cache_volume = modal.Volume.from_name(
    "claude-model-cache", create_if_missing=True
)
dataset_cache_volume = modal.Volume.from_name(
    "claude-dataset-cache", create_if_missing=True
)
checkpoint_volume = modal.Volume.from_name(
    "claude-checkpoints", create_if_missing=True
)

# GPU Configuration
NUM_GPU = 4
GPU_TYPE = f"L40S:{str(NUM_GPU)}"  # 8x A100-80GB for DDP training
TIMEOUT_HOURS = 12
MAX_RETRIES = 2


# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

@dataclass
class TrainingConfig:
    """Configuration for Claude Code tool call finetuning."""

    # Model and dataset selection
    model_name: str
    dataset_name: str
    max_seq_length: int
    load_in_4bit: bool
    max_samples: Optional[int] = None

    # LoRA configuration
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    lora_bias: str = "none"
    use_rslora: bool = False

    # Training hyperparameters
    optim: str = "adamw_8bit"
    batch_size: int = 2
    gradient_accumulation_steps: int = 1  # For 8 GPUs: 2×8×1=16 effective batch size
    packing: bool = True
    use_gradient_checkpointing: str = "unsloth"
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05  # Unsloth recommends 5-10% of training
    weight_decay: float = 0.01
    num_train_epochs: int = 3
    logging_steps: int = 10

    # Experiment management
    seed: int = 42
    experiment_name: Optional[str] = None
    enable_wandb: bool = False
    skip_eval: bool = False

    def __post_init__(self):
        if self.experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            model_short = self.model_name.split("/")[-1]
            self.experiment_name = f"claude-{model_short}-r{self.lora_r}-{timestamp}"


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_structured_paths(config: TrainingConfig):
    """Create structured paths within the mounted volumes for organized storage."""
    # Include max_samples in cache path to avoid loading wrong cached data
    sample_suffix = f"_samples-{config.max_samples}" if config.max_samples else "_samples-all"
    dataset_cache_path = (
        pathlib.Path("/dataset_cache")
        / "datasets"
        / (config.dataset_name.replace("/", "--") + sample_suffix)
    )
    checkpoint_path = (
        pathlib.Path("/checkpoints") / "experiments" / config.experiment_name
    )

    return {
        "dataset_cache": dataset_cache_path,
        "checkpoints": checkpoint_path,
    }


# ============================================================================
# MAIN TRAINING FUNCTION (runs on Modal GPU)
# ============================================================================

@app.function(
    image=train_image,
    gpu=GPU_TYPE,
    volumes={
        "/model_cache": model_cache_volume,
        "/dataset_cache": dataset_cache_volume,
        "/checkpoints": checkpoint_volume,
    },
    timeout=TIMEOUT_HOURS * 60 * 60,
    retries=modal.Retries(initial_delay=0.0, max_retries=MAX_RETRIES),
    single_use_containers=True,
)
def finetune(config: TrainingConfig):
    """Main finetuning function that runs on Modal GPU with DDP."""
    import json
    import subprocess
    import sys
    import torch
    from dataclasses import asdict

    print("="*80)
    print("CLAUDE CODE TOOL CALL FINETUNING ON MODAL (Multi-GPU DDP)")
    print("="*80)

    # Detect number of GPUs
    num_gpus = torch.cuda.device_count()
    print(f"\nDetected {num_gpus} GPUs")

    if num_gpus > 1:
        print(f"Launching distributed training with torchrun (nproc_per_node={num_gpus})")

        # Save config to temporary JSON file
        config_path = "/tmp/training_config.json"
        with open(config_path, "w") as f:
            json.dump(asdict(config), f)

        # Launch training with torchrun for DDP
        cmd = [
            "torchrun",
            f"--nproc_per_node={num_gpus}",
            "--nnodes=1",
            "--node_rank=0",
            "--master_addr=localhost",
            "--master_port=29500",
            "/root/train_distributed.py",
            "--config", config_path
        ]

        print(f"\nExecuting: {' '.join(cmd)}\n")
        print("="*80)

        result = subprocess.run(
            cmd,
            stdout=sys.stdout,
            stderr=sys.stderr,
            check=True
        )

        return config.experiment_name

    else:
        # Fallback to single-GPU training
        print("Single GPU detected, using standard training (no DDP)")
        from dataset_processor import DatasetProcessor
        from model_loader import ModelLoader
        from model_trainer import ModelTrainer

        paths = get_structured_paths(config)

        if config.enable_wandb:
            try:
                import wandb
                wandb.init(
                    project="claude-tool-call-finetune",
                    name=config.experiment_name,
                    config=asdict(config),
                )
            except ImportError:
                print("Warning: wandb not installed.")
                config.enable_wandb = False

        print("\n[1/4] Setting up model and tokenizer...")
        model_loader = ModelLoader(config)
        model, tokenizer = model_loader.load_model_and_tokenizer()

        print("\n[2/4] Loading and processing dataset...")
        dataset_processor = DatasetProcessor(config, paths, tokenizer)
        train_dataset, eval_dataset = dataset_processor.load_and_process()

        print("\n[3/4] Configuring model for training...")
        model = model_loader.setup_for_training(model)

        print("\n[4/4] Training model...")
        trainer = ModelTrainer(config, paths)
        experiment_name = trainer.train(model, tokenizer, train_dataset, eval_dataset)

        if config.enable_wandb:
            try:
                import wandb
                wandb.finish()
            except (ImportError, NameError):
                pass

        return experiment_name


# ============================================================================
# MODEL TESTING FUNCTION
# ============================================================================

@app.function(
    image=train_image,
    gpu=GPU_TYPE,
    volumes={
        "/model_cache": model_cache_volume,
        "/checkpoints": checkpoint_volume,
    },
    timeout=30 * 60,
)
def test_model(experiment_name: str, test_prompts: list = None):
    """Test the finetuned model on sample function calling prompts."""
    from model_tester import ModelTester

    tester = ModelTester(experiment_name)
    results = tester.run_tests(test_prompts)
    return results


# ============================================================================
# CLI ENTRYPOINT (runs locally, dispatches to Modal GPU)
# ============================================================================

@app.local_entrypoint()
def main(
    model_name: str = "LiquidAI/LFM2.5-1.2B-Instruct",
    dataset_name: str = "glaiveai/glaive-function-calling-v2",
    max_seq_length: int = 2048,
    load_in_4bit: bool = False,
    max_samples: Optional[int] = None,
    lora_r: int = 16,
    lora_alpha: int = 16,
    lora_dropout: float = 0,
    lora_bias: str = "none",
    use_rslora: bool = False,
    optim: str = "adamw_8bit",
    batch_size: int = 2,
    gradient_accumulation_steps: int = 1,
    packing: bool = True,
    use_gradient_checkpointing: str = "unsloth",
    learning_rate: float = 2e-4,
    lr_scheduler_type: str = "cosine",
    warmup_ratio: float = 0.05,
    weight_decay: float = 0.01,
    num_train_epochs: int = 1,
    logging_steps: int = 10,
    seed: int = 42,
    experiment_name: Optional[str] = None,
    enable_wandb: bool = False,
    skip_eval: bool = False,
    skip_test: bool = False,
):
    """
    Finetune an LLM to convert tool calls to Claude Code format using Modal GPU.

    Example usage:
        modal run finetuning.py                                        # Train on full dataset
        modal run finetuning.py --num-train-epochs 5                   # Train for 5 epochs
        modal run finetuning.py --max-samples 1000                     # Quick test with 1k samples
        modal run finetuning.py --model-name "unsloth/Llama-3.2-1B-Instruct-bnb-4bit"
        modal run finetuning.py --skip-test                            # Skip inference testing after training

    Recommended models (all Unsloth-optimized, 4bit quantized):
        - unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit (default, excellent for function calling)
        - unsloth/Llama-3.2-1B-Instruct-bnb-4bit (smaller, very stable)
        - unsloth/mistral-7b-instruct-v0.3-bnb-4bit (larger, high quality)

    Recommended datasets:
        - glaiveai/glaive-function-calling-v2 (52k+ samples, default)
        - NousResearch/hermes-function-calling-v1 (multi-turn)
        - Salesforce/xlam-function-calling-60k (high quality)

    After training, the model is automatically tested with sample function calling prompts
    unless --skip-test is specified.
    """

    config = TrainingConfig(
        model_name=model_name,
        dataset_name=dataset_name,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
        max_samples=max_samples,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lora_bias=lora_bias,
        use_rslora=use_rslora,
        optim=optim,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        packing=packing,
        use_gradient_checkpointing=use_gradient_checkpointing,
        learning_rate=learning_rate,
        lr_scheduler_type=lr_scheduler_type,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        num_train_epochs=num_train_epochs,
        logging_steps=logging_steps,
        seed=seed,
        experiment_name=experiment_name,
        enable_wandb=enable_wandb,
        skip_eval=skip_eval,
    )

    print("="*80)
    print("STARTING CLAUDE CODE TOOL CALL FINETUNING ON MODAL")
    print("="*80)
    print(f"Experiment: {config.experiment_name}")
    print(f"Model: {config.model_name}")
    print(f"Dataset: {config.dataset_name}")
    print(f"Max samples: {config.max_samples or 'All'}")
    print(f"Training epochs: {config.num_train_epochs}")
    print(f"LoRA config: rank={config.lora_r}, alpha={config.lora_alpha}")
    print(f"Per-device batch size: {config.batch_size}, gradient accumulation: {config.gradient_accumulation_steps}")
    print(f"Effective batch size ({NUM_GPU} GPUs): {config.batch_size * NUM_GPU * config.gradient_accumulation_steps}")
    print(f"GPU: {GPU_TYPE}")
    print("="*80 + "\n")

    # Launch training on Modal GPU
    experiment_name = finetune.remote(config)

    print("\n" + "="*80)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print(f"Experiment: {experiment_name}")
    print("="*80)

    # Test the model (unless skipped)
    if not skip_test:
        print("\n" + "="*80)
        print("TESTING THE TRAINED MODEL")
        print("="*80)
        print("\nRunning inference tests on the finetuned model...\n")

        test_results = test_model.remote(experiment_name)

        print("\n" + "="*80)
        print("ALL TASKS COMPLETED!")
        print("="*80)
        print(f"\nExperiment: {experiment_name}")
        print(f"Test results: {len(test_results)} prompts tested")
    else:
        print("\n" + "="*80)
        print("TRAINING COMPLETED!")
        print("="*80)
        print(f"\nExperiment: {experiment_name}")
        print("(Testing skipped)")

    print("\nNext steps:")
    print("  - Use main.py for automated GGUF conversion")
    print("  - Or manually: modal run merge_and_convert_modal.py --experiment-name {experiment_name}".format(experiment_name=experiment_name))
    print("\nTo view logs:")
    print("  modal app logs claude-tool-call-finetune")
