# Claude Code Tool Call Finetuning

Refactored finetuning pipeline with modular architecture.

## Project Structure

```
liteLLM/
├── finetuning.py          # Main orchestration script (Modal entrypoint)
├── train_distributed.py   # Distributed training script (called by torchrun)
├── dataset_processor.py   # Dataset loading and preprocessing
├── model_loader.py         # Model and tokenizer loading with LoRA
├── model_trainer.py        # Training loop and checkpoint management
├── model_tester.py         # Inference testing and XML validation
└── finetuning_old.py      # Original monolithic version (backup)
```

## Architecture

### 1. **DatasetProcessor** (`dataset_processor.py`)
Handles all dataset operations:
- Loading datasets from HuggingFace
- Normalizing different dataset formats (glaiveai, hermes, etc.)
- Applying chat templates
- Caching to Modal volumes
- Filtering invalid examples

### 2. **ModelLoader** (`model_loader.py`)
Manages model lifecycle:
- Loading base models with Unsloth
- Configuring LoRA adapters
- Loading trained models for inference

### 3. **ModelTrainer** (`model_trainer.py`)
Handles training process:
- Creating training arguments
- Managing checkpoints and resumption
- Running the SFTTrainer
- Saving final models

### 4. **ModelTester** (`model_tester.py`)
Tests trained models:
- Running inference on test prompts
- Validating Claude Code XML format:
  ```xml
  <function_calls>
  <invoke name="function_name">
  <parameter name="param_name">value</parameter>
  </invoke>
  </function_calls>
  ```
- Generating pass/fail reports

### 5. **Main Orchestrator** (`finetuning.py`)
Coordinates everything:
- Modal configuration and volumes
- Training configuration dataclass
- Multi-GPU detection and DDP setup
- Launches torchrun for 8-GPU distributed training
- Main pipeline: Dataset → Model → Train → Test
- CLI entrypoint with all parameters

### 6. **Distributed Training** (`train_distributed.py`)
Handles multi-GPU training:
- Launched by torchrun with N processes (one per GPU)
- Automatic DDP initialization via PyTorch environment variables
- Coordinates data parallelism across all GPUs
- Rank 0 process handles W&B logging and checkpointing

## Usage

### Basic Training
```bash
# Train on entire dataset with LFM2.5-1.2B on 8x A100-80GB GPUs (DDP)
modal run finetuning.py
```

### Custom Configuration
```bash
modal run finetuning.py \
  --model-name "unsloth/Llama-3.2-1B-Instruct-bnb-4bit" \
  --dataset-name "glaiveai/glaive-function-calling-v2" \
  --num-train-epochs 5 \
  --lora-r 32
```

### Alternative Models
```bash
# Qwen2.5-1.5B (default) - excellent for function calling
modal run finetuning.py --model-name "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"

# Llama-3.2-1B - smaller, very stable
modal run finetuning.py --model-name "unsloth/Llama-3.2-1B-Instruct-bnb-4bit"

# Mistral-7B - larger, highest quality
modal run finetuning.py --model-name "unsloth/mistral-7b-instruct-v0.3-bnb-4bit"
```

### Quick Test with Sample Subset
```bash
# For quick testing, train on only 1000 samples
modal run finetuning.py --max-samples 1000
```

### Skip Testing
```bash
modal run finetuning.py --skip-test
```

## Workflow

1. **Multi-GPU Setup** (automatic with 8 GPUs)
   - Detects available GPUs (8x A100-80GB)
   - Launches torchrun with --nproc_per_node=8
   - Each GPU gets one training process
   - DDP automatically synchronizes gradients

2. **Dataset Processing** (rank 0 loads, then broadcasts)
   - Loads dataset from HuggingFace
   - Normalizes to standard message format
   - Applies tokenizer chat template
   - Caches processed data

3. **Model Loading** (replicated per GPU)
   - Loads base model with Unsloth
   - Configures LoRA for efficient training
   - Sets up gradient checkpointing
   - Each GPU gets a model replica

4. **Training** (distributed across 8 GPUs)
   - Each GPU processes different data batches
   - Gradients synchronized after each step
   - Effective batch size: 16 (2 per GPU × 8 GPUs)
   - Saves checkpoints every N steps
   - Saves final model to Modal volume

5. **Testing** (automatic)
   - Loads trained model
   - Runs 4 test prompts
   - Validates XML format
   - Reports pass/fail rate

## Key Features

- **Modular Design**: Each class handles one responsibility
- **Multi-GPU Training**: Automatic DDP with 8x A100-80GB GPUs
  - Uses torchrun for proper distributed initialization
  - Near-linear speedup (up to 8x faster than single GPU)
  - Automatic gradient synchronization across all GPUs
  - Efficient data parallel training with minimal overhead
- **Optimized Hyperparameters**: Following Unsloth best practices
  - LoRA rank: 16, alpha: 16, dropout: 0
  - Effective batch size: 16 (2 per device × 8 GPUs)
  - Learning rate: 2e-4 with cosine scheduling
  - Warmup: 5% of training steps
  - Gradient accumulation: 1 (optimal for DDP)
- **Caching**: Datasets and checkpoints cached to Modal volumes
- **Resume Training**: Automatically resumes from latest checkpoint
- **XML Validation**: Ensures model outputs proper Claude Code format
- **Error Handling**: Graceful handling of formatting failures
- **Debugging Output**: Detailed logging at each step

## Benefits of Refactoring

1. **Maintainability**: Easy to modify individual components
2. **Testability**: Each class can be tested independently
3. **Reusability**: Classes can be used in other projects
4. **Clarity**: Clear separation of concerns
5. **Scalability**: Easy to add new features or datasets

## Extending the Code

### Add New Dataset Format
Edit `dataset_processor.py` → `_normalize_item()` method

### Change LoRA Configuration
Edit `model_loader.py` → `LORA_TARGET_MODULES` or `setup_for_training()`

### Add Custom Tests
Edit `model_tester.py` → `_get_default_test_cases()` method

### Modify Training Behavior
Edit `model_trainer.py` → `_create_training_arguments()` method
