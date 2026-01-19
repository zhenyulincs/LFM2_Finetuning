# Modal GPU Finetuning - Quick Start Guide

Train LLMs to convert tool calls to Claude Code format using Modal's cloud GPUs.

## Prerequisites

1. Install Modal
```bash
pip install modal
```

2. Set up Modal account
```bash
modal setup
```

3. (Optional) Set up HuggingFace token for private datasets
```bash
modal secret create huggingface-secret HF_TOKEN=your_token_here
```

## Quick Start

### 1. Basic Usage

Run with default settings (Llama 3 8B, 1000 samples, 100 steps):
```bash
modal run finetuning.py
```

### 2. Custom Configuration

Train with more samples and steps:
```bash
modal run finetuning.py --max-samples 5000 --max-steps 500
```

### 3. Use Different Dataset

Try different HuggingFace datasets:
```bash
# NousResearch dataset (multi-turn conversations)
modal run finetuning.py \
  --dataset-name "NousResearch/hermes-function-calling-v1" \
  --max-samples 5000

# Salesforce dataset (high quality)
modal run finetuning.py \
  --dataset-name "Salesforce/xlam-function-calling-60k" \
  --max-samples 10000
```

### 4. Larger Model

Train a 70B model:
```bash
modal run finetuning.py \
  --model-name "unsloth/llama-3-70b-bnb-4bit" \
  --batch-size 1 \
  --gradient-accumulation-steps 8
```

## Configuration Options

### Model Settings
- `--model-name`: HuggingFace model name (default: `unsloth/llama-3-8b-bnb-4bit`)
- `--max-seq-length`: Maximum sequence length (default: `2048`)
- `--load-in-4bit`: Use 4-bit quantization (default: `True`)

### Dataset Settings
- `--dataset-name`: HuggingFace dataset name (default: `glaiveai/glaive-function-calling-v2`)
- `--max-samples`: Number of samples to use (default: `1000`)

### LoRA Settings
- `--lora-r`: LoRA rank (default: `16`)
- `--lora-alpha`: LoRA alpha (default: `16`)
- `--lora-dropout`: LoRA dropout (default: `0.05`)

### Training Settings
- `--max-steps`: Maximum training steps (default: `100`)
- `--batch-size`: Per-device batch size (default: `2`)
- `--gradient-accumulation-steps`: Gradient accumulation (default: `4`)
- `--learning-rate`: Learning rate (default: `2e-4`)
- `--save-steps`: Save checkpoint every N steps (default: `25`)

### Experiment Settings
- `--experiment-name`: Custom experiment name
- `--enable-wandb`: Enable Weights & Biases logging
- `--seed`: Random seed (default: `42`)

## Recommended Datasets

### 1. glaiveai/glaive-function-calling-v2
- **Size**: 52k+ samples
- **Type**: General-purpose function calling
- **Best for**: Diverse tool calling scenarios
```bash
modal run finetuning.py \
  --dataset-name "glaiveai/glaive-function-calling-v2" \
  --max-samples 5000
```

### 2. NousResearch/hermes-function-calling-v1
- **Size**: ~5k samples
- **Type**: Multi-turn conversations with structured output
- **Best for**: Complex conversational tool use
```bash
modal run finetuning.py \
  --dataset-name "NousResearch/hermes-function-calling-v1"
```

### 3. Salesforce/xlam-function-calling-60k
- **Size**: 60k samples
- **Type**: Verified high-quality samples
- **Best for**: Production use cases
```bash
modal run finetuning.py \
  --dataset-name "Salesforce/xlam-function-calling-60k" \
  --max-samples 10000 \
  --max-steps 500
```

## Model Management

### View Running Jobs
```bash
modal app logs claude-tool-call-finetune
```

### List Trained Models
```bash
modal volume ls claude-checkpoints experiments/
```

### Download Trained Model
```bash
modal volume get claude-checkpoints \
  experiments/claude-llama-3-8b-bnb-4bit-r16-20260115-123456/final_model \
  ./my_model
```

### Delete Old Checkpoints
```bash
modal volume rm claude-checkpoints experiments/old_experiment_name
```

## GPU Configuration

Edit `GPU_TYPE` in [finetuning.py](finetuning.py) (line 64):
- `"L40S"` - Good for 8B models, cost-effective
- `"A100"` - Best for 70B models, high performance (default)
- `"H100"` - Maximum performance for large models
- `"A10G"` - Budget option for smaller models

## Cost Optimization

### For Quick Testing (Low Cost)
```bash
modal run finetuning.py \
  --max-samples 100 \
  --max-steps 10 \
  --batch-size 1
```

### For Production Quality (Higher Cost)
```bash
modal run finetuning.py \
  --max-samples 10000 \
  --max-steps 1000 \
  --batch-size 4 \
  --gradient-accumulation-steps 4
```

## Monitoring

### Enable Weights & Biases
1. Set up W&B secret:
```bash
modal secret create wandb-secret WANDB_API_KEY=your_key_here
```

2. Run with W&B:
```bash
modal run finetuning.py --enable-wandb
```

## Troubleshooting

### Out of Memory
Reduce batch size and sequence length:
```bash
modal run finetuning.py \
  --batch-size 1 \
  --max-seq-length 1024 \
  --gradient-accumulation-steps 8
```

### Slow Training
Use smaller dataset or model:
```bash
modal run finetuning.py \
  --max-samples 1000 \
  --model-name "unsloth/llama-3-8b-bnb-4bit"
```

### Dataset Loading Errors
Clear cached dataset:
```bash
modal volume rm claude-dataset-cache datasets/glaiveai--glaive-function-calling-v2
```

## Example Workflows

### Full Production Run
```bash
modal run finetuning.py \
  --model-name "unsloth/llama-3-8b-bnb-4bit" \
  --dataset-name "Salesforce/xlam-function-calling-60k" \
  --max-samples 20000 \
  --max-steps 2000 \
  --batch-size 4 \
  --gradient-accumulation-steps 4 \
  --lora-r 32 \
  --lora-alpha 32 \
  --save-steps 100 \
  --experiment-name "production-v1" \
  --enable-wandb
```

### Quick Iteration
```bash
modal run finetuning.py \
  --max-samples 500 \
  --max-steps 50 \
  --batch-size 2 \
  --experiment-name "test-run"
```

## Advanced Usage

### Resume from Checkpoint
The script automatically resumes from the latest checkpoint if available in the same experiment.

### Multiple Experiments
Run multiple experiments in parallel:
```bash
# Terminal 1
modal run finetuning.py --experiment-name "exp-low-lr" --learning-rate 1e-4

# Terminal 2
modal run finetuning.py --experiment-name "exp-high-lr" --learning-rate 5e-4
```

## Support

For issues, check:
1. Modal logs: `modal app logs claude-tool-call-finetune`
2. Volume contents: `modal volume ls claude-checkpoints`
3. Modal dashboard: https://modal.com/apps

## References

- [Modal Documentation](https://modal.com/docs)
- [Unsloth GitHub](https://github.com/unslothai/unsloth)
- [HuggingFace Datasets](https://huggingface.co/datasets)
