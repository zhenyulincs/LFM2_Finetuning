# Claude Code Tool Calling Finetuning Pipeline

Finetune small language models to use Claude Code's XML-based tool calling format on Modal's GPUs, then convert to GGUF for local inference.

## What This Does

Trains models like LiquidAI/LFM2.5-1.2B-Instruct to output tool calls in Claude Code's XML format:

```xml
<function_calls>
<invoke name="get_weather">
<parameter name="location">San Francisco</parameter>
</invoke>
</function_calls>
```

The complete pipeline:
1. **Finetune** on Modal's GPUs (4x L40S, multi-GPU DDP training)
2. **Test** the model with validation prompts
3. **Download** the trained LoRA adapters
4. **Convert** to GGUF format (merge LoRA + quantize on Modal)
5. **Deploy** with llama.cpp or Ollama for local inference

## Prerequisites

```bash
# Install Modal
pip install modal

# Authenticate with Modal
modal setup
```

Optional - Set up HuggingFace token for private datasets:
```bash
modal secret create huggingface-secret HF_TOKEN=your_token_here
```

## Quick Start

### Run the Complete Pipeline

The entire pipeline (finetune → convert to GGUF) runs automatically:

```bash
# Full pipeline with default settings
modal run main.py
```

Or quick test with 1k samples:

```bash
modal run main.py --max-samples 1000
```

The pipeline will:
1. Finetune on 4x L40S GPUs (~2-3 hours, ~$10-15)
2. Automatically convert to GGUF (~5 mins, ~$0.06)
3. Provide download instructions

### Download Your GGUF Model

After the pipeline completes, download your model:

```bash
# The pipeline will print the exact command, but it looks like:
modal volume get claude-checkpoints \
    YOUR_EXPERIMENT_NAME_merged_gguf/model_q8_0.gguf \
    ./gguf_model/
```

### Run Locally

**With llama.cpp:**

```bash
# Clone and build llama.cpp (one time)
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
cmake -B build
cmake --build build --config Release
cd ..

# Run inference
./llama.cpp/build/bin/llama-cli \
    -m ./gguf_model/model_q8_0.gguf \
    -p "What's the weather in Tokyo?" \
    -n 256
```

**With Ollama:**

```bash
# Create Modelfile
cat > Modelfile << 'MODELFILE'
FROM ./gguf_model/model_q8_0.gguf
PARAMETER temperature 0.7
PARAMETER top_p 0.9
MODELFILE

# Import to Ollama
ollama create my-finetuned-model -f Modelfile

# Run it
ollama run my-finetuned-model
```

## Advanced Configuration

### Pipeline Parameters

Customize the automated pipeline:

```bash
modal run main.py \
  --model-name "LiquidAI/LFM2.5-1.2B-Instruct" \
  --dataset-name "glaiveai/glaive-function-calling-v2" \
  --num-train-epochs 5 \
  --lora-r 16 \
  --max-samples 10000 \
  --quantization Q4_K_M \
  --skip-test
```

**Default model:**
- `LiquidAI/LFM2.5-1.2B-Instruct` (default)

**Key parameters:**
- `--num-train-epochs`: Number of training epochs (default: 3)
- `--lora-r`: LoRA rank (default: 16)
- `--max-samples`: Limit dataset size for quick testing
- `--skip-test`: Skip post-training validation
- `--quantization`: GGUF quantization level (Q4_K_M, Q5_K_M, Q8_0)

### Run Components Separately

For more control, run finetuning and conversion separately:

```bash
# 1. Finetune only
modal run finetuning.py --max-samples 1000

# 2. Convert to GGUF later
modal run merge_and_convert_modal.py \
    --experiment-name YOUR_EXPERIMENT_NAME \
    --quantization Q8_0
```

### Quantization Levels

```bash
# Q4_K_M - Smallest, fastest inference
modal run merge_and_convert_modal.py \
    --experiment-name YOUR_EXPERIMENT \
    --quantization Q4_K_M

# Q5_K_M - Balanced
modal run merge_and_convert_modal.py \
    --experiment-name YOUR_EXPERIMENT \
    --quantization Q5_K_M

# Q8_0 - Best quality (default)
modal run merge_and_convert_modal.py \
    --experiment-name YOUR_EXPERIMENT \
    --quantization Q8_0
```

### Use Different Datasets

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

**Recommended datasets:**
- `glaiveai/glaive-function-calling-v2` (52k+ samples, default)
- `NousResearch/hermes-function-calling-v1` (multi-turn)
- `Salesforce/xlam-function-calling-60k` (high quality)

## Project Structure

```
liteLLM/
├── main.py                    # Complete pipeline (finetune → GGUF)
├── finetuning.py              # Finetuning orchestration
├── merge_and_convert_modal.py # LoRA merge + GGUF conversion
├── train_distributed.py       # Multi-GPU DDP training script
├── dataset_processor.py       # Dataset loading and preprocessing
├── model_loader.py            # Model/tokenizer loading with LoRA
├── model_trainer.py           # Training loop and checkpoints
├── model_tester.py            # Inference testing and validation
└── download_model.sh          # Download models from Modal volume
```

**Primary entry point:** `main.py` - runs the complete pipeline automatically

### Architecture Components

**1. DatasetProcessor** (`dataset_processor.py`)
- Loading datasets from HuggingFace
- Normalizing different dataset formats (glaiveai, hermes, etc.)
- Applying chat templates
- Caching to Modal volumes

**2. ModelLoader** (`model_loader.py`)
- Loading base models with Unsloth
- Configuring LoRA adapters
- Loading trained models for inference

**3. ModelTrainer** (`model_trainer.py`)
- Creating training arguments
- Managing checkpoints and resumption
- Running the SFTTrainer
- Saving final models

**4. ModelTester** (`model_tester.py`)
- Running inference on test prompts
- Validating Claude Code XML format
- Generating pass/fail reports

**5. Main Orchestrator** (`finetuning.py`)
- Modal configuration and volumes
- Multi-GPU detection and DDP setup
- Launches torchrun for distributed training
- Main pipeline: Dataset → Model → Train → Test

**6. Distributed Training** (`train_distributed.py`)
- Launched by torchrun with N processes (one per GPU)
- Automatic DDP initialization
- Coordinates data parallelism across all GPUs

## Features

- **Automated Pipeline**: One command to go from zero to GGUF model
- **Multi-GPU Training**: Automatic DDP with 4x L40S GPUs via torchrun
- **Efficient Training**: LoRA adapters with Unsloth (2x faster, 50% less memory)
- **Auto GGUF Conversion**: Automatic merge and quantization after training
- **Smart Caching**: Datasets and checkpoints cached to Modal volumes
- **Resume Training**: Automatically resumes from latest checkpoint
- **XML Validation**: Tests model outputs against Claude Code format
- **Mac Compatible**: All GPU operations run on Modal (works on Apple Silicon)
- **Modular Design**: Clean separation of concerns for easy customization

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
  experiments/claude-LFM2.5-1.2B-Instruct-r16-20260115-123456/final_model \
  ./my_model
```

### Delete Old Checkpoints
```bash
modal volume rm claude-checkpoints experiments/old_experiment_name
```

## GPU Configuration

Edit `GPU_TYPE` in `finetuning.py` (line 72):
- `"L40S"` - Good for small models, cost-effective (default)
- `"A100"` - Best for larger models, high performance
- `"H100"` - Maximum performance for large models
- `"A10G"` - Budget option for smaller models

## Cost Estimates

- **Training**: ~$10-15 for full dataset on 4x L40S (~2-3 hours)
- **Quick Test**: ~$1-2 for 1k samples on 4x L40S (~15 minutes)
- **GGUF Conversion**: ~$0.06 per model (merge + quantize, ~5 minutes)
- **Total Pipeline**: ~$10-16 from zero to GGUF

## Troubleshooting

### Training fails with OOM
Reduce batch size and sequence length:
```bash
modal run finetuning.py \
  --batch-size 1 \
  --max-seq-length 1024 \
  --gradient-accumulation-steps 8
```

Or reduce LoRA rank:
```bash
modal run finetuning.py --lora-r 8
```

### Model outputs invalid XML
- Train for more epochs: `--num-train-epochs 5`
- Use larger LoRA rank: `--lora-r 32`
- Check test results in training output

### Download fails
- Verify experiment name: `modal volume ls claude-checkpoints experiments/`
- Check Modal authentication: `modal token set`

### GGUF conversion fails
- Ensure experiment name is correct
- Try different quantization level
- Check Modal volume has enough space

### Slow Training
Use smaller dataset:
```bash
modal run finetuning.py \
  --max-samples 1000 \
  --model-name "LiquidAI/LFM2.5-1.2B-Instruct"
```

### Dataset Loading Errors
Clear cached dataset:
```bash
modal volume rm claude-dataset-cache datasets/glaiveai--glaive-function-calling-v2
```

## Example Workflows

### Quick Test Run
```bash
modal run finetuning.py \
  --max-samples 500 \
  --batch-size 2 \
  --experiment-name "test-run"
```

### Full Production Run
```bash
modal run finetuning.py \
  --model-name "LiquidAI/LFM2.5-1.2B-Instruct" \
  --dataset-name "Salesforce/xlam-function-calling-60k" \
  --max-samples 20000 \
  --batch-size 2 \
  --gradient-accumulation-steps 1 \
  --lora-r 32 \
  --lora-alpha 32 \
  --num-train-epochs 3 \
  --experiment-name "production-v1" \
  --enable-wandb
```

### Multiple Experiments in Parallel
```bash
# Terminal 1
modal run finetuning.py --experiment-name "exp-low-lr" --learning-rate 1e-4

# Terminal 2
modal run finetuning.py --experiment-name "exp-high-lr" --learning-rate 5e-4
```

## Monitoring with Weights & Biases

1. Set up W&B secret:
```bash
modal secret create wandb-secret WANDB_API_KEY=your_key_here
```

2. Run with W&B:
```bash
modal run finetuning.py --enable-wandb
```

## Extending the Code

### Add New Dataset Format
Edit `dataset_processor.py` → `_normalize_item()` method

### Change LoRA Configuration
Edit `model_loader.py` → `LORA_TARGET_MODULES` or `setup_for_training()`

### Add Custom Tests
Edit `model_tester.py` → `_get_default_test_cases()` method

### Modify Training Behavior
Edit `model_trainer.py` → `_create_training_arguments()` method

## Support

For issues, check:
1. Modal logs: `modal app logs claude-tool-call-finetune`
2. Volume contents: `modal volume ls claude-checkpoints`
3. Modal dashboard: https://modal.com/apps

## References

- [Modal Documentation](https://modal.com/docs)
- [Unsloth GitHub](https://github.com/unslothai/unsloth)
- [HuggingFace Datasets](https://huggingface.co/datasets)

## License

MIT

## Contributing

PRs welcome! Please test with `--max-samples 1000` before submitting.
