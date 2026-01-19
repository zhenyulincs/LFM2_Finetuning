# Claude Code Tool Calling Finetuning Pipeline

Finetune small language models to use Claude Code's XML-based tool calling format on Modal's GPUs, then convert to GGUF for local inference.

## What This Does

Trains models like Qwen2.5-1.5B and Llama-3.2-1B to output tool calls in Claude Code's XML format:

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

## Quick Start

### Prerequisites

```bash
# Install Modal
pip install modal

# Authenticate with Modal
modal setup
```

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
  --model-name "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit" \
  --dataset-name "glaiveai/glaive-function-calling-v2" \
  --num-train-epochs 5 \
  --lora-r 16 \
  --max-samples 10000 \
  --quantization Q4_K_M \
  --skip-test
```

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

**Available models:**
- `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit` (default, excellent for function calling)
- `unsloth/Llama-3.2-1B-Instruct-bnb-4bit` (smaller, very stable)
- `unsloth/mistral-7b-instruct-v0.3-bnb-4bit` (larger, highest quality)

**Key parameters:**
- `--num-train-epochs`: Number of training epochs (default: 3)
- `--lora-r`: LoRA rank (default: 16)
- `--max-samples`: Limit dataset size for quick testing
- `--skip-test`: Skip post-training validation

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
├── download_model.sh          # Download models from Modal volume
└── README_FINETUNING.md       # Detailed architecture docs
```

**Primary entry point:** `main.py` - runs the complete pipeline automatically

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

## Architecture

See [README_FINETUNING.md](README_FINETUNING.md) for detailed architecture documentation including:
- Component breakdown (DatasetProcessor, ModelLoader, ModelTrainer, etc.)
- Multi-GPU DDP setup
- How to extend the code with new datasets or configurations

## Cost Estimates

- **Training**: ~$10-15 for full dataset on 4x L40S (~2-3 hours)
- **Quick Test**: ~$1-2 for 1k samples on 4x L40S (~15 minutes)
- **GGUF Conversion**: ~$0.06 per model (merge + quantize, ~5 minutes)
- **Total Pipeline**: ~$10-16 from zero to GGUF

## Troubleshooting

**Training fails with OOM:**
- Reduce `--lora-r` (try 8 instead of 16)
- Use smaller model (Llama-3.2-1B instead of Mistral-7B)

**Model outputs invalid XML:**
- Train for more epochs (`--num-train-epochs 5`)
- Use larger LoRA rank (`--lora-r 32`)
- Check test results in training output

**Download fails:**
- Verify experiment name: `modal volume ls claude-checkpoints experiments/`
- Check Modal authentication: `modal token set`

**GGUF conversion fails:**
- Ensure experiment name is correct
- Try different quantization level
- Check Modal volume has enough space

## License

MIT

## Contributing

PRs welcome! Please test with `--max-samples 1000` before submitting.
