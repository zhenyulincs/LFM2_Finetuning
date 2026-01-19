"""
Complete Pipeline: Finetune → GGUF Conversion

This script orchestrates the full pipeline:
1. Finetune the model on Modal GPUs
2. Automatically convert to GGUF (merge LoRA + quantize)
3. Provide download instructions

Usage:
    # Full pipeline with default settings
    modal run main.py

    # Quick test with 1k samples
    modal run main.py --max-samples 1000

    # Custom configuration
    modal run main.py \
        --model-name "unsloth/Llama-3.2-1B-Instruct-bnb-4bit" \
        --num-train-epochs 5 \
        --quantization Q4_K_M

    # Skip GGUF conversion (only finetune)
    modal run main.py --skip-gguf-conversion
"""

import modal
from typing import Optional

app = modal.App("claude-pipeline")

# Import functions from other modules
from finetuning import finetune, TrainingConfig
from merge_and_convert_modal import merge_lora_adapters, convert_to_gguf, get_base_model_name


@app.local_entrypoint()
def main(
    # Model configuration
    model_name: str = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit",
    dataset_name: str = "glaiveai/glaive-function-calling-v2",
    max_seq_length: int = 2048,
    load_in_4bit: bool = False,
    max_samples: Optional[int] = None,

    # LoRA configuration
    lora_r: int = 16,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,

    # Training hyperparameters
    num_train_epochs: int = 3,
    learning_rate: float = 2e-4,
    per_device_train_batch_size: int = 2,
    gradient_accumulation_steps: int = 1,
    warmup_ratio: float = 0.05,

    # GGUF conversion
    quantization: str = "Q8_0",
    skip_gguf_conversion: bool = False,

    # Other options
    skip_test: bool = False,
    enable_wandb: bool = False,
):
    """
    Complete pipeline: Finetune → Convert to GGUF → Download instructions

    Args:
        model_name: Base model to finetune
        dataset_name: HuggingFace dataset to use
        max_samples: Limit dataset size for testing
        num_train_epochs: Number of training epochs
        lora_r: LoRA rank
        quantization: GGUF quantization level (Q4_K_M, Q5_K_M, Q8_0)
        skip_gguf_conversion: Skip GGUF conversion step
        skip_test: Skip post-training validation
    """

    print("=" * 80)
    print("CLAUDE CODE TOOL CALLING PIPELINE")
    print("=" * 80)
    print()
    print("This pipeline will:")
    print("  1. Finetune the model on Modal GPUs (4x L40S)")
    print("  2. Test the finetuned model")
    if not skip_gguf_conversion:
        print("  3. Convert to GGUF format (merge LoRA + quantize)")
        print("  4. Provide download instructions")
    print()
    print("=" * 80)
    print()

    # Step 1: Finetune the model
    print("STEP 1: FINETUNING")
    print("=" * 80)
    print()

    config = TrainingConfig(
        model_name=model_name,
        dataset_name=dataset_name,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
        max_samples=max_samples,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_ratio=warmup_ratio,
        skip_test=skip_test,
        enable_wandb=enable_wandb,
    )

    experiment_name = finetune.remote(config)

    print()
    print("=" * 80)
    print("✓ FINETUNING COMPLETE!")
    print("=" * 80)
    print(f"Experiment: {experiment_name}")
    print()

    if skip_gguf_conversion:
        print("Skipping GGUF conversion (--skip-gguf-conversion)")
        print()
        print("To convert later:")
        print(f"  modal run merge_and_convert_modal.py --experiment-name {experiment_name} --quantization {quantization}")
        print()
        print("To download LoRA adapters:")
        print(f"  ./download_model.sh {experiment_name}")
        return

    # Step 2: Convert to GGUF
    print()
    print("STEP 2: CONVERTING TO GGUF")
    print("=" * 80)
    print()

    # Get base model name from adapter config
    print("Reading base model name from Modal volume...")
    base_model = get_base_model_name.remote(experiment_name)
    print(f"Base model: {base_model}")
    print()

    # Merge LoRA adapters
    merged_name = f"{experiment_name}_merged"
    lora_volume_path = f"experiments/{experiment_name}/final_model"

    print("Merging LoRA adapters with base model...")
    merge_lora_adapters.remote(lora_volume_path, base_model, merged_name)

    print()
    print("✓ LoRA merge complete!")
    print()

    # Convert to GGUF
    gguf_name = f"{merged_name}_gguf"

    print(f"Converting to GGUF with {quantization} quantization...")
    convert_to_gguf.remote(merged_name, gguf_name, quantization)

    print()
    print("=" * 80)
    print("✓ GGUF CONVERSION COMPLETE!")
    print("=" * 80)
    print()

    # Step 3: Download instructions
    print()
    print("=" * 80)
    print("PIPELINE COMPLETE!")
    print("=" * 80)
    print()
    print("Your finetuned GGUF model is ready for download.")
    print()
    print("To download the GGUF model:")
    print(f"  modal volume get claude-checkpoints {gguf_name}/model_{quantization.lower()}.gguf ./gguf_model/")
    print()
    print("Or list all files first:")
    print(f"  modal volume ls claude-checkpoints {gguf_name}/")
    print()
    print("To download LoRA adapters (optional):")
    print(f"  ./download_model.sh {experiment_name}")
    print()
    print("To run locally with llama.cpp:")
    print("  ./llama.cpp/build/bin/llama-cli -m ./gguf_model/model_{}.gguf -p \"Your prompt\" -n 256".format(quantization.lower()))
    print()
    print("To import to Ollama:")
    print("  ollama create my-model -f Modelfile")
    print("  ollama run my-model")
    print()


if __name__ == "__main__":
    app()
