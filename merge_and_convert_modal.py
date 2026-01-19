"""
Merge LoRA adapters and convert to GGUF using Modal.
Run on Modal's GPUs since Unsloth doesn't work on Mac.

Usage:
    modal run merge_and_convert_modal.py --lora-dir ./local_model --output-dir ./gguf_model
"""

import modal

# Create Modal app
app = modal.App("lora-to-gguf")

# Create volume for storing outputs
volume = modal.Volume.from_name("claude-checkpoints", create_if_missing=True)

# GPU image with dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "git",
        "cmake",
        "build-essential",
    )
    .uv_pip_install(
        "torch",
        "transformers",
        "accelerate",
        "peft",
        "bitsandbytes",
        "xformers",
        "unsloth",
    )
)


@app.function(
    image=image,
    gpu="A10G",  # Use A10G GPU for merging
    timeout=3600,
    volumes={"/checkpoints": volume},
)
def merge_lora_adapters(lora_dir_name: str, base_model_name: str, output_name: str):
    """Merge LoRA adapters with base model on Modal GPU."""
    import json
    from pathlib import Path
    from unsloth import FastLanguageModel
    from peft import PeftModel

    print("=" * 80)
    print("MERGING LORA ADAPTERS ON MODAL GPU")
    print("=" * 80)
    print(f"Base model: {base_model_name}")
    print(f"LoRA directory: {lora_dir_name}")
    print(f"Output name: {output_name}")
    print()

    # LoRA adapters are in the volume
    lora_path = Path("/checkpoints") / lora_dir_name
    output_path = Path("/checkpoints") / output_name

    if not lora_path.exists():
        raise FileNotFoundError(f"LoRA directory not found: {lora_path}")

    # Load base model
    print("Loading base model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_name,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=False,  # Full precision for conversion
    )

    # Load LoRA adapters
    print("Loading LoRA adapters...")
    model = PeftModel.from_pretrained(model, str(lora_path))

    # Merge LoRA into base model
    print("Merging LoRA adapters into base model...")
    model = model.merge_and_unload()

    # Save merged model
    print(f"Saving merged model to {output_path}...")
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_path))
    tokenizer.save_pretrained(str(output_path))

    # Commit volume
    volume.commit()

    print()
    print("=" * 80)
    print("✓ LORA MERGE COMPLETE!")
    print("=" * 80)
    print(f"Merged model saved to volume: {output_name}")

    return str(output_name)


@app.function(
    image=image,
    timeout=3600,
    volumes={"/checkpoints": volume},
)
def convert_to_gguf(merged_model_name: str, output_name: str, quantization: str = "Q8_0"):
    """Convert merged model to GGUF format."""
    import subprocess
    from pathlib import Path

    print("=" * 80)
    print("CONVERTING TO GGUF ON MODAL")
    print("=" * 80)
    print(f"Merged model: {merged_model_name}")
    print(f"Quantization: {quantization}")
    print(f"Output: {output_name}")
    print()

    model_path = Path("/checkpoints") / merged_model_name
    output_path = Path("/checkpoints") / output_name
    output_path.mkdir(parents=True, exist_ok=True)

    # Clone llama.cpp
    print("Cloning llama.cpp...")
    subprocess.run(["git", "clone", "https://github.com/ggerganov/llama.cpp", "/tmp/llama.cpp"], check=True)

    # Build llama.cpp
    print("Building llama.cpp...")
    subprocess.run(["cmake", "-B", "/tmp/llama.cpp/build", "/tmp/llama.cpp"], check=True)
    subprocess.run(["cmake", "--build", "/tmp/llama.cpp/build", "--config", "Release", "-j", "4"], check=True)

    # Convert to FP16 GGUF
    fp16_file = output_path / "model_fp16.gguf"
    print(f"Converting to FP16 GGUF: {fp16_file}")
    subprocess.run([
        "python3", "/tmp/llama.cpp/convert_hf_to_gguf.py",
        str(model_path),
        "--outfile", str(fp16_file),
        "--outtype", "f16"
    ], check=True)

    # Quantize to target format
    quantized_file = output_path / f"model_{quantization.lower()}.gguf"
    print(f"Quantizing to {quantization}: {quantized_file}")
    subprocess.run([
        "/tmp/llama.cpp/build/bin/llama-quantize",
        str(fp16_file),
        str(quantized_file),
        quantization
    ], check=True)

    # Commit volume
    volume.commit()

    print()
    print("=" * 80)
    print("✓ GGUF CONVERSION COMPLETE!")
    print("=" * 80)
    print(f"FP16 model: {fp16_file.name}")
    print(f"{quantization} model: {quantized_file.name}")

    return str(output_name)


@app.function(
    image=image,
    volumes={"/checkpoints": volume},
)
def get_base_model_name(experiment_name: str) -> str:
    """Read base model name from adapter config in Modal volume."""
    import json
    from pathlib import Path

    adapter_config_path = Path("/checkpoints") / "experiments" / experiment_name / "final_model" / "adapter_config.json"

    if not adapter_config_path.exists():
        raise FileNotFoundError(f"adapter_config.json not found at {adapter_config_path}")

    with open(adapter_config_path) as f:
        adapter_config = json.load(f)

    base_model = adapter_config.get("base_model_name_or_path")
    if not base_model:
        raise ValueError("Could not read base_model_name_or_path from adapter_config.json")

    return base_model


@app.local_entrypoint()
def main(
    experiment_name: str,
    output_dir: str = "./gguf_model",
    quantization: str = "Q8_0",
    skip_merge: bool = False,
):
    """
    Main entry point for LoRA merging and GGUF conversion.

    Args:
        experiment_name: Experiment name on Modal volume (required)
        output_dir: Local directory to download results to
        quantization: Quantization level (Q4_K_M, Q5_K_M, Q6_K, Q8_0)
        skip_merge: Skip merge step if model is already merged
    """
    print(f"Reading base model name from Modal volume...")
    base_model = get_base_model_name.remote(experiment_name)
    print(f"Base model: {base_model}")

    # Step 1: Merge LoRA adapters
    if not skip_merge:
        merged_name = f"{experiment_name}_merged"
        lora_volume_path = f"experiments/{experiment_name}/final_model"

        print(f"\n{'='*80}")
        print("STEP 1: Merging LoRA on Modal GPU")
        print(f"{'='*80}\n")

        merge_lora_adapters.remote(lora_volume_path, base_model, merged_name)
    else:
        merged_name = experiment_name

    # Step 2: Convert to GGUF
    print(f"\n{'='*80}")
    print("STEP 2: Converting to GGUF on Modal")
    print(f"{'='*80}\n")

    gguf_name = f"{merged_name}_gguf"
    convert_to_gguf.remote(merged_name, gguf_name, quantization)

    # Step 3: Download results
    print(f"\n{'='*80}")
    print("STEP 3: Download results")
    print(f"{'='*80}\n")
    print(f"To download the GGUF model:")
    print(f"  modal volume get claude-checkpoints {gguf_name}/model_{quantization.lower()}.gguf {output_dir}/")
    print(f"\nOr download all files:")
    print(f"  # List files first")
    print(f"  modal volume ls claude-checkpoints {gguf_name}/")
    print(f"  # Then download each file")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "merge_lora_adapters":
        # Direct function call
        merge_lora_adapters()
    else:
        # Run local entrypoint
        app()
