"""
Model Loading Module
Handles model and tokenizer loading with LoRA configuration.
"""


class ModelLoader:
    """Handles model loading and LoRA configuration."""

    LORA_TARGET_MODULES = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]

    def __init__(self, config):
        self.config = config

    def load_model_and_tokenizer(self):
        """Load model and tokenizer using Unsloth."""
        import os
        import torch
        from unsloth import FastLanguageModel

        # Detect if we're in distributed training (DDP)
        local_rank = os.environ.get("LOCAL_RANK", None)
        if local_rank is not None:
            # In DDP, each process must load model on its own GPU
            device_map = {"": int(local_rank)}
            print(f"Loading model on GPU {local_rank} (DDP mode): {self.config.model_name}")
        else:
            # Single GPU or non-DDP mode
            device_map = "auto"
            print(f"Loading model: {self.config.model_name}")

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.config.model_name,
            max_seq_length=self.config.max_seq_length,
            dtype=None,  # Auto-detect
            load_in_4bit=self.config.load_in_4bit,
            device_map=device_map,
        )

        return model, tokenizer

    def setup_for_training(self, model):
        """Configure the model with LoRA adapters for efficient finetuning."""
        from unsloth import FastLanguageModel

        print("Configuring LoRA for training...")

        model = FastLanguageModel.get_peft_model(
            model,
            r=self.config.lora_r,
            target_modules=self.LORA_TARGET_MODULES,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            bias=self.config.lora_bias,
            use_gradient_checkpointing=self.config.use_gradient_checkpointing,
            random_state=self.config.seed,
            use_rslora=self.config.use_rslora,
            loftq_config=None,
        )

        return model

    def load_for_inference(self, model_path: str):
        """Load a trained model for inference."""
        from unsloth import FastLanguageModel

        print(f"Loading model from {model_path}...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(model_path),
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
        )

        # Enable inference mode
        FastLanguageModel.for_inference(model)

        return model, tokenizer
