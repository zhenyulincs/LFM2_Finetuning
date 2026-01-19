"""
Model Training Module
Handles the training loop and checkpoint management.
"""

import pathlib
from transformers import TrainingArguments
from trl import SFTTrainer


class ModelTrainer:
    """Handles model training with SFTTrainer."""

    TEXT_COLUMN = "text"
    PREPROCESSING_WORKERS = 4

    def __init__(self, config, paths: dict):
        self.config = config
        self.paths = paths

    def train(self, model, tokenizer, train_dataset, eval_dataset):
        """Train the model and return experiment name."""
        import torch

        # Prepare checkpoint directory
        checkpoint_path = self.paths["checkpoints"]
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        resume_from_checkpoint = self._check_for_existing_checkpoint()

        # Create training arguments
        training_args = self._create_training_arguments(str(checkpoint_path))

        # Initialize trainer
        print("\nInitializing SFTTrainer...")
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,  # TRL v0.8+ uses processing_class instead of tokenizer
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            dataset_text_field=self.TEXT_COLUMN,
            max_seq_length=self.config.max_seq_length,
            dataset_num_proc=self.PREPROCESSING_WORKERS,
            packing=self.config.packing,
            args=training_args,
        )

        # Print training info
        self._print_training_info(train_dataset, eval_dataset, model)

        # Start training
        if resume_from_checkpoint:
            print(f"Resuming training from {resume_from_checkpoint}")
            trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        else:
            print("Starting training from scratch...")
            trainer.train()

        # Save final model
        self._save_final_model(model, tokenizer, checkpoint_path)

        return self.config.experiment_name

    def _create_training_arguments(self, output_dir: str):
        """Create training arguments for the SFTTrainer."""
        import torch

        return TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            num_train_epochs=self.config.num_train_epochs,
            warmup_ratio=self.config.warmup_ratio,
            eval_strategy="no" if self.config.skip_eval else "epoch",
            save_strategy="epoch",
            do_eval=not self.config.skip_eval,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            optim=self.config.optim,
            weight_decay=self.config.weight_decay,
            lr_scheduler_type=self.config.lr_scheduler_type,
            logging_steps=self.config.logging_steps,
            report_to="wandb" if self.config.enable_wandb else "none",
            seed=self.config.seed,
            save_total_limit=3,
            ddp_find_unused_parameters=False,
        )

    def _check_for_existing_checkpoint(self):
        """Check if there's an existing checkpoint to resume training from."""
        checkpoint_dir = self.paths["checkpoints"]
        if not checkpoint_dir.exists():
            return None

        checkpoints = list(checkpoint_dir.glob("checkpoint-*"))
        if checkpoints:
            latest_checkpoint = max(checkpoints, key=lambda p: int(p.name.split("-")[1]))
            print(f"Found existing checkpoint: {latest_checkpoint}")
            return str(latest_checkpoint)

        return None

    def _print_training_info(self, train_dataset, eval_dataset, model):
        """Print training configuration information."""
        print("\n" + "="*80)
        print("TRAINING CONFIGURATION")
        print("="*80)
        print(f"Experiment: {self.config.experiment_name}")
        print(f"Model: {self.config.model_name}")
        print(f"Dataset: {self.config.dataset_name}")
        print(f"Training samples: {len(train_dataset):,}")
        print(f"Evaluation samples: {len(eval_dataset):,}")
        print(f"Number of epochs: {self.config.num_train_epochs}")
        print(f"Per-device batch size: {self.config.batch_size}")
        print(f"Gradient accumulation: {self.config.gradient_accumulation_steps}")
        print(f"Effective batch size (multi-GPU): {self.config.batch_size * self.config.gradient_accumulation_steps} per GPU")
        print(f"LoRA rank: {self.config.lora_r}")
        print(f"LoRA alpha: {self.config.lora_alpha}")
        print(f"Learning rate: {self.config.learning_rate}")
        print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        print("="*80 + "\n")

    def _save_final_model(self, model, tokenizer, checkpoint_path):
        """Save the final trained model."""
        from modal import Volume

        print("\nSaving final model...")
        final_model_path = checkpoint_path / "final_model"
        model.save_pretrained(final_model_path)
        tokenizer.save_pretrained(final_model_path)

        # Commit checkpoint volume
        checkpoint_volume = Volume.from_name("claude-checkpoints")
        checkpoint_volume.commit()

        print("\n" + "="*80)
        print("TRAINING COMPLETED!")
        print(f"Model saved to: {final_model_path}")
        print("="*80)
