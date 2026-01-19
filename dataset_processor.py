"""
Dataset Processing Module
Handles loading and preprocessing datasets for finetuning.
"""

from datasets import Dataset, load_dataset
from typing import Dict, Any


class DatasetProcessor:
    """Handles dataset loading, normalization, and preprocessing."""

    TEXT_COLUMN = "text"
    TRAIN_SPLIT_RATIO = 0.9
    PREPROCESSING_WORKERS = 4

    def __init__(self, config, paths: dict, tokenizer):
        self.config = config
        self.paths = paths
        self.tokenizer = tokenizer
        self.dataset_cache_path = paths["dataset_cache"]

    def load_and_process(self):
        """Load dataset from HuggingFace and convert to Claude format with caching."""
        # Try to load from cache
        train_dataset, eval_dataset = self._try_load_from_cache()
        if train_dataset is not None:
            return train_dataset, eval_dataset

        # Load and process fresh
        print(f"Downloading and processing dataset: {self.config.dataset_name}")
        dataset = load_dataset(self.config.dataset_name, split="train")

        if self.config.max_samples:
            dataset = dataset.select(range(min(self.config.max_samples, len(dataset))))

        print(f"Loaded {len(dataset)} samples from {self.config.dataset_name}")
        print(f"Dataset columns: {dataset.column_names}")
        print(f"First item keys: {list(dataset[0].keys())}")
        print(f"Sample item: {dataset[0]}")

        # Normalize dataset format
        formatted_data = self._normalize_dataset(dataset)

        print(f"Successfully normalized {len(formatted_data)} out of {len(dataset)} samples")

        if len(formatted_data) == 0:
            raise ValueError(
                f"Failed to normalize any samples from {self.config.dataset_name}. "
                "The dataset format may not be supported."
            )

        # Create dataset and split
        full_dataset = Dataset.from_list(formatted_data)
        split_dataset = full_dataset.train_test_split(
            test_size=1.0 - self.TRAIN_SPLIT_RATIO,
            seed=self.config.seed
        )
        train_dataset = split_dataset["train"]
        eval_dataset = split_dataset["test"]

        # Format with chat template
        train_dataset, eval_dataset = self._format_with_chat_template(train_dataset, eval_dataset)

        # Cache the processed dataset
        self._save_to_cache(train_dataset, eval_dataset)

        return train_dataset, eval_dataset

    def _try_load_from_cache(self):
        """Try to load dataset from cache."""
        train_cache_path = self.dataset_cache_path / "train"
        eval_cache_path = self.dataset_cache_path / "eval"

        if not (train_cache_path.exists() and eval_cache_path.exists()):
            return None, None

        # Validate cache
        train_valid = (train_cache_path / "dataset_info.json").exists() or (train_cache_path / "state.json").exists()
        eval_valid = (eval_cache_path / "dataset_info.json").exists() or (eval_cache_path / "state.json").exists()

        if not (train_valid and eval_valid):
            print("Cache validation failed - missing required files. Will reprocess dataset.")
            return None, None

        print(f"Loading cached dataset from {self.dataset_cache_path}")
        try:
            train_dataset = Dataset.load_from_disk(train_cache_path)
            eval_dataset = Dataset.load_from_disk(eval_cache_path)
            print(f"Successfully loaded cached dataset - Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")
            return train_dataset, eval_dataset
        except Exception as e:
            print(f"Failed to load cached dataset: {e}")
            print("Cache may be corrupted. Will reprocess dataset.")
            return None, None

    def _normalize_dataset(self, dataset):
        """Normalize different dataset formats to standard messages format."""
        formatted_data = []
        for item in dataset:
            normalized = self._normalize_item(item)
            if normalized:
                formatted_data.append(normalized)
        return formatted_data

    def _normalize_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize a single dataset item to messages format."""
        normalized_messages = []

        # Handle glaiveai format: system + chat with USER:/ASSISTANT: markers
        if "system" in item and "chat" in item:
            # Add system message if present
            system_content = item["system"].strip()
            if system_content.startswith("SYSTEM:"):
                system_content = system_content[7:].strip()

            if system_content:
                normalized_messages.append({"role": "system", "content": system_content})

            # Parse chat into user/assistant turns
            chat_text = item["chat"].strip()
            turns = []
            current_role = None
            current_content = []

            for line in chat_text.split("\n"):
                line = line.strip()
                if line.startswith("USER:"):
                    if current_role is not None and current_content:
                        turns.append((current_role, "\n".join(current_content).strip()))
                    current_role = "user"
                    current_content = [line[5:].strip()]
                elif line.startswith("ASSISTANT:"):
                    if current_role is not None and current_content:
                        turns.append((current_role, "\n".join(current_content).strip()))
                    current_role = "assistant"
                    current_content = [line[10:].strip()]
                elif line:
                    current_content.append(line)

            # Add last turn
            if current_role is not None and current_content:
                content = "\n".join(current_content).strip()
                content = content.replace("<|endoftext|>", "").strip()
                if content:
                    turns.append((current_role, content))

            # Convert turns to messages
            for role, content in turns:
                if content:
                    normalized_messages.append({"role": role, "content": content})

            return {"messages": normalized_messages} if len(normalized_messages) > 1 else None

        # Handle standard formats
        if "conversations" in item:
            messages = item["conversations"]
        elif "messages" in item:
            messages = item["messages"]
        elif "prompt" in item and "completion" in item:
            messages = [
                {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "content": item["completion"]}
            ]
        else:
            return None

        # Normalize message format
        for msg in messages:
            if isinstance(msg, dict):
                role = msg.get("role", msg.get("from", ""))
                content = msg.get("content", msg.get("value", ""))

                # Normalize role names
                if role in ["human", "user"]:
                    role = "user"
                elif role in ["gpt", "assistant", "bot"]:
                    role = "assistant"

                new_msg = {"role": role, "content": content}

                # Preserve tool calls if present
                if "tool_calls" in msg:
                    new_msg["tool_calls"] = msg["tool_calls"]
                elif "function_call" in msg:
                    new_msg["tool_calls"] = [{
                        "type": "function",
                        "function": msg["function_call"]
                    }]

                normalized_messages.append(new_msg)

        return {"messages": normalized_messages} if normalized_messages else None

    def _format_with_chat_template(self, train_dataset, eval_dataset):
        """Format datasets using tokenizer's chat template."""
        # Check if tokenizer has a chat template
        if not hasattr(self.tokenizer, 'chat_template') or self.tokenizer.chat_template is None:
            print("WARNING: Tokenizer does not have a chat_template configured!")
            print("Attempting to set a default chat template...")
            self.tokenizer.chat_template = "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}"

        print("Formatting datasets with chat template...")
        if len(train_dataset) > 0:
            print(f"Sample message before formatting: {train_dataset[0]['messages'][:2]}")
        print(f"Before formatting - Train: {len(train_dataset)} samples, Eval: {len(eval_dataset)} samples")

        train_dataset = train_dataset.map(
            lambda examples: self._format_chat_template(examples),
            batched=True,
            num_proc=self.PREPROCESSING_WORKERS,
            remove_columns=train_dataset.column_names,
        )

        eval_dataset = eval_dataset.map(
            lambda examples: self._format_chat_template(examples),
            batched=True,
            num_proc=self.PREPROCESSING_WORKERS,
            remove_columns=eval_dataset.column_names,
        )

        # Filter out failed examples
        print(f"After formatting - Train: {len(train_dataset)} samples, Eval: {len(eval_dataset)} samples")

        if len(train_dataset) > 0:
            sample_text = train_dataset[0][self.TEXT_COLUMN]
            print(f"Sample formatted text (first 500 chars):\n{sample_text[:500]}\n")

        train_dataset = train_dataset.filter(lambda example: len(example[self.TEXT_COLUMN]) > 0)
        eval_dataset = eval_dataset.filter(lambda example: len(example[self.TEXT_COLUMN]) > 0)
        print(f"After filtering - Train: {len(train_dataset)} samples, Eval: {len(eval_dataset)} samples")

        if len(train_dataset) == 0:
            raise ValueError(
                "No valid training examples after formatting. "
                "This usually means the tokenizer doesn't have a chat template configured."
            )

        return train_dataset, eval_dataset

    def _format_chat_template(self, examples):
        """Format messages using the tokenizer's chat template."""
        texts = []
        for idx, messages in enumerate(examples["messages"]):
            try:
                formatted_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False
                )
                texts.append(formatted_text)
            except Exception as e:
                if idx < 3:
                    print(f"Warning: Failed to format example {idx}: {e}")
                    print(f"  Messages: {messages[:2] if len(messages) > 2 else messages}")
                texts.append("")
        return {self.TEXT_COLUMN: texts}

    def _save_to_cache(self, train_dataset, eval_dataset):
        """Save processed datasets to cache."""
        from modal import Volume

        print(f"Caching processed datasets to {self.dataset_cache_path}")
        self.dataset_cache_path.mkdir(parents=True, exist_ok=True)
        train_dataset.save_to_disk(self.dataset_cache_path / "train")
        eval_dataset.save_to_disk(self.dataset_cache_path / "eval")

        # Commit to Modal volume
        dataset_cache_volume = Volume.from_name("claude-dataset-cache")
        dataset_cache_volume.commit()
