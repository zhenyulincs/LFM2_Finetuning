"""
Model Testing Module
Handles inference testing and Claude Code XML validation.
"""

import pathlib
import re
from typing import Dict, List, Any


class ModelTester:
    """Handles model testing and validation of Claude Code XML format."""

    def __init__(self, experiment_name: str):
        self.experiment_name = experiment_name
        self.model_path = pathlib.Path("/checkpoints") / "experiments" / experiment_name / "final_model"

    def run_tests(self, test_prompts: List[Dict[str, Any]] = None):
        """Test the finetuned model on sample function calling prompts."""
        from model_loader import ModelLoader

        print("="*80)
        print("TESTING FINETUNED MODEL - CLAUDE CODE TOOL CALL FORMAT")
        print("="*80)

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}")

        # Load model for inference
        loader = ModelLoader(None)
        model, tokenizer = loader.load_for_inference(str(self.model_path))

        # Use default test cases if none provided
        if test_prompts is None:
            test_prompts = self._get_default_test_cases()

        print(f"\nTesting {len(test_prompts)} prompts for Claude Code XML tool call format...\n")

        results = []
        passed_tests = 0
        failed_tests = 0

        for i, test_case in enumerate(test_prompts, 1):
            if isinstance(test_case, str):
                test_case = {
                    "prompt": test_case,
                    "system": "You are a helpful assistant with access to various functions."
                }

            result = self._run_single_test(test_case, model, tokenizer, i, len(test_prompts))
            results.append(result)

            if result["passed"]:
                passed_tests += 1
            else:
                failed_tests += 1

        self._print_summary(passed_tests, failed_tests, len(test_prompts))

        return results

    def _get_default_test_cases(self):
        """Get default test cases for function calling."""
        return [
            {
                "prompt": "What's the weather like in San Francisco?",
                "expected_function": "get_weather",
                "system": """<functions>
<function>{"name": "get_weather", "description": "Get current weather information for a location", "parameters": {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "properties": {"location": {"type": "string", "description": "The city name or location to get weather for"}}, "required": ["location"]}}</function>
</functions>

You are a helpful assistant. Use the available functions when needed."""
            },
            {
                "prompt": "Can you search for the latest news about AI?",
                "expected_function": "search",
                "system": """<functions>
<function>{"name": "search", "description": "Search for information on the internet", "parameters": {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "properties": {"query": {"type": "string", "description": "The search query"}}, "required": ["query"]}}</function>
</functions>

You are a helpful assistant. Use the available functions when needed."""
            },
            {
                "prompt": "Calculate the sum of 25 and 37",
                "expected_function": "calculate",
                "system": """<functions>
<function>{"name": "calculate", "description": "Perform mathematical calculations", "parameters": {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "properties": {"operation": {"type": "string", "description": "The mathematical operation to perform", "enum": ["add", "subtract", "multiply", "divide"]}, "a": {"type": "number", "description": "First number"}, "b": {"type": "number", "description": "Second number"}}, "required": ["operation", "a", "b"]}}</function>
</functions>

You are a helpful assistant. Use the available functions when needed."""
            },
            {
                "prompt": "Send an email to john@example.com with subject 'Meeting'",
                "expected_function": "send_email",
                "system": """<functions>
<function>{"name": "send_email", "description": "Send an email to a recipient", "parameters": {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "properties": {"recipient": {"type": "string", "description": "Email address of the recipient"}, "subject": {"type": "string", "description": "Email subject line"}, "body": {"type": "string", "description": "Email body content"}}, "required": ["recipient", "subject"]}}</function>
</functions>

You are a helpful assistant. Use the available functions when needed."""
            },
        ]

    def _run_single_test(self, test_case, model, tokenizer, test_num, total_tests):
        """Run a single test case."""
        prompt = test_case["prompt"]
        system_msg = test_case.get("system", "You are a helpful assistant with access to various functions.")
        expected_fn = test_case.get("expected_function")

        print(f"\n{'='*80}")
        print(f"Test {test_num}/{total_tests}")
        print(f"{'='*80}")
        print(f"Prompt: {prompt}")
        if expected_fn:
            print(f"Expected function: {expected_fn}")
        print()

        # Format as a conversation
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt}
        ]

        # Apply chat template
        formatted_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # Tokenize
        inputs = tokenizer(formatted_prompt, return_tensors="pt").to("cuda")

        # Generate
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        # Decode
        response = tokenizer.decode(outputs[0], skip_special_tokens=False)

        # Extract just the assistant's response
        if "ASSISTANT:" in response:
            response = response.split("ASSISTANT:")[-1].strip()
        elif "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1].strip()

        print(f"Response:\n{response}\n")

        # Validate Claude Code XML format
        validation_result = self._validate_tool_call_format(response, expected_fn)

        if validation_result["valid"]:
            print("✓ PASS - Valid Claude Code tool call format detected")
            if validation_result.get("functions"):
                print(f"  Functions called: {', '.join(validation_result['functions'])}")
        else:
            print("✗ FAIL - Invalid or missing tool call format")

        if validation_result.get("errors"):
            print(f"  Errors: {', '.join(validation_result['errors'])}")

        return {
            "prompt": prompt,
            "response": response,
            "validation": validation_result,
            "passed": validation_result["valid"]
        }

    def _validate_tool_call_format(self, response: str, expected_function: str = None) -> Dict[str, Any]:
        """
        Validate if the response contains proper Claude Code XML tool call format.

        Expected format:
        <function_calls>
        <invoke name="function_name">
        <parameter name="param_name">value</parameter>
        </invoke>
        </function_calls>

        Returns dict with 'valid', 'functions', and 'errors' keys.
        """
        result = {
            "valid": False,
            "functions": [],
            "errors": []
        }

        # Check for function_calls tags
        if "<function_calls>" not in response:
            result["errors"].append("Missing <function_calls> opening tag")
            return result

        if "</function_calls>" not in response:
            result["errors"].append("Missing </function_calls> closing tag")
            return result

        # Extract function_calls block
        try:
            # Find all invoke blocks
            invoke_pattern = r'<invoke\s+name="([^"]+)">(.*?)</invoke>'
            invokes = re.findall(invoke_pattern, response, re.DOTALL)

            if not invokes:
                result["errors"].append("No <invoke> blocks found")
                return result

            # Extract function names
            for func_name, params in invokes:
                result["functions"].append(func_name)

            # Check if expected function was called
            if expected_function:
                if expected_function not in result["functions"]:
                    result["errors"].append(f"Expected function '{expected_function}' not called")
                    return result

            result["valid"] = True

        except Exception as e:
            result["errors"].append(f"XML parsing error: {str(e)}")

        return result

    def _print_summary(self, passed_tests, failed_tests, total_tests):
        """Print test summary."""
        print("\n" + "="*80)
        print("TESTING SUMMARY")
        print("="*80)
        print(f"Total tests: {total_tests}")
        print(f"✓ Passed: {passed_tests} ({passed_tests/total_tests*100:.1f}%)")
        print(f"✗ Failed: {failed_tests} ({failed_tests/total_tests*100:.1f}%)")
        print("="*80)
