from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)
import torch
from typing import Any, cast


class llm_model:
    """Load a language model and generate answers from retrieved context."""
    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B"):
        """Load the tokenizer and language model."""
        self.tokenizer: PreTrainedTokenizerBase = (
            AutoTokenizer.from_pretrained(model_name)
        )
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16
        )

    def Generate_answer(self, query: str, context: str) -> str:
        """Generate an answer from a question and context."""
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant that answers questions "
                    "using the provided context from the user's files.\n"
                    "Only use information from the povided context. "
                ),
            },
            {
                "role": "user",
                "content": (
                    f"<context>\n"
                    f"{context}\n"
                    f"</context>\n\n"
                    f"<question>\n"
                    f"{query}\n"
                    f"</question>"
                ),
            },
        ]

        ids: Any = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=False,
        )

        output: Any = self.model.generate(
            **ids,
            max_new_tokens=180,
        )

        return cast(str, self.tokenizer.decode(
            output.tolist()[0][len(ids["input_ids"][0]):],
            skip_special_tokens=True,
        ))
