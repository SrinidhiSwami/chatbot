"""
Local Mistral-7B-Instruct-v0.2 provider.

Loads the model lazily (on first generate() call, not at import time) so
importing this module never requires a GPU or downloaded weights — this
keeps the rest of the codebase importable/testable without the model
present.

Requires: transformers, bitsandbytes, torch, accelerate (see requirements.txt)
"""

import config
from llm.provider import LLMProvider
from logs.logger import get_logger

logger = get_logger(__name__)


class LocalMistralProvider(LLMProvider):
    def __init__(self):
        self._model = None
        self._tokenizer = None

    def _load(self):
        """Lazy-load the model + tokenizer on first use."""
        if self._model is not None:
            return

        logger.info("Loading local model %s ...", config.LOCAL_MODEL_NAME)

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        quantization_config = None
        if config.LOCAL_MODEL_LOAD_IN_4BIT:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

        self._tokenizer = AutoTokenizer.from_pretrained(config.LOCAL_MODEL_NAME)
        self._model = AutoModelForCausalLM.from_pretrained(
            config.LOCAL_MODEL_NAME,
            quantization_config=quantization_config,
            device_map="auto",
        )

        logger.info("Local model loaded.")

    def generate(self, prompt: str, stream: bool = False):
        self._load()

        import torch

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)

        if not stream:
            with torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=config.LOCAL_MODEL_MAX_NEW_TOKENS,
                    temperature=config.LOCAL_MODEL_TEMPERATURE,
                    do_sample=config.LOCAL_MODEL_TEMPERATURE > 0,
                )
            full_text = self._tokenizer.decode(
                output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            return full_text.strip()

        return self._generate_streaming(inputs)

    def _generate_streaming(self, inputs):
        import threading

        import torch
        from transformers import TextIteratorStreamer

        streamer = TextIteratorStreamer(
            self._tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        generation_kwargs = dict(
            **inputs,
            max_new_tokens=config.LOCAL_MODEL_MAX_NEW_TOKENS,
            temperature=config.LOCAL_MODEL_TEMPERATURE,
            do_sample=config.LOCAL_MODEL_TEMPERATURE > 0,
            streamer=streamer,
        )

        thread = threading.Thread(target=self._model.generate, kwargs=generation_kwargs)
        thread.start()

        for text_chunk in streamer:
            yield text_chunk

        thread.join()
