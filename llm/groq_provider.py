"""
Groq-hosted LLM provider.

Implements the same generate(prompt, stream=False) interface as
LocalMistralProvider, using Groq's OpenAI-compatible chat completions API.
Nothing outside llm/generate.py should import this class directly — always
go through llm.generate.generate().
"""

import config
from llm.provider import LLMProvider
from logs.logger import get_logger

logger = get_logger(__name__)


class GroqProvider(LLMProvider):
    def __init__(self):
        if not config.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is not set in config/.env. Set it before using "
                "LLM_PROVIDER=groq."
            )

        from groq import Groq

        self._client = Groq(api_key=config.GROQ_API_KEY)
        self._model = config.GROQ_MODEL_NAME

    def generate(self, prompt: str, stream: bool = False):
        """
        Args:
            prompt: the fully-constructed prompt string from llm/prompts.py.
            stream: if True, returns a generator yielding text chunks as
                    Groq streams them back. If False, returns the full
                    response as a single string.
        """
        messages = [{"role": "user", "content": prompt}]

        if stream:
            return self._generate_stream(messages)
        return self._generate_sync(messages)

    def _generate_sync(self, messages) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=config.LOCAL_MODEL_TEMPERATURE,
                max_tokens=config.LOCAL_MODEL_MAX_NEW_TOKENS,
                stream=False,
            )
        except Exception:
            logger.exception("Groq API call failed (model=%s)", self._model)
            return (
                "Sorry, I couldn't reach the language model service right now. "
                "Please try again in a moment."
            )

        return response.choices[0].message.content.strip()

    def _generate_stream(self, messages):
        try:
            stream = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=config.LOCAL_MODEL_TEMPERATURE,
                max_tokens=config.LOCAL_MODEL_MAX_NEW_TOKENS,
                stream=True,
            )
        except Exception:
            logger.exception("Groq streaming API call failed (model=%s)", self._model)
            yield (
                "Sorry, I couldn't reach the language model service right now. "
                "Please try again in a moment."
            )
            return

        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta
