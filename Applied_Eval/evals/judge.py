
import os
import json
import time
import asyncio

import threading

from dotenv import load_dotenv
from openai import OpenAI, AsyncOpenAI, RateLimitError
from openai.types.chat import ChatCompletionMessageParam
from deepeval.models import DeepEvalBaseLLM

load_dotenv()

BASE_URL = "https://integrate.api.nvidia.com/v1"
MIN_INTERVAL = 2.0


class NvidiaJudge(DeepEvalBaseLLM):
    def __init__(self, model_name=None):
        self.model_name = model_name or os.getenv(
            "NVIDIA_JUDGE_MODEL",
            "nvidia/nemotron-3-super-120b-a12b",
        )

        key = os.getenv("NVIDIA_API_KEY")
        if not key:
            raise ValueError(
                "NVIDIA_API_KEY not found. Add it to .env"
            )

        self.client = OpenAI(
            base_url=BASE_URL,
            api_key=key,
        )
        self.aclient = AsyncOpenAI(
            base_url=BASE_URL,
            api_key=key,
        )

        self._last = 0.0
        self._sync_lock = threading.Lock()
        self._async_lock = asyncio.Lock()
        super().__init__(model=self.model_name)

    def load_model(self):
        return self.client

    def _messages(
        self,
        prompt: str,
        schema=None,
    ) -> list[ChatCompletionMessageParam]:
        if schema is not None:
            prompt += (
                "\n\nReturn ONLY a valid JSON object matching "
                "this JSON schema. Do not include Markdown or "
                "explanatory text:\n"
                + json.dumps(schema.model_json_schema())
            )

        return [{"role": "user", "content": prompt}]

    def _parse(self, text, schema=None):
        if not text or not text.strip():
            raise ValueError(
                "NVIDIA judge returned an empty response."
            )

        if schema is None:
            return text

        text = text.strip()
        decoder = json.JSONDecoder()
        validation_errors = []

        for start, char in enumerate(text):
            if char != "{":
                continue

            try:
                obj, _ = decoder.raw_decode(text[start:])
            except json.JSONDecodeError:
                continue

            try:
                return schema.model_validate(obj)
            except Exception as exc:
                validation_errors.append(str(exc))

        details = (
            validation_errors[-1]
            if validation_errors
            else "No valid JSON object found."
        )

        raise ValueError(
            f"Could not parse NVIDIA response as "
            f"{schema.__name__}: {details}. "
            f"Response preview: {text[:1000]!r}"
        )

    def _wait_sync(self):
        with self._sync_lock:
            gap = MIN_INTERVAL - (
                time.monotonic() - self._last
            )
            if gap > 0:
                time.sleep(gap)

            self._last = time.monotonic()

    async def _wait_async(self):
        async with self._async_lock:
            gap = MIN_INTERVAL - (
                time.monotonic() - self._last
            )
            if gap > 0:
                await asyncio.sleep(gap)

            self._last = time.monotonic()

    def generate(self, prompt: str, schema=None):
        for attempt in range(4):
            self._wait_sync()

            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=self._messages(prompt, schema),
                    temperature=0,
                )

                return self._parse(
                    response.choices[0].message.content,
                    schema,
                )

            except RateLimitError:
                if attempt < 3:
                    time.sleep(30)
                    continue
                raise

    async def a_generate(self, prompt: str, schema=None):
        for attempt in range(4):
            await self._wait_async()

            try:
                response = (
                    await self.aclient.chat.completions.create(
                        model=self.model_name,
                        messages=self._messages(prompt, schema),
                        temperature=0,
                    )
                )

                return self._parse(
                    response.choices[0].message.content,
                    schema,
                )

            except RateLimitError:
                if attempt < 3:
                    await asyncio.sleep(30)
                    continue
                raise

    def get_model_name(self):
        return self.model_name


if __name__ == "__main__":
    print(
        NvidiaJudge().generate(
            "Reply with exactly: judge ok"
        )
    )
