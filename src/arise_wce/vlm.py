from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Protocol


class VLM(Protocol):
    provider: str
    model: str

    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        image_path: str | Path | None = None,
        examples: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> dict[str, Any]: ...


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = str(text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object from the model.")
    return value


def _image_data_url(path: str | Path) -> str:
    image_path = Path(path)
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


class OpenAICompatibleVLM:
    """Adapter for OpenAI and Gemini's OpenAI-compatible endpoint."""

    def __init__(self, *, api_key: str, model: str, base_url: str | None = None, provider: str = "openai"):
        from openai import OpenAI

        self.provider = provider
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        image_path: str | Path | None = None,
        examples: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if image_path is not None:
            content.append({"type": "image_url", "image_url": {"url": _image_data_url(image_path), "detail": "low"}})
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for example in examples or []:
            example_content = [{"type": "text", "text": str(example.get("prompt", "Classify this example."))}]
            example_content.append(
                {"type": "image_url", "image_url": {"url": _image_data_url(example["image_path"]), "detail": "low"}}
            )
            messages.append({"role": "user", "content": example_content})
            messages.append({"role": "assistant", "content": json.dumps(example["response"])})
        messages.append({"role": "user", "content": content})
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            response = self.client.chat.completions.create(**kwargs, response_format={"type": "json_object"})
        except Exception as first_error:
            try:
                response = self.client.chat.completions.create(**kwargs)
            except Exception:
                raise first_error
        return parse_json_object(response.choices[0].message.content or "")


class QwenVLM:
    """Local Qwen2-VL adapter. Heavy dependencies are imported only when used."""

    provider = "qwen"

    def __init__(
        self,
        model: str = "Qwen/Qwen2-VL-2B-Instruct",
        *,
        min_pixels: int = 128 * 28 * 28,
        max_pixels: int = 256 * 28 * 28,
    ):
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        self.model = model
        self.processor = AutoProcessor.from_pretrained(model, min_pixels=min_pixels, max_pixels=max_pixels)
        self.model_object = Qwen2VLForConditionalGeneration.from_pretrained(
            model,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )

    def complete_json(
        self,
        *,
        system: str,
        prompt: str,
        image_path: str | Path | None = None,
        examples: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> dict[str, Any]:
        import torch
        from qwen_vl_utils import process_vision_info

        user_content: list[dict[str, Any]] = []
        if image_path is not None:
            user_content.append({"type": "image", "image": Path(image_path).resolve().as_uri()})
        user_content.append({"type": "text", "text": prompt})
        messages: list[dict[str, Any]] = [{"role": "system", "content": [{"type": "text", "text": system}]}]
        for example in examples or []:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": Path(example["image_path"]).resolve().as_uri()},
                        {"type": "text", "text": str(example.get("prompt", "Classify this example."))},
                    ],
                }
            )
            messages.append(
                {"role": "assistant", "content": [{"type": "text", "text": json.dumps(example["response"])}]}
            )
        messages.append({"role": "user", "content": user_content})
        rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[rendered], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
        ).to(self.model_object.device)
        with torch.no_grad():
            generated = self.model_object.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
            )
        trimmed = [output[len(source) :] for source, output in zip(inputs.input_ids, generated)]
        text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        return parse_json_object(text)
