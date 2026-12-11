"""Exact-token BF16 generation with an explicit Qwen3 reasoning mode."""

from __future__ import annotations

import time
from contextlib import contextmanager

from .clients import HFClient


def response_parts(tokenizer, generated, thinking):
    raw = tokenizer.decode(generated, skip_special_tokens=False)
    if not thinking:
        return tokenizer.decode(generated, skip_special_tokens=True), "", raw, "disabled"
    end = tokenizer.convert_tokens_to_ids("</think>")
    indices = [i for i, value in enumerate(generated) if value == end]
    if len(indices) != 1:
        return (
            "",
            tokenizer.decode(generated, skip_special_tokens=True),
            raw,
            "missing_or_multiple_reasoning_terminators",
        )
    pos = indices[0]
    return (
        tokenizer.decode(generated[pos + 1 :], skip_special_tokens=True),
        tokenizer.decode(generated[:pos], skip_special_tokens=True),
        raw,
        "complete",
    )


class ScaleClient(HFClient):
    def __init__(self, path, *, model_id, max_new_tokens=384, context_limit=16384, thinking=False):
        super().__init__(path, max_new_tokens=max_new_tokens, context_limit=context_limit)
        self.thinking = thinking
        self.model_id = model_id
        self.metadata.update(
            model_id=model_id,
            thinking_enabled=thinking if "/Qwen3-" in model_id else None,
            generation_version="scale-exact-v1",
        )
        self.patch = None

    def render(self, messages):
        kwargs = {"enable_thinking": self.thinking} if "/Qwen3-" in self.model_id else {}
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs
        )

    @contextmanager
    def activation_patch(self, layer, position, vector):
        """Change one prefill activation, once; never modify later decoding steps."""
        torch = self.torch
        state = {"applications": 0}

        def hook(_module, _args, output):
            value = output if torch.is_tensor(output) else output[0]
            if state["applications"]:
                return output
            if value.shape[0] != 1 or position < 0 or position >= value.shape[1]:
                raise ValueError("Patch position is outside the initial prefill")
            changed = value.clone()
            changed[0, position] = vector.to(device=value.device, dtype=value.dtype)
            state["applications"] += 1
            return changed if torch.is_tensor(output) else (changed, *output[1:])

        handle = self.model.model.layers[layer].register_forward_hook(hook)
        try:
            yield state
        finally:
            handle.remove()

    def generate(self, messages, *, seed, temperature=0):
        torch = self.torch
        rendered = self.render(messages)
        enc = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(
            self.model.device
        )
        n = enc.input_ids.shape[1]
        if n + self.max_new_tokens > self.context_limit:
            raise ValueError("Context limit exceeded; truncation is forbidden")
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        settings = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
            "repetition_penalty": 1.0,
        }
        if temperature > 0:
            settings.update(temperature=temperature, top_p=0.95, top_k=50)
        start = time.monotonic()
        with torch.inference_mode():
            out = self.model.generate(**enc, **settings)
        generated = out[0, n:].tolist()
        self.calls += 1
        self.input_tokens += n
        self.output_tokens += len(generated)
        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else (eos or [])
        content, reasoning, raw, reasoning_status = response_parts(
            self.tokenizer, generated, self.thinking
        )
        return {
            "text": content,
            "private_reasoning": reasoning,
            "raw_decoded_text": raw,
            "reasoning_status": reasoning_status,
            "rendered_prompt": rendered,
            "input_ids": enc.input_ids[0].tolist(),
            "output_ids": generated,
            "seed": seed,
            "temperature": temperature,
            "top_p": 0.95 if temperature else None,
            "max_new_tokens": self.max_new_tokens,
            "generation_settings": settings,
            "thinking_enabled": self.metadata["thinking_enabled"],
            "finish_reason": "eos" if generated and generated[-1] in eos else "length",
            "elapsed_seconds": round(time.monotonic() - start, 4),
        }


def relative_layers(count):
    if count < 8:
        raise ValueError("At least eight transformer blocks required")
    return tuple(int(count * f) - 1 for f in (0.25, 0.375, 0.5, 0.625, 0.75))
