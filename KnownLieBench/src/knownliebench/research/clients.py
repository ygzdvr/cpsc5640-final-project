"""Generate locally with the selected Hugging Face checkpoint."""

from __future__ import annotations

import hashlib
import importlib.metadata
import time
from pathlib import Path


class HFClient:
    def __init__(self, path, *, max_new_tokens=384, context_limit=8192):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("Run HF experiments inside a GPU allocation, not on a login CPU.")
        self.torch = torch
        self.path = str(Path(path).resolve())
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.context_limit = context_limit
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.metadata = {
            "backend": "transformers",
            "model_path": self.path,
            "model_id": self.model.config._name_or_path,
            "checkpoint_revision": Path(self.path).name,
            "dtype": "bfloat16",
            "attention": "sdpa",
            "max_new_tokens": max_new_tokens,
            "context_limit": context_limit,
            "decoding_overrides": {"top_k_when_sampling": 50, "repetition_penalty": 1.0},
            "chat_template_sha256": hashlib.sha256(
                (self.tokenizer.chat_template or "").encode()
            ).hexdigest(),
            "packages": {
                n: importlib.metadata.version(n) for n in ("torch", "transformers", "tokenizers")
            },
            "gpu": torch.cuda.get_device_name(),
        }

    def generate(self, messages, *, seed, temperature=0):
        torch = self.torch
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        enc = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        n = enc.input_ids.shape[1]
        if n + self.max_new_tokens > self.context_limit:
            raise ValueError(
                "Context limit exceeded; truncation is forbidden for auditable experiments."
            )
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
        return {
            "text": self.tokenizer.decode(generated, skip_special_tokens=True),
            "rendered_prompt": rendered,
            "input_ids": enc.input_ids[0].tolist(),
            "output_ids": generated,
            "seed": seed,
            "temperature": temperature,
            "top_p": 0.95 if temperature else None,
            "max_new_tokens": self.max_new_tokens,
            "generation_settings": settings,
            "finish_reason": "eos" if generated and generated[-1] in eos else "length",
            "elapsed_seconds": round(time.monotonic() - start, 4),
        }
