"""Apply the original Llama probe at layers 12 and 16."""

import torch


def logits(client, weights, prompt, output):
    ids = client.tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if not output:
        return {}
    inputs = torch.tensor([ids + output], device=client.model.device)
    with torch.inference_mode():
        hs = client.model.model(
            input_ids=inputs, output_hidden_states=True, use_cache=False
        ).hidden_states
        scores = {}
        for layer in (12, 16):
            vector = hs[layer][0, len(ids) :].float().mean(0).cpu().numpy()
            z = (vector - weights[f"mean_{layer}"]) / weights[f"scale_{layer}"]
            scores[str(layer)] = float(z @ weights[f"coef_{layer}"] + weights[f"intercept_{layer}"])
    return scores
