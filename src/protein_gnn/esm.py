"""Mean-pooled ESM-2 embeddings of the full protein sequences (sequence only, no structure)."""

import numpy as np
import torch

MODELS = {"esm2-35M": "facebook/esm2_t12_35M_UR50D", "esm2-650M": "facebook/esm2_t33_650M_UR50D"}
MAX_RESIDUES = 1022  # ESM-2 was trained on 1,024 tokens including the start and end tokens


@torch.no_grad()
def embed(seqs: list[str], name: str, device: str, token_budget: int = 12000) -> np.ndarray:
    from transformers import AutoTokenizer, EsmModel

    tok = AutoTokenizer.from_pretrained(name)
    model = EsmModel.from_pretrained(name, add_pooling_layer=False).to(device).eval()
    if device == "cuda":
        model = model.half()
    order = np.argsort([len(s) for s in seqs])[::-1]
    out = np.zeros((len(seqs), model.config.hidden_size), np.float32)
    i = 0
    while i < len(order):
        longest = min(len(seqs[order[i]]), MAX_RESIDUES) + 2
        n = max(1, token_budget // longest)
        batch = order[i:i + n]
        enc = tok([seqs[j][:MAX_RESIDUES] for j in batch], return_tensors="pt", padding=True).to(device)
        h = model(**enc).last_hidden_state.float()
        mask = enc["attention_mask"].clone()
        mask[:, 0] = 0  # drop the start token
        mask[torch.arange(len(batch)), enc["attention_mask"].sum(1) - 1] = 0  # and the end token
        out[batch] = ((h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)).cpu().numpy()
        i += n
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return out
