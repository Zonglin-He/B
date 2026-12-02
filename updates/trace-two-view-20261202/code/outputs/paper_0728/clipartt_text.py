"""Cache CLIPArTT's frozen text encoder at the native CUDA batch shape."""
from itertools import product
import torch

def cache_frozen_prompts(adapter, *, verify_every_call=False):
    visual_ids = {id(p) for p in adapter.model.visual.parameters()}
    for group in adapter.optimizer.param_groups:
        assert all(id(p) in visual_ids for p in group["params"])
    model = adapter.model
    encode_native = model.encode_text
    names = [adapter.getprompt(adapter.k, order, adapter.classes)
             for order in product(range(len(adapter.classes)), repeat=adapter.k)]
    templates = torch.cat([adapter.tokenize(name) for name in names]).to(adapter.device)
    checked_sizes = set()
    bank = {}
    # Only visual LayerNorm is stepped. The optimizer never consumes text grads.
    @torch.no_grad()
    def encode(tokens):
        batch = len(tokens)
        if batch < len(templates):
            return encode_native(tokens)
        matches = (tokens[:, None, :] == templates[None, :, :]).all(-1)
        if not bool(matches.any(dim=1).all()):
            return encode_native(tokens)
        if batch not in bank:
            order = torch.arange(batch, device=tokens.device) % len(templates)
            bank[batch] = encode_native(templates[order])[:len(templates)].clone()
        mapped = bank[batch].index_select(0, matches.to(torch.long).argmax(1))
        if batch not in checked_sizes or verify_every_call:
            actual = encode_native(tokens)
            if not torch.equal(mapped, actual):
                # Keep the native output and evaluation order if the GPU uses
                # different rounding for any row of this batch shape.
                bank[batch] = None
                return actual
            checked_sizes.add(batch)
        return mapped

    @torch.no_grad()
    def encode_or_fallback(tokens):
        if len(tokens) in bank and bank[len(tokens)] is None:
            return encode_native(tokens)
        return encode(tokens)

    model.encode_text = encode_or_fallback
    return checked_sizes
