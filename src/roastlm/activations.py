import torch


def _decoder_layers(model):
    return model.model.layers


@torch.no_grad()
def capture_resid_post(model, input_ids, layers, attention_mask=None) -> dict[int, torch.Tensor]:
    """Residual stream after decoder layer L, shape (batch, seq, d_model)."""
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer):
        def hook(module, args, output):
            out = output[0] if isinstance(output, tuple) else output
            captured[layer] = out.detach()
        return hook

    try:
        for layer in layers:
            handles.append(_decoder_layers(model)[layer].register_forward_hook(make_hook(layer)))
        model(input_ids=input_ids, attention_mask=attention_mask)
    finally:
        for h in handles:
            h.remove()
    return captured
