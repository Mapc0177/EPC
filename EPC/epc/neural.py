"""Local model assets supplied by the caller; no automatic downloads."""
def load_tokenizer(directory):
    from transformers import RobertaTokenizer
    tokenizer = RobertaTokenizer.from_pretrained(str(directory), local_files_only=True)
    tokenizer.add_tokens(["<mask0>"], special_tokens=True)
    return tokenizer


def load_model(encoder_directory, checkpoint, seed=20261122, device="cuda:0"):
    import torch
    from transformers import RobertaConfig, RobertaModel
    from .model import EPCEncoderAdaptation
    if not device.startswith("cuda"):
        raise ValueError("Neural execution requires an explicitly selected CUDA device")
    config = RobertaConfig.from_pretrained(str(encoder_directory), local_files_only=True)
    config.is_decoder = True
    encoder, info = RobertaModel.from_pretrained(
        str(encoder_directory), config=config, add_pooling_layer=False,
        local_files_only=True, output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Encoder assets do not match the expected model")
    model = EPCEncoderAdaptation(encoder, "MIL", seed, 12, False, "unixcoder_encoder_only")
    state = torch.load(checkpoint, map_location="cpu")
    model.load_adapted(state["model"] if "model" in state else state)
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return model.to(device)
