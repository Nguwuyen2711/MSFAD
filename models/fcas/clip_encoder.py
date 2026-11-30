import torch
import torch.nn.functional as F


MOBILECLIP_MODEL = "MobileCLIP-S2"
TEXT_EMBED_DIM = 512


@torch.no_grad()
def encode_categories(class_names):
    """Generate fixed text embeddings in detector label order."""
    try:
        import open_clip
    except ImportError as error:
        raise ImportError("MSFAD training requires open_clip_torch and timm") from error

    encoder = open_clip.create_model(MOBILECLIP_MODEL, pretrained="datacompdr").eval()
    tokenizer = open_clip.get_tokenizer(MOBILECLIP_MODEL)
    prompts = ["background"] + [name.replace("_", " ") for name in class_names[1:]]
    return F.normalize(encoder.encode_text(tokenizer(prompts)).float(), dim=-1)
