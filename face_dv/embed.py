import numpy as np
import torch
import torch.nn.functional as F


def to_gray(img_rgb):
    return (0.299 * img_rgb[..., 0] + 0.587 * img_rgb[..., 1] + 0.114 * img_rgb[..., 2]).astype(np.float32)


class SiameseEmbedder:
    """Our ORL-trained metric network (contrastive / triplet checkpoints give cosine-comparable embeddings)."""
    name = "siamese"

    def __init__(self, ckpt, device="cpu"):
        from face_dv.ver.models import EmbedNet
        ck = torch.load(ckpt, map_location="cpu")
        if ck.get("sigmoid_out"):
            raise ValueError("bce checkpoints score pairs with a learned head; use a contrastive/triplet checkpoint")
        self.net = EmbedNet(ck["dim"], tuple(ck.get("widths", (16, 32, 64, 96, 128))), input_scale=ck.get("input_scale", 1.0)).eval().to(device); self.net.load_state_dict(ck["net"]); self.dev = device
        self.threshold = ck.get("threshold")

    @torch.no_grad()
    def __call__(self, faces_rgb):
        x = torch.stack([F.interpolate(torch.from_numpy(to_gray(f))[None, None], size=(112, 92), mode="area")[0]
                         for f in faces_rgb]).to(self.dev)
        return self.net(x.clamp(0, 255)).cpu().numpy()


class FacenetEmbedder:
    """facenet-pytorch InceptionResnetV1 (VGGFace2 weights): reference baseline."""
    name = "facenet_vggface2"
    threshold = None

    def __init__(self, device="cpu"):
        from facenet_pytorch import InceptionResnetV1
        self.net = InceptionResnetV1(pretrained="vggface2").eval().to(device); self.dev = device

    @torch.no_grad()
    def __call__(self, faces_rgb):
        x = torch.stack([F.interpolate(torch.from_numpy(f.astype(np.float32)).permute(2, 0, 1)[None], size=(160, 160),
                                       mode="bilinear", align_corners=False)[0] for f in faces_rgb]).to(self.dev)
        return self.net((x - 127.5) / 128.0).cpu().numpy()
