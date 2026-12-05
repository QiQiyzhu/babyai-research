"""Original main-v1 policy, isolated from simulator imports for offline learning."""
import numpy as np
import torch
import torch.nn as nn
N_ACTIONS=7
CH_SCALE=np.array([10.,5.,2.],dtype=np.float32)

def build_vocab(missions) -> dict:
    words = sorted({w for m in missions for w in str(m).split()})
    return {w: i + 1 for i, w in enumerate(words)}  # 0 = <unk>


def encode_missions(missions, vocab) -> np.ndarray:
    """(N, max_len) int64 token ids, right-padded with 0."""
    toks = [[vocab.get(w, 0) for w in str(m).split()] for m in missions]
    L = max(len(t) for t in toks)
    out = np.zeros((len(toks), L), dtype=np.int64)
    for i, t in enumerate(toks):
        out[i, : len(t)] = t
    return out


def preprocess_images(images: np.ndarray) -> torch.Tensor:
    x = images.astype(np.float32) / CH_SCALE
    return torch.from_numpy(x).permute(0, 3, 1, 2)  # NCHW


class Model(nn.Module):
    """CNN visual encoder + mean word embeddings + direction one-hot.

    variant="concat":  conv stack -> flatten -> 64 ; [v ; l ; d] -> 128 -> 7
                       (baseline exactly as specified in the brief)
    variant="film":    identical stack, but the conv2/conv3 feature maps are
                       modulated per channel by the mission embedding:
                           h <- (1 + gamma(l)) * h + beta(l),  (gamma,beta)=W l
                       then the same flatten/proj/concat head.
    Only the fusion sites differ between variants.
    """

    def __init__(self, n_words, emb=32, vis=64, hidden=128, n_actions=N_ACTIONS,
                 variant="concat"):
        super().__init__()
        assert variant in ("concat", "film")
        self.variant = variant
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, padding=1)
        self.emb = nn.Embedding(n_words, emb, padding_idx=0)
        if variant == "film":
            self.film2 = nn.Linear(emb, 2 * 32)
            self.film3 = nn.Linear(emb, 2 * 32)
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(32 * 7 * 7, vis), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(vis + emb + 4, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def encode_language(self, mission_ids):
        mask = (mission_ids != 0).float().unsqueeze(-1)
        e = self.emb(mission_ids) * mask
        return e.sum(1) / mask.sum(1).clamp(min=1.0)

    def _film(self, layer, h, l):
        g, b = layer(l).chunk(2, dim=-1)
        return (1 + g)[:, :, None, None] * h + b[:, :, None, None]

    def forward(self, images, mission_ids, dirs):
        l = self.encode_language(mission_ids)
        h = torch.relu(self.conv1(images))
        h = self.conv2(h)
        if self.variant == "film":
            h = self._film(self.film2, h, l)
        h = torch.relu(h)
        h = self.conv3(h)
        if self.variant == "film":
            h = self._film(self.film3, h, l)
        v = self.proj(torch.relu(h))
        d = torch.nn.functional.one_hot(dirs, 4).float()
        return self.head(torch.cat([v, l, d], dim=-1))

    @torch.no_grad()
    def act(self, image, mission_ids, direction):
        self.eval()
        device = next(self.parameters()).device
        logits = self(
            preprocess_images(image[None]).to(device),
            torch.from_numpy(mission_ids).to(device),
            torch.tensor([direction]).to(device),
        )
        return int(logits.argmax(-1).item())


