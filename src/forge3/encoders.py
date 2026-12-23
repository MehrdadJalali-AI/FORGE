"""Real pretrained sentence/masked-LM encoders. The loaded checkpoint is recorded; there is no silent fallback."""
from __future__ import annotations
import hashlib, json, os, time
from pathlib import Path
import numpy as np


class Encoder:
    def __init__(self, name, cache="results/embeddings", device=None, batch=256, max_len=128):
        self.name, self.cache, self.batch, self.max_len, self.device, self.model = name, Path(cache), batch, max_len, device, None

    def _load(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(self.name); self.model = AutoModel.from_pretrained(self.name).to(self.device).eval()

    def __call__(self, texts):
        h = hashlib.sha1((self.name + str(self.max_len) + "\n".join(texts)).encode()).hexdigest()[:16]; f = self.cache / f"{h}.npy"
        if f.exists(): return np.load(f)
        import torch
        if self.model is None: self._load()
        t0, out = time.time(), np.zeros((len(texts), self.model.config.hidden_size), np.float32); o = np.argsort([len(t) for t in texts])
        with torch.inference_mode():
            for a in range(0, len(o), self.batch):
                ix = o[a:a + self.batch]; e = self.tok([texts[i] for i in ix], padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(self.device)
                z = self.model(**e).last_hidden_state; m = e["attention_mask"][..., None].to(z.dtype)
                out[ix] = torch.nn.functional.normalize((z * m).sum(1) / m.sum(1), dim=-1).float().cpu().numpy()   # mean pooling
        self.cache.mkdir(parents=True, exist_ok=True); np.save(f, out)
        with open(self.cache / "log.jsonl", "a") as g:
            g.write(json.dumps({"checkpoint": self.name, "revision": getattr(self.model.config, "_commit_hash", None), "n_texts": len(texts), "dim": out.shape[1],
                                "pooling": "mean", "max_len": self.max_len, "device": str(self.device), "seconds": round(time.time() - t0, 2)}) + "\n")
        return out
