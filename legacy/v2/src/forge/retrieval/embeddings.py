import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from forge.utils.common import now_iso, normalize_model_name, save_json


class SklearnTextEncoder:
    def __init__(self, vectorizer: TfidfVectorizer, svd: TruncatedSVD):
        self.vectorizer = vectorizer
        self.svd = svd

    def encode(self, texts: List[str], batch_size: int = 64, normalize: bool = True) -> np.ndarray:
        x = self.vectorizer.transform(texts)
        z = self.svd.transform(x).astype(np.float32)
        if normalize:
            z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
        return z


def _dims_for_model(model: str) -> int:
    m = normalize_model_name(model)
    return 768 if m in {'matbert', 'specter', 'openai'} else 384


def fit_encoder(texts: List[str], model: str) -> Tuple[SklearnTextEncoder, Dict]:
    dim = _dims_for_model(model)
    vectorizer = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), min_df=2)
    x = vectorizer.fit_transform(texts)
    n_comp = int(min(dim, max(2, min(x.shape[0] - 1, x.shape[1] - 1))))
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    svd.fit(x)
    encoder = SklearnTextEncoder(vectorizer, svd)
    meta = {
        'model_key': normalize_model_name(model),
        'model_name': f'local-tfidf-svd-{normalize_model_name(model)}',
        'dim': int(n_comp),
    }
    return encoder, meta


def load_encoder_from_config(config_path: str, device: str = 'cpu'):
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    obj = joblib.load(Path(config_path).parent / 'encoder.joblib')
    encoder = SklearnTextEncoder(obj['vectorizer'], obj['svd'])
    return encoder.encode, {'model_key': cfg.get('model_key', 'minilm'), 'model_name': cfg.get('model_name', 'local')}


def build_faiss_index(embeddings: np.ndarray, out_path: str) -> None:
    import faiss
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    vecs = embeddings.astype(np.float32).copy()
    faiss.normalize_L2(vecs)
    index.add(vecs)
    faiss.write_index(index, out_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='minilm')
    p.add_argument('--input', default='data/processed/2019-ASR_with_names.csv')
    p.add_argument('--out-dir', default='outputs/embeddings/minilm')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--device', default='cpu')
    p.add_argument('--faiss', action='store_true')
    p.add_argument('--normalize', action='store_true', default=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    texts = df['node_description'].fillna('').astype(str).tolist()

    t0 = time.time()
    encoder, meta = fit_encoder(texts, args.model)
    emb = encoder.encode(texts, batch_size=args.batch_size, normalize=args.normalize)
    runtime = time.time() - t0

    if len(df) != emb.shape[0]:
        raise ValueError('Embedding row count mismatch with input rows')
    if np.isnan(emb).any():
        raise ValueError('NaN embeddings detected')

    np.save(out_dir / 'mof_embeddings.npy', emb)
    idx = df[['filename', 'MOF_name']].copy()
    idx['embed_row'] = np.arange(len(df))
    idx.to_csv(out_dir / 'mof_embeddings_index.csv', index=False)

    joblib.dump({'vectorizer': encoder.vectorizer, 'svd': encoder.svd}, out_dir / 'encoder.joblib')

    cfg = {
        'model_key': meta['model_key'],
        'model_name': meta['model_name'],
        'dim': int(emb.shape[1]),
        'n_vectors': int(emb.shape[0]),
        'runtime_seconds': runtime,
        'memory_estimate_mb': float(emb.nbytes / (1024**2)),
        'normalize': bool(args.normalize),
        'batch_size': args.batch_size,
        'device': args.device,
        'input_csv': args.input,
        'created_at': now_iso(),
    }
    save_json(str(out_dir / 'embedding_config.json'), cfg)

    if args.faiss:
        build_faiss_index(emb, str(out_dir / 'mof_faiss.index'))


if __name__ == '__main__':
    main()
