# Graph Frugality Summary

- Computational backend: hnsw
- Nodes: 12020
- Edges: 104746
- Possible undirected edges: 72234190
- Density: 0.001450
- Mean degree: 17.429
- Construction time (s): 0.393
- Exact-audit overlap: 0.828
- Community method: louvain
- Modularity: 0.942

Frugality interpretation:
1. Sparse edge realization controls storage and traversal complexity.
2. HNSW approximate kNN controls graph construction cost.
3. Exact-audit overlap quantifies approximation fidelity.
4. Full graph artifacts are persisted for reproducibility and auditability.
