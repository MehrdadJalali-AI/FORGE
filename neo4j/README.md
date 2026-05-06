# Neo4j Notes for FORGE

## Graph Representation

- `MOF` nodes store descriptor and provenance metadata (`filename`, `MOF_name`, `PLD`, `PLD_class`, `LCD`, `AV_VF`, `ASA_m2_g`, `primary_metal`, `has_OMS_bool`, `node_description`, `embedding_model`, `community_id`).
- `SIMILAR_TO` edges are undirected semantic-similarity links with `score`, `model`, `backend`, and `top_k`.

## Import Workflow

1. Build graph artifacts under `outputs/graph/`.
2. Build node/edge export tables via:
   `PYTHONPATH=src python3 -m forge.graph.graphrag_build --input data/processed/2019-ASR_with_names.csv --embedding-config outputs/embeddings/minilm/embedding_config.json --edges outputs/graph/minilm/edges_topk_hnsw.csv`
3. Use the generated node file `outputs/data/mof_graphrag_nodes.csv` and edge file `outputs/graph/minilm/edges_topk_hnsw.csv` for Neo4j loading.

## Query Top Candidate Neighborhoods

```cypher
MATCH (m:MOF)-[r:SIMILAR_TO]-(n:MOF)
WHERE m.filename IN $candidate_filenames
RETURN m.filename, m.mof_name, n.filename, n.mof_name, r.score
ORDER BY r.score DESC
```

## Figure 11 Style Subgraph

- Use constrained case-study outputs from `outputs/reports/case_study_constrained_retrieval.csv`.
- Generate a local retrieval neighborhood plot with:
  `PYTHONPATH=src python3 scripts/export_neo4j_subgraph.py`.
- Output figures are written to `outputs/figures/`.
