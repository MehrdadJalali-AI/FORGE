# FORGE Workflow

1. Enrich raw CoRE MOF data (`forge.data.name_enrichment`).
2. Build embeddings (`forge.retrieval.embeddings`).
3. Build sparse kNN graph (`forge.graph.knn_graph`).
4. Build graph-ready node artifacts and optional Neo4j import (`forge.graph.graphrag_build`).
5. Run retrieval benchmark (`forge.evaluation.benchmark`).
6. Run constrained case retrieval (`forge.retrieval.graphrag_retrieval`).
7. Generate reasoning and faithfulness checks (`forge.reasoning.llm_reasoning`, `forge.reasoning.faithfulness_eval`).
8. Generate manuscript figures and tables (`forge.evaluation.figures_tables`).
9. Compile manuscript from `manuscript/main.tex`.
