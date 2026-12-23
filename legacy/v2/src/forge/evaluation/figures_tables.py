import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml


def _save(fig, base):
    fig.tight_layout()
    fig.savefig(str(base) + '.png', dpi=300)
    fig.savefig(str(base) + '.pdf')
    plt.close(fig)


def to_tex(df: pd.DataFrame, path: Path):
    path.write_text(df.to_latex(index=False), encoding='utf-8')


def compact_method(df: pd.DataFrame) -> pd.DataFrame:
    cols = ['method_name', 'Precision@10', 'nDCG@10', 'Hit@10', 'latency_seconds']
    d = df[cols].copy()
    d.columns = ['Method', 'P@10', 'nDCG@10', 'Hit@10', 'Latency_s']
    d[['P@10', 'nDCG@10', 'Hit@10', 'Latency_s']] = d[['P@10', 'nDCG@10', 'Hit@10', 'Latency_s']].round(3)
    return d.sort_values('nDCG@10', ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    fig_dir = Path(cfg['paths']['figures_dir']); fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir = Path(cfg['paths']['tables_dir']); tab_dir.mkdir(parents=True, exist_ok=True)

    enriched = pd.read_csv(cfg['paths']['enriched_csv'])

    # fig 1: pipeline architecture
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.axis('off')
    steps = ['CoRE MOF', 'Curation', 'Node Text', 'Embeddings', 'Sparse kNN Graph', 'Retrieval Baselines', 'Constrained Hybrid', 'Evidence-Checked Reasoning']
    xs = [0.05, 0.17, 0.29, 0.41, 0.56, 0.71, 0.84, 0.95]
    for i, (x, s) in enumerate(zip(xs, steps)):
        ax.text(x, 0.5, s, ha='center', va='center', bbox=dict(boxstyle='round,pad=0.3', fc='#e8f0fe', ec='#4a6fa5'))
        if i < len(xs) - 1:
            ax.annotate('', xy=(xs[i+1]-0.05, 0.5), xytext=(x+0.05, 0.5), arrowprops=dict(arrowstyle='->', lw=1.5))
    _save(fig, fig_dir / 'fig_pipeline_architecture')

    ns = enriched['name_source'].value_counts()
    fig, ax = plt.subplots(figsize=(8, 4)); ns.plot(kind='bar', ax=ax); ax.set_ylabel('Count'); ax.set_title('Name source distribution'); _save(fig, fig_dir / 'fig_name_source_distribution')

    pld = enriched['PLD_class'].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4)); pld.plot(kind='bar', ax=ax); ax.set_ylabel('Count'); ax.set_title('PLD class distribution'); _save(fig, fig_dir / 'fig_pld_distribution')

    pm = enriched['primary_metal'].value_counts().head(15)
    fig, ax = plt.subplots(figsize=(8, 4)); pm.plot(kind='bar', ax=ax); ax.set_ylabel('Count'); ax.set_title('Primary metal distribution (top 15)'); _save(fig, fig_dir / 'fig_primary_metal_distribution')

    gdeg = Path(cfg['paths']['graph_dir']) / 'minilm' / 'degree_distribution.csv'
    if gdeg.exists():
        dd = pd.read_csv(gdeg)
        fig, ax = plt.subplots(figsize=(6, 4)); dd['degree'].hist(ax=ax, bins=25); ax.set_xlabel('Degree'); ax.set_ylabel('Nodes'); ax.set_title('Graph degree distribution'); _save(fig, fig_dir / 'fig_graph_degree_distribution')

    comm = Path(cfg['paths']['graph_dir']) / 'minilm' / 'node_communities.csv'
    if comm.exists() and len(pd.read_csv(comm)):
        cs = pd.read_csv(comm)['community_id'].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4)); cs.hist(ax=ax, bins=min(30, len(cs))); ax.set_xlabel('Community size'); ax.set_ylabel('Frequency'); ax.set_title('Community size distribution'); _save(fig, fig_dir / 'fig_community_size_distribution')

    metrics = Path(cfg['paths']['benchmark_dir']) / 'metrics_summary.csv'
    if metrics.exists():
        ms = pd.read_csv(metrics)
        ms2 = ms.sort_values('nDCG@10', ascending=False).head(12)
        fig, ax = plt.subplots(figsize=(10, 4)); ax.bar(ms2['method_name'], ms2['nDCG@10']); ax.set_xticklabels(ms2['method_name'], rotation=45, ha='right'); ax.set_ylabel('nDCG@10'); ax.set_title('Baseline comparison (sorted by nDCG@10)'); _save(fig, fig_dir / 'fig_baseline_comparison_ndcg')

        la = ms[ms['method_name'].str.contains('hybrid_minilm_lambda_', na=False)].copy()
        if len(la):
            la['lambda'] = la['method_name'].str.extract(r'lambda_(0\.\d|1\.0)').astype(float)
            la = la.sort_values('lambda')
            fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(la['lambda'], la['nDCG@10'], marker='o', label='nDCG@10'); ax.plot(la['lambda'], la['Precision@10'], marker='s', label='P@10'); ax.set_xlabel('lambda'); ax.set_ylabel('Score'); ax.set_title('Lambda ablation'); ax.legend(); _save(fig, fig_dir / 'fig_lambda_ablation')

        cons = ms[ms['method_name'].str.contains('descriptor_filter_baseline|vector_only_minilm|hybrid_minilm_lambda_0.9|graph_only_minilm|constrained_hybrid_minilm', na=False)].copy()
        if len(cons):
            cons = cons.sort_values('nDCG@10', ascending=False)
            fig, ax = plt.subplots(figsize=(9, 4)); ax.bar(cons['method_name'], cons['nDCG@10']); ax.set_xticklabels(cons['method_name'], rotation=40, ha='right'); ax.set_ylabel('nDCG@10'); ax.set_title('Constrained retrieval comparison'); _save(fig, fig_dir / 'fig_constrained_retrieval_comparison')

        emb = ms[ms['method_name'].str.contains('minilm|matbert', na=False)]
        if len(emb):
            emb = emb.sort_values('nDCG@10', ascending=False).head(10)
            fig, ax = plt.subplots(figsize=(8, 4)); ax.bar(emb['method_name'], emb['nDCG@10']); ax.set_xticklabels(emb['method_name'], rotation=40, ha='right'); ax.set_ylabel('nDCG@10'); ax.set_title('Embedding comparison'); _save(fig, fig_dir / 'fig_embedding_comparison')

    # provenance diagram with flow + counts
    case = Path('outputs/reports/case_study_constrained_retrieval.csv')
    if case.exists():
        cdf = pd.read_csv(case)
        n_final = min(5, len(cdf))
    else:
        n_final = 0
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis('off')
    boxes = [
        (0.08, 'Query'),
        (0.25, 'Descriptor\\nconstraints'),
        (0.45, 'Semantic\\nseeds'),
        (0.65, 'Graph\\nneighbors'),
        (0.86, f'Checked\\nrecommendations\\n(top {n_final})'),
    ]
    for i, (x, t) in enumerate(boxes):
        ax.text(x, 0.52, t, ha='center', va='center', bbox=dict(boxstyle='round,pad=0.35', fc='#f5f5f5', ec='#333'))
        if i < len(boxes) - 1:
            ax.annotate('', xy=(boxes[i+1][0]-0.08, 0.52), xytext=(x+0.08, 0.52), arrowprops=dict(arrowstyle='->', lw=1.5))
    _save(fig, fig_dir / 'fig_retrieval_provenance_case_study')

    # raw vs checked faithfulness
    raw = Path('outputs/tables/table_llm_faithfulness_raw.csv')
    chk = Path('outputs/tables/table_llm_faithfulness_checked.csv')
    if raw.exists() and chk.exists():
        rdf = pd.read_csv(raw); cdf = pd.read_csv(chk)
        raw_rate = float(rdf['unsupported_claim'].mean()) if len(rdf) else 0.0
        chk_rate = float(cdf['unsupported_claim'].mean()) if len(cdf) else 0.0
        fig, ax = plt.subplots(figsize=(5, 4)); ax.bar(['Raw', 'Checked'], [raw_rate, chk_rate], color=['#d9534f', '#5cb85c']); ax.set_ylim(0, 1.05); ax.set_ylabel('Unsupported claim rate'); ax.set_title('LLM faithfulness: raw vs checked'); _save(fig, fig_dir / 'fig_llm_faithfulness_raw_vs_checked')

    rt = []
    for model in ['minilm', 'matbert']:
        c = Path(cfg['paths']['embeddings_dir']) / model / 'embedding_config.json'
        if c.exists():
            rt.append({'Stage': f'embedding_{model}', 'Runtime_s': json.loads(c.read_text(encoding='utf-8')).get('runtime_seconds', 0)})
    g = Path(cfg['paths']['graph_dir']) / 'minilm' / 'graph_stats.json'
    if g.exists():
        rt.append({'Stage': 'graph_build', 'Runtime_s': json.loads(g.read_text(encoding='utf-8')).get('construction_time_seconds', 0)})
    b = Path(cfg['paths']['benchmark_dir']) / 'metrics_by_task.csv'
    if b.exists():
        bdf = pd.read_csv(b)
        rt.append({'Stage': 'benchmark_mean_query', 'Runtime_s': float(bdf['latency_seconds'].mean())})
    if rt:
        rdf = pd.DataFrame(rt)
        fig, ax = plt.subplots(figsize=(7, 4)); ax.bar(rdf['Stage'], rdf['Runtime_s']); ax.set_ylabel('Seconds'); ax.set_title('Runtime profile'); ax.set_xticklabels(rdf['Stage'], rotation=30, ha='right'); _save(fig, fig_dir / 'fig_runtime_profile')
        rdf['Runtime_s'] = rdf['Runtime_s'].round(3)
        rdf.to_csv(tab_dir / 'table_runtime_profile.csv', index=False)
        to_tex(rdf, tab_dir / 'table_runtime_profile.tex')

    # compact tables
    ds = pd.read_csv(tab_dir / 'table_dataset_statistics.csv') if (tab_dir / 'table_dataset_statistics.csv').exists() else pd.DataFrame()
    if len(ds):
        ds['value'] = ds['value'].round(3)
        ds.to_csv(tab_dir / 'table_dataset_statistics_compact.csv', index=False)
        to_tex(ds, tab_dir / 'table_dataset_statistics_compact.tex')

    ns_tbl = pd.read_csv(tab_dir / 'table_name_source_breakdown.csv') if (tab_dir / 'table_name_source_breakdown.csv').exists() else pd.DataFrame()
    if len(ns_tbl):
        ns_tbl = ns_tbl.sort_values('count', ascending=False)
        ns_tbl.to_csv(tab_dir / 'table_name_source_breakdown_compact.csv', index=False)
        to_tex(ns_tbl, tab_dir / 'table_name_source_breakdown_compact.tex')

    gs_path = tab_dir / 'table_graph_statistics.csv'
    if gs_path.exists():
        gs = pd.read_csv(gs_path)
        keep = ['n_nodes', 'n_edges', 'density', 'mean_degree', 'connected_components', 'largest_component_fraction', 'average_clustering', 'backend', 'top_k', 'construction_time_seconds', 'edge_overlap_with_exact', 'community_method', 'modularity']
        gc = gs[[c for c in keep if c in gs.columns]].copy()
        for c in gc.columns:
            if pd.api.types.is_numeric_dtype(gc[c]):
                gc[c] = gc[c].round(3)
        gc.to_csv(tab_dir / 'table_graph_statistics_compact.csv', index=False)
        to_tex(gc, tab_dir / 'table_graph_statistics_compact.tex')

    base = Path(tab_dir / 'table_baseline_comparison.csv')
    if base.exists():
        bdf = pd.read_csv(base)
        bc = compact_method(bdf)
        bc.to_csv(tab_dir / 'table_baseline_comparison_compact.csv', index=False)
        to_tex(bc, tab_dir / 'table_baseline_comparison_compact.tex')

    cons = Path(tab_dir / 'table_constrained_retrieval.csv')
    if cons.exists():
        cdf = pd.read_csv(cons)
        cc = compact_method(cdf)
        cc.to_csv(tab_dir / 'table_constrained_retrieval_compact.csv', index=False)
        to_tex(cc, tab_dir / 'table_constrained_retrieval_compact.tex')

    lam = Path(tab_dir / 'table_lambda_ablation.csv')
    if lam.exists():
        ldf = pd.read_csv(lam)
        lc = compact_method(ldf)
        lc.to_csv(tab_dir / 'table_lambda_ablation_compact.csv', index=False)
        to_tex(lc, tab_dir / 'table_lambda_ablation_compact.tex')

    emb = Path(tab_dir / 'table_embedding_comparison.csv')
    if emb.exists():
        edf = pd.read_csv(emb)
        if len(edf):
            ec = compact_method(edf)
            ec.to_csv(tab_dir / 'table_embedding_comparison_compact.csv', index=False)
            to_tex(ec, tab_dir / 'table_embedding_comparison_compact.tex')

    raw = Path(tab_dir / 'table_llm_faithfulness_raw.csv')
    chk = Path(tab_dir / 'table_llm_faithfulness_checked.csv')
    if raw.exists() and chk.exists():
        rdf = pd.read_csv(raw); cdf = pd.read_csv(chk)
        comp = pd.DataFrame([
            {'Mode': 'Raw', 'CandidateExistence': round(float(rdf['candidate_exists'].mean()), 3), 'UnsupportedClaimRate': round(float(rdf['unsupported_claim'].mean()), 3), 'EvidenceCoverage_ge3': round(float((rdf['evidence_fields_count'] >= 3).mean()), 3)},
            {'Mode': 'Checked', 'CandidateExistence': round(float(cdf['candidate_exists'].mean()), 3), 'UnsupportedClaimRate': round(float(cdf['unsupported_claim'].mean()), 3), 'EvidenceCoverage_ge3': round(float((cdf['evidence_fields_count'] >= 3).mean()), 3)},
        ])
        comp.to_csv(tab_dir / 'table_llm_faithfulness_comparison_compact.csv', index=False)
        to_tex(comp, tab_dir / 'table_llm_faithfulness_comparison_compact.tex')

    case = Path('outputs/reports/case_study_constrained_retrieval.csv')
    if case.exists():
        cdf = pd.read_csv(case)
        keep = ['rank', 'filename', 'MOF_name', 'primary_metal', 'PLD_class', 'PLD', 'has_OMS_bool', 'semantic_score', 'graph_score', 'combined_score']
        out = cdf[[c for c in keep if c in cdf.columns]].copy().head(10)
        for c in ['PLD', 'semantic_score', 'graph_score', 'combined_score']:
            if c in out.columns:
                out[c] = pd.to_numeric(out[c], errors='coerce').round(3)
        out.to_csv(tab_dir / 'table_case_study_candidates_compact.csv', index=False)
        to_tex(out, tab_dir / 'table_case_study_candidates_compact.tex')

    lim = pd.DataFrame([
        {'Limitation': 'Descriptor-relevance labels are not experimental adsorption labels', 'Control': 'Explicit validation-status statement in Results/Discussion'},
        {'Limitation': 'No external adsorption/synthesis dataset provided', 'Control': 'External validation template and no experimental claims'},
        {'Limitation': 'LLM raw rationales may include unsupported claims', 'Control': 'Evidence-checking and post-filtered outputs'},
    ])
    lim.to_csv(tab_dir / 'table_limitations_and_controls.csv', index=False)
    to_tex(lim, tab_dir / 'table_limitations_and_controls.tex')


if __name__ == '__main__':
    main()
