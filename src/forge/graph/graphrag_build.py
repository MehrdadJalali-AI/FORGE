import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', default='data/processed/2019-ASR_with_names.csv')
    p.add_argument('--embedding-config', required=True)
    p.add_argument('--edges', required=True)
    p.add_argument('--communities', default='')
    p.add_argument('--degree', default='')
    p.add_argument('--skip-neo4j', action='store_true')
    p.add_argument('--uri', default='bolt://localhost:7687')
    p.add_argument('--user', default='neo4j')
    p.add_argument('--password', default='mofproject')
    p.add_argument('--database', default='neo4j')
    args = p.parse_args()

    nodes = pd.read_csv(args.input)
    edges = pd.read_csv(args.edges)
    cfg = json.loads(Path(args.embedding_config).read_text(encoding='utf-8'))
    nodes['embedding_model'] = cfg.get('model_key', cfg.get('model_name', 'unknown'))

    if args.communities and Path(args.communities).exists():
        nodes = nodes.merge(pd.read_csv(args.communities), on='filename', how='left')
    if args.degree and Path(args.degree).exists():
        nodes = nodes.merge(pd.read_csv(args.degree), on='filename', how='left')

    cols = ['filename', 'MOF_name', 'name_source', 'PLD', 'PLD_class', 'LCD', 'LFPD', 'AV_VF', 'AV_cm3_g', 'ASA_m2_g', 'All_Metals', 'primary_metal', 'has_OMS_bool', 'DOI_public', 'node_description', 'community_id', 'degree', 'embedding_model']
    for c in cols:
        if c not in nodes.columns:
            nodes[c] = None

    Path('outputs/data').mkdir(parents=True, exist_ok=True)
    nodes[cols].to_csv('outputs/data/mof_graphrag_nodes.csv', index=False)

    summary = {'nodes_written': int(len(nodes)), 'edges_loaded': int(len(edges)), 'embedding_model': nodes['embedding_model'].iloc[0] if len(nodes) else 'unknown', 'neo4j_skipped': bool(args.skip_neo4j)}

    if not args.skip_neo4j:
        try:
            from neo4j import GraphDatabase
            driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
            with driver.session(database=args.database) as s:
                s.run('CREATE CONSTRAINT mof_filename_unique IF NOT EXISTS FOR (m:MOF) REQUIRE m.filename IS UNIQUE')
                s.run('UNWIND $rows AS row MERGE (m:MOF {filename: row.filename}) SET m += row', rows=nodes[cols].to_dict(orient='records'))
                s.run('UNWIND $rows AS row MATCH (a:MOF {filename: row.source}) MATCH (b:MOF {filename: row.target}) MERGE (a)-[r:SIMILAR_TO]-(b) SET r.score=row.score, r.model=row.model, r.backend=row.backend, r.top_k=row.top_k', rows=edges.to_dict(orient='records'))
            driver.close()
            summary['neo4j_status'] = 'imported'
        except Exception as e:
            summary['neo4j_status'] = f'failed: {e}'

    Path('outputs/reports').mkdir(parents=True, exist_ok=True)
    Path('outputs/reports/neo4j_import_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
