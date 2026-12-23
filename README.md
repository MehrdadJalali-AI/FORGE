<p align="center">
  <img src="FORGE3.jpg" alt="FORGE conceptual art" width="900">
</p>

# FORGE: Frugal GraphRAG for auditable hypothesis prioritization over incomplete MOF databases

FORGE answers plain-language requests over a table of metal–organic frameworks (MOFs) in which some entries are missing. Every step can be checked: how the request was read, which records are certain, which were added at a chosen error rate, and which generated sentences the data support.

<p align="center">
  <img src="docs/workflow.png" alt="One request followed through the four steps of FORGE" width="820">
</p>

1. **Read.** Language-model samples and a rule parser propose typed programs, which vote by the records they return. A split vote leads to abstention.
2. **Execute.** Three-valued logic separates certain, unknown and false records. A missing entry is never guessed silently.
3. **Complete.** Unknown records are scored with a sparse provenance graph built from CSD reference codes. Conformal selection adds them at a chosen false-discovery rate.
4. **Check.** Generated sentences are run against the evidence of the record. Contradicted or unsupported ones are revised or removed.

## Main results

Corpus: 12,020 structures of CoRE MOF 2019 (all solvent removed).

| Question | Result |
|---|---|
| Hidden open-metal-site matches recovered at a 10% target (30% of entries hidden) | 34.7% with the provenance graph, 27.0% without; a descriptor-similarity graph did not help |
| Freely worded requests answered exactly | 81.1% (Qwen3-14B with rules), 48.2% for rules alone |
| Sentence checking on new paraphrased sentences | 83.1% correct with the execution veto, 81.5% for the language-model judge alone |
| Clearly faulty sentences in generated rationales | 45% before and 15% after checking |

The last row rests on 180 sentences labelled by a language model (Claude) and reviewed by an expert who saw the labels. It is not an independent human reading; see `reading/PROTOCOL.md`. The other labels come from executed programs, deliberately hidden values, controlled edits and public data.

## Repository

| Path | Content |
|---|---|
| `src/forge3/` | the package: programs, parsing, graphs, selection, claim checking, tables and figures |
| `config/` | run settings; `main.yaml` is the reported run, `smoke.yaml` a wiring test without a GPU |
| `data/` | CoRE MOF 2019 table and the QMOF band gaps for shared reference codes |
| `results/` | result files of the reported run; tables and vector figures in `results/paper/` |
| `confirm/`, `results/confirm/` | confirmation run: protocol fixed in advance, frozen inputs, results |
| `reading/` | sentence-label protocol, sheet, key and labels |
| `tests/` | unit tests |
| `legacy/v2/` | the previous release, unchanged apart from its location |

## Use

Tables and figures from the stored results, without a GPU (Python 3.9 or newer):

```bash
pip install numpy pandas scipy scikit-learn matplotlib pyyaml requests pytest
PYTHONPATH=src python -m pytest -q tests
PYTHONPATH=src python -m forge3.run --config config/main.yaml report
```

Full run on a Linux server with an NVIDIA GPU (Python 3.10 or newer):

```bash
bash setup_server.sh
GPU=0 nohup bash run_all.sh > run.log 2>&1 &
```

Finished stages are skipped, and the stored results count as finished. For a run from scratch, copy `config/main.yaml`, change `results:` to a new folder, and pass the copy with `CFG=config/<name>.yaml`. For one 24 GB GPU, use `CFG=config/gpu24.yaml`. For SLURM, use `sbatch run_all.sbatch`.

Cached model answers and server logs are not included because of their size.

## Scope

FORGE prioritizes candidates for follow-up. It does not validate adsorption, stability, synthesis or any other material property.

## Data sources

- CoRE MOF 2019: Chung et al., *J. Chem. Eng. Data* 2019, [10.1021/acs.jced.9b00835](https://doi.org/10.1021/acs.jced.9b00835); computation-ready flags from Zenodo, [10.5281/zenodo.14184621](https://doi.org/10.5281/zenodo.14184621), downloaded by `setup_server.sh`
- QMOF band gaps: Rosen et al., *Matter* 2021, [10.1016/j.matt.2021.02.015](https://doi.org/10.1016/j.matt.2021.02.015)

Please cite these sources when you use the data.

## License

The code is released under the MIT License (see `LICENSE`). The CoRE MOF and QMOF data keep the terms of their original sources.
