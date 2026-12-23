# FORGE confirmation run

Tests the claim checker that was found after the first run on new sentences and new complete rationales. The questions and decisions are fixed in `PROTOCOL.md`.

1. Copy the zip next to the `FORGE_v3` folder of the first run and unpack it there. The script then finds the existing environment and the models already downloaded.

```bash
unzip FORGE_confirm.zip
```

2. Start it in the background.

```bash
cd FORGE_confirm && nohup bash run_confirm.sh > run.log 2>&1 &
```

3. Follow the progress.

```bash
tail -f FORGE_confirm/run.log
```

4. When the log ends with `DONE`, send back `FORGE_confirm_results_<date>.tar.gz`.

- **If the run stops:** start the same command again. Finished stages are skipped.
- **If the environment is not found:** `FORGE_ENV=/path/to/FORGE_v3/.venv bash run_confirm.sh`
- **If the port is in use:** `PORT=8140 bash run_confirm.sh`
- **If GPU memory is short:** `MEM=0.7 bash run_confirm.sh`

Please do not edit the files in `inputs/`. The run stops if they differ from the frozen version.
