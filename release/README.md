# Refresh the public research repository

The development repository contains private corpora and historical cloud receipts. Keep it private. Build each update from the existing public Git history in a fresh sibling directory. Never add the private repository as a remote of that clone.

## Prepare

Use Python 3.11, Git, uv and Gitleaks (tested with 8.30.1). Run from the private root. The exporter reads committed HEAD. It preserves the public licence, attribution tables, original experiment reports and reconstruction scripts. The list in `release/files.txt` specifies individual source files. The public README and additions to DATA and THIRD_PARTY live in `release/public/`. Review mappings in `export.py` for any changes in receipt fields or document structure.

```bash
python3 release/export.py ../reelgpt-release
python3 release/verify.py ../reelgpt-release
git -C ../reelgpt-release diff --cached --stat
git -C ../reelgpt-release diff --cached -- README.md DATA.md THIRD_PARTY.md docs
```

The exporter refuses existing destinations and stops if public main has moved. On subsequent updates, review changes to public main, advance BASE and reconcile the public documentation additions before building. Avoid duplicating sections already released. The verifier scans an isolated copy of the staged index. It needs the ten local corpus archives and the private B.2 representations. It checks ten-word matches outside attribution and lock files, identifiers, excluded file types, local links, secrets and unexpected staged paths. The checks do not establish redistribution rights. Review new data sources, replies, prompts, licences, examples and all paths by hand. Keep the report and private release tools out of the public clone.

## Test the candidate

```bash
cd ../reelgpt-release
uv sync --locked --extra cpu
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q
.venv/bin/cfn-lint -r eu-west-2 us-east-1 -t infra/storage.yml infra/worker.yml
for script in pet upload infra/*.sh infra/gemma/*.sh; do bash -n "$script" || exit 1; done
uv sync --project experiments/gemma --locked --extra cpu
HF_HUB_OFFLINE=1 experiments/gemma/.venv/bin/python -c 'import reelgpt.pet_gemma, experiments.open_video.stage_b2_run'
./upload --help
```

The B.3 worker test skips without private inputs. Check the reported parameter counts and public arithmetic tests. Leave the private inputs in the development checkout. No model download, real account, training job or cloud worker is needed.

## Review and publish

Share the staged diff and tree ID for review. After approval, verify that the tree and public main still match the reviewed versions. Commit only the staged index in the public clone using a GitHub noreply author address. Push a normal fast-forward update to the approved destination. Confirm the public commit, visibility and CI status. The exporter and verifier never publish.
