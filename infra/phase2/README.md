# Phase 2 bounded L4 worker scripts

Used for Phase 2 Stages B–E on 29 November 2026 (see `docs/phase2-results.md`). Copy into an untracked working
directory alongside a fresh `worker-key`/`worker-key.pub` pair, `code.tar.gz` (`git archive HEAD`), `source-revision`,
`pt-corpus.tar.gz` (the ingested PeerTube corpus) and `matrix-reference.json` (Stage A matrix), then:

```bash
export REELGPT_AWS_ACCOUNT=<expected account id>   # guards against running in the wrong account
REELGPT_AZ=us-east-1d bash ./launch.sh   # key pair, SG (your /32), launch template, EC2 Fleet with ValidUntil,
                                         # 225 min guest shutdown timer; worker setup; detached 3-lane run
bash ./watch.sh                          # lane exits, failures, 10-minute result syncs
bash ./sync.sh --full                    # final sync + SHA-256/size manifest of all adapter/optimizer files
bash ./cleanup.sh                        # delete fleet, wait for termination, remove LT/key/SG, verify zero inventory
```

`on-worker-setup.sh` rebuilds the pinned image, caches pinned Qwen checkpoints, rebuilds the matrix and refuses to
continue unless it is byte-identical to `matrix-reference.json`. `run-lanes.sh` runs disjoint run-id lists in three
containers sharing one GPU, starting plasticity probes only after their parent snapshots exist.
