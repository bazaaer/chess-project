# Capri experiment evidence

[vm-results.json](vm-results.json) preserves the team's historical VM
measurements for CAPRI-FINAL-002. The consolidation tests are recorded in
[DEVELOPMENT_STATUS.md](../DEVELOPMENT_STATUS.md). The selected checkpoint
SHA-256 and second-generation retained count are pending VM artifacts.
The historical total of 62,329 counts collection and annotation.

## Collect compact evidence on the VM

In the final worktree, pass the available paths to the collector. Set the
variables to the original files on the VM. The command accepts repeated
arguments of each type, and you can omit unavailable inputs.

```bash
python -m scripts.collect_vm_evidence \
  --checkpoint "$HOME/ai-project/data/experiments/supervised-v4-C.pt" \
  --training-config "$V4C_TRAINING_TOML" \
  --training-summary "$V4C_TRAINING_SUMMARY_JSON" \
  --manifest "$SECOND_FEEDBACK_MANIFEST_JSON" \
  --tournament-summary "$V4_TOURNAMENT_REPORT_JSON" \
  --benchmark-config "$STOCKFISH_BENCHMARK_TOML"
```

For a trainer log, use the JSON summary object with `best_epoch`,
`best_validation` and `training_seconds`. For a multi-job report, export the
chosen job's object from its `training` section. The dataset manifest
summary preserves row counts, source fingerprint and overlay counts where
available. Use `overlay.teacher_train_rows` only when the manifest is for
the relevant generation or mixture. A mixture's teacher count may describe
a subset of the annotated pool.

The collector writes `evidence/local/vm-artifacts.json`. It keeps
configuration values and summary metrics, and omits raw games, shard
paths and optimizer state. Compare the collected checkpoint hash with the
packager's reported SHA-256. The packager includes this compact summary
when present. Keep the original artifacts on the VM.
