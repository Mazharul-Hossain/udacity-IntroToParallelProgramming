# Blur results and migration audit

[summary.json](summary.json) contains Mac/HPC rates and settings, successful
consumer-test outcomes, and the before/after consolidation comparison.
The [problem README](../README.md) explains scope and reproduction.

[benchmark-evidence.tar.gz](benchmark-evidence.tar.gz) contains **133 selected
files**, with a per-file `MANIFEST.sha256`. Its checksum is in `summary.json`.
Extract from the comparison directory:

```bash
EVIDENCE_DIR="$(mktemp -d)"
tar -xzf results/benchmark-evidence.tar.gz -C "$EVIDENCE_DIR"
(cd "$EVIDENCE_DIR" && shasum -a 256 -c MANIFEST.sha256)
```

Records:

- `mac-batch-20261127T214809Z`: six tests and 45 benchmark processes matched
  exactly; batches 1/4/16, three rounds, three warm-ups, ten measured samples.
- `mac-final-validation`: affected Metal checks and PNG-writing smoke test.
- `blur-20261127T215021Z`: build 55786369 and GPU 55786370 completed 0:0;
  four CTest checks and 27 throughput processes passed. Includes original
  frozen source, source/executable/dependency hashes, metadata, raw samples and
  Slurm accounting. The initial pending status is preserved separately.
- `migration-audit-20261127T220338Z`: `comparison.json` verifies CPU/CUDA/filter/fixture
  reuse and maps the original image test to the shared driver. The original
  folder (including old drivers/build files) is preserved in `original-folder.tar.gz`.
  Post-move Mac CTest passed 6/6; a fresh CPU-only build passed 2/2 with the old
  folder absent. `moved-source.sha256` identifies the consolidated sources.

One active Blur implementation now lives under `comparisons/Problem Set 2 - Blur`.
The old descriptive folder is removed; archived histories do not participate in
current builds. The original numbered exercise variant is unchanged. Historical
HPC records here use pre-move paths and preserve the November 27 results. Later
L40S job 55814980 also tested the relocated/current native CUDA code; the current
compiled-ops update still needs NVIDIA application validation. See the problem
README for current validation status rather than interpreting this archive as a
test of subsequent changes.

Extracted records remain local and ignored by Git. Machine serial identifiers
are excluded from selected hardware metadata. No framework code was changed,
no confirmed mlx-fortran defect was reproduced in these historical application runs.
