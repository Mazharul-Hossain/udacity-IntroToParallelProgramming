# Benchmark records

[summary.json](summary.json) contains the current Mac/HPC batch comparison,
machine/settings metadata, single-image compilation/cache experiment, and run
index. See the [problem README](../README.md) for commands and measured tables.

[benchmark-evidence.tar.gz](benchmark-evidence.tar.gz) preserves all **301 files
from nine records**, including raw samples, logs, compiler options, source and
executable hashes, source snapshots, correctness results, and the failed HPC
attempt. Its SHA-256 is recorded in `summary.json`. The previous detailed
READMEs are also retained under `history/` inside the archive.

| Record | Purpose |
| --- | --- |
| `rgb2gray-20261127T171357Z` | Initial HPC CPU/CUDA correctness |
| `mlx-m3pro-20261127` | Initial Mac correctness |
| `mac-timing-20261127T190935Z` | Initial synchronized single-image timings |
| `mac-timing-20261127T195631Z` | Compiled MLX and cached/uncached Metal |
| `metal-volatile-20261127T203130Z` | Volatile-removal correctness/performance experiment |
| `mac-batch-20261127T203905Z` | CPU/MLX/Metal batch sweep |
| `rgb2gray-batch-20261127T205826Z` | Failed Python 3.6 runner; five correctness tests passed |
| `rgb2gray-batch-20261127T211456Z` | Successful CPU/CUDA batch sweep, jobs 55786154/55786155 |
| `consumer-audit-20261127T214002Z` | Final consumer acceptance: all RGB colors through all four MLX variants, 13/13 tests |

From the problem directory, extract into a temporary folder and verify every
record file against the archived checksum manifest:

```bash
EVIDENCE_DIR="$(mktemp -d)"
tar -xzf results/benchmark-evidence.tar.gz -C "$EVIDENCE_DIR"
(cd "$EVIDENCE_DIR" && shasum -a 256 -c MANIFEST.sha256)
```

For example, the CUDA samples are then at
`$EVIDENCE_DIR/rgb2gray-batch-20261127T211456Z/metrics/rounds.json`.

Keep new measurements in uniquely named local run directories; those directories
are ignored by Git. Select and summarize results before versioning them. Retain
full evidence in an archive, including failures; do not overwrite completed runs.
Extracted copies from the current records remain available locally for convenience.
No HPC data or source implementation was deleted during consolidation.
