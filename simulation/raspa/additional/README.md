# Additional independent M085 native calculations

Three exact executed RASPA3 input sets (50,000 cycles, 298 K) with explicit independent seeds, unmodified native output compressed with gzip, and midpoint/final binary accumulators. The SHA-256 digests in the manifest identify the original input bytes. To repeat a run, copy its `simulation.json`, CIF, force field and two gas definitions into a fresh directory, then run a compatible RASPA3 3.0.29 executable from that directory. The supplied restart files are evidence, not required for a fresh run. The gas-specific summaries and contrast estimates are in `data/m085_sampling/`. The archived native accumulator does not establish per-insertion ESS or largest-weight precision.

The deposited binary records cover the 25,001-cycle prefix and final accumulators. The numerical prefix table also includes earlier snapshots from the original calculation archive; not every such binary snapshot is distributed.
