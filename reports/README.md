# Research reports

Start with [Data and provenance](data.md), then [Statistical and market
baselines](baselines.md), then [Text experiments and lessons](text_experiments.md).
Together they explain what the project can measure, the benchmark text must beat,
and what the completed pilots actually established.

The statistical report covers boosting, the market and TabPFN. Its saved scores
are in [boosting metrics](gradient_boosting/metrics.json), [cutoff market metrics](polymarket/metrics.json),
[horizon metrics](polymarket/horizon_metrics.json) and the [TabPFN summary](tabpfn/metrics.json).
The [notes comparison](tabpfn/notes/run.json) accompanies the text report.

The release installs specific records under `polymarket/` and `tabpfn/` and
preserves the original boosting metrics in the dataset manifest. Keep those paths
stable. Archived pilot metrics and new orthogonality results belong in
[`results/`](../results/). See the [data guide](../docs/data_reconstruction.md)
for the shared tables and [handoff](../HANDOFF.md) for current work.

Maintain one report per research question. Explain the finding, method, evidence
and limitations; name the cohort behind every comparison. Update existing prose
and remove what it supersedes. Keep other machine output out of this folder, and retain
supporting files only when code needs them or they preserve essential unique
results. Historical details can be recovered from the Git revisions cited in the
reports. Collectors and evaluators never write these narratives.
