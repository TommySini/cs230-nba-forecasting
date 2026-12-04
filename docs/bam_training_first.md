# Scouting writer training

The final forecasting run consumes saved scouting vectors from the frozen writer. Its adapter, teacher corpus and input archive are identified in the [handoff](../HANDOFF.md).

For writer development, start on TRAIN with paired team notes. Verify the matchup, page-aligned extraction and pregame cutoff before drafting the home, away and matchup sections. The teacher can use a postmortem to identify salient evidence. Only pregame messages go into the student’s inference prompt. Inspect the targets before scaling from the small training diagnostic. Exclude forecasting evaluation outcomes from target generation.

For an authorized new AWS run, check credits, rates and quota, reserve the bounded cost in the existing ledger, preserve worker receipts and verify termination. [AWS setup](aws_toolkit_setup.md) · [Worker architecture](bam_aws_architecture.md)

Revision `5ffaf49` contains the original pilot protocol and exploratory architectures. The [paper methods](../reports/text_experiments.md) describe the final experiment.
