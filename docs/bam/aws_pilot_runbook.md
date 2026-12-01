# AWS scouting and teacher pilot

The teacher workflow produces a postmortem and three proposed scouting rewrites for manual inspection. The GPU
runs the home writer on the home packet, the away writer on the away packet, and
the matchup writer on both. It writes each section once and saves the model's
original text, page inputs, prompts, raw responses and token counts. A model
that reaches its output limit retains its draft and finish reason.

## Six-game scouting and teacher pilot

The selected games are in `runs/aws_teacher_pilot/games.json`. The source PDFs
are grouped by game in `sources/`. Both teams have a full PDF for every game.
Use the repository’s Python environment and AWS CLI on the submitting machine.

The November 25 run used a persistent EC2 Fleet request for one GPU in Oregon.
Its CloudFormation stack is `cs230-six-game-scout-queue`. EC2 retries the
eligible GPU and subnet combinations until it supplies a worker or reaches the
expiry recorded in `queue/fleet.json`. A fulfilled request launches once. The
worker uploads reports and traces as it goes and arms a 90-minute shutdown at boot.

The Standard Step Functions execution in `queue/teacher.json` polls for the six
specific reports and six traces, then checks the two applied regional Sonnet
quotas. It can wait up to seven days for Bedrock. Once both conditions hold,
it starts one scoped CPU controller with an idempotent EC2 request. It checks
the controller's completion receipt before declaring success. Both waits run
on AWS while the submitting computer is offline.

The controller input comes from `bam_pilot.py teacher-pack --after-scouting`.
The archive contains the six games' frozen pregame sources, numeric features,
booster provenance, and the separate postgame records. Only the controller
reads this archive. It binds the completed scouting outputs to the pregame
rows and saves them. The original November 25–26 run requested a combined JSON target and concept labels. The current teacher requests one prose postmortem and a separate prose rewrite of each scout’s section.
The teacher reuses recorded responses and keeps each throttled attempt when it
retries. The model budget is $40 across all six games.

Inspect the recorded run from the submitting worktree with the Codex AWS profile.

```bash
export AWS_PROFILE=cs230 AWS_REGION=us-west-2
RUN=aws_teacher_pilot
DIR="runs/$RUN/research/rounds/000-researcher"
P="s3://cs230-nba-543587017290-us-west-2/train/pilot-20261108"
FLEET=$(jq -r .fleet_id "runs/$RUN/queue/fleet.json")
EXECUTION=$(jq -r .execution "runs/$RUN/queue/teacher.json")
aws ec2 describe-fleets --fleet-ids "$FLEET" --query 'Fleets[0].[FleetState,ActivityStatus,FulfilledCapacity,ValidUntil]'
aws stepfunctions describe-execution --execution-arn "$EXECUTION" --query '[status,startDate,stopDate,error,cause]'
```

Fetch the saved work and refresh the reading index as outputs arrive.

```bash
aws s3 sync "$P/research/$RUN/rounds/000-researcher/output/" "$DIR/output/"
aws s3 sync "$P/targets/$RUN/teacher/" "runs/$RUN/teacher/"
aws s3 sync "$P/targets/$RUN/rows/" "runs/$RUN/rows/"
.venv/bin/python scripts/bam_pilot.py inspect --run "runs/$RUN"
```

Each game’s `research-report.md` sits beside its `trace.json`. The GPU log is
at `research/<run>/logs/research.log`, the controller log at
`metrics/<run>/logs/teacher.log`, and the final six-game receipt at
`targets/<run>/after-scouting/complete.json`.

Open `runs/$RUN/review.html` in a browser. Choose a game to read its three scouting sections,
open either PDF, or follow a packet citation to the cited page. Expand a teacher draft to
read its original text and see whether it reached its token limit.
Original prompts and model responses live in `teacher/requests/` and
`teacher/responses/`, keyed by request ID and tagged with game ID and stage.
A completed game has its original sections and proposed rewrites side by side. The receipt in
`teacher/reviews/` identifies every response part. Each part that reaches the provider token limit
continues until a natural stop, within the configured spending budget.

To regenerate targets for just Detroit at Milwaukee from its saved scouting traces:

```bash
AWS_PROFILE=cs230 .venv/bin/python scripts/bam_pilot.py teacher --run runs/aws_teacher_pilot --game-id espn:401468268 --retry-throttled
.venv/bin/python scripts/bam_pilot.py inspect --run runs/aws_teacher_pilot
```

Tommaso decides whether to expand. The separate 16–32-game learning run
uses the [training preflight and admission procedure](../bam_training_first.md).

Every EC2 job arms a shutdown timer before setup and terminates on shutdown.
See `config/bam_aws.json` for the duration of each job.
