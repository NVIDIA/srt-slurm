# Runtime Events

The in-job coordinator (`do_sweep`) writes a record at the start and end of each major stage of a job, so you can see which stages ran, when, for how long, and where a job failed without reading the logs.

## Three sources

| Question | Source |
| --- | --- |
| Did the job succeed, fail, time out or get cancelled? | Slurm accounting (`sacct`) |
| Why did it fail? | [Failure records](failure-records.md), `logs/failures.jsonl` |
| Which stages ran, and for how long? | Runtime events, `logs/events.jsonl` |

Events add context only. A failed stage carries a copy of `code` and `error` from the job's primary failure record, never a different classification. Do not base failure analysis on events.

## Where the events go

| Destination | Default | Content |
| --- | --- | --- |
| `<job_output_dir>/logs/events.jsonl` | on | One JSON object per line, written as events happen. |
| Sweep log, `SRT_EVENT ` prefix | off | The same JSON record on a line of its own, for log scrapers. |

Writing never raises: if the file cannot be written or rotated, a warning is logged and the job continues.

```yaml
reporting:
  events:
    file: true     # write logs/events.jsonl (default true)
    stdout: false  # also print SRT_EVENT lines to the sweep log (default false)
```

A `reporting` block in `srtslurm.yaml` is applied only when the recipe has no `reporting` key at all. A recipe that sets any `reporting` key replaces the cluster block entirely, so repeat `reporting.events` there if you want non-default values. See the [generated schema reference](schema-reference.md) for the fields.

## Record

Values that were not observed are omitted.

| Field | On | Meaning |
| --- | --- | --- |
| `schema_version` | all | `1`, independent of the failure-record version. |
| `kind` | all | `stage`. |
| `slurm_job_id`, `restart_count` | all | Job attempt identity, same values as in failure records. |
| `sequence` | all | 1, 2, ... per attempt; increments even when a write fails. |
| `started_at` | all | UTC start of this attempt's event log. |
| `updated_at` | all | UTC time of this observation; may move backward on a clock correction. |
| `elapsed_ms` | all | Integer milliseconds on a monotonic clock since `started_at`. |
| `stage` | all | One of the stages below. |
| `phase` | all | `started` or `finished`. |
| `stage_start_sequence` | finished | `sequence` of the matching `started` record. |
| `outcome` | finished | `success`, `failed` or `unknown`. |
| `code`, `error` | failed finish | Copied from the attempt's primary failure record (the first line of `failures.jsonl`) when one exists at that moment. |
| `exit_code`, `completed_at` | cleanup finish | The coordinator's exit code and the UTC time the cleanup stage finished. Neither is the job result nor the Slurm release time. |

`outcome` is `success` when the stage's work returned normally and reported success, and `failed` when it raised, reported failure, or was ended by a shutdown signal. `unknown` is reserved for an outcome that was not observed; nothing emits it today, but readers must accept it.

The primary failure is copied because a stage often fails because of an earlier process failure. When a worker dies during the benchmark, `failures.jsonl` holds `worker_failed` and skips `benchmark_failed`, while the `benchmark` stage still finishes `failed` with the code `worker_failed`.

## Stages

A stage is emitted only when its work runs, except `workers` and `frontend`, which are also emitted in services-only jobs. Stages run one after another today.

| Stage | Covers |
| --- | --- |
| `preflight` | Host setup and clock sync. Only when either has work. |
| `head_infrastructure` | Starting etcd and NATS and waiting for etcd. Only with a discovery plane. |
| `services` | Starting `services[]` before the workers, and again after the frontend. Each occurrence is emitted only when that phase has services. |
| `model` | Hugging Face cache warm-up and model staging. Only when either runs. The warm-up is best-effort: when it fails, a warning is logged, the workers download the model themselves, and the stage still finishes `success`. |
| `workers` | Launching the workers. Launch only, except TRT-LLM `sequential_node_start`, which waits for each batch on a shared node. |
| `frontend` | Starting the frontend or router. |
| `readiness` | Waiting for the service to answer. `success` means it became ready. |
| `benchmark` | The benchmark run; `success` means exit 0. A `terminal` service that is the job's run also emits `benchmark`, including under serve-only. Plain serve-only and plain `manual` runs emit no `benchmark` stage. |
| `eval` | A post-benchmark eval (`RUN_EVAL`) or an eval-only run (`EVAL_ONLY`). In eval-only runs `readiness` finishes before `eval` starts, and a readiness failure emits no `eval`. A failed post-benchmark eval is `failed` with no `code` while the job still succeeds. |
| `cleanup` | Teardown only: process cleanup, host teardown, postprocess and uploads. It starts after telemetry finalization. Its outcome is about teardown, never the job result; its finish carries `exit_code` and `completed_at`. |

A stage's failure record is written before that stage's `finished` record, so a failed stage's finish can copy the primary failure when one exists.

Not stages: telemetry start, tachometer start, connection info, and telemetry finalization. They emit no event, and a failure in them is in `failures.jsonl` and in the `cleanup` record's `exit_code`. Stage durations need not add up to the job time.

### Where the model load lands

Frontends differ in which stage waits for the model to load, by `frontend.type`.

| `frontend.type` | `workers` | `frontend` | `readiness` |
| --- | --- | --- | --- |
| `dynamo`, `dynamo-direct`, `vllm`, `sglang`, `infera` | seconds | seconds | model load |
| `sglang-router`, `sgl-router`, `smg`, `atomesh`, `tilert-router`, `llm-d` | seconds | model load (the frontend waits for every worker's `/health`) | seconds |
| `trtllm_serve` | seconds | model load when disaggregated (waits for every worker's `/health`); seconds when aggregate | seconds when disaggregated; model load when aggregate |
| `vllm-router` | seconds | seconds, or model load when it reads prefill bootstrap answers (Mooncake) | model load, or seconds when `frontend` waited |

The figure comparable across frontends is the time to serve: from the `workers` start to the `readiness` finish.

## Reading events

- Pair a finish with its start by `stage_start_sequence` within one file; the duration is the difference of the two `elapsed_ms` values. Do not assume stages are sequential or non-overlapping.
- Skip records with a `kind` you do not know. Keep records with a `stage` you do not know: the set of stages may grow.
- A start without a finish is incomplete evidence, for example after a hard kill.
- A failed job may have no failed stage: the failure happened outside the stages above, so read `failures.jsonl`.
- A failed stage may have no `code`: either the job result did not change (a failed post-benchmark eval) or the failure was unclassified, in which case `failures.jsonl` holds `unknown`.

Example, where the benchmark exits with code 7:

```jsonl
{"schema_version":1,"kind":"stage","slurm_job_id":"42","restart_count":0,"sequence":5,"started_at":"2026-11-26T10:00:00Z","updated_at":"2026-11-26T10:02:00Z","elapsed_ms":120000,"stage":"readiness","phase":"started"}
{"schema_version":1,"kind":"stage","slurm_job_id":"42","restart_count":0,"sequence":6,"started_at":"2026-11-26T10:00:00Z","updated_at":"2026-11-26T10:02:30Z","elapsed_ms":150000,"stage":"readiness","phase":"finished","stage_start_sequence":5,"outcome":"success"}
{"schema_version":1,"kind":"stage","slurm_job_id":"42","restart_count":0,"sequence":7,"started_at":"2026-11-26T10:00:00Z","updated_at":"2026-11-26T10:02:30Z","elapsed_ms":150000,"stage":"benchmark","phase":"started"}
{"schema_version":1,"kind":"stage","slurm_job_id":"42","restart_count":0,"sequence":8,"started_at":"2026-11-26T10:00:00Z","updated_at":"2026-11-26T10:05:00Z","elapsed_ms":300000,"stage":"benchmark","phase":"finished","stage_start_sequence":7,"outcome":"failed","code":"benchmark_failed","error":"Benchmark failed with exit code 7"}
{"schema_version":1,"kind":"stage","slurm_job_id":"42","restart_count":0,"sequence":9,"started_at":"2026-11-26T10:00:00Z","updated_at":"2026-11-26T10:05:01Z","elapsed_ms":301000,"stage":"cleanup","phase":"started"}
{"schema_version":1,"kind":"stage","slurm_job_id":"42","restart_count":0,"sequence":10,"started_at":"2026-11-26T10:00:00Z","updated_at":"2026-11-26T10:05:02Z","elapsed_ms":302000,"stage":"cleanup","phase":"finished","stage_start_sequence":9,"outcome":"success","exit_code":7,"completed_at":"2026-11-26T10:05:02Z"}
```

The same attempt's `failures.jsonl` holds the full `benchmark_failed` record, including `cause.producer` and `cause.return_code`.

## Requeued jobs

A requeued job starts with an existing `events.jsonl`. The coordinator first renames it to the next free `events.<N>.jsonl`, oldest = 1, so each attempt has its own file and `restart_count` in the records tells them apart.

## Known gaps

- A coordinator that is killed without a chance to run cleanup (SIGKILL, node loss, out-of-memory kill) leaves a start without a finish and no `cleanup` record.
- A shutdown signal during telemetry finalization, which runs before the cleanup stage, leaves no `cleanup` record.
- Nothing is recorded before the recipe loads inside the job.
- Under `launcher: docker`, or when the coordinator is re-run by hand in one allocation, rotated files can share a `restart_count`.
