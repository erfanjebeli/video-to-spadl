# Colab performance observations · Argentina–France first half

Run `4003cb2007cdc4f7` uses a Tesla T4 with approximately 15 GB of GPU memory, 12.7 GB of system RAM and two CPU cores. The event spotting stage processes 45-second core intervals with six seconds of overlap at each interior boundary.

## Live GPU and batch measurements

During a 45-second sample of the original sequential pipeline, the GPU was active in 14 of 45 one-second samples, averaged 12.1% utilization, reached 90% peak utilization and used up to 2,671 MiB of GPU memory. The gaps occur while ffmpeg fetches and normalizes the next video interval and the model worker starts.

The original batch-one inference for chunk 47 completed 25 batches in 19 seconds. Two exploratory trials used the same cached video while the primary report and CPU prefetch were running. The GPU-memory readings include any concurrent primary-worker allocations.

| T-DEED batch size | Observed peak GPU memory | Result |
| --- | ---: | --- |
| 1 | 2,671 MiB (45-second live sample) | Original report continued successfully |
| 2 | 8,165 MiB | 13 batches in 60 seconds, stopped at 77 seconds by the trial timeout |
| 4 | 13,389 MiB | Stopped at 27 seconds by the memory guard |

Concurrent trials are a resource-pressure check and do not establish standalone model throughput. The active benchmark retains batch size one for consistent inference settings and checkpoint restoration.

## Concurrent video preparation

A low-priority CPU prefetch worker was attached to the live run without restarting the report. It completed clips 51, 52 and 55, with observed preparation times of 71.6, 70.6 and 74.0 seconds. The main report processed chunks 51 and 52 from prepared clips, without logging a separate video read. The live worker uses atomic publication of validated clips to prevent overwriting a clip the report is preparing itself.

The revised notebook integrates a bounded producer queue that waits for an already-started clip preparation when its turn arrives, avoiding duplicate decoding. It uses the existing normalization and analysis settings so prior checkpoints can be resumed. The user can disable ahead-of-time preparation with `PREFETCH_CHUNKS = 0`.
