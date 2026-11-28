# Milestone 3 — Ecosystem Pilot Evidence

## Pilot partner

**Walldrop NFT cohort** — owner-scoped stores under `data/vector_index_walldrop*`
indexed continuously by the walldrop indexer
(`OMURA_WALLDROP_INDEXER_ENABLED=true`, `OMURA_WALLDROP_POLL_SECS=3`,
`OMURA_WALLDROP_MIRROR_GLOBAL=true`). Eight owner-scoped vector stores serve
per-owner search in the live API — this is the running pilot integration.

## On-chain data published

| Artifact | Blob ID / Object | Size | Epoch expiry |
|---|---|---|---|
| ALIENFRENS NFT quilt (250 image+metadata pairs) | `a7-xz-0W2mH7gjsmoo4NrsDfJFE8SGn06mzOOSvXHSE` / `0xb76a6728fe2a0aaa568301100d9389fbcc85f62020951a4b973d0772ede31d2c` | 315 MiB encoded | 97 |
| Daily embedding index snapshot (4856×768 vectors) | `rW-GHlMwnC8jBBpcVK0MJrnJT5xxJiByOjqdsGu2YOI` / `0xeb2d84e801273e45ef49dc9e0ea84d0f01faaee82ace09b44c6f59f3dcdaa284` | 14.2 MiB | 97 |

Patch URLs resolve via the local aggregator
(`/v1/blobs/by-quilt-patch-id/<quilt>/<patch-id>`).

## Daily update cadence

`scripts/daily_index_publish.sh` re-snapshots `data/vector_index/embeddings.npy`
and stores a fresh Walrus blob daily via cron
(`17 3 * * *`), appending blob ids to `data/published_index_log.jsonl`.
`scripts/publish_index.py` performs the same publication over the HTTP
publisher where reachable.

## Honest volume status

Current live embedding volume is **~15 MB published + ~315 MiB NFT quilt** —
**below the 3–4 GB target**. Local stores total ~50 MB of vectors
(4,856–30k vectors per modality index). Reaching 3–4 GB requires scaling the
indexed catalog (~1M+ vectors); the publication pipeline is in place and runs
daily, but we are not claiming the volume requirement is met.
