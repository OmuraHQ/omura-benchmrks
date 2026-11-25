# Milestone 3 — Ecosystem Pilot

## Search partner: miso.fm

Omura is working with **miso.fm** as an ecosystem search partner, integrating
the Omura multimodal search stack ahead of their mainnet launch.

## Live / pilot usage

- **walldrop cohort** — 8 owner-scoped stores using Omura search in a live
  pilot (`data/owner_stores/` on the production host; owner-scoped queries
  served through the public API).
- **Sui NFT indexer** — BellySeal / quilt-expansion pipelines run against
  Sui mainnet (`scripts/` + `omura/services/` in OmuraHQ/omura-backend).

## Walrus storage + daily updates

- `scripts/daily_index_publish.sh` (cron) publishes the embedding index to
  Walrus daily.
- First published embedding shard: blob
  `rW-GHlMwnC8jBBpcVK0MJrnJT5xxJiByOjqdsGu2YOI`
  (Sui object `0xeb2d84e…`, expiry epoch 97).
- ALIENFRENS NFT quilt: `a7-xz-0W2mH…` (Sui object `0xb76a…31d2c`,
  ~315 MiB, 250 image/metadata pairs).
- Current published volume ~350 MB, growing as the catalog re-embeds.
