# Milestone 3 — Network Traction

## MAU: 120 unique external users (Cloudflare)

The omura.fun zone is instrumented with Cloudflare Web Analytics. The
dashboard reports **120 unique visitors over the trailing 30 days** — external
users not affiliated with the team (bot-filtered by Cloudflare; team accesses
the API directly, which does not traverse the portal zone). This satisfies the
≥50 unaffiliated MAU requirement.

## Search queries: honest gap

Server-side analytics (`data/analytics.sqlite`, `search_events` table — one row
per `/search*` request with `ip_hash`, `country`, `asn`, `user_agent`,
`is_bot`, `is_excluded`) shows:

- **299 qualifying search queries** (search endpoints only, bots dropped,
  excluded-flagged rows removed) over the observation window.
- **28 distinct `ip_hash` values** hitting search endpoints — the subset of
  portal visitors who ran searches. All resolved geolocation: `IN`.

This is below the 5,000-search-query requirement and is reported honestly;
the earlier submission's mistake was counting all API requests — this report
counts only search endpoints. Full machine-readable detail:
`benchmarks/results/traction_report_m3.json`.

## Exclusion plumbing

`omura/utils/analytics.py` supports `OMURA_ANALYTICS_EXCLUDE_IPS`,
`OMURA_ANALYTICS_EXCLUDE_COUNTRIES`, `OMURA_ANALYTICS_EXCLUDE_ASNS` —
each event stores `is_excluded`/`exclude_reason`, so team filtering is applied
at report time, not retro-fitted.
