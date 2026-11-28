# Milestone 3 — Feedback Loop Evidence

## Live portal link

- Portal: <https://omura.fun>
- Feedback widget: <https://api.omura.fun/feedback-widget.js> (loaded by the
  portal bundle `https://omura.fun/assets/index-CEHlmS0-.js`)
- API endpoint: `POST https://api.omura.fun/feedback` (also `GET /feedback`
  for a single row and `GET /feedback?limit=100` for admin listing).

The production portal bundle was fetched on 2026-11-28 and contains the
feedback calls verbatim:

```
/feedback-widget.js`,A.defer=!0,A.async=!1,A.setAttribute(
/feedback/${encodeURIComponent(R)}`,{method:
/feedback?limit=100
```

## How it works

- `omura/routes/feedback.py` serves `POST /feedback` (submit rating/verdict on
  a search result, blob id, or general message) and the admin read endpoints.
- Submissions are persisted to `data/feedback.sqlite` (`feedback` table:
  id, created_at, kind, blob_id, query, rating, verdict, tags, message,
  contact, ip_hash, user_agent).
- The widget is embedded in the live portal; ratings (1–5, up/down, tags) are
  stored and visible to the admin UI for relevance tuning.

## Verified 2026-11-28

- `GET https://api.omura.fun/health` → `{"status":"ok","service":"omura-api"}`
- Portal bundle contains `/feedback`, `/feedback-widget.js`, `/feedback?limit=100`.
- `data/feedback.sqlite` holds 13 real captured rows (search verdicts with
  blob IDs, queries such as "piano", "guitar", ratings, tags like "great match").
- A test POST to `/feedback` returned a persisted id and was observed in the
  store, then removed.

## Admin visibility

- `omura/routes/admin_ui.py` exposes the feedback list for reviewers
  (`GET /feedback?limit=100`), so captured signals are observable, not just
  collected.
