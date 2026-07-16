# Product Manager Inputs

## What This Is

Face Gallery is a two-layer system for event photographers. Sort faces locally, publish a lightweight bundle to a VPS, let guests find themselves via selfie search, claim their photos, and receive a Google Drive share link after owner approval.

The core loop — sort, publish, search, claim, approve, deliver — is end-to-end functional and live. The architecture (local-first, thumbnails-only on server, Drive as delivery) is sound and privacy-respecting.

These recommendations are prioritized by effort and impact, organized into easy wins, medium-term improvements, and longer-term investments.

## Tier 1 — Easy Wins

### 1. Separate guest and admin into distinct pages

The admin moderation panel sits directly below the guest claim form on the same page. A guest scrolling down sees "Admin — Review claim requests" and a token input. This leaks the operational model and confuses the guest journey. Move admin to `/admin` behind its own HTML page. The guest page should end after claim submission with a clear "you're done, we'll email you" state.

### 2. Add a post-claim confirmation state

After a successful claim, the form resets and the success message is a single line. Replace the form with a confirmation card: "Your request is submitted. You'll get an email at [email] when the host reviews it. Claim #N." This closes the loop for the guest and reduces "did it work?" anxiety.

### 3. Show a selfie preview before search

The guest picks a file but only sees the filename. Show a small preview of their uploaded image. This builds trust ("yes, this is the right photo"), reduces accidental wrong-file submissions, and makes the UI feel more polished with minimal code.

### 4. Add HTTPS

The portal sends selfies and email addresses over plain HTTP. This is the single biggest trust and security gap. The fastest path: pick a domain, point DNS, nginx + Let's Encrypt. Do not ship to real event guests without it.

### 5. Make the "no match" fallback less jarring

When search fails, the UI dumps the entire thumbnail gallery with "No confident match was found." For an event with 50+ people, that's overwhelming. Add a search/filter on the fallback gallery (by label if labels exist), or paginate it with a "Can't find yourself? Scroll through or search by name" prompt.

## Tier 2 — Medium Effort, High Impact

### 6. Add a guest status check page

Guests currently have no way to check their claim status after submission. Add a `/status` route where they can enter their email or claim ID and see pending/approved/rejected. This eliminates "did you get my request?" follow-up messages to the host and makes the system feel complete.

### 7. Multi-event support

The portal currently serves exactly one bundle. If you shoot two events in a month, you redeploy. Add an `/events` index and route events by slug (`/e/family-reunion-2026`). The bundle structure already supports this — each bundle is self-contained. This is the single biggest scalability unlock.

### 8. Streamline the publish-to-deploy pipeline

Going from local sort to live portal is: `face-gallery publish` then `scp` bundle to VPS then restart systemd. This should be one command: `face-gallery deploy --host face-gallery-portal`. Even wrapping the scp + restart in a deploy script is a meaningful improvement. The friction here directly limits how often the portal gets used.

### 9. Add real-time admin notifications

When a claim comes in, the owner learns about it from an email (if SMTP is configured) or by manually loading claims. Add a lightweight polling mechanism or websocket to the admin page so new claims appear live. Even a "3 new claims since you loaded" banner with a refresh button would help.

### 10. Improve the approval email content

The current approval email is plain text with `person_id` references like `person_000`. Guests don't know what `person_000` means. The email should say "Your photos from [Event Name] are ready!" with the share link prominent. Drop the internal ID. Same for rejection — be human, not programmatic.

## Tier 3 — Longer-Term, High-Leverage

### 11. Let guests claim multiple people in one session

A guest might appear in photos with different groups (e.g., ceremony vs. reception). Currently they would need to search, claim person A, then start over. Allow selecting multiple matches and submitting claims for all of them in one flow.

### 12. Add a QR code / short link for event distribution

The host's real workflow is: finish sorting photos, then tell guests "go to this URL." Generate a printable QR code and short link per event that the host can text, email, or put on a card. This is the distribution mechanism the product is missing.

### 13. Replace the admin token with proper auth

The single shared token is fine for now but does not scale. When there are multiple events or delegated moderation, real login is needed. Even a simple email magic-link flow would be a big step up. This also enables an admin dashboard that remembers who you are across sessions.

### 14. Add batch approve/reject

For events with 30+ claims, approving one at a time is tedious. Add select-all, bulk approve, and bulk reject to the admin interface. This becomes critical the moment the product is used at a real event with real volume.

### 15. Consider a mobile-first redesign of the guest flow

Guests at events are on their phones. The current portal works on mobile but is not optimized for it. The selfie upload should use the camera directly (`capture="user"` on the file input), the matches grid should be swipeable cards, and the claim form should be minimal taps. This is the highest-impact UX investment for real-world usage.

## Summary Matrix

| # | Recommendation | Effort | Impact | Category |
|---|---|---|---|---|
| 1 | Separate guest/admin pages | Low | High | Usability |
| 2 | Post-claim confirmation card | Low | Medium | Usability |
| 3 | Selfie preview before search | Low | Medium | Usability |
| 4 | Add HTTPS | Low | Critical | Security |
| 5 | Better no-match fallback UX | Low | Medium | Usability |
| 6 | Guest status check page | Medium | High | Usability |
| 7 | Multi-event support | Medium | High | Adaptability |
| 8 | One-command deploy | Medium | High | Adaptability |
| 9 | Real-time admin notifications | Medium | Medium | Usability |
| 10 | Human-readable emails | Low | Medium | Usability |
| 11 | Multi-person claims | Medium | Medium | Usability |
| 12 | QR code / short link generation | Low | High | Adaptability |
| 13 | Replace token with real auth | High | High | Adaptability |
| 14 | Batch approve/reject | Medium | High | Usability |
| 15 | Mobile-first guest redesign | High | High | Usability |

## Recommended Starting Point

If picking three to do first: **#1** (split guest/admin), **#4** (HTTPS), and **#10** (fix the emails). They are all low-effort and close the gap between working prototype and something you would send a real guest to.
