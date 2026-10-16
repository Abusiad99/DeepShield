# Final Reflection — DeepShield: AI + Cloud Computing Integration

## Project Summary

DeepShield started as a working AI system: an LSTM model trained on the
CIC-IDS-2017 dataset, served through a Flask API, with local SQLite
history and a Streamlit dashboard already in place. Our integration
task was to add a second core technology — Cloud Computing — without
disturbing anything that already worked. We chose Google Cloud
Firestore, and the goal became: every prediction the model makes should
also live in a real managed cloud database, with production-grade
concerns (retries, graceful degradation, secure credentials, clean
architecture) — not a toy integration that only works when everything
is perfect.

## What Integration Actually Required

The hardest part of this project was not writing a Firestore client —
that part is a few dozen lines. The hard part was making the
*integration boundary* trustworthy: making sure that adding a cloud
dependency to a system that previously had none could never make the
existing system worse. Three design decisions came directly out of
that concern:

**1. The cloud write had to be asynchronous.** Our first instinct was
to call `cloud_service.save_prediction()` right next to the existing
`db.save_prediction()` call, synchronously. On reflection, that's
exactly the kind of hidden coupling that turns a reliable local system
into one that's only as reliable as its slowest external dependency.
If Firestore is briefly slow, every `/predict` call becomes slow. We
moved the Firestore upload onto a background thread, deliberately
*after* the HTTP response path — so the client's experience is
completely decoupled from the cloud backend's health. This is a small
code change but it reflects a real distributed-systems lesson: **local
correctness and cloud correctness are separate concerns, and coupling
them by accident is the default failure mode**, not an edge case.

**2. "Graceful fallback" needed to be a first-class behavior, not an
afterthought try/except.** It would have been easy to wrap the
Firestore call in a `try/except: pass` and call it done. Instead, we
built a real interface (`ICloudPredictionService`) with two
implementations — a real Firestore-backed one and a `NullObject` one —
selected by a factory at startup. Every route in the new
`/api/cloud/*` blueprint calls the same interface regardless of which
implementation is active, and falls back to reading the same data from
local SQLite when the cloud backend reports itself unavailable. The
lesson here was architectural: **Dependency Inversion isn't academic
overhead — it's what made "cloud disabled" and "cloud degraded" testable
and safe by construction**, instead of a special case sprinkled through
the codebase.

**3. Retrying blindly is worse than not retrying.** Our first retry
implementation retried every exception, including ones that will never
succeed (a missing credentials file, for example). We narrowed the
retry decorator to accept a specific exception tuple and made it
configurable per call site, and made sure `save_prediction()` always
returns a boolean rather than letting a retry-exhausted exception
propagate into the Flask request handler. Verifying this required
actually simulating failures (a fake Firestore client that raises on
command) rather than trusting the code by inspection — and doing that
surfaced a genuine bug-shaped question early: does a transient failure
that resolves on retry actually persist the data, or does the retry
wrapper swallow the eventual success? We confirmed it persists
correctly, but only because we tested for it explicitly.

## Environment Constraints Were Also an Integration Challenge

A less glamorous but very real challenge: the machine we developed and
verified on has no network access, so it's impossible to
`pip install tensorflow` or `pip install firebase-admin` — the two
biggest dependencies for the "AI" and "Cloud" halves of this project,
respectively. Rather than skip verification of the code that depends on
them, we built small, clearly-labeled test-only stand-ins that
implement just enough of each SDK's real surface (`firestore.client()`,
`collection().document().set()`, transactions, `keras.models.load_model`)
to run the actual project code against. This turned out to be a useful
practice in its own right: it forced us to be precise about exactly
which calls our code makes into each external library, which is good
hygiene for any cloud integration, since that's also exactly the
surface you'd need to know to write a real outage runbook.

## What We'd Do Differently

If we were extending this further, we'd add a second cloud backend
(e.g., a lightweight object-storage option) behind the same interface
to prove the abstraction generalizes past "just Firestore," and we'd
add structured logging fields (request id, prediction id) so a
Firestore document and its corresponding SQLite row and log line could
be correlated automatically instead of only by filename/timestamp.

## Lessons Learned

- Async, decoupled writes are the right default whenever a fast local
  system gains a slower external dependency.
- An interface plus a Null Object implementation is a small amount of
  extra code that buys a large amount of testability and safety.
- Retry logic needs boundaries (which exceptions, how many attempts,
  what happens after exhaustion) decided deliberately, not left as a
  generic "wrap it and hope" try/except.
- Verifying resilience code requires actually inducing failure, not
  just reading the happy path and assuming the except-block is
  correct.
- Integration quality is measured by what happens when the new piece
  fails, not by what happens when it works.
