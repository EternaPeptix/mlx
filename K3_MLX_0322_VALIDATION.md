# K3 MLX 0.32.2 validation checkpoint

Date: 2026-08-25

Status: experimental; not promoted to production.

This branch rebases the K3/A6V3 native changes onto MLX 0.32.2 and repairs two
multi-wire JACCL ring all-gather bugs found during the upgrade:

- the two ring directions now partition the payload without overlap or gaps;
- ring transfers use the full all-gather window extent when applying offsets.

The focused partition tests cover payload sizes 1 through 16401 bytes and one
through four wires. A two-rank, three-rail installed-runtime probe passed on
both ranks with identical all-gather output and the expected all-sum result.

The full Kimi K3 production-geometry canary did not pass the promotion bar. Its
first completed request measured 21.899 effective tok/s, changed the reference
completion/schedule, and had zero speculative fallback or error rounds. A
second stationary request remained in decode for 111.132 seconds and was
interrupted. Production was restored to the prior pinned runtime, whose
post-rollback readiness request measured 25.515 effective tok/s with the exact
reference completion and schedule.

Built code identity: `5d3e3afc948eb40e938bb04c4ee46de17b22e64d`

Artifact hashes:

- wheel: `33e62f46631d881520aec5a6b711b4b5fbdcba71f448fdc936a3da4588e3db21`
- native bundle: `d91a038e52b69479b4235c6869cfd67e084b7309188a92b1d6479424211cfb45`
- `libjaccl.dylib`: `8e5dea6118701bc9a8057e416fa5c2b1d824a4d461057c495219e53b31b70080`

No model weights, host inventory, credentials, or live endpoint data are part
of this checkpoint.
