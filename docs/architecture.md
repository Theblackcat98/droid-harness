# Architecture: constraints and traps

Part of the [droid-harness documentation](../README.md).

The runtime itself is code, not prose: `core/runtime/orchestrator.py` (the reflex loop),
`domains/clash_royale/` (perception, tracker, policy), `flywheel/` (experiments, triage,
ledger). This file keeps only the decisions and gotchas that are **not** visible in the
code — each of them cost debugging time or bounds a choice.

## Decisions that shape everything else

1. **No LLM in the reflex loop.** Capture → perceive → decide → touch is deterministic code
   plus small models (target ≤ 60 ms p50 end to end; measured well under after decode).
   LLMs live in offline coaching and an optional advisor only.
2. **One persistent scrcpy session per phone is the device bus** — no `screencap`, no
   `adb shell input` in the hot path.
3. **Win rate is the gate, not the guide:** cheap filters first (replay diff, shadow,
   engagement value), then a paired SPRT with outcome-blind inclusion
   ([docs/evaluation.md](evaluation.md)).
4. **Only strategy problems reach the coach** ([`flywheel/triage.py`](../src/droid_harness/flywheel/triage.py));
   perception, execution and latency problems route to their own queues.
5. **Non-goals:** reading game memory, sniffing traffic, modifying the APK, emulators,
   champion-heavy decks, 2v2.

## Streaming and latency traps

- Drop decoded frames, never packets — H.264 frames reference earlier ones.
- No bitstream parser: feed whole scrcpy packets with the config prepended.
- Single-threaded, low-delay decoder; frame threading adds frames of delay.
- `TCP_NODELAY` on the control socket.
- Timed actions (`execute_at_ms`): deciding fast and placing at the right moment are
  separate problems.
- Resolution is a sweep judged by small-unit recall and latency, not a guess (a 720 px
  long edge is only ~324 px wide on a portrait phone).
- An unknown spawn is costed at a flat estimate on purpose; guessing its cost from unit
  count and box size was considered and rejected.

## License boundary

Ultralytics YOLO is AGPL-3.0 (or a paid license). Fine for a private project; switch to an
Apache-2.0 detector such as RF-DETR before publishing or hosting (#27).
