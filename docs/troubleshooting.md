# Troubleshooting and operational limits

Part of the [droid-harness documentation](../README.md#contents).

- **Phone sleeps or drops ADB:** enable *Stay awake* while charging; check `adb devices`. A run retries a dropped phone for `--reconnect-deadline` (300 s) before it ends. If `scrcpy-server` is busy after a crash, wait ~3 s for the old socket on `local_port` or kill stray `adb` processes.
- **"the phone … is in use by PID …":** another `droid-harness` process has the phone (often the autopilot service: `systemctl --user stop droid-autopilot`). Only one process per phone at a time.
- **Stuck on a result screen or popup:** `droid-harness recover` (or wait 8–15 s for the live loop to do the same). If the calibrated `ok` keeps missing, re-capture the result screen or recalibrate `buttons:`; recovery finds the real button visually either way.
- **Deck changed in the game:** capture `affordable` and `greyed` templates into a clean directory, update `deck:` in a **new** strategy file, re-run `replay` / `pytest`. Stale templates show up as `hand_unreadable` warnings and dashed slots in the Studio.
- **Disk:** raw video is ~60 MB/min (2–4 GB per 10 matches). Use `--prune-win-video` and `droid-harness retain`; keep `meta.json`, `summary.json`, `decisions.jsonl` (~1.5 MB/match).
- **AMD GPU:** ONNX Runtime removed its ROCm EP upstream. Pass `--detector models/yolo26n-cr.pt` for PyTorch-ROCm; `.onnx` runs on MIGraphX if built, else CPU (~27 ms p50).
- **Unattended runs:** use the systemd user unit in [`tools/systemd/`](../tools/systemd/droid-autopilot.service) (or `tmux`); keep the phone plugged in with sleep disabled; test `turn_display_off: true` and thermals before a long run; bump `--balance-epoch` after a game update. `touch data/autopilot/STOP` ends the autopilot after its current cycle.
- **Studio app:** a red phone dot means `adb -s <serial> shell true` failed: check the cable or adb over Wi-Fi and the serial in Settings (**Find phones**). A job that fails says why in Activity, with its full output. Settings, the guided round and job logs live in `.studio/`; delete it to start fresh. A port already in use moves the app to the next free one (8766, …).
- **Autopilot didn't notify or publish:** both are best-effort and never stop a cycle; the outcome is in the local `reports/<stamp>/report.json` (`notified`, `published` with git's error) and in the service log. Publishing needs a push-capable remote on the bot machine (`git push` must work non-interactively).
- **Studio:** binds to localhost; use an SSH tunnel rather than `--ui-host 0.0.0.0` on untrusted networks. A live page that says "Waiting for the first frame" on a menu is normal: static screens send no frames.
