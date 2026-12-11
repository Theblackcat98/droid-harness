# Set up a new phone

Part of the [droid-harness documentation](../README.md).

1. **Pin `scrcpy-server-v2.4`** into `vendor/` and create `configs/device_profiles/<phone>.yaml` from [`phone-a.example.yaml`](../configs/device_profiles/phone-a.example.yaml) (`serial`, `local_port`, `scrcpy_server_jar`). Each concurrent phone needs its own `local_port`. The client implements the v2.4 wire format (12-byte codec meta, no session packet); v5.0.1 adds a 12-byte session packet after the codec id, so don't point a profile at v5 without updating `scrcpy_bridge.py`.
2. **Stream and latency:**
   ```bash
   droid-harness stream --profile configs/device_profiles/<phone>.yaml --seconds 10 --save-frame data/frame.png
   droid-harness loopback --profile configs/device_profiles/<phone>.yaml --x 30 --y 400
   droid-harness stream --profile configs/device_profiles/<phone>.yaml --duration 1800   # 30-min soak
   ```
   Put the loopback p50 into `exec_latency_ms`. Static screens send no frames; tap or animate while testing.
3. **Card DB** (only when stats change or from scratch):
   ```bash
   git clone --depth 1 https://github.com/RoyaleAPI/cr-api-data ~/src/cr-api-data
   python tools/build_card_db.py ~/src/cr-api-data --out configs/domains/clash_royale/cards.json
   ```
   The source dates from 2023: check costs and deploy times of your deck and common threats, and patch stale entries.
4. **ROIs and tile homography.** Copy [`rois/phone-a.yaml`](../configs/domains/clash_royale/rois/phone-a.yaml) and measure fractions `[x0, y0, x1, y1]` for hand slots, `next_card`, `elixir_bar`, `clock`, tower HP fields, `arena` and buttons (`battle`, `ok`, `dismiss`, `trophy_ok`, …). Then fit pixel → 18×32 tiles (max landmark error < 0.5 tiles):
   ```bash
   droid-harness calibrate-tiles --landmarks <landmarks.yaml> --out configs/domains/clash_royale/tiles/<phone>.yaml
   ```
   Use `droid-harness inspect` or the live Studio with *HUD regions* and *Tile grid* on to check the calibration visually.
5. **Templates** from saved frames:
   ```bash
   droid-harness template --frame <battle.png> --layout <rois.yaml> --slot 0 --card knight --state affordable --out configs/domains/clash_royale/templates/<phone>
   droid-harness template --frame <low_elixir.png> --layout <rois.yaml> --slot 0 --card knight --state greyed --out configs/domains/clash_royale/templates/<phone>
   droid-harness tower-template --frame <battle.png> --layout <rois.yaml> --tower all --state alive --out configs/domains/clash_royale/towers/<phone>
   droid-harness screen --frame <home.png> --name HOME --out configs/domains/clash_royale/screens/<phone>
   ```

## Reference: `phone-a` calibration

| Item | Value |
| --- | --- |
| Phone | OnePlus N10 (BE2028), Android 11, 1080×2400, 90 Hz; serial `<device-serial>` |
| Stream | `464×1024` H.264, ~58 fps while the screen moves; decode p50 3.8 ms, p99 15 ms |
| Profile | `configs/device_profiles/phone-a.yaml` (`exec_latency_ms: 40`: OxygenOS hides synthetic touch dots, so loopback can't measure it) |
| ROIs | `rois/phone-a.yaml`: hand ×4, next, elixir (HSV `[135,80,120]–[175,255,255]`), clock (countdown), tower HP fields, arena, buttons `menu`, `training_camp`, `confirm`, `ok`, `battle`, `close`, `dismiss`, `trophy_ok` |
| Screen classifier | The **top 18 %** of the frame only (clock, opponent name): the bottom half changes with the hand |
| Tiles / arena | Homography max landmark error 0.31 tiles; river y 15.0–16.5, bridges x 3.6 / 14.4 |
| Templates | `templates/<phone>/` hand templates (affordable/greyed) for every deck card; `towers/<phone>/` alive + rubble; `digits/<phone>/` 0–9 |
| Screens | HOME, MENU, TRAINING_CONFIRM, LOADING, MATCHMAKING, TROPHY_ROAD (incl. the Bone Pit arena-lock modal near 275–299 trophies, dismissed by `trophy_ok`), IN_BATTLE, RESULT_WIN, RESULT_LOSS |
| Menu path (Training Camp) | HOME → hamburger `menu` → `training_camp` → `confirm` → battle |
| Deck | Knight, Skeletons, Cannon, Arrows, Fireball, Giant, Musketeer, Mini P.E.K.K.A (v13+; the Training Camp starter card is **Archers**, not Princess) |
