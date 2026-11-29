# Detector: retrain or add cards

Part of the [droid-harness documentation](../README.md#contents).

When you unlock cards or promote a frequent enemy out of `other_ground_opp` / `other_air_opp`:

1. Add `<unit>_me` / `<unit>_opp` to [`models/classes.txt`](../models/classes.txt) and the alias to [`models/katacr_alias.json`](../models/katacr_alias.json) (keep existing indices stable or re-export cleanly).
2. Build datasets and verify zero train/val overlap:
   ```bash
   python tools/fetch_katacr.py --out data/katacr --part2
   python tools/extract_backgrounds.py --data data/matches-batch --out data/backgrounds
   droid-harness synth --backgrounds data/backgrounds data/katacr/backgrounds \
     --sprites data/katacr/segment --bars data/katacr/bars --classes models/classes.txt \
     --synthesize-missing-sides --out data/synth --n 4500 --imgsz 640 384
   droid-harness convert-katacr --part2 data/katacr/_repo/images/part2 --classes models/classes.txt --out data/katacr-real
   droid-harness frames --data data/matches-batch --layout configs/domains/clash_royale/rois/phone-a.yaml \
     --detector models/yolo26n-cr.pt --classes models/classes.txt --out data/own
   droid-harness dataset \
     --train data/synth/data.yaml:train data/katacr-real/data.yaml:train data/own/data.yaml:train \
     --val data/katacr-real/data.yaml:val data/own/data.yaml:val --out data/train.yaml
   ```
3. Train, export, and gate on per-class threat recall:
   ```bash
   python -m droid_harness.learn.train_detector --data data/train.yaml --model models/yolo26n-cr.pt \
     --epochs 30 --batch 64 --cache ram --workers 8 --patience 8 \
     --imgsz 640 --export-imgsz 640 384 --name yolo26n-cr-next --out models/yolo26n-cr-next.onnx
   droid-harness eval-detector --model models/yolo26n-cr-next.onnx --classes models/classes.txt \
     --data data/katacr-real/data.yaml --min-threat-recall 0.70 --min-support 20
   ```
   Invoke `learn.train_detector` directly: the CLI's `train-detector` parser intercepts `--data`. Copy `models/runs/yolo26n-cr-next/weights/best.pt` → `models/yolo26n-cr.pt` (back up the old `.pt`/`.onnx`) once `eval-detector` and `replay` pass.

## Cards the detector has no name for

The 31-class model names only the starter deck and the most common early threats; everything else falls into `other_ground_*` / `other_air_*`. Three tools prepare for the climb:

- **The next class list.** [`models/classes-next.txt`](../models/classes-next.txt) keeps the current 31 classes at their indices and adds 55: `_me` classes for the Hog EQ cards you'll play (Skeletons, Cannon, Hog Rider, Ice Golem, the spirits), `_opp` classes for the cards you'll meet on the Arena 1–9 path, and five spell effects (Zap, The Log, Poison, Earthquake, Rocket) so the opponent's elixir and cycle stay right when they cast them. [`katacr_alias-next.json`](../models/katacr_alias-next.json) and [`katacr_generic-next.json`](../models/katacr_generic-next.json) map KataCR sprites to it. Train the next detector with these three files in place of the current ones (same commands as above).
- **`droid-harness check-classes [--classes models/classes-next.txt]`** lists detector classes with no card in `cards.json` (a spawn the opponent tracker can't cost).
- **`droid-harness eval-unseen --model <model> --part2 data/katacr/_repo/images/part2`** measures what a model does with units it has no name for: how often they're caught by the right catch-all (ground/air, right side), mislabeled as a named card, or missed. Run it before and after a retrain.

An unknown spawn is still costed at a flat estimate. Guessing its cost from unit count and box size was considered and skipped: the play event carries no size signal, and naming the cards is the real fix.

## New cards without hand-capturing templates

`--harvest-templates data/harvest` on `play`/`run`/`experiment` saves hand-slot crops the matcher can't read, labelled by the card that must be there: the "next" card refills the slot you just played from, so if slot *i* stays unreadable after the refill, it holds the card the next slot showed. It never changes what perception reports. After a look through the folder, `droid-harness promote-templates --from data/harvest` turns groups with at least `--min-crops` (3) crops that agree (`--min-agreement` 0.6) into `affordable`/`greyed` templates in the device bundle (`--dry-run` first).

**GPU host (`veritas`, nick@192.168.1.199).** Venv `~/venvs/droid-det` (Python 3.13, `torch 2.7.1+rocm6.3` on the RX 7900 XT, `ultralytics`, `onnx`), symlinked as `.venv` in `~/src/droid-harness`. To fine-tune on new real frames: export with `frames … --detector models/yolo26n-cr.pt --out data/own`, fix the labels, merge with `dataset`, train ~15–20 epochs from `models/yolo26n-cr.pt`, gate with `eval-detector`, then run live with `--detector models/yolo26n-cr.pt --classes models/classes.txt --async-detect` (`TorchDetector` 7.9 ms p50 / 9.8 ms p95 for the 18-class model vs CPU ONNX 26.8 / 53.4 ms).
