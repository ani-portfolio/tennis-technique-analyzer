# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A personal data science project to understand tennis technique through video. Build a reference distribution of pro player technique from YouTube footage, then compare non-pro shots against that distribution to identify what is off and generate natural language feedback.

The final output is an interactive video player. As the video plays, the player's skeleton and key trajectories are overlaid on top, and at specific anchor moments (preparation, contact, follow through) natural language critiques appear, timed to the moment they refer to.

## Core thesis

Good technique is defined by the data, not by invented thresholds. Measure many pros across the same features, build a distribution per feature, then flag features on a given shot that fall outside the pro range. Feedback comes from rules tied to which features are off and in which direction. This is anomaly detection against an expert distribution.

## What this is not

Not a real-time coaching app. Not a mobile app. Not aiming for production or a startup. All analysis is precomputed offline; the interactive player is a viewer for those results.

## Principles

1. Measurement before scoring. Get clean signal first, decide what good looks like from the data.
2. The pro distribution is the ground truth. No invented thresholds.
3. Build the dataset before the model. No coaching logic until there is data to ground it in.
4. Each phase produces something useful on its own.
5. Heuristics and simple models first. No deep learning unless clearly needed.
6. Body size and camera normalization are not optional. Raw pixel measurements are not comparable across videos.
7. Distinguish features to match (technique shape, contact point, body position) from features to trend toward (racquet head speed, power). The first set is for feedback; the second is not.
8. Honest about what is measurable. Some things sound good but are noisy from video.
9. Analysis is precomputed; the player just renders results. No real-time inference in the browser.

## Visualization concepts

### Average pro skeleton overlay

At each anchor frame type (prep, contact, follow-through), average normalized keypoint positions across all pro shots of a given shot type to produce a mean pro skeleton. Overlay this ghost skeleton on the non-pro's video, scaled to the non-pro's body proportions and anchored at hip center. Shows WHERE the non-pro's body position deviates, complementing the feature-level anomaly feedback from Phase 8.

Key caveats:
- Camera side and handedness are detected in Phase 1 and stored in the keypoint JSON. Phase 4 applies canonical orientation (x-flip for camera-right clips, dominant-arm landmark selection) so Phase 6 distribution data is already normalized.
- Use contact frame as the temporal anchor (most consistent across styles); prep and follow-through have more inter-player variance
- Show confidence ellipses per joint alongside the mean — joints with wide spread are stylistic, not meaningful correction targets
- Distribution data (mean + spread per joint) produced in Phase 6; ghost overlay rendered in Phase 9

## Phases

- **Phase 1** — Capture and pose extraction. Build a small pro clip dataset from YouTube. Run pose estimation, save normalized keypoints to disk. After extraction, detect clip-level metadata from the pose stream: camera side (left/right, from nose vs. shoulder midpoint offset) and player handedness (right/left, from 95th-percentile body-relative wrist speed ratio). Both fields are stored in the keypoint JSON header. Output: per-frame keypoint dataset with clip metadata.
- **Phase 2** — Visualization layer. Render pose overlays onto source video: skeleton lines, joint markers, wrist trajectory trails, key frame indicators. Foundation of the final interactive player; reusable across all phases.
- **Phase 3** — Shot segmentation and key frames. Locate preparation, contact, and follow-through frames from the pose stream.
- **Phase 4** — Feature engineering. Joint angles, body rotations, wrist trajectory, timing. All features normalized by body size and computed in canonical orientation (player faces right; dominant arm selected by handedness). Output: tidy feature table, one row per shot.
- **Phase 5** — Shot type classification. Classify each shot as forehand, backhand, etc. Enables per-shot-type pro distributions downstream.
- **Phase 6** — Pro reference distribution. Per-feature, per-shot-type distributions across many pros. Identify which features are tight (meaningful) vs. wide (stylistic).
- **Phase 7** — Personal data collection. Film myself, run the same pipeline, place features on the pro distribution.
- **Phase 8** — Anomaly detection and feedback rules. Identify features outside the pro range. Map each flagged feature to a natural language cue with a correction direction, attached to the anchor frame timestamp.
- **Phase 9** — Interactive video player. Web-based player loading video + JSON of per-frame keypoints and timestamped feedback. Skeleton and trajectories overlay in sync; feedback pops up at anchor moments.

**Current phase: Phase 4 complete. Starting Phase 5.**

## Working agreement

- Always check current phase before suggesting work. Do not jump ahead.
- Use plan mode for any new phase or significant change. Plan must be approved before code.
- Implement in small milestones and stop for review.
- Keep modules small and typed. Cache intermediate outputs so iteration does not require rerunning everything.
- When something is uncertain or noisy, say so. Do not invent precision that is not there.
- Ask before adding dependencies.

## Environment

- Python 3.11 (venv at `.venv/`, activate with `source .venv/bin/activate`)
- macOS, CPU acceptable, GPU optional
- Input: single player, filmed from the side, full body visible, 1080p, 30 or 60 fps, short clips (one shot per clip)
- Prefer well-maintained open source libraries over custom training

## Repo layout (to be finalized in Phase 1 plan)

```
data/          raw clips
artifacts/     cached pose output, features, and other intermediate outputs
notebooks/     exploration
src/           reusable modules
frontend/      interactive player (Phase 9)
```

## Keypoint JSON schema

Each `artifacts/keypoints/<clip>.json` has this header structure:

```json
{
  "clip": "pro01_clip_01",
  "fps": 29.97,
  "width": 1920,
  "height": 1080,
  "camera_side": "left",           // "left" | "right" | "unknown"
  "camera_confidence": "high",     // "high" | "low"
  "camera_nose_shoulder_median": 0.043,  // raw detection signal (NaN → null)
  "handedness": "right",           // "right" | "left" | "unknown"
  "handedness_confidence": "high", // "high" | "low"
  "handedness_speed_ratio": 2.1,   // right_p95 / left_p95 (inf → null)
  "frames": [...]
}
```

`camera_side="unknown"` means the clip cannot be canonically normalized (front/back view or ambiguous). Such clips should be excluded from distribution analysis. `confidence="low"` means the signal was weak — verify manually before trusting.

## Canonical orientation

All Phase 4 features are computed in canonical orientation: **player faces right, dominant arm is the swing arm**. This means:
- `wrist_lateral > 0` = wrist in front of the body (toward the ball)
- `torso_lean > 0` = leaning forward (toward the ball)
- Camera-right clips have x-coordinates mirrored before feature computation
- Left-handed players use left-arm landmarks; right-handed (or unknown) use right-arm landmarks

## Commands

```bash
source .venv/bin/activate
pip install -r requirements.txt

python -m pytest                                    # all tests
python -m pytest tests/test_file.py::test_function  # single test
ruff check .                                        # lint
ruff format .                                       # format
```
