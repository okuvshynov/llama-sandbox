# Oracle draft allocation — results

Date: 2026-12-31, sclk 6, release 1214, commit c45cace.
Method: run each held-out prompt once with DS_DRAFT_SALIENCY_LOG, extract
unique (layer, expert) pairs chosen, build per-prompt keep file, run again
with --dspark-keep. Fastest settings throughout.

## Oracle keep set sizes

| Prompt | Unique pairs | Per layer (L0/L1/L2) | Freed slots |
|--------|-------------|----------------------|-------------|
| tcp-udp | 157 | 81/44/32 | 227 |
| py-lru | 171 | 86/52/33 | 213 |
| cpp-matrix | 145 | 73/48/24 | 239 |
| sql-report | 170 | 85/55/30 | 214 |
| geometry | 148 | 76/41/31 | 236 |
| zh-travel | 123 | 68/33/22 | 261 |
| ja-email | 110 | 60/30/20 | 274 |
| summary-json | 102 | 50/31/21 | 282 |
| **Mean** | **~141** | | **~243** (~4.6 GB) |

## Speed and acceptance: baseline vs oracle

| Prompt | Base t/s | Oracle t/s | Diff | Base acc | Oracle acc |
|--------|----------|------------|------|----------|------------|
| tcp-udp | 52.19 | 52.93 | +1.4% | 1.94 | 1.88 |
| py-lru | 55.80 | 58.37 | +4.6% | 2.79 | 2.88 |
| cpp-matrix | 58.21 | 59.38 | +2.0% | 3.18 | 3.12 |
| sql-report | 52.34 | 54.47 | +4.1% | 2.69 | 2.74 |
| geometry | 60.93 | 61.67 | +1.2% | 2.98 | 2.98 |
| zh-travel | 42.85 | 43.12 | +0.6% | 1.18 | 1.18 |
| ja-email | 46.01 | 46.61 | +1.3% | 1.30 | 1.33 |
| summary-json | 57.25 | 58.71 | +2.6% | 2.81 | 2.96 |
| **Mean** | **53.20** | **54.41** | **+2.3%** | **2.36** | **2.38** |

## Key finding

Every prompt is faster (+0.6% to +4.6%, mean +2.3%) with acceptance
essentially unchanged (+0.8%, within noise). This contradicts step 125's
-0.7% — the difference is that the oracle keeps exactly the right experts
for each prompt, while step 125 used a generic keep set from other prompts.

The main model CAN benefit from freed home-die slots, but only when the
draft keeps precisely the experts that prompt needs. The oracle uses prior
knowledge (a previous run); the open question is how to approximate it
without a prior run.

## Files

- `saliency/` — per-prompt saliency logs (8 held-out prompts)
- `keep/` — per-prompt oracle keep files (NOT IN GIT: regenerate with collect-oracle.sh + build-oracle.py)
- `saliency/` — per-prompt saliency logs (NOT IN GIT: regenerate with collect-oracle.sh)
- `collect-oracle.sh` — data collection script
- `build-oracle.py` — keep file generator
- `evaluate-oracle.sh` — evaluation script
