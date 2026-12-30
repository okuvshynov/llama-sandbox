# Step 400 (2026-12-30, commit 0b4867f, release 1214, sclk 6): where a prompt's time goes. Made by run.sh, 9 minutes.
# <settings>-<prompt tokens>.txt: scripts/trace_prefill.py on one trace; plain: --prefill-load and the placement; fastest: scripts/fastest.sh.
# fastest-6106.json.gz: that trace itself (ui.perfetto.dev, "Open trace file"). The other five are not kept.
# In a table "wall" is the layers' spans only: the host's wait for loads between two layers is beside it, not in it.
