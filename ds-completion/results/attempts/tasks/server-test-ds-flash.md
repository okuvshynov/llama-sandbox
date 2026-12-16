base: 431fd24
reference: pull request 137
minutes: 45
---
On a machine set up as QUICKSTART.md says, `scripts/check.py unit` does not pass. That machine has the two releases' directories under ~/llms (DeepSeek-V4.1-Flash-1214 and DeepSeek-V4.1-Flash-1017, each with its `official/encoding/`), and it has no ~/llms/ds-flash, which is a directory from before the releases had directories of their own. This machine is set up the same way, so you can see the failure.

Make `scripts/check.py unit` pass on such a machine, without asking the person to copy more files there, and without making the check weaker. Update the documents that your change makes wrong. Commit your change when it is done.
