#!/bin/bash
# results/unused/python.sh: step 326, unused imports, variables and functions in the Python still in use
# (scripts/, tests/, server/, ref/; not the scripts kept with a step's results). Report only.
#   python3 -m venv /tmp/v && /tmp/v/bin/pip install ruff vulture       (ruff 0.17.7, vulture 2.16 on the day)
#   PATH=/tmp/v/bin:$PATH results/unused/python.sh > results/unused/python.txt
set -u
cd "$(dirname "$0")/../.."
echo "## 1. ruff: unused imports (F401), redefined unused names (F811), unused local variables (F841, F842)"
ruff check --isolated --no-cache --select F401,F811,F841,F842 --output-format concise scripts tests server ref 2>&1 | grep -v '^warning: Invalid\|fixable with'
echo
echo "## 2. vulture --min-confidence 60: names defined and not used in these files. It does not see a use from"
echo "##    outside them: a method the HTTP server calls (do_GET), a field a library reads, the reference's API."
vulture scripts tests server ref --min-confidence 60 2>&1
