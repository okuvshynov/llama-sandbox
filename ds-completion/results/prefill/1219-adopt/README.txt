Step 353: a layer's loaded experts kept in place by the cache (not kept).

adopt.patch   the change (against commit bd96c06, which has --log-experts); DS_CACHE_NO_ADOPT=1 is
              the way without it. Its last part gives tests/expert_log_check.py the event "in adopt".
runs.txt      the ten runs' lines, and the checker on the four 30,507-token logs
