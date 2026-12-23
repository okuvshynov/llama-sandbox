# results/canon-only/logits.sh; commit b6ce663; sclk 6,6,6,6; 2026-12-22 19:14
# readme20k-s, fast against the reference (ref/compare_logits.py)
step   pos     ref   other  top5         KL  max|d|/std
   0     0      28      28     5   1.32e-03       0.646
   1 20000   13058   13058     4   5.16e-02       0.353
   2 20001   14083   14083     4   1.90e-02       0.342
   3 20002     343     343     5   1.26e-02       0.326
   4 20003    1450     791     5   6.83e-02       0.226   <- argmax differs
   5 20004    6248    6248     5   1.58e-04       0.316
   6 20005     223     223     4   1.32e-05       0.346
   7 20006      25      25     5   1.08e-03       0.303
   8 20007   16974   16974     4   5.78e-03       0.335
# argmax agrees 8/9, mean KL 1.78e-02, max KL 6.83e-02
