# results/canon-only/logits.sh; commit b6ce663+changes; sclk 6,6,6,6; 2026-12-22 19:18
# readme20k-s, canon against the reference (ref/compare_logits.py)
step   pos     ref   other  top5         KL  max|d|/std
   0     0      28      28     5   8.53e-04       0.935
   1 20000   13058   12919     4   8.74e-02       0.372   <- argmax differs
   2 20001   14083   14083     4   6.88e-02       0.603
   3 20002     343     343     5   8.96e-03       0.440
   4 20003    1450     791     5   3.56e-02       0.254   <- argmax differs
   5 20004    6248    6248     5   1.83e-04       0.205
   6 20005     223     223     4   5.14e-03       0.270
   7 20006      25      25     5   2.79e-03       0.264
   8 20007   16974   16974     5   4.36e-03       0.207
# argmax agrees 7/9, mean KL 2.38e-02, max KL 8.74e-02
