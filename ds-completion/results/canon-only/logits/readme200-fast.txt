# results/canon-only/logits.sh; commit b6ce663; sclk 6,6,6,6; 2026-12-22 19:14
# readme200, fast against the reference (ref/compare_logits.py)
step   pos     ref   other  top5         KL  max|d|/std
   0     0    5392    5392     5   2.43e-05       0.688
   1   200    1281    1281     4   2.10e-07       1.981
   2   201    9887    9887     4   3.58e-06       0.566
   3   202      28      28     5   8.32e-07       0.945
   4   203   41892   41892     5   1.45e-06       0.594
   5   204   34214   34214     5   7.20e-09       0.486
   6   205      29      29     4   1.56e-05       1.231
   7   206   13838   13838     5   2.97e-02       0.665
   8   207   30271   30271     5  -3.00e-10       0.599
# argmax agrees 9/9, mean KL 3.31e-03, max KL 2.97e-02
