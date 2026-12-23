# results/canon-only/logits.sh; commit b6ce663+changes; sclk 6,6,6,6; 2026-12-22 19:18
# readme200, canon against the reference (ref/compare_logits.py)
step   pos     ref   other  top5         KL  max|d|/std
   0     0    5392    5392     5   6.97e-05       0.651
   1   200    1281    1281     4   1.82e-07       1.435
   2   201    9887    9887     4   2.26e-05       0.614
   3   202      28      28     5   6.09e-07       0.768
   4   203   41892   41892     5   1.35e-06       0.599
   5   204   34214   34214     5  -1.36e-08       0.546
   6   205      29      29     5   9.72e-06       0.801
   7   206   13838   13838     5   3.43e-02       0.559
   8   207   30271   30271     5   1.81e-10       0.555
# argmax agrees 9/9, mean KL 3.82e-03, max KL 3.43e-02
