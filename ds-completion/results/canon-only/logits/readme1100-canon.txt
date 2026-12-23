# results/canon-only/logits.sh; commit b6ce663+changes; sclk 6,6,6,6; 2026-12-22 19:18
# readme1100, canon against the reference (ref/compare_logits.py)
step   pos     ref   other  top5         KL  max|d|/std
   0     0     769     769     4   3.14e-02       0.350
   1  1100    4806    4806     5   1.93e-03       1.009
   2  1101     754     754     5   4.93e-03       0.263
   3  1102     305     305     4   1.22e-02       0.358
   4  1103     260     260     5   2.07e-02       0.296
# argmax agrees 5/5, mean KL 1.42e-02, max KL 3.14e-02
