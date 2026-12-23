# results/canon-only/logits.sh; commit b6ce663; sclk 6,6,6,6; 2026-12-22 19:14
# readme1100, fast against the reference (ref/compare_logits.py)
step   pos     ref   other  top5         KL  max|d|/std
   0     0     769     769     4   2.53e-02       0.321
   1  1100    4806    4806     5   2.44e-04       0.698
   2  1101     754     754     5   4.35e-03       0.245
   3  1102     305     305     4   1.07e-02       0.349
   4  1103     260     260     5   1.52e-02       0.306
# argmax agrees 5/5, mean KL 1.12e-02, max KL 2.53e-02
