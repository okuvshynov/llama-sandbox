# scripts/trace_prefill.py readme30k-canon.json --each

chunk 0: 30503 tokens, 2.71 s = 11273.1 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.12 s   4.4%   the backs without the CPU experts    2.55 s  94.3%   engram fetch    0.00 s   0.0%   outside these    0.03 s   1.3%
  die 0  its own work    2.06 s  76.1%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.64 s  23.7%   idle or outside the groups    0.01 s   0.2%
         attn.out 0.64  attn.q 0.35  ffn.shared 0.29  hc 0.25  attn.core 0.24  ffn.router 0.14  ffn.dispatch 0.06  attn.kv 0.04  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.47 s  17.5%        0 pairs
  GPU 1 experts                    busy    2.48 s  91.6%    61267 pairs   40.4 us per pair
  GPU 2 experts                    busy    2.51 s  92.6%    63577 pairs   39.4 us per pair
  GPU 3 experts                    busy    2.28 s  84.3%    58174 pairs   39.2 us per pair

chunk 1: 30503 tokens, 3.88 s = 7852.5 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.93 s  23.9%   the backs without the CPU experts    2.93 s  75.3%   engram fetch    0.86 s  22.1%   outside these    0.03 s   0.7%
  die 0  its own work    3.85 s  99.2%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.02 s   0.6%   idle or outside the groups    0.01 s   0.3%
         engram 1.31  hc 0.76  attn.out 0.66  attn.q 0.31  ffn.shared 0.30  attn.core 0.25  ffn.router 0.13  ffn.dispatch 0.05  attn.kv 0.04  ffn.add 0.04
  GPU 0 experts (second stream)    busy    0.51 s  13.2%        0 pairs
  GPU 1 experts                    busy    2.43 s  62.6%    62534 pairs   38.9 us per pair
  GPU 2 experts                    busy    2.50 s  64.4%    63751 pairs   39.2 us per pair
  GPU 3 experts                    busy    2.24 s  57.7%    56733 pairs   39.5 us per pair

chunk 2: 30503 tokens, 4.02 s = 7582.2 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.12 s   3.1%   the backs without the CPU experts    3.87 s  96.1%   engram fetch    0.00 s   0.0%   outside these    0.03 s   0.8%
  die 0  its own work    3.99 s  99.2%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.02 s   0.6%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.indexer 0.86  attn.out 0.65  attn.compressor 0.37  attn.q 0.31  ffn.shared 0.30  hc 0.22  ffn.router 0.13  ffn.dispatch 0.05  attn.kv 0.05  ffn.add 0.05  engram 0.00
  GPU 0 experts (second stream)    busy    0.52 s  13.0%        0 pairs
  GPU 1 experts                    busy    2.39 s  59.4%    61447 pairs   38.9 us per pair
  GPU 2 experts                    busy    2.08 s  51.8%    52855 pairs   39.4 us per pair
  GPU 3 experts                    busy    2.66 s  66.1%    68716 pairs   38.7 us per pair

chunk 3: 30503 tokens, 3.20 s = 9535.6 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.1%   the backs without the CPU experts    3.10 s  96.8%   engram fetch    0.00 s   0.0%   outside these    0.04 s   1.1%
  die 0  its own work    2.76 s  86.3%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.43 s  13.5%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.65  attn.q 0.32  ffn.shared 0.29  hc 0.23  ffn.router 0.14  ffn.dispatch 0.05  attn.kv 0.04  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.48 s  15.1%        0 pairs
  GPU 1 experts                    busy    1.62 s  50.7%    40391 pairs   40.2 us per pair
  GPU 2 experts                    busy    3.01 s  94.2%    77646 pairs   38.8 us per pair
  GPU 3 experts                    busy    2.50 s  78.3%    64981 pairs   38.5 us per pair

chunk 4: 30503 tokens, 2.86 s = 10670.3 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.3%   the backs without the CPU experts    2.76 s  96.7%   engram fetch    0.00 s   0.0%   outside these    0.03 s   1.0%
  die 0  its own work    2.79 s  97.5%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.07 s   2.3%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.65  attn.q 0.31  ffn.shared 0.29  hc 0.24  ffn.router 0.14  ffn.dispatch 0.06  attn.kv 0.05  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.53 s  18.4%        0 pairs
  GPU 1 experts                    busy    2.44 s  85.2%    61203 pairs   39.8 us per pair
  GPU 2 experts                    busy    2.25 s  78.9%    57260 pairs   39.4 us per pair
  GPU 3 experts                    busy    2.53 s  88.6%    64555 pairs   39.3 us per pair

chunk 5: 30503 tokens, 3.26 s = 9370.5 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.0%   the backs without the CPU experts    3.15 s  96.8%   engram fetch    0.00 s   0.0%   outside these    0.04 s   1.2%
  die 0  its own work    2.76 s  84.8%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.49 s  15.0%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.65  attn.q 0.31  ffn.shared 0.29  hc 0.23  ffn.router 0.14  ffn.dispatch 0.05  attn.kv 0.04  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.48 s  14.8%        0 pairs
  GPU 1 experts                    busy    1.55 s  47.6%    38623 pairs   40.1 us per pair
  GPU 2 experts                    busy    3.11 s  95.5%    80581 pairs   38.6 us per pair
  GPU 3 experts                    busy    2.45 s  75.4%    63814 pairs   38.5 us per pair

chunk 6: 30503 tokens, 3.13 s = 9754.2 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.2%   the backs without the CPU experts    3.02 s  96.7%   engram fetch    0.00 s   0.0%   outside these    0.03 s   1.1%
  die 0  its own work    2.77 s  88.5%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.35 s  11.3%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.65  attn.q 0.32  ffn.shared 0.29  hc 0.23  ffn.router 0.14  ffn.dispatch 0.06  attn.kv 0.04  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.49 s  15.7%        0 pairs
  GPU 1 experts                    busy    2.49 s  79.5%    62755 pairs   39.6 us per pair
  GPU 2 experts                    busy    2.91 s  93.1%    74659 pairs   39.0 us per pair
  GPU 3 experts                    busy    1.81 s  57.9%    45604 pairs   39.7 us per pair

chunk 7: 30503 tokens, 3.26 s = 9369.9 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.0%   the backs without the CPU experts    3.14 s  96.6%   engram fetch    0.00 s   0.0%   outside these    0.04 s   1.4%
  die 0  its own work    2.76 s  84.8%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.49 s  15.0%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.65  attn.q 0.32  ffn.shared 0.29  hc 0.23  ffn.router 0.14  ffn.dispatch 0.05  attn.kv 0.04  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.48 s  14.7%        0 pairs
  GPU 1 experts                    busy    3.09 s  94.8%    76469 pairs   40.4 us per pair
  GPU 2 experts                    busy    1.52 s  46.7%    36904 pairs   41.2 us per pair
  GPU 3 experts                    busy    2.72 s  83.6%    69645 pairs   39.1 us per pair

chunk 8: 30503 tokens, 4.03 s = 7563.7 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.13 s   3.1%   the backs without the CPU experts    3.88 s  96.2%   engram fetch    0.00 s   0.0%   outside these    0.03 s   0.7%
  die 0  its own work    3.99 s  99.0%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.03 s   0.8%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.01  attn.indexer 0.86  attn.out 0.65  attn.compressor 0.37  attn.q 0.31  ffn.shared 0.30  hc 0.22  ffn.router 0.13  ffn.dispatch 0.05  attn.kv 0.05  ffn.add 0.05  engram 0.00
  GPU 0 experts (second stream)    busy    0.52 s  12.9%        0 pairs
  GPU 1 experts                    busy    2.14 s  53.2%    54909 pairs   39.1 us per pair
  GPU 2 experts                    busy    2.56 s  63.5%    65436 pairs   39.2 us per pair
  GPU 3 experts                    busy    2.45 s  60.7%    62673 pairs   39.0 us per pair

chunk 9: 30503 tokens, 3.11 s = 9802.7 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.2%   the backs without the CPU experts    3.01 s  96.7%   engram fetch    0.00 s   0.0%   outside these    0.03 s   1.1%
  die 0  its own work    2.78 s  89.3%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.33 s  10.5%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.65  attn.q 0.31  ffn.shared 0.29  hc 0.23  ffn.router 0.14  ffn.dispatch 0.06  attn.kv 0.04  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.50 s  16.0%        0 pairs
  GPU 1 experts                    busy    2.74 s  88.2%    68751 pairs   39.9 us per pair
  GPU 2 experts                    busy    2.69 s  86.3%    68870 pairs   39.0 us per pair
  GPU 3 experts                    busy    1.81 s  58.3%    45397 pairs   39.9 us per pair

chunk 10: 30503 tokens, 2.94 s = 10392.8 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.4%   the backs without the CPU experts    2.84 s  96.6%   engram fetch    0.00 s   0.0%   outside these    0.03 s   1.0%
  die 0  its own work    2.79 s  95.0%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.14 s   4.8%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.65  attn.q 0.31  ffn.shared 0.29  hc 0.23  ffn.router 0.14  ffn.dispatch 0.06  attn.kv 0.05  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.52 s  17.6%        0 pairs
  GPU 1 experts                    busy    2.65 s  90.1%    65902 pairs   40.1 us per pair
  GPU 2 experts                    busy    2.22 s  75.7%    56156 pairs   39.5 us per pair
  GPU 3 experts                    busy    2.40 s  81.8%    60960 pairs   39.4 us per pair

chunk 11: 30503 tokens, 3.19 s = 9561.6 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.1%   the backs without the CPU experts    3.09 s  96.9%   engram fetch    0.00 s   0.0%   outside these    0.03 s   1.0%
  die 0  its own work    2.78 s  87.0%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.41 s  12.8%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.65  attn.q 0.31  ffn.shared 0.29  hc 0.23  ffn.router 0.14  ffn.dispatch 0.06  attn.kv 0.04  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.49 s  15.5%        0 pairs
  GPU 1 experts                    busy    2.93 s  91.7%    72723 pairs   40.2 us per pair
  GPU 2 experts                    busy    2.06 s  64.5%    51919 pairs   39.7 us per pair
  GPU 3 experts                    busy    2.31 s  72.3%    58376 pairs   39.5 us per pair

chunk 12: 30503 tokens, 3.02 s = 10114.3 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.4%   the backs without the CPU experts    2.91 s  96.6%   engram fetch    0.00 s   0.0%   outside these    0.03 s   1.0%
  die 0  its own work    2.78 s  92.1%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.23 s   7.8%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.65  attn.q 0.31  ffn.shared 0.29  hc 0.24  ffn.router 0.14  ffn.dispatch 0.05  attn.kv 0.04  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.50 s  16.5%        0 pairs
  GPU 1 experts                    busy    2.25 s  74.5%    57410 pairs   39.1 us per pair
  GPU 2 experts                    busy    2.87 s  95.1%    73590 pairs   39.0 us per pair
  GPU 3 experts                    busy    2.03 s  67.4%    52018 pairs   39.1 us per pair

chunk 13: 30503 tokens, 2.87 s = 10613.9 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.4%   the backs without the CPU experts    2.77 s  96.5%   engram fetch    0.00 s   0.0%   outside these    0.03 s   1.1%
  die 0  its own work    2.79 s  97.1%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.08 s   2.7%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.66  attn.q 0.32  ffn.shared 0.29  hc 0.23  ffn.router 0.14  ffn.dispatch 0.06  attn.kv 0.05  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.54 s  18.6%        0 pairs
  GPU 1 experts                    busy    2.12 s  73.7%    53330 pairs   39.7 us per pair
  GPU 2 experts                    busy    2.59 s  90.2%    65944 pairs   39.3 us per pair
  GPU 3 experts                    busy    2.50 s  87.0%    63744 pairs   39.2 us per pair

chunk 14: 30503 tokens, 5.84 s = 5222.8 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    1.01 s  17.2%   the backs without the CPU experts    4.80 s  82.3%   engram fetch    0.86 s  14.8%   outside these    0.03 s   0.5%
  die 0  its own work    5.81 s  99.4%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.02 s   0.4%   idle or outside the groups    0.01 s   0.2%
         engram 1.30  attn.core 1.00  attn.indexer 0.86  hc 0.74  attn.out 0.65  attn.compressor 0.38  attn.q 0.31  ffn.shared 0.30  ffn.router 0.13  ffn.dispatch 0.05  ffn.add 0.05  attn.kv 0.04
  GPU 0 experts (second stream)    busy    0.51 s   8.7%        0 pairs
  GPU 1 experts                    busy    2.68 s  45.9%    69461 pairs   38.6 us per pair
  GPU 2 experts                    busy    2.36 s  40.4%    60285 pairs   39.2 us per pair
  GPU 3 experts                    busy    2.11 s  36.1%    53272 pairs   39.6 us per pair

chunk 15: 30503 tokens, 2.95 s = 10354.3 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.3%   the backs without the CPU experts    2.85 s  96.7%   engram fetch    0.00 s   0.0%   outside these    0.03 s   1.0%
  die 0  its own work    2.78 s  94.3%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.16 s   5.5%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.65  attn.q 0.31  ffn.shared 0.29  hc 0.23  ffn.router 0.14  ffn.dispatch 0.05  attn.kv 0.04  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.51 s  17.2%        0 pairs
  GPU 1 experts                    busy    2.32 s  78.8%    59112 pairs   39.3 us per pair
  GPU 2 experts                    busy    2.78 s  94.4%    71122 pairs   39.1 us per pair
  GPU 3 experts                    busy    2.06 s  69.9%    52784 pairs   39.0 us per pair

chunk 16: 30503 tokens, 2.95 s = 10349.2 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.4%   the backs without the CPU experts    2.85 s  96.6%   engram fetch    0.00 s   0.0%   outside these    0.03 s   1.0%
  die 0  its own work    2.79 s  94.6%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.15 s   5.2%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.65  attn.q 0.31  ffn.shared 0.29  hc 0.24  ffn.router 0.14  ffn.dispatch 0.06  attn.kv 0.04  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.51 s  17.4%        0 pairs
  GPU 1 experts                    busy    2.76 s  93.5%    68133 pairs   40.4 us per pair
  GPU 2 experts                    busy    2.12 s  71.8%    53363 pairs   39.7 us per pair
  GPU 3 experts                    busy    2.42 s  82.2%    61522 pairs   39.4 us per pair

chunk 17: 30503 tokens, 2.89 s = 10572.5 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.4%   the backs without the CPU experts    2.78 s  96.3%   engram fetch    0.00 s   0.0%   outside these    0.04 s   1.3%
  die 0  its own work    2.79 s  96.7%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.09 s   3.1%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.66  attn.q 0.32  ffn.shared 0.29  hc 0.24  ffn.router 0.14  ffn.dispatch 0.06  attn.kv 0.05  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.53 s  18.3%        0 pairs
  GPU 1 experts                    busy    2.23 s  77.1%    55926 pairs   39.8 us per pair
  GPU 2 experts                    busy    2.54 s  88.0%    64853 pairs   39.2 us per pair
  GPU 3 experts                    busy    2.44 s  84.7%    62239 pairs   39.3 us per pair

chunk 18: 30503 tokens, 3.03 s = 10081.8 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.3%   the backs without the CPU experts    2.93 s  96.7%   engram fetch    0.00 s   0.0%   outside these    0.03 s   1.0%
  die 0  its own work    2.77 s  91.6%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.25 s   8.2%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.65  attn.q 0.31  ffn.shared 0.29  hc 0.23  ffn.router 0.14  ffn.dispatch 0.05  attn.kv 0.04  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.50 s  16.5%        0 pairs
  GPU 1 experts                    busy    1.96 s  64.9%    49421 pairs   39.7 us per pair
  GPU 2 experts                    busy    2.87 s  94.8%    73714 pairs   38.9 us per pair
  GPU 3 experts                    busy    2.32 s  76.7%    59883 pairs   38.7 us per pair

chunk 19: 30503 tokens, 2.85 s = 10705.2 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.07 s   2.4%   the backs without the CPU experts    2.75 s  96.5%   engram fetch    0.00 s   0.0%   outside these    0.03 s   1.0%
  die 0  its own work    2.79 s  98.0%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.05 s   1.8%   idle or outside the groups    0.01 s   0.2%
         attn.core 1.00  attn.out 0.66  attn.q 0.32  ffn.shared 0.29  hc 0.24  ffn.router 0.14  ffn.dispatch 0.06  attn.kv 0.05  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.53 s  18.7%        0 pairs
  GPU 1 experts                    busy    2.35 s  82.5%    59521 pairs   39.5 us per pair
  GPU 2 experts                    busy    2.20 s  77.1%    55808 pairs   39.4 us per pair
  GPU 3 experts                    busy    2.65 s  93.1%    67689 pairs   39.2 us per pair

chunk 20: 30503 tokens, 4.53 s = 6737.1 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.13 s   2.8%   the backs without the CPU experts    4.37 s  96.6%   engram fetch    0.00 s   0.0%   outside these    0.03 s   0.6%
  die 0  its own work    4.50 s  99.3%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.02 s   0.5%   idle or outside the groups    0.01 s   0.1%
         attn.indexer 1.50  attn.core 1.01  attn.out 0.65  ffn.shared 0.32  attn.q 0.31  hc 0.22  attn.compressor 0.21  ffn.router 0.13  ffn.dispatch 0.05  attn.kv 0.05  ffn.add 0.04  engram 0.00
  GPU 0 experts (second stream)    busy    0.52 s  11.4%        0 pairs
  GPU 1 experts                    busy    2.61 s  57.6%    67282 pairs   38.8 us per pair
  GPU 2 experts                    busy    2.33 s  51.5%    59204 pairs   39.4 us per pair
  GPU 3 experts                    busy    2.23 s  49.2%    56532 pairs   39.4 us per pair

chunk 21: 30503 tokens, 0.31 s = 97208.9 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.01 s   2.1%   the backs without the CPU experts    0.27 s  86.7%   engram fetch    0.00 s   0.0%   outside these    0.04 s  11.3%
  die 0  its own work    0.24 s  75.8%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.07 s  22.9%   idle or outside the groups    0.00 s   1.3%
         attn.core 0.09  attn.out 0.05  attn.q 0.03  ffn.shared 0.02  hc 0.02  ffn.router 0.01  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.04 s  12.9%        0 pairs
  GPU 1 experts                    busy    0.28 s  88.3%     6517 pairs   42.5 us per pair
  GPU 2 experts                    busy    0.21 s  65.6%     4726 pairs   43.5 us per pair
  GPU 3 experts                    busy    0.18 s  58.5%     4117 pairs   44.6 us per pair

chunk 22: 30503 tokens, 0.27 s = 114481.6 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.01 s   2.9%   the backs without the CPU experts    0.22 s  83.7%   engram fetch    0.00 s   0.0%   outside these    0.04 s  13.4%
  die 0  its own work    0.22 s  81.1%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.05 s  17.2%   idle or outside the groups    0.00 s   1.7%
         attn.core 0.08  attn.out 0.05  attn.q 0.02  ffn.shared 0.02  hc 0.02  ffn.router 0.01  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.04 s  14.5%        0 pairs
  GPU 1 experts                    busy    0.18 s  67.4%     4239 pairs   42.4 us per pair
  GPU 2 experts                    busy    0.22 s  83.0%     5195 pairs   42.6 us per pair
  GPU 3 experts                    busy    0.19 s  72.0%     4390 pairs   43.7 us per pair

chunk 23: 30503 tokens, 0.29 s = 106075.9 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.01 s   2.1%   the backs without the CPU experts    0.24 s  84.6%   engram fetch    0.00 s   0.0%   outside these    0.04 s  13.3%
  die 0  its own work    0.22 s  74.9%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.07 s  23.6%   idle or outside the groups    0.00 s   1.5%
         attn.core 0.08  attn.out 0.05  attn.q 0.02  ffn.shared 0.02  hc 0.02  ffn.router 0.01  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.04 s  13.3%        0 pairs
  GPU 1 experts                    busy    0.14 s  48.6%     3271 pairs   42.7 us per pair
  GPU 2 experts                    busy    0.19 s  66.4%     4535 pairs   42.1 us per pair
  GPU 3 experts                    busy    0.25 s  86.9%     6018 pairs   41.5 us per pair

chunk 24: 30503 tokens, 0.40 s = 76136.9 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.01 s   2.4%   the backs without the CPU experts    0.36 s  89.8%   engram fetch    0.00 s   0.0%   outside these    0.03 s   7.8%
  die 0  its own work    0.37 s  92.2%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.03 s   6.6%   idle or outside the groups    0.01 s   1.3%
         attn.indexer 0.16  attn.core 0.07  attn.out 0.04  hc 0.03  attn.q 0.02  ffn.shared 0.02  ffn.router 0.01  ffn.dispatch 0.00  ffn.add 0.00  attn.kv 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.03 s   8.5%        0 pairs
  GPU 1 experts                    busy    0.15 s  37.3%     3720 pairs   40.2 us per pair
  GPU 2 experts                    busy    0.13 s  31.8%     2884 pairs   44.2 us per pair
  GPU 3 experts                    busy    0.23 s  58.2%     5684 pairs   41.0 us per pair

chunk 25: 30503 tokens, 0.25 s = 120406.3 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.01 s   2.1%   the backs without the CPU experts    0.21 s  83.2%   engram fetch    0.00 s   0.0%   outside these    0.04 s  14.7%
  die 0  its own work    0.19 s  75.6%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.06 s  22.7%   idle or outside the groups    0.00 s   1.8%
         attn.core 0.07  attn.out 0.04  attn.q 0.02  ffn.shared 0.02  hc 0.02  ffn.router 0.01  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.03 s  13.7%        0 pairs
  GPU 1 experts                    busy    0.17 s  67.5%     4117 pairs   41.5 us per pair
  GPU 2 experts                    busy    0.13 s  52.5%     2953 pairs   45.0 us per pair
  GPU 3 experts                    busy    0.22 s  85.5%     5218 pairs   41.5 us per pair

chunk 26: 30503 tokens, 0.25 s = 122271.9 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.00 s   2.0%   the backs without the CPU experts    0.20 s  78.7%   engram fetch    0.00 s   0.0%   outside these    0.05 s  19.3%
  die 0  its own work    0.17 s  67.0%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.08 s  31.2%   idle or outside the groups    0.00 s   1.9%
         attn.core 0.06  attn.out 0.04  attn.q 0.02  ffn.shared 0.02  hc 0.02  ffn.router 0.01  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.03 s  11.5%        0 pairs
  GPU 1 experts                    busy    0.21 s  85.7%     5008 pairs   42.7 us per pair
  GPU 2 experts                    busy    0.10 s  38.6%     2044 pairs   47.1 us per pair
  GPU 3 experts                    busy    0.16 s  63.4%     3700 pairs   42.7 us per pair

chunk 27: 30503 tokens, 0.21 s = 147957.3 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.01 s   3.3%   the backs without the CPU experts    0.17 s  80.1%   engram fetch    0.00 s   0.0%   outside these    0.03 s  16.6%
  die 0  its own work    0.17 s  81.7%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.03 s  16.1%   idle or outside the groups    0.00 s   2.3%
         attn.core 0.06  attn.out 0.04  attn.q 0.02  ffn.shared 0.02  hc 0.02  ffn.router 0.01  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.03 s  15.4%        0 pairs
  GPU 1 experts                    busy    0.16 s  79.9%     3897 pairs   42.3 us per pair
  GPU 2 experts                    busy    0.13 s  64.6%     2997 pairs   44.4 us per pair
  GPU 3 experts                    busy    0.16 s  78.8%     3858 pairs   42.1 us per pair

chunk 28: 30503 tokens, 0.32 s = 95449.9 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.01 s   2.5%   the backs without the CPU experts    0.27 s  84.4%   engram fetch    0.00 s   0.0%   outside these    0.04 s  13.1%
  die 0  its own work    0.28 s  87.0%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.04 s  11.5%   idle or outside the groups    0.00 s   1.6%
         attn.indexer 0.12  attn.core 0.05  attn.out 0.03  hc 0.02  attn.q 0.02  ffn.shared 0.02  ffn.router 0.01  ffn.dispatch 0.00  ffn.add 0.00  attn.kv 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.03 s   8.0%        0 pairs
  GPU 1 experts                    busy    0.09 s  28.6%     2192 pairs   41.7 us per pair
  GPU 2 experts                    busy    0.09 s  28.7%     2027 pairs   45.2 us per pair
  GPU 3 experts                    busy    0.20 s  63.9%     4997 pairs   40.9 us per pair

chunk 29: 30503 tokens, 0.19 s = 159938.0 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.00 s   2.2%   the backs without the CPU experts    0.15 s  80.9%   engram fetch    0.00 s   0.0%   outside these    0.03 s  16.9%
  die 0  its own work    0.14 s  75.1%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.04 s  22.5%   idle or outside the groups    0.00 s   2.3%
         attn.core 0.05  attn.out 0.03  attn.q 0.02  ffn.shared 0.01  hc 0.01  ffn.router 0.01  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.03 s  13.2%        0 pairs
  GPU 1 experts                    busy    0.12 s  62.6%     2858 pairs   41.8 us per pair
  GPU 2 experts                    busy    0.16 s  81.7%     3700 pairs   42.1 us per pair
  GPU 3 experts                    busy    0.12 s  61.6%     2658 pairs   44.2 us per pair

chunk 30: 30503 tokens, 0.16 s = 192919.4 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.01 s   3.7%   the backs without the CPU experts    0.12 s  75.4%   engram fetch    0.00 s   0.0%   outside these    0.03 s  20.9%
  die 0  its own work    0.12 s  75.2%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.04 s  22.2%   idle or outside the groups    0.00 s   2.5%
         attn.core 0.04  attn.out 0.03  attn.q 0.01  ffn.shared 0.01  hc 0.01  ffn.router 0.01  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.02 s  13.2%        0 pairs
  GPU 1 experts                    busy    0.09 s  57.1%     2157 pairs   41.9 us per pair
  GPU 2 experts                    busy    0.11 s  67.7%     2558 pairs   41.9 us per pair
  GPU 3 experts                    busy    0.13 s  79.7%     2965 pairs   42.5 us per pair

chunk 31: 30503 tokens, 0.17 s = 175651.0 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.01 s   2.9%   the backs without the CPU experts    0.13 s  75.9%   engram fetch    0.00 s   0.0%   outside these    0.04 s  21.2%
  die 0  its own work    0.12 s  68.6%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.05 s  28.8%   idle or outside the groups    0.00 s   2.6%
         attn.core 0.04  attn.out 0.03  attn.q 0.01  ffn.shared 0.01  hc 0.01  ffn.router 0.01  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.02 s  12.9%        0 pairs
  GPU 1 experts                    busy    0.10 s  55.4%     2313 pairs   41.6 us per pair
  GPU 2 experts                    busy    0.09 s  49.4%     1995 pairs   43.0 us per pair
  GPU 3 experts                    busy    0.14 s  80.8%     3372 pairs   41.6 us per pair

chunk 32: 30503 tokens, 0.21 s = 142640.5 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.01 s   2.5%   the backs without the CPU experts    0.18 s  83.1%   engram fetch    0.00 s   0.0%   outside these    0.03 s  14.4%
  die 0  its own work    0.18 s  85.4%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.03 s  12.1%   idle or outside the groups    0.01 s   2.5%
         attn.indexer 0.08  attn.core 0.03  attn.out 0.02  hc 0.01  attn.q 0.01  ffn.shared 0.01  ffn.router 0.00  ffn.dispatch 0.00  ffn.add 0.00  attn.kv 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.02 s   7.9%        0 pairs
  GPU 1 experts                    busy    0.08 s  35.9%     1847 pairs   41.6 us per pair
  GPU 2 experts                    busy    0.07 s  33.4%     1621 pairs   44.1 us per pair
  GPU 3 experts                    busy    0.11 s  52.1%     2676 pairs   41.6 us per pair

chunk 33: 30503 tokens, 0.13 s = 234718.4 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.00 s   3.6%   the backs without the CPU experts    0.09 s  71.6%   engram fetch    0.00 s   0.0%   outside these    0.03 s  24.8%
  die 0  its own work    0.10 s  73.8%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.03 s  22.9%   idle or outside the groups    0.00 s   3.3%
         attn.core 0.03  attn.out 0.02  attn.q 0.01  ffn.shared 0.01  hc 0.01  ffn.router 0.01  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.02 s  13.2%        0 pairs
  GPU 1 experts                    busy    0.08 s  63.0%     1986 pairs   41.2 us per pair
  GPU 2 experts                    busy    0.10 s  75.9%     2311 pairs   42.7 us per pair
  GPU 3 experts                    busy    0.08 s  59.5%     1847 pairs   41.8 us per pair

chunk 34: 30503 tokens, 0.11 s = 287844.0 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.00 s   3.9%   the backs without the CPU experts    0.07 s  65.5%   engram fetch    0.00 s   0.0%   outside these    0.03 s  30.6%
  die 0  its own work    0.07 s  67.3%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.03 s  28.5%   idle or outside the groups    0.00 s   4.3%
         attn.core 0.03  attn.out 0.02  attn.q 0.01  ffn.shared 0.01  hc 0.01  ffn.router 0.00  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.01 s  11.9%        0 pairs
  GPU 1 experts                    busy    0.05 s  46.3%     1158 pairs   42.4 us per pair
  GPU 2 experts                    busy    0.07 s  66.3%     1678 pairs   41.9 us per pair
  GPU 3 experts                    busy    0.07 s  70.7%     1772 pairs   42.3 us per pair

chunk 35: 30503 tokens, 0.11 s = 284708.4 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.00 s   3.9%   the backs without the CPU experts    0.07 s  64.6%   engram fetch    0.00 s   0.0%   outside these    0.03 s  31.5%
  die 0  its own work    0.07 s  67.1%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.03 s  29.1%   idle or outside the groups    0.00 s   3.8%
         attn.core 0.03  attn.out 0.02  attn.q 0.01  ffn.shared 0.01  hc 0.01  ffn.router 0.00  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.01 s  13.0%        0 pairs
  GPU 1 experts                    busy    0.08 s  72.4%     1837 pairs   42.2 us per pair
  GPU 2 experts                    busy    0.06 s  59.4%     1459 pairs   43.6 us per pair
  GPU 3 experts                    busy    0.06 s  53.6%     1312 pairs   43.8 us per pair

chunk 36: 30503 tokens, 0.12 s = 258010.0 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.00 s   3.9%   the backs without the CPU experts    0.08 s  71.4%   engram fetch    0.00 s   0.0%   outside these    0.03 s  24.7%
  die 0  its own work    0.09 s  75.1%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.02 s  20.5%   idle or outside the groups    0.01 s   4.4%
         attn.indexer 0.04  attn.core 0.02  attn.out 0.01  attn.q 0.01  ffn.shared 0.01  hc 0.00  ffn.router 0.00  ffn.dispatch 0.00  ffn.add 0.00  attn.kv 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.01 s   7.3%        0 pairs
  GPU 1 experts                    busy    0.04 s  34.7%      996 pairs   41.2 us per pair
  GPU 2 experts                    busy    0.04 s  34.3%      941 pairs   43.0 us per pair
  GPU 3 experts                    busy    0.05 s  40.4%     1135 pairs   42.1 us per pair

chunk 37: 30503 tokens, 0.08 s = 372989.9 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.00 s   1.8%   the backs without the CPU experts    0.05 s  55.9%   engram fetch    0.00 s   0.0%   outside these    0.03 s  42.3%
  die 0  its own work    0.05 s  58.6%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.03 s  36.0%   idle or outside the groups    0.00 s   5.4%
         attn.core 0.02  attn.out 0.01  attn.q 0.01  ffn.shared 0.01  hc 0.00  ffn.router 0.00  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.01 s  10.3%        0 pairs
  GPU 1 experts                    busy    0.04 s  54.2%     1059 pairs   41.9 us per pair
  GPU 2 experts                    busy    0.05 s  64.4%     1257 pairs   41.9 us per pair
  GPU 3 experts                    busy    0.03 s  39.6%      756 pairs   42.8 us per pair

chunk 38: 30503 tokens, 0.05 s = 559813.4 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.00 s   3.2%   the backs without the CPU experts    0.02 s  38.7%   engram fetch    0.00 s   0.0%   outside these    0.03 s  58.1%
  die 0  its own work    0.02 s  43.1%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.03 s  50.2%   idle or outside the groups    0.00 s   6.8%
         attn.core 0.01  attn.out 0.01  attn.q 0.00  ffn.shared 0.00  hc 0.00  ffn.router 0.00  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.00 s   7.3%        0 pairs
  GPU 1 experts                    busy    0.02 s  32.5%      429 pairs   41.3 us per pair
  GPU 2 experts                    busy    0.02 s  36.4%      455 pairs   43.6 us per pair
  GPU 3 experts                    busy    0.03 s  50.0%      652 pairs   41.8 us per pair

chunk 39: 30503 tokens, 0.05 s = 630321.0 t/s
  host   CPU experts    0.00 s   0.0%  (gate/up 0.00, down 0.00, inputs and activation 0.00)
         issuing fronts    0.00 s   3.5%   the backs without the CPU experts    0.02 s  42.3%   engram fetch    0.00 s   0.0%   outside these    0.03 s  54.2%
  die 0  its own work    0.02 s  47.4%   waiting for the CPU experts    0.00 s   0.0%   for the other dies    0.02 s  45.7%   idle or outside the groups    0.00 s   6.8%
         attn.core 0.01  attn.out 0.01  attn.q 0.00  ffn.shared 0.00  hc 0.00  ffn.router 0.00  ffn.dispatch 0.00  attn.kv 0.00  ffn.add 0.00  engram 0.00
  GPU 0 experts (second stream)    busy    0.00 s   8.2%        0 pairs
  GPU 1 experts                    busy    0.02 s  47.1%      592 pairs   38.5 us per pair
  GPU 2 experts                    busy    0.02 s  43.3%      543 pairs   38.6 us per pair
  GPU 3 experts                    busy    0.02 s  33.0%      401 pairs   39.8 us per pair

all 40 layers, 30503 tokens: ms per prompt token
  wall                                   2.43
  CPU experts                            0.00
  issuing fronts                         0.12
  backs without the CPU experts          2.27
  die 0's own work                       2.25
  die 0 waiting for the CPU experts      0.00
  die 0 waiting for the other dies       0.17
  die 0 by group: attn.core 0.67  attn.out 0.47  attn.q 0.23  ffn.shared 0.21  hc 0.20  attn.indexer 0.15  ffn.router 0.10  engram 0.09  attn.compressor 0.04  ffn.dispatch 0.04  attn.kv 0.03  ffn.add 0.03
  GPU 0 experts (second stream)          0.36  (14.9% of the wall time)
  GPU 1 experts                          1.72  (70.5% of the wall time)
  GPU 2 experts                          1.77  (72.9% of the wall time)
  GPU 3 experts                          1.68  (69.3% of the wall time)
  the layers' spans cover 74.17 s of 76.72 s from the first layer's start to the last one's end
  the host waiting for loads between layers: 2.87 s (0.09 ms per token)
  GPU 1 prompt loads (host view)       3672 loads, 11.62 s in loads over 77.72 s (3.17 ms per load)
  GPU 2 prompt loads (host view)       3837 loads, 13.74 s in loads over 77.89 s (3.58 ms per load)
  GPU 3 prompt loads (host view)       4092 loads, 14.41 s in loads over 77.93 s (3.52 ms per load)
  pairs on the CPU: 0 of 3996978 (0.0%)
