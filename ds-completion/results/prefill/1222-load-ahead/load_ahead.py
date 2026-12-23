#!/usr/bin/env python3
"""Step 368: what would a prompt gain if its loads ran further ahead than one layer, and where would the slots come from?
A model, not a run:  python3 results/prefill/1222-load-ahead/load_ahead.py  (from ds-completion/)

The model: the loads of all layers go one after another, in the layers' order. A load waits for a free slot; a layer
starts when the one before has ended and its own loads are in, and its slots are free again when it ends. The layers'
own times are the traced ones (../1222-upper-loads/layers.tsv). A layer loads every expert that is not on GPUs 1-3: 384
less the placement's there (its best ON_DIES less the LENT, less the share of GPU 0).
More slots:
  free memory  slots nobody uses
  borrowed     each one more takes an expert from GPUs 1-3, which its layer then has to load
  reused       when a layer has ended, the slots of its own experts on GPUs 1-3 can be used as well (at most CAP of
               them); they cost no load in the prompt, but their experts have to come back after it
"""
import heapq
import os

ON_DIES, HOME, LENT = 6496, 1228, 768                                # the plain settings: experts on the GPUs, on GPU 0; the slots borrowed
LOAD = {'plain-30k': 0.305, 'plain-6k': 0.305, 'huge-30k': 0.212}   # s per layer that waits, traced (step 364)
BACK = 0.9 / 768                                                    # s per expert loaded back after the prompt (step 352)

rank = [tuple(map(int, line.split()[:2])) for line in open('placements/study30.txt') if line.strip() and line[0] != '#']
kept = [0] * 40
for layer, _ in rank[:ON_DIES - LENT]:
    kept[layer] += 1
kept = [n * (1 - HOME / (ON_DIES - LENT)) for n in kept]  # on GPUs 1-3
PER = 384 - sum(kept[22:]) / 18                           # loads of a layer that waits


def model(run, load, free=0, borrow=LENT, cap=0):
    """the end of layer 39, the wait after layer 21, the slots of finished layers that were used"""
    t_load = load / PER
    slots = [(0.0, 0, i) for i in range(borrow + free)]  # (free from, 1: a finished layer's, a number)
    heapq.heapify(slots)
    n_ids, given, used = len(slots), 0, set()
    loaded = end = upper = 0.0
    for L in range(40):
        taken = []
        for _ in range(round(384 - kept[L] + (borrow - LENT) / 40)):
            free_from, reused, i = heapq.heappop(slots)
            loaded = max(loaded, free_from) + t_load
            taken.append((reused, i))
            if reused:
                used.add(i)
        wait = max(0.0, loaded - end)
        upper += wait if L > 21 else 0
        end += wait + run[L]
        for reused, i in taken:
            heapq.heappush(slots, (end, reused, i))
        for _ in range(min(round(kept[L]), cap - given)):
            heapq.heappush(slots, (end, 1, n_ids))
            n_ids, given = n_ids + 1, given + 1
    return end, upper, len(used)


rows = [r.split() for r in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../1222-upper-loads/layers.tsv')) if r[0] != '#'][1:]
print(f'# loads of a prompt in the model: {sum(384 - k for k in kept):.0f} (measured: 10833)')
for name, load in LOAD.items():
    start, run = ([float(r[c]) for r in rows if r[0] == name] for c in (2, 3))
    traced = sum(max(0, start[L] - start[L - 1] - run[L - 1]) for L in range(22, 40))
    today, upper, _ = model(run, load)
    print(f'\n== {name}: the wait after layer 21 is {traced:.2f} s traced, {upper:.2f} in the model')
    print(f'{"slots":44s} {"s saved":>8s} {"wait after 21":>14s} {"to load back":>13s} {"that takes, s":>14s}')
    for label, how in [('72 more, from free memory (0.75 -> 0.3 GB)', {'free': 72}),
                       ('1,024 borrowed', {'borrow': 1024}), ('1,536 borrowed', {'borrow': 1536}),
                       ('2,304 borrowed', {'borrow': 2304}), ('3,072 borrowed', {'borrow': 3072}),
                       ('768, and 384 of finished layers', {'cap': 384}), ('768, and 768 of finished layers', {'cap': 768}),
                       ('768, and 1,536 of finished layers', {'cap': 1536}), ('768, and all of finished layers', {'cap': 10**6})]:
        end, upper, used = model(run, load, **how)
        back = used + how.get('borrow', LENT)
        print(f'{label:44s} {today - end:8.2f} {upper:14.2f} {back:13d} {back * BACK:14.2f}')
