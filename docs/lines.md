# Telling the ink models where the lines fall

**The public ink models decide every pixel from a window of 2 to 4 mm. Lines of Herculaneum handwriting are 5 to 7 mm
apart. So no model can know whether a dark spot lies on a line of writing or in the gap between two lines. The sheet
knows: the ink of the same line, to the left and to the right, shows where every line runs.**

`windvote refine` tells an ink map where the lines fall, and nothing else. It needs no labels, no training and no GPU,
and it takes about two seconds for a segment of 200 cm² at 0.1 mm.

```
python -m windvote lines  ink.tif --um 9.362              # are there lines?  pitch, slope and how sure, piece by piece
python -m windvote refine ink.tif better.tif --um 9.362   # the same map, told where the lines fall
python -m windvote refine ink.tif better.tif --um 9.362 --guide ink.tif other.tif third.tif
                                                          # the lines found on the mean of several maps of the sheet
```

![Before and after, on four scrolls](lines_before_after.png)

The four rows were chosen by a rule, not by eye: one model per scroll (Argus V3 on PHerc0841, new_canon on the other
three) and, among its maps on the segments never used to tune anything, the map and mask with the median gain with
`--guide` (the lower of the two middle ones); in it, the 25 × 40 mm with the most hand-labelled ink. The maps shown are
what `refine` writes. Under each map, its AUC over the whole mask of the segment.

## How

1. **Find the lines** (`lines.find`). A piece of the map, 5 cm square, is cut into upright strips 3 mm wide. In each
   strip the ink is summed along the rows. Where there is writing, the strips agree on a pattern that repeats at the
   pitch of the lines, and keep agreeing when they are slid by the slope of the lines. How sure that is comes from sliding
   every strip up or down at random, which keeps its strokes and takes only the lines away. One pitch is kept for the
   whole sheet, the one that most pieces agree on; the slope is every piece's own.
2. **Place every pixel between two lines** (`lines.field`). For every place, the phase of the lines (0 in the middle of a
   line, π in the middle of a gap) and how sure it is, from the ink of the same rows **more than 3 mm to its left and
   right only**. The place itself, and what any model saw around it, are left out: the field does not repeat the map.
3. **Tell the map** (`lines.refine`). The logit of the ink goes up by at most 0.30 in the middle of a line and down by at
   most 0.90 in the middle of a gap, less where the lines are less sure. Nothing is drawn or erased: a stroke that the
   model saw clearly in a gap stays, and where the map is 0 (no papyrus, or nothing predicted) it stays 0. An 8-bit map
   comes back 8-bit.

## Results

Every segment of the open data that has hand-drawn ink labels and published ink maps, with every one of those maps: 77
maps of 28 segments and 7 scrolls, from six models (Reader V3 and V4, Argus V3 and the hybrid model on 9 µm scans,
new_canon on 2.4 µm scans, mrg20736 on 1.1 µm scans). Each map, brought to 0.1 mm, is scored against the labels inside
the supervision mask and inside the validation mask, where the segment has them: 122 scores. Reproduce with
`python benchmarks/lines_on_labels.py cache/` after `pip install .` (about 3 minutes; the cache folder ends up with about
30 MB).

How it is scored, because it matters:

* What is scored is what `windvote refine` writes: 8-bit maps, as the published ones are.
* Many pixels of an 8-bit map share a value. The AUC gives tied pixels their average rank, and the average precision
  takes one threshold per distinct value, so no map gains from the order in which its pixels happen to be stored.
* The two masks overlap in 12 of the 13 segments that have both, and all maps of a segment are scored on the same
  labels. So the 122 scores are not 122 independent tests; the table by scroll below is the plainer view.

The settings (pieces of 5 cm, one pitch per sheet, weight 0.5) were chosen on 13 segments, *development* below. The other
15 segments were not used to choose any setting.

**Area under the ROC curve** (0.5 is chance)

| segments | mask | scores | before | refine | better | refine --guide | better | lines moved by half a pitch | worse |
|---|---|---|---|---|---|---|---|---|---|
| not used for tuning | supervision | 43 | 0.8275 | 0.8409 | 35 | **0.8488** | 37 | 0.7490 | 42 |
| not used for tuning | validation | 24 | 0.8382 | 0.8670 | 21 | **0.8762** | 21 | 0.7363 | 24 |
| development | supervision | 34 | 0.8166 | 0.8306 | 29 | 0.8316 | 32 | 0.7561 | 33 |
| development | validation | 21 | 0.8428 | 0.8582 | 19 | 0.8595 | 21 | 0.7814 | 21 |
| all | | 122 | 0.8292 | 0.8461 | 104 | 0.8513 | 111 | 0.7541 | 120 |

**Average precision**

| segments | mask | scores | before | refine | better | refine --guide | better |
|---|---|---|---|---|---|---|---|
| not used for tuning | supervision | 43 | 0.7403 | 0.7570 | 34 | 0.7655 | 36 |
| not used for tuning | validation | 24 | 0.3655 | 0.3875 | 21 | 0.3896 | 19 |
| development | supervision | 34 | 0.7434 | 0.7569 | 29 | 0.7583 | 30 |
| development | validation | 21 | 0.7316 | 0.7506 | 16 | 0.7518 | 17 |
| all | | 122 | 0.6659 | 0.6832 | 100 | 0.6872 | 102 |

*refine*: every map told where its own lines fall. *refine --guide*: the lines found once on the mean of all maps
published for the segment (one to six of them; the mean is taken at 0.1 mm, where each map has papyrus), then every map
told; still no labels. *Lines moved by half a pitch* is the control: the same nudge as `--guide` with the lines moved by
half their pitch, so that it pushes ink into the gaps. It makes 120 of the 122 scores worse; the other two are maps that
are 0 over their whole mask and stay at 0.5. So the gain comes from where the lines are and not from smoothing.

**By scroll** (every score of the scroll, both masks):

| scroll | scores | AUC before | refine | refine --guide | AP before | refine --guide |
|---|---|---|---|---|---|---|
| PHerc0009B | 10 | 0.9271 | 0.9459 | 0.9473 | 0.8309 | 0.8653 |
| PHerc0139 | 18 | 0.8083 | 0.8146 | 0.8179 | 0.7412 | 0.7526 |
| PHerc0500P2 | 2 | 0.9602 | 0.9624 | 0.9624 | 0.6687 | 0.6654 |
| PHerc0814 | 4 | 0.8642 | 0.8628 | 0.8713 | 0.8178 | 0.8272 |
| PHerc0841 | 30 | 0.8421 | 0.8681 | 0.8845 | 0.4431 | 0.4802 |
| PHerc1667 | 44 | 0.7954 | 0.8169 | 0.8175 | 0.6938 | 0.7134 |
| PHercParis4 | 14 | 0.8361 | 0.8389 | 0.8389 | 0.7974 | 0.8001 |

With `--guide` the mean AUC rises in all seven scrolls and the mean average precision in six (PHerc0500P2 falls by
0.003). With each map's own lines the mean AUC rises in six (PHerc0814 falls by 0.001). PHerc0841 and PHerc0500P2 have
no segment in development: on their 4 segments, 32 scores, the AUC goes from 0.8495 to 0.8740 with `refine` (better in
30) and to 0.8893 with `--guide` (better in all 32).

A map that is 0 over most of its mask cannot gain there, since 0 stays 0: 9 scores, AUC 0.5458 before and 0.5466 with
`--guide`. On the other 113 scores: 0.8518 → 0.8700 with `refine` (better in 99) and 0.8755 with `--guide` (better in
105).

**At full resolution.** `python benchmarks/lines_native.py cache/ PHerc0841` scores the published tif maps of the four
9 µm models at their own pixel of 9.4 µm, with the labels read at their closest level, again as `refine` writes them:
AUC 0.8327 → 0.8723 in the supervision masks (better in 11 of 12) and 0.8291 → 0.8679 in the validation masks (11 of
12); average precision 0.6930 → 0.7357 and 0.1609 → 0.1846. With `--guide` (the lines found on the mean of the four
maps): AUC 0.8807 and 0.8772, all 24 better.

## Limits

* These numbers say that the maps tell ink from bare papyrus better inside the labelled areas. They do not show that a
  letter can now be read that could not be read before.
* The tables above score the published previews brought to 0.1 mm; at full resolution only the 9 µm maps of PHerc0841
  were scored so far.
* It needs lines. Where a piece shows none (bare papyrus, a sheet that changes inside 5 cm) the field is unsure and the
  nudge falls to nothing; where lines bend within 5 cm it is weaker.
* A weak map can find the wrong lines on its own. The worst case is the hybrid map of PHerc0841 segment 20260220214732:
  with its own lines its AUC falls from 0.7075 to 0.5994 (supervision mask), with `--guide` it rises to 0.7671. Three
  scores fall by more than 0.02 with `refine` alone; with `--guide` no score falls by more than 0.0125 (new_canon maps of
  PHerc1667). When a segment has several maps, use `--guide`.
* It can make a model surer of ink that lies on a line but is not ink. It cannot make a letter that no model saw, and it
  fills in nothing where a map is 0.
* An earlier version also picked, among several maps of a segment, the one with the strongest lines. Scored on what
  `refine` writes and on the same pixels for every map, the pick did not do better than the plain mean of the maps, so it
  was taken out: `windvote lines` reads one map.
