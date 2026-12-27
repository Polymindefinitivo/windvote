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
                                                          # the lines found on the mean of several maps of the sheet: better
```

![Before and after, on four scrolls](lines_before_after.png)

The four rows were chosen by a rule, not by eye: per scroll, the map and mask with the median gain (with the lines of all
maps) among the segments that were never used to tune anything (the lower of the two middle ones), and in it the 25 × 40 mm
with the most hand-labelled ink. Under each map, its AUC over the whole mask of the segment.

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
   model saw clearly in a gap stays.

## Results

Every segment of the open data that has hand-drawn ink labels and published ink maps, with every one of those maps: 28 segments of 7 scrolls,
six models (Reader V3 and V4, Argus V3 and the hybrid model on 9 µm scans, new_canon on 2.4 µm scans, mrg20736 on
1.1 µm scans). Each map, brought to 0.1 mm, is scored against the labels inside the supervision mask and inside the
validation mask. Reproduce with `python benchmarks/lines_on_labels.py cache/` after `pip install .` (about 3 minutes; the cache folder ends up with about 30 MB).

The settings (pieces of 5 cm, one pitch per sheet, weight 0.5) were chosen on 13 segments, *development* below. The other
15 segments were not used to choose any setting.

| segments | mask | maps | AUC before | AUC after | better | AP before | AP after | better | lines of all maps: AUC | better | lines moved by half a pitch: AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| never used for tuning | supervision | 43 | 0.826 | 0.843 | 37 | 0.744 | 0.760 | 33 | **0.860** | 41 | 0.764 |
| never used for tuning | validation | 24 | 0.837 | 0.865 | 21 | 0.367 | 0.387 | 21 | **0.877** | 22 | 0.758 |
| development | supervision | 34 | 0.818 | 0.840 | 32 | 0.746 | 0.766 | 30 | 0.857 | 34 | 0.751 |
| development | validation | 21 | 0.842 | 0.871 | 18 | 0.736 | 0.759 | 18 | 0.887 | 21 | 0.776 |

*After*: every map told where its own lines fall. *Lines of all maps*: the lines found once on the mean of all maps
published for the segment (one to six of them, `--guide`; the mean is taken at 0.1 mm, where each map has papyrus), then
every map told; still no labels. In all, the area under
the ROC curve rises in 108 of 122 maps with their own lines (0.829 → 0.851) and in 118 with the lines of all maps
(→ 0.867); the average precision in 102 and 111 (0.669 → 0.688 and 0.697). The last column is the
control: the same nudge with the lines moved by half their pitch, so that it pushes ink into the gaps. It makes 117 of the
122 maps worse than they were (AUC 0.761 on average, against 0.829 before), so the gain comes from where the lines are and
not from smoothing. Three of the five exceptions are maps that were close to chance already (AUC 0.46 to 0.61).

By model, on the segments never used for tuning:

| model | scan | maps | AUC before | AUC after | lines of all maps |
|---|---|---|---|---|---|
| Argus V3 | 9.4 µm | 6 | 0.865 | 0.891 | 0.892 |
| Reader V3 | 9.4 µm | 6 | 0.852 | 0.891 | 0.892 |
| Reader V4 | 9.4 µm | 6 | 0.844 | 0.884 | 0.886 |
| hybrid 3D/2D | 9.4 µm | 6 | 0.731 | 0.785 | 0.823 |
| new_canon | 2.4 µm | 26 | 0.919 | 0.927 | 0.928 |
| mrg20736 | 1.1 µm | 17 | 0.704 | 0.719 | 0.761 |

The weaker the model, the more it gains, and a weak map gains most from the lines of the others. On PHerc0841, none of
whose segments was used to choose a setting, all five maps of all three segments: AUC 0.841 → 0.876 with their own lines
(better in 29 of 30) and 0.884 with the lines of all maps.

## Which map to read?

When several models have read a segment, `windvote lines` with all their maps says which one shows its lines best:

```
python -m windvote lines reader-v4.tif argus-v3.tif reader-v3.tif hybrid.tif --um 9.362
```

On the public labels, the map with the strongest lines is usually the most accurate one. Taking it, without looking at any
label, and telling it the lines of all maps (`refine --guide`) gives an AUC of 0.911 on the 18 masks of segments with
several maps that were not used for tuning, against 0.824 for a map taken at random and 0.927 for the best map told the
same lines; it is the best map in 11 of the 18 (0.931, 0.824 and 0.932, and 14 of 18, on the development segments).

**At full resolution.** `python benchmarks/lines_native.py cache/ PHerc0841` scores the published tif maps of the four 9 µm
models at their own pixel of 9.4 µm, with the labels read at their closest level: AUC 0.832 → 0.872 in the supervision masks
(better in 11 of 12 maps) and 0.828 → 0.868 in the validation masks (12 of 12); average precision 0.696 → 0.738 and
0.163 → 0.185. With the lines found on the mean of the four maps: 0.881 and 0.877, all 24 better. The gain is larger
than on the previews.

## Limits

* The tables above score the published previews brought to 0.1 mm; at full resolution only the 9 µm maps of PHerc0841
  were scored so far.
* It needs lines. Where a piece shows none (bare papyrus, a sheet that changes inside 5 cm) the field is unsure and the
  nudge falls to nothing; where lines bend within 5 cm it is weaker.
* It can make a model surer of ink that lies on a line but is not ink. It cannot make a letter that no model saw.
* The worst cases are mrg20736 maps of PHerc1667 and PHerc0139 (AUC down by up to 0.035 with their own lines). These
  maps are empty over a large part of the papyrus; with the lines of all maps, every mrg20736 map on the segments not
  used for tuning gains.
