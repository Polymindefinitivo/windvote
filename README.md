# windvote

**From the open data of a Herculaneum scroll to a flat, readable sheet. No annotations, no GPU.**

`windvote` computes the *winding number* of every point of a scroll: on which turn of the
spiral it lies. It then follows one turn after another, lays the whole sheet flat and pulls it
onto the papyrus. All of it runs on two CPU cores, in under two hours for a scroll like PHerc0332.

It writes the three things that the rest of the pipeline needs:

* a `tifxyz` mesh of the **whole** sheet (opens in VC3D),
* a surface volume around it, the input of the public ink models,
* winding constraints for the official spiral fit (`--winding-inference` store).

And it checks meshes that others made: it lists the places where they jump to another sheet. And it makes any ink
map clearer by telling it where the lines of writing fall ([below](#it-tells-the-ink-models-where-the-lines-are)).

| | |
|---|---|
| Official slice-line benchmark, PHerc0332 | 65.3 / 88.9 % within ¼ / ½ winding. The team's best published fit, made with annotations: 60.0 / 88.0 %. [scrollturns](https://github.com/NikhilGogu/scrollturns), on a GPU with the team's network of 18 December: 83.1 / 94.4 % |
| Points placed by hand, PHercParis4 | wrong count in 2.6 % of 5,960 pairs. The team's newest spiral, made with annotations: 5.8 % |
| Cost | 77 minutes on two CPU cores for all of PHerc0332. No GPU, no annotations |
| Public ink maps told where the lines fall: 77 maps of 28 segments, 122 scores on hand labels | AUC 0.8292 → 0.8513, better in 111 of 122 (`refine --guide`). No labels, no training, no GPU |

## It ends in letters

**PHercParis4 (Scroll 1, the scroll of the 2023 Grand Prize)**, 12 cm of the unrolled sheet. Nobody drew,
corrected or chose anything on the way from the public maps to this sheet, and nothing in windvote was ever tuned on this
scroll. The spiral of the team, fitted with many annotations, shows the same text at the same points.

![The same text on the windvote sheet and on the spiral of the team](docs/ink_paris4.png)

It is part of one sheet of 7.33 m × 27 mm without a cut: all 100 windings of this stretch of the scroll, about a hundred columns
of text in a row, from the outside in, down to the blank papyrus at the core.

![7.33 metres of Scroll 1 in one piece, about a hundred columns of text](docs/ink_paris4_strip.png)

For 77 cm, in the middle of it, we compared the sheet with the published segments w028–w045: 98.6 % of its points lie within 77 µm
of them.

The ink is not ours. On our sheet it is the team's public 3D ink map, read with `render --ink`. The lower half of the first
picture is the ink image published with the team's spiral of July 2026.

**PHerc1667**, 46 × 27 mm. Here, too, the published segment shows the same letters at the same points.

![The same letters on the windvote sheet and on the published segment](docs/ink_1667.png)

The ink model is not ours: it is [Reader V4](https://github.com/DomRusso2/reader-v4) by Domenico
Russo. Segment w030 was not among its training segments. The right sixth of the picture also lies
on segment w029, which was.

## It tells the ink models where the lines are

The public ink models judge every pixel from a window of 2 to 4 mm, so they cannot know whether a dark spot lies on a line
of writing or between two lines, which are 5 to 7 mm apart. `windvote refine` finds the lines from the ink of the same rows
further to the left and right, and nudges the map: a little up in the lines, down in the gaps. No labels, no training, no GPU.

```
python -m windvote refine ink.tif better.tif --um 9.362 [--guide ink.tif other_model.tif ...]
```

On every published map of every segment with hand labels (77 maps of 28 segments and 7 scrolls, 6 models), scored in the
supervision and validation masks (122 scores; the two masks overlap), the AUC of what `refine` writes rises from 0.8292 to
0.8461, better in 104 of 122; with the lines found on the mean of all maps of the segment (`--guide`), to 0.8513, better
in 111. On PHerc0841 and PHerc0500P2, which no setting was chosen on: 0.8495 → 0.8893, better in 32 of 32.
With the lines moved by half a pitch, the same nudge makes 120 of the 122 scores worse. Better ranked pixels are not yet
read letters. [How it works, every number, and the limits](docs/lines.md).

![Before and after, on four scrolls](docs/lines_before_after.png)

## It says whether there is Greek on a map

`windvote letters` reads an ink map with a reader that was never shown a word of Greek. It learned from lines of capitals that a
computer drew in random order. So if the letters it reports follow each other the way Greek letters do, the Greek was on the
papyrus. No labels, no GPU, a few seconds for a segment.

```
python -m windvote letters ink.jpg --um 19.2 --picture read.png --find πορφύρας
```

On all 911 published ink maps of 13 scrolls it finds Greek (z > 5) on 58, and on none of the 1,761 controls: the same maps in a
mirror, upside down or flipped. On 502 letters with a published transcription it errs in 35 %, a second reader that has seen Greek in 30 %.
The same number says, without any transcription, which of two maps of a segment can be read better; and `--find` looks for a word:
it finds πορφύρας, the first word ever read inside a closed scroll, on all four maps that show the place.
[How it works, every number, and the limits](docs/letters.md).

## It follows the sheet

PHerc0332 (Scroll 3) cut at one height. The blue curve is the whole sheet, 56 turns, as one line.
The orange lines were drawn by hand for the official benchmark.

![The sheet of PHerc0332 seen edge-on](docs/slice_0332.png)

## Results

**PHerc0332, official slice-line benchmark** (51 hand-drawn lines, 152,139 points), scored with
the unmodified official code. A point counts when it lies within ¼ or ½ winding of its line.

| | within ¼ | within ½ | sheet jumps per 1000 | hand annotations | time |
|---|---|---|---|---|---|
| Best published fit with annotations (FR20) | 60.0 % | 88.0 % | 1.06–1.12 | tracks, patches, fibres | ~5 h GPU |
| Best published fit without annotations (windcon) | 57.0 % | 85.2 % | 1.20 | none | 3.7–6.7 h GPU |
| [scrollturns](https://github.com/NikhilGogu/scrollturns) (25 December 2026, its author's figures) | 83.1 % | 94.4 % | 7.3 | none | ~1 h GPU and ~1 h CPU |
| **windvote**, whole scroll (92 mm) as one problem | **65.3 %** | **88.9 %** | **0.62** | **none** | **77 min, 2 CPU cores** |
| windvote, only the 28 mm that hold the lines | 64.6 % | 88.1 % | 0.70 | none | 23 min, 2 CPU cores |
| windvote without fibre maps (all that the Grand Prize scrolls have) | 59.4 % | 84.4 % | | none | |

scrollturns reads the scan with the team's *winding surface model v3*, published on 18 December, which tells pressed sheets
apart far better than the maps that windvote starts from. With a graphics card, use it. windvote is for machines without one,
and it jumps ten times less often.

Part of windvote was tuned on these lines (see Limits). PHerc0139 below was never used for tuning.

**Side by side with the best published fit.** The same crops of the scan, 1.9 mm wide, chosen by rule:
the longest stretch where only one of the two is on the wrong sheet, and the longest where both are
right. All 51 lines, point by point, are [here](docs/compare_lines.png).

![The same crops with the sheet found by FR20 and by windvote](docs/compare_zoom.png)

The two fail at different places: where FR20 is on the wrong sheet, windvote is right in 59 % of the
points, and the other way round in 56 %. So one can check the other.

**PHerc1667, whole scroll against the published expert mesh** of 30 consecutive windings. Axis and
rolling sense were found automatically; the scroll has no published axis.

| | exactly the right winding | at most one off |
|---|---|---|
| points on papyrus, slices 512–640 | 93.8 % | 99.1 % |
| all points, holes included, whole scroll | 77.0 % | 87.6 % |

From segment w011 to segment w034 the count is exact: 23 windings.

**PHerc0139, a scroll that was never used to choose anything**, 4.9 mm against 37 windings that the team
traced: 79.0 % of the points get exactly the right winding and 99.1 % are at most one off.

**Whole sheets.** PHerc0332 becomes one mesh of 2.2 m × 74 mm:

![PHerc0332 unrolled](docs/unrolled_0332.png)

PHerc1667 becomes one mesh of 1.1 m × 89 mm ([picture](docs/unrolled_1667.png)). A 6.6 mm slab of
PHerc0800, one of the 2027 Grand Prize scrolls, becomes 5.5 m, 77 turns
([picture](docs/unrolled_0800.png)); there is no ground truth for that scroll.

**PHercParis4 (Scroll 1), never used to choose anything.** The team's annotators placed points by hand on one sheet
after another and numbered them. windvote had never seen them. In two stretches of 2.5 and 27 mm (9 and 93 minutes)
we compared how many windings lie between two points: as the annotators count them, in windvote, and in the team's newest spiral fit
(September 2026, made with annotations).

| windings between the two points | pairs | windvote, same count | team's spiral, same count |
|---|---|---|---|
| 1 | 570 | 98.2 % | 96.0 % |
| 2–10 | 2,804 | 96.6 % | 91.2 % |
| 11–40 | 2,465 | 98.1 % | 97.1 % |
| only the outer half (outside of winding 64), 1–10 | 564 | 83.7 % | 60.8 % |

The points are a month newer than that spiral, so some of them may have been placed where it went wrong. Inside of winding 64 both are
nearly perfect. Outside of it, where the sheets are pressed together, neither is, but the spiral misses more than twice as often.

## A second opinion on any mesh

A mesh should stay on one sheet. `check` compares it with the winding field and lists the places where one of the two
changes sheet, as a point collection for VC3D. Here are the first eight places that it lists for a slab of the
team's newest spiral fit of PHercParis4 (September 2026). The scan is straightened along the mesh, so a mesh that
stays on its sheet would show a straight sheet.

![Places where the published mesh goes from one sheet to the next](docs/check_paris4.png)

In a stretch of 27 mm it finds 6 jumps in windings 28 to 45 of that spiral, and 102 in windings 46 to 84. We looked at
the 16 surest places in the scan: at 11 the mesh visibly goes through a gap to the next sheet, at 5 we cannot tell.
The [surest hundred](examples/paris4_generation19_places.json) are in the format and the coordinates of the team's own
`relative_windings.json`, so an annotator can go through them one by one.

How these numbers were obtained, and where the method fails: [REPORT.md](REPORT.md).

## How it works

1. **Phase.** The `cos` map oscillates once per winding. Reading it along the sheet normal
   gives each cell its position between two sheets, but not *which* sheets.
2. **Patches.** Neighbouring cells whose phases agree are joined, most reliable links first,
   into patches of at most 1000 cells. Inside a patch one integer is unknown.
3. **Votes.** Every link between two patches votes for the difference of their integers. So
   does every papyrus fibre: a fibre never leaves its sheet, so all of its points must get
   the same winding, however far apart they are.
4. **Exact solution.** The integers minimise the total weight of outvoted votes. This is a
   convex integer problem; it is reduced without loss and solved to the global optimum with
   minimum cuts, for the whole scroll at once.
5. **Polish and repeat.** A robust smoother, stiff along the sheet and soft across it, removes
   the isolated cells that voted wrongly. The solved field knows the direction and spacing of the
   sheets better than the maps did, so phases are measured again with it, twice. A last touch lets
   it follow the small waves of the papyrus.
6. **Unroll.** One value of the winding number is followed through all turns and laid flat with
   true lengths. Then every point looks for the papyrus along its normal and neighbours have to
   agree, as in stereo vision. This puts the mesh onto the papyrus itself.

## Use

```bash
pip install .            # needs a C++17 compiler; the kernels are built on first use
python -m windvote solve  PHerc0332 out/                      # maps are streamed from the open data
python -m windvote unroll out/winding.npz out/sheet           # tifxyz mesh, opens in VC3D
python -m windvote settle PHerc0332 out/sheet out/fine        # pulls the mesh onto the papyrus itself
python -m windvote layers PHerc0332 out/fine out/layers.zarr  # 21 layers around it, input of the ink models
python -m windvote render PHerc0332 out/fine out/sheet.png    # quick look at the unrolled scan
python -m windvote render PHercParis4 out/fine out/ink.png --voxel 2 --ink  # the public 3D ink map on the sheet, if there is one
python -m windvote rays   out/winding.npz out/rays            # store for the spiral fit
python -m windvote check  out/winding.npz mesh/ out/check     # where does any tifxyz mesh change sheet?
python -m windvote read   PHerc0332 out/fine out/ink --model argus-v3.pth reader-v4.pth --zoom 2  # ink on the whole sheet
python -m windvote lines  ink.tif --um 9.362                  # are there lines of writing on an ink map?
python -m windvote refine ink.tif better.tif --um 9.362 --guide ink.tif other.tif  # tell an ink map where the lines fall
python -m pytest tests                                        # synthetic scroll with known truth
```

`--slices Z0 Z1` solves a stretch, in cells of 8 fit voxels (75–77 µm). An interrupted run
carries on where it stopped. Fibre maps are used when the scroll has them, predicted sheet
surfaces otherwise. Axis (when none is published) and rolling sense are found out from the
maps; `--axis` and `--sense` override them. Every point gets a confidence, and
`rays --best 0.5` writes constraints for the surest half only. 8 GB of memory are enough.
`read` needs PyTorch (`pip install ".[read]"`) and the checkpoint of one or more of the public 9 µm ink models (ink_9um,
[Reader V3](https://github.com/DomRusso2/reader-v3) and [V4](https://github.com/DomRusso2/reader-v4), Argus V3); without a GPU
it takes about 6 seconds per square centimetre and model on two cores, 24 with `--zoom 2`, which small handwriting
needs. It carries on after an interruption.
Tested with Python 3.10 and 3.13; the newest fibre maps (PHerc1667, for one) need 3.12 or newer, because their codec does.

## Limits

* **Counts are often right, not always.** On the 51 lines of PHerc0332 the field counts exactly one
  winding between neighbouring turns in 86 % of the places, in 93 % where its confidence is highest
  (upper fifth), and exactly two between every second turn in 76 %.
* **The count from the centre drifts where the sheet is torn.** On PHerc0332 about four of 61
  windings are lost in the outer part, on PHerc1667 up to three of 30 (REPORT.md, section 4).
* **The outer half of PHercParis4 is not solved.** Outside of winding 64 the count between points six to ten windings
  apart is right in 75 % of the pairs only (37 % in the team's spiral).
* **Holes and loose flakes.** The mesh is one sheet. Pieces that broke off are not on it, and
  `settle` leaves it empty where it finds no papyrus.
* **What was tuned on what.** The method was chosen on PHerc0332 (33 of the 51 lines) and on
  slices 512–640 of PHerc1667. Eighteen lines of PHerc0332 were kept closed and opened once; the
  version of that day scored 63.9 / 89.0 % on them and 62.8 / 88.3 % on all. The last touch was
  added later and tuned on all 51 lines, so no line is unseen any more.
* **Speed** was measured on one machine only (2 cores, 8 GB).
* **`refine` needs lines of writing**, helps little where a map is already near perfect and fills in nothing where a map
  is empty. A weak map can find the wrong lines on its own: with several maps, use `--guide`. See [docs/lines.md](docs/lines.md).

## Who made this

[Polymindefinitivo](https://github.com/Polymindefinitivo), with an AI assistant (Claude) that wrote most of the
code and ran the experiments. Questions and reports of scrolls where it fails are welcome in the issues.

## Licence

MIT. The maps and scans belong to the Vesuvius Challenge open data and have their own licences.
`windvote/greek.npz` holds letter counts made from Greek texts of the
[Perseus Digital Library](https://github.com/PerseusDL/canonical-greekLit) and is, like them, under CC BY-SA 4.0.
