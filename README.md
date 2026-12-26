# windvote

**From the open data of a Herculaneum scroll to a flat, readable sheet. No annotations, no GPU.**

`windvote` computes the *winding number* of every point of a scroll: on which turn of the
spiral it lies. It then follows one turn after another, lays the whole sheet flat and pulls it
onto the papyrus. All of it runs on two CPU cores, in under two hours for a scroll like PHerc0332.

It writes the three things that the rest of the pipeline needs:

* a `tifxyz` mesh of the **whole** sheet (opens in VC3D),
* a surface volume around it, the input of the public ink models,
* winding constraints for the official spiral fit (`--winding-inference` store).

And it checks meshes that others made: it lists the places where they jump to another sheet.

## It ends in letters

PHerc1667, 46 × 27 mm of the unrolled sheet. Nobody drew, corrected or chose anything on the way
from the public maps to this sheet. The published segment shows the same letters at the same
points of the scroll.

![The same letters on the windvote sheet and on the published segment](docs/ink_1667.png)

The ink model is not ours: it is [Reader V4](https://github.com/DomRusso2/reader-v4) by Domenico
Russo. Segment w030 was not among its training segments. The right sixth of the picture also lies
on segment w029, which was.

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
| **windvote**, whole scroll (92 mm) as one problem | **65.3 %** | **88.9 %** | **0.62** | **none** | **77 min, 2 CPU cores** |
| windvote, only the 28 mm that hold the lines | 64.6 % | 88.1 % | 0.70 | none | 23 min, 2 CPU cores |
| windvote without fibre maps (all that the Grand Prize scrolls have) | 59.4 % | 84.4 % | | none | |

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
after another and numbered them. windvote had never seen them. In a slab of 2.5 mm, solved in 9 minutes, it counts
the same number of windings between two points on neighbouring sheets in 98.7 % of 149 pairs, and between points 11
to 40 windings apart in 99.4 % of 792 pairs.

## A second opinion on any mesh

A mesh should stay on one sheet. `check` compares it with the winding field and lists the places where one of the two
changes sheet, as a point collection for VC3D. Here are the first eight places that it lists for a slab of the
team's newest spiral fit of PHercParis4 (September 2026). The scan is straightened along the mesh, so a mesh that
stays on its sheet would show a straight sheet.

![Places where the published mesh goes from one sheet to the next](docs/check_paris4.png)

On ten windings of the team's July spiral, whose published ink image shows unbroken columns of text, it lists nothing.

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
python -m windvote rays   out/winding.npz out/rays            # store for the spiral fit
python -m windvote check  out/winding.npz mesh/ out/check     # where does any tifxyz mesh change sheet?
python -m pytest tests                                        # synthetic scroll with known truth
```

`--slices Z0 Z1` solves a stretch, in cells of 8 fit voxels (75–77 µm). An interrupted run
carries on where it stopped. Fibre maps are used when the scroll has them, predicted sheet
surfaces otherwise. Axis (when none is published) and rolling sense are found out from the
maps; `--axis` and `--sense` override them. Every point gets a confidence, and
`rays --best 0.5` writes constraints for the surest half only. 8 GB of memory are enough.

## Limits

* **Counts are often right, not always.** On the 51 lines of PHerc0332 the field counts exactly one
  winding between neighbouring turns in 86 % of the places, in 93 % where its confidence is highest
  (upper fifth), and exactly two between every second turn in 76 %.
* **The count from the centre drifts where the sheet is torn.** On PHerc0332 about four of 61
  windings are lost in the outer part, on PHerc1667 up to three of 30 (REPORT.md, section 4).
* **Holes and loose flakes.** The mesh is one sheet. Pieces that broke off are not on it, and
  `settle` leaves it empty where it finds no papyrus.
* **What was tuned on what.** The method was chosen on PHerc0332 (33 of the 51 lines) and on
  slices 512–640 of PHerc1667. Eighteen lines of PHerc0332 were kept closed and opened once; the
  version of that day scored 63.9 / 89.0 % on them and 62.8 / 88.3 % on all. The last touch was
  added later and tuned on all 51 lines, so no line is unseen any more.
* **Speed** was measured on one machine only (2 cores, 8 GB).

## Who made this

[Polymindefinitivo](https://github.com/Polymindefinitivo), with an AI assistant (Claude) that wrote most of the
code and ran the experiments. Questions and reports of scrolls where it fails are welcome in the issues.

## Licence

MIT. The maps and scans belong to the Vesuvius Challenge open data and have their own licences.
