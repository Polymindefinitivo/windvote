# windvote: how it works, what it scores, where it fails

## 1. The problem

A winding constraint says how many turns of the spiral lie between two points. The hard part
is not measuring the *fraction* of a turn (the public `cos` map shows it) but the *integer*:
sheets touch, tear and delaminate, and every wrong integer moves a piece of text to another
column. We treat the integers as unknowns of one optimisation problem and solve it exactly.

## 2. Method

All lengths are in *fit voxels* (9.4–9.6 µm). The field lives on cells of 8 fit voxels.

**Field.** The winding number W is constant along a sheet and grows by one per turn. With θ
the angle around the scroll axis and χ = ±1 the rolling sense, u = W + χθ/2π has no seam, so
u is what we solve for. Expected steps between neighbouring cells come from the normals and
density of the `lasagna` maps.

**Orientation.** The maps store normals without a sign. Cells whose normal points clearly
away from the axis are seeds; the sign spreads to the most similar neighbour first.

**Phase.** The `cos` map is read along the normal over ±1 winding and demodulated with a Hann
window. The angle of the result is the fraction of W at the cell centre; its amplitude is a
confidence.

**Patches.** Links between neighbouring cells are sorted by reliability (amplitude, misfit of
the phase step, and how much of a winding the link crosses). Cells are joined in that order
into patches of at most 1000 cells. Inside a patch the field is known up to one integer.

**Votes.** Each link between two patches votes for an integer difference. So do tracks: a
papyrus fibre never leaves its sheet, so two points of one fibre have the same W however far
apart they are. Fibres are followed in the public fibre maps with a small tracer; scrolls
without fibre maps use the same tracer on the predicted sheet surfaces. A track votes at
distances of 0.17 to 11 mm, with weight 40.

**Exact solution.** The integers m minimise Σ w |m_b − m_a − k|. The problem is first reduced
without loss: if the votes between two patches outweigh all other votes of one of them, some
optimal solution honours them, and the two patches are merged. What remains is solved with
moves "raise any subset of patches by d", each a minimum cut. The function is L♮-convex, so
when no unit move helps, the solution is a global optimum. On random instances the result
agrees with brute force and with an independent max-flow library.

**One count per scroll.** The scroll is cut into slabs only to save memory. Touching slices
vote on each other, tracks that cross a cut vote across it, and all patches of the scroll
(637,744 for PHerc0332) enter one problem.

**Polish.** Four rounds of reweighted least squares with a Cauchy loss. The smoother is
stiff along the sheet (4) and soft across it (0.1), so a cell that voted wrongly is overruled
by its own sheet, not by the neighbouring one.

**Repeat.** The solved field knows direction and spacing better than the maps, so phases,
patches and votes are measured again with it: two more passes.

**Last touch.** Now the integers are settled, but the field is smoother than the papyrus, which waves
by up to half a winding within a millimetre. So each cell fits its own phase again within only
±0.4 winding, and the tracks on the predicted surfaces show where the sheet runs in detail: along a
track the winding number has to be constant, and the median over ±1.8 mm of the track tells which integer
it is. The field is then moved to agree with both. On PHerc0332 this raises the share of points
within ¼ winding from 61 to 64 %.

**Unrolling.** The field is first continued smoothly into cracks and holes. The level set
W = integer is then followed through one slice from end to end (nine slices are tried, on a copy of the field
without its ripples; the longest walk wins), extended up and down along the sheet, laid flat with least-squares natural coordinates, and pulled back onto the level set.
Points that fall in a hole are left empty, so the mesh keeps the right distances behind it.
Columns run from the outside to the centre and rows down the page. Writing on the inner face
then reads the right way round; we checked this on published segments of PHerc. Paris 4 and
PHerc. 139, which are rolled in opposite senses.

**Settling.** The field is smooth on the scale of a cell (77 µm); the sheet waves and frays
inside it, and the mesh runs up to 50 µm beside it (p5–p95 ±4.5 fit voxels on PHerc0332). Ink
models do not forgive that. So every node of a grid of 10 fit voxels looks along its normal for the
brightest band within ±8 voxels, and neighbouring nodes have to agree (semi-global matching, as in
stereo vision). Where there is next to no papyrus within a millimetre, the mesh is cut away. Test with a published mesh of PHerc0139 (w043) that we first bent by ±4 voxels:

| mean brightness of the layers | at the sheet | in the gap beside it |
|---|---|---|
| published mesh | 107 | 66 |
| the same, bent on purpose | 95 | 71 |
| bent, then settled | 120 | 65 |

**Axis.** Seven of the thirteen Grand Prize scrolls have a published axis. For the others it is
found from the maps: with a guess of the centre each normal gets a sign, integrating the maps
over a slice gives a bowl, and its bottom is the next guess. On PHerc0332 the result lies
0.40 mm (median) from the published axis.

## 3. Results

### PHerc0332, official slice lines

Scored with the unmodified official evaluation code; every one of the 152,139 points counts.

| | within ¼ | within ½ | jumps per 1000 |
|---|---|---|---|
| FR20, best published fit with annotations | 60.04 | 88.03 | 1.06–1.12 |
| windcon, best published fit without annotations | 57.01 | 85.15 | 1.20 |
| **windvote, whole scroll (92 mm) in one problem** | **65.27** | **88.94** | **0.62** |
| windvote, 28 mm stretch that holds the lines | 64.57 | 88.15 | 0.70 |
| windvote, 28 mm stretch, predicted surfaces instead of fibre maps | 59.4 | 84.4 | |

How the number was obtained: 33 of the 51 lines were used during development. 18 were kept
closed, the settings were written down and hashed, and then the 18 were opened once: 63.9 /
89.0. (23 had been set aside at first; five of them were seen by mistake and were moved to
the development set.) All 51 together gave 62.8 / 88.3 that day. Two things came later: threads vote
across the cuts between slabs, and the last touch of section 2, which was tuned on all 51 lines.
Since then no line of this scroll is unseen.

### PHerc0332, side by side with the published fit

We evaluated the published FR20 checkpoint (seed 1) with the team's own code at the same 152,139 points; it gives
59.97 / 88.01 and 1.07 jumps per 1000 here, as published. [This picture](docs/compare_lines.png) shows
both methods on all 51 lines, [this one](docs/compare_zoom.png) three crops of the scan.

| share of the points on the wrong sheet (½ winding or more) | |
|---|---|
| FR20 | 12.0 % |
| windvote | 11.1 % |
| both | 4.9 % |

The confidence that windvote gives to every point tells good places from bad ones. The points of the 51 lines,
split into fifths by it:

| | least sure fifth | | | | surest fifth |
|---|---|---|---|---|---|
| windvote on the right sheet | 76.5 % | 85.4 % | 90.8 % | 94.1 % | 97.9 % |
| FR20 on the right sheet, same points | 79.0 % | 84.2 % | 88.1 % | 92.6 % | 96.1 % |
| the two disagree | 24.7 % | 17.2 % | 12.3 % | 8.2 % | 4.1 % |
| where they disagree, windvote is right | 45 % | 53 % | 61 % | 59 % | 72 % |

### PHerc0332, hand fibres with absolute winding numbers

The second official benchmark asks for the exact number of each winding, counted from the centre, with
one constant for the whole scroll. Here windvote is **worse** than the annotated fit, which is trained
on 172 of these fibres.

| 22 held-out fibres, 3,522 points | off, mean over fibres | right, all points |
|---|---|---|
| FR20, best published fit with annotations | 17.3–18.0 % | 83 % |
| windcon, best published fit without annotations (two seeds, their README) | | 55 and 41 % |
| windvote, whole scroll, no annotations | 65.7 % | 44 % |

The errors are not scattered. This is our count minus the numbered fibres (all 194 of them, medians),
for windings from the centre outwards and slices from the bottom up:

| slices | 1–6 | 7–12 | 13–17 | 18–22 | 23–27 | 28–32 | 33–37 | 38–42 | 43–46 | 47–49 | 50–52 | 53–55 | 56–58 | 59–61 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 80–160 | | 0 | +1 | +1 | +1 | +1 | +1 | 0 | 0 | −2 | −2 | −2 | | −3 |
| 160–240 | 0 | 0 | +1 | +1 | +1 | 0 | 0 | 0 | −1 | −1 | −2 | −2 | −3 | −3 |
| 240–640 | 0 | 0 | +1 | +1 | 0 | 0 | 0 | 0 | −1 | −2 | −2 | −2 | −3 | −3 to −4 |
| 640–880 | | +1 | +1 | +1 | 0 to +1 | 0 | 0 | 0 | −1 | −2 | −2 | −2 to −3 | −3 | −3 to −4 |
| 880–1040 | | | | +1 | +1 | 0 | 0 | 0 | −1 | −1 | −1 | −2 | −3 | −4 |

So the errors are few and global, and the same at every height: one winding too many from 13 to 22, and four
places where one is missing, near windings 43, 47, 56 and 59. We checked this with a correction that has only six
steps, one whole number for each of seven ranges of windings, learned from the 172 training fibres. It takes the
held-out points that lie more than one winding off from 24.6 % down to 1.9 %. Section 4 says what we found at
those places.

### PHerc1667, the whole scroll against the published expert mesh

PHerc1667 has no published axis and its maps give no rolling sense; both were found
automatically (axis from the maps, sense with a lead of 30–220 % at five heights). The published
mesh of the sheet runs through 30 consecutive windings. We counted how many of its points get
exactly the right winding number, with one constant for the whole scroll:

| | right winding | within ¼ | at most one off |
|---|---|---|---|
| points on papyrus, slices 512–640 | 93.8 % | 83.3 % | 99.1 % |
| all points, holes included, whole scroll | 77.0 % | 66.9 % | 87.6 % |

Windings 13 to 30 from the outside: 93–97 %. The outermost eight, where much of the papyrus is gone, are
one to three windings off. Between the published segments w011 and w034 the count is exact: their
numbers in our field differ by 23 windings, as they should (20.1 and 42.9).

An early version of the method was developed on slices 512–640 of this scroll, so this is not a
blind test; the settings were fixed later, on PHerc0332.

### PHerc0139

A third scroll, never used to choose a setting. Slices 480–544 (4.9 mm) hold 37 windings that the
team has traced and numbered (313,929 mesh points):

| | right winding | within ¼ | at most one off |
|---|---|---|---|
| all 37 windings | 79.0 % | 66.9 % | 99.1 % |
| without w040–w046 | 85.6 % | | |

In w040–w046 most points are off by exactly one, as a block. Where the count changes, the published
mesh crosses the dark gap between two sheets, so the slip may be in the mesh and not in the field.
Without the last touch the share within ¼ is 65.5 %.

### PHercParis4 (Scroll 1)

The scroll of the 2023 Grand Prize, with about 130 windings. It was never used to choose a setting. We solved two
stretches: slices 1100–1132 (2.5 mm, 9 minutes) and slices 1690–2040 (27 mm, 93 minutes), of 77 µm each.

**The text.** The 27 mm stretch unrolls into one mesh of 7.33 m, 100 windings, 1,706 cm². We pulled the whole of it onto the
papyrus and read the team's public 3D ink map on it ([picture](docs/ink_paris4_strip.png)): about a hundred columns of
text in a row, from the outermost winding down to the blank papyrus at the core. There is no cut in this sheet and nobody chose a path. For 77 cm it runs
along the published segments w028–037 and w038–045, and 98.6 % of its points lie within 8 fit voxels (77 µm) of them,
82.5 % within 4.

**Against points placed by hand.** The inputs of the team's newest spiral fit (dataset of 19 October 2026) hold
points that annotators placed on one sheet after another, with their numbers. windvote has never used them.
Eighty-two sets lie in the two stretches. For every pair of points of a set we compare the two numbers with the field:

| windings between the two points | pairs | same count | at most one off | same count, both inside of winding 64 | both outside |
|---|---|---|---|---|---|
| 1 | 672 | 98.4 % | 100 % | 100 % (467) | 94.1 % (187) |
| 2 | 590 | 96.9 % | 99.8 % | 99.8 % (424) | 87.5 % (136) |
| 3–5 | 1,350 | 96.1 % | 99.5 % | 99.8 % (1,043) | 78.1 % (219) |
| 6–10 | 1,394 | 97.5 % | 99.9 % | 99.8 % (1,181) | 75.2 % (113) |
| 11–20 | 1,641 | 97.8 % | 100 % | 99.7 % (1,505) | 31.8 % (22) |
| 21–40 | 1,333 | 99.1 % | 100 % | 99.5 % (1,227) | |
| more than 40 | 122 | 100 % | 100 % | 100 % (74) | |

People place such points where the sheets can be told apart, so these numbers say little about the worst places.

**The same points and the team's newest spiral.** We asked the spiral of September 2026 (generation 19) the same question. The number
of a point is the turn of the mesh next to it plus the share of the way to the turn on its other side. These are the 5,960
pairs that both can count, 75 sets:

| | windings between the two points | pairs | windvote, same count | spiral, same count | windvote, mean error | spiral, mean error |
|---|---|---|---|---|---|---|
| all | any | 5,960 | 97.4 % | 94.2 % | 0.00 | −0.03 |
| both points inside of winding 64 | any | 4,920 | 99.7 % | 98.5 % | 0.00 | 0.00 |
| both outside | 1 | 165 | 93.9 % | 88.5 % | +0.01 | −0.10 |
| | 2 | 118 | 87.3 % | 66.9 % | 0.00 | −0.25 |
| | 3–5 | 188 | 76.6 % | 44.7 % | 0.00 | −0.48 |
| | 6–10 | 93 | 75.3 % | 36.6 % | −0.10 | −0.78 |

(`python benchmarks/hand_points.py out/winding.npz mesh/`.) The spiral was fitted with many annotations, windvote with none.
But the points are a month newer than that spiral, so some of them may have been placed just where it went wrong.
Outside of winding 64 its errors go one way: it counts fewer windings than the annotators do. The errors of windvote cancel out.

**Against the two published spirals.** The team has published two spirals of this scroll, one in July 2026
(segments w010–w129) and one in September (generation 19), both fitted with many annotations. They do not
always agree, so neither can be right everywhere. We take the points of the two stretches where a sheet of the one passes
within 29 µm of a sheet of the other (252,021 and 576,244 points), draw pairs at the same angle, and ask whether two solutions
count the same windings between the two points:

| | windings between them | July = September | windvote = July | windvote = September |
|---|---|---|---|---|
| windings 10–63, slices 1690–2040 | 1 | 93.5 % | 92.2 % | 90.4 % |
| | 11–20 | 89.8 % | 88.8 % | 87.7 % |
| windings 10–63, slices 1100–1132 | 1 | 88.4 % | 88.5 % | 85.8 % |
| | 11–20 | 80.6 % | 81.8 % | 77.1 % |
| windings 64–129, slices 1690–2040 | 1 | 60.7 % | 53.8 % | 49.4 % |
| | 11–20 | 19.5 % | 6.3 % | 4.0 % |
| windings 64–129, slices 1100–1132 | 1 | 61.8 % | 50.4 % | 47.9 % |
| | 11–20 | 23.0 % | 17.4 % | 19.8 % |

In the inner half windvote agrees with either of them about as often as they agree with each other. In the
outer half, where the sheets are pressed together and the last ones are missing on one side, nobody agrees
with anybody, and windvote less than the others. From winding 84 outwards in slices 1690–2040 it counts more windings
than both spirals: two more at winding 88, six more at winding 105. The points placed by hand speak for windvote here: the
spiral of September counts too few windings between them (table above).

### PHerc0800

One of the 2027 Grand Prize scrolls. No ground truth exists, so there is no score. A slab of
6.6 mm (slices 1270–1366) unrolls into 5.55 m, 77 turns, 336 cm². The same crack comes back
once per turn along the whole length and the papyrus fibres run on across the picture. The
share of surface tracks that keep their winding over 3.7 mm is 74 %, against 75 % on
PHerc0332 solved in the same way.

### Cost

The whole of PHerc0332 (1050 slices of 77 µm, 69 million cells of papyrus) on two CPU cores and 8 GB of memory:

| step | minutes |
|---|---|
| reading the maps from the open data | 4 |
| rolling sense and orientation | 1 |
| following fibres and predicted surfaces | 17 |
| three passes of patches, votes, exact solution and smoothing | 51 |
| last touch | 4 |
| **all** | **77** |

The process never took more than 4 GB of memory; it needs about 8 GB of disk for working files. Most steps run on one
core, and other jobs were running on the second. Unrolling the sheet takes another 5 minutes and pulling it
onto the papyrus 12, plus the time to read the scan.

PHercParis4 is wider and wound more tightly: 27 mm of it took 93 minutes and up to 4.7 GB.

## 4. Where it fails, and why

**The absolute count drifts.** On PHerc0332 windvote counts one winding too few at each of four
places in the outer part, at all heights, and one too many around windings 13–22 (table in section 3). windcon reports the same kind of loss. The difference between neighbouring
turns suffers much less than the number counted from the centre (section 5).

**It is not hidden papyrus.** We looked at the places where a winding is missing in the scan
at 4.8 µm. If two sheets were pressed into one, there would be a double thickness. There is
not: these places hold 65 % of the papyrus that the labels ask for. The sheet is torn or has
lost a layer there, and is present elsewhere at the same winding.

**So the errors have a direction.** A sheet can hide, but it cannot appear out of nothing.
`--hidden h` makes it h times dearer to have fewer windings than a link saw than to have
more. With h = 3 the loss near winding 60 falls from 4.3 to 3.2 windings, and the slice-line
score stays the same on average (−1.1 and +0.6 points in two zones). The default is 1.

**Short stretches of the wrong sheet.** 8 % of the points sit in runs shorter than 1 mm.

**The Grand Prize scrolls are not solved.** We tried 2.4 mm slabs of PHerc1203 and PHerc0358 and looked at
the result. Both are folded, and in both the field piles up dozens of windings in thin walls that are not
in the scan. We see two reasons. Where a sheet folds back towards the axis, our rule for its outward side
is wrong. The larger one is the input. On half of the papyrus of the 13 scrolls the sheets are less than
90–122 µm apart, and on a tenth of it less than 60–71 µm (density map, two slices per
scroll). On PHerc0332 and PHerc1667 the median is 167 and 305 µm.
We measured how fast the maps oscillate along the sheet normal. Up to about 0.5 windings per cell (150 µm)
the `cos` map keeps up with the density map. Beyond that it falls behind and never exceeds 0.6–0.7 windings
per cell (about 110–130 µm), and so do the predicted surfaces and the scan itself at 9.4 µm. Cells of half
the size do not help: the maps do not hold the missing sheets.

A quick check of this kind needs no ground truth: on how much of the papyrus does the spacing of the
solved field agree with the density map (within a factor of 1.5)?

| PHerc0332 | PHerc1667 | PHerc0800 (slab) | PHerc1203 (slab) | PHerc0358 (slab) |
|---|---|---|---|---|
| 75 % | 72 % | 65 % | 44 % | 39 % |

## 5. Use with the spiral fit

`python -m windvote rays` writes a `winding_inference_crossings` store. The loader of the
official fit accepts it as it is. We have no GPU, so we have **not** run a fit with it.

**How far a count can be trusted.** A hand line that runs round the scroll more than once comes back
to the same angle one winding further out. So it tells, without any winding number, how often the field
counts the right number of windings between two turns of the same sheet. On the 51 lines of PHerc0332,
one pair per degree, split into fifths by the confidence that windvote gives to the two points:

| | pairs | all | least sure fifth | | | | surest fifth |
|---|---|---|---|---|---|---|---|
| one winding apart | 38,816 | 85.5 % | 78.0 % | 82.9 % | 85.8 % | 87.7 % | 93.1 % |
| two windings apart | 20,456 | 76.4 % | 63.9 % | 70.6 % | 77.5 % | 81.4 % | 88.6 % |

So a store made with `--best 0.2` holds far fewer wrong counts than one made from everything.

## 6. A second opinion on a mesh

A mesh that stays on one sheet gains exactly one winding per turn. So the winding number of the field minus the
turns made by the mesh is the same whole number all over the mesh, and where it changes, the mesh or the
field has jumped to another sheet. `python -m windvote check` lists these places for any `tifxyz` mesh, from
a segment to a whole spiral fit, as a point collection for VC3D. First come those where the scan itself shows
that the mesh goes through air from one sheet to the next.

**The spiral of September 2026** of PHercParis4 is the team's newest. Here are the first eight of the sixty places that the
list holds for slices 1100–1132:

![The first eight places of the list, the scan straightened along the mesh](docs/check_paris4.png)

We looked at the first 16 places of each of the two stretches in the scan:

| | the mesh visibly crosses a gap to the next sheet | the field is torn | we cannot tell |
|---|---|---|---|
| slices 1100–1132 | 11 | 1 | 4 |
| slices 1690–2040 | 11 | 0 | 5 |

**Where the jumps are.** The same count for ranges of windings, slices 1690–2040, each range by itself. The two segments of July serve as a control:
their published ink image shows unbroken columns of text, so most of their sheet must be right.

| mesh | windings | the two counts agree | jumps through the air | slow crossings |
|---|---|---|---|---|
| September | 10–27 | 96.0 % | 10 | 3 |
| September | 28–37 | 98.5 % | 2 | 1 |
| September | 38–45 | 97.2 % | 4 | 11 |
| September | 46–63 | 91.6 % | 28 | 49 |
| September | 64–84 | 47.7 % | 74 | 126 |
| July, w028–037 | 28–37 | 99.7 % | 2 | 11 |
| July, w038–045 | 38–45 | 98.8 % | 2 | 37 |

The surest hundred places of the September mesh (`mesh/intermediate/tifxyz_normalized`, slices 1690–2040) are in
[examples/paris4_generation19_places.json](examples/paris4_generation19_places.json), in the format and the coordinates of the
team's `relative_windings.json`. Finely sampled meshes, such as those of July, are read at every second or third node, so
that a jump means the same on all of them.

The list holds pairs of points with the winding numbers that the field gives them. A pair that a person
confirms can go back into the fit as it is, as a relative winding constraint. Whether the mesh or the field is wrong
is for that person to say: the field has its own errors (section 4), and where both make the same mistake
nothing is listed.
