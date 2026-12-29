"""Command line:  python -m windvote solve PHerc0332 out/ --sense -1   or   python -m windvote refine ink.png better.png --um 9.362"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import check as checking
from . import export, ink, letters, lines, opendata, pipeline, render, sheet


def main():
    parser = argparse.ArgumentParser(prog="windvote", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    solve = commands.add_parser("solve", help="winding field of a scroll, or of a stretch of it")
    solve.add_argument("scroll", help="name in the open data, e.g. PHerc0332")
    solve.add_argument("folder", help="working folder; an interrupted run carries on from it")
    solve.add_argument("--sense", type=int, choices=(-1, 1), help="rolling sense of the scroll (default: found out)")
    solve.add_argument("--slices", type=int, nargs=2, metavar=("Z0", "Z1"), default=(0, None),
                       help="stretch to solve, in cells of 8 fit voxels (default: everything)")
    solve.add_argument("--axis", help="umbilicus.json in fit voxels (default: the published one, or found out)")
    solve.add_argument("--tracks", choices=("auto", "fibres", "surfaces", "none"), default="auto")
    solve.add_argument("--hidden", type=float, default=1., help="how much dearer it is to miss a winding than to add one")
    solve.add_argument("--passes", type=int, default=3)
    unroll = commands.add_parser("unroll", help="flat tifxyz mesh of the whole sheet")
    unroll.add_argument("result", help="winding.npz")
    unroll.add_argument("folder", help="tifxyz folder to write")
    unroll.add_argument("--step", type=float, default=20, help="mesh spacing in fit voxels")
    unroll.add_argument("--offset", type=float, default=0., help="which part of the winding to follow")
    settle = commands.add_parser("settle", help="pulls a mesh onto the papyrus seen in the scan")
    settle.add_argument("scroll", help="name in the open data")
    settle.add_argument("folder", help="tifxyz folder")
    settle.add_argument("output", help="tifxyz folder to write, twice as dense")
    layers = commands.add_parser("layers", help="the scan around the sheet, input of the ink models")
    layers.add_argument("scroll", help="name in the open data")
    layers.add_argument("folder", help="tifxyz folder, best after `settle`")
    layers.add_argument("output", help="zarr to write")
    layers.add_argument("--um", type=float, help="spacing in micrometres (default: the fit voxel, 9.4-9.6)")
    rays = commands.add_parser("rays", help="winding constraints for the official spiral fit")
    rays.add_argument("result", help="winding.npz")
    rays.add_argument("folder", help="store to write")
    rays.add_argument("--count", type=int, default=40_000)
    rays.add_argument("--best", type=float, default=1., help="keep to the most confident share of the papyrus, e.g. 0.5")
    check = commands.add_parser("check", help="where does a mesh, or a whole spiral fit, change sheet?")
    check.add_argument("result", help="winding.npz")
    check.add_argument("mesh", help="tifxyz folder; its columns run around the scroll")
    check.add_argument("folder", help="folder to write slip.tif and places.json (point collection for VC3D) to")
    check.add_argument("--voxel", type=float, default=1., help="mesh units per fit voxel, e.g. 4 for a mesh on a 2.4 um scan")
    check.add_argument("--count", type=int, default=100, help="how many places to list, the surest first")
    check.add_argument("--air", action="store_true", help="do not look at the scan: keep places where the mesh runs through the air")
    look = commands.add_parser("render", help="picture of the scan, or of the ink, on an unrolled sheet")
    look.add_argument("scroll", help="name in the open data")
    look.add_argument("folder", help="tifxyz folder")
    look.add_argument("image", help="png to write")
    look.add_argument("--voxel", type=int, default=4, help="pixel size in fit voxels: 1, 2, 4 or 8")
    look.add_argument("--ink", action="store_true", help="read the public 3D ink map of the scroll instead of the scan")
    read = commands.add_parser("read", help="ink on an unrolled sheet, with the public 9 um models (needs PyTorch, not a GPU)")
    read.add_argument("scroll", help="name in the open data")
    read.add_argument("folder", help="tifxyz folder, best after `settle`")
    read.add_argument("output", help="folder to write one .npy and one .png per model to; an interrupted run carries on from it")
    read.add_argument("--model", nargs="+", required=True, help="checkpoints, e.g. argus-v3.pth reader-v4.pth")
    read.add_argument("--zoom", type=float, nargs="+", default=[1.], help="how much closer to look: 2 for small handwriting, letters "
                      "of 2-3 mm; several, e.g. 1 1.5 2, are read one after the other and averaged")
    read.add_argument("--shift", type=float, default=ink.ON_THE_INK, help="fit voxels outwards from the mesh to the layers read")
    read.add_argument("--part", type=int, nargs=4, metavar=("R0", "R1", "C0", "C1"), help="only these rows and columns of the mesh")
    found = commands.add_parser("lines", help="are there lines of writing on an ink map?  Their pitch, slope and how sure, piece by piece")
    found.add_argument("map", help="ink map: png, tif or npy, 0 where there is no papyrus")
    found.add_argument("--um", type=float, required=True, help="pixel size of the map in micrometres, e.g. 9.362 or 2.4")
    found.add_argument("--window", type=float, default=50., help="size of a piece in mm")
    found.add_argument("--shuffles", type=int, default=200, help="how sure: the lines are compared with that many shuffled sheets")
    better = commands.add_parser("refine", help="an ink map told where the lines of writing fall: less ink in the gaps, more in the lines")
    better.add_argument("map", help="ink map: png, tif or npy, 0 where there is no papyrus")
    better.add_argument("output", help="map to write, of the same size and kind (png, tif or npy)")
    better.add_argument("--um", type=float, required=True, help="pixel size of the map in micrometres")
    better.add_argument("--weight", type=float, default=lines.WEIGHT, help="how much the lines count; 0 changes nothing")
    better.add_argument("--guide", nargs="+", help="other maps of the same sheet and size (the map itself may be one of them): "
                        "the lines are found on their mean, which shows them better")
    greek = commands.add_parser("letters", help="is it Greek?  Reads an ink map with a reader that was never shown any Greek (needs PyTorch, not a GPU)")
    greek.add_argument("map", help="ink map, rows along the writing: png, tif or npy, 0 where there is no papyrus")
    greek.add_argument("--um", type=float, required=True, help="pixel size of the map in micrometres")
    greek.add_argument("--tall", type=float, help="height of the letters in mm (default: measured on the map)")
    greek.add_argument("--shuffles", type=int, default=200, help="how sure: the same pieces of papyrus in that many random orders")
    greek.add_argument("--picture", help="png to write: every line laid straight, with the letters read under it")
    greek.add_argument("--find", nargs="+", metavar="WORD", help="Greek words to look for, e.g. ἡδονή: where they are likeliest, and what chance would give")
    greek.add_argument("--pupil", action="store_true", help="read and find with the second reader, which learned its letters with the help of "
                       "Greek: it errs less.  The test is made with the first one all the same")
    greek.add_argument("--quiet", action="store_true", help="only the test, not the letters")
    args = parser.parse_args()

    if args.command == "letters":
        ink_map = lines.load(args.map)
        found = lines.field(ink_map, args.um / 1000)
        tall = args.tall or letters.height(ink_map, args.um / 1000, found)
        strips = letters.strips(ink_map, args.um / 1000, tall, found)
        if not strips:
            print("no lines of writing found")
            return
        reader = letters.Reader()                                       # the witness, which was never shown any Greek
        scribe = letters.Reader(letters.PUPIL) if args.pupil else reader
        read = [scribe(strip) for strip in strips]
        print(f"{len(strips)} lines, {sum(s.there.sum() * abs(np.median(np.diff(s.x))) for s in strips) / 1000:.2f} m, "
              f"{found[2]:.2f} mm apart, letters {tall:.1f} mm tall")
        if not args.quiet:
            books = letters.greek()
            for strip, chances in zip(strips, read):
                print(f"{strip.line:4d}  {letters.words(letters.spell(chances))}")
                print(f"      {letters.words(letters.guess(chances, books))}   (with the help of Greek)")
        print("held          letters   fits Greek, per letter      z")
        for how, part in letters.test(strips, reader, args.shuffles).items():
            print(f"{how:12s} {part['letters']:8d} {part['gain']:16.3f} {part['z']:16.1f}")
        for word in args.find or ():
            places = sorted(((*hit, k) for k, chances in enumerate(read) for hit in letters.search(chances, word, scribe)), reverse=True)
            chance = letters.worth(read, word, scribe)
            print(f"{word}: other orders of the same letters reach {chance[0]:.1f} at best on this map" if len(chance) else f"{word}:")
            for score, first, last, k in places[:5]:
                x = strips[k].x[min(int((first + last) / 2 * letters.STEP), len(strips[k].x) - 1)]
                seen = [q for q in letters.spell(read[k]) if first - 3 <= q[1] <= last + 3]
                print(f"  {score:5.1f}  line {strips[k].line}, {x:.0f} mm from the left: {letters.words(seen)}")
        if args.picture:
            letters.picture(args.picture, strips, read, scribe.late)
        return
    if args.command == "lines":
        ink_map = lines.load(args.map)
        rows = lines.survey(ink_map, args.um / 1000, args.window, args.window / 2, shuffles=args.shuffles)
        print("top mm  left mm  strength  pitch mm  slope  p")
        for top, left, strength, pitch, slope, p in rows:
            print(f"{top:6.1f} {left:8.1f} {strength:9.2f} {pitch:9.2f} {slope:6.2f}  {p:.3f}")
        limit = max(.01, 1.5 / (1 + args.shuffles))                 # with few shuffles p cannot get below 1 / (1 + shuffles)
        sure = rows[rows[:, 5] <= limit] if len(rows) else rows
        if len(sure):
            print(f"lines in {len(sure)} of {len(rows)} pieces (p <= {limit:.3f}), {np.median(sure[:, 3]):.2f} mm apart")
        else:
            print(f"no lines found in {len(rows)} pieces")
        return
    if args.command == "refine":
        guide = [lines.load(path) for path in args.guide] if args.guide else None
        lines.save(args.output, lines.refine(lines.load(args.map), args.um / 1000, args.weight, guide))
        return

    if args.command == "solve":
        scroll = opendata.Scroll(args.scroll)
        axis = opendata.read_axis(json.load(open(args.axis))) if args.axis else None
        pipeline.Run(scroll, args.folder, args.sense, *args.slices, axis=axis, hidden=args.hidden, use=args.tracks).run(args.passes)
        return
    if args.command == "settle":
        scroll = opendata.Scroll(args.scroll)
        points, step = render.read_tifxyz(args.folder)
        points, step, shift = render.settle(scroll.ct(2), points, step, log=print)
        sheet.write_tifxyz(args.output, points, step, scroll.fit_um)
        print(f"{args.output}: moved {np.abs(shift[points[..., 0] >= 0]).mean():.1f} fit voxels on average")
        return
    if args.command == "layers":
        points, step = render.read_tifxyz(args.folder)
        render.write_volume(args.output, opendata.Scroll(args.scroll), points, step, args.um)
        return
    if args.command == "render":
        points, step = render.read_tifxyz(args.folder)
        render.save_png(args.image, *render.render(opendata.Scroll(args.scroll), points, step, args.voxel, ink=args.ink))
        return
    if args.command == "read":
        points, step = render.read_tifxyz(args.folder)
        if args.part:
            points = points[slice(*args.part[:2]), slice(*args.part[2:])]
        readers = {Path(path).stem: ink.Reader(path) for path in args.model}
        scroll = opendata.Scroll(args.scroll)
        images = (ink.read_sheet(args.output, scroll, points, step, readers, args.zoom[0], args.shift) if len(args.zoom) == 1
                  else ink.read_zooms(args.output, scroll, points, step, readers, args.zoom, args.shift))
        for name, image in images.items():
            ink.save_picture(Path(args.output) / f"{name}.png", image)
        return
    result = sheet.load(args.result)
    if args.command == "check":
        points, _ = render.read_tifxyz(args.mesh)
        fit = np.where(points[..., :1] >= 0, points / args.voxel, -1).astype(np.float32)
        scan = None if args.air else opendata.Scroll(str(result["scroll"])).ct(1)
        slip, chosen = checking.inspect(result, fit, args.count, scan)
        checking.write(args.folder, points, slip, chosen)
        print(f"{checking.summary(slip)}; {len(chosen)} places in {args.folder}/places.json")
    elif args.command == "unroll":
        result.pop("confidence", None)                          # not needed here, and memory is
        grid = sheet.unroll(result, args.step, args.offset, consume=True)
        meta = sheet.write_tifxyz(args.folder, sheet.to_fit_voxels(grid, result), args.step, float(result["fit_um"]))
        print(f"{args.folder}: {grid.shape[0]} x {grid.shape[1]} points, {meta['area_cm2']:.0f} cm2, "
              f"length ratio (p5, p50, p95) {sheet.distortion(grid, args.step)}")
    else:
        confidence = result["confidence"] / np.float32(255) if "confidence" in result else None
        limit = 0. if confidence is None else float(np.quantile(confidence[result["mask"] > 0][::7], 1 - args.best))
        store = export.write_store(args.folder, export.cast_rays(result, args.count, confidence=confidence, threshold=limit),
                                   {"method": "windvote", "scroll": str(result["scroll"]), "scan": str(result["scan"]),
                                    "frame": f"fit voxels of {float(result['fit_um']):.3f} um, zyx"})
        print(f"{args.folder}: {store['num_rays']} rays, {store['num_crossings']} crossings")


if __name__ == "__main__":
    main()
