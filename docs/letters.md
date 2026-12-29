# A reader that was never shown any Greek

`windvote letters` reads the letters on an ink map and answers two questions without a single label:
**is there Greek on this map, and what does it say?**

```
python -m windvote letters ink.jpg --um 19.2 --picture read.png --find πορφύρας
```

The reader learned its letters from lines that a computer drew: the 24 capitals in invented hands, one after the other at
random, worn the way ink maps are. It has seen no transcription and no word. It looks at 6 mm of a line at a time and has no
idea which letter follows which. So when the letters it reports turn out to be Greek, the Greek was on the papyrus: the
reader had no way to make it up.

It needs two CPU cores and no GPU: a few seconds for a published segment. It learned on the same two cores, in about an hour
and a half.

## Is it Greek?

Greek likes some letters after others. The test adds up every reading that the reader holds possible, once under a table of how
often each letter follows two others in Greek books, and once under a table of how often each letter occurs. What the first
gains over the second is compared with the same pieces of papyrus in shuffled order: the same ink, the same letters, the same
mistakes, and no Greek. `z` is that gain in units of the spread of 100 shuffled ones.

There is a control that costs nothing: the same map held wrong, in a mirror, upside down, or flipped. Whatever fools the test
there would fool it anywhere.

On all 911 ink maps published for 13 scrolls (seven models, every segment with a preview in `ink-detection/downsampled`), 606
hold at least 20 letters in lines:

| held | tests | z > 3 | z > 4 | z > 5 | highest |
|---|---|---|---|---|---|
| as it lies | 606 | 94 | 71 | 58 | 18.4 |
| in a mirror, upside down, flipped | 1,761 | 7 | 0 | 0 | 3.6 |

The 58 are 54 maps of PHercParis4 and four of PHerc1667. Just below them lies one segment of PHerc0009B, 20250919125754, on
which three ink models, each looked at alone, give 5.0, 4.2 and 4.1. On the other scrolls this reader found nothing it would
swear to. That is a statement about the reader and these maps, not about the papyrus.

## What does it say?

33 lines of PHercParis4 whose transcription was published with the 2023 Grand Prize, 502 letters. None of them was used to train
or to tune anything, and nobody tells the program where they are: it finds each of the four columns among the maps by
itself. `python benchmarks/letters_on_lines.py cache/ [--reader windvote/letters_pupil.npz]`

| reader | learned from | letters wrong | with the help of Greek |
|---|---|---|---|
| first draft, not included | drawn lines only | 41.2 % | 29.7 % |
| **the witness**, `letters.npz` | then letters it was sure of, cut from maps where the test had found Greek, pasted **at random** | 34.9 % | 25.3 % |
| **the pupil**, `letters_pupil.npz` | then letters named with the help of Greek, none from these 33 lines | 29.7 % | 21.1 % |

The last column is what `guess` gives: the likeliest letter at every place once a table of Greek prose has its say (which letter
follows which four, counted in 23 million letters of the [Perseus library](https://github.com/PerseusDL/canonical-greekLit)). It is
better, and it is no longer a witness: it can lean towards Greek. `windvote letters` prints both.

The pupil (`--pupil`) errs less and has seen Greek in passing. So it reads and finds words, and the test above is always made with
the witness.

## Finding words

`--find` looks for a word in all lines at once, weighing how well the ink fits each of its letters, and says how well the same
letters in another order do on the same map. πορφύρας, "purple", was the first word ever read inside a closed scroll (2023). Four
published maps show the place, from three flattenings of that part of PHercParis4. On each of them it is the best place for the word, far above anything the shuffled
letters reach:

| map | witness: the word, best of 60 shuffled | what the witness reads there |
|---|---|---|
| 20231005123336 | **18.3**, 5.3 | ΕΓϹΟΡΦΤΡΛϹ (the pupil: ΕΓΟΡΦΥΡΑϹ, 21.9 against 8.2) |
| 20260603222816, the same sheet flattened again | **15.6**, 6.7 | ΠΟΡΨΖΡΑΗΗ |
| 20260623143441-w038-045 | **14.0**, 6.9 | ΟΡΦΤΤΑϹ |
| 20260701183126-w038-045 | **20.1**, 7.3 | ΓΟΡΦΤΡΛϹ |

## Which map reads better?

The same test measures how well a map can be read, with no transcription at all. Here are the 33 known lines again, made worse
step by step (`python benchmarks/letters_made_worse.py cache/`). The letters wrong are counted with the transcription; the other
two columns come from the witness alone:

| made worse by | letters wrong | fits Greek, per letter | z |
|---|---|---|---|
| nothing | 35 % | 0.264 | 16.0 |
| blur, 0.2 mm | 47 % | 0.070 | 10.3 |
| blur, 0.3 mm | 74 % | 0.000 | 0.4 |
| grain, 0.1 of full ink | 45 % | 0.180 | 13.9 |
| grain, 0.2 | 54 % | 0.076 | 9.5 |
| grain, 0.3 | 61 % | 0.032 | 6.3 |
| grain, 0.45 | 70 % | 0.011 | 3.6 |
| grain, 0.6 | 74 % | 0.004 | 1.9 |

So on some 600 letters the witness still knows Greek when six letters in ten are wrong.
On the published maps as they are, each of the four columns can be found on several of them (12 places in all). The better the
letters there fit Greek, the fewer of them are wrong (rank correlation −0.66, p = 0.02; the places are not independent, being
four texts).

**An example without any transcription.** The 53 segments of PHerc0172 (Scroll 5) with ink maps were read from two reconstructions of the
same scan, of October 2024 and of December 2026, each by the same two ink models of 2025. Does it matter which one?

| December 2026 less October 2024, 53 segments | witness | pupil |
|---|---|---|
| ink model of July 2025 | z −0.53 ± 0.25 | z −1.03 ± 0.25 |
| ink model of November 2025 | z −0.59 ± 0.23 | z −0.84 ± 0.24 |

It does: the older one reads better, both times and with both readers. That is no verdict on the reconstructions. The ink models are older
than the new volume and cannot have learned on it; whoever wants to read from it has to teach an ink model first, and can use the same
test to see when that has worked.

On the older volume the pupil finds Greek in Scroll 5, which it had never seen: z above 4 on seven of 106 maps, up to 6.8, against
one of 106 on the newer one. In a mirror, upside down and flipped, none of the 636 tests passes 4.
`python benchmarks/letters_everywhere.py table.csv --scroll PHerc0172` makes the table,
`--compare` sets the pairs against each other.

## Limits

* It errs in three letters of ten. A word it finds is a place to look at, not a reading.
* Capitals of a book hand only. Cursive hands, Latin, numerals and signs are not in it.
* It reads ink maps, not scans: what the ink model does not show, it cannot see. "No Greek found" says that this map does not
  show it, not that the papyrus is blank.
* Maps with fewer than about 60 letters cannot prove anything, however clear they are.
