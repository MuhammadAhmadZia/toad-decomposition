# What Was Read From Source and What Remains a Modelling Choice

The compression figures in this work depend on reimplementing the memory
accounting of Herrmann et al. correctly. This file separates what was verified
against their published code from what is still a judgement call, so a reader
can check the first and probe the second.

Reference implementation: `github.com/TinyAIoT/LightGBM-ToaD`, file
`src/treelearner/memory_restricted_forest.hpp`.

## Verified Against Source

**The bit-width helper.** Their `bits()` returns 1 for an input of zero and
`floor(log2(n)) + 1` otherwise. Reimplemented as `accounting.bits_width` and
checked in `tests/test_predictor.py`.

**The feature and threshold map.** Each used feature costs
`4 + bits(n_features - 1) + bits(max_thresholds_per_feature)` bits. The
constant 4 covers a 3-bit width code and a 1-bit numeric type flag.

**Threshold storage.** Boolean features cost 1 bit per threshold, everything
else 32 bits. One rule departs from the source on purpose. Their
`CalcMemoryAtTheEnd` decides per threshold value: a value equal to 0 or 1, or
not above 1e-34, costs 1 bit. That test also catches every negative threshold,
which a single bit cannot hold. Here a feature's thresholds cost 1 bit only
when all of them are 0 or 1 (`accounting.threshold_width`), so that every
priced table can actually be stored. `codec.toad_threshold_bits` prices the
table under their rule, and `scripts/check_codec.py` reports the difference.

**Leaf storage.** Leaf values are held in a global table at 32 bits each, keyed
by a reserved sentinel feature identifier. That sentinel is feature id 255.

**Tree reference arrays.** Sized as `2^max_depth` leaf slots plus
`2^max_depth - 1` internal slots, keyed on the *configured* maximum depth
rather than the depth a tree actually reaches. This is the detail that drives
the depth result: a shallow tree inside a deep configuration still pays for the
entire array.

**Threshold indices.** Charged per real internal node at the width that node's
own feature needs, not as part of a fixed-width slot. This makes their layout
more efficient than a naive reading suggests, and it is why the succinct
alternative recovers less than the padding ratio alone would imply.

**Evaluated depths.** Their `runExperiments.sh` and `multiclassExperiments.sh`
sweep `for depth in 1 2 4 8` across regression, binary and multiclass. They do
not evaluate unbounded depth. The depth result in this paper is therefore a
scope condition on their layout rather than a defect in it, and it is written
that way.

## Modelling Choices

These are not in their code, because they concern the succinct layout proposed
here rather than the reference one. Each is varied in
`analysis.sensitivity_table`.

**Rank support overhead, default 25 percent.** A LOUDS bitmap needs auxiliary
structures for rank and select. Twenty-five percent is the usual budget in the
literature, but it is a budget rather than a measurement. It is varied from 0 to
100 percent in `analysis.sensitivity_table`; the paper reports the range.

**Float threshold width, default 32 bits.** Halving it to 16 bits is the
second sensitivity setting.

**Decode cost is not modelled.** Rank operations add work at inference time.
Herrmann et al. already report their layout running several times slower per
prediction than a plain implementation, and nothing here extends that
measurement. The succinct layout would add to it.

## Known Gaps

Their penalised training arm was not reproduced. No fork of LightGBM was built,
so the comparison for that component is against their published figures rather
than a rerun. All eight of their datasets are used in version 2.

Memory is counted, not measured on device. The numbers give stored size, not
flash occupancy after toolchain effects.

## Hybrid Layout (version 2)

`accounting.layout_bits` prices each tree under both encodings and stores the
smaller, with one selector bit per tree. Every shared table is unchanged, so the
hybrid layout can never exceed the reference layout by more than one bit per
tree. This is a modelling choice of this work, not part of the reference code.

## Bit-Level Encoder (version 2)

`codec.py` writes every layout to a bit string with the widths of
`accounting.py` and reads it back; `scripts/check_codec.py` runs it over one
seed of the grid and `tests/test_codec.py` is a quick round trip. Two things
came out of it.

**The leaf marker.** In the reference layout a leaf above the configured depth
has to be marked in its feature slot. The reference code keeps that marker in
memory as feature id 255 and prices each slot at `bits(n_used_features - 1)`.
That width leaves a spare code only when the number of used features is not a
power of two. Otherwise the encoder needs one more bit per feature slot. The
counted sizes in the paper are the priced ones, faithful to the reference
code; `check_codec.py` reports how much the decodable encoding adds.

**What is not counted.** A fixed header (`codec.HEADER_BITS`) holds the counts a
decoder needs. Everything else is counted exactly.
