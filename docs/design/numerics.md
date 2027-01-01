# Numerical components

Losses, miners, distances, reducers, and regularizers share tensor conventions
and pair/triplet conversion. These mutually dependent building blocks form one
policy boundary. They must not depend on training, dataset downloading,
retrieval backends, or distributed process management.

## Histogram pair selection

The histogram objective needs the distinct unordered pairs induced by valid
triplets, but does not depend on which positive and negative were combined in
each triplet. A positive pair participates exactly when its anchor has a negative
candidate, and a negative pair participates exactly when its anchor has a positive
candidate. Intersecting those anchor sets before unordered-pair deduplication
therefore preserves both histograms, including restricted miner candidates and
singleton classes. It avoids constructing the positive-by-negative product only
to discard its repeated pairs. With label-derived candidates, intermediate index
storage is quadratic in batch size instead of cubic. Explicit triplet input still
costs proportionally to the input supplied by the caller.

## Tensor contracts

Embeddings have shape `(batch, dimensions)`. Label equality defines positive
pairs; unequal labels define negative pairs. A loss with class attribute
`label_ndim = 2`, currently `MultiSupConLoss`, instead takes boolean
`(batch, classes)` label sets and defines pairs by thresholded Jaccard
similarity. Mined indices are named tuples:
`PairIndices(pos_anchors, positives, neg_anchors, negatives)` and
`TripletIndices(anchors, positives, negatives)`. Named tuples let code dispatch
with `isinstance` instead of counting tensors; plain 3- and 4-tuples are
validated and converted once at the public boundary of losses, miners, and the
`utils.indexing` functions, which users call directly.

`ref_emb=None` means the query set is its own reference set and self-pairs are
excluded. Passing `ref_emb` always describes a separate set, even when it is the
same tensor. Tensor identity previously encoded this distinction, which made
`SelfSupervisedLoss` clone labels only to defeat the check and made results
depend on object identity. `compute_loss` and `mine` receive `ref_emb=None` for
self-comparison, and the indexing utilities take `ref_labels=None` with the same
meaning. With `ref_emb`, labels and reference labels are both given or both
omitted, so a missing reference label set is never mistaken for self-comparison.

Inputs must be on the embeddings' device; a mismatch raises `ValueError`.
Module state follows ordinary PyTorch placement: a forward pass never moves,
casts, or reallocates parameters or buffers. Moving state changed `state_dict`
dtypes and broke optimizer state after one mixed-precision call; moving inputs
silently hid host-to-device copies. Outside autocast, a parameter placement
mismatch raises `ValueError`; under autocast, parameters may keep higher
precision. Constant coefficient tensors are non-persistent buffers so `.to()`
moves them without changing checkpoint contents.

Validation uses explicit exceptions and remains active under `python -O`.
Invalid argument types raise `TypeError`; invalid values, shapes, tuple
lengths, and devices raise `ValueError`. Index tensors, in `indices_tuple` and
in loss terms, must be `int64` or `int32`, the dtypes PyTorch indexing accepts
as positions; a `bool` or `uint8` tensor would index as a mask, so those and
non-integer dtypes raise `TypeError`. Index values are not bounds-checked,
because a range check reads device values on the host; out-of-range indices are
a caller error.

`indices_tuple=None` means unrestricted: every pair or triplet the labels
define. A supplied tuple with no indices, such as an empty miner result, means
nothing was selected, for losses and for miner candidates alike; it is never
reinterpreted as `None`. Miner weights follow the same rule, so an empty miner
result weights every embedding by zero and the loss reduces to a differentiable
zero; treating it as unrestricted gave classification losses their unmined loss.

## Loss terms and reduction

A loss returns a dictionary of terms. Each term holds a `losses` tensor,
`indices`, and an optional `divisor`. The term kind follows from `indices`:
`None` for one already reduced value, a tensor for per-element losses, an
`(anchor, other)` pair, or a triplet. A one-element tuple is rejected so that
one per-element form exists and the `LossTerm` type matches the validator. A
separate `reduction_type` key could disagree with the index structure and
distinguished pairs that every reducer treated alike. Reducers have one hook,
`element_reduction(losses, anchors, embeddings, labels)`, and receive the
anchor indices of any tuple term.

A loss with nothing valid to compute returns `{}` or terms with empty `losses`.
`BaseReducer.forward` sums
term reductions starting from a zero connected to the embeddings, so empty
batches yield a differentiable zero without per-loss zero-term helpers.

Per-anchor terms contain only anchors for which the objective is defined. An
anchor that lacks the pairs its objective needs, such as a positive for SupCon
or a positive and a negative for generalized lifted structure, emits no loss
value rather than a zero or a masked placeholder. Mean reducers then average
over the anchors that define the objective, independent of how many others the
batch holds, and a batch with no such anchor reduces to a differentiable zero.
Each loss page states which anchors it excludes.

Losses whose paper defines one batch-level value (DynamicSoftMarginLoss,
HistogramLoss, ManifoldLoss, P2SGradLoss, PNPLoss, and
ThresholdConsistentMarginLoss) return a single term with `indices=None` and
take no `reducer` option. A reducer could only pass such a term through, so
accepting one would advertise a configuration with no effect.

A `divisor` states a paper-defined normalization, such as ProxyAnchor's number
of proxies with positives. Only `DivisorReducer` can apply it; other reducers
raise `ValueError` for a term with a divisor rather than silently computing a
different objective. `MultipleReducers` routes individual terms.

`PerAnchorReducer` aggregates the supplied losses by anchor with `index_add`
and `bincount`, then passes one value per anchor that has losses to its inner
reducer. A dense `(batch, batch)` matrix with a sentinel failed when references
outnumbered queries and let duplicate tuples overwrite each other.
Low-precision losses retain float32 per-anchor values through the inner reducer.
Casting those values back before reduction could overflow a sum whose final
mean fits float16, or round a positive mean to zero and remove its gradient in
`AvgNonZeroReducer`. It could also change which side of a threshold a mean lies
on. The inner reducer determines the final result; the outer reducer does not
narrow it again.

Regularization penalties are reduced by their regularizer and added after the
objective's reduction; `loss_terms()` returns objective and penalty terms
together for callers who aggregate themselves. An objective term named like a
penalty raises `ValueError` from both entry points, since merging the two
dictionaries would otherwise drop one term and make `forward` and
`loss_terms()` disagree.

## Composition

The public surface is each public module's `__all__`, as stated in
`docs/versioning.md`. Implementation submodules define only the classes their
package exports and underscored helpers, and every type alias or result tuple
that appears in a public signature, such as `PNPVariant` or
`SubCenterOutliers`, lives in `types`. Literal aliases defined beside one class
were importable only through implementation paths, so annotating a call meant
depending on a module layout outside the versioning guarantee.

`BaseMetricLossFunction`, `BaseMiner`, and `BaseRegularizer` extend
`torch.nn.Module` directly and declare keyword-only options typed by
`types.LossOptions` or `types.RegularizerOptions`, so IDEs and the type checker
see full signatures without cooperative multiple inheritance. The reducer
object is used as given; copying it hid shared state.

`BaseProxyLoss` owns the learnable class matrix shared by the classification
and proxy losses: a parameter named `weight` with one row per class or center
(the `nn.Linear` layout), its initializer, and its regularization term. Five
losses had duplicated that code. `ProxyNCALoss` derives from it and reuses the
NCA objective as a function instead of inheriting `NCALoss`, whose references
are embeddings rather than learned proxies. The cosine-margin base shared by
ArcFace, CosFace, and large-margin softmax is private. Its target-cosine hook
receives the labels, and `ArcFaceLoss.target_margins` supplies the margin, so
`DynamicArcFaceLoss` derives per-class margins from a non-persistent buffer.
Mutating a wrapped loss's `margin` each forward left state on the module and
outside PyTorch placement. It derives from `SubCenterArcFaceLoss` because the
paper uses sub-centers and `sub_centers=1` reduces to ArcFace. Margins are
parameterized by the bounds the paper reports, and identical class sizes raise
instead of dividing by a zero count range.

`GenericPairLoss` exposes one hook, `pair_loss(mat, pairs)`, with
`pair_values` and `pair_masks` helpers. Miners accept optional candidate tuples
through `indices_tuple`, like losses, and every built-in miner restricts its
search to them, so cascaded mining composes without miner state.
`CrossBatchMemory`, `SelfSupervisedLoss`, and `DistributedLossWrapper` accept
`types.MetricLoss`: a `BaseMetricLossFunction` or a `MultipleLosses`, whose
forward has the same signature and passes reference arguments to each loss.
They check this union with `isinstance` and rely on the wrapped loss's own
`ref_emb` validation. `MultipleLosses` accepts only the same union, because a
module with another signature, such as `CrossBatchMemory`, would receive
reference arguments in the wrong positions.

Distances declare whether larger values mean greater similarity with the class
attribute `is_inverted`. `BaseDistance.pairwise` applies normalization and the
power to row-wise comparisons, so miners and threshold matching compute the
same quantity as matrix comparisons. `LpDistance.pairwise` uses
`torch.linalg.vector_norm` of the difference, not `pairwise_distance`, whose
`1e-6` offset made identical rows about `sqrt(d) * 1e-6` apart while the matrix
gave zero. `CosineSimilarity` has no `p` or `power` options: several losses and
regularizers require it and take `acos` of, or assume signed, unit-L2 cosines,
which any other setting silently broke. `DotProductSimilarity` keeps both
options and is the only distance that does not normalize by default: its name
promises a plain dot product. `NPairsLoss` and `NormalizedSoftmaxLoss` default
to a normalized instance because their objectives are bounded cosines.

`MultiSupConLoss` keeps the standard pair tuples and derives Jaccard weights from
the labels inside the loss. Embedding a similarity matrix in 4- and 5-tuples
would have required separate conversion, queue, and self-comparison code.
Boolean labels make the matrix product exact for sets without reading device
values, at roughly 2 ms against 450 ms for 512 queries, 4096 references, and
1000 classes on CPU; a kernel for Eq. 4's label counts needs row-wise `minimum`
to avoid an 8 GiB intermediate, with no demonstrated need. Two empty sets have
similarity 1, so a row's self-comparison is always positive and the existing
self-comparison removal applies, and `threshold=1` recovers SupCon.
The label matrix product disables autocast: converting labels to float32 alone
does not prevent autocast from rounding an intersection of 257 in bfloat16 or
2049 in float16. Those rounded counts change Jaccard weights and can remove all
positives at `threshold=1`. Embedding computations retain their autocast scope.
`CrossBatchMemory` stores label sets through `label_shape` and takes candidate
pairs from an explicit `pair_function`, instead of inspecting the wrapped loss
or duplicating the queue.

## Index enumeration

Pair-to-triplet conversion groups negatives by anchor: it sorts negative pairs
by anchor and uses `searchsorted` and prefix offsets to emit, for each positive
pair, the negatives sharing its anchor. Memory scales with the emitted triplets.
Comparing every positive pair with every negative pair allocated a boolean
matrix of 1.8 GiB for 512 samples with 16 per class, against 87 MiB of output.
All-triplet enumeration converts all pairs the same way. Output order is by
positive pair, then negative pair, and empty inputs produce empty tensors.

Self-comparison removal keeps a pair unless its positive equals the queue slot
or global row of its anchor, `positive == curr_batch_idx[anchor]`, which needs
no host synchronization.

Random triplet sampling draws positives and negatives with row-wise
`torch.multinomial` over masks, in float32 for half-precision weights following
[PyTorch's multinomial CUDA issue](https://github.com/pytorch/pytorch/issues/19900),
with one host synchronization for the maximum count. Tuple-frequency weights
divide each example's `bincount` by the maximum count; with separate references,
only anchors address query weights.

## Numerical choices

Multi-similarity mining needs only the hardest positive and negative per anchor.
Masked row extrema avoid sorting both complete candidate matrices, reducing
selection work from `O(N M log M)` to `O(N M)` and avoiding the two sorted-index
matrices. Explicit candidate masks keep sentinel positions out of the output;
infinite extrema give anchors missing either candidate type no result. The
pair eligibility comparisons are unchanged. Returned pairs use anchor/reference
index order, so a fixed random seed can produce a different capped subset because
sampling follows the new candidate order.

Objectives over softmax probabilities are computed in log space. NCA and
ProxyNCA take the difference of two masked log-sum-exp values; masking with the
dtype's finite minimum keeps gradients finite for rows without positives, which
are excluded by label. NT-Xent, tuplet margin, and lifted structure reduce
negatives per anchor with a segment log-sum-exp (`scatter_reduce` maximum, then
`index_add` of shifted exponentials) instead of a positives-by-negatives matrix,
accumulating half precision in float32. Exponentiating probabilities and adding
a small constant before the logarithm lost float16 hard positives entirely.
NT-Xent subtracts each anchor's maximum negative score before temperature
scaling, then takes softplus of the negative log-sum-exp minus the shifted
positive logit. Subtracting the positive from a completed log-sum-exp lost
small losses in the presence of large common score offsets; shifting before
scaling also avoids rounding away score differences during division.
Tuplet margin uses the positive cosine directly at zero margin. At nonzero
margin, identical and antipodal positives use exact endpoint angles with a
zero angular gradient, while interior cosines retain the paper's derivative.
Moving endpoint cosines inward by a dtype-dependent epsilon changed the loss
substantially in float16 and erased valid near-endpoint gradients at zero margin.

Normalization divides by `max(norm, eps)` with `eps = max(1e-12,
finfo(dtype).tiny)`, computing float16 and bfloat16 in float32 and casting
back. `torch.nn.functional.normalize`'s `1e-12` underflows to zero in float16,
so a zero row produced NaN; even computed in float32, the gradient of a row
below `eps` is `1 / eps` times the incoming gradient and overflows float16.
The float16 `eps` of `2**-14` keeps that factor at 16384, while every other
dtype keeps the `1e-12` of float32.

Unnormalized distances compute and return float32 for low-precision inputs. A normalized
distance is bounded, but a squared Euclidean distance or dot product of embeddings around
300 passes the float16 maximum, so the matrix held `inf` before any loss saw it, and
`inf - inf` then gave NaN or a silent zero depending on the reducer. Fixing that in each
loss cannot work, because the value is already gone. Returning float32 only when a value
overflows would make the dtype depend on the data, so the rule follows the configuration,
and bounded distances keep the memory saving. Every return path follows the distance:
casting a loss back to the embedding dtype restores the overflow after the matrix has
avoided it, and `anchor_batched_backward`, which always computes in float32 working
copies, decides from `normalize_embeddings` because its terms no longer show the
distance's dtype. Autocast is disabled around this path,
because `matmul` would otherwise narrow the widened inputs again.

`SNRDistance` widens low-precision differences and variances before dividing,
then returns the ratio in the existing distance result dtype. Normalized rows
can have a nonzero variance below float16's range even when their variance
ratio is near two. Dividing two rounded zeros then gives NaN, and the default
contrastive reducer filters out the term while its backward pass propagates
NaN. Casting an already-computed variance cannot recover it. The matrix and
pairwise paths share the same calculation; float64 inputs keep float64. This
does not change normalization rounding, define ratios with a truly zero
denominator, or extend the final result dtype's range.

`LpDistance` computes float16 and bfloat16 matrices with `torch.cdist` in
float32 and casts the normalized result, because `torch.cdist` lacks CPU kernels for those
types and expanding every row pair in the forward pass costs memory proportional to
queries times references times dimensions. Always using its direct difference kernel
caused large BF16 time and memory regressions: CUDA backward expands row pairs across
dimensions. The matrix kernel avoids that buffer, but
$\|x\|^2 + \|y\|^2 - 2 x \cdot y$ cancels for nearby rows and can erase their gradients.

Large eager Euclidean calls first compute the matrix kernel, then screen its squared
distances against `8 * dimensions * eps(float32) / eps(input)` times the sum of squared
row norms. Normalized inputs use the conservative bound `2 * (1 + eps(input))**2` for
that sum. This gives rounding error margin relative to the input precision. Any risky
or nonfinite pair sends the whole call through the direct kernel. Recomputing only
selected pairs would introduce a potentially huge pair-by-dimension graph for clustered
inputs. The screen deliberately costs one host synchronization; it avoids that large
graph and retains the existing direct path for numerically difficult batches.

Self comparisons reuse normalized inputs and set their known-zero diagonal explicitly;
otherwise every ordinary batch would trigger the precise path. Distinct duplicate rows
still trigger it. Compiled execution and CUDA graph capture keep the direct kernel,
since they cannot inspect the screen on the host. Reduced float32 matmul precision also
keeps it: TF32 rounding made identical BF16 rows report a distance of 0.0292. These paths
preserve their existing numerical behavior and do not change global precision settings.
Other norms and matrices with at most 25 rows on each side also keep the direct kernel.

For float32 and float64, Euclidean self-comparisons with more than 25 rows
also need the diagonal correction. Rounding in the matrix product can leave
a positive distance even when both operands are the same row. Tensor identity
after preparation proves the diagonal is zero without inspecting device data.
Writing a new result with `diagonal_scatter` costs one matrix but preserves
the distances saved for backward. These dtypes retain the ordinary
`torch.cdist` calculation for all other entries, without a host-side screen.

`LargeMarginSoftmaxLoss` and `SphereFaceLoss` widen low-precision inputs before
taking magnitude norms, and keep magnitude products and scaling in float32
until the completed logits are converted to their existing result dtype.
An embedding norm can exceed float16 even when its cosine-scaled logit fits:
`[60000, 60000]` has norm about 84853, but comparison with `[0.5, 0]` gives a
LargeMarginSoftmax logit of 30000. Casting an already-computed norm cannot
recover it. Conversely, tiny norm products can round to zero before `scale`
restores their representable range, erasing directional training gradients.

The public `get_logits` result dtype follows the original operand promotion, including autocast.
Using the cosine tensor's dtype alone would narrow existing float32 results
under autocast, because the original magnitude factors remain float32. This
keeps normalization's existing rounding and intermediate-gradient range. The
public logit dtype also keeps its existing representable range.

The shared cosine-margin training path widens low-precision cosine values
before applying the target margin and scale, and retains float32 through
cross-entropy and the reducer. At the default CosFace scale of 64, a correctly
classified example can have a loss below half-precision epsilon: evaluating
cross-entropy in half precision rounded the loss and the target-center
gradient to zero. Casting the completed loss cannot restore either one.
Widening before scaling also keeps finite equal-class training logits when
their magnitude exceeds float16's range. The independent binary softplus
reference tests values and both embedding and center gradients for all six
classes sharing this path. Public margin-free logits retain their existing
dtype behavior, and normalization and cosine computation remain unchanged.

Default reductions avoid data-dependent shapes:
`ThresholdReducer` masks and counts, and `DivisorReducer` selects with
`torch.where`. `DivisorReducer` builds the divisor directly in the accumulation
dtype; converting through the default dtype first turned a float64 divisor of
`1e-50` into zero.

`ManifoldLoss` normalizes its graph in log space, because $e^{2s}$ overflows float32 at
$s \approx 44$, a dot product of embeddings with norm around 7, while $\bar{S}$ only needs
the ratio $S_{ij} / \sqrt{D_i D_j}$. It then inverts its random-walk matrix in the
accumulation dtype: float64 inputs retain their precision, while float16 and
bfloat16 inputs use the supported float32 inverse. Narrowing float64 to float32
changed gradients and could round a valid random-walk system to a singular matrix
when $\alpha$ was close to 1. It masks excluded terms with $-\infty$ before
log-sum-exp.
When the context weight is zero, only the embedding-to-proxy affinities are
used. Solving the system against the proxy columns of the identity recovers
exactly those columns of the inverse. This avoids computing the remaining
inverse columns and the disabled context term. The solve retains the same
accumulation dtype and gradients through the graph and proxies.
Its intrinsic and context ranking reductions include the constant one as a
zero logit. This keeps the paper's objective and violation mask while avoiding
an explicit exponential followed by a logarithm. An all-excluded row has only
the constant term, retaining zero value and gradient without an all-infinite
log-sum-exp. `DistanceWeightedMiner` clamps
distances at `cutoff` and works in log space following Section 4 of Wu et al.,
masking ineligible pairs before subtracting each anchor's maximum log weight.
`UniformHistogramMiner` computes low-precision bin positions in float32 and
substitutes a unit range only when all candidate distances are equal. Clamping
every range to the smallest normal value collapsed distinct subnormal values
into one bin, while low-precision multiplication rounded values across bin
boundaries before integer conversion. Sampling uses the original pair indices.
Stable sorting groups candidate positions into ascending occupied bins, then
uniform integer draws select positions within each group with replacement. This
avoids an occupied-bin-by-candidate membership matrix. Duplicate candidate
occurrences remain distinct positions, preserving their sampling weight. The
bin counts are transferred to the host once per positive or negative candidate
set, followed by one device random draw per occupied bin. Random-number consumption and samples for a fixed seed differ
from the former multinomial implementation; the per-bin sampling law is unchanged.
`RankedListLoss` computes its weighted means as softmax-weighted averages over
each anchor's violating set, which cannot overflow. ProxyAnchor applies miner
weights by adding their logarithm inside the log-sum-exp, so a weight
multiplies its exponential term and a zero weight excludes the sample; the
paper defines no miner weighting, and version 2's `w - 1` offset scaled terms
by $e^{w-1}$.

`VICRegLoss` computes its statistics in the promoted input dtype, widened to
float32 for float16 or bfloat16. Squared covariances can exceed the half-precision
range even for inputs around 20, so the result retains the working dtype rather
than casting back. Autocast is disabled over the statistics: widening the inputs
alone still allows the covariance matrix product to narrow again. Mixed-dtype
views retain the wider precision, and the casts preserve gradients to each view.

FastAP widens the distance matrix before bin interpolation and histogram
accumulation. Even normalized distances in [0, 4] can produce an overflowing
float16 histogram product: 299 positives in one bin give a product of 89401,
before the two normalizations recover an average precision of one. The matrix
dtype determines the accumulation dtype, so a caller's float64 matrix is not
narrowed to the embedding dtype. Loss terms remain wide through reduction.

FastAP histograms with at least 32 bins visit four centers around each distance's
insertion point in the original `linspace` grid, then scatter the unchanged
triangular pulses into query histograms. This replaces the bin-by-query-by-item
intermediate with quadratic pair storage and query-by-bin outputs. Two centers
are insufficient: rounded grid spacing can make both neighbors contribute at
an exact center, and dropping a tiny pulse can discard a full-width derivative.
The original `abs`/`relu` expression retains the subgradients at centers and
support endpoints. Input distances are not clamped to the histogram range.

Dense calculation remains for fewer than 32 bins, subnormal bin widths, or
`num_bins * finfo(dtype).eps > 1/8`. The precision bound leaves enough separation
between every second center for the four-neighbor support search; finer grids
can contain repeated centers. An additive NaN-row bias preserves the dense
calculation's propagation through both histogram values and gradients. A
row-wise full-grid reference checks values, gradients, miner weights, support
boundaries, and nonfinite supplied matrices. CPU measurements cover full loss
forward/backward time and unique autograd-saved storage; accelerator performance
requires separate measurement.

## Stateful modules

Cross-batch memory stores detached reference embeddings. Each forward validates
shapes, devices, the enqueue mask, and exact label conversion to `label_dtype`
(a round trip, because `torch.can_cast` accepted int64 to int32 and merged
distinct labels), then builds a snapshot of the occupied queue with the new
rows written, runs the miner and wrapped loss on it, and only then writes the
rows and advances the cursor. A failing call leaves the queue unchanged, and
snapshots keep tensors saved for backward valid across later forwards. Queue
buffers follow module placement; under autocast, the batch is converted to the
queue dtype while preserving anchor gradients. The cursor and filled flag are
saved under a `queue_state` entry by registered state-dict hooks, so checkpoints
restore the next loss and load with `weights_only=True`.

Dynamic soft margin weights distance differences by a running cumulative
histogram updated in place with detached statistics, following Zhang et al.,
[Learning Local Descriptors With a CDF-Based Dynamic Soft Margin](https://openaccess.thecvf.com/content_ICCV_2019/papers/Zhang_Learning_Local_Descriptors_With_a_CDF-Based_Dynamic_Soft_Margin_ICCV_2019_paper.pdf),
and the [authors' implementation](https://github.com/lg-zhang/dynamic-soft-margin-pytorch).
Each batch histogram is normalized before momentum, bin centers include both
endpoints of `[min_val, -min_val]`, and out-of-range observations saturate their
weights without clipping the loss.

P2SGrad renormalizes its weight rows in place under `torch.no_grad()` and uses
a differentiable clone for each computation, so parameter identity is stable
and multiple forwards can precede one backward.

## Scope

Modules do not record diagnostic statistics; forward passes return tensors and
leave no side-effect attributes, which avoids host synchronization. Callers
compute diagnostics from returned indices and distance matrices or with forward
hooks. Training orchestration, checkpoint helpers, and logging integrations are
outside this boundary. Mathematical definitions and paper references live on
the component pages; upstream provenance for reference tests is in
`THIRD_PARTY_NOTICES.md`. The development baseline uses current PyTorch;
compatibility with obsolete PyTorch releases is not a requirement.

## Self-comparisons in a reference set

`CrossBatchMemory` and the local-anchor distributed wrapper hand a loss a
reference set that contains the anchors, and describe the exclusion with a pair
tuple that leaves each anchor's own row out. `NCALoss` reads tuples only as
weights, so it kept that row: a positive at distance zero, whose term dominates
both sums. The loss and its gradient then vanish as `softmax_scale` grows, and a
query with no other positive counts as valid.

The tuple cannot carry the exclusion. After a miner has run, a missing pair may be
a self-pair or a pair the miner dropped, and comparing vectors would also remove
distinct duplicates. The wrapper knows the row, so it passes `self_idx`. Support
is a class declaration for the reason given for `supports_mat` below: a loss that
ignored the argument would train on the wrong objective without raising.

## Shared distance matrices

Issue #211 asked to compute one distance matrix for a miner and its losses. Issue
#697 asked to pass per-call metadata, such as embedding ids, to a custom distance.
One caller-owned matrix addresses both, so `forward` on losses and miners takes an
optional keyword-only `mat`. Per-call metadata stays in application code and no
signature on `BaseDistance` or `compute_mat` changes.

Support is a class declaration, `supports_mat`, not a guess from a signature. A
class that does not read a batch-by-reference matrix raises rather than ignoring
`mat`, because an ignored matrix would silently train on different values. The
base `compute_loss` and `mine` signatures do not change, so custom subclasses keep
working; only classes that declare support receive a `mat` keyword, and the base
class calls them through a cast because the override adds it. Wrappers that build
their own reference or gather inputs have no `mat`: a caller's matrix would not
describe the rows they compare.

The gradient rules follow from how the modules run. Miners run under
`torch.no_grad()`, so a matrix computed inside one has no graph, and a loss built
on it would train nothing without raising; a loss therefore checks for a graph when
its inputs are tracked. Losses sharing a matrix share its graph, so their sum takes
one `backward()`. No module caches a matrix on itself or on the distance. A cache
keyed on tensors retains graphs between steps, goes stale after in-place updates,
and hides which matrix a loss used. Tests establish that modules do not change
`mat` in place, that no module keeps a reference, and that every declaring class
reads `mat` instead of its distance. The receiving module's `distance` still decides
orientation through `is_inverted` and `margin`. A matrix from another distance
cannot be detected, so this is a documented caller obligation.

`TripletMarginLoss(swap=True)` needs reference-to-reference distances, which `mat`
does not hold. Falling back to `distance.pairwise` would mix the caller's matrix
with values from a distance that lacks the caller's metadata, so it raises.

`docs/benchmarks/reused-distance-m1-pro-v3.json` measures the saving for a miner
and two losses on one CPU thread, with no encoder, as the median of five
interleaved rounds:

| Batch size | Cosine saving | Lp saving | One matrix, forward and backward   |
| ---------- | ------------- | --------- | ---------------------------------- |
| 128        | 20.4%         | 8.9%      | 0.11 to 0.16 ms of about 2 ms      |
| 512        | 16.9%         | 3.8%      | 0.75 ms of about 25 to 30 ms       |
| 2048       | 9.6%          | 2.6%      | 13 to 14 ms of about 400 to 540 ms |

Repeated distance computation is a minor CPU cost that shrinks as batches grow,
because mask construction and pair selection dominate. A whole training step with
an encoder would save a smaller share. #697 is the stronger reason for the API,
because it had no alternative besides mutating the distance object before each call.

On an NVIDIA A40 at 128 dimensions and batches of 128, 512, and 2048, one reused matrix
took 0.83 to 0.87 of the separate time for cosine similarity and 0.79 to 0.97 for
Euclidean distance, where the ranges overlap at 512. Peak memory was 0.3% to 8% lower.

## Bounded mining output

Issue #193 asked miners to limit how many tuples they return. `tuples_per_anchor`
lives on `BaseMiner`, so every miner gains it, including custom miners that forward
the keyword. It applies after `mine`, because the miner's selection rule is the
contract; sampling candidates first would change which tuples are hard. Per-anchor
sampling keeps anchors represented, which a global `num_tuples` would not: a global
cap draws mostly from the anchors with the most hard tuples. It samples without
replacement, since a repeated tuple only reweights the loss. The option bounds what
a loss receives, not the miner's own candidate enumeration. `triplets_per_anchor` on
triplet losses stays, because it draws from labels without a miner and has different
semantics.

## Anchor-batched gradients

Issue #586 asked for loss batching as a utility. A loss cannot do this from inside
`forward`, which must return one differentiable scalar, so the graph it returns
holds every chunk at once. `anchor_batched_backward` owns the backward pass instead:
it backpropagates each chunk to a detached leaf, then passes the summed gradient
through the encoder once.

Exactness decides the design. The reduced objective is
`sum(elements) / count` for each term, and both come from the whole batch, so a mean
of chunk means is wrong whenever chunks differ. Each term therefore accumulates
its sum, count, and gradient, and the division happens after the last chunk. A term
needs its own gradient buffer because terms have different denominators. Self-pairs
are removed through explicit candidates, because a supplied reference set means
"no self-exclusion" everywhere else.

`decomposes_by_anchor` is declared per class because shape cannot reveal it.
`IntraPairVarianceLoss` returns per-pair elements yet subtracts a mean over all pairs,
and batching it changed values by 28% and gradients by 47% in the probe that selected
the supported set. Losses are admitted only after matching a full batch; reducers are
admitted by exact type, because a subclass could change the denominator.

Gradient state is part of the contract, because optimizers read it. Autograd reaches
more than the embeddings: the loss's learnable parameters, such as a custom distance's,
get accumulated and delivered the same way, or they would silently stop training. A
term whose elements are all filtered out still backpropagates, which yields zeros and
not `None`, because `AdamW` applies weight decay to a zero gradient and skips a `None`
one. A term with no elements at all is skipped, as `BaseReducer` does, and a parameter
that no term reaches stays `None`. The embeddings always receive at least zeros, as
they do from the reducer's `zero_loss` start value.

Chunks differentiate private copies, never the live parameters. A chunk's gradient is
an intermediate value: it has no denominator yet, so at float16 a sum over tuples
overflows before normalization even within a single chunk, and a tensor hook on the
parameter would run on every chunk and again at delivery. `torch.func.functional_call`
swaps widened, hook-free copies in for each chunk and restores the originals even when
a chunk raises, and the final `backward` delivers the normalized gradient to the live
parameter once, cast to its dtype. Rejecting hooked or low-precision parameters would
have been simpler, but both are ordinary PyTorch usage that a full `backward` handles.

Widening must not change what the input dtype selects. `torch.cdist` picks a different
kernel for low-precision rows, and normalization uses a larger `eps` for float16, so
float32 copies once changed the objective: entries near 1000 gave a triplet loss of 0.113
against 0.0177, and default NT-Xent on rows of norm `2e-5` gave 9.23 against 3.81.
`_common.widened` therefore returns a `Tensor` subclass that records the source dtype,
and both sites read it through `input_dtype`. The dtype has to belong to the tensor.
Widened float16 queries and float32 references look the same, so a dtype held for the
call gave references the query's `eps`: small float32 references lost their full-loss
value of 0 and gained a gradient of -8192. Identity would not work either, because
`swap` reads indexed copies of the references, while PyTorch carries a subclass through
slicing, indexing, and normalization. The bfloat16 class derives from the float16 one,
because PyTorch refuses to combine unrelated subclasses and a full loss accepts those
two dtypes together. The tags end at the function's return, so callers and tensor hooks
receive plain tensors.

Both behaviors cost something, and only for low-precision inputs. On an NVIDIA A40 with
float16 rows of 128 dimensions and chunks of 16, the direct kernel raised the peak memory
of anchor-batched triplets from 12 MiB to 55 MiB at 2048 rows, against 2118 MiB for a
full `backward()`. Python dispatch on tagged tensors raised NT-Xent's time by about a
third, from 1061 ms to 1403 ms at 2048 rows, and triplet ranges overlapped. Float32 and
float64 inputs carry no tag.

The function also leaves autocast. Under ambient float16 autocast, `matmul` narrowed the
matrix, so the loss terms were float16 and their running sum became `inf` for an NT-Xent
loss of 6.36 at 256 rows. Summing in float32 alone fixed that value, but kept float16
rounding in the chunk graph: the loss stayed up to 0.03% from float64. Leaving autocast
has to cover `autograd.grad` as well as the forward pass, because backward formulas run
in the caller's thread and autocast narrowed them too, which left float32 gradients 0.4%
off. A full loss under autocast keeps its own rounding, so the two differ by that
rounding. Inputs that only autocast could combine, such as float32 queries with float64
references, raise instead of being promoted, because that mix has no demonstrated use.

Running chunks in the original dtype would match the forward pass by construction, and
was rejected on measurements. Gradients of a chunk's sum overflow float16, and dividing
by the chunk's count still overflows when the full gradient is finite, because that
gradient can be many chunks' share. Dividing by the count times the number of chunks
stays finite, but the per-tuple seed `1/scale` then rounds to a float16 subnormal: at 512
rows, triplet gradients were 5% from float64 against 1.5% for the full loss, and past
`2**24` tuples the seed is zero. The large batches this function exists for would have
paid for that. Float32 chunks keep the normalization and kernel, and leave out float16
rounding of the normalized matrix. In a sweep of the supported losses over distances,
row scales, and both low-precision dtypes, 503 of 592 cases matched the full loss within
tolerance, and 82 of the other 89 were closer to float64 than the full loss was. The
last 7 are cosine losses on rows too similar for float32 to resolve, where a full loss
on float32 input has the same kind of error.

Other memory is untouched: the encoder graph and the gradient remain whole, and each
term holds one `(N, D)` gradient buffer.

Measured on an NVIDIA A40 at 128 dimensions and batches of 128, 512, and 2048, chunks
of 16 anchors lowered peak memory by 59% to 99% and took 10 to 92 times as long, so the
function trades time for memory and is not a default. `tuples_per_anchor=32` lowered
peak memory by only 3% to 6% for a mined triplet step, with no consistent time saving,
because it bounds what a loss receives and not the miner's candidate enumeration.

## Decoupled contrastive loss

`DecoupledContrastiveLoss` shares `NTXentLoss`'s pair layout: one element per positive
pair, with negatives grouped by anchor. It does not shift scores by the largest
negative, because that shift exists to keep `softplus` accurate, and nothing here
compares a positive with a sum containing it. An anchor without negatives has no
defined objective, so its pairs are removed instead of contributing the infinite
logarithm of an empty sum. Its default reducer must keep negative values, which the
objective can take.

`decomposes_by_anchor` is set per instance for this loss. Equation 7 normalizes DCLW's
weights by a mean over all positive pairs, which is a batch statistic, while equation 6
has none. The weights stay in the graph because the paper writes no stop-gradient.

## Selectively contrastive triplet loss

The paper's equation and the authors' code differ, so the defaults follow a stated
rule: the equation decides behavior unless it leaves a setting open. Equation 1 omits a
temperature, but cosine similarities in `[-1, 1]` at a unit temperature give weak
gradients, so the default is the code's 0.1, with `temperature=1` recovering the
equation. The code's extra `Neg > 0.8` hard rule changes which case applies, so it is an
opt-in `hard_threshold`. Mining stays a separate miner rather than a built-in selection,
so the loss composes with any tuple source. The loss rejects non-inverted distances,
because the hard case minimizes the value directly, and minimizing a distance would pull
the negative closer without any error. The authors' repository has no license file, so
the implementation comes from the paper; their code served only as a numerical
cross-check outside this repository.

## Spherical embedding regularizer

Issue #346 asked whether SEC duplicates `CenterInvariantRegularizer`. It does not. The
center invariant penalty compares squared norms, so its gradient grows with the cube of
the norm, while SEC compares norms, with a gradient linear in the deviation. The tests
show that neither is a rescaling of the other. SEC computes on the raw row, so it needs
unnormalized embeddings, which is where the losses' distances leave them. It needs no
`distance` argument, because equation 17 is defined only on the Euclidean norm.

SEC also retains its accumulation dtype after reduction. Casting the scalar
back to float16 made the variance of norms 1 and 1001 infinite before a
regularization weight of 0.0001 could produce the finite penalty 25. Small
variances could likewise round to zero before a large weight restored their
range. Returning the reducer's result preserves both cases and follows the
same widened-scalar contract as the center-invariant regularizer.

## Class centroids

`CentroidTripletLoss` was removed in version 2 because classes of different sizes crashed
it. Its `(class, sample)` padding appended index 0 for missing samples, which put another
class's row into each padded slot, as pgrosjean found in #451, and reshaping tuples then
failed whenever the tuple count was not divisible by the classes. Version 3 has no padding.
`_common.class_centroids` computes class sums with `index_add`, and the leave-one-out mean
of a row is its class sum minus the row. Cost is linear in the batch, with one
`(rows, classes)` distance matrix and no per-sample centroid loop.

`CentroidTripletLoss` computes in float32 for low-precision inputs and stays there through
the reducer. The default squared distance can overflow float16 for valid embeddings even
when the result fits, and `inf - inf` is a NaN that `AvgNonZeroReducer` filters out, so
casting back early would silently return zero with zero gradients. It also keeps very small
`softplus` values from rounding to zero and leaving the reducer's count.

Singletons are skipped rather than raising, as version 1 did. Batches with an occasional
singleton are ordinary in long-tailed training, and raising stops a run at a random step
for a row that simply has no objective. The row still contributes a negative centroid,
because a centroid of one sample is well defined. `swap` and `triplets_per_anchor` were
not restored: the paper defines neither, and every anchor-class triplet is cheap here.

`GE2ELoss` shares that helper but normalizes first, because equation 4 defines centroids
over unit vectors. Averaging raw embeddings would let large embeddings dominate a class's
centroid, and leave-one-out on every class would stop scoring negatives against the
centroids that equation 9 specifies. The own-class score replaces one entry of the
matrix, so negatives use a single `(rows, classes)` comparison. `w > 0` comes from
training `raw_w` with `w = softplus(raw_w)`. A forward clamp was tried first and is wrong: its
derivative is zero below the boundary, so one step past zero left `w` with no gradient and
embeddings with almost none, and training stopped. Softplus cannot cross zero and always
has a gradient. It suits this loss better than `exp`, because its chain-rule factor is
nearly 1 at the paper's scale, so updates there match training `w` directly, while `exp`
rescales every update by `w`.
The softmax variant cancels the common bias before forming logits, since adding
it can round away class differences before log-sum-exp sees them. Cross entropy
subtracts the row maximum before evaluating log probabilities, retaining the
loss even when a large scale gives every class the same large score. A zero
multiple of `b` retains its documented zero gradient and optimizer connection.
The contrast variant keeps the bias because it changes both sigmoid terms.

## Center loss

Algorithm 1 of Wen et al. updates centers by equation 4, with a `1 + n` denominator, not
by the gradient of `L_C`, which has no denominator and grows with the class's batch count.
A `Parameter` would let an optimizer apply that different rule, so `centers` is a buffer
and no gradient reaches it.

The update is an explicit method rather than a side effect of `forward`. `forward` runs for
evaluation, for several micro-batches of one step, and under checkpointing, and each of those
would otherwise move the centers a different number of times. It also avoids the failure in
#731: writing to a tensor a pending graph has saved raises at `backward()`. The loss
indexes `centers` into a new tensor, so a later in-place update does not touch the graph,
and a test confirms that either order works. The cost is that a caller who forgets the
call trains against random centers, which is why the docs state it first.

The loss stays in float32 for low-precision inputs, unlike most losses, because features in
this paper's setting reach hundreds, and half a squared distance then exceeds the float16
range for one row even when the reduced value fits.

## Resolved reports

#731 was a library defect in version 2, not caller ordering. Its `update_histogram` ran
with gradients on, so `self.hist_` kept the batch's graph alive into the next step. The
next `backward()` then walked the previous step's freed graph and raised "second time", and
adding `retain_graph=True` moved the failure to the previous step's weights, which the
optimizer had changed. Running the same training loop on v2.9.0 produces both errors in
that order. Version 3 updates the histogram under `torch.no_grad()` into a buffer, and
`weigh_loss` reads a cumulative sum that is a new tensor, so later updates cannot touch a
pending graph. The tests pin this, with several forwards before `backward()`.

#723 has not been reproduced. It reported mixed-label pairs on MPS with library 2.6.0 and
PyTorch 2.2.1 on macOS 14.4, and printing a tensor made the fault disappear. Those same
library and PyTorch versions gave only valid pairs on MPS here on macOS 26, as did v2.9.0
and version 3 on PyTorch 2.14, so a cause cannot be named. The reported code path no longer
exists: version 3 builds masks with out-of-place `masked_fill`, not in-place writes
to a cloned matrix. The MPS tests use the reporter's matrix through `mat`, so CPU and MPS
compare identical inputs.

## Rank-N-Contrast

Each anchor has `M` denominators, and each is a suffix of the row sorted by target distance.
`logcumsumexp` over the reversed row computes them all at once, and `searchsorted` maps a
tied group to the first member's suffix, which keeps equal distances together as the `≥`
in `S_ij` requires. Evaluating each denominator separately would cost `O(N^3)`, as the
authors' code does.

Scores of one sign are shifted toward zero by their smallest absolute value before
temperature division. A large common offset otherwise erases the small log-normalizer
when `logcumsumexp` adds it to the scores, and the final subtraction cannot recover it.
Three equally distant references with distinct target distances should contribute
`(log(3) + log(2)) / 3`;
float32 distances of `1e8` previously produced zero and incorrect input gradients.
The shift is detached, preserving the objective's gradients. It never increases a
score's magnitude, and mixed-sign rows are unchanged. Subtracting the maximum from
every row would instead move a near-zero suffix far from zero and could overflow
opposite-sign finite scores. Shifting before division also avoids overflow caused only
by a common offset at a small temperature. The suffix algorithm and its complexity
stay the same; the shift does not promise exact arithmetic for arbitrary within-row
dynamic ranges.

Targets are not cast to the embedding dtype, unlike most label handling here, because
order is the whole objective, and target distances are computed in float64 for the same
reason. Keeping targets in their own dtype is not enough: `|y_i - y_j|` and the L1 sum
round too, and two different distances that round to one value become a tie that changes
the denominators and the gradients. That also affects float32 targets of ordinary size,
so widening only float16 would leave the defect in place. MPS has no float64, so ranking
runs on CPU there and only the resulting indices return, since an exact ranking is worth
one small transfer. The move and the cast are separate calls on purpose: on PyTorch 2.14,
`tensor.to("cpu", torch.float64)` from MPS silently returns zeros, which would make every
target tie. Integers are rejected rather than converted for the same
reason. `label_ndim` is an instance setting because this loss alone accepts either shape,
and `indices_tuple` is rejected because the set `S_ij` is defined over the whole batch. The
authors' repository has no license file, so the implementation comes from the paper, and
their code served only as a numerical cross-check outside this repository.

## Class-weighted reduction

`ClassWeightedReducer` multiplies and averages float16 and bfloat16 losses in
float32, then returns the scalar in the losses' dtype. Weights are converted
directly from their stored dtype to the accumulation dtype. Converting them to
the losses' dtype first can round a nonzero coefficient to zero before a large
loss makes its product representable. Multiplying before widening also makes
`40000 * 2` overflow float16 even when the final batch mean fits. The buffer
keeps its original precision, and float32 and float64 reductions are unchanged.

## Center-invariant accumulation

`CenterInvariantRegularizer` widens float16 and bfloat16 inputs before taking
norms, squaring, and subtracting their mean, and retains float32 through the
reducer. Low-precision norm rounding otherwise changes the objective: centers
`[16, 0]` and `[17, 0]` in bfloat16 produce 64 instead of 68.0625. Norms around
300 also have squares outside the float16 range even when the final loss fits.
Casting the already-computed norms would keep their rounding; casting the loss
back before reduction would reintroduce overflow. Float32 and float64 behavior
and the configurable Lp norm are preserved.

Both individual penalties and the reduced scalar can exceed float16's range.
For centers `[0, 0]` and `[50, 0]`, the loss is 390625 while its input gradients
remain representable. Keeping the scalar in float32 lets a later regularization
weight scale it without first turning it into infinity.

## Distance-free regularizer statistics

`LpRegularizer` and `ZeroMeanRegularizer` widen float16 and bfloat16 inputs
before computing norms, powers, or row sums, and retain float32 through the
reducer and returned scalar. Their penalties are unbounded: an individual
row can overflow float16 even when the mean fits. The loss applies a
regularization weight only after calling the regularizer, so narrowing the
scalar before returning would also discard a representable weighted penalty.

The norm power can corrupt gradients as well as values. For one row
`[40000, 40000]`, squared L2 regularization with weight `1e-5` should contribute
32000 with gradient `[0.8, 0.8]`. In float16, the intermediate derivative of
the power already overflows before the weight can scale it. Widening before
the norm keeps that chain representable. Float64 inputs are not narrowed,
custom reducers receive the wider terms, and empty reductions keep the
existing differentiable zero in the input dtype.

## RegularFace without another center

`RegularFaceRegularizer` emits no loss term when the similarity matrix has
fewer than two columns. An empty batch has no argmax; a singleton has no
non-self neighbor and must not penalize its own similarity. Returning an empty
loss dictionary uses the reducer's differentiable-zero contract, so backward
still produces an empty or zero input gradient. The distance runs first to
preserve its input validation. Two or more centers retain the existing
nearest-neighbor objective, including negative similarities.

The diagonal is excluded from the nearest-neighbor search with negative infinity.
The finite minimum of the input dtype does not fit when autocast returns the
similarity matrix in float16 or bfloat16 for float32 weights, and filling it
raised an overflow error. Negative infinity is representable in every floating
dtype, so the exclusion does not depend on which dtype the distance returns.

## ArcFace linear-branch gradients

ArcFace's monotonic continuation is linear in the target cosine. Reconstructing
that cosine with `cos(acos(clamp(cosine)))` discarded its derivative at rounded
endpoints. For the float16 embedding `[1, 0.01]` and target center `[-1, 0]`,
the target center received no gradient and the embedding's directional gradient
was halved, although both were finite. Using the original cosine in this branch
retains the intended derivative. Zero margins use the same direct identity,
including class-specific zero margins in DynamicArcFaceLoss. The angular branch
and the existing monotonic switch remain unchanged. Tests compare both embedding
and proxy gradients with an independent cosine cross-entropy objective at rounded
endpoints, in addition to checking target-logit values and derivatives.

## Weighted triplet sampling range

Negative-sampling weights define relative probabilities. Casting finite double
weights directly to float32 made rows of weights 1e-50 or 1e50 produce no
triplets: the first underflowed to zero, while the second introduced infinities
and `0 * inf` in masked positions. Masking first and dividing each row by its
largest eligible weight preserves the distribution before the sampling cast.
An all-zero eligible row stays empty, and empty comparison axes avoid a maximum
over an empty dimension. No additional host synchronization is needed. Exact
seeded weighted draws can differ from earlier versions because the multinomial
inputs are now rescaled; the relative sampling probabilities are unchanged.

## MultiSupCon matrix precision

The caller-owned distance matrix can have greater precision than the embeddings.
MultiSupCon must preserve that precision when selecting its working dtype for
label overlaps and log probabilities. Choosing solely from the embeddings cast
a double matrix to float32; with scores near 1e8, ordinary subunit differences
disappeared and a nonzero loss became zero with zero matrix gradients. The working
dtype now promotes the embeddings and resolved matrix together before widening
low-precision arithmetic. Loss terms retain at least float32 through reduction; float64 matrices stay float64. Independent
row-wise log-softmax references cover square and rectangular matrices, distance
and similarity orientation, restricted pairs, and fractional Jaccard weights.

## Batch miner boundary masks

BatchEasyHardMiner previously filled excluded entries with the largest or
smallest finite value of the matrix dtype. A valid candidate at that value tied
the exclusion sentinel, so argmin or argmax could select a self-comparison,
wrong-label pair, or pair absent from the supplied candidates. Infinite mask
sentinels separate excluded entries from every finite candidate. Rows without
candidates still use the existing eligibility mask, so their sentinel values
never become returned pairs. BatchHardMiner inherits the same selection fix.
The all-pairs strategies share one inclusive range filter, keeping positive and
negative selection consistent without duplicating range branches in the miner.

## NCA score offsets

NCA and ProxyNCA share one normalization path. Two independently computed
log-sum-exp values can round to the same large score even when their difference
is nonzero. Four equidistant float32 simplex vertices of magnitude 10000 give
zero loss and incorrect gradients instead of log(3). Removing the eligible-row
score maximum before scaling preserves that difference and prevents a common
offset from overflowing the scaling step. Positive-free rows are removed before
using infinite masks, so no all-masked reduction contributes an undefined
gradient. The proxy objective uses the same fix and is covered by closed-form
embedding and center-gradient references.

## RankedList temperature scaling

Softmax cannot repair logits that already overflowed during temperature
multiplication. Float16 violations of 0.7 and temperature 100000 produced NaN
losses and gradients, although the weighted average remains 0.7. Widening the
matrix before computing violations and centering eligible scores before
multiplication prevents this intermediate overflow. Negative temperatures use
the opposite score direction; empty eligible sets keep a finite zero offset and
retain their zero contribution. Low-precision losses retain float32 through the
reducer rather than narrowing their weighted averages prematurely.

## InstanceLoss scaling and cross-entropy

InstanceLoss widens low-precision similarities before scaling and cross-entropy,
retaining float32 through reduction. At the default gamma of 64, a score gap of
10 can round a float16 cross-entropy to zero and erase the target-score gradient.
A gap of 20 also erases negative probabilities before multiplication by gamma
can restore a representable embedding gradient. Wider arithmetic avoids those
early roundings. Scaling two identical float16 embeddings by gamma 100000
previously produced infinite logits and NaN loss, although the objective is
log(2) with zero embedding gradients. Keeping wide per-query terms also prevents
overflow before their batch average. Binary softplus references independently
check losses and gradients; the label-rank target convention remains unchanged.

## PNP penalties near zero

Well-separated positives naturally produce very small soft negative ranks at
the paper's temperature 0.01. Adding these ranks to 1 erased Ds, Dq, and Iu
losses. Ib additionally subtracted nearly equal values and could replace a
penalty near 8.76e-27 by 4.71e-14 in float32, with a zero gradient. Log1p keeps
the logarithmic increments; negative expm1 computes each Dq penalty before
averaging instead of subtracting the final mean from 1. For abs(b * rank) below
0.001, the Ib series through degree six has relative truncation error below
3e-16. Its input is masked before evaluation so an unused high-order polynomial
cannot overflow and contaminate backward. One hundred decimal digits provide
an independent reference for every variant's values and analytic gradients.

## SoftTriple center temperatures

The softmax over centers must normalize before a temperature division can
overflow. Equal cosine similarities near 0.707 with gamma 1e-5 previously
produced infinite float16 logits and NaN class scores, losses, and gradients.
Widening low-precision similarities preserves the weighted sum, while subtracting
a class-wise maximum before division also handles finite float32 similarities
whose scaled values overflow. The returned class scores still represent the
weighted raw similarities. Independent per-class float64 formulas and closed-form
equal-center gradients verify the objective and the trainable center updates.

## NormalizedSoftmax temperature scaling

A finite cosine similarity can exceed float16 range after division by a small
temperature, even when the cross-entropy and its gradients are representable.
Equal cosine scores near 0.707 at temperature 1e-5 must yield log(2) for two
classes rather than NaN. Widening the distance output before division preserves
that objective while keeping the public get_logits values at their documented
absolute scale. Per-example cross-entropies remain in the accumulation dtype through the
reducer. Training uses the public get_logits method so overrides and inference
share the same logits. The loss does not subtract an unreported offset from public
logits. Closed-form equal-class gradients, an independent squared-distance
objective, and optimizer updates cover the embedding and class-weight paths.

## DynamicArcFace margin normalization

Absolute inverse powers can underflow together or round to the same value,
making the margin range zero even for distinct positive class counts. Relative
logarithms preserve count ratios without an irrelevant absolute scale; forming
the integer difference first also preserves adjacent int64 counts above 2^53.
The normalized fraction is exp(-a) * expm1(a - A) / expm1(-A), where a is the
scaled log ratio and A its maximum. Nonfinite scaled exponents represent zero
relative weight. Below A=1e-8, the first-order expression
(1 - log_ratio / max_log_ratio) * (1 - a / 2) avoids subnormal division with
second-order error below double-precision rounding. A 400-digit decimal
reference verifies the power law and endpoints before margins enter training.

## Distance-weighted density arithmetic

Per-anchor normalization happens after the inverse-density log weight is
formed. With float16 distances, dimension factors could overflow that earlier
calculation; filtering nonfinite log weights then silently discarded eligible
anchors. Distances at the 0.5 cutoff in 131072 dimensions reproduced four valid
anchors becoming an empty result. Widening the distance before the density
formula retains those candidates. This is independent of the existing row
normalization and strict-cutoff corrections; neither can recover a candidate
already lost to a nonfinite density value.

## Decoupled contrastive score offsets

Subtracting an absolute positive score from an absolute log partition can erase
a nonzero DCL objective: four equal raw float32 scores at 1e8 produced zero
instead of log(2). A negative maximum is removed from every score in an anchor
before dividing by temperature. The centered log partition and attraction then
preserve their difference without reintroducing that offset. DCLW adds back the
exact weighted-positive correction (weight - 1) times the uncentered positive
score, so its original objective and cross-positive gradients remain intact.
One hundred decimal digits independently verify values and analytic derivatives
for both similarity polarities, multiple positives, rectangular references,
weighted variants, and both mean and sum reducers.

## Intra-pair variance precision

Rounding a pair mean to float16/bfloat16 before subtraction changes which
squared hinge is active. Two adjacent half-precision scores near 0.5 produced
zero positive variance or four times the negative variance, with zero or doubled
gradients. Widen only the selected pairs before forming their mean and retain
that dtype through epsilon adjustments, squaring, and reduction. Independent
float64 pair equations cover both distance polarities and both term types,
including nonzero reducers and large finite pair differences.

## P2SGrad near-center residuals

A low-precision cosine can round to one before its one-hot residual is formed.
For embedding [1, 0.02] and center [1, 0], both the parameter and embedding
gradients vanished despite being representable. Widen normalization and matrix
multiplication, disable autocast for that multiplication, and form the residual
before returning the original scalar dtype. Keep the original normalization
epsilon for zero/tiny inputs and retain the weight clone needed by accumulated
forwards. Independent float64 equations verify values and both gradients;
a parameter update and CPU autocast cases demonstrate a retained learning signal.

## Circle adaptive-weight multiplication

Widen low-precision pair scores before forming adaptive weights and logits.
At margin 0.5, gamma 1e5, and similarity 0.5, both mathematical logits are zero
but a half-precision intermediate coefficient overflowed before multiplication
by zero. The default nonzero reducer returned zero while backward produced NaN.
Closed-form boundary values and derivatives, ordinary-scale controls, and
independent rectangular pair equations cover this calculation without altering
the detached-weight objective. Per-anchor terms and their reduction retain the
accumulation dtype, because narrowing a large anchor term before averaging can
still overflow an otherwise representable batch loss.

Large absolute float32 logits also degraded log-sum-exp gradients: a negative
logit of 9000 with two equal candidates gave unequal-to-half softmax factors
after backward subtracted the rounded log partition. Center each selected
partition first, then combine its detached offsets before the centered sums.
The closed-form derivative check remains at its original precision tolerance.

## Normalization before norm overflow

A finite vector can have an overflowing intermediate norm even when its unit
direction and derivatives are representable. Divide by a detached maximum
magnitude before evaluating the configured p-norm, and express the original
epsilon in those coordinates. Detachment does not change the derivative of
normalization because the scale cancels algebraically. Preserve p=0 count
normalization and empty feature axes separately. A 100-digit Decimal norm and
analytic Jacobian verify values and gradients without using the production
rescaling formula; existing zero/tiny-row tests retain the epsilon contract.

## Scaling and normalization boundaries

Centering before temperature scaling preserves small differences beside a large
common offset. Opposite finite extremes can instead overflow the subtraction
itself. For a temperature with magnitude above one, `shifted_division` uses
individually divided operands only where the raw difference is nonfinite; all
finite differences retain centering before division. NCA applies the same rule
for multipliers below one. These paths preserve both offset cancellation and a
representable scaled span without promoting every float32 matrix to float64 or
reading device values on the host. SoftTriple selects its offset direction from
the temperature sign.

Shared normalization owns both overflow scaling and the input-specific epsilon.
Its optional output dtype lets P2SGrad retain accumulation precision without
reimplementing normalization or losing the half-precision epsilon. Distances
continue to request their ordinary result dtype. Low-precision per-example loss
terms whose batch mean can be finite remain wide through reduction; this also
keeps reducer thresholds from seeing prematurely rounded values.

## Normalization work

A dtype-and-shape bound establishes when the accumulation norm cannot overflow:
`input_max <= (accumulation_max / dimensions) ** (1 / p)`. Those inputs use the
ordinary PyTorch normalization directly. This includes practical float16 L2
workloads accumulated in float32 and avoids extra reductions without inspecting
device values. Other finite positive norm orders retain the shared scaling path.

NormalizedSoftmax delegates class-weight normalization to a distance that already
normalizes its inputs. It normalizes weights explicitly only when that distance
leaves inputs unnormalized. This removes a duplicate reduction and applies the
documented epsilon once, including weights whose norms are below epsilon.

## Supervised contrastive log probabilities

SupCon and MultiSupCon share a masked log-softmax over each anchor's eligible
pairs. Subtracting an uncentered log partition from large scores loses both the
log probability and its gradient: three equal float32 scores of 1e8 must give
log(3), not zero. Choose a detached offset from eligible scores before temperature
division, so excluded self-comparisons or mined-out references cannot move the
normalization outside the useful precision range. Removing an offset after
division would still allow finite scores to overflow at small temperatures.

The temperature sign selects the offset direction, and `shifted_division`
preserves representable spans between opposite finite extremes. Low-precision
arithmetic widens before normalization and remains wide through reduction.
Returning terms to float16 would turn a finite 100000 term into infinity before
a batch mean or later weighting could use it. Empty reference axes and fully masked
rows avoid an all-negative-infinity softmax. Positive averaging masks unused
log probabilities before arithmetic; MultiSupCon also masks zero Jaccard weights
before multiplication while retaining their positive-count contribution.
Closed-form equal-score values and gradients, float64 cosine references, and
restricted-pair reference calculations verify the public loss entry points,
including separate reference embeddings and unused rows.

## Angular miner normalization reuse

Angular mining previously normalized every gathered anchor, positive, and
negative separately, repeating row normalization for every triplet. When the
three triplet columns contain more rows than the query and reference batches
together, normalize each source batch once before gathering. A shared query and
reference tensor reuses one normalization. Otherwise, keep per-triplet
normalization so sparse candidate lists do not scan unused embedding rows. The
choice uses tensor lengths without inspecting device values; the angle formula,
input-specific normalization epsilon, and candidate ordering are unchanged.

Normalize contiguous source rows to preserve the reduction layout of the former
gathered rows, including transposed inputs. Batching normalization can still
change floating-point reduction association on devices whose reduction kernel
depends on the batch shape. Angles within rounding error of `alpha` can therefore
cross the strict threshold; bitwise equality across devices is not guaranteed.

## SmoothAP small penalties

The positive rank and total rank become nearly equal when few negatives outrank
a positive. Computing `1 - AP` after division can therefore round a representable
penalty to zero. The equivalent negative-rank mass divided by total rank avoids
that cancellation. Rank arithmetic uses float32 for float16 and bfloat16 scores,
and loss terms stay wide through reduction. Narrowing first can underflow a
positive penalty and remove its representable gradient when a nonzero reducer
selects queries. Independent float64 precision
formulas cover caller-owned matrices and normalized embeddings at the default
temperature, together with empty queries, missing positives, and no negatives.

## Sparse center distances

For unit-length centers, `sqrt(2 - 2*cosine)` equals their Euclidean distance.
The cosine form loses nearby differences when the dot product rounds to one,
returning zero regularization and zero gradients before centers have merged.
Subtract normalized vectors instead, keeping normalization and distance arithmetic
in accumulation precision and returning terms in the existing similarity dtype.

Normalization clamps norms below its input-specific epsilon. Those rows are not
unit length, so pairs containing them retain the existing cosine expression.
The norm of coordinates clipped to `[-epsilon, epsilon]` determines whether the
original norm reaches epsilon without overflowing on large finite coordinates.
The unused square-root branch receives a positive constant, preventing undefined
backward operations at a zero radicand. Existing scaled normalization preserves
unit directions for large finite rows. Independent vector-distance references
cover nearby and merged centers, large scales, zero/tiny rows, and autocast.

The vector-distance identity applies only to the built-in cosine distance. A
custom cosine subclass can change its values, so its returned similarities
continue to define the regularizer and its gradients.

## Repeated triplet swap distances

Dense triplet sets reuse the same positive-negative pairs. For built-in Lp,
cosine, and dot-product distances in float32 or float64, evaluate each distinct
pair once and gather its value for every triplet occurrence. Autograd sums the
repeated contributions while avoiding pair-by-dimension buffers for every
triplet. Sparse sets retain direct pair evaluation because deduplication costs
more than it saves. Half precision and autocast also retain direct evaluation:
summing repeated gradients before narrowing can change rounding or overflow.
Custom distances retain their supplied pairwise behavior.
