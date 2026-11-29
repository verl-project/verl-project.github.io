---
title: "Liger in verl: Efficient Kernels for RL Training"
date: 2026-12-15
authors:
  - "Yiming Yue"
  - "Jari Kolehmainen"
  - "Vaibhav Jindal"
summary: "Liger speeds up verl's learner with fused transformer kernels and an RL output head that never keeps full-vocabulary logits: what it computes, how to enable and check it, and how it compares with verl's own heads."
tags:
  - performance
  - training
  - fsdp
  - megatron
  - kernels
math: true
toc: true
draft: true
---

<!--
DRAFT (updated 2026-11-29 with operator benchmarks). Structure and voice follow
the MXFP8, MI455X and Laminar posts. Markers:
  TODO(data)    end-to-end RL numbers still to run
  TODO(rerun)   re-measure on the Liger release after the fixes it ships
  TODO(link)    companion article URL, to add once it is published
  TODO(release) depends on the next Liger release and the verl pin bump
  TODO(figure)  figure still to draw
  TODO(cover)   cover.png (1200x630) still to make
Date is tentative; the directory prefix must match.
-->

[Liger Kernel](https://github.com/linkedin/Liger-Kernel) is LinkedIn's
open-source library of GPU kernels for large language model (LLM)
training.[^liger] verl can use it in two places on the learner side of a
reinforcement learning (RL) step. Inside the transformer, it replaces
normalization, rotary embedding and activation layers in supported Hugging Face
models. At the vocabulary output head, it turns hidden states directly into the
per-token log-probabilities and entropy that PPO and GRPO need, without keeping
the full logits tensor. Both are off by default.

In this post we explain where these kernels sit in an RL step, why RL needs a
different output head from supervised training, what it took to make the
integration dependable under PyTorch Fully Sharded Data Parallel (FSDP2) and
Megatron tensor parallelism, and what we measured against verl's own output
heads on NVIDIA H200 and B300 GPUs. On the output head alone, Liger was the
fastest fused head we tested on H200 and on par with verl's best head on B300,
1.9 to 4.1 times faster than verl's default fused head, and it used 3 to 16 times
less memory than the unfused path that most verl runs use today.

## Results at a glance

- **Two switches, two layers.** `use_liger` patches transformer internals;
  `use_fused_kernels` with `impl_backend: liger` selects Liger's output head.
  They are independent and both default to off. On Megatron, `use_liger`
  selects Liger's tensor-parallel output head and leaves Transformer Engine in
  place everywhere else.
- **The output head is where RL differs.** PPO and GRPO need two numbers per
  token, not a `[tokens, vocabulary]` logits tensor. At 8,192 tokens and a
  131,072-entry vocabulary that tensor alone is 2 GiB in BF16. Liger computes
  exact full-vocabulary log-probabilities and entropy without keeping it.
- **Fused heads trade a little speed for a lot of memory.** On one GPU, the
  unfused path, which keeps the logits, was still the fastest: Liger took
  1.00–1.20× its time on B300 and 1.13–1.30× on H200, with 3–16× less peak
  memory (1.7–4.9 GiB against 8–49 GiB).
- **Among fused heads, Liger leads on Hopper and ties on Blackwell.** Against
  the best of verl's Triton, TileLang and cuTile heads, Liger was 1.00–1.15×
  as fast on H200 and 0.94–1.05× on B300. Against verl's default fused head
  (`torch`) it was 1.9–4.1× faster.
- **Tensor parallelism.** At the Qwen3-8B shape, Liger's native
  tensor-parallel head was the fastest on both GPUs at 16k and 32k tokens per
  call: 33.7 ms at TP4 on B300 with 32k tokens, against 35.5 ms for TileLang and
  56.1 ms for Megatron's default Triton head. At our largest shape, TileLang was
  5–10% faster.
- **Compile once, run any length.** Across eight different micro-batch sizes,
  Liger compiled once (7–9 s) and reused its kernels. The proposed verl cuTile
  head retuned for every new size, 80–129 s in total.
- **Kernel gains dilute.** TODO(data): operator vs. actor-update vs.
  whole-step speed-up. Rollout, attention, communication and the optimizer do
  not get faster.
- **Correctness took integration work.** Fused heads bypassed FSDP2's
  parameter hooks on models with untied embeddings, token-chunked backward lost
  precision in BF16 weight gradients, and output dtypes turned out to be part
  of the contract. We describe each fix.

The FSDP integration landed in
[#7461](https://github.com/verl-project/verl/pull/7461) and the Megatron
tensor-parallel integration in
[#7945](https://github.com/verl-project/verl/pull/7945). TODO(release): Liger
version and verl pin bump.

{{< note type="info" title="Versions" >}}
Operator measurements use verl `main` at `22a8903`, verl
[#8888](https://github.com/verl-project/verl/pull/8888) at `eb0f064` and
[#8864](https://github.com/verl-project/verl/pull/8864) at `8376ebb`, and
Liger `main` at `c541260` with liger-cute-kernels built from the same commit;
the tensor-parallel results use `80b1634`, which adds the fix described below.
The software stack is PyTorch 2.13 with CUDA 13.0, Triton 3.7.1, TileLang
0.1.15, cuda-tile 1.8.0, the CUTLASS Python DSL 4.8.0 and flash-attn 2.8.3, on
NVIDIA driver 580. verl `main` pins `liger-kernel==0.8.4`; the Liger features
measured here need `TODO(release)` or later. TODO(rerun): re-measure on the
release.
{{< /note >}}

## Where Liger fits in an RL step

{{< figure src="fig1-architecture.svg" alt="Where Liger runs in a verl RL step: model-internal kernels in the transformer and one of several backends behind verl's fused output head" caption="**Figure 1.** Where Liger runs in a verl RL step. Liger patches selected transformer layers under FSDP and is one of several backends behind verl's fused output head. The RL objective, gradient synchronization and the optimizer stay in verl and its training engine." width="100%" >}}

An RL step has a rollout half and a learner half.[^hybridflow] The rollout
engine, vLLM or SGLang, generates responses with its own inference kernels.
The learner already has every response token, so the actor and reference
models score each sequence in a single causal forward pass, and the actor then
backpropagates through it. Liger runs only in the learner.

Inside the learner, three kinds of kernels do the work. Attention and the large
matrix multiplications come from FlashAttention, PyTorch SDPA, cuBLAS or
Transformer Engine (TE). Between them sit memory-bound layers: RMSNorm, rotary
position embedding (RoPE) and the SwiGLU activation. Liger's model-internal
kernels fuse these for supported Hugging Face models under FSDP. At the end of
the network, the vocabulary output head turns hidden states into per-token
scores. verl has its own fused implementations of that head, in PyTorch,
Triton and TileLang, with a cuTile backend proposed in
[#8864](https://github.com/verl-project/verl/pull/8864). Liger is one of the
backends it can select.

Figure 1 also shows what Liger does not touch. Enabling FlashAttention does not
speed up the vocabulary head, and enabling a fused head does not replace
attention. The PPO or GRPO objective,[^ppo][^grpo] with its advantages,
clipping, KL penalties and loss aggregation, stays in verl. Liger supplies a
differentiable building block; verl keeps the algorithm.

## Turning it on

On the FSDP engine, the two layers are separate settings:

```yaml
actor_rollout_ref:
  model:
    use_liger: true            # model-internal kernels
    use_fused_kernels: true    # fused output head
    fused_kernel_options:
      impl_backend: liger
```

`use_liger` applies Liger's patches to the model. verl turns off Liger's own
fused linear cross-entropy patch at the same time, because the RL output head
replaces it. `use_fused_kernels` replaces the ordinary `lm_head` call with a
fused head, and `impl_backend` chooses the implementation.

| `impl_backend` | FSDP | Megatron | What runs |
| :------------- | :--- | :------- | :-------- |
| `torch` | default | — | verl's chunked PyTorch head with a custom backward; not the unfused path |
| `triton` | yes | default | verl's tiled Triton kernels; extra selected-token queries on CUDA |
| `tilelang` | yes | yes | verl's TileLang kernels; extra selected-token queries on CUDA |
| `liger` | yes | via `use_liger` | Liger's fused linear scaled cross-entropy |

*Table 1. Output-head backends in verl `main`. On Megatron, `use_liger: true`
selects Liger regardless of `impl_backend`.*

On Megatron, Liger's output head is selected by the combination of the two
flags:

```yaml
actor_rollout_ref:
  model:
    use_fused_kernels: true
    use_liger: true
```

### Checking what ran

Two fallbacks can hide a misconfiguration. If `liger_kernel` cannot be
imported, verl's FSDP head quietly uses its own PyTorch path. Liger then picks
an implementation from the GPU and dtype, and on an unsupported device it uses
a PyTorch fallback. The native kernels also need optional packages:
`liger-kernel[cutedsl]` for the CuTe DSL kernels and `liger-kernel[lck]` for
the tensor-parallel CUDA kernels. TODO(release): final install command and how
to confirm the native path ran.

## Why RL needs a different output head

In supervised fine-tuning the output head feeds a cross-entropy loss, and
Liger's fused linear cross-entropy already avoids materializing the logits for
that case. RL needs more from the same layer: the log-probability of the
sampled token, to form importance ratios; the entropy of the whole
distribution, for regularization and monitoring; gradients through both; and
temperature scaling that matches the sampler. For token \(t\) with hidden
state \(h_t\), output weights \(W\) and temperature \(\tau\):

$$z_t = \frac{W h_t}{\tau}, \qquad \log \pi(y_t) = z_{t,y_t} - \log \sum_v e^{z_{t,v}}, \qquad H_t = \log \sum_v e^{z_{t,v}} - \sum_v \operatorname{softmax}(z_t)_v \, z_{t,v}$$

Computed directly, \(z\) is a `[T, V]` tensor. With \(T = 8{,}192\) tokens and
\(V = 131{,}072\), that is 2 GiB in BF16, or 4 GiB in FP32, for one
micro-batch before its gradient. A fused head works through the vocabulary or
the tokens in tiles, keeps running maxima and sums, and recomputes the
projection in the backward pass. Every vocabulary entry still contributes to
the normalizer, so the result is exact; this is not sampled softmax.

The fused head returns per-token log-probabilities and entropy, and verl's
loss takes it from there. Advantages and clipping determine the upstream
gradient, and the head's custom backward propagates it into the hidden states
and the vocabulary weights. This is why verl calls Liger's operator rather than
Liger's own GRPO loss: the objective variants, KL estimators and aggregation
modes stay in one place.

Under Megatron tensor parallelism (TP), each rank holds a slice of the
vocabulary. The log-sum-exp and entropy need a reduction across ranks, the
input gradient is a sum over all vocabulary slices, and each rank keeps the
weight gradient for its own slice. Liger exposes this as a separate
tensor-parallel frontend because it changes the operator's contract: the call
is collective, takes a process group and returns rank-local weight gradients.
Calling it on only some ranks would hang rather than run slowly.

<!-- TODO(figure): fig3-output-head.svg. Unfused [T, V] logits vs fused
per-token outputs, with memory at T=8192, V=131072. -->

## One interface, several implementations

Liger keeps one Python API per operator and chooses an implementation behind
it. For the output head, the choice depends on the GPU, the dtype and whether
the vocabulary is sharded:

| Frontend | Condition | Implementation |
| :------- | :-------- | :------------- |
| Single-GPU | Hopper (SM90) | CuTe DSL |
| Single-GPU | Blackwell (SM100, SM103), BF16 | CuTe DSL |
| Single-GPU | opt-in with `LIGER_ENABLE_CUTILE_SCALED_CE=1`, BF16 | cuTile |
| Single-GPU | otherwise | PyTorch fallback |
| Tensor-parallel | Hopper or Blackwell, BF16, native package installed | CUDA + NVSHMEM |
| Tensor-parallel | otherwise | PyTorch with `torch.distributed` |

*Table 2. Liger's output-head dispatch at `c541260`. TODO(release): confirm
for the release.*

The tensor-parallel kernel overlaps the cross-GPU reduction of the input
gradient with the weight-gradient computation, instead of running the
reduction afterwards. TODO(link): one sentence pointing to a companion
article, once published.[^multidsl]

For verl, the benefit of this split is ownership. Hardware eligibility, kernel
selection and native runtime setup live in Liger. verl owns the integration
contract: what goes in, what comes out, and how gradients flow. A new Liger
kernel reaches verl users through a version bump rather than a change to verl.

The measurements below also show why the selection belongs in a library. On
the ten single-GPU cases we measured, Liger's opt-in cuTile implementation beat
its default CuTe DSL implementation in five, by up to 15%, and lost in the
other five, by up to 7%. Neither wins everywhere, so the right choice depends
on the shape and the GPU, which is a decision Liger can make once for every
framework that calls it. TODO(release): describe automatic selection if it
ships. verl's own heads are improving in the same direction: TileLang is the
strongest in-tree head on B300 and is within 7% of Liger there.

## Making the integration dependable

A correct kernel was not enough to get correct training. Four problems are
worth describing because they apply to any fused operator inside a distributed
trainer.

### FSDP2 and the fused head

FSDP2 shards parameters and decides when to gather them by watching module
calls.[^fsdp2] Entering a module's forward triggers the all-gather,
mixed-precision cast and device placement for its parameters; leaving it
schedules resharding and the backward bookkeeping. verl wraps the LM head as
its own FSDP unit when its weights are not tied to the embedding. The fused
head, however, never calls `lm_head(...)`. It reads `lm_head.weight` and passes
it to the fused operator, so the module boundary that FSDP watches no longer
matches the compute boundary that the kernel uses.

The symptoms depended on the configuration
([#8091](https://github.com/verl-project/verl/issues/8091)): sharded `DTensor`
weights mixed with ordinary tensors, FP32 weights meeting BF16 activations,
weights still offloaded to the CPU, and missing state during gradient
accumulation. They affected every fused backend, not only Liger. Gathering the
weight by hand fixes the first symptom but not the rest, because it works
around the lifecycle instead of restoring it.

The fix ([#8096](https://github.com/verl-project/verl/pull/8096)) registers the
fused computation as an extra FSDP-managed method on the head with
`register_fsdp_forward_method`, so FSDP's hooks run around it. The weight is
read inside that method, after FSDP has prepared it, and the ordinary `forward`
still returns logits for callers that need them. The same pattern fits any
fused operator that consumes a single module's parameters. TODO: merge status,
or a warning note scoping the recipe to tied-embedding models.

<!-- TODO(figure): fig4-fsdp-boundary.svg. Module boundary vs fused compute
boundary, before and after register_fsdp_forward_method. -->

### Accumulating weight gradients

Liger's single-GPU head processes tokens in chunks and adds each chunk's
contribution to the vocabulary weight gradient. In BF16, rounding the running
sum after every chunk loses precision as the number of chunks grows.
Measurements in [#8864](https://github.com/verl-project/verl/pull/8864) made
this concrete. On 65,536 tokens with hidden size 3,584 and a 608,256-entry
vocabulary, holding the chunks and their logit gradients fixed and changing
only the accumulator dtype moved the sampled weight-gradient error from 1.47%
to 0.24% against an FP32 reference.

Liger now accepts `accum_dtype=torch.float32` on every backend, single-GPU and
tensor-parallel
([Liger-Kernel#1656](https://github.com/linkedin/Liger-Kernel/pull/1656)). It
accumulates in FP32 and casts once at the end, at the cost of an FP32 buffer
the size of the weight. verl's proposed cuTile head avoids that cost a
different way, by splitting the vocabulary so that each weight-gradient row is
computed in one pass. At our shapes (8k–64k tokens, vocabularies up to 152k),
FP32 accumulation brought the weight-gradient error from 2.8 × 10⁻³ to
2.4 × 10⁻³, the same as verl's heads and the unfused path, for 0–5% more time
on B300, 6–13% on H200 and 0.9–3.5 GiB more memory. The gap grows with the
number of token chunks, which is why #8864's larger case showed a much bigger
difference. TODO(release): whether verl passes `accum_dtype` by default.

### Output dtypes are part of the contract

Liger's single-GPU frontend returned per-token log-probabilities in FP32 but
entropy in the input dtype, BF16. The kernels compute entropy accurately; the
result is rounded on the way out. On our random inputs the entropy is about
11.9 nats, where BF16 values are 0.0625 apart, so every single-GPU Liger arm
had a maximum entropy error of exactly 0.031 and a relative error of about
2 × 10⁻³. verl's fused heads and Liger's own tensor-parallel frontend return
FP32 entropy, at about 1.5 × 10⁻⁷. The unfused path also returns BF16 entropy, so
this is not a regression for most users, and for monitoring or an entropy
bonus it does not matter. It does matter when training ranks tokens by entropy,
for example to update only high-entropy tokens, because BF16 turns close
values into ties. TODO(release): Liger now returns FP32 entropy; re-measure.

### A per-call token limit in the native TP kernel

The first version of Liger's native tensor-parallel forward kernel required
every thread-block cluster to be resident on the GPU at once, so it could
combine partial results inside one launch. Each cluster pair handles 256
tokens, which capped a single call at about 128 tokens per SM: 16,896 tokens on
H200 and 18,944 on B300, regardless of TP size or vocabulary. Larger calls
stopped with an error instead of falling back, and the configuration step did
not reject a larger `max_tokens`, so a verl job could pass setup and then fail
on its first large micro-batch.

The fix ([Liger-Kernel#1723](https://github.com/linkedin/Liger-Kernel/pull/1723))
splits an oversized forward into token chunks sized from the selected kernel's
actual cluster occupancy, reuses the scratch buffers chunk by chunk on the same
stream, and keeps the single-launch path for smaller inputs. It stays native,
with no PyTorch fallback and no full-logits allocation. After the fix, calls of
up to 65,536 tokens ran on both GPUs, and the 16k results matched the earlier
kernel within 2%. TODO(release): Liger version that ships it.

### Choosing a backend explicitly

An explicit backend should mean that backend. An early version of the
integration dispatched to Liger even when `impl_backend: torch` was set, which
[#7703](https://github.com/verl-project/verl/pull/7703) fixed. The remaining
fallbacks, for a missing package or an unsupported GPU, help portability but
make performance numbers hard to trust. TODO(release): describe reporting or a
strict mode if it ships; otherwise tell readers how to check.

## Setup

We measured the output head on its own first, because that is where the
backends differ. End-to-end RL runs, where the head is one part of a step, are
still to come.

**Harness.** We used the benchmark script from
[#8888](https://github.com/verl-project/verl/pull/8888), which verl's
maintainers wrote to compare their Triton and TileLang heads with the unfused
paths of the FSDP and Megatron engines, and added arms for verl's PyTorch
head, the proposed cuTile head and Liger. Every arm runs in its own process on
a whole GPU, with no other process on it. Inputs are random BF16 hidden states
and weights (scaled by 0.1) with random labels and temperature 1.0. Timing is
the forward pass plus the backward pass through both the log-probabilities and
the entropy, averaged over 20 iterations after 10 warm-ups. Memory is PyTorch's
peak allocation, including inputs and gradients. Errors are relative L2 norms
against a chunked FP32 reference.

**Arms.**

- *Unfused:* the path verl runs when `use_fused_kernels` is off. FSDP projects
  to full logits and uses flash-attn's Triton cross-entropy; Megatron uses its
  vocabulary-parallel cross-entropy.
- *verl `torch`:* the FSDP default once fused kernels are on.
- *verl Triton:* the Megatron default. We measured it on both `main` and #8888;
  the two were within 1%, and the tables use `main`.
- *verl TileLang:* measured on #8888, which reorganizes and optimizes it.
- *verl cuTile:* the proposed backend in
  [#8864](https://github.com/verl-project/verl/pull/8864).
- *Liger:* the default dispatch, CuTe DSL on one GPU and CUDA with NVSHMEM under
  tensor parallelism. We also ran the cuTile opt-in and FP32 weight-gradient
  accumulation as variants.

| Shape | Tokens | Hidden | Vocabulary | Why |
| :---- | -----: | -----: | ---------: | :-- |
| Qwen3-8B | 8,192 / 32,768 | 4,096 | 151,936 | Common dense policy |
| Qwen3-30B-A3B | 32,768 | 2,048 | 151,936 | Small hidden size, so the projection is cheap |
| DeepSeek-V3 | 32,768 | 7,168 | 129,280 | Large hidden size |
| #8888 reference | 65,536 | 5,120 | 129,280 | The maintainers' benchmark shape |

*Table 3. Single-GPU shapes. Tensor-parallel runs use the Qwen3-8B shape with
the vocabulary padded to 152,064, at 16k and 32k tokens, plus the #8888 shape.*

TODO(data): end-to-end settings (GRPO with Qwen3-8B on FSDP2, a Qwen3-VL run,
and a Megatron TP4 run on H200 and B300), seeds and data order shared across
arms, and the Liger ablations: model-internal kernels only, output head only,
and both.

## What we measured

### The output head on one GPU

{{< figure src="fig2-operator.svg" alt="Fused output-head time relative to the unfused path on H200 and B300" caption="**Figure 2.** Forward plus backward time of each fused head divided by the unfused path's time, per shape. Lower is faster; the dashed line is the unfused path, which uses 3–16× more memory." width="100%" >}}

| GPU | Shape, tokens | Unfused | verl `torch` | verl Triton | verl TileLang | verl cuTile | Liger | Liger cuTile | Peak GiB, unfused / Liger |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| H200 | Qwen3-8B, 8k | 57.1 | 152 | 75.0 | 75.4 | 73.3 | **64.4** | 68.8 | 8.2 / 2.8 |
| H200 | Qwen3-8B, 32k | 227 | 616 | 316 | 300 | 315 | **260** | 268 | 29.3 / 3.1 |
| H200 | Qwen3-30B-A3B, 32k | 134 | 463 | 165 | 160 | 155 | 155 | **141** | 28.6 / 1.7 |
| H200 | DeepSeek-V3, 32k | 309 | 742 | 464 | 421 | 467 | **392** | 402 | 25.9 / 4.6 |
| H200 | #8888 reference, 64k | 461 | 1179 | 681 | 622 | 655 | 598 | **563** | 49.3 / 4.0 |
| B300 | Qwen3-8B, 8k | 30.2 | 96.2 | 52.2 | 34.3 | 36.0 | 34.1 | **32.4** | 8.2 / 2.9 |
| B300 | Qwen3-8B, 32k | 117 | 384 | 218 | 132 | 151 | 135 | **126** | 29.3 / 3.3 |
| B300 | Qwen3-30B-A3B, 32k | 77.2 | 316 | 116 | 72.4 | 77.9 | 77.4 | **67.5** | 28.6 / 1.9 |
| B300 | DeepSeek-V3, 32k | 155 | 418 | 311 | 191 | 225 | **186** | 191 | 25.9 / 4.9 |
| B300 | #8888 reference, 64k | 242 | 708 | 464 | 280 | 328 | **266** | 277 | 49.3 / 4.2 |

*Table 4. Forward plus backward time in ms. Bold marks the fastest fused head.*

Three things stand out. First, the unfused path is still the fastest on one
GPU in nine of the ten cases, because cuBLAS projects the whole vocabulary in
one large GEMM and flash-attn's cross-entropy is efficient; what it costs is
memory, 8–49 GiB against 2–5 GiB for the fused heads. Second, verl's default
fused head is the slowest option in every case, 1.3–4.7× slower than the other
fused heads, so turning on fused kernels with the default backend trades
memory for a lot of time. Third,
among the fused heads, Liger was the fastest or within a few percent of the
fastest everywhere: 1.00–1.15× the speed of verl's best head on H200, and
0.94–1.05× on B300, where TileLang is close.

### Tensor parallelism

| GPU, TP | Shape, tokens | Unfused | verl Triton | verl TileLang | verl cuTile | Liger | Liger workspace, GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| B300, TP4 | Qwen3-8B, 16k | 28.1 | 27.7 | 17.8 | 20.0 | **16.4** | 4.4 |
| B300, TP4 | Qwen3-8B, 32k | 57.0 | 56.1 | 35.5 | 39.7 | **33.7** | 5.4 |
| B300, TP4 | #8888 reference, 64k | 106 | 128 | **71.7** | 83.6 | 79.5 | 9.4 |
| B300, TP2 | Qwen3-8B, 16k | 55.9 | 54.4 | 33.6 | 39.3 | **32.5** | 4.7 |
| B300, TP2 | Qwen3-8B, 32k | 113 | 109 | **66.3** | 76.6 | **66.3** | 5.7 |
| B300, TP2 | #8888 reference, 64k | 212 | 232 | **139** | 166 | 152 | 9.6 |
| H200, TP4 | Qwen3-8B, 16k | 45.5 | 40.4 | 41.0 | 38.8 | **36.2** | 4.0 |
| H200, TP4 | Qwen3-8B, 32k | 91.4 | 81.6 | 83.5 | 83.8 | **74.3** | 5.0 |
| H200, TP4 | #8888 reference, 64k | 175 | 182 | **161** | 179 | 169 | 9.0 |

*Table 5. Forward plus backward time in ms, including the all-reduce of the
input gradient. The Qwen3-8B vocabulary is padded to 152,064 so it divides
evenly across ranks. The last column is NVSHMEM workspace per GPU that
PyTorch's memory statistics do not include.*

At the Qwen3-8B shape, Liger's native kernel was the fastest head on both GPUs
at 16k and 32k tokens, tied with TileLang once, and 1.6–1.7× faster than
Megatron's default Triton head on B300, consistent with what #7945 reported. At
the largest shape, with 64k tokens and hidden size 5,120, TileLang was 5–10%
faster, while Liger stayed 1.1–1.6× faster than Triton. Liger also used the
least PyTorch memory per rank (0.9–2.5 GiB, against 6.6–41 GiB unfused), but it
reserves NVSHMEM workspace that grows with the configured `max_tokens`, from
about 4 GiB at 16k tokens to about 9 GiB at 64k. Budget for it when sizing
micro-batches.

### Changing micro-batch sizes

verl's dynamic batching packs a different number of tokens into almost every
micro-batch, so a backend that compiles or tunes per shape pays that cost
repeatedly. We called each head with eight different token counts, from 7,001
to 16,384, starting from empty compiler caches, then repeated the sequence.

| Arm | First pass, H200 / B300 (s) | Slowest single call (s) | Second pass (s) |
|---|---:|---:|---:|
| Unfused | 4.8 / 9.5 | 2.9 / 7.9 | 0.55 / 0.30 |
| verl `torch` | 2.7 / 7.9 | 1.3 / 7.1 | 1.49 / 0.94 |
| verl Triton | 10.1 / 15.3 | 4.2 / 10.8 | 0.75 / 0.53 |
| verl TileLang | 22.7 / 21.4 | 22.1 / 21.1 | 0.74 / 0.34 |
| verl cuTile | 129.3 / 79.5 | 27.2 / 22.7 | 0.68 / 0.36 |
| Liger | 9.2 / 7.3 | 8.6 / 7.0 | 0.68 / 0.33 |

*Table 6. Eight calls with different token counts at the Qwen3-8B shape, cold
caches, then the same eight again.*

Liger and TileLang compile once and reuse the kernel for any token count. The
proposed cuTile head searches for the best configuration for each new shape;
its cache makes repeats fast, but each new micro-batch size cost 10–16 s on
average and up to 27 s the first time it appeared.

### Numerical accuracy

| Arm | Log-probability | Entropy | Hidden-state gradient | Weight gradient |
|---|---:|---:|---:|---:|
| Unfused | 8.8 × 10⁻⁵ | 2.0 × 10⁻³ | 2.4 × 10⁻³ | 2.4 × 10⁻³ |
| verl Triton / TileLang / cuTile | 1–3 × 10⁻⁷ | 1.5 × 10⁻⁷ | 2.4 × 10⁻³ | 2.4 × 10⁻³ |
| Liger, default | 2.7 × 10⁻⁷ (B300), 1.1 × 10⁻⁵ (H200) | 2.0 × 10⁻³ | 2.4 × 10⁻³ | 2.8 × 10⁻³ |
| Liger, FP32 accumulation | as above | 2.0 × 10⁻³ | 2.4 × 10⁻³ | 2.4 × 10⁻³ |

*Table 7. Median relative L2 error against an FP32 reference across the five
single-GPU shapes.*

The gradients are limited by their BF16 outputs, about 2.4 × 10⁻³ for every
backend. The differences are the two contract issues described above: entropy
returned in BF16 and weight gradients accumulated in BF16 by default. Random
inputs give nearly uniform token distributions; real policies are much more
peaked, which is why learning curves matter more than these numbers.
TODO(data): reward curves across seeds for each arm.

### The actor update and the whole step

TODO(data): actor-update time per token, peak allocated and reserved memory
with the packed-token distribution, and step time with a phase breakdown
(rollout, log-probability passes, actor update, weight sync).

Earlier contributor measurements already show why all three levels matter:

- **Model-internal kernels**
  ([#5669](https://github.com/verl-project/verl/pull/5669)): on Qwen3-VL-32B
  with asynchronous GRPO on 4 + 4 H200 GPUs, median step time fell from 72.6 s
  to 57.7 s with Liger enabled.
- **Single-GPU output head**
  ([#7461](https://github.com/verl-project/verl/pull/7461)): on Qwen3-0.6B
  GRPO with FSDP on four H100 GPUs, actor-update time per token fell by 13.5%
  and peak allocated memory by 5.6% against verl's PyTorch head.
- **Tensor-parallel output head**
  ([#7945](https://github.com/verl-project/verl/pull/7945)): at TP 4 the
  operator was 11.1% faster on H200 and 65.2% faster on B300 than verl's
  Triton head, but longer-response training runs showed no clear whole-step
  gain.

## Practical guidance

- **If memory is not your limit, the unfused path is still fast on one GPU.**
  Fused heads pay off when the logits tensor limits micro-batch size, sequence
  length or model size: at 64k tokens it needs 49 GiB, against about 4 GiB for
  Liger.
- **If you turn on fused kernels with FSDP, pick a backend.** The default
  `torch` head was 1.3–4.7× slower than the other fused heads. Liger was the fastest
  fused head on H200 and on par with TileLang on B300.
- **For dynamic batching, prefer a backend that compiles once.** Liger and
  TileLang do; the proposed cuTile head retunes for each new micro-batch size.
- **For Megatron TP on Hopper or Blackwell,** Liger's native head was the
  fastest at the Qwen3-8B shape and 1.1–1.7× faster than the default Triton
  head everywhere. Use a Liger release that includes #1723, and leave room for
  its NVSHMEM workspace, which grows with `max_token_len_per_gpu`.
- **If you need exact entropy values or FP32-quality weight gradients,** set
  `accum_dtype` and use a release that returns FP32 entropy. TODO(release)
- **Per-token top-k log-probabilities** (distillation, score centering): use
  `triton` or `tilelang` today. Liger support is in progress
  ([Liger-Kernel#1694](https://github.com/linkedin/Liger-Kernel/pull/1694)).

## Toward a default

Liger is opt-in today, and we think it should become a default only where it
is measurably the best choice. Concretely, that means a sequence of separate,
reviewed steps: a published support matrix with CI coverage and a way to see
which implementation ran; recommended recipes where the results justify them;
and then a proposal to make Liger the default for specific combinations of
operator, engine, GPU and precision, each with an opt-out. Turning fused heads
on by default ([#6832](https://github.com/verl-project/verl/pull/6832)) is a
separate question from which backend they use. An explicit `impl_backend`
would always win, and no default would install native packages silently.

The operator results suggest where to start. On Hopper, Liger, with its default or its cuTile implementation, was the
fastest fused head at every shape we measured, and its native tensor-parallel head led
on both GPUs at the Qwen3-8B shape, while TileLang led at the largest shape. On B300 with one GPU, Liger and verl's
TileLang head are within 7% of each other in both directions, so there is no
strong case for either as the default yet. verl's own heads keep improving
([#8888](https://github.com/verl-project/verl/pull/8888),
[#8864](https://github.com/verl-project/verl/pull/8864)). Where an in-tree
head is better, the default should stay in-tree, and we would rather share
kernels between the projects than duplicate them. TODO(data): confirm with
end-to-end runs before proposing any default.

## Try it

TODO(release): pinned install command and a complete example script.

```bash
python3 -m verl.trainer.main_ppo \
  actor_rollout_ref.model.use_liger=true \
  actor_rollout_ref.model.use_fused_kernels=true \
  actor_rollout_ref.model.fused_kernel_options.impl_backend=liger \
  # TODO(release): remaining arguments
```

## Limitations

- Liger speeds up the learner only; rollout uses the inference engine's own
  kernels.
- The numbers in this post are for the output head alone, with random inputs.
  End-to-end RL results are still to come. TODO(data)
- Fused output heads need a uniform temperature, and features that need the
  full logits cannot use them.
- On Megatron, Liger replaces only the output head; Transformer Engine keeps
  the transformer layers.
- The native tensor-parallel kernels keep 4–10 GiB of NVSHMEM workspace per
  GPU, depending on the configured token capacity, resident through offload, and DeepEP V1 cross-node RDMA sharing the
  NVSHMEM runtime is not supported. On one node, set
  `NVSHMEM_REMOTE_TRANSPORT=none` if NVSHMEM's InfiniBand setup fails on your
  cluster. TODO(release): drop if Liger handles this.
- We measured BF16 on NVIDIA H200 and B300. Other dtypes, AMD and Ascend are
  not covered here.

## Conclusion

TODO: two short paragraphs. What Liger adds to verl's learner today, what the
measurements show, and what comes next (per-token selected IDs, MoE, and the
path to defaults).

## References

[^liger]: P.-L. Hsu et al., "[Liger Kernel: Efficient Triton Kernels for LLM Training](https://arxiv.org/abs/2410.10989)," arXiv:2410.10989, 2024.

[^hybridflow]: G. Sheng et al., "[HybridFlow: A Flexible and Efficient RLHF Framework](https://doi.org/10.1145/3689031.3696075)," *EuroSys '25*, 2025.

[^ppo]: J. Schulman et al., "[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)," arXiv:1707.06347, 2017.

[^grpo]: Z. Shao et al., "[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)," arXiv:2402.03300, 2024.

[^fsdp2]: PyTorch, "[torch.distributed.fsdp.fully_shard](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)."

[^multidsl]: TODO(link): companion article, to add once published.
