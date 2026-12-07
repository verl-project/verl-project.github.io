---
title: "End-to-End NVFP4 RL in verl: Native Training and QAT"
date: 2026-12-07
authors:
  - "Shuai Zhang"
  - "Shuang Yu"
  - "Jingyi Yang"
summary: "NVFP4 routed experts on both sides of RL in verl: native NVFP4 and QAT learners reach the same train–rollout KL, and accuracy on par with BF16 after 300 steps on Qwen3.5-35B-A3B. Generation is 1.25× faster; the learner update is not yet."
tags:
  - performance
  - training
  - rollout
  - megatron
  - vllm
  - nvfp4
toc: true
---

verl now supports NVFP4, a 4-bit floating-point format, on both sides of
reinforcement learning (RL) for mixture-of-experts (MoE) models: response
generation (rollout) and model training. The sampler (vLLM) generates responses
using 4-bit routed experts, and the learner (Megatron-Core with Transformer
Engine, or TE) trains with those same quantized experts. On
Qwen3.5-35B-A3B-Base, 300 DAPO steps with NVFP4 on both sides reach the same
accuracy as BF16 training on ten benchmarks. At the same time, generation is
1.25× faster and the sampler's weights take less than half the memory.

Most of an RL step goes toward generating responses (83% in the BF16 run
reported here), and most of an MoE model's weights are in its routed experts.
NVFP4 stores each weight in 4.5 bits on average (4-bit values plus shared
scaling factors), and Blackwell GPUs run NVFP4 matrix multiplications natively.
As a result, a 4-bit sampler generates faster and leaves more memory for the KV
cache.

Quantizing only the sampler has a cost. The learner then computes probabilities
for tokens that were sampled from a slightly different policy, and this
train–rollout mismatch biases the RL update. To reduce the mismatch, verl also
runs the learner with the same quantized experts using one of two methods.
Native NVFP4 runs the expert layers directly in NVFP4 with TE. NVFP4 QAT
(quantization-aware training) keeps the learner in BF16 and simulates NVFP4
quantization in the forward pass.

Below, we first explain how verl keeps the sampler and both learner variants
consistent. We then answer three questions: how much mismatch remains, how the
trained model compares with BF16 training, and whether an RL step gets faster.

## Results at a glance

- **Matching the learner's precision to the sampler's removes a third of the
  mismatch.** With an NVFP4
  sampler, the train–rollout KL divergence (the gap between sampler and learner
  token probabilities) drops from 0.0028 when the learner stays in BF16 to
  0.0019 with either NVFP4 learner.
- **Training results are on par with BF16.** After 300 DAPO steps, all three training
  recipes raise mean accuracy on six math benchmarks from 80.7 to about 90, and they
  do not differ on the other benchmarks either.
- **The sampler gets faster, while the learner gets slower.** Generation is
  1.25× faster, and the sampler's weights shrink from 65.5 to 28.8 GiB per GPU.
  The learner update is 1.56× slower per token because of a per-expert Python loop in
  TE 2.20.2, not because of 4-bit arithmetic. Overall, the end-to-end step time is about
  even with BF16.
- **Still open.** In NVFP4 runs, train–rollout KL rises slowly during training.
  NVFP4 training also leaves the policy with higher entropy than BF16 training,
  especially under QAT. In addition, a longer Qwen3-30B-A3B run became unstable
  after about 1,100 steps.

Both recipes are in verl `main`: native NVFP4 as of
[#7971](https://github.com/verl-project/verl/pull/7971) and NVFP4 QAT as of
[#8494](https://github.com/verl-project/verl/pull/8494). See
[`docs/low_precision/nvfp4.md`](https://github.com/verl-project/verl/blob/main/docs/low_precision/nvfp4.md)
and
[`docs/low_precision/qat.md`](https://github.com/verl-project/verl/blob/main/docs/low_precision/qat.md)
for the setup guides.

## Background: NVFP4 and per-token scales

NVFP4 stores each value as a 4-bit E2M1 floating-point number (one sign bit,
two exponent bits, and one mantissa bit). Because 4 bits cover only a small
numeric range, NVFP4 uses two levels of scaling: sixteen values share one FP8
block scale, and a whole tensor shares one FP32 per-tensor scale. Together,
this comes to 4.5 bits per value, compared with 16 in BF16. verl applies NVFP4
only to the routed experts. Attention, the router, shared experts,
normalization layers, the embedding, and the LM head stay in BF16. The routed
experts of the first two and the last four layers (0–1 and 36–39 of the 40 in
Qwen3.5-35B-A3B) also stay in BF16 because train–rollout mismatch is most
sensitive to them, as the Matching section below shows.

Weights and activations get their scales at different times. Weights are
quantized once per update, so their scales stay fixed between updates.
Activations are quantized on every forward pass, so their scales must be
computed at run time. If one per-tensor scale is shared across the whole
activation tensor, the quantized activations of a token depend on which other
tokens are in the batch. During generation, the sampler decodes a
token inside a batch of unrelated requests. During training, the learner sees
that same token inside its complete response. Even with identical weights, the
two sides would compute different scales and quantize the token differently. To
avoid this, for activations verl replaces the per-tensor scale with a per-token
scale: every token gets its own scale, derived from the maximum absolute value
across its hidden dimension, in the sampler and in both learner variants.
Because the per-token scale is computed at run time, it needs no calibration
and is not stored in the checkpoint.

## The pipeline

Each routed expert is now computed in two places: the sampler's inference
kernel and the learner. Train–rollout mismatch stays small only if both produce
the same result from the same weights, and the implementation is built around
that requirement.

**The sampler.** The sampler runs the routed experts on vLLM's NVFP4 MoE
kernel, with NVFP4 weights and per-token activation scales. This kernel defines
the reference behavior that the learner needs to reproduce.

**The learner, in two variants.** The native NVFP4 learner lets TE quantize the
weights and activations during the forward pass, with per-token scales for the
activations, and run the matrix multiplications (GEMMs) directly in NVFP4. The
QAT learner stays in BF16 and fake-quantizes the same weights and activations
in the forward pass, meaning it rounds them to the NVFP4 grid and converts them
back to BF16 before multiplying. During backpropagation, it uses a
straight-through estimator (STE), which passes gradients through the rounding
step unchanged. Its activation fake-quantizer produces the same values as the sampler's kernel
on real prompts. Both learner variants read the precision
of each layer from a single shared configuration.

**Weight synchronization.** The learner's weights stay in BF16, so after each
update the routed experts must be re-quantized for the sampler. The learner
does this quantization itself and sends NVFP4 tensors to vLLM. Its exporter
reproduces vLLM's own quantization of the same weights exactly: on the full
model, every 4-bit quantized value and every block scale is identical. On the
sampler side, the weights are updated in place using verl's shared
low-precision weight-synchronization path
([#8287](https://github.com/verl-project/verl/pull/8287)).

## Experimental setup

Table 1 summarizes the model, hardware, and training settings shared across the
experiments below.

| Setting | Value |
| :-- | :-- |
| Model | Qwen3.5-35B-A3B-Base (40 layers, 256 experts per layer, 8 active) |
| Hardware | 32 Blackwell GPUs |
| Task | DAPO-Math-17k, maximum response length 16,384 tokens |
| Algorithm | DAPO (clip-higher, token-level loss, dynamic sampling, overlong penalty); router replay (the learner reuses the sampler's expert-routing choices); token-level truncated importance sampling |
| Batch | 32 prompts × 16 samples per step, one update per step, learning rate 1e-6 |
| Validation | AIME 2024, 30 problems × 8 samples, every 10 steps |
| NVFP4 layers | routed experts of layers 2–35; layers 0–1 and 36–39 in BF16 |
| Runs | BF16, native NVFP4, NVFP4 QAT; 300 steps, one run each |

*Table 1. The training experiment. The runs share the data and every setting
except precision.*

## Matching: how much mismatch remains

At every step, verl logs `rollout_corr/kl`, an estimate of KL(sampler ‖
learner) on the sampled tokens. This value is zero when the learner assigns the
exact same probabilities to the sampled tokens as the sampler did.

During training, two factors affect this KL value: the precision on each side,
and the model weights, which keep changing. To isolate the effect of precision
alone, we ran a fixed-weight probe. Every configuration stayed at the initial
weights before training and ran five steps of sampling and learner
log-probability computation on the same data (Figure 1).

![Figure 1. Train–rollout KL at fixed weights for each combination of learner and sampler precision, mean of five steps.](fig_matching_en.png)

Three findings stand out from Figure 1. First, matching the learner precision
helps. With the same NVFP4 sampler, switching the learner from BF16 to NVFP4
lowers the mean KL from 0.0028 to 0.0019. Second, native NVFP4 and NVFP4 QAT
are equally close to the sampler: both measure 0.0019. Third, it matters which
layers stay in BF16. The numbers above keep the six boundary layers (the first
two and the last four) in BF16. With the routed experts quantized in all 40
layers, both NVFP4 learners measure 0.0028–0.0029. Keeping six layers in the
middle of the network (17–22) in BF16 instead of the boundary layers gives
0.0026. For this reason, every run below keeps the first two and the last four
layers in BF16.

Even the best NVFP4 combination still has 6.5 times the KL of running BF16 on
both sides. Training and sampling run in two separate engines with different
kernels and different orders of floating-point operations, so identical weights
and inputs never produce bit-identical results. With BF16 on both sides, those
differences produce a KL of only 0.00029. With NVFP4, the exported weights are
bit-identical to vLLM's own quantization, so weight quantization is not the
cause. We believe the cause is the activations. Because activations must land
on a 4-bit grid, a small difference in an input can round to a different 4-bit
value, amplifying the existing gap between the two engines. Narrowing this gap
further requires making the computations in the two engines agree more closely;
matching the precision format alone is not enough.

## Training: 300 steps on Qwen3.5-35B-A3B

Even after matching the learner, some train–rollout mismatch remains. The only
way to tell whether it hurts training is to run a full training job. We trained
the same model for 300 DAPO steps under three setups: BF16 on both sides, the
native NVFP4 learner, and the NVFP4 QAT learner (Figure 2 and Table 2).

![Figure 2. Training over 300 steps for BF16, native NVFP4 and NVFP4 QAT: AIME 2024 accuracy and training score; response length and the fraction truncated at the maximum length; train–rollout KL and policy entropy. AIME markers are evaluations; the other curves are 10-step means. One run per recipe.](fig_curves_en.png)

| | BF16 training | Native NVFP4 training | NVFP4 QAT training |
| :-- | --: | --: | --: |
| AIME 2024, mean of steps 250–300 | 0.805 | 0.839 | 0.794 |
| Training score, steps 1–25 → 251–300 | 0.07 → 0.33 | 0.04 → 0.31 | 0.05 → 0.35 |
| Mean response (tokens), steps 1–25 → 251–300 | 9.9k → 7.3k | 9.9k → 8.3k | 10.0k → 7.9k |
| `rollout_corr/kl`, steps 1–25 → 251–300 | 0.0003 → 0.0003 | 0.0021 → 0.0029 | 0.0020 → 0.0027 |
| Entropy, steps 1–25 → 251–300 | 0.54 → 0.48 | 0.56 → 0.56 | 0.54 → 0.73 |

*Table 2. Start and end of the three runs.*

In each run, the training score (the mean reward of the sampled responses)
rises from about 0.05 to about 0.33, and AIME 2024 accuracy ends near 0.8. Two
training metrics behave differently across precisions, however. Over the 300
steps, train–rollout KL rises from about 0.0020 to 0.0027–0.0029 in the two
NVFP4 runs, while BF16 stays at 0.0003. Policy entropy falls under BF16, stays
flat under native NVFP4, and rises from 0.54 to 0.73 under QAT.

### Downstream evaluation

The AIME 2024 accuracy logged during training covers only 30 problems and is
measured through each run's own sampler. For a broader comparison under
identical inference conditions, we evaluated the model before training and all
three final checkpoints on ten benchmarks. All four were served in BF16 by vLLM
and scored with EvalScope, with 6 samples per problem (Table 3).

| | Before training | BF16 training | Native NVFP4 training | NVFP4 QAT training |
| :-- | --: | --: | --: | --: |
| AIME 2024 | 68.9 | 85.6 | 87.2 | 84.4 |
| AIME 2025 | 59.4 | 76.7 | 78.3 | 81.1 |
| AMC 2023 | 92.4 | 96.7 | 97.1 | 95.7 |
| MATH-500 | 96.3 | 97.5 | 97.3 | 97.2 |
| GSM8K | 97.1 | 97.2 | 97.0 | 97.1 |
| OlympiadBench | 69.8 | 84.5 | 82.0 | 84.5 |
| **Mean of the six math sets** | **80.7** | **89.7** | **89.8** | **90.0** |
| GPQA-Diamond | 74.9 | 78.1 | 80.1 | 77.3 |
| LiveCodeBench | 70.4 | 77.2 | 76.8 | 76.6 |
| MMLU | 90.5 | 90.4 | 90.4 | 90.6 |
| IFEval | 85.8 | 88.2 | 88.0 | 88.5 |
| **Mean of the other four** | **80.4** | **83.5** | **83.8** | **83.2** |

*Table 3. Accuracy (%) of the model before training and of the three final
checkpoints, all served in BF16.*

All three trained checkpoints improve over the model before training. The six
math benchmarks, which match the training task, gain about 9 points on average.
Most of that gain comes from AIME 2024, AIME 2025, and OlympiadBench, which
improve by 12 to 22 points. The other four benchmarks gain about 3 points on
average, so training on math did not hurt accuracy elsewhere.

The three training recipes finish very close together: within 0.4 points of
each other on the math mean and within 0.6 points on the other four benchmarks.
These differences fall within the noise from the choice of benchmark questions.
The KL and entropy differences seen during training do not show up in accuracy.

### The same checkpoints served in NVFP4

A model trained with NVFP4 will usually be served in NVFP4 as well. We
therefore re-ran all ten benchmarks with the routed experts running in NVFP4,
quantizing the same 34 layers as in training (Table 4).

| | BF16 training | Native NVFP4 training | NVFP4 QAT training |
| :-- | --: | --: | --: |
| Six math sets, BF16 inference | 89.7 | 89.8 | 90.0 |
| Six math sets, NVFP4 inference | 90.7 | 88.8 | 90.6 |
| Other four, BF16 inference | 83.5 | 83.8 | 83.2 |
| Other four, NVFP4 inference | 82.8 | 83.0 | 82.0 |

*Table 4. Mean accuracy (%) of the three final checkpoints under BF16 and
NVFP4 inference. The BF16 rows repeat the means of Table 3.*

Serving in NVFP4 shifts each checkpoint's accuracy by about one point at most,
up or down.

## Speed: where the time goes

The remaining question is speed. Because the three runs generate different
numbers of tokens per step, we compare their speed in seconds per million
training tokens across all 300 steps (Figure 3).

![Figure 3. Where the generation saving goes: seconds per million tokens by stage for BF16, native NVFP4 and NVFP4 QAT, and mean seconds and tokens per step. Qwen3.5-35B-A3B on 32 GPUs, all 300 steps; the absolute times are not optimized.](fig_speed_en.png)

Generation gets faster with NVFP4, but almost all of that speedup is offset by
slower learner updates and slower weight synchronization. As a result, the
end-to-end step time is about even with BF16. Below, we break down each stage.

### The sampler is faster and smaller

Generation accounts for 83% of a BF16 step, and NVFP4 makes it 1.25× faster.
Benchmarking the sampler alone shows a similar gain: 1.12–1.33× on a
decode-heavy workload and 1.06–1.16× on a prefill-heavy one (Figure 4).

![Figure 4. Sampler memory per GPU, and the NVFP4/BF16 throughput ratio against concurrency for a decode-heavy and a prefill-heavy workload.](fig_sampler_en.png)

The sampler also requires less memory (Table 5).

| Per GPU | BF16 | NVFP4 |
| :-- | --: | --: |
| Model weights | 65.45 GiB | 28.80 GiB |
| Memory available for the KV cache | 67.43 GiB | 104.85 GiB |
| KV cache capacity (tokens) | 2.53M | 3.94M |

*Table 5. Sampler memory as reported by vLLM at startup, Qwen3.5-35B-A3B-Base.*

The freed memory goes to the KV cache, which holds 1.55× as many tokens. The
learner's memory use does not change because its parameters stay in BF16 and
its Adam optimizer moments stay in FP32.

### The learner is slower with TE 2.20.2

Native NVFP4 training is 1.56× slower per token for the learner update and
1.85× slower when computing old-policy log-probabilities. Because a 4-bit GEMM
should not be slower than a BF16 one, we profiled a single update micro-batch
to see where the time goes (Table 6).

| One update micro-batch, one rank | BF16 | Native NVFP4 |
| :-- | --: | --: |
| Wall time | 3.0 s | 6.2 s |
| CUDA kernels launched | 30,496 | 126,608 |
| of which GEMMs | 21,288 | 21,408 |
| of which quantize, scale and dequantize | 0 | 52,224 |
| GPU busy | 1.2 s (39%) | 1.5 s (25%) |
| GPU idle | 1.8 s | 4.7 s |

*Table 6. Profile of one update micro-batch (single-rank forward and backward only, vs. the 1.56× full-stage average above).*

The GEMMs are not the cause: both runs launch almost the same number of them.
Instead, NVFP4 adds a large number of small quantization and scaling kernels,
and the GPU sits idle most of the time while it waits on the CPU. The cause is
a single code path in TE 2.20.2. When activations use per-token scales, TE
handles the experts one by one in a Python loop instead of in a single batched
call (the grouped GEMM), and every iteration launches its own small kernels.

QAT is the slowest learner (1.87× slower per token for the update), for a
different reason: it runs fake quantization on top of a full BF16 forward and
backward pass.

### Weight synchronization is slower

NVFP4 weights are exported one expert at a time. On this model, that produces
about 100k tensors per update, compared with 68 for BF16. As a result, weight
synchronization takes 23 s per step instead of 6 s.

Both overheads, the TE Python loop and the per-expert weight export, come from
the current implementation, not from the NVFP4 format itself.

## Try it

Both recipes use the same sampler settings and differ only in the learner
configuration. Full configurations are in
[`docs/low_precision/nvfp4.md`](https://github.com/verl-project/verl/blob/main/docs/low_precision/nvfp4.md)
and
[`docs/low_precision/qat.md`](https://github.com/verl-project/verl/blob/main/docs/low_precision/qat.md).
The native NVFP4 learner also needs the Transformer Engine settings in
[`examples/real_nvfp4/runtime_env.yaml`](https://github.com/verl-project/verl/blob/main/examples/real_nvfp4/runtime_env.yaml),
which verl checks at startup.

With a Ray cluster already running, you can launch the in-repo DAPO example on
Qwen3.5-35B-A3B, which uses the settings of Table 1, as follows:

```bash
MODEL_PATH=/shared/models/Qwen3.5-35B-A3B-Base \
TRAIN_FILE=/shared/data/train.parquet \
TEST_FILE=/shared/data/validation.parquet \
EXP_NAME=qwen3.5-native-nvfp4 \
PRECISION_MODE=real_nvfp4 \
bash examples/real_nvfp4/run_qwen3_5_35b_megatron.sh
```

`PRECISION_MODE=real_nvfp4` selects native NVFP4. Set
`PRECISION_MODE=nvfp4_qat` for NVFP4 QAT, or `PRECISION_MODE=bf16` to run the
same job in BF16.

All results in this post were measured with verl `main` at `3255f6b1`, PyTorch
2.13 / CUDA 13, vLLM 0.32.0, Transformer Engine 2.20.2, Megatron-Core 0.19.2,
Megatron-Bridge 0.6.2, FlashInfer 0.7.0.post1, and ModelOpt 0.47 (QAT).

## Limitations and open questions

- **Train–rollout KL rises during training.** Over 300 steps, it grows from
  about 0.0020 to 0.0027–0.0029 in the NVFP4 runs, while staying at 0.0003 in
  BF16.
- **Policy entropy differs between recipes.** Over 300 steps, entropy falls
  under BF16 training (0.54 to 0.48), stays flat under native NVFP4 (0.56) and
  rises under QAT (0.54 to 0.73).
- **Longer training can become unstable.** In a separate Qwen3-30B-A3B run,
  response length and accuracy dropped after about 1,100 steps with native
  NVFP4, but not in the BF16 control run. The Qwen3.5 runs here stop
  at step 300.
- **Routed experts only, vLLM only.** Attention, the router, shared experts, and the
  boundary layers stay in BF16. On the sampling side, per-token NVFP4 is
  supported only through vLLM.

## Related work

- [The 4-bitter Lesson: Balancing Stability and Performance in NVFP4 RL](https://humansand.ai/blog/nvfp4-rl),
  Ziang Li and humans&, 2026. NVFP4 RL in another stack, with a study of its
  stability.
- [miniTE Technical Report: Stable and Efficient Reinforcement Learning with Native NVFP4](https://www.lmsys.org/blog/2026-10-25-minite),
  Zhen Li et al., LMSYS blog, 2026. Native NVFP4 RL with a different training
  engine.
- [End-to-End 4-Bit Training](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/),
  Jack Cook et al., Thinking Machines, 2026. Training in 4 bits end to end.
