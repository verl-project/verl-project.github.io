---
title: "verl-genrank v0.1.0: Reinforcement Learning for Generative Rankers"
date: 2026-12-19
authors:
  - "Xueying Lu"
  - "Yiming Yue"
author_links:
  "Xueying Lu": "https://github.com/eteluna"
  "Yiming Yue": "https://github.com/yueyiming2009"
summary: "verl-genrank trains LLM rankers with RL on unmodified verl. A 3B setwise ranker beats Rank-R1 trained on the same MS MARCO data with a third of the tokens, and transfers to BRIGHT and BEIR at 3B, 7B and 14B."
image: "cover.png"
tags:
  - release
  - ranking
  - training
  - rollout
  - recipes
math: true
toc: true
draft: true
---

<!-- TODO before publishing: make verl-project/verl-genrank public, point the code links at the v0.1.0 tag, and add the technical report to the link line below. -->

**Code:** [verl-genrank](https://github.com/verl-project/verl-genrank) · **Recipe:** [MS MARCO example](https://github.com/verl-project/verl-genrank/tree/main/examples/msmarco) · **Docs:** [architecture guide](https://github.com/verl-project/verl-genrank/blob/main/docs/guides/ranking-architecture.md)

We are releasing **verl-genrank v0.1.0**, a library for training generative rankers
with reinforcement learning (RL) on an unmodified [verl](https://github.com/verl-project/verl).
A generative ranker is a language model that reads a query together with its
candidates and judges them. verl-genrank adds what a general RL trainer lacks for
ranking: rewards computed from the probabilities of label tokens, an NDCG reward, an
optional label loss on the actor, and credit assignment and mini-batching for sessions
that produce many responses. The first release ships two call patterns, setwise and
pointwise. A new ranking task is a data script; the rest is configuration.

On public benchmarks, a setwise ranker trained with GRPO from Qwen2.5-3B-Instruct on
MS MARCO beats Rank-R1 trained on the same groups from the same model: **0.6889 against
0.6743** NDCG@10 on TREC DL 2019 and 2020, with 9 model calls and about a third of the
generated tokens per query. The gap is wider out of domain, **0.2752 against 0.1501** on
BRIGHT and **0.5656 against 0.4969** on five BEIR datasets, and it holds at 7B and 14B.
For pointwise ranking, a per-response counterfactual advantage improves Rank1-3B by
**+0.0302** NDCG@10 on TREC DL, where the standard GRPO advantage gives no gain.

## Why ranking needs more from an RL trainer

LLM rankers come in several call patterns: **pointwise** (one call judges one
document, as in [Rank1](https://arxiv.org/abs/2502.18418)), **pairwise** (one call
compares two), **setwise** (one call compares a set, as in
[Rank-R1](https://arxiv.org/abs/2503.06034)) and **listwise** (one call writes a
permutation, as in [RankGPT](https://arxiv.org/abs/2304.09542)). Recipes such as
Rank-R1 fit a general RL trainer because their reward reads the decoded text: Rank-R1
earns 1 when its answer names the relevant passage. A ranker that scores *every*
candidate needs four more things from the trainer:

1. **Label probabilities as scores.** A ranking score must be continuous, so the
   reward must read the probabilities of the class tokens where the model wrote them,
   not only the decoded label.
2. **A ranking reward.** The reward is the NDCG@k of the group ranked by those
   scores, with graded gains.
3. **A label loss.** The reward reads detached probabilities, so it cannot calibrate
   the labels. A cross entropy on the actor's class logits can.
4. **Advantages and mini-batches for sessions with many outputs.** A pointwise
   session writes one response per candidate, and all of them share one reward. A
   per-response advantage helps, and actor mini-batches must count prompts, not rows.

verl-genrank adds these four parts through verl's agent loops, rollout server and
actor engine, without changing verl's code.

## How verl-genrank works

{{< figure src="architecture.svg" alt="verl-genrank architecture: query bundles feed setwise or pointwise loops, selected-token rollout and ranking rewards, which connect to upstream GRPO, the actor update and weight synchronization" caption="verl-genrank components (blue) on upstream verl infrastructure (gray). Rollout evidence feeds detached ranking rewards; the optional label loss adds a separate gradient path." >}}

The agent loop is the only part that depends on the call pattern. The rollout server,
the label readout, the trainer and the actor engine serve every loop.

### Label probabilities from rollout

verl-genrank registers its own vLLM server replica. For a ranking request it asks vLLM
for the log-probabilities of a fixed set of token IDs, the class tokens, at every
response position, without top-k capture. The result is a compact record: the class
token IDs, the response token IDs and one row of class log-probabilities per kept
position. This evidence feeds detached rewards only. The loops strip it before the
actor batch, and the actor recomputes its own logits for the update.

The capture is cheap. Generation, capture included, takes 2.3 s of a 39.7 s setwise
step for Qwen2.5-3B on 4 B300 GPUs and 4.3 s of 45.6 s on 4 H200 GPUs, so the capture
costs under 10% of a setwise step. Most of a step is the actor's forward and backward
passes.

### Two call patterns

**Setwise.** A prompt holds one query and D candidates (20 in this post) with
positional IDs `D01` to `D20`. The model writes one line per candidate, in the given
order, with `R` for relevant and `N` for not relevant:

```text
D01: N
D02: R
D03: N
...
D20: N
```

The loop parses the response at the token level. A missing, repeated, reordered or
extra line invalidates the whole response, which then earns reward 0. With classes
\(c\) and gains \(g_c\), the score of candidate \(d\) is its expected gain under the
class probabilities read at its label:

$$
s_d = \frac{\sum_c g_c \, p_d(c)}{\sum_c p_d(c)}
$$

For two classes with gains 0 and 1, this is \(p_d(\text{R}) / (p_d(\text{R}) + p_d(\text{N}))\).
The reward is the NDCG@k of the group ranked by these scores, using the gains of the
gold classes. One call ranks the whole group, and upstream GRPO normalizes the rewards
of the \(n\) samples of each prompt.

**Pointwise.** A session writes one response per candidate, each ending with a marker
token and a label, for example `</think> true`. The loop reads p(true) at each label,
ranks the session's candidates by it, and gives every response the session's NDCG@10.
verl's V1 trainer samples \(K\) sessions per query.

| | Setwise | Pointwise |
| --- | --- | --- |
| Model input | Query and all D candidates | Query and one candidate |
| One sampled session | One response with D labels | D separate responses |
| Candidate score | Class probabilities at its label line | p(true) at its response's label |
| Reward | NDCG@k of the complete ranking | NDCG@k of the complete ranking |

### Credit assignment

`genrank.advantage` selects what the policy gradient uses:

- `session` (default): upstream GRPO computes one advantage per session and
  broadcasts it to the session's outputs. In a pointwise session, all D responses get
  the same value.
- `counterfactual` (pointwise only): one advantage per response, described below.
- `none`: zero advantages, so only the label loss and the KL loss train the actor.
  This is the control for an arm that adds the label loss to GRPO.

The session advantage has a blind spot. With D = 20 candidates and K = 4 sessions, the
sessions of a query often reach the same NDCG, and then all 80 responses get zero. The
counterfactual advantage asks, for each response, what the session would have earned
with that candidate's response taken from each other session of the same query:

$$
A(s,d) = R(s) - \frac{1}{K-1}\sum_{s' \neq s} R\big(s \text{ with candidate } d \text{ read from session } s'\big)
$$

A response that does not change the ranking gets zero. A response that moves a
relevant candidate up gets a positive value. The baseline of a response depends only on
the other sessions, so the policy-gradient estimate stays unbiased; a CPU test checks
this by exact enumeration on a small label model.

### Actor label loss

The reward reads detached probabilities, so it cannot train the label distribution
itself. A positive `genrank.label_loss.weight` swaps in an actor engine that adds a
cross entropy on the class tokens at each parsed label:

```yaml
genrank:
  label_loss:
    weight: 1.0                # 0 (default) disables it
    normalize_over: token_set  # or vocab
```

`token_set` is a categorical cross entropy over the class logits. `vocab` is a binary
cross entropy on the full-vocabulary probability of the positive class tokens, computed
in float32. Labels that did not parse or have no gold class are left out, and a
device-side check confirms that each label position holds the sampled class token.

### Mini-batches and the actor head

Upstream sizes an actor mini-batch as `ppo_mini_batch_size` × n rows, which assumes
one output per session. A pointwise prompt yields D times as many rows.
`RankingTrainer` keeps `ppo_mini_batch_size` counting prompts, so the number of
optimizer updates per step does not change with the number of candidates. It pads the
batch to fit the data-parallel and micro-batch sizes, and spreads the padding so that
no rank gets a mini-batch of padding only.

Ranking prompts are long and responses are short, so most of the actor's vocabulary
projection is wasted. A response-only LM head (`genrank.response_only_lm_head`, on by
default where the run supports it) projects only the rows that predict response
tokens, also on Liger fused kernels.

### Pinned to an unmodified verl

verl-genrank pins one unmodified verl commit and vLLM 0.23.0. It extends verl with
subclasses and registered components rather than by vendoring or monkey-patching verl's
engine code. Where those components depend on upstream internals, verl-genrank checks
SHA-256 fingerprints of the upstream files and stops at startup when they change, so a
verl upgrade cannot silently change ranking behavior. The fingerprints are a temporary
safeguard; the plan is to replace the rollout override with two upstream hooks
([verl-project/verl#7735](https://github.com/verl-project/verl/issues/7735)).

## Results

All numbers below come from the
[MS MARCO example](https://github.com/verl-project/verl-genrank/tree/main/examples/msmarco)
in the repository, which holds the data, training and evaluation scripts for each of
them.

- **Training data.** Groups are built as Rank-R1 builds them, from Tevatron's copy of
  MS MARCO passage ranking: for each query, the first positive passage and 19 of its
  BM25 negatives in a seeded random order. There are 8,192 training queries and 512
  validation queries.
- **Training.** Every setwise arm starts from Qwen2.5-3B-Instruct, the base model of
  Rank-R1-3B, and runs one epoch: 512 steps of 16 queries × 8 responses, learning rate
  1e-6, KL loss 0.001, on 4 GPUs. A step takes about 40 s on B300 and 46 s on H200.
- **Evaluation.** Each model reranks the BM25 top 100 with greedy decoding. Setwise
  models use sliding windows of 20 with stride 10, as in RankGPT, which takes 9 calls
  per query. Rank-R1 models use Rank-R1's heapsort, which takes about 20.
- **Statistics.** NDCG@10 at step 512, averaged over training seeds 17, 18 and 19.
  Brackets are 95% paired bootstrap intervals over queries. They reflect query
  sampling, not the spread over training seeds.

### Setwise against Rank-R1 on the same data

"Setwise labels" is the NDCG reward plus the label loss (`token_set`, weight 1).

| NDCG@10 | Rank-R1 | Setwise labels |
| --- | ---: | ---: |
| TREC DL 2019 (43 queries) | 0.6889 | 0.7082 |
| TREC DL 2020 (54 queries) | 0.6627 | 0.6736 |
| TREC DL, pooled (97 queries) | 0.6743 | **0.6889** (+0.0146 [−0.0008, +0.0291]) |
| MS MARCO validation (512 groups) | 0.8650 | **0.8953** (+0.0303 [+0.0180, +0.0430]) |
| Model calls per query | about 20 | 9 |
| Generated tokens per DL19 query | 3,537 | 1,080 |

- On validation, setwise labels is ahead by 0.030, and the interval excludes zero. On
  pooled TREC DL it is ahead in all three seeds; the mean difference is +0.0146, with
  an interval that just includes zero.
- It generates about 3.3 times fewer tokens than Rank-R1 and makes fewer than half the
  calls.
- Reasoning in a `<think>` block before the labels gives no measurable gain:
  +0.0046 [−0.0021, +0.0113] on TREC DL. That variant is not in v0.1.0.

### Both training signals matter

This ablation removes one term at a time. It also adds a supervised control that
fine-tunes the same model on the gold-label responses of the same 8,192 groups.

| NDCG@10, Qwen2.5-3B-Instruct | TREC DL, pooled | Validation |
| --- | ---: | ---: |
| Zero-shot | 0.6012 | 0.6999 |
| Supervised fine-tuning | 0.6227 | 0.8776 |
| Reward only | 0.4993 | 0.6236 |
| Label loss only (`genrank.advantage=none`) | 0.6737 | 0.8679 |
| Reward + label loss | **0.6889** | **0.8953** |

- Reward + label loss beats supervised fine-tuning on the same data by +0.0662
  [+0.0480, +0.0833] on TREC DL, and also on validation, BRIGHT and BEIR.
- The reward adds to the label loss: +0.0153 [+0.0051, +0.0253] on TREC DL and
  +0.0275 [+0.0177, +0.0375] on validation.
- The label loss alone loses the output format at test time. For one seed, 43% (DL19)
  and 49% (DL20) of its windows do not parse.
- The reward alone ends below the zero-shot model. A likely cause, which we did not
  measure: a label's probability is fixed before the label is sampled, so the sampled
  label barely moves the reward.

### Out of domain: BRIGHT and BEIR

None of these models saw BRIGHT or BEIR in training; all are the step-512 MS MARCO
checkpoints.

| NDCG@10 | BM25 | Zero-shot | Rank-R1 | Supervised | Setwise labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| BRIGHT, Rank1 candidates (12 subsets) | 0.2702 | 0.2295 | 0.1501 | 0.2159 | **0.2752** |
| BRIGHT, original queries (Rank-R1's setup) | 0.1407 | 0.1450 | 0.1148 | 0.1524 | **0.1919** |
| BEIR (5 datasets) | 0.4744 | 0.4812 | 0.4969 | 0.5054 | **0.5656** |

- On BRIGHT with Rank1's candidates, setwise labels is +0.1252 [+0.1134, +0.1369]
  above Rank-R1, about eight times the TREC DL gap. Rank-R1's training does not carry
  over to BRIGHT: our Rank-R1 and the released Rank-R1-3B score about the same, both
  about 0.12 below this strong BM25. Setwise labels is level with BM25.
- With the original queries, the Rank-R1 paper's setup, setwise labels is 0.0512 above
  BM25. It is also above the paper's Rank-R1-7B (0.164), which was measured on
  slightly different BM25 candidates.
- On BEIR (TREC-COVID, NFCorpus, Touche-2020, DBpedia-entity and SciFact), setwise
  labels is +0.0688 [+0.0576, +0.0803] above Rank-R1, and every setwise seed beats
  every Rank-R1 seed. Touche-2020 gives the largest gap; without it, the mean gap is
  +0.052. Setwise labels generates about one-sixth of Rank-R1's tokens (1,003 against
  5,813 per query).

### Larger and newer models

The same scripts train 7B and 14B models; only the model path changes. A 14B setwise
step takes 77.7 s on 4 B300 GPUs, against 39.7 s at 3B.

{{< figure src="setwise-scaling.png" alt="Setwise labels minus Rank-R1 in NDCG@10 at 3B, 7B and 14B on TREC DL, two BRIGHT setups and BEIR" caption="Setwise labels minus Rank-R1 at matched Qwen2.5-Instruct sizes, in NDCG@10 points (100 × the difference). Bars are 95% paired query-bootstrap intervals; every value averages three seeds." >}}

- Setwise labels stays above Rank-R1 at every size on both BRIGHT setups and on BEIR.
  On TREC DL the gap is +0.0097 at 7B and +0.0119 at 14B, and both intervals include
  zero.
- Rank-R1 gains more from scale. On BRIGHT with Rank1's candidates, the gap shrinks
  from 0.1252 at 3B to 0.0353 at 14B; on BEIR, from 0.0688 to 0.0341.
- With Qwen3-8B (one seed), the two methods are level on TREC DL and BRIGHT. Rank-R1
  on Qwen3 writes its reasoning in Qwen3's own thinking block, which may suit this
  model family better; we did not test this.

### Pointwise: credit for each response

Rank1-3B judges one passage per call: it reasons inside `<think>` and ends with
`</think> true` or `</think> false`. We train it further on the same MS MARCO groups
with the pointwise loop and GSPO sequence-level clipping. Each query gets 4 sessions of
20 responses, so a step has 1,280 responses and takes about 70 s on 4 B300 GPUs. The
rejection-sampling fine-tuning (RFT) control spends the same samples: it keeps the
sampled responses with the correct label and fine-tunes on them.

{{< figure src="pointwise-counterfactual.png" alt="Counterfactual advantage against session GRPO, RFT and Rank1-3B on TREC DL" caption="Pointwise RL from Rank1-3B on pooled TREC DL 2019 and 2020, step 512. Left: gain of the counterfactual advantage over each control, with 95% paired intervals. Right: mean NDCG@10, with the three counterfactual seeds as hollow circles." >}}

- Only the counterfactual advantage improves Rank1-3B: +0.0302 [+0.0165, +0.0449] on
  TREC DL. It is +0.0264 [+0.0185, +0.0348] above the session advantage and +0.0260
  [+0.0141, +0.0388] above the RFT control.
- The session advantage gives no gain. In an early check at step 128, 45% of queries
  had the same reward in all 4 sessions, so all 80 of their responses got zero
  advantage.
- Pointwise ranking is expensive at inference: 100 calls and about 26,000 generated
  tokens per DL19 query, against 9 calls and 1,080 tokens for setwise. Pointwise RL on
  MS MARCO also does not help on BRIGHT.

## Bring your own task

A ranking task is a data script. Each row's `extra_info.genrank` holds the query, the
candidates, the classes with their descriptions and gains, and the gold class of each
candidate. The loop builds the prompt from these fields and checks that the row's
prompt matches them. A feed-ranking task with four graded feedback classes, for
example, looks like this:

```python
from verl_genrank.formatting import SetwiseRankingFormat

FORMAT = SetwiseRankingFormat(
    ("skip", "click", "watch", "like"),
    ("the user will scroll past it without opening it",
     "the user will open it but not watch it long",
     "the user will watch it long",
     "the user will like it, follow its author, comment on it or share it"),
    (0.0, 1.0, 2.0, 3.0),          # gains for NDCG
    task="fit",
)
genrank = {"query": user_history_text,
           "candidates": [{"candidate_id": "D01", "text": caption}, ...],
           "labels": [...], "descriptions": [...], "gains": [...],
           "targets": [2, 0, 3, ...],   # gold class per candidate
           "ndcg_k": 10, ...}
```

The reward then scores each candidate by its expected gain. Two-class and graded tasks
use the same loop, reward and losses.

A new call pattern is a new agent loop. It builds the prompts, asks the rollout server
for the class-token evidence it needs, parses the responses, and writes three things on
each output row: the label positions with their gold classes, a per-candidate readout
and the session's reward. The reward, label loss, advantages and mini-batch sizing then
work unchanged. A pairwise loop, for example, would read p(A) against p(B) at one label
per call and aggregate the comparisons into candidate scores.

## Getting started

Python 3.12 and [uv](https://docs.astral.sh/uv/) are recommended. Start with the CPU
example, which exercises scoring, rewards and the label loss on a tiny random model,
without model downloads or a rollout cluster:

```bash
git clone https://github.com/verl-project/verl-genrank.git
cd verl-genrank
uv sync --frozen --extra examples
uv run python -m examples.generative_ranking.smoke
```

Then install the
[rollout environment](https://github.com/verl-project/verl-genrank/blob/main/docs/guides/rollout-integration.md),
which pins verl and vLLM 0.23.0, and train the setwise MS MARCO arm:

```bash
export PATH="$PWD/.venv-rollout/bin:$PATH"
python -m examples.msmarco.prepare_msmarco --source msmarco-source --output msmarco-groups
python -m examples.msmarco.prepare_setwise --groups msmarco-groups --output msmarco-setwise
SEED=17 bash examples/msmarco/train_setwise.sh grpo_probability_ce msmarco-setwise \
  Qwen/Qwen2.5-3B-Instruct runs/probce
```

The [MS MARCO example](https://github.com/verl-project/verl-genrank/tree/main/examples/msmarco)
has the evaluation, Rank-R1 baseline, BRIGHT, BEIR and pointwise commands behind every
number in this post. The ranking-specific settings are:

| Setting | Values |
| --- | --- |
| `reward_readout` (agent loop) | `probability` (default) or `emitted_label` |
| `genrank.advantage` | `session` (default), `counterfactual` (pointwise only) or `none` |
| `genrank.label_loss.weight` | `0` (default) disables the label loss |
| `genrank.label_loss.normalize_over` | `token_set` (default) or `vocab` |
| `genrank.response_only_lm_head` | `auto` (default), `required` or `disabled` |

The [architecture](https://github.com/verl-project/verl-genrank/blob/main/docs/guides/ranking-architecture.md),
[math](https://github.com/verl-project/verl-genrank/blob/main/docs/guides/ranking-math.md)
and [training](https://github.com/verl-project/verl-genrank/blob/main/docs/guides/ranking-training.md)
guides cover the data flow, the derivations and every startup check. Issues and pull
requests are welcome; see
[CONTRIBUTING.md](https://github.com/verl-project/verl-genrank/blob/main/CONTRIBUTING.md).

## What v0.1.0 does not do yet

- **Two call patterns.** The setwise and pointwise loops ship; pairwise and listwise
  loops are not in this release.
- **Synchronous training only.** Ranking runs on verl's synchronous V1 trainer. The
  async modes use a client that drops the selected-token evidence.
- **No reasoning before setwise labels.** That variant needs parsing of a non-atomic
  closing tag and is not in the library yet.
- **Graded gains are not benchmarked.** The library supports graded classes and gains,
  but the public case studies use MS MARCO, whose training labels are binary.
- **One pinned stack.** verl-genrank runs on one verl commit and vLLM 0.23.0. Other
  vLLM versions are rejected until they pass the GPU and capture tests.

## Contributors

Thanks to everyone who wrote, reviewed and supported verl-genrank v0.1.0: Fedor
Borisyuk, Jari Kolehmainen ([@kolehma8](https://github.com/kolehma8)), Xueying Lu
([@eteluna](https://github.com/eteluna)), Raghavan Muthuregunathan, Yiming Yue
([@yueyiming2009](https://github.com/yueyiming2009)),
[@18lyb12](https://github.com/18lyb12), [@hxw12219](https://github.com/hxw12219),
[@igorlapchuk86](https://github.com/igorlapchuk86) and
[@wuxibin89](https://github.com/wuxibin89).
