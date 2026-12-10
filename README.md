# AttnWitness

[![Tests](https://github.com/gedouluhui/attnwitness/actions/workflows/ci.yml/badge.svg)](https://github.com/gedouluhui/attnwitness/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/tag/gedouluhui/attnwitness?label=release&sort=semver)](https://github.com/gedouluhui/attnwitness/releases)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://github.com/gedouluhui/attnwitness/blob/main/pyproject.toml)
[![License](https://img.shields.io/github/license/gedouluhui/attnwitness)](LICENSE)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/gedouluhui/attnwitness/badge)](https://securityscorecards.dev/viewer/?uri=github.com/gedouluhui/attnwitness)


![Recorded terminal session](docs/assets/demo.svg)

*Four bundled cases declare a visibility contract and then audit the mask that is actually built. A causal mask matches; a float mask admits one forbidden edge, and the summary names the query and key that can see each other. Paths shortened; every other character is the recorded output. Raw transcript: [docs/assets/demo.txt](docs/assets/demo.txt).*

**Your mask runs. Does it express your attention contract?**

AttnWitness checks an actual attention mask against separately declared token visibility. It returns concrete query–key witnesses, an offline interactive evidence grid, and a bounded counterexample reducer.

No model download, GPU or API key is needed. Experimental v0.2: this is a **hard-visibility contract checker**, not a proof of model quality or whole-model causality.

[Open the recorded demo](https://gedouluhui.github.io/attnwitness/) · [中文快速开始](README.zh-CN.md) · [Verification scope](docs/VALIDATION.md)

## The two-token mistake

```python
import numpy as np
from attnwitness import Token, Policy, audit

policy = Policy([Token("first", "document", 0), Token("second", "document", 1)])
causal = np.array([[True, False], [True, True]])

assert audit(causal, policy).status == "PASS"
result = audit(causal.astype(np.float32), policy)
print(result.to_dict())
# VIOLATION: first -> second is visible, but the contract forbids it.
```

A floating SDPA mask is **added to attention scores**. Converting a boolean mask to 0/1 floats does not preserve hard blocking. Finite negative values remain biases; only negative infinity is recognized here as a hard block.

This is checked against actual CPU SDPA and MHA calls, not just against another copy of the mask-construction code.

## Run it

Python 3.10+ and NumPy 2+. From a virtual environment at the repository root:

```sh
python -m pip install .

# Expected: PASS / exit 0
attnwitness demo --case causal --html correct.html

# Expected: VIOLATION / exit 1, not a crashed demo
attnwitness demo --case float-mask --json evidence.json --html evidence.html

# A cross-document edge and a legitimate bidirectional prefix
attnwitness demo --case packed --html packed.html
attnwitness demo --case prefix --html prefix.html
```

Open the HTML locally. Click matrix cells, filter findings, inspect coverage and download the JSON. Reports contain no remote scripts, fonts, analytics or network calls. Existing reports are preserved unless you supply `--force`.

This project is not claimed to be on PyPI. Install the source checkout or a release wheel, not a guessed registry package.

### Your own contract and mask

```sh
python examples/make_mask.py
attnwitness check examples/causal.json examples/causal.npy --html custom.html
```

The explicit input is bounded JSON plus a numeric NPY file (formats 1.0/2.0, no pickle/object arrays). The input fingerprint is computed from the same bytes that are actually loaded. Output paths cannot overwrite either input, including through a hard link, and without `--force` a file created after preflight is not overwritten.

For batched input, `tokens` contains one token list per batch; `batch_size` and `heads` are explicit JSON fields. A missing mask argument is permitted only as an explicit no-mask case; an optional `is_causal` field is still interpreted and validated.

## Python interfaces

### Declare intent independently

`Policy(tokens, mode=..., require_nonempty=True)` supports `causal`, `packed`, `prefix`, and `bidirectional` modes. A `Token` carries its stable ID, segment, logical position, prefix membership and query/key validity.

Do not generate the expected contract with the mask builder being tested. Invalid queries are unconstrained; invalid keys are blocked for active queries. Prefix membership must form a prefix in each segment's logical order.

For partial declarations, use `MatrixContract(cells, token_ids, require_nonempty=False)` with an integer ndarray: `-1` must block, `1` must permit, `0` is deliberately unconstrained. Coverage reports the unconstrained cells; a partial PASS is not complete validation.

### Inspect real torch tensors

Install an appropriate CPU torch build first when you do not need CUDA:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ".[torch]"
```

```python
from attnwitness.torch_adapter import audit_torch
result = audit_torch(mask_tensor, policy, backend="sdpa")
```

The adapter accepts plain dense CPU boolean/float16/float32/float64 tensors. It does not mutate tensors, gradients, training flags or global hooks. Tensor subclasses and unsupported encodings are rejected.

### Audit a real Transformers mask builder

Install the optional integration (Transformers and its PyTorch builder dependency):

```sh
python -m pip install ".[transformers]"
```

Use a tokenizer directory and chat template already stored on disk. No model or tokenizer is downloaded, and importing AttnWitness does not import Transformers:

```python
from transformers import AutoTokenizer, PreTrainedConfig
from attnwitness import Policy, Token
from attnwitness.transformers_adapter import audit_transformers

tokenizer = AutoTokenizer.from_pretrained("./local-tokenizer", local_files_only=True)
config = PreTrainedConfig(attn_implementation="sdpa")  # or your local model.config
messages = [[{"role": "user", "content": "hello world"}]]
inputs = tokenizer.apply_chat_template(messages, return_dict=True, return_tensors="pt")
policy = Policy([[Token(f"token-{i}", "chat", i)
                  for i in range(inputs["input_ids"].shape[1])]])

result = audit_transformers(
    policy,
    input_ids=inputs["input_ids"],
    attention_mask=inputs["attention_mask"],
    config=config,
)
print(result.to_dict())
```

The adapter runs `transformers.masking_utils.create_causal_mask` (or `create_bidirectional_mask` with `pattern="bidirectional"`) and feeds its actual dense output into the existing auditor. The returned `AuditResult` has the same findings, coverage and witness evidence as any other audit. Declare token IDs, positions, segments and padding validity independently to match your local tokenizer output; do not derive the expected contract from the builder.

Alternatively, pass `tokenizer="./local-tokenizer"` plus `messages=` directly; local tokenizer directories are loaded with `local_files_only=True`, and `chat_template=` accepts a Jinja string or local `pathlib.Path`. Explicit `input_ids`, `attention_mask`, `position_ids` and `inputs_embeds` are also accepted instead of `messages`. `mask_builder=` injects a deterministic builder for tests without either optional dependency. A builder result of `None` is interpreted as implicit causal or bidirectional attention. Only dense CPU SDPA-compatible masks are supported; `BlockMask`, GPU tensors, cross-attention, KV-cache and non-square relations remain outside scope.

### Reduce a builder failure

```python
from attnwitness import reduce_case

reduced = reduce_case(
    tokens,
    builder=my_deterministic_mask_builder,
    policy_factory=lambda subset: Policy(subset, mode="packed"),
    category="forbidden_edge",
    max_calls=256,
)
print(reduced.to_dict())
```

Callables are trusted code, not sandboxed. This mode is limited to 1–64 tokens and nonempty single-token deletions. Original Token objects, segment membership, positions and prefix roles are retained. A completed result is **1-minimal for those deletion operations**, not globally minimal. Exhausting the call budget retains a verified witness but does not claim minimality. A fixed matrix alone cannot produce a minimized builder program.

## Semantics and boundaries

| Input | Meaning |
|---|---|
| SDPA boolean `True` | Permit the edge |
| MHA explicit boolean `True` | Block the edge |
| Finite additive float | Bias, not unconditional blocking |
| Additive `-inf` | Hard block |
| Missing data / MaskedArray / unsupported subclass | Reject, do not silently fill |
| Empty query row | Violation only if the declaration requires it nonempty |

Square CPU self-attention only. MHA requires explicit masks and `is_causal=False`; causal hints are not modeled. When MHA attention and key-padding masks are both floating point, they are summed in their declared dtype before visibility is classified, matching the real backend merge; overflow to `-inf` blocks, while `NaN` and positive infinity are invalid. Mixed floating dtypes are rejected. KV-cache, cross-attention, NestedTensor and GPU-kernel correctness are outside v0.2. An allowed empty row does **not** imply numerical safety.

Default expanded-relation budget: 1,048,576 cells. Work runs in bounded tiles (`--tile-size`, default 128) so the largest temporary relation tile, not the full logical relation, controls checker-side relation memory; caller inputs, other intermediates, and retained output are outside that bound. CLI file loading permits `--max-cells` in 1..16,777,216; values outside that range are input errors. Shape compatibility is checked before elementwise allocation. Finding and preview caps do not cap the total violation count. Retained findings include original-coordinate context windows (`--max-evidence`, `--window-radius`) for their own batch and head; evidence truncation is reported separately from finding truncation. CLI exit codes: 0 PASS, 1 VIOLATION, 2 invalid/unsupported/error.

### Evidence and reduction limits

| Control or result | v0.2.2 limit and meaning |
|---|---|
| Full relation | `batch_size * heads * length²` logical cells must fit `max_cells` (default 1,048,576; Python API accepts any positive integer, CLI check accepts 1..16,777,216). Over-budget input raises `ContractError` before expected/actual relation setup; a broadcast mask does not evade this budget. The supplied input array itself is not a full-relation allocation by the checker. |
| Tiled audit | Every accepted logical cell is checked exactly once in relation tiles of at most `tile_size²` cells per batch/head (default 128; range 1..1024). Tiling bounds each relation tile, not total working memory, caller-owned input memory or aggregate output. `sampling` is false and `checked_cells` equals `total_cells` on completion. |
| Preview cap | `preview` shows only batch 0, head 0 and the first `min(length, 16)` query/key positions. `preview.truncated` records omitted batches, heads or positions. Preview omission never changes detection or PASS/VIOLATION. |
| Evidence cap | `max_evidence` retains context windows for at most the first 0..128 ordered findings (default 16), each within `window_radius` 0..8 around its own query/key (default 3). Empty-query evidence summarizes the entire row. `evidence_truncated` compares retained windows with retained findings; `max_evidence=0` still performs the complete audit. |
| Finding cap | `max_findings` retains at most 1..4096 findings (default 128), across categories. `violation_count` and `counts` remain exact over the complete relation; `findings_truncated` reports omitted findings. Caps bound stored examples, not scanned cells. |
| Reducer budget | `reduce_case` accepts 1..64 tokens in one sequence and `max_calls` ≥ 1 (default 256). The initial witness costs one call, every single-token deletion attempt costs one call before invoking trusted callbacks, and the first accepted deletion restarts the scan. Budget exhaustion returns the last verified violating case with `complete=false` and `minimality=null`; no minimality is claimed. |
| Complete PASS vs minimized witness | PASS means no violation in every checked cell under the declared contract. It is complete contract validation only when `complete_relation_contract=true` (no unconstrained cells); a partial `MatrixContract` can pass its constrained cells while `0` cells remain unknown. A completed reducer result is only **1-minimal under nonempty single-token deletions** for trusted deterministic callbacks, not globally minimal and not a minimized program. Neither result proves model quality or whole-model causality. |

## Tests and comparisons

```sh
python -m pip install -e ".[torch,transformers]"
python -m unittest discover -s tests -v
python scripts/check_docs.py
python -m build
```

Tests include hand-calculated relations, actual torch calls, a NumPy-only fake Transformers builder, a real local-tokenizer/Transformers integration (skipped when the optional extra is unavailable), missing-data and allocation-order regressions, HTML injection checks, file fingerprint binding, public-demo byte consistency, and temporary-copy mutations that must reach named behavioral assertions. No live source is modified by mutation tests.

### Reproducible tiled-audit benchmarks

The v03 benchmark runs every sample in a fresh process and records child-only median/p95 audit runtime, OS peak RSS, hardware/software versions, exact counters, complete results and canonical SHA-256 result hashes. Parent-issued invocation IDs bind each result to its actual child launch without treating OS PID reuse as failure. Tile sizes 32/128/512 must preserve the verdict, exact counts, retained finding witnesses and invariant coverage; validation fails closed on missing or contradictory truth before publishing raw JSON.

```sh
# CI smoke: 512 tokens × 4 heads = 1,048,576 cells, 128 MiB per-child ceiling
python scripts/benchmark.py --profile smoke --memory-ceiling-mib 128 \
  --output benchmarks/v03/smoke.json

# Nightly full matrix: 256/512/1024 tokens × 4 heads
python scripts/benchmark.py --profile full --memory-ceiling-mib 128 \
  --output benchmarks/v03/full.json

python scripts/benchmark.py --validate benchmarks/v03/smoke.json \
  --profile smoke --memory-ceiling-mib 128
```

The 128 MiB limit is process peak RSS, including interpreter/NumPy/input/result memory, not a total-memory or caller-allocation guarantee. CI runs the million-cell smoke on pushes, pull requests, manual dispatches and `v*` tags; full runs execute nightly at 03:17 UTC and on manual dispatch, with raw JSON uploaded as artifacts. See [benchmark methodology](benchmarks/v03/METHODOLOGY.md), [recorded smoke JSON](benchmarks/v03/smoke.json) and [recorded full JSON](benchmarks/v03/full.json) for measurement boundaries, exact fields and all three relation sizes.

PyTorch executes masks; Transformers and Attention Gym already provide powerful constructors and backend adapters. AttnWitness adds a separately declared relation, concrete evidence and bounded reduction. It does not claim to invent masking or replace a well-tested constructor. See [SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), [Transformers mask handling](https://huggingface.co/docs/transformers/en/attention_interface), and [Attention Gym](https://meta-pytorch.org/attention-gym/masks/).

## License

Original code: MIT. NumPy, optional PyTorch and optional Transformers keep their own licenses. Dependency binaries, model weights and private training data are not bundled.

## Quickstart and support

### Problem
Check an actual attention mask against separately declared token visibility and return concrete query-key witnesses.

### Install
```sh
python -m pip install .
```

### Success
```sh
attnwitness demo --case causal --html correct.html
```
Expected: The causal contract passes and exits 0.

### Deliberate failure
```sh
attnwitness demo --case float-mask --json evidence.json --html evidence.html
```
Expected: The forbidden visible edge is reported as VIOLATION and exits 1.

### Evidence and coverage boundaries
Evidence includes hand-calculated relations, actual CPU SDPA/MHA calls, missing-data and allocation-order regressions, HTML injection checks, file fingerprint binding, and temporary-copy mutations. Coverage is square CPU self-attention under the documented mask encodings, not model quality or whole-model causality.

### Support status
Version 0.2.3 supports Python 3.10+ and NumPy 2+; the optional torch adapter requires an appropriate CPU torch build, and the optional Transformers adapter requires the `transformers` extra. This is experimental v0.2 and is not claimed to be on PyPI. Maintenance is best-effort with no SLA.

### Limitations
KV-cache, cross-attention, NestedTensor, GPU kernels, causal hints, and tensor subclasses are outside scope. The default expanded-relation budget is 1,048,576 cells; finding and preview caps do not cap the total violation count.
