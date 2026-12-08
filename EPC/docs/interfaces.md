# Interfaces

## Native neural model

```python
from epc.neural import load_model, load_tokenizer
from epc.windows import NativeWindows
from epc import ranking

model = load_model("assets/unixcoder", "assets/line_model.pt", device="cuda:0")
native = NativeWindows(load_tokenizer("assets/unixcoder"), device="cuda:0")
# Run under torch.no_grad(); guard can enforce the caller's resource policy.
features = ranking.extract(code, model, native, guard=lambda: None)
```

`model.EPCEncoderAdaptation` and `losses.effective_supervision_loss` expose the original training implementation. The public loader uses the formal 12-layer encoder-only MIL configuration; optional graph branches in the core are not required by that configuration.

## Frozen detector

Each input JSONL row is `{ "records": [seed22, seed23, seed24] }`.
Each native record contains:

```text
sample_id: string
row: integer
source_sha256: SHA256 of exact UTF-8 source bytes
status: "OK"
probability_vulnerable: native window-aggregator probability
threshold: that seed's native probability threshold
features: six window statistics
native_raw_line_scores: [[one_based_physical_line, raw_logit], ...]
```

The six statistics are first/max/mean window logit, logsumexp of the largest three, standard deviation and log1p(window_count). Detection caps windows at 16; localization does not. `aggregation.window_summary` and `aggregation.detection_plan` implement those transformations.

Calibration JSON is a fitted `line_evidence` object with `head.mu[30]`, `head.sd[30]`, `head.w[31]` and `threshold` in logit space. `evidence.F1Detector.predict(records)` returns `(probability, binary_prediction)`. `calibration.select(...)` fits using grouped development folds; do not provide test labels to selection.

## Learned line order

`ranking.extract` returns `lines`, `x`, `prefix`, `windows`. Add a `sample_id` when storing JSONL. `lines` is a unique physical-line sequence in native rank order; `x` has one 12-dimensional row per candidate. Ranking weights are the original NumPy NPZ state dictionary with `net.0.weight`, `net.0.bias`, `net.2.weight`, `net.2.bias`.

`ranking.orders` returns native/prefix1/learned/prefix1_learned Top-5. The formal mode is `learned`; single-window inputs use the original native order. Full native candidate pools and unavailable inputs must be retained explicitly when evaluating localization; missing references are not safe labels or zero scores.
