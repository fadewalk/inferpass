# Contributing

Thanks for looking. inferpass is small on purpose: one model, one judgment rule,
no infrastructure. Keeping it that way is a feature.

## What is most useful

| contribution | why it matters |
|---|---|
| **Calibration reports** | The estimator's efficiency factors are guesses until someone measures real hardware. One `plan` vs measured benchmark pair is worth more than a feature. |
| **Benchmark parser fixes** | GuideLLM and AIPerf outputs drift between versions. If a file parses wrong, attach a redacted sample. |
| **Catalog entries** | New GPUs and model architectures, with a source for the numbers. |
| **Bug reports with input files** | A plan YAML plus the expected and actual output. |

Feature requests are welcome but read [docs/PRODUCT.md](docs/PRODUCT.md) first:
the non-goals are deliberate.

## Development

```bash
git clone https://github.com/fadewalk/inferpass
cd inferpass
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q
```

There is no CI pipeline and no build step. The test suite is the gate; a change
is ready when `pytest` passes locally and the example reports still render.

## Style

- Python 3.10+, standard library first. `PyYAML` is the only runtime dependency
  and adding another needs a good reason.
- Type hints on public functions. Dataclasses over dicts for anything that
  crosses a module boundary.
- Numbers carry units in their names (`ttft_ms`, `cost_per_million_output_tokens`).
  Time is milliseconds, memory is GiB, bandwidth is GB/s. Do not mix them.
- Comments explain *why*, not *what*. The formula comments in `estimator.py` are
  the model's documentation; keep them accurate when you change the math.

## Changing the estimator

The estimator is a claim that can be wrong. If you change a formula:

1. Explain the physical effect you are modelling and its direction.
2. Add or update a test that pins the behaviour (for example "tighter SLO never
   increases concurrency").
3. Update [docs/DESIGN.md](docs/DESIGN.md). A formula that exists only in code
   is a bug.

## Changing the gate

The gate's job is to be trusted. Two rules:

- Never make `WARN` fail the build by default. A gate that fires on noise gets
  disabled, and then it protects nothing.
- Never compare a metric without knowing its direction. Latency growing is bad;
  throughput growing is good.

## Submitting

- Open an issue first for anything larger than a parser fix or a catalog entry.
- One logical change per pull request.
- Include the command you ran and its output in the description.

## Calibration report format

Attach or paste:

```yaml
hardware: H100-SXM-80GB x1, tp=1
model: Qwen3-32B, fp8
workload: prompt=1024, output=512
slo: ttft=800ms, tpot=50ms
measured: ttft_p95=402ms, tpot_p95=31.8ms, output=8207 tok/s, concurrency=128
predicted: (paste `inferpass plan --json` output)
```

That is enough to fit the three efficiency factors and ship a better default.

## License

By contributing you agree your work is released under the MIT license.
