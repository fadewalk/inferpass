## What this changes

<!-- One or two sentences. Link the issue if there is one. -->

## Why

<!-- The decision this improves, or the bug it fixes. -->

## How to verify

```bash
# commands a reviewer can run
```

## Checklist

- [ ] `python -m pytest -q` passes locally
- [ ] Example configs in `examples/` still run (`inferpass plan -f ...`)
- [ ] New numbers carry units in their names, and units are documented
- [ ] `docs/DESIGN.md` updated if a formula or judgment rule changed
- [ ] No new runtime dependency beyond PyYAML (or a reason is given)
- [ ] No CI workflow added — the local test suite is the gate
