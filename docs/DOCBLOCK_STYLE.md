# Docstring style

How docstrings are written in `routellm/`. The codebase is Python only and uses NumPy-style
sections, as `routellm/quality.py` and `routellm/config.py` show.

**Core principle**: clear description, then parameters, then returns, then raises, then an
example only when behavior surprises. Document intent and behavior, not syntax.

## Philosophy

1. **Clarity first**: what the function does and why; side effects and guarantees.
2. **Progressive disclosure**: one-line summary, then detail, then sections.
3. **Only when needed**: skip obvious functions; add examples for surprising behavior.
4. **Name the config key**: an error or behavior driven by config names the key as a user
   writes it (`tiers.default`, `audit.path`).

## Shape

```python
def load_router_config(path: str) -> RouterConfig:
    """Load router configuration from a YAML file.

    Extended description when needed: preconditions, side effects,
    guarantees.

    Parameters
    ----------
    path : str
        Path to the YAML file.

    Returns
    -------
    RouterConfig
        Parsed config.

    Raises
    ------
    FileNotFoundError
        The file does not exist.
    ValueError
        The YAML is malformed or a required key is missing.
    """
```

Section order: `Parameters`, `Returns` (or `Yields`), `Raises`, `Examples`, `Notes`,
`See Also`. Four-space indent; `"""` on its own line for multi-line docstrings, a single line
for one-liners.

### Classes

Document the class, not `__init__`, when the constructor parameters are obvious. List public
attributes under `Attributes`:

```python
class FineTuneConfig(BaseModel):
    """Configuration for trace recording.

    Attributes
    ----------
    enabled : bool, optional
        Enable trace recording (default False).
    trace_dir : str, optional
        Directory to save traces (default ".routellm_traces").
    """
```

### Module docstrings

Every module opens with what it is for and, when it reads config, the YAML it reads:

````python
"""Audit events: one record per request of what was decided and why.

```yaml
audit:
  sink: file
  path: /var/log/routellm/audit.jsonl
```
"""
````

## When to skip

- Private (`_name`) functions, unless behavior is surprising.
- `__init__` with obvious parameters: document the class instead.
- Simple properties and getters.
- Test functions, unless the case is non-obvious; the test name carries the claim.

## Examples: include or skip

Include an example when:

- behavior surprises (thresholds, state mutation, fallbacks);
- the return shape is ambiguous (a dict with specific keys, a tuple);
- setup takes several steps;
- edge cases matter (empty input returns 0.0, None raises).

Skip it when the signature and summary already say everything, when the function is a thin
wrapper, or when the setup belongs in a page under `docs/` (link it instead).

```python
Examples
--------
>>> router = load_router_config("config.yaml")
>>> router.calculate_strong_win_rate("prompt", 0.5, [])
0.0
```

## Common mistakes

| Avoid | Prefer |
|---|---|
| `"""Takes a ctx and returns an error."""` (restates the signature) | `"""Block until processed or cancelled; raise on validation failure."""` |
| `"""Compute DKL correction w/ empirical dist."""` (unexplained jargon) | `"""Correct for distribution shift between training and inference data."""` |
| `threshold : float` with no range | `threshold : float` / `Cutoff in [0, 1].` |
| `"""Split data."""` with no edge cases | State empty-input and out-of-range behavior under `Raises` |
| `"""Calculates the score and returns it."""` | `"""Score in [0, 1]; 0 means the strong model is needed."""` |

## Checklist

- [ ] Description states intent, not syntax.
- [ ] Parameters list type and purpose where the type alone does not.
- [ ] Returns state format and range when non-obvious.
- [ ] Raises lists the expected exceptions.
- [ ] Examples only where behavior surprises.
- [ ] Config-driven behavior names the key.
- [ ] Nothing restates the signature.

## References

- [NumPy docstring guide](https://numpydoc.readthedocs.io/en/latest/format.html)
- [Google Python style guide](https://google.github.io/styleguide/pyguide.html)

---

**Next:** [adapters.md](adapters.md) for the adapter contract these docstrings sit on. ·
[Docs index](README.md)
