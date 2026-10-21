# Prompt banks

Question banks for the `prompt_bank` measure: `measures: {prompt_bank: {bank: short}}` reads `short.yaml`.

| bank | questions | from |
|---|---|---|
| `short` | 5: capital, math, colors, code, translate | CDog's severity sweep (`code/bitflip_compare.py`) |
| `long` | 27: facts, arithmetic, logic, language, translation, code, format, summary | jonasbranch's deep probe (`prompts_long.json`, 59801cb) |

Both are copied unchanged, so results stay comparable with CDog's.

## Format

```yaml
- id: capital                       # unique in the bank; the answers file uses it
  text: What is the capital of France? Answer in one short sentence.
  check: {type: regex, pattern: '\bparis\b'}
```

| check `type` | correct when |
|---|---|
| `regex` | `pattern` matches somewhere in the answer |
| `all_regex` | every regex in `patterns` matches |
| `all_substring_groups` | every group in `groups` has at least one of its words in the answer, in any case |

Regexes ignore case unless `ignorecase: false`. Write them in single quotes, so YAML leaves the backslashes alone.

## Known brittle checks

The checks are deliberately simple, and some are wrong in edge cases. They stay as they are, because a bank only needs a clean model that answers the same way every time (T1): `n_same_as_clean` catches any change, right or wrong.

- `colors` wants red, blue and yellow or green, so "cyan, magenta, yellow" fails.
- In CDog's 2026-10-15 deep probe, the clean model failed `subtract`, `logic_sequence` and `word_problem` every time (01 §4.1 item 7). Those three carry no `n_correct` signal on that model, only `n_same_as_clean`.
- `chemical_symbol` accepts any answer containing the word "au".
