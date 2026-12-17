# Benchmark Datasets

To respect the original benchmark licenses, raw dataset JSON files are not bundled in this repository.
Please download them from their official repositories and place them in this `data/` directory:

1. **LoCoMo** (`locomo10.json`)
   - Source: [snap-research/locomo](https://github.com/snap-research/locomo) (Maharana et al., ACL 2024)
   - Target path: `data/locomo10.json`

2. **LongMemEval** (`longmemeval_s_cleaned.json`)
   - Source: [xiaowu0162/LongMemEval](https://github.com/xiaowu0162/LongMemEval) (Wu et al., ICLR 2025)
   - Target path: `data/longmemeval_s_cleaned.json`

## Data Hygiene Notes

`src/data.py` automatically applies two benchmark data-hygiene fixes identified in Section 4 of the paper:

1. **Weekday-suffix timestamp parsing**: strips parenthesized weekday tokens (e.g., `"2023/05/20 (Sat) 02:21"` -> `2023-05-20 02:21`) so all 23,867 session timestamps and 500 question dates parse cleanly.
2. **Canonical chronological ordering**: stably sorts `haystack_sessions` by `(parsed_datetime, original_index)` in `lme_sessions()`, fixing chronological misordering present in 211/500 questions.
