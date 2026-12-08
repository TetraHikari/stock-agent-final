| Metric | naive | full |
|---|---|---|
| Success, simple queries (%) | 61.1 | 94.4 |
| Success, complex queries (%) | 86.7 | 96.7 |
| Success, overall (%) | 77.1 | 95.8 |
| Success, 5 midterm queries (%) | 66.7 | 100.0 |
| Success, 11 new queries (%) | 81.8 | 93.9 |
| Success, held-out queries (%) | None | None |
| Avg tool calls / query | 5.4 | 3.65 |
| Avg LLM calls / query | 3.0 | 2.67 |
| Avg tokens / query | 15218 | 6626 |
|   of which prompt | 13031 | 5923 |
|   of which completion (incl. reasoning) | 2187 | 703 |
| Largest single prompt (tokens) | 29566 | 5573 |
| Avg wall time / query (s) | 36.7 | 22.3 |

**Failure rate by category (% of all runs)**

| Metric | naive | full |
|---|---|---|
| bad_arguments | 10.4 | 0 |
| crash | 6.2 | 0 |
| no_answer | 4.2 | 0 |
| wrong_answer | 2.1 | 4.2 |

**Passes per query (passed/trials)**

| Query | naive | full |
|---|---|---|
| M1 (simple) | 3/3 | 3/3 |
| M2 (simple) | 0/3 | 3/3 |
| M3 (complex) | 3/3 | 3/3 |
| M4 (complex) | 2/3 | 3/3 |
| M5 (complex) | 2/3 | 3/3 |
| N1 (simple) | 3/3 | 3/3 |
| N2 (simple) | 3/3 | 3/3 |
| N3 (simple) | 2/3 | 3/3 |
| N4 (complex) | 3/3 | 3/3 |
| N5 (complex) | 1/3 | 2/3 |
| N6 (complex) | 3/3 | 3/3 |
| N7 (complex) | 3/3 | 3/3 |
| N8 (complex) | 3/3 | 3/3 |
| N9 (complex) | 3/3 | 3/3 |
| N10 (complex) | 3/3 | 3/3 |
| N11 (simple) | 0/3 | 2/3 |

**Average tokens per query**

| Query | naive | full |
|---|---|---|
| M1 | 2100 | 3100 |
| M2 | 2295 | 3320 |
| M3 | 15975 | 6592 |
| M4 | 56506 | 9701 |
| M5 | 12475 | 14840 |
| N1 | 2073 | 3157 |
| N2 | 1188 | 1617 |
| N3 | 7164 | 5155 |
| N4 | 25106 | 6211 |
| N5 | 83459 | 19319 |
| N6 | 7654 | 7468 |
| N7 | 5530 | 3569 |
| N8 | 9710 | 5731 |
| N9 | 5169 | 4265 |
| N10 | 3653 | 8632 |
| N11 | 3435 | 3337 |
