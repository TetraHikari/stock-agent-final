| Metric | naive | harness | harness+context | full |
|---|---|---|---|---|
| Success, simple queries (%) | 66.7 | 100.0 | 100.0 | 88.9 |
| Success, complex queries (%) | 56.7 | 73.3 | 100.0 | 96.7 |
| Success, overall (%) | 60.4 | 83.3 | 100.0 | 93.8 |
| Success, 5 midterm queries (%) | 53.3 | 66.7 | 100.0 | 100.0 |
| Success, 11 new queries (%) | 63.6 | 90.9 | 100.0 | 90.9 |
| Success, held-out queries (%) | None | None | None | None |
| Avg tool calls / query | 5.73 | 5.04 | 3.04 | 3.06 |
| Avg LLM calls / query | 2.81 | 2.96 | 2.48 | 2.67 |
| Avg tokens / query | 7682 | 8116 | 5448 | 6248 |
|   of which prompt | 6984 | 7451 | 4861 | 5579 |
|   of which completion (incl. reasoning) | 699 | 665 | 586 | 669 |
| Largest single prompt (tokens) | 14200 | 10046 | 4811 | 5569 |
| Avg wall time / query (s) | 35.5 | 22.8 | 19.1 | 17.0 |

**Failure rate by category (% of all runs)**

| Metric | naive | harness | harness+context | full |
|---|---|---|---|---|
| bad_arguments | 4.2 | 0 | 0 | 0 |
| context_overflow | 12.5 | 12.5 | 0 | 0 |
| crash | 10.4 | 0 | 0 | 0 |
| no_answer | 8.3 | 4.2 | 0 | 0 |
| wrong_answer | 2.1 | 0 | 0 | 6.2 |
| wrong_tool | 2.1 | 0 | 0 | 0 |

**Passes per query (passed/trials)**

| Query | naive | harness | harness+context | full |
|---|---|---|---|---|
| M1 (simple) | 3/3 | 3/3 | 3/3 | 3/3 |
| M2 (simple) | 2/3 | 3/3 | 3/3 | 3/3 |
| M3 (complex) | 1/3 | 3/3 | 3/3 | 3/3 |
| M4 (complex) | 0/3 | 0/3 | 3/3 | 3/3 |
| M5 (complex) | 2/3 | 1/3 | 3/3 | 3/3 |
| N1 (simple) | 2/3 | 3/3 | 3/3 | 3/3 |
| N2 (simple) | 3/3 | 3/3 | 3/3 | 3/3 |
| N3 (simple) | 2/3 | 3/3 | 3/3 | 3/3 |
| N4 (complex) | 2/3 | 3/3 | 3/3 | 3/3 |
| N5 (complex) | 0/3 | 0/3 | 3/3 | 2/3 |
| N6 (complex) | 3/3 | 3/3 | 3/3 | 3/3 |
| N7 (complex) | 3/3 | 3/3 | 3/3 | 3/3 |
| N8 (complex) | 3/3 | 3/3 | 3/3 | 3/3 |
| N9 (complex) | 1/3 | 3/3 | 3/3 | 3/3 |
| N10 (complex) | 2/3 | 3/3 | 3/3 | 3/3 |
| N11 (simple) | 0/3 | 3/3 | 3/3 | 1/3 |

**Average tokens per query**

| Query | naive | harness | harness+context | full |
|---|---|---|---|---|
| M1 | 2098 | 2090 | 2991 | 3101 |
| M2 | 3071 | 2257 | 3196 | 3340 |
| M3 | 7512 | 18225 | 5537 | 6511 |
| M4 | 1579 | 1569 | 5789 | 6194 |
| M5 | 16607 | 30736 | 9419 | 11705 |
| N1 | 1381 | 2094 | 2979 | 3122 |
| N2 | 1949 | 1550 | 1603 | 1586 |
| N3 | 6010 | 6098 | 2147 | 4920 |
| N4 | 47582 | 28835 | 6927 | 6284 |
| N5 | 1613 | 1604 | 16825 | 19272 |
| N6 | 7665 | 7642 | 7815 | 8396 |
| N7 | 5543 | 6327 | 3440 | 3635 |
| N8 | 9690 | 9690 | 5436 | 5758 |
| N9 | 3580 | 5157 | 4119 | 4316 |
| N10 | 3654 | 3658 | 5616 | 8556 |
| N11 | 3381 | 2325 | 3323 | 3272 |
