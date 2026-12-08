| Metric | naive | full |
|---|---|---|
| Success, simple queries (%) | 50.0 | 100.0 |
| Success, complex queries (%) | 83.3 | 100.0 |
| Success, overall (%) | 72.2 | 100.0 |
| Success, 5 midterm queries (%) | None | None |
| Success, 11 new queries (%) | None | None |
| Success, held-out queries (%) | 72.2 | 100.0 |
| Avg tool calls / query | 2.44 | 1.44 |
| Avg LLM calls / query | 3.22 | 2.22 |
| Avg tokens / query | 6853 | 4042 |
|   of which prompt | 6388 | 3611 |
|   of which completion (incl. reasoning) | 465 | 431 |
| Largest single prompt (tokens) | 4565 | 2017 |
| Avg wall time / query (s) | 17.4 | 6.9 |

**Failure rate by category (% of all runs)**

| Metric | naive | full |
|---|---|---|
| bad_arguments | 22.2 | 0 |
| no_answer | 5.6 | 0 |

**Passes per query (passed/trials)**

| Query | naive | full |
|---|---|---|
| H1 (simple) | 3/3 | 3/3 |
| H2 (complex) | 1/3 | 3/3 |
| H3 (complex) | 3/3 | 3/3 |
| H4 (complex) | 3/3 | 3/3 |
| H5 (complex) | 3/3 | 3/3 |
| H6 (simple) | 0/3 | 3/3 |

**Average tokens per query**

| Query | naive | full |
|---|---|---|
| H1 | 2064 | 3530 |
| H2 | 11422 | 4298 |
| H3 | 2999 | 3456 |
| H4 | 6255 | 4354 |
| H5 | 15004 | 5360 |
| H6 | 3374 | 3256 |
