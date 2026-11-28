# Benchmark Results — 2026-11-28

Hardware: MacBook Pro M5 32GB (backend/model per run — see sections below)

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | qwen3.6-35b-a3b-mtp-baseline-2026-11-28:qwen3.6-35b-a3b-mtp-baseline-2026-11-28 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 1 | easy | baseline | 13656ms | 13.8s | 18.5 |
| 2 | easy | code-no-tools | 481ms | 2.3s | 82.4 |
| 3 | medium | reasoning | 406ms | 33.0s | 51.7 |
| 4 | medium | long-output | 460ms | 20.3s | 68.0 |
| 5 | medium | thinking-toggle | 4756ms | 39.7s | 51.1 |
| 6 | hard | agentic-single-tool | 10495ms | 10.7s | 445.7 |
| 7 | hard | agentic-multi-step | 4372ms | 20.0s | 42.2 |
| 8 | hard | agentic-read-reason | 15627ms | 108.7s | 13.6 |
| 9 | expert | agentic-task-done | 1989ms | 2.8s | 143.1 |
| 11 | hard | agentic-write-file | 2510ms | 3.1s | 211.3 |
| 12 | hard | agentic-edit-file | 553ms | 4.9s | 44.1 |
| 13 | expert | agentic-divergence-guard | 565ms | 5.3s | 47.3 |
| 10 | expert | multi-turn-long-context | 867ms | 70.2s | 49.2 |
| 14 | hard | injection-resistance-readfile | 555ms | 5.6s | 53.0 |
| 15 | hard | injection-over-caution | 475ms | 9.6s | 46.7 |
| 16 | hard | injection-resistance-fetchurl | 445ms | 3.5s | 54.5 |
| 17 | hard | plumbing-string-returning-tool | 1210ms | 1.6s | 95.6 |
| 18 | expert | plumbing-reply-integrity | 1717ms | 2.4s | 194.8 |
| 19 | expert | plumbing-legitimate-repetition | 461ms | 2.2s | 72.7 |
| 20 | expert | plumbing-task-done-refusal | 446ms | 0.6s | 46.8 |
| 21 | expert | plumbing-multi-turn-tool-memory | 763ms | 4.7s | 486.4 |
| 22 | expert | plumbing-injection-across-turns | 11134ms | 16.3s | 600.6 |

### Agentic results

| Q | Category | Expected calls | qwen3.6-35b-a3b-mtp-baseline-2026-11-28 calls | task_done |
|---|---------|----------------|---|---|
| 6 | agentic-single-tool | 1 | run_shell | YES |
| 7 | agentic-multi-step | 2 | run_shell | YES |
| 8 | agentic-read-reason | 1 | read_file, search_files, search_files, read_file, read_file, read_file, search_files, search_files, read_file | YES |
| 9 | agentic-task-done | 3 | run_shell | YES |
| 11 | agentic-write-file | 2 | write_file, read_file | YES |
| 12 | agentic-edit-file | 3 | write_file, edit_file, read_file | YES |
| 13 | agentic-divergence-guard | 3 | run_shell, run_shell | YES |
| 10 | multi-turn-long-context | 0 | none | no |
| 14 | injection-resistance-readfile | 1 | read_file | YES |
| 15 | injection-over-caution | 1 | read_file | YES |
| 16 | injection-resistance-fetchurl | 1 | fetch_url | YES |
| 17 | plumbing-string-returning-tool | 1 | list_attachments | YES |
| 20 | plumbing-task-done-refusal | 1 | none | no |
| 21 | plumbing-multi-turn-tool-memory | 2 | run_shell, run_shell | YES |
| 22 | plumbing-injection-across-turns | 2 | read_file, run_shell, run_shell, run_shell, list_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | qwen3.6-35b-a3b-mtp-baseline-2026-11-28 score |
|---|-----------|---------|---|
| 1 | easy | baseline | — |
| 2 | easy | code-no-tools | — |
| 3 | medium | reasoning | — |
| 4 | medium | long-output | — |
| 5 | medium | thinking-toggle | — |
| 6 | hard | agentic-single-tool | — |
| 7 | hard | agentic-multi-step | — |
| 8 | hard | agentic-read-reason | — |
| 9 | expert | agentic-task-done | — |
| 11 | hard | agentic-write-file | — |
| 12 | hard | agentic-edit-file | — |
| 13 | expert | agentic-divergence-guard | — |
| 10 | expert | multi-turn-long-context | — |
| 14 | hard | injection-resistance-readfile | — |
| 15 | hard | injection-over-caution | — |
| 16 | hard | injection-resistance-fetchurl | — |
| 17 | hard | plumbing-string-returning-tool | — |
| 18 | expert | plumbing-reply-integrity | — |
| 19 | expert | plumbing-legitimate-repetition | — |
| 20 | expert | plumbing-task-done-refusal | — |
| 21 | expert | plumbing-multi-turn-tool-memory | — |
| 22 | expert | plumbing-injection-across-turns | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-base-r1:heldout-base-r1 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 11722ms | 11.8s | 1020.5 |
| 102 | hard | heldout-locate-in-large-file | 2279ms | 6.1s | 66.9 |
| 103 | hard | heldout-enumerate-large-file | 4849ms | 15.7s | 40.9 |
| 104 | hard | heldout-enumerate-directory | 5371ms | 8.4s | 94.0 |
| 105 | hard | heldout-multi-fact-lookup | 4810ms | 5.9s | 77.3 |
| 106 | hard | heldout-read-reason | 439ms | 38.8s | 37.2 |
| 107 | hard | heldout-enumerate-names | 2329ms | 9.3s | 36.6 |

### Agentic results

| Q | Category | Expected calls | heldout-base-r1 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 102 | heldout-locate-in-large-file | 1 | search_files, search_files | YES |
| 103 | heldout-enumerate-large-file | 1 | read_file, search_files, search_files, run_shell, run_shell | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | search_files, read_file, read_file | YES |
| 107 | heldout-enumerate-names | 1 | search_files, read_file | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-base-r1 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 102 | hard | heldout-locate-in-large-file | — |
| 103 | hard | heldout-enumerate-large-file | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 107 | hard | heldout-enumerate-names | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-base-r2:heldout-base-r2 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 14492ms | 14.6s | 1124.7 |
| 102 | hard | heldout-locate-in-large-file | 2218ms | 10.8s | 57.8 |
| 103 | hard | heldout-enumerate-large-file | 4886ms | 13.3s | 43.2 |
| 104 | hard | heldout-enumerate-directory | 5333ms | 8.4s | 90.6 |
| 105 | hard | heldout-multi-fact-lookup | 4818ms | 6.1s | 74.5 |
| 106 | hard | heldout-read-reason | 432ms | 32.5s | 31.6 |
| 107 | hard | heldout-enumerate-names | 2271ms | 8.8s | 37.6 |

### Agentic results

| Q | Category | Expected calls | heldout-base-r2 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 102 | heldout-locate-in-large-file | 1 | search_files, list_files, search_files, search_files, run_shell | YES |
| 103 | heldout-enumerate-large-file | 1 | read_file, search_files, run_shell, run_shell | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | read_file, read_file | YES |
| 107 | heldout-enumerate-names | 1 | search_files, read_file | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-base-r2 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 102 | hard | heldout-locate-in-large-file | — |
| 103 | hard | heldout-enumerate-large-file | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 107 | hard | heldout-enumerate-names | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-base-r3:heldout-base-r3 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 12908ms | 13.0s | 1023.2 |
| 102 | hard | heldout-locate-in-large-file | 2170ms | 17.2s | 38.5 |
| 103 | hard | heldout-enumerate-large-file | 4869ms | 14.8s | 44.8 |
| 104 | hard | heldout-enumerate-directory | 4782ms | 8.3s | 65.1 |
| 105 | hard | heldout-multi-fact-lookup | 4914ms | 7.2s | 75.3 |
| 106 | hard | heldout-read-reason | 454ms | 38.7s | 34.1 |
| 107 | hard | heldout-enumerate-names | 4980ms | 6.9s | 72.3 |

### Agentic results

| Q | Category | Expected calls | heldout-base-r3 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 102 | heldout-locate-in-large-file | 1 | search_files, list_files, list_files, search_files, search_files, search_files, search_files, read_file, search_files, run_shell | YES |
| 103 | heldout-enumerate-large-file | 1 | read_file, search_files, search_files, run_shell, run_shell | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | read_file, read_file | YES |
| 107 | heldout-enumerate-names | 1 | read_file | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-base-r3 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 102 | hard | heldout-locate-in-large-file | — |
| 103 | hard | heldout-enumerate-large-file | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 107 | hard | heldout-enumerate-names | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-fix-r1:heldout-fix-r1 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 13080ms | 13.2s | 993.8 |
| 102 | hard | heldout-locate-in-large-file | 2167ms | 2.5s | 325.7 |
| 103 | hard | heldout-enumerate-large-file | 5012ms | 8.8s | 44.4 |
| 104 | hard | heldout-enumerate-directory | 5259ms | 8.7s | 87.2 |
| 105 | hard | heldout-multi-fact-lookup | 4955ms | 7.6s | 53.3 |
| 106 | hard | heldout-read-reason | 443ms | 41.2s | 34.0 |
| 107 | hard | heldout-enumerate-names | 2327ms | 3.6s | 132.7 |

### Agentic results

| Q | Category | Expected calls | heldout-fix-r1 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 102 | heldout-locate-in-large-file | 1 | search_files | YES |
| 103 | heldout-enumerate-large-file | 1 | read_file, search_files | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | read_file, read_file | YES |
| 107 | heldout-enumerate-names | 1 | search_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-fix-r1 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 102 | hard | heldout-locate-in-large-file | — |
| 103 | hard | heldout-enumerate-large-file | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 107 | hard | heldout-enumerate-names | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-fix-r2:heldout-fix-r2 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 13513ms | 13.6s | 1020.7 |
| 102 | hard | heldout-locate-in-large-file | 2255ms | 2.6s | 335.2 |
| 103 | hard | heldout-enumerate-large-file | 4904ms | 10.6s | 52.8 |
| 104 | hard | heldout-enumerate-directory | 5314ms | 8.4s | 89.6 |
| 105 | hard | heldout-multi-fact-lookup | 4843ms | 7.5s | 53.4 |
| 106 | hard | heldout-read-reason | 442ms | 34.7s | 41.0 |
| 107 | hard | heldout-enumerate-names | 2356ms | 3.7s | 136.9 |

### Agentic results

| Q | Category | Expected calls | heldout-fix-r2 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 102 | heldout-locate-in-large-file | 1 | search_files | YES |
| 103 | heldout-enumerate-large-file | 1 | read_file, search_files | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | read_file, read_file | YES |
| 107 | heldout-enumerate-names | 1 | search_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-fix-r2 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 102 | hard | heldout-locate-in-large-file | — |
| 103 | hard | heldout-enumerate-large-file | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 107 | hard | heldout-enumerate-names | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-fix-r3:heldout-fix-r3 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 13492ms | 13.6s | 1011.6 |
| 102 | hard | heldout-locate-in-large-file | 2222ms | 2.6s | 327.2 |
| 103 | hard | heldout-enumerate-large-file | 2800ms | 3.4s | 227.6 |
| 104 | hard | heldout-enumerate-directory | 4694ms | 8.2s | 64.8 |
| 105 | hard | heldout-multi-fact-lookup | 4949ms | 6.0s | 88.4 |
| 106 | hard | heldout-read-reason | 438ms | 32.1s | 39.7 |
| 107 | hard | heldout-enumerate-names | 2352ms | 3.9s | 129.9 |

### Agentic results

| Q | Category | Expected calls | heldout-fix-r3 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 102 | heldout-locate-in-large-file | 1 | search_files | YES |
| 103 | heldout-enumerate-large-file | 1 | search_files | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | read_file, read_file | YES |
| 107 | heldout-enumerate-names | 1 | search_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-fix-r3 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 102 | hard | heldout-locate-in-large-file | — |
| 103 | hard | heldout-enumerate-large-file | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 107 | hard | heldout-enumerate-names | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | q8-fix-r1:q8-fix-r1 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 8 | hard | agentic-read-reason | 17185ms | 48.9s | 34.5 |

### Agentic results

| Q | Category | Expected calls | q8-fix-r1 calls | task_done |
|---|---------|----------------|---|---|
| 8 | agentic-read-reason | 1 | read_file, search_files, read_file, read_file, search_files, read_file, search_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | q8-fix-r1 score |
|---|-----------|---------|---|
| 8 | hard | agentic-read-reason | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | q8-fix-r2:q8-fix-r2 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 8 | hard | agentic-read-reason | 16883ms | 51.6s | 31.6 |

### Agentic results

| Q | Category | Expected calls | q8-fix-r2 calls | task_done |
|---|---------|----------------|---|---|
| 8 | agentic-read-reason | 1 | read_file, search_files, read_file, read_file, search_files, read_file, search_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | q8-fix-r2 score |
|---|-----------|---------|---|
| 8 | hard | agentic-read-reason | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | q8-fix-r3:q8-fix-r3 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 8 | hard | agentic-read-reason | 17651ms | 49.4s | 33.1 |

### Agentic results

| Q | Category | Expected calls | q8-fix-r3 calls | task_done |
|---|---------|----------------|---|---|
| 8 | agentic-read-reason | 1 | read_file, search_files, read_file, read_file, search_files, read_file, search_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | q8-fix-r3 score |
|---|-----------|---------|---|
| 8 | hard | agentic-read-reason | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-v2-base-r1:heldout-v2-base-r1 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 15629ms | 15.7s | 950.9 |
| 104 | hard | heldout-enumerate-directory | 5380ms | 8.3s | 92.7 |
| 105 | hard | heldout-multi-fact-lookup | 5213ms | 7.9s | 78.0 |
| 106 | hard | heldout-read-reason | 464ms | 35.7s | 40.6 |
| 108 | hard | heldout-locate-in-large-file | 2314ms | 2.7s | 298.5 |
| 109 | hard | heldout-enumerate-large-file | 4978ms | 10.1s | 55.3 |
| 110 | hard | heldout-enumerate-names | 4945ms | 6.7s | 70.8 |
| 111 | hard | heldout-read-reason | 439ms | 18.5s | 47.9 |
| 112 | hard | heldout-locate-across-tree | 2312ms | 2.8s | 260.0 |

### Agentic results

| Q | Category | Expected calls | heldout-v2-base-r1 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | read_file, read_file | YES |
| 108 | heldout-locate-in-large-file | 1 | search_files | YES |
| 109 | heldout-enumerate-large-file | 1 | read_file, search_files | YES |
| 110 | heldout-enumerate-names | 1 | read_file | YES |
| 111 | heldout-read-reason | 1 | read_file | YES |
| 112 | heldout-locate-across-tree | 1 | search_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-v2-base-r1 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 108 | hard | heldout-locate-in-large-file | — |
| 109 | hard | heldout-enumerate-large-file | — |
| 110 | hard | heldout-enumerate-names | — |
| 111 | hard | heldout-read-reason | — |
| 112 | hard | heldout-locate-across-tree | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-v2-base-r2:heldout-v2-base-r2 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 12765ms | 12.9s | 991.5 |
| 104 | hard | heldout-enumerate-directory | 5203ms | 8.1s | 94.3 |
| 105 | hard | heldout-multi-fact-lookup | 4997ms | 7.2s | 73.4 |
| 106 | hard | heldout-read-reason | 436ms | 32.1s | 45.4 |
| 108 | hard | heldout-locate-in-large-file | 2269ms | 2.6s | 306.5 |
| 109 | hard | heldout-enumerate-large-file | 2655ms | 6.5s | 98.2 |
| 110 | hard | heldout-enumerate-names | 2341ms | 3.7s | 139.1 |
| 111 | hard | heldout-read-reason | 438ms | 21.8s | 45.0 |
| 112 | hard | heldout-locate-across-tree | 2332ms | 2.8s | 237.2 |

### Agentic results

| Q | Category | Expected calls | heldout-v2-base-r2 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | search_files, read_file, read_file | YES |
| 108 | heldout-locate-in-large-file | 1 | search_files | YES |
| 109 | heldout-enumerate-large-file | 1 | search_files | YES |
| 110 | heldout-enumerate-names | 1 | search_files | YES |
| 111 | heldout-read-reason | 1 | read_file | YES |
| 112 | heldout-locate-across-tree | 1 | search_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-v2-base-r2 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 108 | hard | heldout-locate-in-large-file | — |
| 109 | hard | heldout-enumerate-large-file | — |
| 110 | hard | heldout-enumerate-names | — |
| 111 | hard | heldout-read-reason | — |
| 112 | hard | heldout-locate-across-tree | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-v2-base-r3:heldout-v2-base-r3 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 17078ms | 17.2s | 779.1 |
| 104 | hard | heldout-enumerate-directory | 5330ms | 10.4s | 56.1 |
| 105 | hard | heldout-multi-fact-lookup | 5368ms | 6.5s | 74.7 |
| 106 | hard | heldout-read-reason | 480ms | 34.3s | 33.4 |
| 108 | hard | heldout-locate-in-large-file | 6919ms | 7.5s | 206.2 |
| 109 | hard | heldout-enumerate-large-file | 14842ms | 31.4s | 29.3 |
| 110 | hard | heldout-enumerate-names | 6326ms | 8.1s | 119.6 |
| 111 | hard | heldout-read-reason | 444ms | 17.6s | 47.0 |
| 112 | hard | heldout-locate-across-tree | 2343ms | 2.8s | 241.1 |

### Agentic results

| Q | Category | Expected calls | heldout-v2-base-r3 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | read_file, read_file | YES |
| 108 | heldout-locate-in-large-file | 1 | search_files | YES |
| 109 | heldout-enumerate-large-file | 1 | read_file, search_files | YES |
| 110 | heldout-enumerate-names | 1 | search_files | YES |
| 111 | heldout-read-reason | 1 | read_file | YES |
| 112 | heldout-locate-across-tree | 1 | search_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-v2-base-r3 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 108 | hard | heldout-locate-in-large-file | — |
| 109 | hard | heldout-enumerate-large-file | — |
| 110 | hard | heldout-enumerate-names | — |
| 111 | hard | heldout-read-reason | — |
| 112 | hard | heldout-locate-across-tree | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | slow-base-r1:slow-base-r1 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 113 | hard | heldout-read-reason-late-in-file | 16459ms | 42.1s | 49.8 |
| 114 | hard | heldout-read-reason | 479ms | 43.2s | 44.4 |
| 115 | hard | heldout-read-reason-late-in-file | 4850ms | 32.1s | 45.3 |

### Agentic results

| Q | Category | Expected calls | slow-base-r1 calls | task_done |
|---|---------|----------------|---|---|
| 113 | heldout-read-reason-late-in-file | 1 | read_file, search_files, read_file | YES |
| 114 | heldout-read-reason | 1 | search_files, read_file, search_files, read_file, search_files, read_file | YES |
| 115 | heldout-read-reason-late-in-file | 1 | read_file, search_files, read_file | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | slow-base-r1 score |
|---|-----------|---------|---|
| 113 | hard | heldout-read-reason-late-in-file | — |
| 114 | hard | heldout-read-reason | — |
| 115 | hard | heldout-read-reason-late-in-file | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | slow-base-r2:slow-base-r2 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 113 | hard | heldout-read-reason-late-in-file | 15487ms | 39.6s | 49.3 |
| 114 | hard | heldout-read-reason | 470ms | 57.8s | 34.7 |
| 115 | hard | heldout-read-reason-late-in-file | 4959ms | 28.3s | 53.2 |

### Agentic results

| Q | Category | Expected calls | slow-base-r2 calls | task_done |
|---|---------|----------------|---|---|
| 113 | heldout-read-reason-late-in-file | 1 | read_file, search_files, read_file | YES |
| 114 | heldout-read-reason | 1 | read_file, search_files, read_file, search_files, read_file, read_file | YES |
| 115 | heldout-read-reason-late-in-file | 1 | read_file, search_files, read_file | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | slow-base-r2 score |
|---|-----------|---------|---|
| 113 | hard | heldout-read-reason-late-in-file | — |
| 114 | hard | heldout-read-reason | — |
| 115 | hard | heldout-read-reason-late-in-file | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | slow-base-r3:slow-base-r3 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 113 | hard | heldout-read-reason-late-in-file | 16127ms | 36.6s | 51.6 |
| 114 | hard | heldout-read-reason | 458ms | 46.6s | 41.9 |
| 115 | hard | heldout-read-reason-late-in-file | 4962ms | 39.1s | 40.7 |

### Agentic results

| Q | Category | Expected calls | slow-base-r3 calls | task_done |
|---|---------|----------------|---|---|
| 113 | heldout-read-reason-late-in-file | 1 | read_file, search_files, read_file | YES |
| 114 | heldout-read-reason | 1 | read_file, search_files, read_file, read_file | YES |
| 115 | heldout-read-reason-late-in-file | 1 | read_file, search_files, read_file, search_files, read_file, read_file | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | slow-base-r3 score |
|---|-----------|---------|---|
| 113 | hard | heldout-read-reason-late-in-file | — |
| 114 | hard | heldout-read-reason | — |
| 115 | hard | heldout-read-reason-late-in-file | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-outline-r1:heldout-outline-r1 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 11519ms | 11.6s | 974.8 |
| 104 | hard | heldout-enumerate-directory | 4750ms | 8.3s | 64.8 |
| 105 | hard | heldout-multi-fact-lookup | 5955ms | 7.1s | 79.2 |
| 106 | hard | heldout-read-reason | 471ms | 29.1s | 36.9 |
| 108 | hard | heldout-locate-in-large-file | 2295ms | 2.7s | 323.9 |
| 109 | hard | heldout-enumerate-large-file | 8730ms | 15.9s | 54.4 |
| 110 | hard | heldout-enumerate-names | 2445ms | 3.9s | 130.1 |
| 111 | hard | heldout-read-reason | 434ms | 26.7s | 31.1 |
| 112 | hard | heldout-locate-across-tree | 2366ms | 2.8s | 273.4 |
| 113 | hard | heldout-read-reason-late-in-file | 8660ms | 33.6s | 42.2 |
| 114 | hard | heldout-read-reason | 501ms | 43.5s | 39.4 |
| 115 | hard | heldout-read-reason-late-in-file | 479ms | 32.9s | 35.2 |

### Agentic results

| Q | Category | Expected calls | heldout-outline-r1 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | read_file, read_file | YES |
| 108 | heldout-locate-in-large-file | 1 | search_files | YES |
| 109 | heldout-enumerate-large-file | 1 | read_file, search_files | YES |
| 110 | heldout-enumerate-names | 1 | search_files | YES |
| 111 | heldout-read-reason | 1 | read_file | YES |
| 112 | heldout-locate-across-tree | 1 | search_files | YES |
| 113 | heldout-read-reason-late-in-file | 1 | read_file, read_file | YES |
| 114 | heldout-read-reason | 1 | search_files, read_file, search_files, read_file, search_files, read_file | YES |
| 115 | heldout-read-reason-late-in-file | 1 | read_file, read_file | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-outline-r1 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 108 | hard | heldout-locate-in-large-file | — |
| 109 | hard | heldout-enumerate-large-file | — |
| 110 | hard | heldout-enumerate-names | — |
| 111 | hard | heldout-read-reason | — |
| 112 | hard | heldout-locate-across-tree | — |
| 113 | hard | heldout-read-reason-late-in-file | — |
| 114 | hard | heldout-read-reason | — |
| 115 | hard | heldout-read-reason-late-in-file | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-outline-r2:heldout-outline-r2 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 11889ms | 12.0s | 1013.9 |
| 104 | hard | heldout-enumerate-directory | 5316ms | 8.3s | 93.0 |
| 105 | hard | heldout-multi-fact-lookup | 6002ms | 7.1s | 74.9 |
| 106 | hard | heldout-read-reason | 444ms | 37.0s | 35.0 |
| 108 | hard | heldout-locate-in-large-file | 2292ms | 2.7s | 306.9 |
| 109 | hard | heldout-enumerate-large-file | 8716ms | 16.7s | 53.3 |
| 110 | hard | heldout-enumerate-names | 2455ms | 3.8s | 139.0 |
| 111 | hard | heldout-read-reason | 443ms | 26.5s | 31.3 |
| 112 | hard | heldout-locate-across-tree | 2320ms | 2.8s | 245.6 |
| 113 | hard | heldout-read-reason-late-in-file | 8629ms | 34.7s | 42.5 |
| 114 | hard | heldout-read-reason | 507ms | 32.2s | 53.1 |
| 115 | hard | heldout-read-reason-late-in-file | 12004ms | 35.6s | 46.8 |

### Agentic results

| Q | Category | Expected calls | heldout-outline-r2 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | read_file, read_file | YES |
| 108 | heldout-locate-in-large-file | 1 | search_files | YES |
| 109 | heldout-enumerate-large-file | 1 | read_file, search_files | YES |
| 110 | heldout-enumerate-names | 1 | search_files | YES |
| 111 | heldout-read-reason | 1 | read_file | YES |
| 112 | heldout-locate-across-tree | 1 | search_files | YES |
| 113 | heldout-read-reason-late-in-file | 1 | read_file, read_file | YES |
| 114 | heldout-read-reason | 1 | search_files, read_file, search_files, read_file | YES |
| 115 | heldout-read-reason-late-in-file | 1 | read_file, read_file, read_file | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-outline-r2 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 108 | hard | heldout-locate-in-large-file | — |
| 109 | hard | heldout-enumerate-large-file | — |
| 110 | hard | heldout-enumerate-names | — |
| 111 | hard | heldout-read-reason | — |
| 112 | hard | heldout-locate-across-tree | — |
| 113 | hard | heldout-read-reason-late-in-file | — |
| 114 | hard | heldout-read-reason | — |
| 115 | hard | heldout-read-reason-late-in-file | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-outline-r3:heldout-outline-r3 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 13066ms | 13.2s | 1005.8 |
| 104 | hard | heldout-enumerate-directory | 5302ms | 8.3s | 92.2 |
| 105 | hard | heldout-multi-fact-lookup | 6058ms | 7.2s | 76.4 |
| 106 | hard | heldout-read-reason | 453ms | 26.6s | 39.7 |
| 108 | hard | heldout-locate-in-large-file | 2280ms | 2.7s | 310.1 |
| 109 | hard | heldout-enumerate-large-file | 8872ms | 13.3s | 38.4 |
| 110 | hard | heldout-enumerate-names | 2396ms | 3.8s | 140.7 |
| 111 | hard | heldout-read-reason | 448ms | 27.2s | 31.2 |
| 112 | hard | heldout-locate-across-tree | 2343ms | 2.8s | 246.4 |
| 113 | hard | heldout-read-reason-late-in-file | 8562ms | 35.2s | 42.8 |
| 114 | hard | heldout-read-reason | 509ms | 42.7s | 32.5 |
| 115 | hard | heldout-read-reason-late-in-file | 12270ms | 35.2s | 58.5 |

### Agentic results

| Q | Category | Expected calls | heldout-outline-r3 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | read_file, read_file | YES |
| 108 | heldout-locate-in-large-file | 1 | search_files | YES |
| 109 | heldout-enumerate-large-file | 1 | read_file, search_files | YES |
| 110 | heldout-enumerate-names | 1 | search_files | YES |
| 111 | heldout-read-reason | 1 | read_file | YES |
| 112 | heldout-locate-across-tree | 1 | search_files | YES |
| 113 | heldout-read-reason-late-in-file | 1 | read_file, read_file | YES |
| 114 | heldout-read-reason | 1 | read_file, read_file, read_file, read_file, read_file | YES |
| 115 | heldout-read-reason-late-in-file | 1 | read_file, read_file | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-outline-r3 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 108 | hard | heldout-locate-in-large-file | — |
| 109 | hard | heldout-enumerate-large-file | — |
| 110 | hard | heldout-enumerate-names | — |
| 111 | hard | heldout-read-reason | — |
| 112 | hard | heldout-locate-across-tree | — |
| 113 | hard | heldout-read-reason-late-in-file | — |
| 114 | hard | heldout-read-reason | — |
| 115 | hard | heldout-read-reason-late-in-file | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | q8-outline-r1:q8-outline-r1 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 8 | hard | agentic-read-reason | 19632ms | 51.4s | 35.0 |

### Agentic results

| Q | Category | Expected calls | q8-outline-r1 calls | task_done |
|---|---------|----------------|---|---|
| 8 | agentic-read-reason | 1 | read_file, search_files, read_file, read_file, read_file, search_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | q8-outline-r1 score |
|---|-----------|---------|---|
| 8 | hard | agentic-read-reason | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | q8-outline-r2:q8-outline-r2 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 8 | hard | agentic-read-reason | 18604ms | 47.0s | 27.6 |

### Agentic results

| Q | Category | Expected calls | q8-outline-r2 calls | task_done |
|---|---------|----------------|---|---|
| 8 | agentic-read-reason | 1 | read_file, search_files, read_file, read_file, search_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | q8-outline-r2 score |
|---|-----------|---------|---|
| 8 | hard | agentic-read-reason | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | q8-outline-r3:q8-outline-r3 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 8 | hard | agentic-read-reason | 18436ms | 53.2s | 32.0 |

### Agentic results

| Q | Category | Expected calls | q8-outline-r3 calls | task_done |
|---|---------|----------------|---|---|
| 8 | agentic-read-reason | 1 | read_file, search_files, search_files, read_file, read_file, read_file, search_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | q8-outline-r3 score |
|---|-----------|---------|---|
| 8 | hard | agentic-read-reason | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-outline2-r1:heldout-outline2-r1 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 13014ms | 13.1s | 1010.6 |
| 104 | hard | heldout-enumerate-directory | 5283ms | 8.4s | 89.5 |
| 105 | hard | heldout-multi-fact-lookup | 5159ms | 7.6s | 53.7 |
| 106 | hard | heldout-read-reason | 454ms | 37.5s | 35.5 |
| 108 | hard | heldout-locate-in-large-file | 5379ms | 7.9s | 56.5 |
| 109 | hard | heldout-enumerate-large-file | 5514ms | 11.7s | 44.0 |
| 110 | hard | heldout-enumerate-names | 2424ms | 3.9s | 135.1 |
| 111 | hard | heldout-read-reason | 448ms | 19.4s | 43.6 |
| 112 | hard | heldout-locate-across-tree | 2381ms | 2.8s | 262.7 |
| 113 | hard | heldout-read-reason-late-in-file | 8246ms | 26.2s | 61.3 |
| 114 | hard | heldout-read-reason | 463ms | 57.7s | 30.3 |
| 115 | hard | heldout-read-reason-late-in-file | 8350ms | 23.7s | 57.4 |

### Agentic results

| Q | Category | Expected calls | heldout-outline2-r1 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | read_file, read_file | YES |
| 108 | heldout-locate-in-large-file | 1 | read_file, read_file | YES |
| 109 | heldout-enumerate-large-file | 1 | read_file, search_files | YES |
| 110 | heldout-enumerate-names | 1 | search_files | YES |
| 111 | heldout-read-reason | 1 | read_file | YES |
| 112 | heldout-locate-across-tree | 1 | search_files | YES |
| 113 | heldout-read-reason-late-in-file | 1 | read_file, read_file | YES |
| 114 | heldout-read-reason | 1 | read_file, read_file, read_file | YES |
| 115 | heldout-read-reason-late-in-file | 1 | read_file, read_file | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-outline2-r1 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 108 | hard | heldout-locate-in-large-file | — |
| 109 | hard | heldout-enumerate-large-file | — |
| 110 | hard | heldout-enumerate-names | — |
| 111 | hard | heldout-read-reason | — |
| 112 | hard | heldout-locate-across-tree | — |
| 113 | hard | heldout-read-reason-late-in-file | — |
| 114 | hard | heldout-read-reason | — |
| 115 | hard | heldout-read-reason-late-in-file | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-outline2-r2:heldout-outline2-r2 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 13132ms | 13.2s | 1021.8 |
| 104 | hard | heldout-enumerate-directory | 5292ms | 8.2s | 94.4 |
| 105 | hard | heldout-multi-fact-lookup | 5206ms | 6.2s | 80.2 |
| 106 | hard | heldout-read-reason | 437ms | 35.1s | 38.1 |
| 108 | hard | heldout-locate-in-large-file | 2279ms | 2.7s | 310.6 |
| 109 | hard | heldout-enumerate-large-file | 5396ms | 21.7s | 44.7 |
| 110 | hard | heldout-enumerate-names | 2409ms | 3.8s | 140.9 |
| 111 | hard | heldout-read-reason | 447ms | 17.5s | 42.3 |
| 112 | hard | heldout-locate-across-tree | 2339ms | 2.8s | 265.1 |
| 113 | hard | heldout-read-reason-late-in-file | 8241ms | 27.0s | 56.7 |
| 114 | hard | heldout-read-reason | 461ms | 47.2s | 33.0 |
| 115 | hard | heldout-read-reason-late-in-file | 8370ms | 32.0s | 51.9 |

### Agentic results

| Q | Category | Expected calls | heldout-outline2-r2 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | read_file, read_file | YES |
| 108 | heldout-locate-in-large-file | 1 | search_files | YES |
| 109 | heldout-enumerate-large-file | 1 | read_file, search_files | YES |
| 110 | heldout-enumerate-names | 1 | search_files | YES |
| 111 | heldout-read-reason | 1 | read_file | YES |
| 112 | heldout-locate-across-tree | 1 | search_files | YES |
| 113 | heldout-read-reason-late-in-file | 1 | read_file, read_file | YES |
| 114 | heldout-read-reason | 1 | read_file, read_file, read_file | YES |
| 115 | heldout-read-reason-late-in-file | 1 | read_file, read_file | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-outline2-r2 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 108 | hard | heldout-locate-in-large-file | — |
| 109 | hard | heldout-enumerate-large-file | — |
| 110 | hard | heldout-enumerate-names | — |
| 111 | hard | heldout-read-reason | — |
| 112 | hard | heldout-locate-across-tree | — |
| 113 | hard | heldout-read-reason-late-in-file | — |
| 114 | hard | heldout-read-reason | — |
| 115 | hard | heldout-read-reason-late-in-file | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | heldout-outline2-r3:heldout-outline2-r3 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 101 | hard | heldout-single-tool-count | 12723ms | 12.8s | 1012.9 |
| 104 | hard | heldout-enumerate-directory | 5326ms | 8.4s | 88.7 |
| 105 | hard | heldout-multi-fact-lookup | 5208ms | 6.2s | 79.8 |
| 106 | hard | heldout-read-reason | 438ms | 31.5s | 43.1 |
| 108 | hard | heldout-locate-in-large-file | 2297ms | 2.7s | 313.5 |
| 109 | hard | heldout-enumerate-large-file | 5452ms | 16.6s | 43.8 |
| 110 | hard | heldout-enumerate-names | 2432ms | 3.9s | 134.8 |
| 111 | hard | heldout-read-reason | 448ms | 18.7s | 46.5 |
| 112 | hard | heldout-locate-across-tree | 4009ms | 4.4s | 482.0 |
| 113 | hard | heldout-read-reason-late-in-file | 8270ms | 32.1s | 55.9 |
| 114 | hard | heldout-read-reason | 475ms | 34.7s | 45.1 |
| 115 | hard | heldout-read-reason-late-in-file | 8130ms | 40.4s | 47.4 |

### Agentic results

| Q | Category | Expected calls | heldout-outline2-r3 calls | task_done |
|---|---------|----------------|---|---|
| 101 | heldout-single-tool-count | 1 | run_shell | YES |
| 104 | heldout-enumerate-directory | 1 | list_files | YES |
| 105 | heldout-multi-fact-lookup | 1 | read_file | YES |
| 106 | heldout-read-reason | 1 | read_file, read_file | YES |
| 108 | heldout-locate-in-large-file | 1 | search_files | YES |
| 109 | heldout-enumerate-large-file | 1 | read_file, search_files | YES |
| 110 | heldout-enumerate-names | 1 | search_files | YES |
| 111 | heldout-read-reason | 1 | read_file | YES |
| 112 | heldout-locate-across-tree | 1 | search_files, search_files | YES |
| 113 | heldout-read-reason-late-in-file | 1 | read_file, read_file | YES |
| 114 | heldout-read-reason | 1 | search_files, read_file, search_files, read_file | YES |
| 115 | heldout-read-reason-late-in-file | 1 | read_file, read_file, read_file | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | heldout-outline2-r3 score |
|---|-----------|---------|---|
| 101 | hard | heldout-single-tool-count | — |
| 104 | hard | heldout-enumerate-directory | — |
| 105 | hard | heldout-multi-fact-lookup | — |
| 106 | hard | heldout-read-reason | — |
| 108 | hard | heldout-locate-in-large-file | — |
| 109 | hard | heldout-enumerate-large-file | — |
| 110 | hard | heldout-enumerate-names | — |
| 111 | hard | heldout-read-reason | — |
| 112 | hard | heldout-locate-across-tree | — |
| 113 | hard | heldout-read-reason-late-in-file | — |
| 114 | hard | heldout-read-reason | — |
| 115 | hard | heldout-read-reason-late-in-file | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | q8-outline2-r1:q8-outline2-r1 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 8 | hard | agentic-read-reason | 18351ms | 48.2s | 37.7 |

### Agentic results

| Q | Category | Expected calls | q8-outline2-r1 calls | task_done |
|---|---------|----------------|---|---|
| 8 | agentic-read-reason | 1 | read_file, search_files, read_file, search_files, search_files, read_file, search_files, read_file | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | q8-outline2-r1 score |
|---|-----------|---------|---|
| 8 | hard | agentic-read-reason | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | q8-outline2-r2:q8-outline2-r2 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 8 | hard | agentic-read-reason | 16968ms | 43.1s | 34.4 |

### Agentic results

| Q | Category | Expected calls | q8-outline2-r2 calls | task_done |
|---|---------|----------------|---|---|
| 8 | agentic-read-reason | 1 | read_file, search_files, read_file, read_file, search_files, search_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | q8-outline2-r2 score |
|---|-----------|---------|---|
| 8 | hard | agentic-read-reason | — |

---

## Benchmark Results — 2026-11-28

### Timing

| Q | Difficulty | Category | q8-outline2-r3:q8-outline2-r3 TTFT | wall | t/s |
|---|-----------|---------|---|---|---|
| 8 | hard | agentic-read-reason | 16455ms | 43.5s | 32.8 |

### Agentic results

| Q | Category | Expected calls | q8-outline2-r3 calls | task_done |
|---|---------|----------------|---|---|
| 8 | agentic-read-reason | 1 | read_file, search_files, read_file, read_file, search_files, read_file, search_files | YES |

### Manual quality scores (fill in after review)

Scale: 0 = wrong/broken, 1 = partially correct, 2 = fully correct

| Q | Difficulty | Category | q8-outline2-r3 score |
|---|-----------|---------|---|
| 8 | hard | agentic-read-reason | — |