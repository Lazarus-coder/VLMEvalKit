# HRBench4K subset replay

This tests the reporting helper in [VLMEvalKit PR 2015](https://github.com/open-compass/VLMEvalKit/pull/2015) on the [ARMS GPT-5-mini outcomes](https://github.com/WangCan1178/arms/blob/ee5fc61f927289624e7b889a03ace0e413340cc7/dataset/result/hrbench/gpt-5-mini.jsonl). The model run belongs to [ARMS — Routing by Model Capabilities for Evolving Vision-Language Model Pools](https://github.com/WangCan1178/arms/tree/ee5fc61f927289624e7b889a03ace0e413340cc7). The official IDs, answer letters, categories and cycles come from [DreamMr/HR-Bench](https://huggingface.co/datasets/DreamMr/HR-Bench/tree/83b9013d6293b85dc507e87199ca52517536939c).

Save `replay_hrbench.py` outside the checkout. With Python, numpy, pandas, pyarrow and curl available, run the following from a VLMEvalKit checkout. The first command reads 239,779 bytes of public inputs and caches the four digest-checked files. Repeat the second command offline at [base](https://github.com/open-compass/VLMEvalKit/commit/fb1923f48a6246a423303ca155158314197fa8eb) and [head](https://github.com/open-compass/VLMEvalKit/commit/61506dbebbfecde47ac620bbdb6a8302bb5ca6c5).

```sh
python ../replay_hrbench.py ../hrbench-cache --fetch
python ../replay_hrbench.py ../hrbench-cache
```

The replay checks all 800 unique IDs, matches each archived answer key and category to the official metadata, and verifies the archived hits against the parsed answer letters. Each of the eight cycle/category cells has 100 rows. The reference computes the mean of observed cycle means independently for each category. This tests reporting only. No images, prompts, model inference or new answer extraction are required.

| Check | Base | Head |
| --- | ---: | ---: |
| Overall on all 800 records | 65.375% | 65.375% |
| Cross category on official IDs 0–9 | 50% | 100% |
| Prefixes disagreeing with the reference | 3/800 | 0/800 |
| Subsets with a category average mismatch after dropping one cell | 8/8 | 0/8 |

All ten answers on IDs 0–9 are correct. The two cross-category questions occur in cycles 0 and 1. The other two cycles have no cross-category examples in that subset. Only prefixes of length 9, 10 and 11 trigger the issue in this archive. Dropping one cycle/category cell is a separate controlled omission of 100 rows. Neither subset experiment changes the recorded complete-run score.
