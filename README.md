# QSR-Bench · Quantum Semantic Retrieval Benchmark

**Can a quantum fidelity kernel improve the ranking of the same 20 documents?** On 180 matched queries from 15 English BEIR tasks, the 8-qubit ZZ kernel on IBM Fez scored **0.23983** nDCG@10. The 768-dimensional cosine baseline scored **0.52038**. The paired difference was **−0.28055** (95% bootstrap interval **[−0.32621, −0.23517]**).

[中文研究报告](reports/REPORT.zh-CN.md) · [PDF](reports/QSR-Bench-Fez-zh-CN.pdf) · [HTML](reports/QSR-Bench-Fez-zh-CN.html) · [Hardware results](results/hardware/summary.csv) · [Offline results](results/offline/summary.csv) · [MITNC 1.0](LICENSE)

## 主要发现

固定候选后，真机重排在 15 条查询上优于原维余弦，46 条持平，119 条较差。下表各列使用各自样本的参考值。180 条真机查询包含在 720 条离线查询中，两个样本不能相加。

| nDCG@10 | 180 条配对查询 · 冻结 CPU 输入 | 720 条离线查询 · GPU 输入 |
|---|---:|---:|
| 768 维余弦 | **0.52038** | **0.52594** |
| PCA-8 余弦 | 0.35056 | 0.32582 |
| PCA-8 RBF | 0.32539 | 0.31487 |
| 理想 ZZ 核 | 0.32838 | 0.32057 |
| 512 shots 无噪声模拟，固定种子 | 0.31912 | 0.31263 |
| 512 shots 无噪声模拟，2,000 次均值 | 0.32403 | 0.31819 |
| IBM Fez，512 shots | 0.23983 | 未执行全组真机测试 |

从原维余弦到 PCA-8 余弦，配对组的 nDCG@10 下降了 0.16982。理想 ZZ 相对 PCA-8 余弦的变化为 −0.02218，95% 区间跨过零。真机相对理想 ZZ 再下降 0.08854，95% 区间为 [−0.11791, −0.06149]。这些结果支持在当前设置中保留原维余弦。实验只检验了固定候选的重排质量，无法推断量子核在所有场景中的表现，也没有测量通用矩阵乘法的加速比。

## Reproduce the statistical analysis

Use Python 3.12 in a fresh virtual environment. The verification scripts run locally without account credentials, network access or QPU submissions after installation.

```sh
python -m pip install -r requirements.txt
python verify.py
```

The script verifies SHA-256 digests, recomputes four metric means, per-task nDCG, win/tie/loss counts and 10,000-draw paired intervals from the query tables. It checks circuit counts, rankings, kernel errors, order reversals and repeat alignment. Expect **9,803 / 34,200** within-query reversals against the ideal ordering on hardware, compared with **2,141 / 34,200** in the fixed noiseless draw.

An optional numerical check compares the vectorized [kernel implementation](quantum.py) with Qiskit statevectors on deterministic test angles at 4, 8 and 12 qubits.

```sh
python -m pip install -r requirements-kernel.txt
python check_kernel.py
```

## Study design

- **Sampling.** We sampled 48 queries per [BEIR](https://github.com/beir-cellar/beir) task by query-length quartile. The hardware subset used 12 per task, one per task per batch across 12 batches. CQADupStack covers 12 forums. MS MARCO uses dev, the other tasks use test. Five earlier SciFact pilot queries were excluded. Queries with no relevant candidate remain in the denominator.
- **Retrieval.** BM25 over each of 26 full corpora shortlisted 100 documents. [EmbeddingGemma-300M](https://huggingface.co/google/embeddinggemma-300m/tree/57c266a740f537b4dc058e1b0cda161fd15afa75) produced normalized 768-dimensional embeddings. Cosine selected 20 documents for reranking. The report also gives a separate full-corpus dense retrieval check on three small corpora.
- **Inputs.** The QPU ran the original frozen CPU inputs. GPU re-encoding reproduced the same 3,600 candidates in the same order for that subset. Its maximum absolute difference in ideal kernel scores was 7.42 × 10⁻⁶. Hardware contrasts use CPU reference scores throughout.
- **Feature map.** PCA used 512 independently sampled documents per corpus. Each projected coordinate was standardized against that reference set and mapped to π + 0.25 × clip(z, −3, 3). Two repetitions of a linear ZZ feature map encode each vector. The kernel is the probability of all zeros after query encoding followed by inverse document encoding. Ties preserve cosine order.
- **Measurement.** The primary experiment used 3,600 circuits on `ibm_fez` at 512 shots each. An independent 256-shot repeat measured the first 300 pairs again. It adds no queries. Lower-shot prefixes reuse measurements from the primary experiment.
- **Inference.** nDCG@10 uses linear gain and the full relevance judgments for ideal DCG. MRR@10 and Recall@5/20 use positive grades. We resampled whole batches for hardware, and queries within task and length strata for offline estimates, clustering CQADupStack by forum. The 12 batches and one device window limit generalization.

## Data guide

| Files | Contents |
|---|---|
| [hardware](results/hardware) and [offline](results/offline) | `per_query.csv` contains one row per query and method. `summary.csv` reports means and paired changes from cosine. `by_dataset.csv` reports nDCG@10 per task. |
| [pairs.csv](results/hardware/pairs.csv) | One candidate per row. `query_id` and 1-based `cosine_rank` identify a pair. `ideal` is the exact kernel, `simulated` is one fixed draw, and `qpu` equals `zeros / 512`. |
| [waves.csv](results/hardware/waves.csv) | Compilation and measurement diagnostics by batch. Wave 0 in the offline table means the query was outside the hardware subset. |
| [retest](results/retest) | A and B are all-zero counts from the first and last 256 shots. C is the independent repeat. Pairwise comparisons are grouped by query. |

Method names combine the projection (`pca` or truncated `mrl`), dimension and score. A numeric suffix gives the shot count. `pca8_mc512` averages retrieval metrics over 2,000 noiseless draws. `oracle20` orders candidates by relevance and is an upper bound. The BM25 row evaluates its own initial list.

This release supports reanalysis of derived results. Query identifiers are local aliases. It omits query and document text, original IDs, relevance labels, embeddings, model weights, provider receipts and submission tools. Rebuilding the retrieval pipeline or independently grading documents from qrels requires additional inputs outside this release.

## License

[MIT + NO CLAUDE License 1.0](LICENSE) · `LicenseRef-MITNC-1.0` · [Versioned license text](https://github.com/the-shop/mitnc/blob/main/versions/MITNC-1.0/LICENSE)

This is a source-available license with exclusions in Section 2. It is not OSI-approved. Third-party datasets, models and dependencies retain their own terms.

本仓库的原创内容按 MITNC 1.0 公开。第 2 节对 Anthropic 及其中定义的其他主体保留权利，使用和再分发前请阅读完整许可。
