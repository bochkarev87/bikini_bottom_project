# Session 1 study plan

## Primary question and scope

We test whether **Borda aggregation of three shuffled rerankings by the same frozen LLM** improves **mean nDCG@10 against future purchases** over **one shuffled reranking** for **the common FAR-Trans evaluation users**.

This is the Ranker track and a planned experiment. The completed work is the source inspection and descriptive audit in `evidence/data_audit.json`. No model results are available.

The shared output is a Top-10 asset list. Stocks, funds and bonds remain in scope until the instructor fixes eligibility. Official users, time cut, labels and exclusions are pending. The supplied overview and detailed guide differ on four versus six milestones; the plan follows the detailed six-session guide, with the calendar to be confirmed.

## Relation to prior work

The nearest experimental prior is Bito et al. (2026), which already compares one pass with three-pass aggregation. Hou et al. (2024) provide the earlier shuffled-bootstrapping method. The question here is whether this trade-off transfers to financial assets whose identities are hidden and whose available evidence is restricted to structured metadata and historical interactions.

Broad asset categories and missing sectors can make candidates almost indistinguishable. Aggregation might then amplify popularity or a tie-breaking prior instead of improving personalization. We will count identical feature profiles and document failures. We did not find a study reporting this exact FAR-Trans condition in the sources opened for Session 1; this is a limited search statement, not a global novelty claim.

| Study | Evidence and connection |
|---|---|
| Sanz-Cruzado et al., Fin-RecSys 2024 | FAR-Trans and classical transaction-, price- and hybrid-based comparisons; establishes the financial domain. |
| Hou et al., ECIR 2024 | LLM candidate ranking on MovieLens-1M and Amazon Games; position bias and shuffled bootstrapping. |
| Carraro and Bridge, arXiv 2024 | MF candidates and LLM diversity reranking on Anime and Goodreads; compares nDCG@10, diversity and cost. |
| Bito et al., RecSys 2026 | Candidate permutations on MovieLens-32M and Amazon Books; effectiveness, consistency and one-versus-three-pass comparison. |

## Inputs and availability

Use published transaction `customerID`, `ISIN`, `transactionType` and `timestamp` to construct aggregate histories. Future Buy rows are labels only. The release contains reconstructed and retimed transactions, so published dates are not a guarantee of original real-time availability. The original construction used full-period information; see `data_provenance.md`.

At a prediction cut defined as 00:00 on a calendar date, both transactions and asset snapshots must have `timestamp < cut`. Take the latest eligible asset snapshot and use category, subcategory, market, sector and industry, keeping missingness explicit.

Names and raw ISINs are replaced with stable opaque labels in every prompt. Exclude customer risk/capacity, transaction amounts/units/channel, prices, whole-period profitability and external news from all arms. User IDs are not sent to the LLM. Inference is planned locally. Masking reduces identity-based pretraining recall but does not establish absence of contamination.

## Baseline and candidate construction

Concatenate one-hot asset category, subcategory, market, sector and industry blocks with equal weights and explicit MISSING tokens. Average historical Buy vectors for the user. Set zero-norm cosine to zero.

```text
p(asset) = log(1 + historical Buy count) /
           max over eligible assets of log(1 + historical Buy count)
s(user, asset) = lambda * cosine(user, asset) + (1 - lambda) * p(asset)
```

If the popularity denominator is zero, set `p = 0`. For users without history, use popularity. Choose lambda from `{0, 0.5, 1}` on validation only. Ties use the opaque asset label.

Retrieve `K = min(20, eligible asset count)` once per user. Freeze this set for C0/C1/C3. All three receive the same user aggregate, candidate categorical values, missing indicators, historical popularity and baseline scores. The LLM prompt is a deterministic serialization of those values and receives no extra narrative or later data.

Fixing candidates isolates reranking in this study; it does not impose a shared intermediate retriever on every other benchmark team or method. Never insert a held-out positive into the candidates.

## Controlled methods

| Arm | Policy |
|---|---|
| C0 | Baseline order, Top-10, without LLM. Removing the LLM stage checks its added value. |
| C1 | One shuffled candidate order ranked by the frozen LLM. |
| C3 | Three shuffled orders ranked with the same model, prompt and decoding. C1 is the first of these passes. For each complete ranking, give a candidate at position r the score K-r; sum across passes and break ties by C0. Return Top-10. |

Planned model: `Qwen2.5-3B-Instruct`, using `mlx-community/Qwen2.5-3B-Instruct-4bit`, revision `4f83f8f146fdf28b512a06562b671d7af4fab457`. Freeze runtime version, prompt hash, quantization and artifact revision before the pilot. Use greedy decoding, temperature 0 and at most 512 output tokens. No tuning, RAG or generated chain-of-thought is required.

The response must be a JSON permutation of the supplied labels. Validate length, membership and uniqueness. An invalid pass contributes the entire C0 order, in C1 and C3 alike; no selective retry or user removal is allowed. Report C3 cases with 0/1/2/3 fallbacks and a secondary all-valid diagnostic. The primary result includes everyone and evaluates the complete aggregation/fallback/tie policy. It is not proof of pure removal of position bias.

## Provisional development protocol

These are assumptions for development, not official benchmark settings:

- Validation cut: 2021-01-01; label window `[2021-01-01, 2022-01-01)`.
- Test cut: 2022-01-01; label window `[2022-01-01, 2022-12-01)`.
- Binary relevance: distinct eligible assets bought in the future window. Multiple purchases of one asset do not add gain.
- Retain previously bought assets provisionally. The dataset paper excludes them; this plan is not claiming to reproduce its protocol.

All arms will adopt the instructor's official eligibility, dates, users, repeat-purchase and zero-relevance policies together before Session 2. A pilot subset must never replace the official full evaluation.

## Measurement and repeats

For binary relevance:

```text
DCG@10 = sum over r=1..10 of relevance_at_r / log2(r+1)
nDCG@10 = DCG@10 / IDCG@10
```

IDCG uses all eligible future positives, including those not retrieved. Report candidate recall; keep retrieval misses as misses. Follow the official zero-IDCG rule. Average nDCG over the same users for all arms.

Use three independent blocks of three candidate permutations per user. Compare C3 with the first-pass C1 inside each block. Save every input order and output, and report mean and between-block SD of nDCG and the paired C3-C1 difference. This SD is an order-variation check, not a confidence interval over users or a significance claim.

Diagnostics include pairwise Top-10 Jaccard across block outputs separately for C1 and C3, invalid-output rate, and history groups of 0, 1-5 and 6+ distinct prior purchases. Stability is distinct from accuracy and from investment quality.

## Cost and feasibility

For Session 2, first fix the protocol and build the baseline and metric checks. Select up to 100 pilot users by a fixed hash of pre-cut IDs before inspecting future labels. Three blocks require at most 900 passes; C1 outputs are reused. Budget up to four local compute hours and no paid API for that pilot. This is a budget, not a measured throughput claim.

Measure actual tokens, time and memory before extrapolating to the full official workload. Record end-to-end preparation, inference, parsing, aggregation and warm/cold loading on the same hardware; report training time separately. Follow the final common timing policy. If resources are insufficient, disclose this and revise before test rather than silently sampling users.

Sessions 3-4 cover controlled reranking and failure checks; RAG and tuning remain optional. Session 5 covers ablation and the draft. Session 6 covers reproduction and defense.

## Interpretation and contribution

The primary research claim concerns C3-C1 accuracy. Positive, null and negative outcomes are valid. The student's stated position is that unchanged nDCG with more stable lists can still justify considering three passes, provided the additional cost is evaluated. This is a decision criterion, not a result.

The project is individual. No teammate discussion or peer implementation is claimed. Codex assisted the design, sources, scripts and documentation; the student supplied the scope and the stability-versus-cost position. Purchase logs do not include randomized exposure, so the study cannot establish causal product benefit, suitability or profit. An LLM judge is never ground truth.

## Sources

1. [Sanz-Cruzado et al., FAR-Trans, 2024](https://arxiv.org/abs/2407.08692)
2. [Hou et al., Large Language Models are Zero-Shot Rankers for Recommender Systems, ECIR 2024](https://arxiv.org/abs/2305.08845)
3. [Carraro and Bridge, Enhancing Recommendation Diversity by Re-ranking with Large Language Models, 2024](https://arxiv.org/abs/2401.11506)
4. [Bito et al., Position Bias Undermines Preference Consistency in Listwise LLM-Based Reranking, RecSys 2026](https://arxiv.org/abs/2608.03091)
5. [FAR-Trans public release](https://researchdata.gla.ac.uk/1658/)
6. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) and [MLX 4-bit artifact](https://huggingface.co/mlx-community/Qwen2.5-3B-Instruct-4bit)
