# FAR-Trans recommendation experiments

The implemented temporal ranker, Windows launcher, measured development results and reproduction steps are in [session3_plus](session3_plus/README.md). For the latest model comparison use `run_v2_windows.cmd` and the [v2 experiment guide](session3_plus/README_v2.md). The original Session 1 study plan follows.

# Does Shuffled-Ranking Aggregation Help on FAR-Trans?

**Course:** Machine Learning and Recommender Systems / LLM4Rec, HSE  
**Team:** bikini bottom  
**Member:** Maxim Ryabinskiy (Рябинский Максим)  
**Milestone:** Homework 7 / Session 1, Define  
**Track:** Ranker  
**Status:** research plan and reproducible data audit. No recommender training, LLM inference or nDCG evaluation has run.

## Research question

Does Borda aggregation of three shuffled rerankings by the same frozen LLM improve mean nDCG@10 against future purchases over one shuffled reranking for the common FAR-Trans evaluation users?

The one-pass control is the first of the three runs. Candidate sets, user information, model, prompt and decoding stay fixed. A classical content-based recommender supplies the candidates and a no-LLM reference.

Three-pass aggregation is already studied in the literature. This is a controlled domain replication and transfer study on FAR-Trans with asset identities masked and the same restricted structured inputs. It does not propose a new aggregation algorithm or budget.

## Repository contents

```text
data/
  FAR-Trans.zip                 Unmodified public dataset archive
  FAR-Trans-README.txt          Original release documentation
  example_asset_record.json     Actual public asset record used in Session 1
docs/
  study_plan.md                 Planned comparison, metrics and limitations
  data_provenance.md            Source, license, timestamps and reconstruction risks
evidence/
  source_manifest.json          Archive and eight source-file SHA-256 hashes
  data_audit.json               Reproduced descriptive checks, not model results
scripts/
  prepare_data.py               Verify and unpack the pinned archive
  audit_data.py                 Reproduce and verify the committed audit
```

Individual PDF reports and AI-session exports are submitted through the course assignment channel. They are not stored in this repository.

## Reproduce the completed checks

Requires Python 3.9 or later. All scripts use the standard library; no pip installation, API key or model download is needed.

Run from the repository root:

```sh
python3 scripts/prepare_data.py
python3 scripts/audit_data.py --verify
```

The first command verifies the archive and each of the eight source files, then unpacks to the ignored `data/raw/FAR-Trans/` directory. The second must print:

```text
PASS: audit exactly matches committed evidence.
```

To save a fresh result:

```sh
python3 scripts/audit_data.py --output outputs/reproduced_audit.json
```

The scripts resolve their default data paths relative to their own location. When invoking them outside the repository, use the full script path. If the bundled archive is absent, `python3 scripts/prepare_data.py --download` fetches the pinned public release and checks its SHA-256. A changed release or modified raw file causes a failure instead of silently changing the evidence.

## Verified data facts

| Check | Downloaded release |
|---|---:|
| Asset snapshot rows | 836 |
| Unique assets | 806 |
| Transaction rows | 388,048 |
| Buy rows, including release reconstruction | 228,913 |
| Distinct transacting customers | 29,090 |
| Customer snapshot rows | 32,468 |
| Published transaction-date range | 2018-01-02 to 2022-11-30 |
| Customer rows with questionnaire date after snapshot date | 12,501 |

These are descriptive checks of the pinned release. They are not ranking scores or evidence of a successful recommendation model. See the complete audit for file hashes, the example record and additional provenance diagnostics.

## Planned comparison and pending decisions

- **C0:** classical content/popularity ordering, no LLM.
- **C1:** one shuffled LLM reranking.
- **C3:** Borda aggregation of three shuffled rerankings; C1 reuses the first pass.

The primary outcome is future-purchase nDCG@10. Stability, invalid outputs, runtime and cost are separate diagnostics. The student's stated position is to consider a stability benefit even when nDCG@10 does not improve, while assessing the additional cost explicitly.

The official eligible asset universe, evaluated users, cut dates and label/exclusion rules are **pending** in the supplied course instructions. Development assumptions in the plan are not presented as the official benchmark. Full evaluation must follow the same common protocol for all methods.

## Data source and attribution

FAR-Trans is a public dataset released by the University of Glasgow under **CC BY 4.0**. The bundled archive and original README are unchanged. The example JSON and audit are derived from that release.

Javier Sanz-Cruzado Puig, Nikolaos Droukas and Richard McCreadie, *FAR-Trans: An Investment Dataset for Financial Asset Recommendation*, 2024. Copyright holder: National Bank of Greece.

- [Dataset and license record](https://researchdata.gla.ac.uk/1658/)
- [Dataset DOI: 10.5525/gla.researchdata.1658](https://doi.org/10.5525/gla.researchdata.1658)
- [Dataset paper](https://arxiv.org/abs/2407.08692)
- [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Work attribution

Source inspection, the audit scripts and documentation were prepared with Codex assistance. The repository documents executed checks separately from planned experiments. It does not claim manual checks that have not occurred or contributions from absent teammates.
