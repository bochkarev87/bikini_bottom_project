# Data provenance and limitations

## Pinned source

- Release: University of Glasgow, FAR-Trans.
- DOI: [10.5525/gla.researchdata.1658](https://doi.org/10.5525/gla.researchdata.1658).
- Public archive: <https://researchdata.gla.ac.uk/1658/1/FAR-Trans.zip>.
- Accessed: 13 November 2026.
- Archive SHA-256: `d0d6cfe027732bab45fdcf9af80eff4fefddc789aedae9bdce0d3d6cfd05cfb6`.
- Archive bytes: 9,800,079.
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Attribution: Javier Sanz-Cruzado Puig, Nikolaos Droukas and Richard McCreadie, *FAR-Trans: An Investment Dataset for Financial Asset Recommendation*, University of Glasgow, 2024. Copyright holder: National Bank of Greece.

The archive and release README in `data/` are unmodified. The example JSON preserves one asset row's field names and values. The audit JSON is derived using the included script. Data-license terms apply to the data, independently of the repository's original scripts and text.

## Eight source files

| File | Purpose in this milestone |
|---|---|
| asset_information.csv | Asset snapshots and the actual example record |
| transactions.csv | Aggregate counts, date range and provenance diagnostics |
| customer_information.csv | Snapshot/questionnaire date check; no customer profiles are planned as model inputs |
| close_prices.csv | Retained in the unmodified release, hashed; not a planned model input |
| limit_prices.csv | Retained and hashed; whole-period profitability is excluded from model inputs |
| markets.csv | Retained and hashed; no extra undated market text is supplied to the model |
| questionnaires.csv | Retained and hashed; contains questionnaire text, not customer answers |
| README.txt | Original schema and license documentation |

Exact file SHA-256 values are committed in `evidence/source_manifest.json`. The preparation script verifies them before writing files. The audit hashes only this whitelist, so unrelated local files cannot alter the manifest.

## Actual example

`data/example_asset_record.json` comes from `asset_information.csv`, CSV line 2 including the header, record id `GRF000011004`. It is an asset record and includes no customer identity.

The published category is `MTF`, subcategory `Balanced`, market `AEDAK`, and snapshot timestamp `2018-01-02`. Sector and industry are empty fields. These missing fields must remain missing. Names and the raw asset ID will be omitted from future LLM prompts and replaced by opaque labels; the example documents the source without claiming a prediction result.

## Time and reconstruction caveats

The data paper, section 3.3.1, explains that some opening purchases were reconstructed using end-of-period holdings and that some events were moved into the available price window. Some monetary values were also estimated. Published transaction dates therefore do not independently certify real-time information availability.

The audit finds 38,019 rows with negative transaction IDs and 35,686 Buy rows on 2018-01-02. The release does **not** document negative IDs as a synthetic-record flag. Excluding them is only a planned sensitivity diagnostic, not a verified cleansing of all reconstructed records.

The audit also finds 12,501 customer snapshots with `lastQuestionnaireDate > timestamp`. This is a temporal ambiguity, not proof of a particular bank error. Customer risk/capacity fields are excluded from all planned arms. Their predicted/missing variants must never be silently presented as observed questionnaire answers.

Model inputs will use only rows dated strictly before a prediction cut, with latest eligible asset snapshots. This controls explicit date leakage but cannot remove all limitations of retrospective release construction. Conclusions must remain about the released benchmark unless stronger provenance becomes available.

## Reproduction status

The committed audit contains descriptive source checks only. It does not contain training results, investment advice, nDCG scores or an official course split. Official eligibility and evaluation rules remain pending.
