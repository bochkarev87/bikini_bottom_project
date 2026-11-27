# FAR-Trans data

`FAR-Trans.zip` is the unmodified public archive, licensed CC BY 4.0. `FAR-Trans-README.txt` is the unmodified release documentation. `example_asset_record.json` is a derived JSON representation of the first asset record, including its verbatim values and source location.

Attribution: Javier Sanz-Cruzado Puig, Nikolaos Droukas and Richard McCreadie, *FAR-Trans: An Investment Dataset for Financial Asset Recommendation*, University of Glasgow, 2024. Copyright holder: National Bank of Greece.

- [Source release and license](https://researchdata.gla.ac.uk/1658/)
- [Dataset DOI](https://doi.org/10.5525/gla.researchdata.1658)
- [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/)

Run `python3 scripts/prepare_data.py` from the repository root to verify and unpack to `data/raw/FAR-Trans/`. The expanded files are ignored by Git. The repository includes the original archive so the completed audit can be reproduced without network access.

See `../docs/data_provenance.md` for timestamps, reconstructed transactions, missing fields and model-input restrictions. All exact checksums are in `../evidence/source_manifest.json`.
