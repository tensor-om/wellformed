# Examples

Runnable fixtures for CLI smoke tests and the admission study (`examples/meridian_book.csv` paths).

| File | Purpose |
|---|---|
| `meridian_book.csv` | Deliberately messy holdings export: mixed column names, FX, a bond, a short, commas in numbers |
| `meridian_prices.json` | Deterministic daily **price** history (260 days × 8 symbols). Pass `--prices` to the CLI |
| `meridian_vendor.json` | Synthetic **supplied** covariance + expected returns for the same eight symbols, with explicit `mu_periodicity` and `mu_measure` |
| `make_prices.py` | Regenerates `meridian_prices.json` byte-identically (no RNG) |

## Synthetic vs real data

`meridian_book.csv` is a **synthetic** export shaped like a brokerage or 13F-style table. It is not a live SEC filing. For real institutional holdings from EDGAR, use [`tools/fetch_13f.py`](../tools/fetch_13f.py) — see [REFERENCES.md §6.2](../REFERENCES.md#62-sec-edgar-form-13f--real-institutional-holdings).

`meridian_vendor.json` is a **synthetic PSD** matrix for demonstration. Real vendor models (Barra, Axioma, desk implied covariances) use the same JSON shape but carry desk-specific provenance via `--risk-model-source`. Positional binding by `asset_order` is standard for vendor risk systems — see [REFERENCES.md §7.5](../REFERENCES.md#75-supplied-vendor-covariance-and-asset_order).

## Regenerate prices

```bash
python3 examples/make_prices.py
```
