# Data source and licence

Source: Department for Transport, Road Safety Open Data (STATS19), final 2025 collision file.
https://www.gov.uk/government/statistical-data-sets/road-safety-open-data

Contains public sector information licensed under the Open Government Licence v3.0.
https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/

The licence would allow redistribution with this attribution. We still do not bundle the raw file: `src/prepare_data.py` downloads the official copy and checks its SHA-256, so the source stays authoritative and the ZIP stays small. Derived files included here: split assignments (collision IDs, police force, split), aggregated tables, test-set predictions and figures.
