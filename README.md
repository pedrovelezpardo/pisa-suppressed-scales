# Data

## Microdata

The analysis runs on the PISA 2022 Student Questionnaire public-use file
`CY08MSP_STU_QQQ.SAV` (SPSS, ~2.0 GB), a free download from the OECD. It is not
redistributed here.

- <https://www.oecd.org/en/data/datasets/pisa-2022-database.html>
- Download `STU_QQQ_SPSS.zip`, unzip it, and set the path in `config.py`.

## `oecd_tables/tablas_capitulo19_oecd.xlsx`

The 197 annex tables of Chapter 19 of the PISA 2022 Technical Report, published by the OECD
under StatLink `https://stat.link/v6uq1n`. The pipeline reads:

| table | used for |
|---|---|
| 19.A.11 | Cronbach's alpha per country-by-language group |
| 19.A.14 | the countries whose scale scores were suppressed |
| 19.A.15 | the groups that did not administer each scale |
| 19.A.32, 34, 36, 38, 40, 42, 44 | item wording, valence and international item parameters |
| 19.A.33, 35, 37, 39, 41, 43, 45 | percent of students without a score, by cause |

## `derived/`

Output tables, checked in so results can be inspected without re-running the pipeline. Files
prefixed `sel7_` come from the main seven-construct run; `sel7_registro.txt` is its log.

## Conventions

- **Weights.** Item calibration uses senate weights (`SENWT`), as the OECD does.
  Within-country correlations with external criteria use the final student weight
  (`W_FSTUWT`).
- **Groups.** A language group is treated separately when its sample size exceeds 150 and the
  sum of its weights exceeds 300, following the Technical Report.
- **Recoding.** Reverse-worded items are reverse-coded before scaling and all items are
  recoded so that 0 is the lowest level of the construct. The straightlining rule is applied
  to the raw responses.
