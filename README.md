# A Common-Event Error Budget for Revising Fatigue Crack Forecasts

This repository accompanies the R13 manuscript. It contains the specimen-level revision rules, archived analysis inputs, frozen candidate checkpoint, result tables and plotting code.

## Reproduce the study

Use Python 3.12 and run the following commands from the repository root in a fresh virtual environment.

    python -m pip install -r requirements.txt
    python run_replay.py

The replay uses local inputs. It rebuilds the 38 result tables and one JSON result under results/, the 15 main figures under figure_assets/, and three supplementary figures under supplement/. Editable SVG and PNG copies are generated under artwork/. Regenerating graphics with different fonts may change their appearance. The study used Arial, Times New Roman and DejaVu Sans.

## Data and attribution

records/archive_roles.csv lists each archive, the measured quantity, the source and its role in the analysis. records/figure_results_map.csv links figures to their inputs. The 7079 primary comparison weights the twelve thickness-temper groups equally. A single crossing time is shared across revisions of one specimen and threshold. The code compares separate historical maxima, refreshed separate maxima and a joint maximum over a common crossing.

Original experimental measurements are credited to their source authors. A572 workbooks are from the supplementary material of https://doi.org/10.3390/met16121290 . The electrode photograph in inputs/supplement/delft_electrode.jpeg is cropped from Fig. 8 of van Kuijk, Alderliesten and Benedictus, Engineering Fracture Mechanics 252 (2021), 107841, under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Third-party materials retain their original terms.

SHA256SUMS.txt records the supplied files before replay. Gzip headers may change when numerical tables are regenerated.
