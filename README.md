# tubemill_ML
This repo is used to perform EDA, analytics, ML engineering for tubemill machine sensor data

## Dataset linkage
Simple version:

Production data is the main table (base).
For each production run, we add info from other files like this:

Downtime
Match by same run ID (product_ref_id).
If missing, match by machine.
EMS readings for each downtime event are linked separately by time, using
`Begin_time` through `End_time`.

Process parameters
Match by run ID (transaction_id = product_ref_id).

Energy (EMS)
Take EMS rows whose timestamp is between the production run's start and end time.
Match by timestamp only; EMS meter IDs are not assumed to be production machine IDs.

PPC/Scrap
Take PPC rows whose timestamp is between production start and end time.
Also match machine if available.

So: Production row = center, other datasets are attached either by run ID or by time range.

## EDA script for machine efficiency

Use [tube_mill_eda.py](C:/pi_systems/tubemill_ML/tube_mill_eda.py) to:
- preprocess input data from TSV / SQL / Excel into pandas DataFrames
- relate Production, Downtime, Process, EMS, and PPC datasets
- compare machine efficiency only when enough complete, comparable machine metrics are available
- generate EDA plots and summary CSV outputs
- generate a self-contained HTML report with charts and descriptive metrics

EMS run energy uses `Machine KWH - Master KWH` as the cumulative consumed-energy reading,
then calculates the change between readings at the start and end of each production run.
The same interval calculation is applied to downtime events. The HTML report shows
meter-level counter/power details, production-run coverage, and downtime-event coverage.
`downtime_events_enriched.csv` contains the EMS rows and calculated energy/power for each event.
Since EMS meter IDs are not linked to machine IDs, downtime energy is associated by time window
and should not be interpreted as machine-specific.

Numeric duration fields are not assumed to be minutes or nanoseconds. If production
`Run_Time` / `Net_Run_Time` or downtime `Duration` values are numeric, specify each
source's actual unit independently:

```powershell
--production-duration-unit minutes --downtime-duration-unit seconds
```

Supported units are `seconds`, `minutes`, `hours`, and `days`. Without the applicable
option, numeric duration-based metrics are reported as unavailable instead of being
assigned an arbitrary unit. Use the actual units in your files, not necessarily the example above.

### Production by tube variation

Confirm the unit of the production quantity field to enable tonne-based comparisons:
`--production-quantity-unit tonnes` or `--production-quantity-unit kg`. Without this
option, the new section shows an unavailable notice instead of assuming a unit. The
field selected is the first available of `pq_qty`, `total_qty`, and `tm1_total_qty`;
the report does not assume whether this represents good or total output.

Runs are grouped by machine, outer diameter and wall thickness; missing or invalid
grouping values are listed separately. For each group, the report shows the highest,
lowest and median individual run output (tonnes), output per run hour, and output
per net operating hour. Run hours fall back to elapsed time when unavailable.
High and low run details are selected independently by total output and run-hour rate.
Energy intensity is time-associated kWh divided by positive output in tonnes. The
low, median, high and mean energy intensity and actual speed (m/min) are separate
per-run statistics, with contributing run counts; they are not weighted averages.
Overlapping production windows are excluded from energy comparisons. EMS values may
include multiple meters and do not establish machine energy; incomplete readings and
counter resets can affect estimates.

Downtime events are attributed only when the run ID is unique, event timestamps are
fully contained within the run, and events do not overlap within that run. Events
with conflicting machine identifiers are excluded when a common machine field is
available. Missing event duration is not zero, and unlinked events do not prove a run
had no downtime. Compare runs and reasons as leads for engineering review, not proof
of causation or validated operating settings.

The joint benchmark identifies an observed run within each machine and tube variation
that meets both criteria: output rate at or above the 75th percentile and energy
intensity at or below the median. At least five eligible runs are required. Eligible
runs need valid non-overlapping timestamps, positive output and time-associated
energy, at least two EMS timestamp matches, and a run duration no longer than the
elapsed window plus one minute. Two matches do not establish complete meter coverage.
By default, runs shorter than 60 minutes are excluded from the benchmark and the
rate-gap investigation; change this explicitly with `--benchmark-min-run-minutes`.
The original high/low descriptive tables can still include short runs.

The benchmark compares the same eligible runs using total tonnes divided by total
run hours and total associated kWh divided by total tonnes. The historical output gap
sums positive differences between reference-rate output and actual output at each
eligible run's duration. The historical energy gap sums positive differences between
actual energy and reference-intensity energy at each run's actual output. These are
separate historical what-if comparisons, not additive or predicted savings. They do
not validate product quality, machine-specific energy, or operating settings. The
largest linked unplanned downtime reason and linkage-exclusion counts identify review
priorities; missing or unlinked events can change that ranking. Confirm meter mapping,
product specifications and engineering constraints, then validate any changes in a
controlled pilot before claiming benefits.

The production-versus-energy scatter plot in this section shows one eligible run per
point for a selectable machine and tube variation. Its orange point marks the same
historical reference run used by the joint benchmark, when one qualifies. Energy is
time-associated and is not necessarily machine-specific.

The Business summary and Production by tube variation sections also present a short
business interpretation. The illustrated variation is the one with the largest
historical output gap among qualifying benchmarks, not necessarily the best overall
opportunity. The downtime example is the linked unplanned machine/tube/reason group
with the most recorded hours. Missing evidence is reported as unavailable; neither
example establishes causation or validated savings.

### Example run

```bash
python tube_mill_eda.py ^
  --production-path "data/production.tsv" ^
  --downtime-path "data/downtime.xlsx" ^
  --process-path "data/process.sqlite" --process-table process_params ^
  --ems-path "data/ems.tsv" ^
  --output-dir "eda_outputs"
```

### Key outputs

- `machine_efficiency_summary.csv`
- `production_runs_enriched.csv`
- `downtime_events_enriched.csv` (when downtime data is supplied)
- `eda_report.html` (self-contained report with available business KPIs and plant-wide daily run counts, run durations, downtime, and energy; machine rankings/bands are withheld when data is insufficient)
- `run_efficiency_band_mapping.csv` (if linkable run IDs exist)
- `process_parameter_summary.csv` (per-tag profile from production-linked process readings)
- `process_factor_gap_by_tag.csv` (if process parameter mapping exists)
- `downtime_pattern_features.csv` (event-level 5-, 10-, and 15-minute PLC feature rows)
- `downtime_pattern_summary.csv` (pattern candidates grouped by downtime reason and process tag)
- `downtime_pattern_exclusions.csv` (events excluded because timestamps or process readings are unavailable)
- plots:
  - `efficiency_score_by_machine.png`
  - `output_vs_energy.png`
  - `machine_metric_correlation_heatmap.png`
  - `top_downtime_reasons.png` (downtime hours and matched EMS energy by loss reason; energy uses a secondary axis)
  - `daily_downtime_vs_energy.png` (paired daily bars in one chart with separate downtime and energy scales; energy is shown in MWh, and each metric is assigned to its event/run start date)
  - `process_parameter_gap.png`
  - `downtime_process_patterns.png` (top process tags compared before stoppages versus normal operation)

The daily signal summary compares dates with both energy and downtime values against
their respective medians. Values above the median are higher; values at or below it
are lower. Days missing either metric are excluded, and the resulting categories are
relative signals rather than fixed performance targets.

### local run

c:\pi_systems\tubemill_ML\.venv\Scripts\python.exe C:\pi_systems\tubemill_ML\tube_mill_eda.py --production-path "C:\Users\rgvai\Downloads\drive-download-20261118T093400Z-1-001\Production Downtime Test Data (102026).xlsx" --production-sheet "Production Data" --downtime-path "C:\Users\rgvai\Downloads\drive-download-20261118T093400Z-1-001\Production Downtime Test Data (102026).xlsx" --downtime-sheet "Downtime Data" --process-path "C:\Users\rgvai\Downloads\drive-download-20261118T093400Z-1-001\Process Parameter Data\ptl_pp_comp_112026_backup.sql" --ems-path "C:\Users\rgvai\Downloads\drive-download-20261118T093400Z-1-001\Energy Data\power_analysis_102026.tsv" --ppc-path "C:\Users\rgvai\Downloads\drive-download-20261118T093400Z-1-001\Prod Scrap Data\tubemill_ppc_data.tsv" --output-dir "C:\pi_systems\tubemill_ML\eda_outputs" --production-quantity-unit tonnes

### shape

[production] shape after preprocessing: (2378, 26)
[downtime] shape after preprocessing: (1082, 24)
[process] shape after preprocessing: (3818251, 12)
[ems] shape after preprocessing: (338344, 107)
[ppc] shape after preprocessing: (581736, 4)