# Phase 8.8 — conventional threshold ACM baseline

A non-AI comparator for the upcoming decision tree, random forest,
boosted and neural ACM controllers. The existing Phase 7 adaptive
transceiver remains unchanged.

## Calibrate and select

Load Phase 8.2 candidate packet results, regenerate one Phase 8.3 common
sounding observation per group and calculate the same 39 observable
features from Phase 8.3–8.5. This join is reusable for future AI controllers.
A profile is identified by modulation, coding, native information/coded
bit counts, payload length, sample rate and transmitted frame sample count.
All 90 integrated modulation/FEC combinations are supported; native FEC
rates are used in this reference dataset. Calibration requires complete
candidate coverage per group and independent train/validation/test groups
for each payload/rate context. Hashes and row/group counts are verified
against the input manifest if present.

The threshold controller uses only measured effective SINR and its
availability flag at decision time. Known transmission context (payload
bytes/sample rate) is not an oracle feature. For each profile/context,
bin detected training observations by estimated SINR (5 dB by default).
Scan from high to low and select the smallest populated bin edge whose
upper tail has at least min_samples and empirical delivery fraction at
least target_success (defaults 3 and 0.90). Save that threshold, upper
edge of the highest observed bin, and the calibration counts. The
training-tail delivery fraction is an empirical estimate, not a confidence
bound, universal guarantee or calibrated probability.

Select the eligible profile that maximizes offered frame-rate goodput
times its empirical delivery fraction. Offered frame rate includes
PHY header, preamble and FEC/padding samples, but not MAC/feedback/ARQ
overheads. Failed sounding acquisition, unsupported contexts or SINR
outside calibrated bounds cause explicit outage. Do not extrapolate above
the observed bins. Selection assumes conditions in a calibrated tail
are sufficiently similar; non-monotonic channel effects, sparse
calibration or different RF channels can violate this approximation.
encode() can produce Phase 7 IQ for a selected native-rate profile, without
activating any radio.

## Evaluation

On each group, select BEFORE reading the chosen candidate's held-out
outcome. Report attempted PER, outage rate, end-to-end delivery over all
groups, mean observed group goodput (outages count as zero), and
attempted-airtime goodput. Report an oracle group-goodput upper bound
computed from all known simulated successes for comparison only.
It never feeds selection. Neither validation nor test outcomes calibrate
thresholds. Do not interpret a small number of successful attempted
packets as robust reliability.

Local reference smoke run (four modulations BPSK/QPSK/16QAM/64QAM,
four FEC families none/repetition/hamming/LDPC, 8-byte payloads,
AWGN/interference, 0/15/30/45 dB, 8 repeats, seed 42):
1,024 trials in 64 groups. 16/16 profile rules enabled. On 10 independent
test groups, 3 attempted, 3 delivered, 7 outages. Attempted success 100%,
delivery across all test groups 30%, mean group goodput 73,846 bps,
attempted-airtime goodput 246,154 bps. Small simulated dataset, not a
hardware speed or reliability result. Short packets often have the
same frame length for several higher modulation profiles.

## Run

From a clean repository with PYTHONPATH=src in asdr-sdr, generate one
candidate dataset containing all 90 modulation/FEC combinations:

    python -m adaptive_sdr.intelligence.link_dataset --output datasets/raw/acm_reference.csv --scenarios awgn interference --snr-db 0 15 30 45 --repeats 8 --payload-bytes 8

The reduced-condition smoke sweep has 5,760 packet trials (64 groups).
Keep this dataset for the identical held-out comparisons in later ACM
milestones. Larger payloads, all eight channel scenarios, a denser SNR
grid and more independent repeats are recommended research extensions.

    python -m adaptive_sdr.intelligence.threshold_acm --input datasets/raw/acm_reference.csv --output results/runs/threshold_acm_reference

Output: thresholds.json (portable numeric model), decisions.csv (one
decision per group), report.json (metrics and hashes). Existing files
are not overwritten. Generated datasets/raw and results/runs outputs
are ignored by Git. No additional packages or hardware activation.
