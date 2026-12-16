# Supplementary participant validation

Use the archived study dataset on a local computer. Do not commit any participant
video, metadata, annotations, feature rows, or outputs. No changes to the
original detector parameters or preprocessing are intended.

Run the following stages in order, with `--root` pointing at the original
study-data directory:

- `prepare`: lock a deterministic sample of 10 pitches from each of the three
  pitchers absent from development and original holdout annotations. No
  automated event estimates are used in sampling. Verify all paths.
- `annotate`: annotate first visible lead-foot contact (F) and first visible
  ball-hand separation (R), zero-based, without seeing automated estimates.
  A/D one frame, J/L five frames, Space play/pause, Enter save/next,
  Q quit/resume. S marks either event unobservable; do not guess.
- `events`: report errors with denominator and evaluable count separately
  for the original holdout and new unseen athletes. The original holdout
  is an audit, not an independent new sample.
- `agreement`: compare feature and score values under the same archived
  preprocessing with annotated and automatic event windows. Stops before
  reporting agreement if automated archive recreation fails. Reference
  scores use a fixed reference excluding all assessed pitches; scores with
  insufficient reference observations or zero variance are unknown.
- `baseline`: 100 deterministic 70/30 within-session splits; fit pooled and
  individual means, SDs and band cutoffs on training data only, compare
  held-out estimates against descriptive full-sample reference estimates
  (not independent truth). Repetitions are not independent participants.
- `holdout`: fixed k=5 exploratory partitions after withholding entire
  throwing-arm, trunk, or pelvis/trunk domains; quantify incremental R²
  for held-out variables after participant fixed effects. Correlated
  remaining variables and participant/session confounds still exist.

Outputs default to the gitignored `outputs/participant_validation` directory.
These analyses do not measure injury risk, validate kinetics, establish
cross-session reproducibility, or validate clinical outcomes.

The archived event validation metrics must be checked against the exact
accepted manuscript and corresponding data version. Do not tune parameters
against the new annotations. Unobservable events must be counted.
