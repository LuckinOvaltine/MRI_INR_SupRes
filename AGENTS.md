## Project scope and required reading

- Current focus: ArSSR-based arbitrary-scale 3D MRI super-resolution on public
  brain MRI (initially IXI T1). Core work includes open-source reproduction,
  interpolation and one 3D CNN baseline, scale experiments, and degradation
  experiments. IXI MRA transfer is an extension; CMRA fine-tuning and
  motion-aware reconstruction are later research. Complete core deliverables
  before expanding scope; base architectural changes on a runnable, traceable
  baseline. Keep provisional hyperparameters in experiment configurations.
- Before development or design, read
  `C:\Users\DELL\.codex\agents\Project-manager.toml` and follow
  `C:\Users\DELL\.codex\prompts\karpathy-guidelines.instructions.md`.
  If unavailable on another host, state the missing guidance and its impact;
  retain the repository-contained principles below.
- Consult relevant dated sections of `.github/scratchpad*.md`. Current user
  decisions and fresh verified results supersede older snapshots. Reuse the
  active record for substantive decisions, validation evidence, unresolved
  issues, and reusable lessons; preserve history and avoid routine narration.

## Development conventions

- Keep changes simple, local, configurable, and verifiable. Read before editing,
  preserve unrelated work, and reuse existing modules and approved PyTorch,
  medical-imaging libraries, MATLAB toolboxes, and standard libraries.
- Do not add test modules, instruction/summary documents, or dependencies outside
  the authorized scope. Authorization covering a task's deliverables does not
  require repeated approval for each included file. Put authorized focused
  validation scripts in `test/`; reuse existing checks where suitable.
- Respond in Chinese. Program output and figure labels are English; explanatory
  comments may be Chinese. Avoid repeating general knowledge in project records.
- MATLAB diagnostic scripts use script-local functions with explicit inputs;
  temporary variables use `a_...`/`temp_...`, and only temporaries are cleared.
  Python uses functions and an explicit entry point where appropriate, following
  existing Python naming conventions.
- Ask before force Git operations. Clarify material scope or correctness
  ambiguities; resolve routine implementation details within the approved task.

## Data organization and integrity

- Store downloaded datasets and all development/validation data artifacts under
  the project-relative `data/` directory, not a filesystem-root `/data`.
  Organize by purpose, dataset, and run with readable names, for example
  `data/raw/<dataset>/`, `data/processed/<dataset>/`, `data/cache/`, and
  `data/runs/<run_id>/` for intermediate outputs, checkpoints, logs, and results.
  Create only directories needed by the current task.
- Treat original data as read-only. Save derived products separately with their
  source and processing parameters; do not overwrite completed experiment outputs.
- Split by subject before generating patches, slices, or scale variants. Keep
  each subject's modalities, repeated scans, and derived samples in the same
  partition to prevent unintended train/validation/test overlap.
- Add concrete geometry and INR coordinate conventions incrementally after the
  real datasets and processing workflow have been inspected and agreed upon;
  do not prescribe unverified axis, spacing, or coordinate settings in advance.

## Degradation and evaluation

- Specify the order and parameters of filtering, resampling, noise, and
  normalization. FFT-based degradation of magnitude images is a frequency-domain
  approximation, not a real complex multi-coil acquisition model. Define the
  sampling operation explicitly to avoid applying the scale reduction twice.
- Compare methods using common subject splits, test inputs, target grids, and
  evaluation regions. Define metric ranges, masks, boundary handling, and
  aggregation once in the evaluation protocol; report subject-level results.
- Record training/testing scales and distinguish pretrained, fine-tuned, and
  from-scratch models. Without a reliable HR reference, use appropriate
  qualitative or no-reference evaluation rather than claiming anatomical
  recovery from visual sharpness alone.

## Experiment records and validation

- For formal runs, retain a run ID, code revision/local changes, effective
  configuration, data split and preprocessing/degradation identifiers, seed,
  environment, checkpoint provenance, and output location. Store detailed run
  metadata with the artifacts; keep only decisions, evidence links, and reusable
  conclusions in the scratchpad.
- Distinguish resumed runs from new experiments. Identify the tested variable
  in controlled comparisons and document other changed conditions. Reuse prior
  validation when its code, data, configuration, and environment remain applicable;
  repeat checks when a relevant change or unresolved issue warrants it.
- Select necessary checks in this order: data/geometry inspection, single-case
  inference, small-batch forward/backward execution, short training, formal runs.
  Report the level actually verified: syntax/import, synthetic data, real MRI,
  GPU training, or completed evaluation. Respect explicit acceptance gates;
  routine steps within an approved task need no additional approval cycle.

## Hosts and paths

The project is one shared NAS directory with these host-specific mount paths:

| Host | Project root |
| --- | --- |
| Local Windows / Codex desktop | `X:\Chenzhh\Project\MRI_INR_SupRes` |
| A6000 | `/mnt/nas-data2/Chenzhh/Project/MRI_INR_SupRes/` |
| PRO 6000 | `/nas-data2/Chenzhh/Project/MRI_INR_SupRes/` |
| 4090 | `/nas-data2/Chenzhh/Project/MRI_INR_SupRes/` |

- The provisional primary execution server is the 4090 server. Configure the
  project root per host and resolve data/artifact paths beneath its `data/`;
  do not hard-code machine-specific roots into algorithm code.
- Before launching workloads, verify the relevant environment, GPU availability,
  and storage capacity. Historical resource snapshots do not establish current
  availability. Execute within the agreed resource budget; any proposed storage
  outside project `data/` requires agreement before changing this convention.
