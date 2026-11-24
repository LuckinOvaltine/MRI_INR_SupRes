# MRI super-resolution: three-week solo implementation

From a clean checkout, run `bash scripts/fetch_arssr.sh` to obtain the pinned source snapshot and verified pretrained weights. Data and generated outputs remain outside Git.

Start: 2026-11-19. The user has three weeks and plans to implement the work solo; confirm the course's four-member submission requirement separately.

| Week | MRI deliverable | Acceptance |
| --- | --- | --- |
| 1 | Bootstrap IXI T1 and pinned ArSSR; audit geometry, site distribution and exclusions; freeze the subject split, validation samples and foreground metric protocol. | Two-center pilot and real-patch GPU backward pass; keep IXI002 and IXI012 out of the blind test set. |
| 2 | E1: trilinear, one fixed-x2 residual 3D CNN and ArSSR on identical D1 inputs. E2: evaluate one multiscale ArSSR at x1.5, x2 and x3. | First budget a short run; select checkpoints with fixed validation, save per-subject outputs. |
| 3 | E3: reuse x2 D1 ArSSR, train one matched D2 arm, test both on both degradations. Freeze results early and reserve time for paper, writing Skill, report and recording. | Paired subject-level metrics and representative/failure examples. Drop MRA, extra architectures and migration experiments before cutting core comparisons. |

## Data, source and execution

Formal E1 on 4090: from the project root run `CUDA_VISIBLE_DEVICES=4 bash scripts/formal_e1.sh cnn --resume` (or select a free GPU and replace cnn with arssr). Never start a second writer for an active arm. Per-arm plans, epoch validation, best/latest checkpoints and detached launch logs live under `data/runs/e1_formal_v1/<model>/`. Resume restarts after the last completed epoch; reconstruct the fixed representative case with `CUDA_VISIBLE_DEVICES=4 bash scripts/formal_e1.sh cnn --reconstruct IXI484 --checkpoint best`. Visual acceptance uses the previously chosen IXI484/IXI491 views, not the held-out test set.

- IXI: https://brain-development.org/ixi-dataset/ (CC BY-SA 3.0). `scripts/fetch_ixi.sh` resumes the official T1 tar in `data/cache/ixi`, validates the volumes, preserves originals in `data/raw/IXI/T1`, and writes `data/processed/IXI/t1_inventory.csv` only after a complete pass. A `t1_first_N.csv` is an archive-order development inventory, not a random cohort or split.
- ArSSR: https://github.com/iwuqing/ArSSR at `7e10fe0117efda7091d7ecda45c34a7202439642`. `third_party/ArSSR` contains the verified Python sources and upstream Readme (a source snapshot, not a Git checkout); `data/weights/ArSSR/ArSSR_ResCNN.pkl` is the verified HCP ResCNN checkpoint. See the run JSON for hashes. Preserve attribution in the paper and verify distribution permissions before packaging third-party files.
- Windows uses the existing SSH alias `4090`; no credentials in this project. Check status, choose a free card, then run from any terminal with this SSH alias:

```sh
ssh 4090 'cd /nas-data2/Chenzhh/Project/MRI_INR_SupRes && bash scripts/run4090.sh status'
ssh 4090 'cd /nas-data2/Chenzhh/Project/MRI_INR_SupRes && CUDA_VISIBLE_DEVICES=4 bash scripts/run4090.sh pilot --case IXI002-Guys-0828-T1.nii.gz'
ssh 4090 'cd /nas-data2/Chenzhh/Project/MRI_INR_SupRes && bash scripts/fetch_ixi.sh'
```

- Runtime on 4090: existing `~/miniconda3/envs/DEEPL/bin/python` (Python 3.9.23, torch 2.8.0+cu126, SciPy 1.13.1). The launcher isolates nibabel 5.2.1 and NumPy 1.26.4 under `data/cache/python39-nib`; recreate on that host with `~/miniconda3/envs/DEEPL/bin/python -m pip install --no-deps --target data/cache/python39-nib nibabel==5.2.1 numpy==1.26.4`. Do not inject this Linux cache into other platforms or Python versions.
- Pilot only: Gaussian filtering plus 2x block means, LR-derived min/max scaling, official ResCNN weights, cached encoder with chunked queries. A run stores reference, LR, trilinear, SR, preview and JSON in `data/runs/<run_id>/`. The reference-grid result is not prospective native-resolution enhancement. Pilot MAE includes background and is not the final evaluation protocol.
