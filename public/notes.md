# Different Types of Loss Functions as Metrics for Registration: 2026-05-02

## My Questions

1. What is the purpose of using the above loss functions?
2. Are they used on 2D images only?
3. Do these functions have any areas for improvement?
4. Do they assist doctors?

## My Context

I am asking this because I am also doing registration. I am using the HCP brain dataset, whose subjects serve as the moving images, with the AAL2 atlas as the reference (fixed) image. Since registering a subject to a parcellated atlas is harder, I chose to focus on a single brain region, the amygdala, and will register the subject's amygdala to the atlas's amygdala.

I was advised to work in 2D because 3D would be very difficult. So I segmented the amygdala in both images and extracted the 2D slice with the largest amygdala area using the 3dZcat command.

I am familiar with FSL, AFNI, and FreeSurfer for reading and viewing images, and have used them a little (AFNI a bit more). As expected, I am left with two binary images: the HCP subject and the AAL2 atlas. I used the nibabel library to view and process the images in Python.

My aim is to use Python for the remaining preprocessing and registration, although I am flexible about tools. In the end, I will register the subject to the atlas so that they align properly. If it works, I will use the same method on more regions, such as the whole subcortical region.

---

## Source: AI Summary (Unverified)

> AI responses may include mistakes. Verify against the references below before reusing.

Loss functions for mapping the registration of two brain MRI images generally combine image similarity metrics (how well the images align) and regularization terms (how smooth the transformation is). In deep learning, these are typically optimized as part of an unsupervised or weakly supervised framework, such as [VoxelMorph]. [1, 2, 3, 4]

### 1. Intensity-Based Similarity Losses

These losses calculate similarity directly from voxel intensities and are best for registering images of the same modality (e.g., T1 to T1) or when intensities are consistent.

- **Normalized Cross Correlation (NCC):** The most popular choice for MRI, as it is robust to relative intensity shifts, allowing it to work well when intensities are not perfectly matched.
- **Mean Squared Error (MSE) / Sum of Squared Differences (SSD):** A basic, efficient loss that minimizes the intensity difference at each voxel.
- **Mutual Information (MI) / Normalized Mutual Information (NMI):** The standard for multi-modal registration (e.g., MRI to CT or T1 to T2), measuring statistical dependence between intensities.
- **Structural Similarity Index (SSIM) Loss:** Often combined with intensity losses to preserve local structure and reduce blurring, yielding less-blurred, sharper results. [1, 3, 6, 7]

### 2. Feature-Based / Segmentation Losses

These losses use anatomical knowledge, such as segmented regions of interest (ROIs), to drive registration, which is particularly useful for inter-subject registration.

- **Dice Similarity Coefficient (DSC) Loss:** Measures the overlap between structures (e.g., grey matter, ventricles) in the fixed and warped moving image. It is often used to ensure crucial anatomical structures are correctly aligned.
- **Local Signed Distance Fields (LSDFs):** Used in dually-supervised networks to combine intensity with geometric distance information, improving voxelwise correspondence. [3, 9, 10, 11]

### 3. Regularization / Deformation Losses

To ensure the deformation field is physically plausible (not creating impossible warping), regularization terms are added.

- **Diffusion Regularization:** Penalizes the L2 norm of the displacement field's spatial gradients, favoring smooth deformation fields.
- **Bending Energy:** Penalizes the second derivatives of the deformation field, enforcing a higher level of smoothness.
- **Jacobian Determinant Loss:** Directly penalizes negative values in the determinant of the Jacobian matrix, preventing folding and ensuring topological consistency (diffeomorphic mapping). [3, 12, 13, 14, 15]

### 4. Common Combined Loss Structure

A typical deep-learning registration loss function is formulated as: [2, 16]

$$\mathcal{L}_{total} = \mathcal{L}_{sim}(F, M \circ \phi) + \lambda \mathcal{L}_{reg}(\phi)$$

Where:

- $\mathcal{L}_{sim}$ is the similarity loss (e.g., NCC or MI).
- $F$ is the Fixed Image, $M$ is the Moving Image.
- $\phi$ is the learned deformation field.
- $\mathcal{L}_{reg}$ is the regularization loss (e.g., smoothness).
- $\lambda$ balances similarity and smoothness. [1, 12]

### 5. Advanced / Task-Specific Losses

- **Symmetric (-loss):** An improved loss designed to be symmetric in the complex domain, addressing magnitude bias and improving registration accuracy.
- **Cycle Consistency Loss:** Ensures that mapping from A to B and back from B to A results in the original image, which helps prevent accumulated drift and ensures diffeomorphism. [12, 17]

---

## References

1. https://www.ncbi.nlm.nih.gov/books/NBK597490/
2. https://pmc.ncbi.nlm.nih.gov/articles/PMC8948150/
3. https://deepreg.readthedocs.io/en/latest/tutorial/registration.html
4. https://towardsdatascience.com/image-registration-for-medical-datasets-ee605ff8eb2e/
5. https://deepreg.readthedocs.io/en/latest/tutorial/registration.html
6. https://pmc.ncbi.nlm.nih.gov/articles/PMC8616775/
7. https://arxiv.org/html/2503.24121v1
8. https://arxiv.org/html/2502.11440v1
9. https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2019.00909/full
10. https://aapm.onlinelibrary.wiley.com/doi/10.1002/mp.16291
11. https://www.sciencedirect.com/science/article/pii/S1746809426006373
12. https://pmc.ncbi.nlm.nih.gov/articles/PMC13086356/
13. https://pmc.ncbi.nlm.nih.gov/articles/PMC8948150/
14. https://www.nature.com/articles/s41598-022-20589-7
15. https://www.mdpi.com/2076-3425/15/1/46
16. https://pmc.ncbi.nlm.nih.gov/articles/PMC11110381/
17. https://www.sciencedirect.com/science/article/pii/S1361841522001566


# Research Log: Atlas Registration Pipeline (Debug Session)

**Date:** 2026-08-06
**Objective for this session:** Get the subject-to-MNI registration pipeline running end-to-end (rough pass) and diagnose why the FNIRT output looked structurally off.

**Working files:**
- Subject: `100408_T1w_acpc_dc_restore_brain.nii.gz` (BET-extracted), `100408_T1w_acpc_dc_restore.nii.gz` (non-stripped, used for BET re-check)
- Target atlas: `BCI-AAL2.label.nii.gz` (long-term), `MNI152_T1_1mm_brain.nii.gz` and `MNI152_T1_2mm_brain.nii.gz` (intermediate registration targets)

---

## 1. Context / Why This Session Happened

Previously, I confirmed a coordinate-space mismatch between the HCP subject (qform_code=4, MNI-152, 0.7 mm isotropic) and BCI-AAL2 (qform_code=0, undefined space). I decided to register the subject to standard MNI152 space first (via FSL FLIRT/FNIRT) as a rough end-to-end pass, deferring the BCI-AAL2 native-space question.

---

## 2. Steps Taken, in Order

### Step 1: FLIRT (affine registration)

```bash
flirt -in 100408_T1w_acpc_dc_restore_brain.nii.gz \
      -ref MNI152_T1_1mm_brain.nii.gz \
      -out outvol -omat invol2refvol.mat -dof 12
```

**Result:** Rough alignment achieved. Visual QC in FSLeyes showed the brain positioned correctly overall, with looseness at the cerebellum and occipital pole.

**FSLeyes flagged:** "Images have different orientations/fields of view — alignment/orientation labels may be incorrect."

### Step 2: Investigated the orientation warning

Checked header diagonals:
- Subject affine diagonal: `+0.7, +0.7, +0.7`
- MNI affine diagonal: `-1, +1, +1`

→ x-axis sign flip between subject and template (common between HCP-processed data and classic FSL templates).

Verified explicitly with:

```bash
fslorient -getorient <file>
```

Results:
- Subject: `NEUROLOGICAL`
- MNI152 template: `RADIOLOGICAL`
- outvol (FLIRT output): `RADIOLOGICAL`

**Conclusion:** outvol correctly matched the reference's orientation convention. FLIRT resamples the moving image into the reference's grid/orientation during registration, so the flip was resolved correctly. **This was a false alarm, not a bug.** Orientation was ruled out as the cause of any downstream mismatch.

### Step 3: Judged FLIRT output quality

Confirmed structurally correct (brain in the right place, no missing chunks, no rotation error). Looseness at the cerebellum/occipital pole is an expected limitation of affine-only (12 DOF) registration, which cannot locally warp gyri/folds. This is the expected handoff point to deformable registration, not a bug.

### Step 4: FNIRT attempt #1 (failed)

```bash
fnirt --in=... --ref=MNI152_T1_1mm_brain.nii.gz --aff=invol2refvol.mat \
      --cout=subj2mni_warpcoef --iout=subj2mni_warped --config=T1_2_MNI152_2mm
```

**Error:** `--ref` (1 mm) and `--refmask` (2 mm, hardcoded inside the `T1_2_MNI152_2mm` config) have different dimensions.

**Root cause:** Config file mismatch. The `T1_2_MNI152_2mm` config is tuned for 2 mm and internally references a 2 mm dilated brain mask, which is incompatible with a 1 mm `--ref`.

**Fix chosen (Option A, for speed):** Switched `--ref` to `MNI152_T1_2mm_brain.nii.gz` to match the config.

**Alternative not taken:** Override `--refmask` explicitly with a 1 mm mask to preserve 1 mm precision. Deferred; revisit if higher precision is needed later (e.g., for amygdala-level work).

### Step 5: FNIRT attempt #2 (ran successfully, but output looked wrong)

Re-ran with the 2 mm ref. Completed without error.

**QC mistake made:** The first visual check used the same Red-Yellow colormap for both subj2mni_warped and the MNI template, fully opaque and stacked, which made it impossible to see real structural correspondence (it just looked like a solid blob). **Lesson: always use greyscale versus greyscale, or an outline overlay; never stack volumes in the same colormap for structural QC.**

**3D view check:** The outer cortical surface of subj2mni_warped appeared to nearly fully overlap the MNI template surface.

**Correct interpretation reached:** Near-complete outer-surface overlap is *expected* for FNIRT (deformable registration is designed to match the target shape) and is NOT itself evidence of good registration. It says nothing about internal structures (ventricles, subcortical regions). Outer-surface matching can also mask internal distortion if warp regularization forces surface fit at the cost of internal accuracy.

### Step 6: Better QC (lightbox view, corrected colormap)

Re-checked with greyscale and proper contrast. **Observation:** NOT a clean surface match; content was "leaking" beyond the expected brain boundary. I described this as a global scale/shape mismatch ("larger person on a smaller bike"), i.e., not fine local noise but a broad shape discrepancy.

**Diagnostic branching decided at this point:**
- If ventricles/subcortical structures are also misaligned → likely need an anatomy-aware loss term (Dice-based) rather than pure intensity correlation.
- If only the surface leaks and internal structures are fine → likely a brain-extraction (BET) problem upstream, not a registration/loss problem.

> **Note:** Anatomy-aware/Dice-guided losses in deformable registration are already well established in the field (e.g., weakly-supervised VoxelMorph with an auxiliary segmentation loss), so this is not a novel idea by itself. If this direction feeds into a paper, the actual contribution needs to be in *how* it is combined/weighted (e.g., NCC vs. soft Dice comparison) or a specific failure mode being addressed, not just "used a Dice term."

### Step 7: Checked BET quality (root cause found)

Overlaid `100408_T1w_acpc_dc_restore_brain` (BET output) against `100408_T1w_acpc_dc_restore` (non-stripped original), same subject/space.

**Findings:**
- Coronal view: The mask appeared shifted / not fully hugging the brain in places. Flagged but not yet confirmed with exact coordinates (verification step was in progress, deferred to next session).
- Axial view (confirmed): A clear missing region. The actual brain boundary is at approx. voxel [192, 238, 76], but the mask cuts off around [162, 234, 76]. This is an asymmetric ~5–10 voxel clipping gap in the extraction, most visible in a superior/frontal axial slice.

**Conclusion, root cause identified:** BET clipped real brain tissue asymmetrically. This:
1. Biases FLIRT's affine estimation (the correlation-ratio cost function optimizes over an artificially incomplete brain shape).
2. Causes FNIRT's warp field to distort while trying to reconcile the artificial "hole" against full MNI tissue.

**This means:** The surface leak / scale mismatch observed in Step 6 may be partly or wholly an artifact of bad BET, not a genuine registration/loss-function problem. Any loss-function design work done on top of this input would be built on a confounded foundation.

---

## 3. Decision / Next Action (not yet executed as of this log)

Re-run BET with a relaxed threshold and robust centering:

```bash
bet 100408_T1w_acpc_dc_restore.nii.gz 100408_T1w_acpc_dc_restore_brain_v2 -f 0.3 -R
```

- `-f 0.3` (down from the default 0.5): less aggressive stripping, which reduces the risk of clipping real cortex.
- `-R`: robust brain-center iteration, which addresses asymmetric extraction errors.

**Then repeat:** visual QC on the new BET output → re-run FLIRT → re-run FNIRT → re-QC (ventricle-level, greyscale vs. greyscale, proper landmark check) before drawing any conclusions relevant to loss-function design.

---

## 4. Key Lessons for Future Me

1. An FSLeyes orientation warning is not automatically a bug. Verify with `fslorient -getorient` before assuming a problem.
2. Affine (FLIRT) leaving edges/folds imperfect is expected, not a failure. That is FNIRT's job.
3. FNIRT config files have baked-in resolution assumptions (e.g., refmask). A mismatched `--ref` resolution will throw a dimension error, so match the config and ref resolution, or override refmask explicitly.
4. Never QC two volumes stacked in the same colormap at full opacity; I cannot see real structural correspondence that way. Use greyscale/outline comparison and zoom into landmarks (ventricles, subcortical structures), not just the outer brain shape.
5. Good outer-surface overlap after FNIRT is expected behavior, not proof of good registration. Always check internal structures separately.
6. Always sanity-check BET (extraction) quality independently before trusting anything downstream (affine or warp results). A biased or clipped brain mask can masquerade as a "registration problem" or "loss function problem" when the real issue is upstream.
7. General workflow habit that worked well: rough pass first ("even roughly," per plan) → diagnose visually → verify the diagnosis with exact coordinates/tools rather than eyeballing → only then decide on fixes. Don't jump to advanced work (custom loss function) before confirming the pipeline foundation (extraction + registration) is clean.

## 17-08-26

Issues while registering subject image on HO subcortical atlas using NCC loss as script; NCC-with-brain-dataset.ipynb:
I plotted moving, fixed and warped images too. Refer to NCC-with-brain-dataset.ipynb. 

Errors faced are written in error logs.md

# 2026-08-18

## Question

1. Do I need a binary moving image and a fixed label-atlas image for registration using the NCC loss function?

## Answer

**No.**

NCC assumes both images carry continuous, correlated intensity variation: it measures the linear correlation of graded intensity patterns. Binarizing either side throws away exactly the information NCC needs to work. A binary mask has near-zero internal variance, so the loss surface flattens and gradients become uninformative or noisy (which is part of why my earlier run plateaued fast at a mediocre 0.628).

For label-atlas ↔ T1 registration specifically, don't force NCC at all:
- **Mutual information (MI):** handles differing intensity distributions/modalities natively; the standard choice for label-to-intensity or multimodal registration.
- **Dice loss:** if I want to keep it label-based, warp the label map and compare it against a segmentation of the T1 (not the raw T1), using Dice on region overlap.

Binary-vs-continuous NCC, like I ran, is fine only as a diagnostic to *show* the failure mode, not as my actual registration loss.

## My Notes

Honestly, this is weird. I thought `run_first_all` did registration in MNI space, but I have now learned that it does registration in native space. I need to review it again. I will do that, but first I want to emphasize that I am deeply confused about the preprocessing of the moving and fixed images.

I managed to understand the NCC loss problem, but I am still not satisfied. I have now run with the Dice score and, literally, it is not informative at all. What is the real issue? I need to figure it out.

**I need my moving and fixed images in binary format so that I can calculate Dice loss on them. Once that Dice loss is calculated, I can enhance it. But before I can enhance it, I need to find its loophole.**

## Next Action

Drop everything, just create a deformation field and visualize it. Do all prerequisites before that.


# 2026-08-19

### Affine → Deformable (D_v) Transition

## Context
Extending the existing `theta`-based 3D affine registration pipeline
(HCP subject → Harvard-Oxford cortical atlas) toward a nonlinear stage
using a per-voxel deformation field D_v.

## Concept fixes

- **`theta` is not an angle.** It's the 3×4 affine matrix itself; `affine_grid`
  uses it to build a sampling grid directly. There's no hidden deformation
  field inside an affine — D_v is the generalization: one independent
  (dx, dy, dz) per voxel instead of 12 global parameters. This is *why*
  folding is possible with D_v and impossible with `theta`.
- **`det(J)` semantics clarified.** det(J) = 1 → local volume exactly
  preserved. Any positive value is a legal (if compressive/expansive)
  transform. det(J) ≤ 0 is the actual failure signal: 0 = neighborhood
  crushed flat, negative = orientation flipped (fold). Penalty should
  target the sign crossing (`relu(-det(J))`), not push det(J) toward 1.
- **Diffusion regularizer ≠ Jacobian penalty.** The pasted regularizer
  (`regularize_loss_3d`) penalizes squared first-derivatives of flow —
  discourages jitter, does nothing to guarantee non-folding. JD penalty
  targets folding directly. Decision: run both terms together
  (`lambda_smooth`, `lambda_jd`), not one or the other.
- **Binarized atlas issue still open.** `HarvardOxford-cort-maxprob` is a
  discrete multi-region label map; thresholding at `>0` collapses it to a
  brain-mask silhouette. Dice on this measures mask overlap, not regional
  anatomical alignment. Flagged as unresolved — needs a decision (per-class
  Dice via one-hot, or switch fixed/moving to intensity images with NCC/MI)
  before D_v results can be trusted anatomically, not just topologically.

## Actions taken

- Patched affine script (`affine_flagged.py`):
  - Documented binarization tradeoff inline (kept binary masks for the
    low-DOF affine warm-start; flagged as insufficient for D_v).
  - Made `grid_sample(mode='bilinear')` explicit with a comment — needed
    for gradient flow through binarized masks; switching to `nearest`
    breaks backprop.
  - Left a regularizer stub at the seam where `theta` hands off to D_v.
- Wrote stage-2 deformable training loop (`deformable_stage2.py`):
  - Direct per-subject optimization of `flow` (B, 3, D, H, W), not
    network-predicted — consistent with how `theta` was optimized.
  - Loss = Dice + `lambda_smooth` × diffusion term + `lambda_jd` × JD penalty.
  - Added a fold-count diagnostic (`det(J) <= 0` voxel count/percentage)
    as the real signal to watch, separate from the Dice curve.
  - `moving_stage2 = warped_final.detach()` — deformable stage does not
    backprop into `theta`; affine is frozen going into stage 2.

## Open items / next actions

1. **Resolve binarized-atlas question** before trusting any D_v result —
   decide per-class Dice vs. intensity-based NCC/MI registration.
2. **Confirm whether `theta` stage is doing real work post-FLIRT.** FLIRT
   already puts the subject into MNI152 space; `theta` may be a legitimate
   residual-error refinement (if FLIRT's cost function leaves systematic
   error Dice can mop up) or dead scaffolding. Needs a decision, not an
   assumption — check FLIRT's residual alignment error empirically before
   deciding whether to keep this stage.
3. **Tune `lambda_smooth` / `lambda_jd`.** Current values (1.0 each) are
   placeholders — Dice is bounded [0,1], regularizer magnitudes are not
   naturally on that scale. Expect first-run retuning by an order of
   magnitude.
4. **Flow-unit convention flagged for future-proofing.** `flow` is currently
   kept in normalized [-1,1] grid-coordinate units to add directly to
   `identity_grid`. If this later moves to a network predicting voxel-unit
   flow (VoxelMorph-style), rescaling must be added or smoothness weighting
   will be silently wrong.

**Files**
- `affine_flagged.py`
- `deformable_stage2.py`



# To add in website (brain_site):

**Red heering:**

**Does `qform_code` need to match between fixed and moving?** 

No. It's a red herring as a *requirement*. The registration algorithm doesn't read the code at all — it reads whichever affine (qform or sform) is flagged as valid, converts voxels to world mm, and optimizes on that. Two images with completely different `qform_code` values can register just fine, as long as each image's affine correctly describes its own physical geometry. What actually matters is that both affines are *accurate*, not that the codes *match*.

**Here's the actual must-have list before registration:**

**1. Each image's affine must accurately describe its own physical geometry** (voxel size, orientation, origin) — I already derived this one.

**2. Consistent orientation convention (no unresolved handedness flips).** If one image's affine encodes a left-right flip relative to the other (determinant sign mismatch) and the algorithm isn't told, it'll happily register left amygdala to right amygdala and call it optimal. This is the single most common silent-failure mode in neuroimaging pipelines — `fslreorient2std` exists specifically because of this.

**3. Overlapping physical field of view.** The affines need to place the two images so their real-world coordinates actually overlap in space. If Ir atlas covers a 250mm brain volume, and Ir subject's affine origin is off by 100mm (a real, uncorrected offset — not just a difference in convention), there's nothing to optimize against; gradient descent will wander or converge to nonsense.

**4. Comparable/known intensity or label semantics for whatever similarity metric I'm using.** Not geometry, but still a "must-have" — NCC assumes intensity correlation is meaningful between the two images; soft Dice assumes the labels being compared refer to the same anatomical categories. This isn't a header property, it's a *content* assumption baked into Ir loss.

**5. Voxel spacing being known and handled (not necessarily identical).** They don't need matching resolution — but the algorithm/framework must actually resample or account for anisotropic spacing when computing gradients/interpolation, or Ir displacement field's step size becomes physically meaningless in one axis vs another. This is directly relevant to I: `BCI-AAL2-reorient` is 0.8×0.54×0.54mm anisotropic, subject data isn't necessarily the same.

**Thalamus:**
- Larger, more symmetric, clearer MRI contrast boundaries
- Well separated from surrounding structures
- Multiple high-quality manual segmentation datasets exist (AHEAD, THALAMUS-specific atlases)
- Deformation is relatively predictable across subjects

**Amygdala:**
- Smaller (~1.5-2cm), irregular shape
- Sits adjacent to hippocampus with ambiguous boundary on T1 MRI
- Intensity contrast with surrounding tissue is poor — gradient-based loss will struggle here precisely because the boundary is fuzzy
- Much harder to validate visually

So here's the tension with my gradient-based loss idea — the amygdala's boundary is exactly where gradient signals are weakest on standard T1 MRI.

# Syn Implementation Working:

**"SyN takes `--in` as MNI, `--ref` as FIRST output label masks"** — wrong on both counts.

1. SyN's inputs are the **intensity images**, not FIRST's label masks at all. Look back at your actual `SyN.sh` script: `-f "${REF_1MM}"` (fixed = MNI152 T1w template) and `-m "${MOVING_IMG}"` (moving = the subject's own T1w brain image). FIRST never enters SyN's command at all.
2. FIRST segmentation and SyN registration are **two completely independent processes**, run separately, both starting from the *same* native T1w image, but doing different things to it: FIRST segments structures within that native-space image (no registration involved), while SyN registers that native-space image onto the MNI template (no segmentation involved). Neither one feeds into the other at the point they're run.

**"FIRST output is registered on HO atlas"** — not quite either. FIRST's output (native-space labels) doesn't get "registered" in a fresh sense — it gets **warped using the transform SyN already computed** (the `0GenericAffine.mat` + `1Warp.nii.gz` files from the T1w-to-T1w registration), via a separate tool called `antsApplyTransforms`. That's applying an existing transform to a new image, not computing a new registration.

**The corrected full flow:**

1. `run_first_all` on the subject's native T1w → native-space FIRST label masks. *(independent step)*
2. `antsRegistrationSyNQuick.sh`: fixed = MNI T1w template, moving = the same subject's native T1w → produces a transform (`0GenericAffine.mat` + `1Warp.nii.gz`). *(independent step, uses intensity images only, no labels involved)*
3. `antsApplyTransforms`, using the transform from step 2, warps the native FIRST labels from step 1 into MNI space → `{subject}_FIRSTseg_in_MNI.nii.gz`. *(this is where the two independent steps finally meet)*
4. Dice is computed between that warped-into-MNI subject label map (step 3) and the Harvard-Oxford atlas — two label maps, both now sitting in the same MNI space, compared voxel-for-voxel.

The key correction to hold onto: **SyN never sees a label mask, ever.** It only ever registers intensity images. Labels only get pulled into MNI space *after* SyN is done, by reusing its already-computed transform on a different image.

**Question**

In step 3: antsApplyTransforms, what is the output when this is applied (FIRST labels over MNI template): integer values or intensity values? 
Because I think that label masks are scattered and changed into intensities when registered over a template; after all its the template values are being registered on.
**Integer values — exactly the original label IDs (10, 11, 12, 13, 17, 18, 26, 49...), never touched or blended.**

**the MNI template's own intensity values never enter the output at all.** The template is only used as a **spatial reference grid** — its role in `antsApplyTransforms -r ${REF_1MM}` is purely to tell the tool "resample onto this image's dimensions, voxel spacing, and origin." It is not a source of pixel values that get mixed into the result. The actual pixel values being moved are entirely FIRST's own label IDs (`-i` = the label image).

**This is exactly why we specified `-n NearestNeighbor` in the script**, and why that flag isn't optional for label data. Here's the mechanism: for every voxel in the new MNI-space grid, `antsApplyTransforms` asks "using the inverse of the computed deformation, where in the *original native-space label image* does this point come from?" and then samples a value from that original image at that back-mapped location.

- **NearestNeighbor**: picks the value of the single closest voxel in the original label image — always one of the original integers, never anything in between. This is mandatory for labels.
- **Linear/spline (what you'd use for the T1w intensity image itself)**: would *average* neighboring voxels' values — fine for continuous intensity data, but catastrophic for labels, since averaging label `17` (hippocampus) and `18` (amygdala) at a boundary voxel gives you `17.5`, a meaningless value that isn't any real structure.

So the "scattering into intensities" I was picturing would only happen if I'd (wrongly) used linear/spline interpolation on the label file. Since the script explicitly forces NearestNeighbor for exactly this reason, the output stays cleanly integer-valued, and my earlier check confirming `[0, 17, 18]` in the unique-values output is proof this worked correctly — real, discrete label IDs, not blended intensities.


# Important point to consider 2026-09-15🕥:

Think it through: if your end goal is "develop a registration algorithm that performs optimally," you still need a way to *measure* optimal, and that measurement still runs into the same population-mismatch problem. If you evaluate registration quality against a template built from a different population, you can't cleanly tell whether registration error is coming from your algorithm being suboptimal or from the template being a bad match for your cohort's anatomy. That confound doesn't disappear just because your aim got bigger — it actually threatens a wider set of your conclusions now, since you're not just measuring one narrow thing (individual variability) anymore, you're measuring the overall quality of the algorithm itself.

So — genuine question, not rhetorical, because "optimum" is carrying a lot of unstated weight right now: **optimal by what criterion, specifically?** Because these pull in different directions and you'll need to pick a primary one before you can even define your loss function:

- **Accuracy** — best anatomical correspondence (Dice on structures, minimal landmark error)
- **Regularity/plausibility** — smooth, physically realistic deformation (no folding, sensible Jacobian statistics) even if it costs some raw accuracy
- **Robustness** — consistent performance across atypical or outlier anatomy, not just average-case
- **Efficiency** — usable at clinical/production speed, not just accurate in an overnight batch job
- **Generalizability** — works across scanners/populations/protocols beyond just HCP-healthy-adult data

You clearly care about robustness on individual variability — that came through clearly in every prior message. But "develop an optimum registration algorithm" as a standalone goal could mean any of the above, or some tradeoff between them, and each choice changes what your loss function should even be optimizing for. Which of these is actually your primary axis, with the others as secondary constraints — and is "handles anatomical individuality well" one of several equal goals?

# Skeptical About the Approach: 2026-09-17

## TL;DR

- The pipeline is clear now: FLIRT/FNIRT/FIRST come first, and the affine + deformable stages in `stages.py` are a separate registration, not a repeat.
- Stage 3 is for registration (refinement), not for measuring how accurate FLIRT/FNIRT/FIRST are.
- Two concerns remain: I am validating an intensity-based idea on binary masks, and the optimization is per-subject, so one subject's Dice curve tells me almost nothing.
- Decision: change the loss function first (tomorrow).

---

## 1. Where the Confusion Started

I was confused about my pipeline. I had already run FLIRT, FNIRT, and FIRST, so did I need to run the affine stage again in my `stages.py` script?

I cleared this up: FLIRT and FNIRT work with `--in` as the T1w and `--ref` as MNI152. The affine and deformable stages are a different registration, between the segmentation and the Harvard-Oxford (HO) atlas, so there is no redundancy.

## 2. The Pipeline, Step by Step

1. FLIRT + FNIRT warped the raw T1w into MNI space → `FINAL_OUT`.
2. `run_first_all` segmented *that already-normalized volume* → `CORR_FILE`.
3. `main.py` then runs its own affine + deformable registration between `CORR_FILE` (a segmentation already sitting in roughly MNI space) and the HO atlas label.

So Stage 3 is mask-to-mask registration on top of an already-normalized structure, not T1w-to-atlas. That raises the real question I need answered before this makes sense as an experiment.

## 3. What Is Stage 3 For: Refinement or Measurement?

There are two possible readings:

1. **Refinement.** I am trying to *further align* the segmentation to atlas geometry (e.g., atlas-based label correction). This is legitimate, so keep going.
2. **Measurement.** I am using the resulting Dice score to *evaluate how good my FLIRT/FNIRT/FIRST segmentation already is*. This would be circular: I warp the label to match the atlas and then measure how well it matches the atlas, so of course it looks great. The Dice number would tell me about the deformable model's capacity to fold a mask onto a template, not about the segmentation's actual anatomical accuracy.

**Answer:** It is definitely not 2. All I am trying to do is registration. The `CORR_FILE` is my ROI-scoped test case, not a self-referential accuracy check. Using the amygdala as a proxy for the whole brain is a standard move: it is a smaller, well-defined subcortical structure and tractable to iterate on, before I burn a week optimizing 182×218×182 voxels. Fine strategy.

This matters because my `lambda_smooth`/`lambda_jd` sweep means something completely different under each reading.

## 4. Two Concerns That Remain

These matter more than the affine/deform ordering did.

### 4.1 I am validating an intensity-based idea on binary masks

My stated goal is a deformable registration algorithm for T1w images. But `main.py` registers the *FIRST-derived segmentation mask* to the *HO atlas label mask*, and both are binary.

Mask-to-mask registration with a Dice loss is a fundamentally easier problem than intensity-to-intensity registration. There is no noise, no contrast variation, no ambiguous boundaries, and no need for a similarity metric that tolerates real image statistics (NCC, MI, etc.). A `lambda_smooth`/`lambda_jd` combination that produces a beautiful Dice score warping one clean binary blob onto another does not obviously transfer to warping raw T1w intensities, where the "structure" is not a crisp binary boundary.

So is the ROI experiment meant to validate the *regularization scheme* only (smoothness/Jacobian penalty behavior), independent of the similarity metric? If so, I must say that explicitly in my thesis methodology. Otherwise a reviewer will ask exactly this question, and "it worked on masks" will not be a satisfying answer for "it will work on T1w intensities."

On top of that, Dice between two binary masks is about as vanilla as a loss gets. (Yes, I am calling out my own laziness.)

### 4.2 This is per-subject instance optimization, not a learned model

`run_affine_stage` and `run_deformable_stage` optimize `theta`/`flow` fresh for each subject via gradient descent with early stopping. That is classical energy-minimization registration (ANTs/SyN-style), not a network trained across subjects that generalizes to unseen data. Nothing is wrong with that as a research direction, but it changes what "the algorithm" I am modifying actually is. I am not learning weights that generalize; I am tuning `lambda_smooth`/`lambda_jd` as *global hyperparameters* that need to work well across many different subjects' optimizations, each solved independently.

This has a practical consequence for the experiment design. A single subject's Dice curve for one `(lambda_smooth, lambda_jd)` pair tells me almost nothing. I need the same lambda grid run across a decent chunk of my HCP cohort, and then I need to look at the *distribution* of final Dice and folded-voxel % per lambda combination, because the combination that wins on one amygdala might fold voxels on another.

## 5. Decision

I decided to first and foremost change the loss function. That is what I will do tomorrow.

---
 SyN implementation: 2026-09-17

```bash
python eval_syn_dice_jacobian.py
--syn_out_dir /home/sys03/Sanju/PARA/1.Projects/2.Brain/outputs/syn_pilot
--first_dir /home/sys03/Sanju/PARA/1.Projects/2.Brain/pre-processing/first_b/first_dir
--first_suffix "_all_fast_firstseg.nii.gz"
--ho_atlas /home/sys03/fsl/HarvardOxford/HarvardOxford-sub-maxprob-thr25-1mm.nii.gz
--ref_image /home/sys03/Sanju/PARA/Datasets/2.Brain/MNI152_T1_1mm_brain.nii.gz
--subjects 100307 100408 101107 101309 101915 103111 103414 103818 105014 105115
--out_csv syn_pilot_eval.csv
```
**Measuring the quantitative performance of SyN implementation**
Good — the fix worked, and this data is trustworthy now. Here's the full breakdown, written the way you'd want it framed for your results.

## Jacobian determinant results

| Subject | Mean Jacobian | Std | Folding % |
|---|---|---|---|
| All 10 subjects | 1.0000 | 0.137–0.162 | **0.000%** |

**This is a clean, good result.** Mean raw Jacobian determinant ≈ 1.0 across every subject means the deformation is, on average, neither expanding nor compressing volume — locally it varies (std ~0.14–0.16, some regions compress, some expand, which is expected and healthy), but nothing catastrophic. **Zero folding across all 10 subjects** confirms the deformation stayed a valid diffeomorphism everywhere — no region where the transform turned itself inside out. This is exactly what a properly-behaving SyN registration should produce, and it directly confirms the earlier alarming "60% folding" figure was purely the `doLogJacobian` scripting bug, not a real property of your registrations. Good news to report plainly: **SyN produced anatomically valid, non-folding deformations on this pilot cohort.**

## Dice overlap results (mean ± population std across 10 subjects, min–max range)

| Structure | Mean Dice | Std | Min–Max |
|---|---|---|---|
| L-Putamen | **0.886** | 0.019 | 0.858–0.925 |
| R-Putamen | **0.889** | 0.009 | 0.875–0.906 |
| R-Hippocampus | 0.798 | 0.031 | 0.734–0.828 |
| L-Pallidum | 0.770 | 0.063 | 0.671–0.862 |
| R-Pallidum | 0.770 | 0.059 | 0.649–0.843 |
| L-Hippocampus | 0.787 | 0.044 | 0.679–0.836 |
| R-Thalamus | 0.750 | 0.050 | 0.650–0.819 |
| L-Caudate | 0.751 | 0.060 | 0.617–0.815 |
| L-Thalamus | 0.743 | 0.035 | 0.677–0.791 |
| R-Caudate | 0.720 | 0.036 | 0.656–0.771 |
| L-Accumbens | 0.733 | 0.045 | 0.627–0.793 |
| R-Accumbens | 0.709 | 0.084 | 0.483–0.768 |
| L-Amygdala | 0.639 | 0.042 | 0.556–0.696 |
| **R-Amygdala** | **0.569** | **0.133** | **0.284–0.680** |

**Three things worth writing into your results section, in order of importance:**

1. **Putamen is the ceiling, amygdala is the floor — and this is a known, structural pattern, not a pipeline flaw.** Larger structures with strong intensity contrast against surrounding tissue (putamen) register far more reliably than small structures with low boundary contrast (amygdala). This is consistent with published literature on classical registration performance and gives your results external validity — you're not seeing an artifact of your setup, you're seeing SyN's well-documented weak point.

2. **R-Amygdala has by far the highest variance (std 0.133) and the widest range (0.284–0.680) of any structure** — nearly double the spread of any other region. That's your strongest quantitative evidence, right now, for the core thesis: population-level registration is least reliable, and most *individually variable*, precisely at the small, low-contrast structures. This is exactly the kind of finding your loss function design should target.

3. **Subject 100307's R-Amygdala (0.284) is the single lowest score in the entire dataset**, and you already visually confirmed it's a real anatomical mismatch (oversized/malformed relative to the atlas), not a labeling bug. Worth explicitly flagging this subject as your first documented "individual variability" case study — you have qualitative (FSLeyes) and quantitative (Dice) evidence pointing the same direction, which is a clean example to carry into your writeup.

**One honest caveat to include, not omit:** this Dice measures agreement against a *population atlas*, not subject-specific ground truth — so a low score conflates two possible things: real registration failure, or a genuinely atypical subject whose true anatomy differs from the atlas. You haven't yet separated those two explanations for 100307 (native-space FIRST inspection is still pending from earlier), so state this as "warrants further investigation," not as a confirmed SyN failure, until that check is done.

# Registration Concepts - 2026-09-18
## Topic: Why `loss_smooth` exists, and how Dice loss actually deforms a field

---

### Q1. Isn't `lambda_smooth * loss_smooth` just there to make the deformation field look nicer?

No. That's the trap. It *does* smooth the field, but that's a side effect, not the reason it exists.

Dice loss alone is dangerously under-constrained. It only judges the *end result* — voxel overlap — and has zero opinion about what the displacement field does in between labeled structures. There are infinitely many wild, jagged, discontinuous fields that all achieve the same Dice score. Without a smoothness penalty, gradient descent has no reason to prefer the physically sane one over the chaotic one — it'll happily exploit noise if it nudges Dice up by 0.001.

---

### Q2. Why does it have to be penalized *during* training instead of just Gaussian-blurring the output field afterward?

Because `loss_smooth` sits in the same computational graph as `loss_dice`. It's differentiable (spatial gradient = neighbor-voxel differences), so every `.backward()` call sends smoothness gradients into the network's weights *at the same time* as accuracy gradients. The two objectives are negotiated jointly, step by step.

Post-hoc Gaussian blur can't do that negotiation. It's a fixed, uniform operation — it can't tell "this region is jagged because of noise" from "this region is jagged because there's a genuinely sharp anatomical boundary here." It blurs both, degrading Ir hard-won accuracy along with fixing the bad parts. Training-time smoothness finds a field that's *jointly* accurate and smooth as one coherent solution.

---

### Q3. What's the actual physical risk if `loss_smooth` weren't there?

**Folding.** Real brain tissue deforms continuously — it doesn't tear or fold onto itself. A jagged, unconstrained field can produce a negative Jacobian determinant, i.e., physically impossible self-intersecting tissue. Blur can reduce jaggedness cosmetically but can't reliably undo folding once it's baked into the field.

This is also why `loss_jd` exists as a *separate* term from `loss_smooth`:
- `loss_smooth` (diffusion reg, `‖∇u‖²`) — generic, discourages large gradients everywhere.
- `loss_jd` — surgical, specifically penalizes non-positive Jacobian determinants (folding/invertibility violations).

They'm complementary: smoothness shapes the general behavior of the field; the Jacobian penalty guards against the one specific pathology smoothness doesn't guarantee against.

---

### Q4. Dice score is just a count of voxel overlap. How can something so "discrete" possibly produce a usable gradient to deform a field?

It can't — and that's the key insight. **The `dice_loss` used during optimization is not the same object as the discrete Dice *score* I'd report at evaluation time.**

- Discrete/hard Dice: threshold to clean 0/1 masks, count exact voxel matches. Flat almost everywhere, zero gradient, useless for backprop.
- Soft/continuous Dice (what's actually in the loss):
  ```
  soft_dice = 2 * sum(fixed * warped) / (sum(fixed) + sum(warped) + eps)
  loss_dice = 1 - soft_dice
  ```
  Here `warped` contains continuous, non-binary values (0.73, 0.2, 0.91...) — not clean 0s and 1s. That continuity is what makes `sum(fixed * warped)` a smooth function of `flow`, all the way through the chain.

---

### Q5. Where does that continuity in `warped` actually come from?

`F.grid_sample(..., mode="bilinear")`. This is not a stylistic choice — it's load-bearing.

- `mode="nearest"` → `warped` is a **step function** of the sampling coordinate. Nudge the grid a hair, the sampled value either doesn't change at all, or jumps discontinuously 0→1 at a voxel boundary. Derivative = zero almost everywhere, undefined at the jumps.
- `mode="bilinear"` → `warped` becomes a **continuous, piecewise-linear function** of the sampling grid. `d(warped)/d(grid)` is real, well-defined, and equal to the interpolation weights — which shift smoothly as `grid` moves.

Without bilinear sampling, `flow.backward()` would hand Adam a gradient of essentially zero and the whole optimization would be dead on arrival — `flow` would never move from `torch.zeros(...)`.

The full differentiable chain:
```
loss_dice → warped → grid → flow_chlast → flow
```

---

### Q6. At iteration 0, `flow = 0` and `grid = identity_grid`, so `warped = moving_stage2` unchanged. Where does the *first* nonzero gradient even come from?

`d(warped)/d(grid)`, via bilinear interpolation, equals **the local spatial gradient (slope) of `moving_stage2` itself** — how fast intensity changes as I move through space at that point.

- A voxel deep inside the hippocampus blob (surrounded by 1s): nudge the sampling coordinate any direction, the interpolated value doesn't change. Local slope = 0. **No gradient.**
- A voxel deep in the background (surrounded by 0s): same story. **No gradient.**
- A voxel sitting right on the boundary, transitioning 1→0: nudge the coordinate, the sampled value *does* change. **Nonzero gradient.**

**Only boundary voxels contribute a nonzero term to `d(loss_dice)/d(flow)` at iteration 0.**

---

### Q7. So Dice loss only ever pushes the boundary. Why doesn't the interior of the mask just stay frozen at zero forever?

Because `loss_smooth` penalizes *differences between neighboring flow vectors*. Once boundary voxels start moving under Dice's pull, the smoothness term drags their immediate neighbors along too, to avoid a sharp discontinuity between them. That effect propagates inward, iteration by iteration, like a wave spreading from the edge toward the interior.

**The boundary is the engine. Smoothness is the transmission that carries the motion into the interior.**

---

### Q8. So, in one sentence — what is deformable registration actually doing, mechanistically?

Dice loss only ever directly pushes voxels sitting on mask boundaries (because that's the only place `moving_stage2` has nonzero spatial gradient); the interior deforms coherently *only* because `lambda_smooth` forces neighboring displacement vectors to agree with each other, propagating boundary motion inward over iterations. Registration is 500 iterations of "nudge each voxel's displacement to increase soft, continuous overlap a little more," with smoothness turning boundary-only signal into a physically coherent, whole-field deformation — and `loss_jd` standing guard against the one pathology (folding) that smoothness alone doesn't prevent.

## Concerns: 
 1. **As per pre-requisites, there are some actions needed to be taken such as:** Make sure to make both images in same pixel values- 0.7 ams 0.7 rather than 1.0 and 0.7 mm
 2. If they are in same physical space
 3. qform are same?
 4. Is dice loss the correct metric?

---



---


# 2026-09-19

Potential pitfalls relevant to my approach (from the literature) [from consensus](https://consensus.app/search/brain-amygdala-registration-loss-functions/pCbhz2aFSkKMT00gHoZU_Q/)
Working in 2D only: Registration frameworks for brain MRI are typically 3D because true anatomical correspondence is volumetric; 2D slice-based registration can misrepresent through-plane anatomy or be sensitive to which slice was chosen 113416+1 MORE. This might limit how well results generalize when I move to “whole subcortical regions,” which are inherently 3D 13101415.
Small, variable amygdala: Atlases and segmentation pipelines report that amygdala is one of the more difficult subcortical structures to segment/register accurately, with lower Dice scores due to variability and intensity similarity to surrounding tissue 1310. Focusing on a single 2D slice of amygdala may make optimization easier computationally, but it also removes valuable 3D context that helps constrain the transformation in atlas-based frameworks 131014.
Label-only supervision and edge bias: Dually/weakly supervised methods using segmentation alone show that label-based losses (e.g., Dice) can cause deformations to concentrate at edges and may reduce plausibility; hence LSDF or additional geometric/regularization terms are introduced 69. With pure binary masks, I may face similar edge-driven behavior unless smoothness penalties are used.
Atlas bias and registration quality: Multi-atlas frameworks and atlas pipelines emphasize the impact of atlas choice and registration quality; they often require automated quality assessment (e.g., via ventricle overlap) to filter poor registrations 13141517. In Ir case, if the AAL2 atlas amygdala shape or orientation differs substantially from HCP subjects, 2D registration with only amygdala masks might produce misaligned yet high-overlap solutions without preserving correct relative positioning in full-brain context.

## Conclusion:

The loss functions I listed define how well two brain MRIs are aligned and how physically plausible the deformation is, and they are central to modern 3D registration and atlas-based segmentation pipelines. They operate on both 2D and 3D data, though most neuroimaging work is volumetric. Current research highlights limitations in balancing accuracy vs deformation plausibility, handling multi-modal data, and avoiding edge-driven artifacts when using label-only losses, driving new methods such as LSDFs and advanced diffeomorphic penalties. In Ir amygdala-focused registration, a label-based similarity term (e.g., Dice on binary masks) plus a smoothness regularizer matches what these studies use, and such a loss is required if I implement Ir own optimization or deep-learning approach in Python. However, doing registration on 2D slices and on a small, variable structure like the amygdala can be challenging and may not generalize directly to whole subcortical regions, where fully 3D, atlas-based methods with carefully chosen losses and regularization are typically preferred

**SynthSeg gives I parcellations without registration. But SynthSeg itself was trained on MNI-space data. Does that introduce a bias into Ir "independent" ground truth, and how would I detect or correct for it?**

# 2026-09-24

**Poke #1:** CC vs. symmetry are two independent axis. ANTs' CC (cross-correlation) is a *similarity metric* choice — it happens to be the default for SyN because it's robust to local intensity drift between two T1s of the same modality (way more forgiving than raw intensity matching). But ANTs isn't married to CC — one can run SyN with mutual information for multi-modal work, or mean-squares. So "ANTs uses CC" is really "ANTs *usually* uses CC for intra-modal registration, and could use something else." Different claim.

**Poke #2:** "Symmetric" describes the *transformation model*, not the cost function. Consider this: if I'm registering image A to image B, what problem does asymmetry actually cause? Why would anyone care whether the warp is "biased" toward one image?

FNIRT parameterizes the deformation as a **cubic B-spline free-form deformation (FFD)** over a grid of control points, and optimizes those control-point displacements via Gauss-Newton against SSD, with bending-energy regularization to keep it smooth. Nothing in that formulation *guarantees* the warp is invertible — we can get folding voxels if your regularization weight is too soft.

ANTs SyN, by contrast, isn't fitting spline coefficients — it's integrating a **time-varying velocity field** (a greedy simplification of LDDMM) whose flow, by construction, produces a diffeomorphism: smooth, invertible, differentiable both ways.

**Anyway, what do you think? why does asymmetry matter?** 
Asymmetry isn't a directional problem, it's a bias problem. If you warp only A→B, every interpolation artifact, every geometric approximation error introduced by resampling, gets dumped entirely onto A. B sits there untouched, "privileged," acting as ground truth. Now flip it — register B→A instead — you get a different answer, and it won't be the exact inverse of the first warp. That's the actual crime: [inverse inconsistency](https://psychiatry.ucsd.edu/research/programs-centers/snl/_files/ants2.pdf). Same two images, same "correct" answer conceptually, but your registration gives you two different stories depending on which one you called "moving" and which you called "fixed." In group studies (which is basically what registration-heavy thesis work lives on) that's a silent source of bias nobody talks about at conferences because it's embarrassing.
Close, but that's a description dressed up as an explanation — "moving in all directions" tells me nothing about *why* that's better than moving in one direction really well. Let me push back properly.

SyN's fix: instead of estimating one warp φ: A→B, it estimates **two half-warps** — φ₁ takes A halfway to some abstract "mid-space," φ₂ takes B halfway to the same mid-space — and optimizes them *jointly* so the deformation cost is split symmetrically. Compose φ₁ with φ₂⁻¹ and you get A→B; compose the other way and you get B→A, and they're exact inverses of each other by construction. Nobody's image bears more resampling damage than the other. That's what "symmetric" buys you — not "movement in all directions," but *fairness between the two images plus mathematical inverse-consistency*.

| | FNIRT | ANTs SyN |
|---|---|---|
| Deformation model | Cubic B-spline FFD over control-point grid | Time-varying velocity field, integrated via geodesic flow |
| Guarantees diffeomorphism? | No — can fold if under-regularized | Yes, by construction |
| Symmetric? | No | Yes (two half-warps to mid-space) |
| Default metric | SSD | CC (configurable) |
| Optimization | Gauss-Newton on spline coefficients | Gradient descent on velocity fields, multi-resolution |
| Regularization | Bending energy | Implicit smoothness from velocity field integration + Gaussian smoothing of updates |

**Concept recap**
1. [FNIRT](https://www.fmrib.ox.ac.uk/datasets/techrep/tr07ja2/tr07ja2.pdf): single-direction FFD, B-spline control grid, Gauss-Newton on SSD, bending-energy penalty.
2. SyN: symmetric, diffeomorphic, greedy LDDMM approximation, time-varying velocity fields integrated to guarantee invertibility, CC (usually) as the metric.
# 2026-09-30

**Obsevations from today's experiments.** 
1. one very important thing is... before comparing any two approaches, freeze the metrics. For ex: If I am claiming ANTS is performing better that FNIRT, there must be similar scales we are measuring. Turns out, I was doing it somehow wrong. So, after so many hit and trials, I finalized two subjects.
  - A: BCI-DNI as template (`fslhd /home/sys03/BrainSuite23a/svreg/BCI-DNI_brain_atlas/BCI-DNI_brain.nii.gz`)
  - B: 117122 as the subject image.
  - C: Schaefer2018 400 parcellations
2. First, B is registered on A (producing D), then as per sir's guidance, I should register C on D. But I have a hunch, I should go other way around.
3. I will test point 2. assumption.
4. Right now I am in a huge pickle. I want a straight answer to my dear supervisor but turns out there is not any. Well, he asked me to know the difference between ANTs and FNIRT.
5. I tried finding it, but end up bathing in Maths which completely bounces off my head.
6. Nice command to print out the difference in two subjects I am dealing `diff -y -s -W 160 --suppress-common-lines <(fslhd /home/sys03/BrainSuite23a/svreg/BCI-DNI_brain_atlas/BCI-DNI_brain.nii.gz) <(fslhd /home/sys03/Sanju/PARA/Datasets/2.Brain/forSanju/117122_T1w_acpc_dc_restore_brain.nii.gz)`. But its an art to read it. So, follow the below instructions when you print it:
   - Rule 1: The absence of a line is information: `--suppress-common-lines` hides anything identical. In the first comparison, `dim4`, `qform_yorient` and `qform_zorient` are missing from the output, so they match. Only the x axis differs in orientation.
   - Rule 2: Sort every differing line into one of three tiers

  | Tier | Fields | Why it matters |
  |---|---|---|
  | **Geometry** (can break registration) | `dim1-3`, `pixdim1-3`, `qto_xyz`/`sto_xyz` (all 4 columns), `*_xorient`, `qform_code`/`sform_code` | Defines where each voxel sits in world space |
  | **Data representation** (usually survivable) | `datatype`, `bitpix`, `nbyper`, `scl_slope` | Affects intensity precision and memory, not placement |
  | **Noise** | `filename`, `descrip`, `*_name`, `time_units`, `vox_units`, `dim5-7`, `pixdim0`, `pixdim4-7` | Metadata leftovers or cosmetic labels |
  
  Some field notes:
  
  - **`sto_xyz` rows are the affine, voxel (i,j,k) to world (x,y,z).** The first three numbers of each row are the rotation/scale part, and the fourth is the translation (origin). Read all four numbers. A row can differ only in its last column, and that's the origin.
  - **Negative x-diagonal means the i axis runs right-to-left.** That's why the HCP file says `Right-to-Left`. In nibabel terms, it's LAS versus the atlas's RAS.
  - **`sform_code`/`qform_code`** tell tools how much to trust each matrix: 0 = unknown/ignore, 1 = scanner, 2 = aligned to something, 3 = Talairach, 4 = MNI152. Code 0 means the matrix is just a fallback.
  - **`scl_slope` of 0 and 1** both mean "no scaling," so that diff is noise.
  - **`pixdim4` of 2.4** on a 3D image is a leftover TR-like value. It's noise.

### Applying it to your two diffs

**Atlas vs. HCP T1**
- *Noise:* filename, descrip, time/vox units, dim5-7, pixdim0, pixdim4-7, qform/sform names, `scl_slope`.
- *Data representation:* UINT16 vs FLOAT32.
- *Geometry, which is everything else:* different grid sizes, different voxel sizes (anisotropic 0.8×0.55×0.55 vs isotropic 0.7), different x orientation, different origin (atlas at 0,0,0; HCP at 90,-126,-72), and different space codes (scanner vs MNI).

Nothing there is a surprise once you've tiered it, but the geometry tier is full. This is the pair where "resample into a common space first" stops being optional.

**Atlas vs. Schaefer label**
- *Noise:* filename, dim5-7, vox_units, `scl_slope`, names.
- *Data representation:* UINT16 vs INT16, which is normal for labels.
- *Geometry:* the `dim` and orientation lines are absent, so the grid and axes match. What's left are the `qform_code` (1 vs 0), `sform_code` (1 vs 2), and `pixdim1`/row-1 x-scale (0.8 vs 0.802083).