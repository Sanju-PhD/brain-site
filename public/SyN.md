Alright — this is exactly the kind of grunt-and-structure work I'll do without making you fight me for it. Since you already have `Brain_HCP` running with FSL FIRST, Harvard-Oxford labels, and HCP T1w data prepped, I'm building this roadmap *on top of* that infra, not from zero.

## 1. Prerequisites before running SyN

- **ANTs installed** (`antsRegistrationSyN.sh` or the finer-grained `antsRegistration` for custom parameters) — confirm version and that it's on your AI Lab server, since SyN is CPU-bound and can be parallelized across subjects there.
- **Brain-extracted, bias-corrected T1w images** — you already have `*_acpc_dc_restore_brain.nii.gz`, good, that's exactly the input SyN wants.
- **A target space decision**: MNI152 (off-the-shelf, what you've been using with FLIRT/FNIRT) vs. a **study-specific unbiased template** built from a subset of your own HCP subjects via `antsMultivariateTemplateConstruction2.sh`. This isn't a throwaway detail — since your whole thesis is "every brain is unique, MNI-averaging erases that," registering everyone to a *generic* MNI template already bakes in the exact averaging bias you're trying to study. Consider running both and comparing.
- **Validation labels**: FIRST subcortical segmentations you already have, or Harvard-Oxford — pick structures with known high inter-subject variability (hippocampus, amygdala — conveniently, ones you're already extracting) as your accuracy proxy.
- **A similarity metric decision up front**: SyN defaults to cross-correlation (CC) for mono-modal T1-T1, which is right for you — don't touch mutual information unless you're doing multimodal later.
- **Compute budget expectation**: SyN is iterative optimization, not a forward pass — budget 20–60+ min per subject pair depending on resolution and iterations. Don't run your first pass on the full HCP cohort; pilot on 10–20 subjects first.
- **A pre-registered evaluation plan** — decide your metrics (Dice, Jacobian determinant, folding %) *before* you run anything, or you'll unconsciously cherry-pick after seeing results.

## 2. Roadmap in chunks

- **Environment & template setup**
Install/verify ANTs on the AI Lab server. Decide MNI152 vs. self-built unbiased template. If building your own, run antsMultivariateTemplateConstruction2.sh on a pilot subset (~15-20 HCP subjects).
- **Vanilla SyN pilot run**
Run antsRegistrationSyN.sh with default parameters on 10-20 subject pairs to your chosen target. Don't tune anything yet - you want to see stock behavior first, not your own bias.
- **Quantitative baseline evaluation**
Compute Dice on subcortical labels (hippocampus, amygdala, thalamus), Jacobian determinant maps (mean, % negative/folding), and runtime per subject. Log everything per-subject, not just cohort means.
- **Individual-variability stress test**
Deliberately pick anatomical outliers (large ventricles, atypical sulcal patterns, older vs younger HCP subjects) and rerun. This is the step that actually tests your thesis - where does SyN's averaging assumption break?
- **Hyperparameter sensitivity sweep**
Vary gradient step size, update field Gaussian variance, and multi-resolution schedule. Understand how brittle the baseline is - this tells you what a learned method would need to be robust to.
-**Synthesize failure modes into a design brief**
Write up, in your own words, exactly which anatomical regions/subject types SyN under-serves and why. This document - not vibes - becomes the spec for your loss function.
- **Prototype loss function v0 in PyTorch**
Using your existing two-stage affine+deformable PyTorch pipeline, implement a first-pass loss term that directly targets the specific failure mode you identified - not a generic Dice+diffusion+Jacobian combo copied from a paper.

## 3. SOTA landscape (for the "build on top of" strategy specifically)

- **ANTs SyN** (Avants et al., 2008) — still the diffeomorphic gold standard you're implementing now; every learned method gets benchmarked against it.
- **VoxelMorph** — the OG learning-based registration framework, fast but task/dataset-specific.
- **SynthMorph** — contrast-agnostic registration trained without real acquired images at all.
- **uniGradICON** — the foundation-model framing most relevant to your "build on top of" plan. Notably, even its own authors use instance-specific optimization through iterative fine-tuning of the network parameters for each image pair on top of the generalist model — that's structurally close to what you're proposing.
- **MultiGradICON** — extends the same foundation-model idea to multimodal registration.
- **Instance-optimization-on-frozen-backbone papers** (e.g., the 2026 Springer paper on adapting frozen mono-modal backbones via contrast-agnostic instance optimization) — this is close to your exact niche: take a frozen foundation encoder, do subject-specific refinement on top.
- **Deep equilibrium models bridging classical iterative registration and learning** (Zhang, Zhao & Tao, 2025) — worth a close read since it's literally trying to unify SyN-style iteration with learned components, which is your territory.
- **LUMIR challenge overview paper** ("Beyond the LUMIR challenge: the pathway to foundational registration models") — treat this as your survey paper; it maps the whole landscape you're stepping into.

## 4. Experiment tracking

Given you already manage the AI Lab server, I'd lean self-hosted over cloud:

- **MLflow** (self-hosted on your server) — logs params, metrics, and artifacts (deformation field visualizations, Jacobian maps) per run, and you keep full data control since it's medical imaging data.
- **Weights & Biases** as an alternative if you want nicer dashboards and don't mind a cloud dependency — free academic tier exists.
- **DVC** alongside either, once your checkpoints/preprocessed data start multiplying — git tracks code, DVC tracks data/model artifact versions, so a commit and a dataset state are always reproducibly paired.
- A lightweight **markdown lab notebook** per experiment batch (date, hypothesis, params, result summary, link to MLflow run ID) — the connective tissue between "the numbers" and "what you concluded," which tools alone never capture.

## 5. Mastering fundamentals instead of black-boxing SyN

Since this is a learning topic buried inside a project — quick check before I hand you a reading list dump: **want me to quiz you first on SyN/diffeomorphic registration fundamentals** (the way you asked me to do for learning topics), so I know where your actual gaps are instead of assuming? Given you've already done FLIRT/FNIRT/FIRST, you're not starting cold, so a diagnostic quiz would save both of us time versus me re-explaining things you already know.

If you'd rather I just hand you the path directly: read the original Avants 2008 SyN paper and re-derive the energy functional by hand rather than trusting the ANTs docs; understand *why* velocity fields (not direct displacement fields) guarantee diffeomorphism — that's the LDDMM lineage under SyN; and before touching ANTs as a black box, implement a toy 2D gradient-descent registration on synthetic images yourself. That last one is non-negotiable if you actually want to modify a loss function later instead of just calling library functions with different arguments.

## 6. GitHub repo structure

Building on your existing `Sanju-PhD/Brain_HCP`:

- Create a `baselines/syn/` subdirectory — keep the classical baseline cleanly separate from your PyTorch two-stage pipeline, since they're different lineages of the same investigation.
- Inside: `scripts/run_syn.sh`, `scripts/build_template.sh`, `eval/compute_metrics.py`, `results/` (per-subject CSVs, not raw NIfTI — `.gitignore` the imaging data, point to it via DVC or a documented path convention instead).
- Commit granularity: one purposeful commit per experimental change, and reference the MLflow/W&B run ID in the commit message so code state and result are always linkable.
- Tag milestones (`v0.1-syn-baseline`, `v0.2-outlier-analysis`) so your thesis committee — or future you — can find "the state of the world" at each phase without archaeology.
- Update the README incrementally with a running "Findings" section, not just setup instructions — this becomes half your thesis chapter draft for free.

## 7. Research tips I'd actually insist on

- **Visualize before you trust a metric.** A cohort-mean Dice score can look great while hiding exactly the individual-outlier failures your whole thesis is about. Manually inspect deformation fields and Jacobian maps for at least a handful of subjects every single run.
- **Keep an "outlier folder."** Subjects that misbehave are data, not noise — they're the evidence for your entire research angle.
- **Freeze and log exact parameters per experiment.** "It worked better this time" with no record of what changed is how six months disappear.
- **Write the observation the same day you run the experiment.** Research memory decays faster than you think; the "why did I try this" context is gone in a week.
- **Time-box the exploration phase.** "Understanding SOTA" can expand to eat your whole semester if you let it — you've already scoped it well by going straight to SyN implementation instead of reading fifty more papers, keep that discipline.

Want the quiz on SyN fundamentals now, or do you want to jump straight into the ANTs command-line setup and template-building script?