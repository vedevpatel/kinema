# Harm table v3: measured defect cost on a VLA fine-tune (phase prompt)

Paste this whole file into a fresh chat with the local build agent.

---

You are the builder for kinema (repo: ~/src/kinema, github.com/vedevpatel/kinema). kinema audits robot-learning datasets and publishes a harm table: measured training cost per dataset defect (v2: PushT diffusion policies, at https://vedevpatel.github.io/kinema/harm-table.html; injection code in scripts/harm_table.py). This task extends the harm table to a VLA fine-tune, harm table v3. Ved approved starting now. Free compute only (his Colab account, free tier, overnight sessions). No paid compute, no new HF repos, no uploads, no public posts, no merges or releases - deliver code and results on a branch and report back.

WHY THE DESIGN IS SHAPED THIS WAY (read first):
1. A previous harm writeup was held because the experiments could not support guarantees: some paired arms ran on different GPUs, and the task-success signal was unreliable. v3 must fix both: same GPU type for every arm in a comparison (record the GPU model of every run), and a scripted success metric (PushT target-zone coverage), not a hand-checked one.
2. A competitor (orbit-robotics) retracted their outcome-prediction claim after training 701 policies: retraining on byte-identical data with a different seed moved one LIBERO task's success rate by a standard deviation of 20.4 points. Lesson: at VLA scale, seed noise can be the size of the effect. So v3 measures the noise floor FIRST: clean-data runs across seeds before any defect arm, and a defect effect is only reportable if it clearly exceeds that floor.

PHASE 0 - FEASIBILITY PROBE (do tonight, report before any sweep):
- Work on Flatline or in Colab as appropriate; verify every API against the INSTALLED package's own docs/help, never memory.
- Install lerobot (pin the exact version you use). Load lerobot/smolvla_base (pin the revision) and the PushT dataset (lerobot/pusht, pin revision 7628202a2180972f291ba1bc6723834921e72c19 - the same pin kinema's end-to-end test uses).
- Run ONE short SmolVLA fine-tune on the free Colab GPU: measure iterations/sec, memory, wall time per 5k steps, GPU model. Extrapolate the cost of the full sweep below. Check whether a scripted PushT coverage/success metric is available in the installed lerobot eval path; if not, write the smallest coverage evaluator that is (target-zone coverage from the env state, max over eval episodes).
- Report: feasibility verdict, measured numbers, and whether the sweep fits a free overnight budget. If it does not, say so plainly and propose the reduced design (fewer steps or the PushT-diffusion fallback below).

PHASE 1 - DESIGN DOC (commit to the branch as docs/harm-v3-design.md, report to Ved):
- Arms: clean control + one defect per arm. Defects: stats-drift and outlier-episodes (the two heaviest tiered-v3 weights, both at 6); add dropped-frames only if the budget clearly fits.
- Noise floor: clean x 3 seeds minimum before any defect arm, same GPU type throughout.
- Defect arms: 3 seeds each, reusing the injection code from scripts/harm_table.py where it applies to the LeRobot format.
- Metrics: primary = scripted PushT coverage (state the exact definition you implement); secondary = held-out action MSE for continuity with v2.
- Training budget per arm: set from the Phase 0 measurements, stated explicitly.
- Raw results format: one JSON per run with git SHA, dataset revision, checkpoint revision, GPU model, seed, defect arm, training steps, every eval episode's coverage, wall time. No aggregates without the raw runs behind them.

PHASE 2 - SWEEP (only after Phase 0 says it fits, and Ved has seen the design): run the arms, log everything, hash the outputs. If Colab reallocates you to a different GPU type mid-sweep, note it and keep paired arms on the same type even if that means rerunning.

PHASE 3 - WRITEUP PREP (no posting): draft the methodology + raw-results page in the repo. Ved decides what gets published and when; there is a standing hold on harm claims until the methodology supports them.

FALLBACK (if Phase 0 says SmolVLA does not fit free Colab): controlled PushT diffusion v3 instead - same defects and seeds as above, same noise-floor-first structure, GPU pairing fixed versus v2. Say which path you took and why.

BOUNDARIES: free compute only; pin every revision and version; never present a defect effect that sits inside the measured noise floor as a finding; secrets-scan any logs you keep; stop and report at each phase boundary.
