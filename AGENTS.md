# Research agent entry point

Read [HANDOFF.md](HANDOFF.md) first. For a compact, read-only JSON overview, run `python -S -X utf8 scripts/project_status.py --brief`. It is the current work queue. The older proposals and dated plans record decisions at the time of each study. Use [README.md](README.md) as an evidence index and [RUN_STAGE2.md](RUN_STAGE2.md) as a reproduction manual. The lab's presentation and Word preferences only apply to those deliverables.

## Before working

1. Run `git status --short --branch` and `python -X utf8 scripts/project_status.py --json` from this repository. The second command is read-only, offline, Python 3.10+ standard library. It reports cached tracking state. Only a fresh fetch can establish current remote state. Read the relevant plan and CSV schemas before choosing a metric.
2. Maintain the owner's constraints. Run inference only on the owner's local computer. Keep code, findings and manuscripts private. Do not upload weights, source conversations, credentials, caches or local run logs. A private GitHub sync does not authorize publication, conference submission, changing author details or contacting third parties.
3. Check for a running job before starting a second one. Keep GPU runs sequential, offline and resumable. Use saved raw outputs for CPU reanalysis when possible. No model downloads are needed for analysis. Preserve unrelated local edits.

## Scientific integrity

- Keep the original four-object study at commit `26761d6` reproducible. Before editing a result or its inputs check the recorded hashes, sealed source bundles and their validation scripts. Put follow-ups in separate paths and retain failed controls.
- Write a dated plan before looking at new outcomes. Identify development data, held-out histories, intervention and baselines, independent unit, tie handling and failure criterion. Clearly label any post hoc changes. A committed plan is internal documentation, not external preregistration.
- Distinguish candidate logits, greedy generation, attention scores, accuracy, and paired edits. Do not choose an intervention from test labels. A successful oracle, head patch or decoded pointer alone cannot establish a natural causal channel. Never infer physical behavior from this text task.
- Update the active queue and evidence links in [HANDOFF.md](HANDOFF.md) with each material result, including negative findings. Check the actual commands from a clean tracked tree. Do not record a self-referential HEAD hash in a tracked status document.
- For authorized synchronization, inspect changes and the outgoing history, confirm the expected private repository, fetch first and fast-forward only. Run `python -S -X utf8 scripts/check_sync.py` before pushing. It scans each local-only commit, including changed paths later removed. Inspect the diff as well. The scan cannot check repository visibility or authorize a push. Stop on divergence to inspect it. Verify local and fetched commit IDs after the push. Report unsynced work if the network or permissions block verification.
- In a full clone, `python -S -X utf8 scripts/protocol_history.py --fetched` compares original plans with the first tracked exports. Git ancestry cannot verify when a local run started. Treat the owner-only plans as internal records. Add `--complete` for the full release.
- After fetching and confirming commit equality, use `python -X utf8 scripts/audit_checkout.py --fetched --papers` to test the tracked tree in isolation. Add `--complete` for the completed study. The offline review uses the cached remote ref. To inspect a cited example without a browser, try `python -S -X utf8 followup/case.py g2-ar/G/95/47/9/2 --json`. Indices are zero based.
