"""Files needed for a complete export, shared by offline navigation and audit.

Each panel maps to exactly one model run. Derived comparisons are CPU-only
and use several panels or add a differently named family of tables.
"""
import panel as p


def _panels():
    for tag,style in p.PANELS:
        key=f"gate_{tag}_{style}"
        yield key,[".csv",".json","_summary.csv","_decision.json","_histories.csv","_paired.csv",
                   "_diagnostics.csv","_sources.csv","_benefit.csv"], ["followup/gate_stats.py","--panel",tag,style]
    for tag in p.HEADS:
        key="dialogue_"+tag
        yield key,[".csv",".json","_summary.csv","_cases.csv","_paired.csv","_queries.csv","_gap.csv","_services.csv"],[
            "followup/dialogue_stats.py","--tag",tag]
    for tag in p.HEADS:
        key="scope_"+tag
        yield key,[".json",".csv","_summary.csv","_decision.json","_coverage.csv","_cases.csv",
                   "_overview.csv","_paired.csv","_overlap.csv","_omissions.csv","_mixtures.csv",
                   "_votes.csv","_vote_masks.csv","_vote_fields.csv","_vote_pairs.csv"],[
            "followup/scope_metrics.py","--tag",tag]
    for tag in ("g2","q15"):
        key="rule_"+tag
        yield key,[".json","_multi.csv","_single.csv","_summary.csv","_decision.json",
                   "_multi_histories.csv","_single_histories.csv","_unique.csv","_edges.csv","_propagation.csv","_order.csv","_order_paired.csv"],[
            "followup/rule_stats.py","--tag",tag]

    for task in ("repeat","fixed","free"):
        key="confirm_"+task
        files=[".csv",".json","_check.json"]
        if task!="repeat":
            files.extend(["_summary.csv","_paired.csv","_histories.csv"])
        yield key,files,["followup/confirm_stats.py","--task",task]


    for tag in ("g2","q15"):
        yield "orbit_"+tag,[".json",".csv","_cropped.csv","_trace.csv","_summary.csv","_histories.csv",
                   "_paired.csv","_triples.csv","_responsiveness.csv","_transitions.csv","_trace_counts.csv",
                   "_unique.csv","_check.json","_examples.json"],["followup/orbit_stats.py","--tag",tag]
        yield "online_"+tag,[".json",".csv","_summary.csv","_differences.csv"],["followup/online_stats.py","--tag",tag]
        yield "later_"+tag,[".json",".csv","_summary.csv","_histories.csv","_paired.csv","_profiles.csv",
                   "_pairs.csv","_endpoints.csv","_sites.csv","_energy.csv","_check.json"],[
                   "followup/later_stats.py","--tag",tag]
        yield "blend_"+tag,[".json",".csv","_cropped.csv","_summary.csv","_histories.csv","_paired.csv",
                   "_near.csv","_agreement.csv","_motions.csv","_check.json"],["followup/blend_stats.py","--tag",tag]
    yield "balance_g2",[".json",".csv","_summary.csv","_histories.csv","_paired.csv","_sources.csv",
                       "_contributions.csv","_paths.csv","_decomposition.csv","_decomp_histories.csv",
                       "_signs.csv","_changes.csv","_check.json"],["followup/balance_stats.py","--tag","g2"]
    yield "pathway_g2",[".json",".csv","_summary.csv","_histories.csv","_orders.csv","_signs.csv","_sign_histories.csv",
                       "_actions.csv","_action_histories.csv","_paired.csv","_check.json"],[
                       "followup/pathway_stats.py","--tag","g2"]
    yield "carrier_g2",[".json",".csv","_summary.csv","_paired.csv","_actions.csv","_histories.csv",
                        "_exchange.csv","_exchange_histories.csv","_examples.csv",
                        "_margins.csv","_margin_histories.csv",
                        "_patterns.csv","_pattern_histories.csv","_power.csv","_isolated.csv",
                        "_check.json"],["followup/carrier_stats.py","--tag","g2"]
    yield "prefix_g2",[".json",".csv","_summary.csv","_paired.csv","_path.csv","_check.json",
                         "_words.csv"],["followup/prefix_stats.py"]
    for tag in p.HEADS:
        key="offset_"+tag
        yield key,[".csv",".json","_summary.csv","_changes.csv","_paired.csv","_histories.csv",
                   "_decision.json","_overlap.csv","_cases.csv","_roles.csv","_targets.csv"],[
             "followup/offset_stats.py","--tag",tag]


def checks():
    for key,files,cmd in _panels():
        if key.startswith(("gate_","offset_")) or key=="confirm_fixed":
            files.extend(["_transitions.csv","_transition_pairs.csv","_switches.json"])
        yield key,files,cmd


def comparisons():
    """Yield unique stem, dependencies, CSV names and read-only command."""
    def bundle(stem,requires,parts,*cmd):
        return stem,list(requires),[stem+"_"+k+".csv" for k in parts.split()],list(cmd)
    for bank,prior in (("p48","pathway_g2"),("n48","balance_g2")):
        yield bundle("orbit_"+bank,[prior],"summary energy quad quad_family histories",
                     "followup/orbit_development.py","--bank",bank)
        yield bundle("contrast_"+bank,[prior],"summary histories","followup/contrast.py","--bank",bank)
    for tag in ("g2","q15"):
        yield bundle("combine_"+tag,["orbit_"+tag],"summary histories agreement recovery","followup/combine_development.py","--tag",tag)
        yield bundle("rescue_"+tag,["orbit_"+tag],"summary paired pairs endpoints slices","followup/rescue.py","--tag",tag)
    yield "cancel",["pathway_g2"],["cancel_"+part for part in ("terms.csv","terms_histories.csv","by_sign.csv",
         "changes.csv","policies.csv","policy_histories.csv","examples.json")],["followup/cancellation.py"]
    yield bundle("donor",["confirm_fixed"],"examples paired rows summary","followup/donor.py")
    for tag in ("g2","q15"):
        yield bundle("wording_"+tag,["gate_"+tag+"_"+style for style in ("ar","pd")],
                     "cells changes histories paired","followup/wording.py","--tag",tag)
    yield bundle("context",["confirm_fixed","confirm_free"],"cells changes histories paired policy",
                 "followup/context_switch.py")
    bases=["gate_g2_ar","confirm_fixed"]
    for phase,required in (("dev",["gate_"+tag+"_ar" for tag in p.HEADS]),
                           ("held",bases+["offset_"+tag for tag in p.HEADS])):
        yield bundle("anchor_"+phase,required,"checks histories paired summary",
                     "followup/anchors.py","--set",phase)
    for phase,required in (("seen",bases),("extra",bases+["offset_g2"])):
        yield bundle("robustness_"+phase,required,"checks omissions paired summary",
                     "followup/robustness.py","--set",phase)


# Reading copies derive from the checked tables and never require new inference.
MATERIALS = {
    "correction_paper": "output/pdf/correction-study.pdf",
    "correction_source": "output/correction-study-source.zip",
    "correction_cases": "output/correction-review.html",
    "example": "output/decision-gate.html",
    "value_cases": "output/value-exchange.html",
    "pathway_cases": "output/pathway.html",
    "pathway_figure": "output/pathway-summary.svg",
    "paper": "output/pdf/selective-transfer.pdf",
    "source": "output/selective-transfer-source.zip",
    "appendix": "output/pdf/selective-evidence.pdf",
    "appendix_source": "output/selective-evidence-source.zip",
}


def materials(root=p.ROOT):
    """Check existence and non-empty size, not the content of the deliverables."""
    found = {k: v for k, v in MATERIALS.items() if (root/v).is_file() and (root/v).stat().st_size}
    missing = [v for k, v in MATERIALS.items() if k not in found]
    return dict(paths=found, missing=missing)
