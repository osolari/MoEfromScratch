"""Prove the main release checks detect common editing mistakes on disposable copies."""
from pathlib import Path
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
project = Path("book/saim")
latex = project / "latex_book_skeleton"
results = {}


def run_copy(script):
    return subprocess.run([sys.executable, str(work/"scripts"/script)], cwd=work,
                          env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
                          capture_output=True, text=True)


def reject(name, path, before, after, expected, script=None):
    target = work/path
    original = target.read_bytes()
    if before not in original or before==after:
        raise ValueError(f"Invalid test edit for {name} in {path}")
    try:
        target.write_bytes(original.replace(before, after, 1))
        # The unmodified archive goes through audit() in full. On each edited
        # copy run the same validation function that owns the modified record.
        if script:
            result = run_copy(script)
            message = result.stderr.splitlines()[-1] if result.returncode else ""
        else:
            try:
                verify()
            except ValueError as error:
                message = str(error)
            else:
                message = ""
        if expected not in message:
            raise RuntimeError(f"Unexpected outcome for {name}: {message[-300:]}")
        results[name] = "rejected"
    finally:
        target.write_bytes(original)


with tempfile.TemporaryDirectory() as temp:
    work = Path(temp)
    for d in ("book/saim", "scripts"):
        shutil.copytree(root/d, work/d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(root/"setup_env.sh",work/"setup_env.sh")
    torch_present = importlib.util.find_spec("torch") is not None
    for script in ["check_book.py"] + (["verify_dense_reference.py"] if torch_present else []):
        res = run_copy(script)
        if res.returncode:
            raise RuntimeError(res.stderr)
    sys.path.insert(0,str(work/"scripts"))
    import check_book as book
    from reference_transcripts import check_transcripts
    if book.ROOT!=work.resolve():
        raise RuntimeError("The verifier must read only the disposable project")
    verify = book.style_check
    reject("changed_accent", latex/"styles/visual-a.tex", b"A61E3C", b"A61E3D", "MoEAccent")
    verify = book.verify_release_sources
    reject("stale_code_mirror", latex/"shared/code/ch01/step_01_dense.py",
           b"import torch", b"import torch  # stale", "step_01_dense.py")
    reject("skipped_listing_line", latex/"listings/ch01/lst-step-01-build-ffn.tex",
           b"firstline=1,", b"firstline=2,", "firstline=1,")
    reject("wrong_feedback_figure_number", latex/"schematics.tex",
           b"{9.9}{ch09/fig-biased-selection-worked-example}", b"{9.8}{ch09/fig-biased-selection-worked-example}",
           "chapter 9 diagram guide numbers")
    verify = book.check_guides
    reject("stale_section_title", project/"section_data/section_brief_index.csv",
           b"The cost of a dense FFN", b"The old title", "section_brief_index.csv")
    verify = check_transcripts
    reject("mistyped_gate", latex/"shared/outputs/ch01/step_03_weighted.log",
           b"5.294e-01", b"5.293e-01", "Reference transcript mismatch")
    reject("lost_exponent", latex/"shared/outputs/ch01/step_06_verify.log",
           b"4.44e-16", b"4.44", "Reference transcript mismatch")
    verify = book.verify_chapter_three
    reject("reversed_assignment", latex/"shared/outputs/ch03/check_3.log",
           b"[2, 0]", b"[0, 2]", "chapter 3 math log 3")
    reject("edited_router", project/"ch03/01_main-chapter-code/step_02_router.py",
           b"[1, 1], [-2, -4]", b"[1, 1], [-2, -3]", "chapter 3 worked matrices")
    reject("changed_router_step", latex/"shared/outputs/ch03/check_5.log",
           b"2.04320e+00", b"2.94320e+00", "slope transcript")
    reject("missing_practice_test", project/"ch03/01_main-chapter-code/tests/test_practice.py",
           b"def test_03_06", b"def skip_03_06", "exercise test coverage")
    reject("lost_tie_jump", project/"reference/ch03/slope.csv",
           b"16578.58933467647", b"0.58933467647", "tie jump")
    verify = book.verify_chapter_four
    reject("changed_probe_row", project/"ch04/01_main-chapter-code/step_01_top1.py",
           b"[[[2, 0], [0, 2]]]", b"[[[2, 0], [0, 1]]]", "chapter 4 probe rows")
    reject("altered_kept_row", latex/"shared/outputs/ch04/check_4.log",
           b"Dropped rows: [5]", b"Dropped rows: [1]", "chapter 4 math log 4")
    reject("altered_load_counts", project/"reference/ch04/loads.csv",
           b"worked,1,3,2,1,", b"worked,1,3,3,0,", "load CSV counts")
    reject("altered_soft_mass", project/"reference/ch04/loads.csv",
           b"collapsed,0,6,2,4,0.71", b"collapsed,0,6,2,4,0.61", "load CSV mean")
    reject("altered_occupancy", project/"reference/ch04/occupancy.csv",
           b"2,0,1440", b"2,0,1441", "occupancy CSV")
    reject("missing_top1_test", project/"ch04/01_main-chapter-code/tests/test_practice.py",
           b"def test_04_14", b"def skip_04_14", "top-1 exercise test coverage")
    verify = book.verify_chapter_five
    reject("changed_affinity", project/"ch05/01_main-chapter-code/step_01_paths.py",
           b"[.1, .51, .49, .2]", b"[.1, .49, .51, .2]", "chapter 5 affinity rows")
    reject("swapped_gate", latex/"shared/outputs/ch05/check_2.log",
           b"8.00e-01, 2.00e-01", b"2.00e-01, 8.00e-01", "chapter 5 math log 2")
    reject("altered_mass", project/"reference/ch05/comparison.json",
           b'"lost": 0.175', b'"lost": 0.125', "chapter 5 comparison measurements")
    reject("altered_coverage", project/"reference/ch05/orders.csv",
           b"1,0213,4,2,1,", b"1,0213,4,0,2,", "chapter 5 order outcomes")
    reject("reversed_shift_slope", project/"reference/ch05/shift.csv",
           b",-7.636", b",7.636", "chapter 5 shift values")
    reject("missing_top2_test", project/"ch05/01_main-chapter-code/tests/test_practice.py",
           b"def test_05_14", b"def skip_05_14", "top-2 exercise test coverage")
    verify = book.verify_chapter_six
    reject("exchanged_dispatch_ids", project/"ch06/01_main-chapter-code/step_01_requests.py",
           b"[1, 0], [3, 2]", b"[0, 1], [3, 2]", "chapter 6 request IDs")
    reject("stale_inverse", latex/"shared/outputs/ch06/check_2.log",
           b"Inverse [1, 5, 0,", b"Inverse [5, 1, 0,", "chapter 6 permutation transcript")
    reject("renormalized_survivor", latex/"shared/outputs/ch06/check_4.log",
           b"7.31059e-02", b"7.31059e-01", "chapter 6 weighted returns")
    reject("missing_padding_work", project/"reference/ch06/slots.csv",
           b"8,22,2,10,1056,1536", b"8,22,2,10,1056,1056", "chapter 6 data slots.csv")
    reject("pooled_window_count", project/"reference/ch06/windows.csv",
           b"0,2,21678", b"0,2,21679", "chapter 6 data windows.csv")
    reject("empty_rows_excluded", project/"reference/ch06/decoder.csv",
           b"8,10288,3126,2126,500,", b"8,9788,3126,2126,500,", "chapter 6 decoder counts")
    reject("invalid_frozen_error", project/"reference/ch06/decoder.csv",
           b"4.440892098500626e-15", b"4.440892098500626e-05", "chapter 6 frozen logit error")
    reject("unmatched_frozen_report", latex/"shared/outputs/ch06/frozen.log",
           b"3.1611757e-01", b"3.2611757e-01", "chapter 6 frozen transcript")
    reject("missing_dispatch_test", project/"ch06/01_main-chapter-code/tests/test_practice.py",
           b"def test_06_14", b"def skip_06_14", "chapter 6 exercise test coverage")
    verify = book.verify_chapter_seven
    reader = project/"ch07/01_main-chapter-code"
    records = project/"reference/ch07"
    journal = latex/"shared/outputs/ch07"
    reject("changed_demand_fixture", reader/"step_01_demand.py",
           b"[4, 2, 1, 1]", b"[2, 4, 1, 1]", "chapter 7 router fixture")
    reject("token_denominator", reader/"step_02_auxiliary.py",
           b"/ ids.numel()", b"/ n", "chapter 7 auxiliary shares")
    reject("left_projection_hook", reader/"step_03_objective.py",
           b"handle.remove()", b"pass", "chapter 7 hook cleanup")
    reject("squared_mean", reader/"step_04_zloss.py",
           b"h.square().mean()", b"h.mean().square()", "chapter 7 z reduction")
    reject("missing_router_step", reader/"step_05_update.py",
           b"opt.step()", b"pass", "chapter 7 training update")
    reject("validation_update", reader/"step_06_compare.py",
           b"update(batch, opt)", b"update(check, opt)", "chapter 7 training split")
    reject("missing_router_exercise", reader/"tests/test_practice.py",
           b"def test_07_14", b"def skip_07_14", "chapter 7 exercise test coverage")
    reject("lost_training_request", records/"training.csv",
           b",38,90,66,62", b",38,89,66,62", "impossible request counts")
    reject("mismatched_panel", records/"training.csv",
           b"task,11,valid,", b"task,11,train,", "duplicate state")
    reject("changed_objective", records/"training.csv",
           b"0.39738498119234444", b"0.29738498119234444", "total disagrees")
    reject("excess_gradient_error", journal/"training.log",
           b"7.97e-11", b"7.97e-03", "chapter 7 gradient check")
    reject("mistyped_shift_gate", records/"shift.csv",
           b"0.6656553057466472", b"0.6657553057466472", "chapter 7 shift values")
    reject("missed_queue_change", records/"switch.csv",
           b"1,12,0,1,", b"1,12,0,0,", "chapter 7 switch positions")
    reject("lost_switch_loss", records/"switch.csv",
           b"1.1119811657859282", b"1.0119811657859282", "chapter 7 switch differences")
    reject("wrong_auxiliary_slope", journal/"check_2.log",
           b"-4.68750e-02", b"+4.68750e-02", "chapter 7 auxiliary derivative")
    verify = book.verify_chapter_eight
    reader = project/"ch08/01_main-chapter-code"
    records = project/"reference/ch08"
    journal = latex/"shared/outputs/ch08"
    reject("biased_gate_weights", reader/"step_03_layer.py",
           b"selected = score.gather", b"selected = rank.gather", "chapter 8 unbiased gates")
    reject("unscaled_slices", reader/"step_06_split_decoder.py",
           b"start, scale=2.", b"start, scale=1.", "chapter 8 decoder split")
    reject("missing_shared_exercise", reader/"tests/test_practice.py",
           b"def test_08_14", b"def skip_08_14", "chapter 8 exercise test coverage")
    reject("moved_decoder_target", records/"decoder.csv",
           b"0,0,1,1,2,0.5817", b"0,1,1,1,2,0.5817", "Incorrect row coordinates")
    reject("incorrect_equal_gates", records/"sweep.csv",
           b"0.0,0.2812544", b"0.0,0.2812644", "chapter 8 sweep controls")
    reject("changed_label_shuffle", records/"shuffle.csv",
           b"2,0.00933837890625", b"2,0.01933837890625", "chapter 8 shuffled distance 2")
    reject("reversed_window_effect", journal/"exercise_solutions.log",
           b"Without window 6 -6.040505", b"Without window 6 +6.040505", "chapter 8 solutions")
    reject("changed_window_deletion", latex/"figures/ch08/fig-window-deletion.tex",
           b"+0.03092", b"-0.03092", "chapter 8 omission diagram")
    verify = book.verify_chapter_nine
    reader = project/"ch09/01_main-chapter-code"
    records = project/"reference/ch09"
    journal = latex/"shared/outputs/ch09"
    reject("penalty_sign", reader/"step_01_cost.py",
           b"local + alpha*penalty", b"local - alpha*penalty", "chapter 9 scalar objective")
    reject("aliased_buffer_snapshot", reader/"step_02_state.py",
           b"bias.detach().clone()", b"bias.detach()", "chapter 9 bias snapshot")
    reject("wrong_comparison_quota", reader/"step_02_state.py",
           b"layer.c = 8", b"layer.c = 16", "chapter 9 comparison layer")
    reject("changed_feedback_fixture", reader/"step_03_ranking.py",
           b"[-d, 0., d, 0.]", b"[d, 0., -d, 0.]", "chapter 9 ranking fixture")
    reject("reversed_feedback", reader/"step_04_feedback.py",
           b"counts.sum() - counts.numel()", b"counts.sum() + counts.numel()", "chapter 9 feedback sign")
    reject("evaluation_feedback", reader/"step_04_feedback.py",
           b"if not layer.training:", b"if layer.training:", "chapter 9 training feedback")
    reject("wrong_training_panel", reader/"step_05_compare.py",
           b"measure(model, train, alpha)", b"measure(model, valid, alpha)", "chapter 9 training split")
    reject("lost_restored_quota", reader/"step_06_resume.py",
           b'ffn.c = saved["capacity"]', b'ffn.c = 8', "chapter 9 restore quota")
    reject("duplicated_restart", reader/"step_06_resume.py",
           b"left[:-2] + right", b"left + right", "chapter 9 checkpoint continuation")
    reject("missing_feedback_exercise", reader/"tests/test_practice.py",
           b"def test_09_15", b"def skip_09_15", "chapter 9 exercise test coverage")
    reject("incorrect_tie_winner", records/"thresholds.csv",
           b"0.1,0,1,", b"0.1,2,1,", "chapter 9 selection threshold 10")
    reject("leaked_adjustment", records/"thresholds.csv",
           b"0.12,2,1,0.5555555555555556", b"0.12,2,1,0.49019607843137253",
           "chapter 9 selection threshold 12")
    reject("validation_changed_buffer", records/"runs.csv",
           b"42,86,74,54,0.01,-0.01", b"42,86,74,54,0.02,-0.01", "Training feedback timing")
    reject("stale_adjustment_grid", records/"rates.csv",
           b"0.005,1,valid,", b"0.05,1,valid,", "chapter 9 feedback grid")
    reject("incorrect_feedback_step", records/"rates.csv",
           b"41,87,75,53,0.005,-0.005", b"41,87,75,53,0.01,-0.005", "chapter 9 rate feedback timing")
    reject("changed_bias_reset", journal/"experiments.log",
           b"changed sets 22", b"changed sets 32", "chapter 9 training transcript")
    reject("changed_routed_answer", journal/"check_6.log",
           b"output 7.00e+00", b"output 8.00e+00", "chapter 9 math log 6")
    verify = book.verify_paired_losses
    reject("reversed_reset_group", latex/"tables/ch09/tab-reset-losses.tex",
           b"$-0.50993$", b"$+0.50993$", "chapter 9 paired loss table")
    verify = book.verify_chapter_ten
    reader = project/"ch10/01_main-chapter-code"
    records = project/"reference/ch10"
    journal = latex/"shared/outputs/ch10"
    reject("invalid_head_check", reader/"step_01_config.py",
           b"self.width % self.heads", b"self.width % 2", "chapter 10 configuration")
    reject("off_by_one_dense_prefix", reader/"step_02_block.py",
           b"index >= c.prefix", b"index > c.prefix", "chapter 10 dense prefix")
    reject("extra_residual", reader/"step_02_block.py",
           b"y = u + (f.shared(z) + r)", b"y = u + u + (f.shared(z) + r)", "chapter 10 block outputs")
    reject("summed_router_penalty", reader/"step_03_decoder.py",
           b"torch.stack(terms).mean()", b"torch.stack(terms).sum()", "chapter 10 model interface")
    reject("misaligned_decoder_targets", reader/"step_03_decoder.py",
           b"rows[:, 1:]", b"rows[:, :-1]", "chapter 10 shifted examples")
    reject("pooled_router_states", reader/"step_04_train.py",
           b"RouterBiasState(model.blocks[i].ffn)", b"RouterBiasState(model.blocks[1].ffn)",
           "chapter 10 per-block feedback")
    reject("ignored_alpha", reader/"step_03_decoder.py",
           b"self.cfg.alpha*aux", b".1*aux", "chapter 10 model interface")
    reject("ignored_gamma", reader/"step_04_train.py",
           b"model.cfg.gamma", b".01", "chapter 10 per-block feedback")
    reject("ignore_live_quota", reader/"step_04_train.py",
           b"c != model.cfg.capacity", b"c < model.cfg.capacity", "chapter 10 live quota")
    reject("uncentered_temperature", reader/"step_04_train.py",
           b"z = z - z.amax", b"z = z + z.amax", "chapter 10 causal sampling")
    reject("lost_temperature_factor", reader/"step_04_train.py",
           b"max(1., temp)", b"max(1., 1.)", "chapter 10 causal sampling")
    reject("missing_checkpoint_key", reader/"step_04_train.py",
           b'strict=True', b'strict=False', "chapter 10 strict reload")
    reject("stale_prompt_prefix", reader/"step_04_train.py",
           b"ids[:, -model.cfg.context:]", b"ids[:, :model.cfg.context]", "chapter 10 causal sampling")
    reject("suffix_mutates_prefix", reader/"step_05_smoke.py",
           b"altered[:, 4:]", b"altered[:, 3:]", "chapter 10 prefix invariance")
    reject("unused_embeddings_counted", reader/"step_06_compare.py",
           b"c.vocab+c.context-2", b"c.vocab+c.context", "chapter 10 parameter accounting")
    reject("missing_full_model_exercise", reader/"tests/test_practice.py",
           b"def test_10_15", b"def skip_10_15", "chapter 10 exercise test coverage")
    reject("stale_model_feedback", records/"runs.csv",
           b"8,9,8,7,-0.01,-0.01", b"8,9,8,7,0.0,-0.01", "chapter 10 bias timing")
    reject("missing_smoke_request", records/"runs.csv",
           b"11,10,14,3,5", b"11,10,13,3,5", "chapter 10 request counts")
    reject("altered_greedy_sample", records/"checks.json",
           b'"ada ssss"', b'"ada ssas"', "chapter 10 greedy reload")
    reject("wrong_slot_total", records/"work.csv",
           b"4,24,8,32,8,", b"4,24,8,31,7,", "chapter 10 padded work 4")
    reject("lookahead_leak", records/"causality.csv",
           b"correct,2,0.0", b"correct,2,0.2", "chapter 10 suffix control correct")
    reject("lost_queue_control", records/"causality.csv",
           b"last_first,3,0.241", b"last_first,3,0.041", "chapter 10 suffix control last_first")
    reject("mistyped_causality_gap", journal/"experiments.log",
           b"2.4158e-01", b"2.4158e-02", "chapter 10 control transcript")
    reject("pooled_admission_table", latex/"tables/ch10/tab-window-admissions.tex",
           b"[5,8,7,4]", b"[8,8,7,6]", "chapter 10 window admission counts")
    verify = book.verify_chapter_eleven
    code = project/"ch11/01_main-chapter-code"
    records = project/"reference/ch11"
    reject("stored_work_for_selected_work", code/"step_01_plan.py",
           b"self.s + self.k*self.r", b"self.s + E*self.r", "chapter 11 requested projection costs")
    reject("wrong_held_out_noun", code/"step_02_data.py",
           b"(i+j) % 4", b"(i*j) % 4", "chapter 11 held-out triples")
    reject("same_shuffle_every_epoch", code/"step_02_data.py",
           b"101 + epoch", b"101", "chapter 11 epoch order")
    reject("predict_current_character", code/"step_02_data.py",
           b"r[1:] for r", b"r[:-1] for r", "chapter 11 next-character targets")
    reject("gate_mass_per_request", code/"step_03_measure.py",
           b"fsum(lost)/n", b"fsum(lost)/requests", "chapter 11 routing denominators")
    reject("train_on_validation", code/"step_04_run.py",
           b"model.forward(*shift(valid))", b"model.forward(*shift(valid),train=True)",
           "chapter 11 validation schedule")
    reject("missing_quota_seed", code/"step_06_report.py",
           b'endpoints(group, "bias")', b'endpoints(rows, "bias")', "chapter 11 quota coverage")
    reject("ignore_sweep_quota", code/"step_04_run.py",
           b"cap=cap", b"cap=6", "chapter 11 frozen evaluation")
    reject("transpose_probe_groups", code/"step_05_probe.py",
           b"result[j][k]", b"result[k][j]", "chapter 11 probe grouping")
    reject("discard_permutation_ties", code/"step_05_probe.py",
           b"score >= observed", b"score > observed", "chapter 11 permutation reference")
    reject("reverse_control_sign", code/"step_06_report.py",
           b"a[s][key] - b[s][key]", b"b[s][key] - a[s][key]", "chapter 11 paired signs")
    reject("missing_study_exercise", code/"tests/test_practice.py",
           b"def test_11_15", b"def skip_11_15", "chapter 11 exercise test coverage")
    verify = book.verify_study_records
    reject("changed_study_quota", records/"manifest.json",
           b'"quota": 6', b'"quota": 5', "chapter 11 study manifest")
    reject("contaminate_validation", records/"valid.bin",
           b"\x08\x11\x1a\x01", b"\x06\x11\x09\x01", "chapter 11 complete sentence split valid")
    reject("missing_seed_pair", records/"runs.jsonl",
           b'"seed": 17', b'"seed": 43', "chapter 11 schedule runs")
    reject("different_validation_budget", records/"runs.jsonl",
           b'"targets": 192', b'"targets": 191', "chapter 11 target count or fields")
    reject("wrong_training_objective", records/"runs.jsonl",
           b'"aux": 1.0249', b'"aux": 1.1249', "chapter 11 language and auxiliary losses")
    reject("edited_route_total", records/"runs.jsonl",
           b'[79, 53, 40, 20]', b'[79, 53, 41, 20]', "chapter 11 requested assignments")
    reject("bias_before_step", records/"runs.jsonl",
           b'[-0.01, -0.01, 0.01, 0.01]', b'[0.0, 0.0, 0.0, 0.0]', "chapter 11 bias timing")
    reject("wrong_entropy_base", records/"runs.jsonl",
           b'"entropy": 0.9255', b'"entropy": 0.6255', "chapter 11 pooled demand statistics")
    reject("dropped_assignment_as_token", records/"runs.jsonl",
           b'"empty": 11', b'"empty": 12', "chapter 11 loss denominators")
    reject("unnormalized_probe", records/"probes.jsonl",
           b'"gates": [[1.0]', b'"gates": [[0.9]', "chapter 11 normalized probe gates")
    reject("unserved_first_choice", records/"probes.jsonl",
           b'"served": [[0]', b'"served": [[]', "chapter 11 chronological admission")
    reject("edited_capacity_sweep", records/"capacity.jsonl",
           b'"lost": 0.5028', b'"lost": 0.6028', "chapter 11 trace accounting")
    data = book.verify_study_records()
    verify = lambda: book.verify_study_tables(*data)
    reject("rounded_validation_mean", latex/"tables/ch11/tab-ablation-matrix-dense-top-1-top-2-shared-and-bias-balanced.tex",
           b"1.24493", b"1.24494", "chapter 11 table 4 row Shared")
    reject("omitted_overlap_ties", latex/"tables/ch11/tab-interpreting-expert-behavior-carefully.tex",
           b"45.00 & 13,824", b"45.00 & 0", "chapter 11 table 5 row 17")
    reject("wrong_leave_one_out_sign", latex/"tables/ch11/tab-chapter-summary-and-handoff.tex",
           b"-0.00325", b"+0.00325", "chapter 11 table 6 row 61")
    verify = lambda: book.verify_study_replay(*data)
    state = records/"states/17_dense.json.gz"
    reject("swapped_study_endpoint", state, (work/state).read_bytes(),
           (work/records/"states/29_dense.json.gz").read_bytes(), "chapter 11 state identity")
    reject("wrong_target_position", latex/"tables/ch11/tab-positions.tex",
           b"2.49550", b"2.45950", "chapter 11 first-letter losses bias")
    verify = book.verify_release_sources
    reject("stale_study_plot", latex/"figures/ch11/fig-loss.tex",
           b"generated/ch11/loss.pdf", b"generated/ch11/usage.pdf", "chapter 11 plot placement loss")
    verify = book.verify_study_records
    reject("incorrect_study_release", project/"reference/ch11/manifest.json",
           b'"version": "C026"', b'"version": "C027"', "chapter 11 study manifest")
    verify = book.verify_study_offsets
    reject("swapped_offset_panel", latex/"tables/ch11/tab-chapter-summary-and-handoff.tex",
           b"1.24772 & 214", b"1.24772 & 406", "chapter 11 offset table shared_saved")
    verify = book.check_inference_source
    code = project/"ch12/01_main-chapter-code"
    records = project/"reference/ch12"
    reject("cross_sequence_cache", code/"step_01_generate.py", b"self.kv[layer][i]",
           b"self.kv[layer][0]", "chapter 12 per-sequence attention")
    reject("skip_context_rebuild", code/"step_01_generate.py", b"state.n == T",
           b"state.n > T", "chapter 12 prefix and crop")
    reject("offset_in_output_gate", code/"step_02_batch.py", b"[weights[e] for e in ids]", b"[weights[e]+bias[e] for e in ids]",
           "chapter 12 selection and gates")
    reject("pool_decode_slots", code/"step_02_batch.py", b"used[i][e] < C", b"used[0][e] < C",
           "chapter 12 admit before grouping")
    reject("remove_scatter_weight", code/"step_02_batch.py", b"x+g*y", b"x+y", "chapter 12 expert return")
    reject("count_idle_decode_experts", code/"step_03_cost.py", b"base+K*unit", b"base+E*unit",
           "chapter 12 weight categories")
    reject("exclude_value_product", code/"step_03_cost.py", b"projections+2*L*n*D", b"projections+L*n*D",
           "chapter 12 incremental MACs")
    reject("omit_value_cache", code/"step_03_cost.py", b"size*2*L*batch", b"size*L*batch",
           "chapter 12 cache storage")
    reject("consume_iterator", code/"step_04_traffic.py",
           b"local = tuple(local)", b"local = iter(local)", "chapter 12 one-shot placement")
    reject("omit_return_traffic", code/"step_04_traffic.py", b"2*D*size*remote", b"D*size*remote",
           "chapter 12 bidirectional traffic")
    reject("return_to_expert_owner", code/"step_04_traffic.py", b"reply[i % 2]", b"reply[owner[e]]",
           "chapter 12 assignment return")
    reject("duplicate_dense_block", code/"step_05_compare.py", b"(l-1)*(fixed+n*unit)",
           b"l*(fixed+n*unit)", "chapter 12 matched layouts")
    reject("include_warmups", code/"step_06_benchmark.py", b"if i >= 0:", b"if i >= -2:",
           "chapter 12 timing order and warmups")
    reject("divide_timing_medians", code/"step_06_benchmark.py", b"median(ratios)", b"old/new",
           "chapter 12 paired timing")
    reject("missing_decode_exercise", code/"tests/test_practice.py",
           b"def test_12_15", b"def skip_12_15", "chapter 12 exercise test coverage")
    verify = book.verify_release_sources
    reject("swapped_inference_plot", latex/"figures/ch12/fig-memory.tex",
           b"generated/ch12/memory.pdf", b"generated/ch12/traffic.pdf", "chapter 12 plot placement memory")
    # Change a single field at a known logical row, independent of indentation or timings.
    def damage(name, filename, keys, value, expected):
        file = records/filename
        original = (work/file).read_bytes()
        data = json.loads(original)
        part = data
        for key in keys[:-1]:
            part = part[key]
        if part[keys[-1]]==value:
            raise ValueError("Mutation needs a different field value for "+name)
        part[keys[-1]] = value
        reject(name,file,original,json.dumps(data).encode(),expected)

    verify = book.inference_records
    damage("trim_prompt_space","study.json",["prompts",0],"ada sees","chapter 12 checkpoint and prompts")
    damage("alter_loaded_offset","study.json",["bias","1",2],0.,"chapter 12 frozen adjustment")
    damage("reuse_after_crop","study.json",["events",4,"work"],1,"chapter 12 context policy")
    damage("change_greedy_token","study.json",["events",0,"chosen",0],9,"chapter 12 greedy output")
    damage("renormalize_survivor","study.json",["events",2,"routes",0,"gates"],[1.,0.],
           "chapter 12 normalized gates")
    damage("overbook_expert","study.json",["events",2,"routes",0,"served"],[2,0],
           "chapter 12 carried occupancy")
    damage("omit_a_control_failure","study.json",["faults",3,"changed_logits"],15,
           "chapter 12 cache controls")
    damage("incorrect_idle_expert_count","study.json",["profiles",0,"histogram",0],9,
           "chapter 12 expert loads")
    damage("incorrect_two_device_load","study.json",["placements",0,"peak"],4,
           "chapter 12 assignment traffic")
    damage("wrong_directional_payload","study.json",["placements",0,"bytes"],96,
           "chapter 12 assignment traffic")
    damage("charge_dropped_projection","study.json",["weights",1,"macs"],9424,
           "chapter 12 access and MAC ledger")
    damage("charge_single_cache_layer","study.json",["memory",15,"bytes",1],12288,
           "chapter 12 weight and cache bytes")
    damage("ignore_lookup_rows","study.json",["designs","Study",1],8912,"chapter 12 design counts")
    damage("swap_replay_seed","replay.json",["crosscheck",0,"seed"],29,"chapter 12 checkpoint report")
    damage("missing_replay_logit","replay.json",["crosscheck",2,"logits"],2783,"chapter 12 replay coverage")
    verify = book.verify_inference_timing
    damage("skip_warmup","timings.json",["warmups"],1,"chapter 12 timing protocol")
    damage("inconsistent_cpu_count","timings.json",["affinity"],[0,1],"chapter 12 recorded CPU placement")
    damage("duplicate_timing_case","timings.json",["cases",1,"batch"],1,"chapter 12 timing cases")
    damage("zero_duration","timings.json",["cases",0,"pairs",0,"cache"],0,"chapter 12 raw nanoseconds")
    damage("misstated_timing_ratio","timings.json",["cases",2,"summary",2],0.,
           "chapter 12 median calculations")
    study,_ = book.inference_records()
    timing = book.verify_inference_timing()
    verify = lambda: book.verify_inference_tables(study,timing)
    reject("incorrect_decode_mac", latex/"tables/ch12/tab-compute-memory-and-active-parameter-accounting.tex",
           b"8,656", b"8,456", "chapter 12 table 3")
    ratio = f"{timing[0]['summary'][2]:.2f}".encode()
    reject("wrong_timing_ratio", latex/"tables/ch12/tab-timing.tex",
           ratio, b"0.00", "chapter 12 table 7")
    verify = book.verify_examples
    args = (project/"reference/ch02/metrics.json",
            b"0.30195929798330895", b"0.31195929798330895")
    reject("altered_validation_loss", *args, "recorded final result")
    if torch_present:
        reject("weights_disagree_with_loss", *args, "NLL discrepancy for valid",
               "verify_dense_reference.py")
print(json.dumps({"originals": "passed", "mutations": results,
                  "torch_rescore": "passed" if torch_present else "skipped, torch unavailable"},
                 indent=2))
