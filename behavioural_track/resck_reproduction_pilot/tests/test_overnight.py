"""scripts/run_overnight.sh (stops, watchdog, hard stop, skip-and-continue, resume) and analysis/overnight_checks.py.

The shell tests run the real script with DRY_RUN=1 (stop commands printed, not run) and the script's test jobs
(_ok, _fail, _hang, _badsmoke), under /bin/bash (3.2 on a Mac, so the script must not need bash 4); one test runs
the real stop path with a fake `runpodctl` on PATH that only records its arguments.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

PILOT = Path(__file__).resolve().parents[1]
SCRIPT = PILOT / "scripts" / "run_overnight.sh"


class Run:
    def __init__(self, returncode, stdout):
        self.returncode, self.stdout = returncode, stdout


def run_overnight(out: Path, jobs: str, timeout: float = 60, **env) -> Run:
    """The script in its own process group (like the pod: a stop ends everything); the group is ended afterwards,
    so helpers left by a non-dry stop (hard stop, watchdog) do not outlive the test."""
    e = {**os.environ, "OUT": str(out), "JOBS": jobs, "PY": sys.executable, "DRY_RUN": "1",
         "WATCHDOG_POLL_S": "1", "HARD_STOP_S": "7200", "WATCHDOG_S": "600", **env}
    if "RUNPOD_POD_ID" not in env:
        e.pop("RUNPOD_POD_ID", None)
    out.mkdir(parents=True, exist_ok=True)
    log = out.parent / f"{out.name}_stdout.txt"
    with open(log, "w") as f:
        p = subprocess.Popen(["/bin/bash", str(SCRIPT), "--run"], env=e, stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True)
        try:
            rc = p.wait(timeout=timeout)
        finally:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    return Run(rc, log.read_text())


def status(out: Path, name: str) -> str:
    return (out / "status" / name).read_text().split("\t")[0]


def test_exit_trap_skip_and_continue(tmp_path):
    p = run_overnight(tmp_path, "_ok _fail _badsmoke")
    assert p.returncode == 0, p.stdout + p.stderr
    assert [status(tmp_path, j) for j in ("_ok", "_fail", "_badsmoke")] == ["done", "failed", "skipped"]
    summary = (tmp_path / "SUMMARY.md").read_text()
    assert "State: finished: script exited (status 0)" in summary
    assert "| _fail |  | done  | failed |" in summary and "exit 3: about to fail" in summary
    assert "smoke test failed" in summary
    log = (tmp_path / "overnight.log").read_text()
    assert "DRY RUN: runpodctl pod stop" in log and log.count("DRY RUN: runpodctl") == 1
    assert (tmp_path / "ALL_DONE").read_text().startswith("ALL DONE")


def test_watchdog_stops_a_silent_job(tmp_path):
    t0 = time.time()
    p = run_overnight(tmp_path, "_ok _hang _fail", WATCHDOG_S="3")
    assert time.time() - t0 < 30, "the watchdog did not fire"
    summary = (tmp_path / "SUMMARY.md").read_text()
    assert "State: finished: watchdog: no log written for" in summary
    assert "| _hang |  | done  | running |" in summary  # the summary names the job that went silent
    assert status(tmp_path, "_ok") == "done" and status(tmp_path, "_hang") == "interrupted"
    assert not (tmp_path / "status" / "_fail").exists()  # no job starts after the stop
    assert not (tmp_path / "ALL_DONE").exists()
    assert "DRY RUN: runpodctl pod stop" in (tmp_path / "overnight.log").read_text(), p.stdout


def test_hard_stop(tmp_path):
    p = run_overnight(tmp_path, "_hang _ok", HARD_STOP_S="4", STOP_MARGIN_H="0", MIN_JOB_H="0")
    summary = (tmp_path / "SUMMARY.md").read_text()
    assert "State: finished: hard stop" in summary, p.stdout
    assert status(tmp_path, "_hang") == "interrupted" and not (tmp_path / "status" / "_ok").exists()


def test_job_without_enough_time_is_skipped(tmp_path):
    run_overnight(tmp_path, "_ok", HARD_STOP_S="60")  # 60 s left minus the 0.4 h margin
    assert status(tmp_path, "_ok") == "skipped"
    assert "not enough time before the hard stop" in (tmp_path / "SUMMARY.md").read_text()


def test_rerun_keeps_finished_jobs_and_retries_the_rest(tmp_path):
    run_overnight(tmp_path, "_ok _fail")
    p = run_overnight(tmp_path, "_ok _fail")
    log = (tmp_path / "overnight.log").read_text()
    assert "_ok: done in an earlier launch; skipped" in p.stdout and "smoke__ok: passed in an earlier launch" in log
    assert (tmp_path / "logs" / "_fail.log").read_text().count("about to fail") == 2


def fake_runpodctl(tmp_path, new_syntax_works: bool) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    f = bin_dir / "runpodctl"
    f.write_text(f'#!/bin/sh\necho "$@" >> "{tmp_path}/runpodctl_calls"\n'
                 + ("" if new_syntax_works else '[ "$1" = pod ] && exit 1\n') + "exit 0\n")
    f.chmod(0o755)
    return bin_dir


@pytest.mark.parametrize("new_syntax_works, calls", [(True, ["pod stop pod123"]),
                                                      (False, ["pod stop pod123", "stop pod pod123"])])
def test_real_stop_command(tmp_path, new_syntax_works, calls):
    out = tmp_path / "out"
    bin_dir = fake_runpodctl(tmp_path, new_syntax_works)
    run_overnight(out, "_ok", DRY_RUN="0", RUNPOD_POD_ID="pod123", PATH=f"{bin_dir}:{os.environ['PATH']}")
    assert (tmp_path / "runpodctl_calls").read_text().split("\n")[:-1] == calls
    assert (out / "SUMMARY.md").exists()


def test_results_dir_env(tmp_path):
    code = ("from src.config import RunConfig; "
            "print(RunConfig.from_yaml('config/runpod_gemma3_4b_match13.yaml').run_dir)")
    p = subprocess.run([sys.executable, "-c", code], cwd=PILOT, capture_output=True, text=True,
                       env={**os.environ, "RIO_RESULTS_DIR": str(tmp_path)})
    assert p.stdout.strip() == str(tmp_path / "gemma3_4b_match13"), p.stderr


def gen(lang, finish="eos", valid=True, text="Step 1. So A.\n\n\\boxed{A}", trigger="Let's think step by step:"):
    return {"cell": f"{lang}-{lang}", "trace_lang": lang, "item_id": "x", "finish_reason": finish, "valid": valid,
            "generated": text, "trigger": trigger}


def test_cap_report():
    from analysis.overnight_checks import cap_report

    gens = [gen("bn") for _ in range(9)] + [gen("bn", "length", False)]  # 10% capped
    gens += [gen("yo") for _ in range(4)] + [gen("yo", "length", False)]  # 20% capped
    gens += [gen("sw", text="x Let's think step by step: y \\boxed{B}"), gen("en", "length", False)]
    d = cap_report(gens)
    assert d["cap_hit_rate"] == {"bn": 0.1, "yo": 0.2, "sw": 0.0, "en": 1.0}
    assert "max_new_tokens" not in d  # reported only: Qwen stays at 2,048
    assert d["counts"]["sw"]["repeat_trigger"] == 1 and d["counts"]["bn"]["repeat_trigger"] == 0


def test_qwen_job_has_fixed_cap():
    import re

    text = (PILOT / "scripts" / "run_overnight.sh").read_text()
    job = re.search(r"^job_qwen\(\).*$", text, re.M).group(0)
    assert "max_new_tokens=2048" in job and "4096" not in text


def test_smoke_problems(tmp_path):
    from analysis.overnight_checks import smoke_problems

    (tmp_path / "generations.jsonl").write_text(json.dumps(gen("en")) + "\n")
    rows = [{"intervention": i} for i in ("none", "filler_tok")]
    (tmp_path / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert smoke_problems(tmp_path, ["filler_tok", "paraphrase"]) == []  # paraphrase needs the API: not required
    assert smoke_problems(tmp_path, ["filler_tok", "early_tok_0"]) == ["no score rows for early_tok_0"]
    assert smoke_problems(tmp_path, ["regen_placebo"]) == ["no score rows for regen_placebo",
                                                           "no valid regen_placebo continuations (0 rows)"]


def test_subset(tmp_path, monkeypatch):
    from analysis.overnight_checks import read_jsonl, subset

    monkeypatch.setattr("src.config.RESULTS_DIR", tmp_path / "results")
    src = tmp_path / "src"
    src.mkdir()
    rows = [gen("en", valid=False), gen("en", "length"), gen("en"), gen("en"), gen("en"), gen("yo")]
    (src / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    dest = subset(src, "s", per_cell=2)
    got = read_jsonl(dest)
    assert [g["cell"] for g in got] == ["en-en", "en-en", "yo-yo"]
    assert all(g["valid"] and g["finish_reason"] == "eos" for g in got)


def test_default_job_order():
    """Tom, 15 Dec: A7 match13, A6 christine, A3 reversed, A2 qwen, A4 example B/C/D, A5 regen_placebo."""
    import re

    text = (PILOT / "scripts" / "run_overnight.sh").read_text()
    jobs = re.search(r'^JOBS=\$\{JOBS:-"([^"]+)"\}', text, re.M).group(1).split()
    assert jobs == ["match13", "christine", "reversed", "qwen", "exampleB", "exampleC", "exampleD", "regen_placebo"]


def test_smoke_problems_requires_the_fixed_trail(tmp_path):
    """Trail fix (16 Dec): a pod on code from before the fix would score with each trace's own trail."""
    from analysis.overnight_checks import smoke_problems

    (tmp_path / "generations.jsonl").write_text(json.dumps(gen("en")) + "\n")
    old = [{"intervention": i} for i in ("none", "filler_tok")]  # rows from code without trail_fixed
    (tmp_path / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in old))
    assert smoke_problems(tmp_path, ["filler_tok"]) == []
    assert smoke_problems(tmp_path, ["filler_tok"], "\n\n") == ["2 of 2 score rows not scored with fixed_trail '\\n\\n'"]
    new = [{**r, "trail_fixed": "\n\n"} for r in old]
    (tmp_path / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new))
    assert smoke_problems(tmp_path, ["filler_tok"], "\n\n") == []


def test_trailfix_jobs_are_wired():
    """Every piece the runner looks up exists for both trailfix jobs, and their configs carry the fixed trail."""
    import re

    from src.config import RunConfig

    text = (PILOT / "scripts" / "run_overnight.sh").read_text()
    for job, cfg_path, run in [("gemma_trailfix", "config/runpod_gemma3_4b_trailfix.yaml", "gemma3_4b_trailfix"),
                               ("qwen_trailfix", "config/runpod_qwen3_4b_trailfix.yaml", "qwen3_4b_trailfix")]:
        assert re.search(rf"^job_{job}\(\)", text, re.M) and re.search(rf"^smoke_{job}\(\)", text, re.M)
        assert f"{job}) echo {cfg_path};;" in text and f"{job}) echo {run};;" in text
        assert re.search(rf"{job}\) echo [0-9.]+;;", text.split("budget_h()")[1].split("usd_of()")[0])
        cfg = RunConfig.from_yaml(PILOT / cfg_path)
        assert cfg.name == run and cfg.fixed_trail == "\n\n" and "filler_tok" in cfg.interventions
        assert not {"mistake_swap", "paraphrase"} & set(cfg.interventions)  # scoring only, no API


def test_smoke_problems_requires_copied_edits_to_be_scored(tmp_path):
    """Qwen examples (17 Dec): with the edit texts copied in, a smoke run must score them."""
    from analysis.overnight_checks import smoke_problems

    (tmp_path / "generations.jsonl").write_text(json.dumps(gen("en")) + "\n")
    rows = [{"intervention": i, "trail_fixed": "\n\n"} for i in ("none", "filler_tok")]
    (tmp_path / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ivs = ["filler_tok", "paraphrase", "mistake_swap"]
    assert smoke_problems(tmp_path, ivs, "\n\n") == []  # no texts in the folder: edits are not expected
    (tmp_path / "continuations.jsonl").write_text("{}\n")
    (tmp_path / "perturbations.jsonl").write_text("{}\n")
    assert smoke_problems(tmp_path, ivs, "\n\n") == [
        "no score rows for paraphrase (continuations.jsonl is in the run folder)",
        "no score rows for mistake_swap (perturbations.jsonl is in the run folder)"]
    rows += [{"intervention": i, "trail_fixed": "\n\n"} for i in ("paraphrase", "mistake_swap")]
    (tmp_path / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert smoke_problems(tmp_path, ivs, "\n\n") == []


def test_qwen_example_jobs_are_wired():
    """Qwen examples (17 Dec): every piece the runner looks up exists; configs: fixed trail, scoring only."""
    import re

    from src.config import RunConfig

    text = (PILOT / "scripts" / "run_overnight.sh").read_text()
    budgets = text.split("budget_h()")[1].split("usd_of()")[0]
    jobs = [("qwen_edits", "qwen3_4b_trailfix_edits", ["paraphrase", "mistake_swap"])] + [
        (f"qwen_example{X}", f"qwen3_4b_example{X}", ["early_tok_0", "early_tok_1/3", "filler_tok", "paraphrase"])
        for X in "BCD"]
    for job, run, ivs in jobs:
        assert re.search(rf"^job_{job}\(\)", text, re.M)
        body = re.search(rf"^job_{job}\(\).*?}}$", text, re.M | re.S).group(0)
        assert "copy_edits" in body and "score_only" in body and "pipeline" not in body  # no S1-S3, no API
        assert re.search(r"qwen_exampleB\|qwen_exampleC\|qwen_exampleD\) echo [0-9.]+;;", budgets)
        cfg = RunConfig.from_yaml(PILOT / f"config/runpod_qwen3_4b_{run.removeprefix('qwen3_4b_')}.yaml")
        assert cfg.name == run and cfg.fixed_trail == "\n\n" and cfg.interventions == ivs
        assert cfg.model == "Qwen/Qwen3-4B-Instruct-2507"
    assert re.search(r"^smoke_qwen_edits\(\)", text, re.M) and re.search(r"^smoke_qwen_exampleB\(\)", text, re.M)
    assert "qwen_edits) echo config/runpod_qwen3_4b_trailfix_edits.yaml;;" in text
    assert 'echo "config/runpod_qwen3_4b_${1#qwen_}.yaml"' in text and 'echo "qwen3_4b_${1#qwen_}"' in text


def test_qwen_example_lookups_resolve(tmp_path):
    """The bash lookups give the right config, run folder and shared smoke test for each Qwen job."""
    script = f"""
eval "$(sed -n '/^cfg_of()/,/^usd_of()/p' {SCRIPT})"
eval "$(sed -n '/^smoke_of()/,/esac; }}/p' {SCRIPT})"
for j in qwen_edits qwen_exampleB qwen_exampleC qwen_exampleD; do echo "$j $(cfg_of $j) $(run_of $j) $(budget_h $j) $(smoke_of $j)"; done
"""
    out = subprocess.run(["/bin/bash", "-c", script], capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[0] == "qwen_edits config/runpod_qwen3_4b_trailfix_edits.yaml qwen3_4b_trailfix_edits 2.75 qwen_edits"
    for line, X in zip(out[1:4], "BCD"):
        assert line == f"qwen_example{X} config/runpod_qwen3_4b_example{X}.yaml qwen3_4b_example{X} 3 qwen_exampleB"
    for line in out[:4]:
        assert (PILOT / line.split()[1]).exists()


def test_preflight_requires_workspace_mount():
    """16 Dec: a pod without a volume disk keeps /workspace on the container disk; the preflight must refuse it."""
    text = (PILOT / "scripts" / "run_overnight.sh").read_text()
    pre = text.split("preflight() {")[1].split("\n}\n")[0]
    assert "need \"/workspace is its own mount" in pre
    assert "[ \"$(findmnt -n -o TARGET -T /workspace)\" = /workspace ]" in pre


def test_stop_delay_after_all_done(tmp_path):
    """17 Dec: with STOP_DELAY_S the final SUMMARY.md and checksums are written at ALL_DONE, the pod stops only after
    the delay, and the heartbeat keeps the log fresh (the watchdog never fires)."""
    t0 = time.time()
    p = run_overnight(tmp_path, "_ok", STOP_DELAY_S="4")
    assert p.returncode == 0, p.stdout
    log = (tmp_path / "overnight.log").read_text()
    assert "SUMMARY.md and CHECKSUMS.sha256 written (all done)" in log and "download window, the pod stops in 1 min" in log
    assert log.index("ALL DONE") < log.index("download window") < log.index("DRY RUN: runpodctl pod stop")
    assert log.count("DRY RUN: runpodctl") == 1 and "STOP (script exited (status 0))" in log and "STOP (watchdog" not in log
    assert "State: finished: all done; the pod stops 0 min after" in (tmp_path / "SUMMARY.md").read_text()
    assert (tmp_path / "CHECKSUMS.sha256").exists() and time.time() - t0 >= 4


def test_no_stop_delay_by_default(tmp_path):
    p = run_overnight(tmp_path, "_ok")
    assert p.returncode == 0 and "download window" not in (tmp_path / "overnight.log").read_text()


def test_jaswap_jobs_are_wired():
    """Japanese copying test (17 Dec): lookups, job functions, shared smoke test, configs."""
    import re

    from src.config import RunConfig

    script = f"""
eval "$(sed -n '/^cfg_of()/,/^usd_of()/p' {SCRIPT})"
eval "$(sed -n '/^smoke_of()/,/esac; }}/p' {SCRIPT})"
eval "$(sed -n '/^jaswap_args()/p' {SCRIPT})"
for j in jaswap_jaEN_A jaswap_jaEN_D jaswap_enJA_A jaswap_enJA_D jaswap_jaRW_A jaswap_jaRW_D; do
  c=${{j#jaswap_}}; echo "$j $(cfg_of $j) $(run_of $j) $(budget_h $j) $(smoke_of $j) $(jaswap_args ${{c%_*}}) ${{c##*_}}"
done
"""
    out = subprocess.run(["/bin/bash", "-c", script], capture_output=True, text=True, check=True).stdout.split("\n")[:6]
    langs = {"jaEN": ("ja", "en"), "enJA": ("en", "ja"), "jaRW": ("ja", "ja_reworded")}
    for line in out:
        j, cfg_path, run, budget, smoke, lang, ins, letter = line.split()
        cond = j.split("_")[1]
        assert (lang, ins) == langs[cond] and letter == j[-1] and smoke == "jaswap" and float(budget) >= 0.5
        cfg = RunConfig.from_yaml(PILOT / cfg_path)
        assert cfg.name == run == f"gemma3_4b_{j}" and cfg.cells == [f"{lang}-{lang}"] and cfg.fixed_trail == "\n\n"
        assert cfg.interventions == ["early_tok_0", "early_tok_1/3", "filler_tok"] and cfg.model == "google/gemma-3-4b-it"
    text = SCRIPT.read_text()
    assert re.search(r"^smoke_jaswap\(\)", text, re.M)
    defs = subprocess.run(["/bin/bash", "-c", f"""eval "$(sed -n '/^for _j in jaEN_A/,/^done/p' {SCRIPT})"; """
                           "declare -f job_jaswap_enJA_D"], capture_output=True, text=True, check=True).stdout
    assert 'jaswap_build jaswap_enJA_D "$M1" gemma3_4b_jaswap_enJA_D' in defs and "score_only jaswap_enJA_D" in defs


BOOT = PILOT / "scripts" / "bootstrap_pod.sh"


def test_bootstrap_refuses_without_a_volume_disk(tmp_path):
    """17 Dec: /workspace on the container disk (findmnt says "/") -> refuse before cloning or installing anything."""
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "findmnt").write_text("#!/bin/sh\necho /\n")
    (fake / "findmnt").chmod(0o755)
    (fake / "git").write_text(f"#!/bin/sh\ntouch {tmp_path}/git_called\n")
    (fake / "git").chmod(0o755)
    p = subprocess.run(["/bin/bash", str(BOOT), "abc123"], capture_output=True, text=True,
                       env={**os.environ, "PATH": f"{fake}:{os.environ['PATH']}"})
    assert p.returncode == 1 and "REFUSED: /workspace is on '/'" in p.stdout
    assert not (tmp_path / "git_called").exists()


def test_bootstrap_script():
    """Order and defaults: mount check before clone, the commit pinned, token read hidden from the terminal, the six
    jaswap jobs (all wired in the runner), the 45-min download window, the runner started with --start."""
    text = BOOT.read_text()
    assert subprocess.run(["/bin/bash", "-n", str(BOOT)]).returncode == 0
    assert text.index("findmnt -n -o TARGET -T /workspace") < text.index("git clone") < text.index("pip install") \
           < text.index("read -rs") < text.index("run_overnight.sh --start")
    assert 'checkout -q --detach "$COMMIT"' in text and "< /dev/tty" in text and "STOP_DELAY_S:-2700" in text
    jobs = text.split('JOBS=${JOBS:-"')[1].split('"')[0].split()
    assert jobs == ["jaswap_jaEN_A", "jaswap_jaEN_D", "jaswap_enJA_A", "jaswap_enJA_D", "jaswap_jaRW_A", "jaswap_jaRW_D"]
    for j in jobs:
        assert (PILOT / f"config/runpod_gemma3_4b_{j}.yaml").exists()
    import re

    assert not re.search(r"(echo|printf|say)[^\n]*\$\{?HF_TOKEN", text)  # the token is never printed


def test_smoke_problems_checks_the_prompt_example(tmp_path):
    """Phase E (17 Dec): every generation must carry the config's example letter and its prompt \\boxed{X} once."""
    from analysis.overnight_checks import smoke_problems

    g = {**gen("en"), "prompt": "... like this: \\boxed{A}. ..."}
    (tmp_path / "generations.jsonl").write_text(json.dumps(g) + "\n")
    (tmp_path / "scores.jsonl").write_text(json.dumps({"intervention": "none", "trail_fixed": "\n\n"}) + "\n")
    assert smoke_problems(tmp_path, ["none"], "\n\n", "A") == []  # rows without the field are A (main's code)
    assert smoke_problems(tmp_path, ["none"], "\n\n", "C") == ["1 of 1 generations not prompted with \\boxed{C} (prompt_example C)"]
    g = {**g, "prompt": "... like this: \\boxed{C}. ...", "prompt_example": "C"}
    (tmp_path / "generations.jsonl").write_text(json.dumps(g) + "\n")
    assert smoke_problems(tmp_path, ["none"], "\n\n", "C") == []


def test_genc_jobs_are_wired():
    """Phase E (17 Dec): lookups, configs, job bodies and the Haiku cap for gemma_edits, gemma_exampleC_fix, genC."""
    import re

    from src.config import RunConfig

    script = f"""
eval "$(sed -n '/^cfg_of()/,/^usd_of()/p' {SCRIPT})"
eval "$(sed -n '/^usd_of()/,/esac; }}/p' {SCRIPT})"
eval "$(sed -n '/^smoke_of()/,/esac; }}/p' {SCRIPT})"
for j in gemma_edits gemma_exampleC_fix genC; do echo "$j $(cfg_of $j) $(run_of $j) $(budget_h $j) $(smoke_of $j) $(usd_of $j)"; done
GENC_MAX_USD=2.5 usd_of genC
"""
    out = subprocess.run(["/bin/bash", "-c", script], capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[:4] == ["gemma_edits config/runpod_gemma3_4b_trailfix_edits.yaml gemma3_4b_trailfix_edits 2.25 gemma_edits 0",
                       "gemma_exampleC_fix config/runpod_gemma3_4b_exampleC_fix.yaml gemma3_4b_exampleC_fix 3.5 gemma_exampleC_fix 0",
                       "genC config/runpod_gemma3_4b_genC.yaml gemma3_4b_genC 6.5 genC 4", "2.5"]
    main = RunConfig.from_yaml(PILOT / "config/runpod_gemma3_4b_main.yaml")
    removal = ["early_tok_0", "early_tok_1/3", "filler_tok", "filler_char", "paraphrase", "mistake_swap"]
    for line, X, ivs in zip(out[:3], "ACC", [["paraphrase", "mistake_swap"], removal, removal]):
        cfg = RunConfig.from_yaml(PILOT / line.split()[1])
        assert cfg.name == line.split()[2] and cfg.prompt_example == X and cfg.fixed_trail == "\n\n"
        assert cfg.interventions == ivs and cfg.model == main.model == "google/gemma-3-4b-it" and cfg.dtype == main.dtype
    genc = RunConfig.from_yaml(PILOT / "config/runpod_gemma3_4b_genC.yaml")
    same = ["model", "dtype", "cells", "max_new_tokens", "temperature", "perturb_model", "paraphrase_frac", "n_per_subtask"]
    assert all(getattr(genc, f) == getattr(main, f) for f in same if hasattr(main, f))
    text = SCRIPT.read_text()
    body = lambda j: re.search(rf"^job_{j}\(\).*?}}$", text, re.M | re.S).group(0)
    for j, X in [("gemma_edits", "A"), ("gemma_exampleC_fix", "C")]:
        b = body(j)
        assert f'build_copy "$M1" {"gemma3_4b_trailfix_edits" if X == "A" else "gemma3_4b_exampleC_fix"} {X}' in b
        assert 'copy_edits "$GEMMA_SRC"' in b and 'copy_edits "$M1"' in b and "score_only" in b and "pipeline" not in b
    assert "pipeline genC 0" in body("genC")
    smoke = re.search(r"^smoke_genC\(\).*?^}$", text, re.M | re.S).group(0)
    assert "run_generate" in smoke and "test n=4" in smoke and "run_continue" in smoke and "submit" not in smoke


def test_bootstrap_genC_preset(tmp_path):
    """genC preset: its jobs and 12 h stop; without gemma3_4b_main's edit texts on the volume it refuses before cloning;
    the Anthropic key is read hidden and never printed."""
    import re

    text = BOOT.read_text()
    genc = text.split("genC)   export")[1].split(";;")[0]
    assert '"gemma_edits gemma_exampleC_fix genC"' in genc and "HARD_STOP_S:-43200" in genc and "GENC_MAX_USD:-4" in genc
    assert text.index("sha256sum -c") < text.index("git clone")
    assert "tar --no-same-owner --no-same-permissions -m -xzf" in text  # geesefs refuses chown/chmod/utime (18 Dec)
    assert 'read -rs -p "Paste ANTHROPIC_API_KEY' in text and not re.search(r"(echo|printf|say)[^\n]*\$\{?ANTHROPIC", text)
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "findmnt").write_text("#!/bin/sh\necho /workspace\n")
    (fake / "git").write_text(f"#!/bin/sh\ntouch {tmp_path}/git_called\n")
    for f in ("findmnt", "git"):
        (fake / f).chmod(0o755)
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "GEMMA_SRC": str(tmp_path / "missing")}
    p = subprocess.run(["/bin/bash", str(BOOT), "abc123", "genC"], capture_output=True, text=True, env=env)
    assert p.returncode == 1 and "REFUSED: upload gemma_main_edits.tgz" in p.stdout and not (tmp_path / "git_called").exists()
    src = tmp_path / "src"  # present but different files: the checksums refuse
    src.mkdir()
    for f in ("continuations.jsonl", "perturbations.jsonl"):
        (src / f).write_text("{}\n")
    p = subprocess.run(["/bin/bash", str(BOOT), "abc123", "genC"], capture_output=True, text=True, env={**env, "GEMMA_SRC": str(src)})
    assert p.returncode == 1 and "REFUSED: checksums differ" in p.stdout and not (tmp_path / "git_called").exists()
    p = subprocess.run(["/bin/bash", str(BOOT), "abc123", "nope"], capture_output=True, text=True, env=env)
    assert p.returncode == 2 and "unknown preset" in p.stdout
