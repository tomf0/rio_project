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
