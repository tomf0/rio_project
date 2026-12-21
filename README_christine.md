# Follow-up runs for Ej: Christine's version

**This is Christine's version of `README.md` and `run_for_ej.sh` (21 Dec 2026).** Tom's originals are unchanged.
It runs the same two jobs and adds, for Christine's Gemma run: environment and reproducibility checks before the long
run, the direct-answer controls pass, and a three-pod option. Use these commands, which call
`run_for_ej_christine.sh`; Tom's Qwen job runs exactly as in his version.

Two jobs: Tom's Qwen run (~6 h) and Christine's Gemma run (~51 GPU-h, split by language). **NVIDIA A40 GPUs
only**: the Gemma run checks the GPU and software versions, and that it reproduces Christine's earlier texts word for
word (~1 h), and stops with a message in its log if not. `<your token>` is a Hugging Face token whose account has
accepted the Gemma licence.

### Option 1 (fastest, about a day): three A40 pods sharing one network volume

On RunPod, create **one network volume** (50 GB) in a data centre that has A40s, then **three A40 pods attached to
it** (mounted at `/workspace`, 80 GB container disk each). The shared volume is required: Gemma picks its questions
from every language's texts, so the pods must see each other's files. Pods with separate disks would wait 24 h, then
fail. Then run one line per pod:

**Pod 1** (Gemma en, es; then Tom's Qwen run):
```bash
cd /root && { [ -d rio_project ] || git clone https://github.com/tomf0/rio_project; } && cd rio_project && HF_TOKEN=<your token> OUT=/workspace/ej_results VENV=/root/venv_gemma LANGS="en es" ALL_LANGS="en es zh ja ar bn yo" nohup bash -c 'bash run_for_ej_christine.sh gemma; bash run_for_ej_christine.sh qwen' > /workspace/pod1.log 2>&1 &
```

**Pod 2** (Gemma zh, ja, yo):
```bash
cd /root && { [ -d rio_project ] || git clone https://github.com/tomf0/rio_project; } && cd rio_project && HF_TOKEN=<your token> OUT=/workspace/ej_results VENV=/root/venv_gemma LANGS="zh ja yo" ALL_LANGS="en es zh ja ar bn yo" nohup bash run_for_ej_christine.sh gemma > /workspace/pod2.log 2>&1 &
```

**Pod 3** (Gemma ar, bn):
```bash
cd /root && { [ -d rio_project ] || git clone https://github.com/tomf0/rio_project; } && cd rio_project && HF_TOKEN=<your token> OUT=/workspace/ej_results VENV=/root/venv_gemma LANGS="ar bn" ALL_LANGS="en es zh ja ar bn yo" nohup bash run_for_ej_christine.sh gemma > /workspace/pod3.log 2>&1 &
```

- Start all three within an hour or so of each other. Each pod waits for the others' texts before its main stage.
- Follow a pod with `tail -f /workspace/pod1.log` (pod2.log, pod3.log). If a pod stops, run its line again: it resumes.
- About 17–23 h per pod. The pod that finishes Gemma last writes the Gemma tarball; pod 1's log says when Qwen is done.

### Option 2 (simplest): one A40 pod, one line, about 2.5 days

```bash
git clone https://github.com/tomf0/rio_project && cd rio_project && HF_TOKEN=<your token> nohup bash run_for_ej_christine.sh > ej.log 2>&1 &
```

Runs both jobs one after the other (`tail -f ej.log`; the same line resumes). On one pod with several A40s the same
line runs Qwen on the first GPU and shares Gemma's languages over the rest.

### Either way

- **Optional quick check first (about 1 h):** `HF_TOKEN=<your token> bash run_for_ej_christine.sh test`
- **Details of the Gemma run:** `behavioural_track/parametric_promptC/README.md`.
- **To send back:** `ej_results/qwen3_4b_genC.tar.gz` and `ej_results/gemma_promptC.tar.gz` (Option 1: in `/workspace/ej_results/`).
