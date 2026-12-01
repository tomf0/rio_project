# Running on Runpod

How to use our shared Runpod account to run code on a GPU. You don't need Claude or any AI
tool: everything below happens in the browser and in a terminal.

## Ground rules (shared budget: about £200)

- **You pay for every minute a Pod exists.** A running Pod charges for its GPU. A stopped Pod
  still charges a little for its disk. Only a **terminated** Pod costs nothing.
- **Before you start a Pod,** do the sum: the price per hour shown on the GPU card × how many
  hours you expect.
- **When you finish,** copy your results off the Pod, then **Terminate** it. Check the Pods page
  shows nothing running.
- **If the balance reaches zero,** Runpod stops every Pod and deletes their files. If it stays
  unpaid for 15 days, the `rio-models` volume is deleted too.

## 1. Join the team (once)

1. Make a free account at https://console.runpod.io/signup, using the gmail I invited.
2. Open the invite link I sent you and click **Join Team**.
3. In the console, check that the **team** account is selected, not your personal one (account
   menu, top right). Pods started under the team are paid from our shared balance; you don't
   need a card. A Pod started while your personal account is selected bills your own card instead.

## 2. Start a Pod

1. **Pods → Deploy.**
2. **Pick a GPU.** A 48 GB card (A40, L40S, RTX A6000) is plenty for our 4B–8B models. If one is
   out of stock, pick another type or region.
3. **Template:** a standard **Runpod PyTorch** template (Python, CUDA, PyTorch and JupyterLab
   already installed).
4. **Storage:** attach our global volume **`rio-models`** (Storage page → `rio-models` →
   **Configure Pod with volume**, or pick it while deploying). Set its **mount path to
   `/models`**, not the default `/workspace`. The volume is for model weights only: the first
   Pod that loads a model downloads it there (via `HF_HOME` below), and later Pods reuse it
   instead of downloading again. It works in every region, and its first 100 GB is free. It is
   slow at writes, so code, packages and results go in `/workspace`, the Pod's own disk.
5. **Environment variables** (Edit Template / Environment Variables):
   - `HF_HOME` = `/models/hf`, so Hugging Face downloads land on the volume and are reused next
     time;
   - `HF_TOKEN`, plus `ANTHROPIC_API_KEY` if the run uses Claude. Use the account secrets
     (`{{ RUNPOD_SECRET_HF_TOKEN }}`) rather than pasting keys in.
6. Choose **On-Demand**, not Spot/Interruptible (Spot is cheaper but can be killed mid-run), then
   **Deploy**. Billing starts now.

## 3. Connect to it

On the Pod, click **Connect**. Any of these works:

- **JupyterLab**: notebook and terminal in the browser, like Kaggle or Colab.
- **Web terminal**: a command line in the browser.
- **SSH**: copy the command shown into your own terminal. VS Code's Remote-SSH extension then
  lets you edit files on the Pod as if they were local.

## 4. Get the code

The code comes from GitHub; nothing is uploaded by hand. In the Pod's terminal:

```bash
nvidia-smi                       # check the GPU is there
cd /workspace
git clone https://github.com/tomf0/rio_project.git   # first time
cd rio_project
git pull                         # later times: fetch the latest code
```

Only code that has been pushed to GitHub reaches the Pod: push from your laptop first.

## 5. Run

Run inside `tmux`, so the job keeps going if your browser closes or the connection drops:

```bash
tmux new -s run                  # opens a session called "run"
cd /workspace/rio_project/<experiment folder>
pip install -r requirements.txt  # or the install line in that experiment's README
python -m ...                    # the run command from that experiment's README
```

- Leave it running: press **Ctrl-b**, then **d**.
- Come back later: `tmux attach -t run`.
- Watch the GPU: `nvidia-smi` (or `watch -n 5 nvidia-smi`).

## 6. Get the results off

Pick one:

- **JupyterLab:** right-click the file or folder → **Download**. Zip a folder first with
  `zip -r results.zip results/<run>`.
- **scp** from your laptop's terminal, using the SSH details from **Connect**:
  `scp -P <port> root@<ip>:/workspace/rio_project/<path>/results.zip .`
- **Push to GitHub** from the Pod, for small result files.

## 7. Finish

- **Terminate** the Pod when you are done. Everything in `/workspace` is deleted. Only the model
  weights on `/models` survive.
- **Stop** only if you will come back soon and need its files. A stopped Pod still charges for
  its disk, and when you restart it the same GPU may not be free.
- Check the Pods page shows nothing left running.

## If something goes wrong

- **No GPU available:** pick another GPU type or region.
- **CUDA out of memory:** pick a GPU with more memory, or lower the batch size in the config.
- **`nvidia-smi` shows no GPU:** terminate the Pod and deploy a new one.
- **Run died when the browser closed:** it was not inside `tmux`. Start it again inside `tmux`;
  our runners resume from the rows already written.
