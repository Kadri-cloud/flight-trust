# Running flight-trust on a Runpod pod

A pod bills by the second for as long as it runs, even when it sits idle. For now the only job is the
**timing check** (about 15 to 25 minutes of running, plus a few minutes of setup). The real sweep
comes later, after you agree to it. Its commands will be added here then.

## 1. Deploy a pod (Runpod website)

- Buy credits first. Then go to **Pods → Deploy**.
- **GPU:** one GPU with at least 16 GB, for example an RTX 4090, RTX 3090, RTX A5000 or RTX 4000 Ada.
  Our models are small, and model P is held back by how fast the CPU hands work to the GPU, so a
  bigger, dearer GPU may not be faster. The timing check tells us.
- Note the **vCPUs**, the RAM and the price per hour on the GPU's card.
- **CUDA version filter:** set it to **13.0 or newer**. The setup script stops on an older driver.
- **Template:** an official Runpod PyTorch template ("Runpod Pytorch" with a version number). Any
  recent version works, because the setup script installs its own Python and torch.
- **Volume disk:** 20 GB, at `/workspace`. It keeps its files when the pod is stopped.
- **GPU count:** 1. Use **On-Demand**, not Spot, which can be cut off.

## 2. Set up

Click **Connect**, then open the **web terminal** (or JupyterLab and its Terminal). Run:

```bash
cd /workspace && git clone https://github.com/Kadri-cloud/flight-trust.git
bash flight-trust/scripts/runpod_setup.sh
```

The first time, this takes a few minutes. It installs Python 3.11.15 and torch 2.14.1+cu130, the
same as the laptop. It then stops at the data check, saying `data/flights.pt is missing`. That is
expected until step 3.

## 3. Copy data/flights.pt to the pod (about 500 MB)

**Way A, runpodctl:**
- On the laptop, get the Windows `runpodctl.exe` from https://github.com/runpod/runpodctl#install.
- In PowerShell on the laptop:
  ```powershell
  cd C:\Users\kadri\Desktop\flight-trust\data
  runpodctl send flights.pt
  ```
  It prints a one-time code. Keep it private: anyone who has it can take the file.
- In the pod's terminal:
  ```bash
  cd /workspace/flight-trust/data && runpodctl receive <code>
  ```

**Way B, JupyterLab:** **Connect → JupyterLab**. Open `flight-trust/data` in the file panel, drag
`flights.pt` in, and wait until the upload has finished.

If runpodctl asks for an API key, use Way B. Do not make a key for this.

Then check the file. Do not regenerate it on the pod.

```bash
cd /workspace/flight-trust && bash scripts/runpod_setup.sh
```

It should end with `data OK ... (sha256 553b1adb265d0141)` and `Ready`.

## 4. Timing check

```bash
cd /workspace/flight-trust && .venv/bin/python -m models.timing
```

- **What it runs:** model U in one process, then model P in 1, 2 and 4 processes at once. It uses
  the validation flights only; the test flights are not used.
- **What it prints:** the CPU, the vCPUs and the GPU; then, for each process, updates per second
  and peak GPU memory.
- **Where it saves:** `runs_timing/<time>/timing.md`.

## 5. Copy the results back to the laptop

In the pod's terminal:

```bash
cd /workspace/flight-trust && runpodctl send runs_timing
```

On the laptop, receive into a folder outside the repo, so nothing there is overwritten:

```powershell
mkdir C:\Users\kadri\Desktop\pod_results; cd C:\Users\kadri\Desktop\pod_results
runpodctl receive <code>
```

Or, in JupyterLab, right-click `timing.md` and choose **Download**.

## 6. Stop or terminate the pod (Runpod website, Pods page)

Do this as soon as the results are on the laptop.

- **Stop:** the GPU stops billing. The volume disk keeps its files and costs a little storage while
  stopped. A stopped pod may not get its GPU back at once. After a Start, run
  `bash /workspace/flight-trust/scripts/runpod_setup.sh` again first: it reinstalls uv and keeps the rest.
- **Terminate:** this deletes the pod and its disk. Nothing bills after that.

For the timing check alone, terminate once `timing.md` is on the laptop.

## Measured, 22 December 2026 (RTX 4090, AMD EPYC 7C13, 16 vCPU, $0.90 an hour)

| Processes at once | Updates/s, total | Updates/s, each |
| --- | --- | --- |
| U x1 | 18.0 | 18.0 |
| P x1 | 2.3 | 2.3 |
| P x4 | 9.6 | 2.4 |
| P x8 | 12.3 | 1.5 |
| P x8 with NVIDIA MPS | 18.8 | 2.35 |

- MPS lets processes overlap on the GPU instead of taking turns. For the three seeds compared (0, 3, 7),
  losses and errors at update 400 were identical with and without it. Start it before the runs:
  `export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mpslog; mkdir -p /tmp/mps /tmp/mpslog; nvidia-cuda-mps-control -d`
- Each P process takes about 2.46 GB of GPU memory, so 8 fit on a 24 GB card; 10 ran out of memory.
- Set **Edit Pod > Lifecycle > Stop automatically**, and keep the repo on a volume disk, so a stop keeps the runs.
