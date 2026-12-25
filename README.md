# TensorNets Nursery

![TensorNets logo](assets/tensornets.svg)

A distributed training prototype with a coordinator, browser-based control panel and three expert slots.

## Server setup

```sh
./setup.sh
# Or install and run as a persistent systemd user service:
./setup.sh --systemd
```

Setup creates a Python environment with CPU PyTorch, Flask and Waitress for the coordinator, reusing an existing `.venv` if it already contains PyTorch. It detects the local IPv4 address using the routing table, generates a persistent random token, and prints the panel URL, bind address and Tailscale IP (if available). Without `--systemd`, the server runs in the foreground. The token is retained across setup runs. Use `--host <IPv4>` and `--port <port>` to override the detected values. `--init-only` initializes settings without starting the service; `--no-install` uses an existing Python environment with PyTorch. Use `--corpus /path/to/file.txt` to copy a new corpus, or upload it through the panel.

The optional systemd user unit `tensornets.service` is created in `$XDG_CONFIG_HOME/systemd/user/` (default: `~/.config/systemd/user/`), enabled and started. No root privileges are required. If the user service manager is unavailable, the unit remains in place and setup reports the error. To keep the service running *after logging out*, an administrator can explicitly enable lingering with `loginctl enable-linger "$USER"`; setup does not change this setting.

```sh
systemctl --user status tensornets.service
systemctl --user restart tensornets.service
journalctl --user -u tensornets.service -f
systemctl --user disable --now tensornets.service
```

## Dynamic instance roles

Run the same `./setup.sh --systemd` on each participating machine. The control panel is available on each instance, and roles can be configured persistently under **Instance roles**. The default is coordinator + local worker.

- **Coordinator (master server for the local cluster):** manages jobs, the corpus and registered workers.
- **Worker with local coordinator:** the machine can train locally as needed without a second CLI process. Both roles can be enabled simultaneously.
- **Worker with remote coordinator:** select a remote target and enable the worker role. Enter the coordinator's IP:port and cluster token in the worker's own panel, then click **Connect to coordinator**. The worker immediately registers with the coordinator, where you can enable it and assign a slot. No separate pairing window or unconditional acceptance of unknown computers is required; established connections are saved.
- **Panel only:** disable both roles. The web interface remains available, but the coordinator API does not accept training jobs.

Changing roles does not require restarting the service. A local worker with an assigned job and a coordinator with running or queued jobs cannot be disabled in the middle of training. For remote workers, the supervisor waits until the current job finishes before switching processes. Changing the network bind address or port still requires a restart.

To migrate from the earlier standalone worker process, stop the old process when it is idle, then start the unified instance. Existing pairing settings are reused for the remote target. On a machine with GPU-enabled PyTorch already installed (such as Mintference), ensure setup uses the same Python environment, for example the existing `.venv`.

## Control panel

The responsive dashboard separates overview and loss curves, workers, network settings, and training data. Workers register themselves with the coordinator. The sidebar provides instance roles and navigation.

- Open the panel URL and enter the token shown during setup. Do not share the token publicly.
- Configure the local bind IP, port and advertised worker address. Active socket bindings change only after a restart; the panel indicates when a restart is required.
- Set an optional WAN IP and a list of master server URLs with a selected index (zero-based). These are **persistent settings only**, intended for future master server integration; no external requests, forwarding, public registration or automatic public IP lookup take place.
- Upload a UTF-8 training corpus (larger than 20 KB, up to 50 MB through the panel). An existing corpus can be explicitly replaced before the first training run; once weights exist, replacement is blocked.
- Workers appear automatically once authenticated with this coordinator. Select slot 0, 1 or 2, enable the worker and save the assignment. Then launch trunk, expert and baseline training. Training runs in separate worker processes.

## Live log console

Click **Log console** in the upper-right corner to open the slide-out event console. It records actual connections, role and slot changes, job start and completion, training steps and loss, merges, uploads and errors. Worker instances also display output from their supervised worker process. Filtering, pausing (display only, not training), clearing (local display only), auto-scroll and TXT export are available. The authenticated server retains the last 1,000 events in memory; restarting creates a fresh log buffer. Tokens, corpus contents and inference contents are not intentionally written to the console.

## Inference and export

After a successful merge, the coordinator atomically saves `run/merged.safetensors`: the trunk, the accepted expert slots and the trained router weights (if present). The architecture and slot list are stored as Safetensors metadata. This is a self-contained snapshot of the TensorNets model format, not automatically a Hugging Face or GGUF model. Existing training weights (`trunk.pt`, `expert*.pt`, `baseline.pt`) remain compatible; rerun the merge to export a model that was merged before this feature was introduced.

Open **Inference** in the panel to generate text continuations. Select the trunk, an individual expert extension, the merged model or the centrally trained baseline. **Compare trunk and merged model** runs both models with identical prompts and sampling parameters. Temperature 0 uses greedy decoding; otherwise, top-k sampling and the seed control generation. The model generates UTF-8 bytes and may produce invalid characters or nonsensical continuations. This tests the actual trained weights, rather than a chatbot or external language model. The download button provides the exact `merged.safetensors` file.

## Workers

By default, the coordinator starts a local worker as a separate supervised Python process. It appears as `<hostname> (local)` in the panel, initially without a slot or permission to train. No pairing or second terminal is needed. The local worker uses the coordinator's Python/PyTorch environment (CPU by default). An existing GPU/ROCm-enabled PyTorch installation is detected automatically to the extent supported by `core.device()`. To run a dedicated coordinator, use `python server.py --no-local-worker`; force CPU training with `--local-worker-device cpu`.

### Legacy CLI pairing

Previously paired workers continue to function. New workers can register through the remote worker role in their own panel or the manual connection method below. The legacy pairing API remains available for backward compatibility.

### Manual connection (still supported)

On each worker, install Python 3.10+ and PyTorch appropriate for its hardware (`pip install torch` or the appropriate CPU/CUDA version in its *own* virtual environment). From the TensorNets directory:

```sh
TN_TOKEN='<token from setup>' python node.py http://<server-ip>:8700
```

The hostname is detected automatically; optionally set `--name Mintference`. Use `--device cpu` to force CPU execution; otherwise CUDA is tested. Without `--slot`, the worker waits for approval in the control panel. Existing invocations with `--slot 0|1|2` remain supported; a saved panel assignment takes precedence when reconnecting. Workers are not accessed or provisioned automatically via SSH.

Training workflow: train the trunk on a capable device, assign experts to the three slots and train them, train the baseline for comparison, then evaluate and merge the experts. Jobs, curves and active job state remain in memory, while weights persist in `run/`. Settings and the token are stored in `.tensornets/` with owner-only access. Tokens, corpus data and model weights are excluded from Git.

**Use only on a private LAN or Tailnet.** HTTP without TLS is not suitable for a public service. For Tailscale, use `./setup.sh --host <Tailscale-IP>`; address detection reports the available IP without changing VPN or firewall rules. Automatic LAN detection falls back to localhost if no suitable route is available.
