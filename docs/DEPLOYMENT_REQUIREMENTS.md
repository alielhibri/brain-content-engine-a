# Deployment Requirements & Tailscale Serve Specification

Operational deployment specification for **Brain Content Division (Content Funnel A)** on `brain-server` (Ubuntu Server 24.04, Intel i7-7600U, 2 physical cores / 4 threads, 16 GB RAM, Intel HD 620, no discrete GPU).

---

## 12 Mandatory Operational Deployment Requirements

1. **Keep Content Funnel A independent of Brain:**
   Maintain its own repository (`brain-content-engine-a`), dedicated Python virtual environment (`.venv`), local runtime state (`data/content.db`, `output/`), and standalone `systemd` unit (`deploy/brain-content-ui.service`). Do not share mutable runtime files or virtual environments with Brain's core worker processes.
2. **Verify private GitHub repository visibility and credential exclusions before publication:**
   Confirm repository visibility is private before pushing operational configs or private templates. Keep `.env`, `credentials.json`, OAuth tokens, and `data/content.db` strictly excluded via `.gitignore` and never commit API keys or secrets.
3. **Prefer private HTTPS through `tailscale serve`:**
   Bind the FastAPI review gallery strictly to loopback (`--host 127.0.0.1 --port 8787`) and publish it privately over the Tailscale tailnet using HTTPS via `tailscale serve --bg http://127.0.0.1:8787`.
4. **Never expose the review interface publicly:**
   Do not run `tailscale funnel`, do not bind `0.0.0.0` on public interfaces, and do not open port `8787` on public firewall rules (`ufw`). Access must remain restricted to authenticated tailnet devices with `BRAIN_UI_TOKEN` enabled.
5. **Run services as non-root user (`ali`):**
   Both `systemd` services (`User=ali`, `Group=ali`, `NoNewPrivileges=true`, `PrivateTmp=true`) and manual CLI render jobs must run as the unprivileged user `ali`, never as `root`.
6. **Restrict credentials to processes that require them (`chmod 600 .env`):**
   Store environment secrets in `/home/ali/brain-content-engine-a/.env` owned by `ali:ali` with `chmod 600 .env`. Only pass `EnvironmentFile=` to services that require those variables, and keep credentials out of shell history and CLI arguments.
7. **Initially allow only 1 active rendering job (`local_cpu_slots = 1`):**
   Keep `resources.local_cpu_slots = 1` across all campaign configs and templates so FFmpeg encoding never saturates all 4 hardware threads on the i7-7600U.
8. **Reduced rendering priority (`nice -n 19`):**
   Keep `resources.use_nice = true` and `resources.nice_level = 19` enabled so background video encoding yields CPU immediately to Brain's coding workers and interactive SSH/Tailscale UI traffic.
9. **Monitor CPU temperature, memory, and storage consumption:**
   Run the built-in stdlib host health guard (`python -m src.cli health`) before heavy renders and check the topbar **Host Health** indicator in the Web UI. Default thresholds: `min_disk_gb = 10.0`, `min_ram_gb = 2.0`, `warn_temp_c = 80.0`, `block_temp_c = 90.0`.
10. **Record actual API costs and rendering durations:**
    Every run must measure and persist actual LLM input/output/cached tokens, TTS character counts, estimated USD costs, and per-video render durations in `output/<run_id>/manifest.json` (never hardcoded estimates).
11. **Require explicit approval for spending and publication:**
    Publishing defaults to `--dry-run` and requires explicit `--approve` (CLI) or confirmation checkbox + QA pass + human approval (Web UI). Commercial campaign export enforces the eligibility gate (`eligible=True`) unless explicitly overridden with `--force`.
12. **Preserve structured CLI inputs, outputs, and execution receipts (`manifest.json`) for future Brain integration:**
    Keep all pipeline commands deterministic, non-interactive, and scriptable via `python -m src.cli ...`, emitting machine-readable `manifest.json` receipts and SQLite ledger rows (`data/content.db`) so Brain's orchestrator can invoke and audit Funnel A cleanly.

---

## Ubuntu 24.04 + Tailscale Serve Setup (`brain-server`)

### 1. Restrict Credentials File Permissions
```bash
cd /home/ali/brain-content-engine-a
chmod 600 .env
```

Ensure `.env` contains at minimum:
```bash
BRAIN_UI_TOKEN="<strong-random-token>"
```

### 2. Install and Enable the Loopback-Only `systemd` Service
[`deploy/brain-content-ui.service`](../deploy/brain-content-ui.service) binds strictly to `127.0.0.1:8787` as non-root user `ali`:

```bash
sudo cp /home/ali/brain-content-engine-a/deploy/brain-content-ui.service /etc/systemd/system/brain-content-ui.service
sudo systemctl daemon-reload
sudo systemctl enable --now brain-content-ui.service
sudo systemctl status brain-content-ui.service --no-pager
```

Verify loopback health locally:
```bash
curl -fsS http://127.0.0.1:8787/healthz
```

### 3. Enable Private Tailscale HTTPS Proxy (`tailscale serve`)
Proxy the loopback server over private Tailscale HTTPS (tailnet-only, never public Funnel):

```bash
sudo tailscale serve --bg http://127.0.0.1:8787
tailscale serve status
```

To inspect host health before launching a batch render:
```bash
.venv/bin/python -m src.cli health
```

To stop the Tailscale proxy if needed:
```bash
sudo tailscale serve --https=443 off
```
