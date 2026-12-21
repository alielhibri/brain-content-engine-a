"""Unit & integration tests for Commercial Campaign Registry, Host Health Guard, and Deployment Spec."""

from __future__ import annotations

import json
import re
from collections import namedtuple
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.campaigns.registry import (
    CampaignEligibilityError,
    CampaignRegistry,
    CommercialCampaign,
)
from src.cli import main as cli_main
from src.config import load_campaign_config
from src.health import check_host_health
from src.web.app import create_app

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])
_GB = 1024 ** 3


def _write_meminfo(path: Path, *, total_gb: float, avail_gb: float) -> Path:
    total_kb = int(total_gb * 1024 * 1024)
    avail_kb = int(avail_gb * 1024 * 1024)
    path.write_text(
        f"MemTotal:       {total_kb} kB\n"
        f"MemFree:        {avail_kb // 2} kB\n"
        f"MemAvailable:   {avail_kb} kB\n",
        encoding="utf-8",
    )
    return path


def _write_thermal_zone(root: Path, name: str, ztype: str, temp_millic: int) -> None:
    z = root / name
    z.mkdir(parents=True, exist_ok=True)
    (z / "type").write_text(f"{ztype}\n", encoding="utf-8")
    (z / "temp").write_text(f"{temp_millic}\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Part 1: Commercial Campaign Registry & CLI
# ---------------------------------------------------------------------------


def test_campaign_crud_eligibility_gate_and_export_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "content.db"

    # 1. Add eligible campaign via CLI
    rc = cli_main(
        [
            "campaigns", "add",
            "--name", "Whop Podcast Clips Q1",
            "--platform", "whop",
            "--brand", "AcmePod",
            "--eligible",
            "--eligibility-notes", "EU Stripe payouts confirmed",
            "--payout-model", "per_1k_views",
            "--payout-rate-usd", "2.50",
            "--max-payout-usd", "1500",
            "--remaining-budget-usd", "4200",
            "--deadline-utc", "2026-12-31T23:59:59Z",
            "--min-duration", "25",
            "--max-duration", "55",
            "--disclosures", "#ad,Paid partnership",
            "--authorized-sources", "https://youtube.com/@acmepod",
            "--priority-score", "9.5",
            "--db-path", str(db_path),
        ]
    )
    assert rc == 0

    # 2. Add ineligible campaign via CLI
    rc_inelig = cli_main(
        [
            "campaigns", "add",
            "--id", "us_only_bounty",
            "--name", "US Only Bounty",
            "--platform", "whop",
            "--brand", "USBrand",
            "--ineligible",
            "--eligibility-notes", "Requires US tax residency",
            "--payout-model", "fixed_per_video",
            "--payout-rate-usd", "50",
            "--priority-score", "2.0",
            "--db-path", str(db_path),
        ]
    )
    assert rc_inelig == 0

    # 3. List all vs --eligible-only
    capsys.readouterr()
    assert cli_main(["campaigns", "list", "--json", "--db-path", str(db_path)]) == 0
    all_items = json.loads(capsys.readouterr().out)
    assert len(all_items) == 2
    # Priority ordering: 9.5 comes before 2.0
    assert all_items[0]["campaign_id"] == "whop_podcast_clips_q1"
    assert all_items[1]["campaign_id"] == "us_only_bounty"
    assert all_items[1]["eligible"] is False
    assert all_items[1]["status"] == "ineligible"

    assert cli_main(["campaigns", "list", "--eligible-only", "--json", "--db-path", str(db_path)]) == 0
    elig_items = json.loads(capsys.readouterr().out)
    assert len(elig_items) == 1
    assert elig_items[0]["campaign_id"] == "whop_podcast_clips_q1"

    # 4. Export eligible campaign -> valid Engine A CampaignConfig round-trip
    out_json = tmp_path / "exported" / "whop_podcast_clips_q1.json"
    assert cli_main(
        [
            "campaigns", "export-config",
            "--id", "whop_podcast_clips_q1",
            "--out", str(out_json),
            "--db-path", str(db_path),
        ]
    ) == 0
    assert out_json.exists()
    loaded_cfg = load_campaign_config(out_json)
    assert loaded_cfg.campaign_name == "whop_podcast_clips_q1"
    assert loaded_cfg.min_clip_duration_sec == 25.0
    assert loaded_cfg.max_clip_duration_sec == 55.0
    assert loaded_cfg.required_disclosures == ["#ad", "Paid partnership"]

    # 5. Export ineligible campaign without --force -> blocked
    inelig_out = tmp_path / "exported" / "us_only.json"
    capsys.readouterr()
    rc_blocked = cli_main(
        [
            "campaigns", "export-config",
            "--id", "us_only_bounty",
            "--out", str(inelig_out),
            "--db-path", str(db_path),
        ]
    )
    assert rc_blocked == 1
    assert not inelig_out.exists()
    assert "ineligible" in capsys.readouterr().err.lower()

    # 6. Export ineligible campaign WITH --force -> succeeds with explicit warning
    rc_forced = cli_main(
        [
            "campaigns", "export-config",
            "--id", "us_only_bounty",
            "--out", str(inelig_out),
            "--force",
            "--db-path", str(db_path),
        ]
    )
    assert rc_forced == 0
    assert inelig_out.exists()
    assert "ELIGIBILITY OVERRIDE" in capsys.readouterr().err

    # Registry direct API raises CampaignEligibilityError cleanly
    reg = CampaignRegistry(db_path=db_path)
    with pytest.raises(CampaignEligibilityError):
        reg.export_engine_a_config(campaign_id="us_only_bounty", out_path=tmp_path / "no.json")


# ---------------------------------------------------------------------------
# Part 1b: /campaigns Web UI Auth, CSRF, XSS, Validation & Host Health Pill
# ---------------------------------------------------------------------------


def test_campaigns_web_ui_auth_csrf_xss_and_validation(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    db_path = tmp_path / "content.db"
    token = "secret-campaign-ui-token-123"
    app = create_app(output_dir=out_dir, db_path=db_path, ui_token=token)
    client = TestClient(app)

    # Unauthenticated GET /campaigns redirects to /login; /login does not leak host health
    r_unauth = client.get("/campaigns", follow_redirects=False)
    assert r_unauth.status_code == 303
    assert r_unauth.headers["location"] == "/login"
    r_login_page = client.get("/login")
    assert "DISK " not in r_login_page.text

    # Unauthenticated API calls rejected with 401
    assert client.get("/api/campaigns").status_code == 401
    assert client.get("/api/health").status_code == 401

    # Log in via form to get session cookie
    r_login = client.post("/login", data={"token": token}, follow_redirects=False)
    assert r_login.status_code == 303

    # Fetch /campaigns and extract CSRF token
    r_page = client.get("/campaigns")
    assert r_page.status_code == 200
    assert "DISK " in r_page.text
    assert "RAM " in r_page.text
    m = re.search(r'<meta name="csrf-token" content="([^"]+)"', r_page.text)
    assert m is not None
    csrf = m.group(1)

    # POST /campaigns without CSRF token -> 403
    r_no_csrf = client.post(
        "/campaigns",
        data={"name": "Blocked No CSRF", "platform": "whop", "eligible": "true"},
    )
    assert r_no_csrf.status_code == 403

    # POST /campaigns with valid CSRF + XSS payload -> saved & strictly escaped
    r_ok = client.post(
        "/campaigns",
        data={
            "csrf_token": csrf,
            "campaign_id": "xss_check_camp",
            "name": "Whop <script>alert('xss')</script> Campaign",
            "platform": "whop",
            "brand": "<b>Brand</b>",
            "eligible": "true",
            "eligibility_notes": "<img src=x onerror=alert(1)>",
            "payout_model": "per_1k_views",
            "payout_rate_usd": "3.0",
            "max_payout_usd": "1000",
            "remaining_budget_usd": "5000",
            "deadline_utc": "2026-12-30T12:00:00Z",
            "min_duration_sec": "25",
            "max_duration_sec": "55",
            "required_disclosures": "#ad",
            "status": "active",
            "priority_score": "8.0",
        },
        follow_redirects=False,
    )
    assert r_ok.status_code == 303

    r_after = client.get("/campaigns")
    assert r_after.status_code == 200
    assert "xss_check_camp" in r_after.text
    assert "<script>alert(" not in r_after.text
    assert "&lt;script&gt;alert(" in r_after.text
    assert "<img src=x" not in r_after.text

    # POST /campaigns with invalid bounds (max < min) -> 422 validation error
    r_bad = client.post(
        "/campaigns",
        data={
            "csrf_token": csrf,
            "name": "Invalid Duration",
            "platform": "whop",
            "min_duration_sec": "60",
            "max_duration_sec": "20",
        },
    )
    assert r_bad.status_code == 422
    assert "Validation error" in r_bad.text

    # Add an ineligible campaign via JSON API with CSRF header
    r_api_post = client.post(
        "/api/campaigns",
        headers={"x-csrf-token": csrf},
        json={
            "campaign_id": "inelig_api",
            "name": "Ineligible Offer",
            "platform": "direct",
            "eligible": False,
            "eligibility_notes": "Geo-locked",
        },
    )
    assert r_api_post.status_code == 200
    assert r_api_post.json()["campaign"]["status"] == "ineligible"

    # Filter ?eligible_only=true hides ineligible campaign
    r_elig_page = client.get("/campaigns?eligible_only=true")
    assert "xss_check_camp" in r_elig_page.text
    assert "inelig_api" not in r_elig_page.text

    # Authenticated /api/health returns structured report
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h_data = r_health.json()
    assert h_data["status"] in ("ok", "warn", "blocked")
    assert "disk_free_gb" in h_data
    assert "cpu_temp_status" in h_data


# ---------------------------------------------------------------------------
# Part 2: Dell Pre-Render Host Health Guard
# ---------------------------------------------------------------------------


def test_host_health_ok_warn_block_and_missing_sensors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    mem_ok = _write_meminfo(tmp_path / "mem_ok", total_gb=16.0, avail_gb=10.5)
    mem_low = _write_meminfo(tmp_path / "mem_low", total_gb=16.0, avail_gb=1.2)

    # 1. Healthy host (54C, 50 GB disk, 10.5 GB RAM)
    therm_ok = tmp_path / "therm_ok"
    _write_thermal_zone(therm_ok, "thermal_zone0", "x86_pkg_temp", 54000)
    with patch("src.health.shutil.disk_usage", return_value=_DiskUsage(200 * _GB, 150 * _GB, 50 * _GB)):
        rep = check_host_health(output_dir=out_dir, meminfo_path=mem_ok, thermal_root=therm_ok)
    assert rep.status == "ok"
    assert rep.can_render is True
    assert rep.cpu_temp_c == pytest.approx(54.0)
    assert rep.cpu_temp_status == "ok"
    assert rep.blockers == []

    # 2. Elevated temp (83C -> warn, still can_render=True)
    therm_warn = tmp_path / "therm_warn"
    _write_thermal_zone(therm_warn, "thermal_zone0", "x86_pkg_temp", 83000)
    with patch("src.health.shutil.disk_usage", return_value=_DiskUsage(200 * _GB, 150 * _GB, 50 * _GB)):
        rep_w = check_host_health(output_dir=out_dir, meminfo_path=mem_ok, thermal_root=therm_warn)
    assert rep_w.status == "warn"
    assert rep_w.can_render is True
    assert rep_w.cpu_temp_status == "warn"
    assert any("elevated" in w.lower() for w in rep_w.warnings)

    # 3. Overheated CPU (92C -> blocked, can_render=False)
    therm_hot = tmp_path / "therm_hot"
    _write_thermal_zone(therm_hot, "thermal_zone0", "x86_pkg_temp", 92000)
    with patch("src.health.shutil.disk_usage", return_value=_DiskUsage(200 * _GB, 150 * _GB, 50 * _GB)):
        rep_hot = check_host_health(output_dir=out_dir, meminfo_path=mem_ok, thermal_root=therm_hot)
    assert rep_hot.status == "blocked"
    assert rep_hot.can_render is False
    assert rep_hot.cpu_temp_status == "blocked"

    # 4. Missing thermal sensors (WSL / VM fallback) -> unavailable, can_render=True
    missing_therm = tmp_path / "no_thermal_here"
    with patch("src.health.shutil.disk_usage", return_value=_DiskUsage(200 * _GB, 150 * _GB, 50 * _GB)):
        rep_wsl = check_host_health(output_dir=out_dir, meminfo_path=mem_ok, thermal_root=missing_therm)
    assert rep_wsl.cpu_temp_c is None
    assert rep_wsl.cpu_temp_status == "unavailable"
    assert rep_wsl.status == "ok"
    assert rep_wsl.can_render is True

    # 5. Low disk (5 GB < 10 GB) -> blocked
    with patch("src.health.shutil.disk_usage", return_value=_DiskUsage(200 * _GB, 195 * _GB, 5 * _GB)):
        rep_disk = check_host_health(output_dir=out_dir, meminfo_path=mem_ok, thermal_root=therm_ok)
    assert rep_disk.status == "blocked"
    assert rep_disk.can_render is False
    assert rep_disk.disk_ok is False

    # 6. Low available RAM (1.2 GB < 2.0 GB) -> blocked
    with patch("src.health.shutil.disk_usage", return_value=_DiskUsage(200 * _GB, 150 * _GB, 50 * _GB)):
        rep_ram = check_host_health(output_dir=out_dir, meminfo_path=mem_low, thermal_root=therm_ok)
    assert rep_ram.status == "blocked"
    assert rep_ram.can_render is False
    assert rep_ram.ram_ok is False

    # 7. CLI health --json runs cleanly
    capsys.readouterr()
    rc = cli_main(["health", "--output-dir", str(out_dir), "--min-disk-gb", "0.1", "--min-ram-gb", "0.1", "--json"])
    assert rc == 0
    cli_data = json.loads(capsys.readouterr().out)
    assert cli_data["can_render"] is True


# ---------------------------------------------------------------------------
# Part 3: Deployment Requirements & Systemd Unit Verification
# ---------------------------------------------------------------------------


def test_deployment_requirements_and_systemd_unit_spec() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    doc = (repo_root / "docs" / "DEPLOYMENT_REQUIREMENTS.md").read_text(encoding="utf-8")
    assert "tailscale serve --bg http://127.0.0.1:8787" in doc
    assert "chmod 600 .env" in doc
    assert "local_cpu_slots = 1" in doc
    assert "nice -n 19" in doc
    assert "12." in doc

    unit = (repo_root / "deploy" / "brain-content-ui.service").read_text(encoding="utf-8")
    assert "User=ali" in unit
    assert "--host 127.0.0.1" in unit
    assert "--port 8787" in unit
    assert "100.73.120.42" not in unit
