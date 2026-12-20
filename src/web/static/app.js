/* Brain Content Division — Lightweight Vanilla JS Control Room Handlers */

async function postJson(url, body) {
  const csrfMeta = document.querySelector('meta[name="csrf-token"]');
  const headers = { "Content-Type": "application/json", "Accept": "application/json" };
  if (csrfMeta && csrfMeta.content) {
    headers["X-CSRF-Token"] = csrfMeta.content;
  }
  const resp = await fetch(url, {
    method: "POST",
    headers,
    body: JSON.stringify(body),
  });
  const data = await resp.json().catch(() => ({ detail: `HTTP ${resp.status}` }));
  if (!resp.ok) {
    const detail = Array.isArray(data.detail)
      ? data.detail.map((e) => e.msg || "Validation error").join("; ")
      : data.detail;
    throw new Error(detail || `Request failed (${resp.status})`);
  }
  return data;
}

function showMsg(el, text, kind) {
  if (!el) return;
  el.textContent = text;
  el.className = `status-msg show ${kind === "ok" ? "badge-pass" : kind === "warn" ? "badge-warn" : "badge-fail"}`;
}

// Save manual commercial gates & revenue for a run
document.addEventListener("submit", async (ev) => {
  const form = ev.target;
  if (form.matches(".js-gates-form")) {
    ev.preventDefault();
    const runId = form.dataset.runId;
    const msgEl = form.querySelector(".js-status");
    const revInput = form.querySelector('input[name="revenue_amount"]');
    const payload = {
      accepted: form.querySelector('input[name="accepted"]').checked,
      paid: form.querySelector('input[name="paid"]').checked,
      profitable_batch: form.querySelector('input[name="profitable_batch"]').checked,
      repeated_profitable: form.querySelector('input[name="repeated_profitable"]').checked,
      revenue_currency: form.querySelector('select[name="revenue_currency"]').value,
      notes: (form.querySelector('input[name="notes"]')?.value || "").trim(),
    };
    if (revInput && revInput.value.trim() !== "") {
      const parsedRev = Number(revInput.value.trim());
      if (!Number.isFinite(parsedRev) || parsedRev < 0) {
        showMsg(msgEl, "ERROR: Revenue must be a finite number >= 0.", "fail");
        return;
      }
      payload.revenue_amount = parsedRev;
    }
    try {
      await postJson(`/api/runs/${encodeURIComponent(runId)}/gates`, payload);
      showMsg(msgEl, "SAVED: gates & revenue updated.", "ok");
      form.querySelectorAll(".js-gate-cell").forEach((cell) => {
        const cb = cell.querySelector('input[type="checkbox"]');
        if (cb) cell.classList.toggle("is-on", cb.checked);
      });
    } catch (err) {
      showMsg(msgEl, `ERROR: ${err.message}`, "fail");
    }
  }

  if (form.matches(".js-publish-form")) {
    ev.preventDefault();
    const runId = form.dataset.runId;
    const videoId = form.dataset.videoId;
    const msgEl = form.querySelector(".js-pub-status");
    const isLive = ev.submitter && ev.submitter.dataset.mode === "live";
    const confirmBox = form.querySelector('input[name="confirm_live"]');

    const payload = {
      platform: form.querySelector('select[name="platform"]').value,
      schedule_at: (form.querySelector('input[name="schedule_at"]').value || "").trim() || null,
      trial_reel: form.querySelector('input[name="trial_reel"]').checked,
      post_mode: form.querySelector('select[name="post_mode"]').value,
      approve: Boolean(isLive),
      confirm_live: Boolean(confirmBox && confirmBox.checked),
    };

    try {
      const data = await postJson(
        `/api/runs/${encodeURIComponent(runId)}/videos/${encodeURIComponent(videoId)}/publish`,
        payload
      );
      const r = data.result || {};
      const label = data.dry_run ? "DRY-RUN" : "LIVE";
      const extra = r.platform_post_id ? ` post_id=${r.platform_post_id}` : "";
      const errTxt = r.error ? ` | ${r.error}` : "";
      showMsg(msgEl, `[${label}] status=${r.status || "ok"}${extra}${errTxt}`, data.ok ? "ok" : "warn");
    } catch (err) {
      showMsg(msgEl, `BLOCKED: ${err.message}`, "fail");
    }
  }
});

// Quick rejection reason chip buttons & Approve/Reject review actions
document.addEventListener("click", async (ev) => {
  const chip = ev.target.closest(".js-reason-chip");
  if (chip) {
    const card = chip.closest(".video-card");
    const input = card?.querySelector('input[name="rejection_reason"]');
    if (input) input.value = chip.dataset.reason || "";
    return;
  }

  const btn = ev.target.closest(".js-review-btn");
  if (!btn) return;
  const card = btn.closest(".video-card");
  if (!card) return;

  const runId = card.dataset.runId;
  const videoId = card.dataset.videoId;
  const decision = btn.dataset.decision;
  const reason = (card.querySelector('input[name="rejection_reason"]')?.value || "").trim();
  const msgEl = card.querySelector(".js-review-status");
  const badgeEl = card.querySelector(".js-review-badge");

  try {
    const data = await postJson(
      `/api/runs/${encodeURIComponent(runId)}/videos/${encodeURIComponent(videoId)}/review`,
      { decision, rejection_reason: reason }
    );
    card.querySelectorAll(".js-review-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    if (badgeEl) {
      badgeEl.textContent = decision.toUpperCase();
      badgeEl.className = `badge js-review-badge ${decision === "approved" ? "badge-pass" : "badge-fail"}`;
    }
    const reasonNote = data.review?.rejection_reason ? ` (${data.review.rejection_reason})` : "";
    showMsg(msgEl, `REVIEW SAVED: ${decision.toUpperCase()}${reasonNote}`, decision === "approved" ? "ok" : "warn");
  } catch (err) {
    showMsg(msgEl, `ERROR: ${err.message}`, "fail");
  }
});
