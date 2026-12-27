const SAMPLES = {
  ja_short: {
    primary: "解説動画へようこそ",
    hl: "Welcome to",
    rest: " the explainer.",
  },
  ja_long: {
    primary: "本日は、独立系ホテルが市場の信号を完全に把握し、PMSに一切触れずに運用する方法を詳しく解説します。",
    hl: "Today, we're diving into",
    rest: " how independent hotels master market signals without touching their PMS.",
  },
  zh_short: {
    primary: "今天我们来看独立酒店如何不碰 PMS 就掌握全部市场信号。",
    hl: "Today, we're diving into",
    rest: " how independent hotels master market signals without touching their PMS.",
  },
};

const $ = (id) => document.getElementById(id);

let voiceMap = {};
let initialized = false;
let mediaRecorder = null;
let recChunks = [];
let recBlob = null;
let recTimerHandle = null;
let recSeconds = 0;
let lastJobRunning = false;
let subCollapsed = false;

function hexToRgba(hex, alpha) {
  const clean = hex.replace("#", "");
  const r = parseInt(clean.slice(0, 2), 16) || 16;
  const g = parseInt(clean.slice(2, 4), 16) || 16;
  const b = parseInt(clean.slice(4, 6), 16) || 16;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function getStyleConfig() {
  return {
    font_name: $("sty-font").value,
    box_style: $("sty-box-mode").value,
    zh_size_720p: Number($("sty-zh-size").value),
    en_size_720p: Number($("sty-en-size").value),
    margin_v_720p: Number($("sty-margin-v").value),
    pill_radius_720p: Number($("sty-radius").value),
    pill_opacity: Number($("sty-opacity").value) / 100,
    pill_pad_x_720p: Number($("sty-pad-x").value),
    pill_pad_y_720p: Number($("sty-pad-y").value),
    zh_color: $("sty-zh-color").value,
    en_highlight_color: $("sty-en-color").value,
    pill_color: $("sty-pill-color").value,
  };
}

function renderPreview() {
  const st = getStyleConfig();
  const stage = $("preview-stage");
  const scale = Math.max(0.28, (stage.clientHeight || 220) / 720);

  $("val-zh-size").textContent = `${st.zh_size_720p}px`;
  $("val-en-size").textContent = `${st.en_size_720p}px`;
  $("val-margin-v").textContent = `${st.margin_v_720p}px`;
  $("val-radius").textContent = `${st.pill_radius_720p}px`;
  $("val-opacity").textContent = `${Math.round(st.pill_opacity * 100)}%`;
  $("val-pad").textContent = `${st.pill_pad_x_720p} / ${st.pill_pad_y_720p}`;
  $("val-speed").textContent = `${Number($("rng-speed").value).toFixed(2)}x`;

  $("sub-anchor").style.bottom = `${Math.round(st.margin_v_720p * scale)}px`;
  const pill = $("sub-pill");
  pill.style.fontFamily = `"${st.font_name}", -apple-system, sans-serif`;
  if (st.box_style === "pill") {
    pill.style.background = hexToRgba(st.pill_color, st.pill_opacity);
    pill.style.borderRadius = `${(st.pill_radius_720p * scale).toFixed(1)}px`;
    pill.style.padding = `${(st.pill_pad_y_720p * scale).toFixed(1)}px ${(st.pill_pad_x_720p * scale).toFixed(1)}px`;
    pill.style.textShadow = "none";
  } else {
    pill.style.background = "transparent";
    pill.style.borderRadius = "0";
    pill.style.padding = "2px 6px";
    pill.style.textShadow = "0 1px 3px rgba(0,0,0,0.95), 0 0 2px rgba(0,0,0,0.95)";
  }

  const p = $("sub-primary");
  p.style.fontSize = `${Math.max(10, st.zh_size_720p * scale).toFixed(1)}px`;
  p.style.color = st.zh_color;

  const s = $("sub-secondary");
  s.style.fontSize = `${Math.max(8, st.en_size_720p * scale).toFixed(1)}px`;
  const sample = SAMPLES[$("sel-sample").value] || SAMPLES.ja_long;
  p.textContent = sample.primary;
  s.innerHTML = `<span style="color:${st.en_highlight_color}">${sample.hl}</span>${sample.rest}`;
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  return res.json();
}

function populateVoices(voicesObj, selectId = "") {
  voiceMap = (voicesObj && voicesObj.voices) || {};
  const sel = $("sel-voice");
  const prev = selectId || sel.value;
  sel.innerHTML = "";
  const entries = Object.entries(voiceMap);
  if (entries.length === 0) {
    sel.innerHTML = `<option value="temp_source">temp_source (默认临时)</option>`;
    return;
  }
  for (const [id, info] of entries) {
    const opt = document.createElement("option");
    opt.value = id;
    opt.textContent = `${id} — ${info.label || ""}`;
    sel.appendChild(opt);
  }
  if (prev && voiceMap[prev]) sel.value = prev;
  updateDeleteBtn();
}

function updateDeleteBtn() {
  const vid = $("sel-voice").value;
  $("btn-delete-voice").disabled = !vid || vid === "temp_source";
}

function playArtifactInPanel(path, name, kind) {
  const vid = $("result-video");
  const aud = $("result-audio");
  const empty = $("player-empty");
  const url = `/api/media/file?path=${encodeURIComponent(path)}`;
  $("player-name").textContent = name;
  empty.classList.add("hidden");
  if (kind === "video") {
    aud.pause();
    aud.classList.add("hidden");
    vid.src = url;
    vid.classList.remove("hidden");
    vid.play().catch(() => {});
  } else {
    vid.pause();
    vid.classList.add("hidden");
    aud.src = url;
    aud.classList.remove("hidden");
    aud.play().catch(() => {});
  }
}

async function refreshStatus() {
  try {
    const lmUrl = $("inp-lm-url").value.trim();
    const ttsUrl = $("inp-tts-url").value.trim();
    const qs = new URLSearchParams();
    if (lmUrl) qs.set("lm_url", lmUrl);
    if (ttsUrl) qs.set("tts_url", ttsUrl);
    const data = await api(`/api/status?${qs.toString()}`);

    if (!initialized) {
      $("inp-video").value = data.defaults.video || "";
      $("inp-outdir").value = data.defaults.output_dir || "";
      $("inp-lm-url").value = data.defaults.lm_url || "";
      $("inp-lm-model").value = data.defaults.lm_model || "";
      $("inp-tts-url").value = data.defaults.tts_url || "";
      populateVoices(data.voices, data.voices && data.voices.default_voice_id);
      initialized = true;
      loadFrameAndProbe();
    }

    const tts = data.indextts;
    $("dot-indextts").className = `dot ${tts.http_ok ? "green" : tts.managed_running ? "amber" : "red"}`;
    $("txt-indextts").textContent = tts.http_ok
      ? `在线${tts.pid ? ` (pid ${tts.pid})` : ""}`
      : tts.model_exists ? "已就绪未启动" : "待下载权重";
    $("btn-tts-start").disabled = tts.managed_running || tts.http_ok;
    $("btn-tts-stop").disabled = !tts.managed_running;

    const lm = data.lm_studio;
    $("dot-lm").className = `dot ${lm.ok ? "green" : "red"}`;
    $("txt-lm").textContent = lm.ok ? `在线 (${lm.models.length} 模型)` : "离线";

    const ff = data.ffmpeg;
    $("dot-ffmpeg").className = `dot ${ff.has_libass ? "green" : "amber"}`;
    $("txt-ffmpeg").textContent = ff.has_libass ? "libass 就绪" : "无 libass";

    const mem = data.memory || {};
    $("txt-mem").textContent = mem.reclaimable_gb >= 0 ? `${mem.reclaimable_gb} GiB 可回收` : "--";
  } catch (e) {
    console.error(e);
  }
}

async function refreshJobsAndLogs() {
  try {
    const job = await api("/api/jobs/status");
    const badge = $("job-badge");
    badge.textContent = job.running ? "运行中" : job.last_exit_code === 0 ? "已完成" : "空闲";
    badge.className = `badge ${job.running ? "running" : ""}`;
    $("btn-run-job").disabled = job.running;
    $("btn-stop-job").disabled = !job.running;

    const ds = job.dub_status || {};
    const pct = Math.round((ds.progress || 0) * 100);
    $("progress-bar").style.width = `${pct}%`;
    $("progress-text").textContent = ds.message
      ? `[${ds.stage || ""}] ${ds.message} (${pct}%)`
      : "等待启动任务…";

    if (job.logs && job.logs.length) {
      const logEl = $("log-job");
      logEl.textContent = job.logs.join("\n");
      logEl.scrollTop = logEl.scrollHeight;
    }

    const artEl = $("artifact-list");
    if (job.artifacts && job.artifacts.length) {
      artEl.innerHTML = job.artifacts
        .map((a) => {
          const sz = a.size_mb >= 1 ? `${a.size_mb} MB` : `${a.size_kb} KB`;
          const playBtn =
            a.kind === "video" || a.kind === "audio"
              ? `<button class="btn-mini primary btn-play-art" data-path="${a.path.replace(/"/g, "&quot;")}" data-name="${a.name.replace(/"/g, "&quot;")}" data-kind="${a.kind}">播放</button>`
              : "";
          return `<div class="artifact-item"><span class="artifact-name" title="${a.name}">${a.name}</span><span class="artifact-size">${sz}</span>${playBtn}</div>`;
        })
        .join("");

      artEl.querySelectorAll(".btn-play-art").forEach((b) => {
        b.addEventListener("click", () => playArtifactInPanel(b.dataset.path, b.dataset.name, b.dataset.kind));
      });

      // Auto-load latest finished output matching target_lang when a job transitions running -> done
      if (lastJobRunning && !job.running && job.last_exit_code === 0) {
        const lang = (job.meta && job.meta.target_lang) || "ja";
        const preferred =
          job.artifacts.find((a) => a.name.endsWith(`.${lang}.hardsub.mp4`)) ||
          job.artifacts.find((a) => a.name === `audio_${lang}.wav`) ||
          job.artifacts.find((a) => a.name.endsWith(".hardsub.mp4")) ||
          job.artifacts.find((a) => a.kind === "video" || a.kind === "audio");
        if (preferred) playArtifactInPanel(preferred.path, preferred.name, preferred.kind);
      }
    }
    lastJobRunning = Boolean(job.running);

    const tts = await api("/api/indextts/logs");
    if (tts.logs && tts.logs.length) {
      const te = $("log-tts");
      te.textContent = tts.logs.join("\n");
      te.scrollTop = te.scrollHeight;
    }
  } catch (e) {
    console.error(e);
  }
}

async function loadFrameAndProbe() {
  const vpath = $("inp-video").value.trim();
  if (!vpath) return;
  try {
    const meta = await api("/api/media/probe", {
      method: "POST",
      body: JSON.stringify({ path: vpath }),
    });
    if (meta.width) {
      $("stage-meta").textContent = `视频：${meta.width}×${meta.height} · 时长 ${meta.duration.toFixed(1)}s · ${meta.size_mb} MB`;
    }
  } catch (_) {}

  const t = Number($("inp-frame-sec").value) || 0;
  const img = $("stage-bg");
  img.onload = () => {
    img.style.display = "block";
    $("stage-fallback").style.display = "none";
  };
  img.src = `/api/media/frame?path=${encodeURIComponent(vpath)}&t=${t}&_=${Date.now()}`;
}

// --- Voice Recorder ---
function fmtTimer(sec) {
  const m = String(Math.floor(sec / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

$("btn-toggle-recorder").addEventListener("click", () => {
  $("recorder-box").classList.toggle("hidden");
});

$("sel-voice").addEventListener("change", updateDeleteBtn);

$("btn-preview-voice").addEventListener("click", () => {
  const vid = $("sel-voice").value;
  const info = voiceMap[vid];
  if (!info || !info.ref_wav) return;
  const aud = $("voice-audio-preview");
  aud.src = `/api/media/file?path=${encodeURIComponent(info.ref_wav)}&_=${Date.now()}`;
  aud.classList.remove("hidden");
  aud.play().catch(() => {});
});

$("btn-delete-voice").addEventListener("click", async () => {
  const vid = $("sel-voice").value;
  if (!vid || vid === "temp_source") return;
  if (!confirm(`确定删除声线 "${vid}"？`)) return;
  const r = await api("/api/voices/delete", {
    method: "POST",
    body: JSON.stringify({ voice_id: vid }),
  });
  if (r.ok) populateVoices(r.voices, "temp_source");
  else alert(r.error || "删除失败");
});

$("btn-rec-start").addEventListener("click", async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recChunks = [];
    recBlob = null;
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) recChunks.push(e.data);
    };
    mediaRecorder.onstop = () => {
      recBlob = new Blob(recChunks, { type: mediaRecorder.mimeType || "audio/webm" });
      const pb = $("rec-playback");
      pb.src = URL.createObjectURL(recBlob);
      pb.classList.remove("hidden");
      stream.getTracks().forEach((t) => t.stop());
      $("rec-status").textContent = `录音完成 (${recSeconds}s)，试听确认后点「保存并选用」。`;
    };
    mediaRecorder.start();
    recSeconds = 0;
    $("rec-timer").textContent = "00:00";
    $("rec-status").textContent = "正在录音… 请朗读 6–12 秒自然语句";
    $("btn-rec-start").disabled = true;
    $("btn-rec-stop").disabled = false;
    recTimerHandle = setInterval(() => {
      recSeconds += 1;
      $("rec-timer").textContent = fmtTimer(recSeconds);
    }, 1000);
  } catch (err) {
    alert(`无法打开麦克风: ${err.message}\n（请在浏览器允许麦克风权限，或直接选择本地音频文件导入）`);
  }
});

$("btn-rec-stop").addEventListener("click", () => {
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.stop();
  }
  clearInterval(recTimerHandle);
  $("btn-rec-start").disabled = false;
  $("btn-rec-stop").disabled = true;
});

$("rec-file-input").addEventListener("change", (e) => {
  const file = e.target.files && e.target.files[0];
  if (file) {
    recBlob = file;
    const pb = $("rec-playback");
    pb.src = URL.createObjectURL(file);
    pb.classList.remove("hidden");
    $("rec-status").textContent = `已选择文件: ${file.name}`;
  }
});

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => resolve(String(reader.result || ""));
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

$("btn-rec-save").addEventListener("click", async () => {
  const vid = $("rec-voice-id").value.trim() || "my_voice";
  const label = $("rec-voice-label").value.trim() || vid;
  const lang = $("rec-voice-lang").value;
  if (!recBlob) {
    alert("请先录音或选择一个本地音频文件。");
    return;
  }
  $("rec-status").textContent = "正在转码并保存到 voices/ 目录…";
  const b64 = await blobToBase64(recBlob);
  const ext = recBlob.name ? recBlob.name.split(".").pop() : "webm";
  const r = await api("/api/voices/save", {
    method: "POST",
    body: JSON.stringify({ voice_id: vid, label, lang, audio_base64: b64, ext }),
  });
  if (r.ok) {
    populateVoices(r.voices, r.voice_id);
    $("rec-status").textContent = `已保存并选中声线: ${r.voice_id}`;
  } else {
    $("rec-status").textContent = "";
    alert(r.error || "保存失败");
  }
});

// --- Collapsible Subtitle Preview ---
$("btn-collapse-sub").addEventListener("click", () => {
  subCollapsed = !subCollapsed;
  $("sub-preview-body").classList.toggle("hidden", subCollapsed);
  $("preview-grid").classList.toggle("single", subCollapsed);
  $("btn-collapse-sub").textContent = subCollapsed ? "展开" : "收起";
  if (!subCollapsed) renderPreview();
});

// --- Standard Controls ---
document.querySelectorAll("input, select").forEach((el) => {
  el.addEventListener("input", renderPreview);
  el.addEventListener("change", renderPreview);
});
window.addEventListener("resize", renderPreview);

$("btn-load-frame").addEventListener("click", loadFrameAndProbe);
$("btn-pick-video").addEventListener("click", async () => {
  const r = await api("/api/pick-file", { method: "POST", body: "{}" });
  if (r.path) {
    $("inp-video").value = r.path;
    loadFrameAndProbe();
  }
});
$("btn-pick-outdir").addEventListener("click", async () => {
  const r = await api("/api/pick-dir", { method: "POST", body: "{}" });
  if (r.path) $("inp-outdir").value = r.path;
});
$("btn-open-outdir").addEventListener("click", async () => {
  await api("/api/open-path", {
    method: "POST",
    body: JSON.stringify({ path: $("inp-outdir").value.trim() }),
  });
});
$("btn-save-style").addEventListener("click", async () => {
  const r = await api("/api/style/save", {
    method: "POST",
    body: JSON.stringify({ output_dir: $("inp-outdir").value.trim(), style: getStyleConfig() }),
  });
  alert(r.ok ? `样式预设已保存至:\n${r.path}` : "保存失败");
});

$("btn-tts-start").addEventListener("click", async () => {
  const r = await api("/api/indextts/start", { method: "POST", body: JSON.stringify({}) });
  if (!r.ok) alert(r.message);
  refreshStatus();
});
$("btn-tts-stop").addEventListener("click", async () => {
  await api("/api/indextts/stop", { method: "POST", body: "{}" });
  refreshStatus();
});

$("btn-run-job").addEventListener("click", async () => {
  const payload = {
    mode: $("sel-mode").value,
    video: $("inp-video").value.trim(),
    output_dir: $("inp-outdir").value.trim(),
    target_lang: $("sel-lang").value,
    subtitle_lang: $("sel-sub-lang").value,
    tts_backend: $("sel-backend").value,
    voice_id: $("sel-voice").value,
    speed_scale: Number($("rng-speed").value),
    clip_seconds: Number($("inp-clip").value) || 0,
    resume: $("chk-resume").checked,
    skip_tts: $("chk-skip-tts").checked,
    lm_url: $("inp-lm-url").value.trim(),
    lm_model: $("inp-lm-model").value.trim(),
    tts_url: $("inp-tts-url").value.trim(),
    style: getStyleConfig(),
  };
  const r = await api("/api/jobs/start", { method: "POST", body: JSON.stringify(payload) });
  if (!r.ok) alert(r.message);
  refreshJobsAndLogs();
});
$("btn-stop-job").addEventListener("click", async () => {
  await api("/api/jobs/stop", { method: "POST", body: "{}" });
  refreshJobsAndLogs();
});

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const t = btn.dataset.tab;
    $("artifact-list").classList.toggle("hidden", t !== "artifacts");
    $("log-job").classList.toggle("hidden", t !== "job");
    $("log-tts").classList.toggle("hidden", t !== "tts");
  });
});

renderPreview();
refreshStatus();
refreshJobsAndLogs();
setInterval(refreshStatus, 4000);
setInterval(refreshJobsAndLogs, 1500);

$("sel-sub-lang").addEventListener("change", () => {
  const v = $("sel-sub-lang").value;
  if (v === "zh_en" || v === "zh") {
    $("sel-sample").value = "zh_short";
    $("sty-font").value = "PingFang SC";
  } else if (v === "ja_en" || v === "ja") {
    $("sel-sample").value = "ja_long";
    $("sty-font").value = "Hiragino Sans";
  }
  renderPreview();
});
