/* AGI Cognitive Architecture dashboard — vanilla JS, no dependencies.
 *
 * The retrieval playground mirrors src/agi_core/vector_memory.py:
 * tokenise -> stopword removal -> sublinear TF * smoothed IDF ->
 * L2-normalised sparse vectors -> cosine ranking. Answers are
 * extractive with [n] citations, and the UI abstains below the same
 * 0.05 score floor as agi_core.rag.RagPipeline.
 */
(function () {
  "use strict";
  var data = window.AGI_DASHBOARD_DATA || { modules: [], memories: [], benchmarks: [] };

  /* ---------- theme ---------- */
  var toggle = document.getElementById("themeToggle");
  toggle.addEventListener("click", function () {
    var html = document.documentElement;
    var next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
    html.setAttribute("data-theme", next);
    toggle.textContent = next === "dark" ? "☀ Light" : "☾ Dark";
    drawChart(); // bar colours depend on theme
  });

  /* ---------- summary cards ---------- */
  var areas = {};
  data.modules.forEach(function (m) { areas[m.area] = true; });
  document.getElementById("version").textContent = "v" + (data.version || "?");
  document.getElementById("statModules").textContent = data.modules.length;
  document.getElementById("statAreas").textContent = Object.keys(areas).length;
  document.getElementById("statMemories").textContent = data.memories.length;
  document.getElementById("statBenchmarks").textContent = data.benchmarks.length;

  /* ---------- TF-IDF retrieval (mirrors vector_memory.py) ---------- */
  var STOPWORDS = {};
  ("a an the and or but if then else of at by for with about into through after over " +
   "between out against during without before under around among is are was were be " +
   "been being have has had do does did will would shall should can could may might " +
   "must i you he she it we they me him her us them my your his its our their this " +
   "that these those am as to in on what which who whom how when where why")
    .split(" ").forEach(function (w) { STOPWORDS[w] = true; });

  function tokenise(text) {
    return (text.toLowerCase().match(/[a-z0-9]+/g) || [])
      .filter(function (t) { return !STOPWORDS[t]; });
  }
  function counts(tokens) {
    var c = {};
    tokens.forEach(function (t) { c[t] = (c[t] || 0) + 1; });
    return c;
  }

  var docCounts = data.memories.map(function (m) { return counts(tokenise(m.text)); });
  var df = {};
  docCounts.forEach(function (c) {
    Object.keys(c).forEach(function (t) { df[t] = (df[t] || 0) + 1; });
  });
  var N = data.memories.length;
  function idf(term) { return Math.log((1 + N) / (1 + (df[term] || 0))) + 1; }
  function embed(c) {
    var vec = {}, norm = 0;
    Object.keys(c).forEach(function (t) {
      vec[t] = (1 + Math.log(c[t])) * idf(t);
      norm += vec[t] * vec[t];
    });
    norm = Math.sqrt(norm);
    if (norm > 0) Object.keys(vec).forEach(function (t) { vec[t] /= norm; });
    return vec;
  }
  var docVecs = docCounts.map(embed);

  function search(query, k, minScore) {
    var q = embed(counts(tokenise(query)));
    return data.memories
      .map(function (m, i) {
        var dot = 0;
        Object.keys(q).forEach(function (t) { dot += q[t] * (docVecs[i][t] || 0); });
        return { memory: m, score: dot, index: i };
      })
      .filter(function (r) { return r.score > minScore; })
      .sort(function (a, b) { return b.score - a.score || a.index - b.index; })
      .slice(0, k);
  }

  var MIN_SCORE = 0.05; // same abstention floor as RagPipeline
  function runQuery(query) {
    var results = search(query, 4, MIN_SCORE);
    var answerBox = document.getElementById("answerBox");
    var list = document.getElementById("results");
    list.innerHTML = "";
    if (!results.length) {
      answerBox.textContent =
        "I don't have enough relevant information in memory to answer that. (abstained)";
      answerBox.className = "answer abstain";
      return;
    }
    answerBox.className = "answer";
    answerBox.textContent = "Extractive answer: " + results[0].memory.text + " [1]";
    results.forEach(function (r, i) {
      var li = document.createElement("li");
      var pct = Math.round(r.score * 100);
      li.innerHTML =
        "<strong>[" + (i + 1) + "]</strong> <span></span>" +
        '<div class="meta"><span>score ' + r.score.toFixed(3) + "</span>" +
        "<span>source: " + escapeHtml(r.memory.source || "memory") + "</span>" +
        "<span>kind: " + escapeHtml(r.memory.kind || "observation") + "</span>" +
        "<span>importance: " + (r.memory.importance != null ? r.memory.importance : "–") + "/10</span></div>" +
        '<div class="scorebar" aria-hidden="true"><div style="width:' + pct + '%"></div></div>';
      li.querySelector("span").textContent = r.memory.text;
      list.appendChild(li);
    });
  }
  document.getElementById("queryForm").addEventListener("submit", function (e) {
    e.preventDefault();
    runQuery(document.getElementById("queryInput").value);
  });
  runQuery(document.getElementById("queryInput").value);

  /* ---------- benchmarks: canvas chart + table ---------- */
  var canvas = document.getElementById("benchChart");
  var detail = document.getElementById("benchDetail");
  var bars = []; // {x, y, w, h, item} in canvas coordinates

  function drawChart() {
    var dpr = window.devicePixelRatio || 1;
    var W = canvas.clientWidth || 960, H = 340;
    canvas.width = W * dpr; canvas.height = H * dpr;
    canvas.style.height = H + "px";
    var ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    var styles = getComputedStyle(document.documentElement);
    var accent = styles.getPropertyValue("--accent").trim();
    var muted = styles.getPropertyValue("--muted").trim();
    var border = styles.getPropertyValue("--border").trim();
    var items = data.benchmarks;
    var padL = 44, padB = 64, padT = 18, padR = 12;
    var plotW = W - padL - padR, plotH = H - padT - padB;
    ctx.font = "12px system-ui, sans-serif";

    // gridlines at 0, .25, .5, .75, 1
    ctx.strokeStyle = border; ctx.fillStyle = muted; ctx.lineWidth = 1;
    [0, 0.25, 0.5, 0.75, 1].forEach(function (v) {
      var y = padT + plotH * (1 - v);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(v.toFixed(2), padL - 6, y + 4);
    });

    bars = [];
    var slot = plotW / Math.max(1, items.length);
    items.forEach(function (item, i) {
      var bw = Math.min(64, slot * 0.62);
      var x = padL + slot * i + (slot - bw) / 2;
      var h = plotH * Math.max(0, Math.min(1, item.value));
      var y = padT + plotH - h;
      ctx.fillStyle = accent;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(x, y, bw, h, [5, 5, 0, 0]);
      else ctx.rect(x, y, bw, h);
      ctx.fill();
      ctx.fillStyle = muted; ctx.textAlign = "center";
      ctx.fillText(item.value.toFixed(2), x + bw / 2, y - 6);
      // rotated x label
      ctx.save();
      ctx.translate(x + bw / 2, padT + plotH + 8);
      ctx.rotate(-Math.PI / 5);
      ctx.textAlign = "right";
      ctx.fillText(item.name, 0, 0);
      ctx.restore();
      bars.push({ x: x, y: y, w: bw, h: h, item: item });
    });
  }
  function showDetail(item) {
    detail.textContent = item.name + " — " + item.metric + " = " +
      item.value.toFixed(2) + " (n=" + item.n + ", placeholder)";
  }
  function barAt(event) {
    var rect = canvas.getBoundingClientRect();
    var x = event.clientX - rect.left, y = event.clientY - rect.top;
    for (var i = 0; i < bars.length; i++) {
      var b = bars[i];
      if (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h) return b.item;
    }
    return null;
  }
  canvas.addEventListener("mousemove", function (e) {
    var item = barAt(e);
    canvas.style.cursor = item ? "pointer" : "default";
    if (item) showDetail(item);
  });
  canvas.addEventListener("click", function (e) {
    var item = barAt(e);
    if (item) showDetail(item);
  });
  window.addEventListener("resize", drawChart);
  drawChart();

  var tbody = document.querySelector("#benchTable tbody");
  data.benchmarks.forEach(function (b) {
    var tr = document.createElement("tr");
    [b.name, b.metric, b.value.toFixed(2), b.n].forEach(function (v) {
      var td = document.createElement("td");
      td.textContent = v;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });

  /* ---------- modules grid + filters ---------- */
  var areaSelect = document.getElementById("areaSelect");
  Object.keys(areas).sort().forEach(function (area) {
    var opt = document.createElement("option");
    opt.value = area; opt.textContent = area;
    areaSelect.appendChild(opt);
  });
  function renderModules() {
    var q = document.getElementById("moduleSearch").value.toLowerCase();
    var area = areaSelect.value;
    var shown = data.modules.filter(function (m) {
      return (!area || m.area === area) &&
        (!q || (m.name + " " + m.area + " " + m.blurb).toLowerCase().indexOf(q) !== -1);
    });
    document.getElementById("moduleCount").textContent =
      "Showing " + shown.length + " of " + data.modules.length + " modules";
    var grid = document.getElementById("moduleGrid");
    grid.innerHTML = "";
    shown.forEach(function (m) {
      var card = document.createElement("article");
      card.className = "module";
      card.innerHTML =
        '<div class="area"></div><h3></h3>' +
        (m.isNew ? '<span class="new">NEW</span>' : "") + "<p></p>";
      card.querySelector(".area").textContent = m.area;
      card.querySelector("h3").textContent = m.name + ".py";
      card.querySelector("p").textContent = m.blurb;
      grid.appendChild(card);
    });
  }
  document.getElementById("moduleSearch").addEventListener("input", renderModules);
  areaSelect.addEventListener("change", renderModules);
  renderModules();

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
})();
