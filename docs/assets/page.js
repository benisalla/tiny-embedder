// Draws window.SHOWCASE (assets/showcase.js, written by scripts/export_showcase.py) into the page. No server needed.
(() => {
  const S = window.SHOWCASE;
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const h2 = (title, note) => `<h2>${title}</h2>${note ? `<p class="note">${note}</p>` : ""}`;
  const player = (a, label) => a ? `<audio controls preload="none" aria-label="${esc(label || "sound clip")}" src="${a.mp3 || a.ogg || a.wav}"></audio>` : "";
  const pic = (src, alt, size) => `<img src="${src}" alt="${esc(alt || "")}" title="${esc(alt || "")}" loading="lazy"${size ? ` width="${size}" height="${size}"` : ""}>`;
  const mark = (match) => match === undefined ? "" : match ? `<span class="yes-t">✓</span>` : `<span class="no-t">✗</span>`;
  const tone = (match) => match === undefined ? "" : match ? "yes" : "no";

  // one blue, light to dark: the higher the similarity, the stronger the cell
  const RAMP = [[240, 239, 236], [205, 226, 251], [134, 182, 239], [57, 135, 229], [28, 92, 171], [13, 54, 107]];
  const shade = (v, lo, hi) => {
    const x = Math.min(1, Math.max(0, (v - lo) / (hi - lo))) * (RAMP.length - 1), i = Math.min(RAMP.length - 2, Math.floor(x));
    const c = RAMP[i].map((a, k) => Math.round(a + (RAMP[i + 1][k] - a) * (x - i)));
    return `background:rgb(${c});color:${x > 2.6 ? "#fff" : "#0b0b0b"}`;
  };

  const matrix = (m) => {
    const all = m.values.flat(), lo = Math.min(0, ...all), hi = Math.max(0.6, ...all);
    const rowHead = (r) => r.img ? pic(r.img, r.alt, 96) : r.audio ? `${esc(r.label)}${player(r.audio, r.label)}` : esc(r.text);
    return h2("How close are they?", `${m.note} <b>${m.hits} of ${m.rows.length}</b> rows put the right one first. Higher number = more similar.`) +
      `<div class="card scroll"><table class="matrix"><colgroup><col class="head">${m.cols.map(() => "<col>").join("")}</colgroup>
      <thead><tr><td></td>${m.cols.map((c) => `<th scope="col" title="${esc(c.full || c.text)}">${esc(c.text)}</th>`).join("")}</tr></thead>
      <tbody>${m.rows.map((r, i) => `<tr><th scope="row">${rowHead(r)}</th>${m.values[i].map((v, j) =>
        `<td class="${i === j ? "pair" : ""}" style="${shade(v, lo, hi)}">${v.toFixed(2)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
  };

  // rows of: the query, then what was found (pictures or sounds)
  const found = (items) => `<div class="scroll">` + items.map((q) => {
    const cell = (x, query) => `<figure class="hit ${query ? "query" : tone(x.match)}">${x.img ? pic(x.img, x.alt || x.label) : ""}
      <figcaption><span>${query ? "query" : mark(x.match)}${x.label ? ` ${esc(x.label)}` : ""}</span>${query ? "" : `<b>${x.score.toFixed(2)}</b>`}</figcaption>
      ${player(x.audio, x.label)}</figure>`;
    return `<div class="found" style="--n:${q.top.length + 1}">${cell(q, true)}${q.top.map((t) => cell(t)).join("")}</div>`;
  }).join("") + "</div>";

  const search = (items) => `<div class="stack">` + items.map((q) => `<div class="card"><p class="q">${esc(q.query)}</p><ol class="list">${q.top.map((t, i) =>
    `<li><span>${t.match ? mark(true) : i + 1}</span><span>${esc(t.text)}</span><span class="s">${t.score.toFixed(2)}</span></li>`).join("")}</ol>
    ${q.top.some((t) => t.match) ? "" : `<p class="note" style="margin:8px 0 0"><span class="no-t">✗</span> The right passage is only at rank ${q.right_rank}.</p>`}</div>`).join("") + "</div>";

  const tables = (list) => list.map((t) => `<h2>${esc(t.title)}</h2><p class="note">${esc(t.note)}</p><div class="card scroll"><table class="data">
    <thead><tr>${t.columns.map((c) => `<th scope="col">${esc(c)}</th>`).join("")}</tr></thead>
    <tbody>${t.rows.map((r) => `<tr class="${r.ours ? "ours" : ""}"><td>${esc(r.name)}</td>${r.cells.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`).join("");

  // reranker: the same candidates before and after
  const item = (x) => x.audio ? player(x.audio, "candidate") : `<span>${esc(x.text)}</span>`;
  const score = (x) => x.score === undefined ? "" : x.score.toFixed(2);
  const order = (title, list) => `<div><h4>${title}</h4>${list[0].img // photos: a row; text and sounds: a list
    ? `<div class="found" style="--n:${list.length}">${list.map((x, i) => `<figure class="hit ${x.match ? "yes" : ""}">${pic(x.img, x.alt)}
        <figcaption><span>${x.match ? mark(true) : i + 1}</span><b>${score(x)}</b></figcaption></figure>`).join("")}</div>`
    : `<ol class="list">${list.map((x, i) => `<li><span>${x.match ? mark(true) : i + 1}</span>${item(x)}<span class="s">${score(x)}</span></li>`).join("")}</ol>`}</div>`;
  const reorder = (items) => `<div class="stack">` + items.map((q) => `<div class="card"><p class="q">${esc(q.query)}</p>
    <p class="note">The right answer moved from rank <b>${q.rank_before}</b> to rank <b class="${q.rank_after < q.rank_before ? "yes-t" : q.rank_after > q.rank_before ? "no-t" : ""}">${q.rank_after}</b> of ${q.n}.</p>
    <div class="${q.before[0].img ? "stack" : "two"}">${order("First search", q.before)}${order("After the reranker", q.after)}</div></div>`).join("") + "</div>";

  const render = (d) => [
    d.status ? `<div class="warn">${esc(d.status)}</div>` : "",
    d.matrix ? matrix(d.matrix) : "",
    d.similar ? h2(d.similar[0].top[0].img ? "Find similar pictures" : "Find similar sounds",
      d.similar[0].top[0].img ? `The query is framed in purple; after it, the nearest of ${d.n_images.toLocaleString("en-US")} test photos.`
        : `Press play. The query is framed in purple; after it, the nearest of ${d.n_clips.toLocaleString("en-US")} clips. ✓ = same kind of sound.`) + found(d.similar) : "",
    d.labelled ? h2("Same test, with labels", `Tiny 32 px pictures the model never trained on (CIFAR-10, ${d.n_labelled.toLocaleString("en-US")} of them). ✓ = same class.`) + found(d.labelled) : "",
    d.search ? h2("Ask a question", `The model searches ${d.n_passages.toLocaleString("en-US")} passages. ✓ marks the right one.`) + search(d.search) : "",
    d.examples ? h2("Before and after", d.examples_note) + reorder(d.examples) : "",
    tables(d.accuracy),
  ].join("");

  const tabs = [...document.querySelectorAll(".tabs button")];
  const panel = document.getElementById("panel");
  if (!S) { panel.innerHTML = '<p class="note">No examples yet: run <code>python scripts/export_showcase.py</code>.</p>'; return; }
  const show = (name) => {
    if (!S[name]) name = tabs[0].dataset.tab;
    tabs.forEach((b) => { b.setAttribute("aria-selected", b.dataset.tab === name); b.tabIndex = b.dataset.tab === name ? 0 : -1; });
    panel.setAttribute("aria-labelledby", `tab-${name}`);
    panel.innerHTML = render(S[name]);
  };
  tabs.forEach((b, i) => {
    b.onclick = () => { history.replaceState(null, "", `#${b.dataset.tab}`); show(b.dataset.tab); };
    b.onkeydown = (e) => {
      const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (d) { const k = tabs[(i + d + tabs.length) % tabs.length]; k.focus(); k.click(); }
    };
  });
  // one sound at a time
  document.addEventListener("play", (e) => document.querySelectorAll("audio").forEach((a) => a !== e.target && a.pause()), true);
  window.addEventListener("hashchange", () => show(location.hash.slice(1)));
  show(location.hash.slice(1));
})();
