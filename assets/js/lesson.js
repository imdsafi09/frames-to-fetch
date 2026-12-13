// Renders a lesson page from the lesson's README.md.
//
// One source of truth: the same README.md is read on GitHub and on the website.
//   - $...$ and $$...$$ math is rendered with KaTeX
//   - <!-- tool: tool.html height=640 --> becomes an embedded interactive tool
//   - prev/next navigation comes from assets/course.json

import { marked } from "https://cdn.jsdelivr.net/npm/marked@12.0.2/lib/marked.esm.js";
import katex from "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.mjs";

const ROOT = new URL("../../", import.meta.url);           // site root
const LESSON_DIR = new URL("./", location.href);            // folder of this index.html
const LESSON_PATH = LESSON_DIR.href.slice(ROOT.href.length); // e.g. modules/01-.../01-.../

addStylesheet("https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css");

document.body.innerHTML = `
  <header class="topbar">
    <a class="brand" href="${ROOT.href}">Robotics: From Frames to Autonomy</a>
    <span class="crumb" id="crumb"></span>
    <span class="spacer"></span>
  </header>
  <main class="lesson" id="lesson"><p class="loading">Loading lesson…</p></main>`;

main().catch((err) => {
  console.error(err);
  document.getElementById("lesson").innerHTML = `
    <div class="error">
      <p>Could not load this lesson: <code>${escapeHtml(String(err.message || err))}</code></p>
      <p>If you opened the file directly from disk, serve the folder instead:
      <code>python -m http.server 8000</code>, then open <code>http://localhost:8000</code>.</p>
    </div>`;
});

async function main() {
  const [md, course] = await Promise.all([
    fetchText(new URL("README.md", LESSON_DIR)),
    fetchJson(new URL("assets/course.json", ROOT)).catch(() => null),
  ]);

  const html = renderMarkdown(md);
  const lessonEl = document.getElementById("lesson");
  lessonEl.innerHTML = html;

  addHeadingAnchors(lessonEl);

  const h1 = lessonEl.querySelector("h1");
  if (h1) document.title = `${h1.textContent} · Robotics: From Frames to Autonomy`;

  if (course) addNavigation(lessonEl, course);

  // Jump to #hash after content exists.
  if (location.hash) document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
}

// ---------------------------------------------------------------- markdown

function renderMarkdown(md) {
  const math = [];
  const tools = [];

  // 1) Interactive tool embeds. Drop the visible GitHub fallback line that follows them.
  md = md.replace(
    /<!--\s*tool:\s*(\S+)((?:\s+\w+=\S+)*)\s*-->[ \t]*\n(?:[ \t]*\n)*(>\s*\*\*Interactive:\*\*[^\n]*\n)?/g,
    (_, src, attrs) => {
      const opts = Object.fromEntries([...attrs.matchAll(/(\w+)=(\S+)/g)].map((m) => [m[1], m[2]]));
      tools.push({ src, height: parseInt(opts.height || "620", 10) });
      return `\n\nTOOLPH${tools.length - 1}END\n\n`;
    },
  );

  // 2) Pull math out before Markdown parsing so `_`, `*` and `\\` survive. Skip code.
  md = md.replace(
    /(```[\s\S]*?```|`[^`\n]+`)|\$\$([\s\S]+?)\$\$|\$(?!\s)([^$\n]+?)(?<!\s)\$/g,
    (whole, code, display, inline) => {
      if (code) return code;
      const tex = display ?? inline;
      math.push(katex.renderToString(tex.trim(), { displayMode: display != null, throwOnError: false }));
      return `MATHPH${math.length - 1}END`;
    },
  );

  let html = marked.parse(md, { gfm: true });

  html = html.replace(/<p>\s*TOOLPH(\d+)END\s*<\/p>/g, (_, i) => toolEmbed(tools[+i]));
  html = html.replace(/MATHPH(\d+)END/g, (_, i) => math[+i]);
  return html;
}

function toolEmbed({ src, height }) {
  const url = new URL(src, LESSON_DIR).href;
  return `
    <div class="tool-embed">
      <iframe src="${url}" style="height:${height}px" loading="lazy" title="Interactive tool"></iframe>
      <a class="open-full" href="${url}" target="_blank" rel="noopener">Open full screen ↗</a>
    </div>`;
}

// Tools may report their content height so the iframe fits without scrolling.
window.addEventListener("message", (e) => {
  if (!e.data || e.data.type !== "tool-height") return;
  for (const frame of document.querySelectorAll(".tool-embed iframe")) {
    if (frame.contentWindow === e.source) frame.style.height = `${Math.ceil(e.data.height)}px`;
  }
});

function addHeadingAnchors(root) {
  const used = new Set();
  for (const h of root.querySelectorAll("h2, h3")) {
    let id = h.textContent.toLowerCase().trim().replace(/[^\w\s-]/g, "").replace(/\s+/g, "-");
    while (used.has(id)) id += "-";
    used.add(id);
    h.id = id;
  }
}

// ---------------------------------------------------------------- navigation

function addNavigation(lessonEl, course) {
  const lessons = [];
  for (const part of course.parts)
    for (const mod of part.modules)
      for (const l of mod.lessons) if (l.path) lessons.push({ ...l, module: mod });

  const i = lessons.findIndex((l) => normalise(l.path) === normalise(LESSON_PATH));
  if (i < 0) return;
  const cur = lessons[i];
  document.getElementById("crumb").textContent = `/ Module ${cur.module.id}: ${cur.module.title} / ${cur.id}`;

  const link = (l, label) =>
    l ? `<a href="${new URL(l.path, ROOT).href}"><small>${label}</small>${l.id} ${escapeHtml(l.title)}</a>` : "<span></span>";
  lessonEl.insertAdjacentHTML(
    "beforeend",
    `<nav class="pager">${link(lessons[i - 1], "← Previous")}${link(lessons[i + 1], "Next →")}</nav>`,
  );
}

// ---------------------------------------------------------------- helpers

const normalise = (p) => p.replace(/^\.?\//, "").replace(/\/?$/, "/");

async function fetchText(url) {
  // "no-cache" revalidates with the server, so edits to a lesson or course.json show up on the next load.
  const r = await fetch(url, { cache: "no-cache" });
  if (!r.ok) throw new Error(`${r.status} fetching ${url.pathname}`);
  return r.text();
}

async function fetchJson(url) {
  return JSON.parse(await fetchText(url));
}

function addStylesheet(href) {
  const l = document.createElement("link");
  l.rel = "stylesheet";
  l.href = href;
  document.head.appendChild(l);
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}
