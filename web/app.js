import {icon} from "./visuals.js";

const $ = id => document.getElementById(id);
const names = {SUPPORT:"Supported", CONTRADICT:"Contradicted", NEI:"Insufficient evidence"};
const percent = value => (value * 100).toFixed(1) + "%";
const descriptions = {
  SUPPORT: "The model found evidence in favor of the claim.",
  CONTRADICT: "The model found evidence against the claim.",
  NEI: "The retrieved evidence was insufficient for a decision. This does not mean the claim is false."
};
const text = (tag, cls, ...children) => {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  el.append(...children);
  return el;
};
function button(cls, action, ...children) {
  const el = text("button", cls, ...children);
  el.type = "button";
  el.addEventListener("click", action);
  return el;
}
const heading = (name, ...rest) => text("div", "section-title", text("h2", "", name), ...rest);
const note = (...parts) => text("p", "note", ...parts);
const row = (...children) => text("div", "row", ...children);
const claim = $("claim");
const output = $("output");
const dialog = $("dialog");
const demo = document.body.dataset.demo === "examples";
let snapshot;
let model;
let busy = false;
let active;
let records = [];
const historyKey = demo ? "veritas.demo.1" : "veritas.checks.1";
try {
  const saved = JSON.parse(sessionStorage.getItem(historyKey) || "[]");
  if (Array.isArray(saved)) records = saved;
} catch { /* In-memory history when storage is unavailable. */ }

document.querySelectorAll("[data-icon]").forEach(el => el.replaceWith(icon(el.dataset.icon)));
function applyTheme(dark) {
  document.documentElement.classList.toggle("dark", dark);
  $("theme").replaceChildren(icon(dark ? "sun" : "moon"));
  $("theme").title = "Switch to " + (dark ? "light" : "dark") + " mode";
  $("theme").setAttribute("aria-label", $("theme").title);
}
try { applyTheme(localStorage.getItem("veritas.theme") === "dark"); } catch { applyTheme(false); }
$("theme").onclick = () => {
  const dark = !document.documentElement.classList.contains("dark");
  applyTheme(dark);
  try { localStorage.setItem("veritas.theme", dark ? "dark" : "light"); } catch {}
};


async function request(url, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 30000);
  try {
    if (demo) {
      if (!snapshot) {
        const saved = await fetch(new URL("./examples.json", import.meta.url), {signal:controller.signal});
        if (!saved.ok) throw Error("Could not load the saved examples.");
        snapshot = await saved.json();
      }
      if (url === "/model") return snapshot.model;
      if (url.startsWith("/papers/")) return snapshot.papers[url.split("/").pop()];
      const result = snapshot.results[JSON.parse(options.body).claim];
      if (!result) throw Error("Select one of the nine demo claims.");
      return result;
    }
    const response = await fetch(url, {...options, signal:controller.signal});
    if (response.status === 503) throw Error("The model is checking another claim. Please try again in a moment.");
    if (response.status === 422) throw Error("Enter a claim of 3–500 characters containing words.");
    if (!response.ok) throw Error("Veritas couldn’t complete this request. Please try again.");
    return await response.json();
  } catch (error) {
    if (error.name === "AbortError") throw Error("The request timed out. Please try again.");
    if (error instanceof TypeError) throw Error("Can’t reach Veritas. Check the connection and try again.");
    throw error;
  } finally { clearTimeout(timeout); }
}

async function loadModel() {
  try {
    model = await request("/model", {cache:"no-store"});
    $("health").textContent = demo ? "Saved results" : "Model online";
    $("health").className = "online";
    $("version").textContent = model.version;
    $("corpus").textContent = model.corpus_size.toLocaleString("en-US") + " abstracts";
    insights(model);
    if (demo) examples();
  } catch {
    $("health").textContent = "Unavailable";
    $("health").className = "offline";
    $("performance").replaceChildren(note("Model details unavailable."),
      button("link", loadModel, "Try again"));
  }
}
function showDialog(title, ...body) {
  $("dialog-title").textContent = title;
  $("dialog-body").replaceChildren(...body);
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
}
$("close").onclick = () => dialog.close();
dialog.addEventListener("click", event => {
  if (event.target !== dialog) return;
  const box = dialog.getBoundingClientRect();
  if (event.clientX < box.left || event.clientX > box.right ||
      event.clientY < box.top || event.clientY > box.bottom) dialog.close();
});
$("help").onclick = () => showDialog("How Veritas works",
  text("h3", "", demo ? "1. Choose an example" : "1. Enter one scientific claim"),
  note(demo ? "This demo shows saved v4 predictions. Select a claim, then View result. Use Shuffle for more examples or open Live verifier to check your own claims." : "Use a specific statement in English. Choose an example to edit it, then select Verify claim or press Ctrl or ⌘ + Enter."),
  text("h3", "", "2. Search the literature"),
  note("Veritas combines keyword search with semantic similarity across a fixed SciFact collection. It ranks candidate sentences for relevance."),
  text("h3", "", "3. Interpret the prediction"),
  note("Natural language inference estimates support, contradiction and insufficient evidence. The percentages are calibrated model probabilities. They do not establish whether a claim is true."),
  text("h3", "", "4. Check the source"),
  note("Read the highlighted passage in its full abstract. Even high-confidence predictions can be wrong. Use Veritas for research only, never for clinical decisions."));

const samples = [
  ["Neuroscience","brain","Hypoglycemia increases the risk of dementia."],
  ["Radiology","scan","Ultrasound guidance significantly raises the number of traumatic procedures when attempting needle insertion."],
  ["Cardiology","heart","Arterioles have a larger lumen diameter than venules."],
  ["Cell biology","flask","Mitochondria are uninvolved in apoptosis."],
  ["Sleep science","brain","Insomnia can be effectively treated with cognitive behavioral therapy."],
  ["Genetics","dna","The amount of publicly available DNA data doubles every 10 years."],
  ["Cardiology","heart","LDL cholesterol has no involvement in the development of cardiovascular disease."],
  ["Immunology","flask","In adult tissue, most T cells are memory T cells."],
  ["Genetics","dna","Breast cancer development is determined exclusively by genetic factors."]
];
// Editorial annotations are tied to a specific saved passage, never inferred from confidence.
const evidenceNotes = new Map([
  ["23403754/6", ["Mitochondria are uninvolved in apoptosis.", "Evidence selection failure",
    "The top sentence describes mitoptosis. It does not establish whether mitochondria participate in apoptosis."]],
  ["2095573/11", ["LDL cholesterol has no involvement in the development of cardiovascular disease.", "Indirect evidence",
    "The sentence proposes possible treatment targets. It does not directly test the role of LDL cholesterol in disease development."]],
  ["18340282/2", ["Breast cancer development is determined exclusively by genetic factors.", "Study design only",
    "The passage describes a test of gene–environment interactions. It gives no results that resolve the claim about genetics alone."]]
]);
function evidenceNote(value, result) {
  if (!["v4", "v5", "v5b", "v6", "v6b"].includes(result?.version)) return;
  const item = result.candidate;
  const entry = evidenceNotes.get(item.doc_id + "/" + item.sentence_id);
  if (!entry || entry[0] !== value) return;
  if (!result.review_required && entry[1] === "Evidence selection failure") {
    return [entry[0], entry[1], entry[2] + " The model cleared the 80% cutoff, but this verdict still needs human review."];
  }
  return entry;
}
let group = 0;
function examples() {
  $("samples").replaceChildren(...samples.slice(group, group+3).map(([label, symbol, value]) => {
    const el = button("sample "+symbol, () => edit(value),
      row(icon(symbol),label), text("span","",value), icon("external"));
    if (demo && snapshot) {
      const annotation = evidenceNote(value, snapshot.results[value]);
      if (annotation) el.children[1].append(text("small", "caution", annotation[1]));
    }
    el.title = "Use this claim";
    return el;
  }));
}
$("shuffle").onclick = () => {
  group = (group + 3) % samples.length;
  examples();
  $("announcement").textContent = "Example set " + (group/3+1);
};

function updateInput() {
  if (demo) {
    $("count").hidden = true;
    $("submit").disabled = !claim.value || busy;
  }
  $("count").textContent = claim.value.length + " / 500";
  $("clear").hidden = !claim.value || busy;
  $("error").hidden = true;
  if (active && active.claim !== claim.value.trim()) {
    active = null;
    output.replaceChildren();
    output.hidden = true;
    $("examples").hidden = false;
  }
}
function edit(value) {
  if (busy) return;
  claim.value = value;
  updateInput();
  claim.focus();
}
function setBusy(state) {
  busy = state;
  if (!$("history").hidden) historyList();
  claim.readOnly = demo || state;
  $("clear").hidden = state || !claim.value;
  $("submit").disabled = state;
  $("submit").replaceChildren(...(state ? ["Verifying",text("span","spinner")] : [demo ? "View result" : "Verify claim",icon("arrow")]));
  $("examples").hidden = state || !!active;
  $("composer").setAttribute("aria-busy", String(state));
}
claim.oninput = updateInput;
$("clear").onclick = () => edit("");
claim.onkeydown = event => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
};
$("composer").onsubmit = async event => {
  event.preventDefault();
  if (busy) return;
  const value = claim.value.trim();
  if (value.length < 3 || !/[\p{L}\p{N}]/u.test(value)) {
    $("error").textContent = "Enter a scientific statement with at least three characters.";
    $("error").hidden = false;
    claim.focus();
    return;
  }
  active = null;
  output.hidden = true;
  $("error").hidden = true;
  setBusy(true);
  $("announcement").textContent = demo ? "Loading saved result." : "Searching the SciFact corpus and evaluating evidence.";
  try {
    const result = await request("/verify", {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({claim:value})
    });
    if (!model || result.version !== model.version) loadModel();
    const check = {claim:value, result, date:Date.now()};
    records = [check, ...records.filter(r => r.claim !== value)].slice(0,30);
    saveHistory();
    showResult(check);
  } catch (error) {
    $("error").textContent = error.message;
    $("error").hidden = false;
    $("announcement").textContent = "";
  } finally { setBusy(false); }
};

async function abstract(candidate) {
  const body = text("div","","Loading abstract…");
  showDialog("SciFact paper " + candidate.doc_id, body);
  try {
    const doc = await request("/papers/"+encodeURIComponent(candidate.doc_id));
    const paragraph = text("p","");
    doc.abstract.forEach((line,i) => {
      paragraph.append(i === candidate.sentence_id ? text("mark","",line) : line, " ");
    });
    body.replaceChildren(text("h3","",doc.title),paragraph);
    if (dialog.open && body.isConnected) {
      const mark = body.querySelector("mark");
      if (mark && mark.offsetTop > dialog.clientHeight * .7) dialog.scrollTop = mark.offsetTop - dialog.clientHeight * .4;
    }
  } catch (error) { body.replaceChildren(note(error.message),button("link",()=>abstract(candidate),"Try again")); }
}
function evidenceCard(candidate, index) {
  const detail = text("details","");
  const label = "Paper " + candidate.doc_id + " · Sentence " + (candidate.sentence_id+1);
  const metadata = row(label,button("link",()=>abstract(candidate),"Read abstract",icon("external")));
  metadata.classList.add("muted");
  detail.append(text("summary","",text("span","serial",String(index+1).padStart(2,"0")),candidate.title),
    text("blockquote","",candidate.text),metadata);
  detail.open = index === 0;
  return detail;
}
function showResult(check) {
  active = check;
  const {prediction,probabilities,review_required,candidate,version} = check.result;
  const title = names[prediction];
  const annotation = evidenceNote(check.claim, check.result);
  const summary = text("div",prediction.toLowerCase(),text("h3","verdict",title),
    ...(annotation
      ? [text("strong","caution", "Editorial review · " + annotation[1]), note(annotation[2])]
      : [note(descriptions[prediction])]),
    note(review_required ? "Model flagged for review · "+version :
      annotation ? "Model did not flag for review · "+version : "Check the source before drawing conclusions · "+version));
  const chart = text("div","");
  for (const [label,value] of Object.entries(probabilities).sort((a,b)=>b[1]-a[1])) {
    const bar = document.createElement("meter");
    bar.value = value;
    bar.setAttribute("aria-label", names[label]);
    chart.append(text("div","score "+label.toLowerCase(),row(names[label],text("strong","",percent(value))),bar));
  }
  const evidence = [candidate, ...(candidate.alternatives || [])];
  const cards = text("div","panel",...evidence.map(evidenceCard));
  for (const passage of candidate.passages || []) {
    const ids = passage.sentence_ids.map(index => index + 1).join(", ");
    cards.append(text("details","",text("summary","",
      "Joint evidence · Paper " + passage.doc_id + " · Sentences " + ids),
      note(passage.text)));
  }
  if (candidate.context) {
    cards.append(text("details","", text("summary","","Model context · Paper "+candidate.context.doc_id),
      note(candidate.context.text)));
  }
  if (candidate.paper_context) {
    const paper = candidate.paper_context;
    cards.append(text("details","", text("summary","","Additional context · Paper "+paper.doc_id),
      note(paper.text)));
  }
  output.replaceChildren(heading("Verification result",button("subtle",()=>edit(""),demo ? "More examples" : "New claim",icon("arrow"))),
    text("div","panel split",summary,chart),
    heading("Retrieved evidence",text("span","muted",evidence.length + (evidence.length===1?" passage":" passages"))),
    cards, note("Evidence comes from SciFact. A retrieved sentence may be unrelated to the claim. Read each abstract in context."));
  output.hidden = false;
  $("examples").hidden = true;
  $("announcement").textContent = title + " at " + percent(probabilities[prediction]);
  if (!$("verify").hidden) {
    output.tabIndex = -1;
    output.focus({preventScroll:true});
    if (output.getBoundingClientRect().top > innerHeight * .46) $("composer").scrollIntoView({block:"start"});
  }
}

function saveHistory() {
  try {
    if (records.length) sessionStorage.setItem(historyKey, JSON.stringify(records));
    else sessionStorage.removeItem(historyKey);
  } catch { /* Storage is optional. */ }
  historyList();
}
function historyList() {
  const root = $("records");
  if (!records.length) {
    root.replaceChildren(text("div","panel empty",text("h2","","No checks yet"),
      note("Verified claims and their evidence will appear here."), text("a","primary","Verify a claim",icon("arrow"))));
    root.querySelector("a").href = "#verify";
    return;
  }
  const clear = () => showDialog("Clear history?",note("This removes all saved checks from this tab."),
    button("primary", () => {
      records = [];
      saveHistory();
      dialog.close();
      if (!busy) {claim.value = ""; updateInput();}
    }, "Clear history"));
  root.replaceChildren(heading("Recent checks",button("subtle",clear,"Clear history")));
  for (const check of records) {
    const {prediction} = check.result;
    const item = button("record "+prediction.toLowerCase(), () => {
      location.hash = "verify";
      claim.value = check.claim;
      updateInput();
      showResult(check);
    }, text("strong","",names[prediction]),text("span","",check.claim),
      text("small","muted",new Date(check.date).toLocaleTimeString([], {hour:"2-digit",minute:"2-digit"})));
    item.disabled = busy;
    root.append(item);
  }
}
function insights(info) {
  const m = info.metrics;
  const metrics = [["Claim accuracy",percent(m.accuracy)],["Macro F1",m.macro_f1.toFixed(3)],
    ["Document recall@10",percent(m.recall_at_10.hybrid)]];
  const table = text("table","");
  table.append(text("thead","",text("tr","",text("th","","Gold ↓"),
    ...info.labels.map(l=>text("th","",({SUPPORT:"For", CONTRADICT:"Against", NEI:"NEI"})[l])))));
  const rows = text("tbody","");
  m.confusion.forEach((counts,i) => rows.append(text("tr","",text("th","",info.labels[i]==="NEI"?"NEI":names[info.labels[i]]),
    ...counts.map((n,j)=>text("td",i===j?"correct":"",String(n))))));
  table.append(rows);
  $("performance").replaceChildren(
    text("div","grid",...metrics.map(([label,value])=>text("div","panel metric",
      text("span","muted",label),text("strong","",value)))),
    note("Model "+info.version+" · "+m.n+" claims · Document recall uses the "+m.evidence_claims+" claims with annotated evidence."),
    heading("Confusion matrix"),text("div","panel table",table,note("Rows show the annotated label. Columns show model predictions for the claim, against it, or with insufficient evidence (NEI). Highlighted cells count correct predictions.")),
    heading("Confidence and review"),text("div","panel",
      text("h3","",percent(m.ece10)+" expected calibration error"),
      note("Veritas recommends review below "+percent(info.review_threshold)+" confidence. A confidence score describes model uncertainty, not scientific certainty."),
      note("Development claims informed model design. Results may differ on new topics or papers.")));
  if (info.version === "v4" && m.n === 300 && m.coverage_at_80 === 91/300 && m.accuracy_at_80 === 84/91) {
    const plot = text("img", "coverage");
    plot.src = new URL("./coverage.svg", import.meta.url);
    plot.alt = "SciFact dev at 0.80 has 30.3% coverage (91/300) and 92.3% selective accuracy (84/91). At 0.70, coverage rises to 49.7% and accuracy falls to 83.9%.";
    $("performance").append(heading("Coverage vs. accuracy"), plot,
      note("We retained 0.80 after reviewing SciFact dev results. At 30.3% coverage (91/300), 92.3% of unflagged verdicts were correct (84/91). The remaining 209 claims need review. Lowering it to 0.70 saves 58 reviews and leaves 17 more errors unflagged. These are development results."));
  }
}

function route() {
  const page = ["history","insights"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "verify";
  for (const el of document.querySelectorAll("main > section")) el.hidden = el.id !== page;
  for (const el of document.querySelectorAll("nav a")) {
    if (el.hash === "#"+page) el.setAttribute("aria-current","page");
    else el.removeAttribute("aria-current");
  }
  if (page === "history") historyList();
  if (page === "verify" && active) requestAnimationFrame(() => $("composer").scrollIntoView());
  window.scrollTo(0,0);
}
window.addEventListener("hashchange",route);
route();
examples();
if (demo) claim.value = samples[1][2];
updateInput();
loadModel();

// Keep one set of resource links, below the workspace on narrow screens.
const narrow = matchMedia("(max-width: 800px)");
const resources = document.querySelector(".resources");
function placeResources() {
  if (narrow.matches) document.body.append(resources);
  else document.querySelector(".tools").before(resources);
}
narrow.addEventListener("change", placeResources);
placeResources();
