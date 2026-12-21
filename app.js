const starterExamples = [
  { text: "Win a free prize now", label: "spam" },
  { text: "Claim your reward before it expires", label: "spam" },
  { text: "Limited offer, click to get cash", label: "spam" },
  { text: "You have won a free gift", label: "spam" },
  { text: "Urgent deal, buy now for less", label: "spam" },
  { text: "Get a bonus prize today", label: "spam" },
  { text: "Team meeting starts at noon", label: "normal" },
  { text: "Please review the project notes", label: "normal" },
  { text: "Can we have lunch tomorrow", label: "normal" },
  { text: "Your order is ready for pickup", label: "normal" },
  { text: "Thanks for sharing the update", label: "normal" },
  { text: "The football game starts tonight", label: "normal" }
];

let examples = starterExamples.map((example) => ({ ...example }));
let model;

const datasetList = document.getElementById("datasetList");
const exampleCount = document.getElementById("exampleCount");
const patternList = document.getElementById("patternList");
const teachForm = document.getElementById("teachForm");
const trainingText = document.getElementById("trainingText");
const trainingLabel = document.getElementById("trainingLabel");
const teachStatus = document.getElementById("teachStatus");
const predictForm = document.getElementById("predictForm");
const messageInput = document.getElementById("messageInput");
const resultClass = document.getElementById("resultClass");
const scores = document.getElementById("scores");
const evidence = document.getElementById("evidence");
const wordLedger = document.getElementById("wordLedger");
const predictionNote = document.getElementById("predictionNote");

function tokenize(text) {
  return text.toLowerCase().match(/[a-z0-9]+/g) || [];
}

function train(samples) {
  const classes = {
    spam: { documents: 0, tokenCount: 0, tokens: new Map() },
    normal: { documents: 0, tokenCount: 0, tokens: new Map() }
  };
  const vocabulary = new Set();

  for (const sample of samples) {
    const group = classes[sample.label];
    group.documents += 1;
    for (const token of tokenize(sample.text)) {
      vocabulary.add(token);
      group.tokens.set(token, (group.tokens.get(token) || 0) + 1);
      group.tokenCount += 1;
    }
  }

  return { classes, vocabularySize: Math.max(vocabulary.size, 1), vocabulary };
}

function tokenCounts(group) {
  return group.tokens;
}

function likelihood(group, token, vocabularySize) {
  const count = tokenCounts(group).get(token) || 0;
  return (count + 1) / (group.tokenCount + vocabularySize);
}

function predict(text) {
  const words = tokenize(text);
  if (words.length === 0) return null;

  const totalDocuments = model.classes.spam.documents + model.classes.normal.documents;
  const logScores = {};
  for (const label of ["spam", "normal"]) {
    const group = model.classes[label];
    const prior = (group.documents + 1) / (totalDocuments + 2);
    logScores[label] = Math.log(prior);
    for (const word of words) {
      if (model.vocabulary.has(word)) {
        logScores[label] += Math.log(likelihood(group, word, model.vocabularySize));
      }
    }
  }

  const max = Math.max(logScores.spam, logScores.normal);
  const spamWeight = Math.exp(logScores.spam - max);
  const normalWeight = Math.exp(logScores.normal - max);
  const sum = spamWeight + normalWeight;
  const spamScore = spamWeight / sum;
  const normalScore = normalWeight / sum;

  return {
    words,
    spamScore,
    normalScore,
    label: spamScore >= normalScore ? "spam" : "normal"
  };
}

function createElement(tagName, className, text) {
  const element = document.createElement(tagName);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function renderExamples() {
  datasetList.replaceChildren();
  for (const sample of examples) {
    const row = createElement("div", "example-row");
    const dot = createElement("span", `class-dot ${sample.label}`);
    dot.setAttribute("aria-hidden", "true");
    const message = createElement("span", "example-text", sample.text);
    message.title = sample.text;
    const label = createElement("span", `example-label ${sample.label}`, sample.label.toUpperCase());
    row.append(dot, message, label);
    datasetList.append(row);
  }
  exampleCount.textContent = `${examples.length} example${examples.length === 1 ? "" : "s"}`;
}

function renderPatterns() {
  patternList.replaceChildren();
  const weights = [];
  for (const word of model.vocabulary) {
    const spamCount = model.classes.spam.tokens.get(word) || 0;
    const normalCount = model.classes.normal.tokens.get(word) || 0;
    const spamProbability = likelihood(model.classes.spam, word, model.vocabularySize);
    const normalProbability = likelihood(model.classes.normal, word, model.vocabularySize);
    const logRatio = Math.log(spamProbability / normalProbability);
    weights.push({ word, logRatio, spamCount, normalCount });
  }

  weights.sort((a, b) => Math.abs(b.logRatio) - Math.abs(a.logRatio));
  const shown = weights.slice(0, 8);
  const largest = Math.max(...shown.map((item) => Math.abs(item.logRatio)), 0.01);

  for (const item of shown) {
    const row = createElement("div", "pattern-row");
    const word = createElement("span", "pattern-word", item.word);
    const axis = createElement("div", "pattern-axis");
    axis.setAttribute("aria-hidden", "true");
    const fill = createElement("span", `pattern-fill ${item.logRatio >= 0 ? "spam" : "normal"}`);
    const size = 5 + (Math.abs(item.logRatio) / largest) * 40;
    fill.style.width = `${size}%`;
    axis.append(fill);
    const total = item.spamCount + item.normalCount;
    const count = createElement("span", "pattern-count", `${total} time${total === 1 ? "" : "s"}`);
    row.append(word, axis, count);
    row.setAttribute("aria-label", `${item.word}: seen ${item.spamCount} times in spam examples and ${item.normalCount} times in normal examples`);
    patternList.append(row);
  }
}

function renderScores(prediction) {
  scores.replaceChildren();
  const rows = [
    { label: "SPAM", value: prediction.spamScore, kind: "spam" },
    { label: "NORMAL", value: prediction.normalScore, kind: "normal" }
  ];
  for (const item of rows) {
    const row = createElement("div", "score-row");
    const label = createElement("span", "", item.label);
    const track = createElement("div", "score-track");
    track.setAttribute("role", "progressbar");
    track.setAttribute("aria-label", `${item.label} model score`);
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "100");
    track.setAttribute("aria-valuenow", String(Math.round(item.value * 100)));
    const fill = createElement("div", `score-fill ${item.kind}`);
    fill.style.width = `${Math.max(1, item.value * 100)}%`;
    track.append(fill);
    const value = createElement("span", "score-value", `${Math.round(item.value * 100)}%`);
    row.append(label, track, value);
    scores.append(row);
  }
}

function renderEvidence(prediction) {
  evidence.replaceChildren();
  wordLedger.replaceChildren();
  evidence.append(createElement("span", "evidence-label", "Word evidence"));

  const words = [...new Set(prediction.words)];
  for (const word of words) {
    const row = createElement("div", "word-ledger-row");
    const wordLabel = createElement("span", "ledger-word", word);
    if (!model.vocabulary.has(word)) {
      evidence.append(createElement("span", "evidence-token unknown", `${word} · new`));
      row.append(
        wordLabel,
        createElement("span", "ledger-count", "not seen"),
        createElement("span", "ledger-count", "not seen"),
        createElement("span", "ledger-lean unknown", "ignored")
      );
      wordLedger.append(row);
      continue;
    }
    const spamProbability = likelihood(model.classes.spam, word, model.vocabularySize);
    const normalProbability = likelihood(model.classes.normal, word, model.vocabularySize);
    const difference = Math.log(spamProbability / normalProbability);
    const tone = difference > 0.12 ? "spam" : difference < -0.12 ? "normal" : "";
    evidence.append(createElement("span", `evidence-token ${tone}`.trim(), word));
    const spamCount = model.classes.spam.tokens.get(word) || 0;
    const normalCount = model.classes.normal.tokens.get(word) || 0;
    const leanText = tone === "spam" ? "leans SPAM" : tone === "normal" ? "leans NORMAL" : "balanced";
    row.append(
      wordLabel,
      createElement("span", "ledger-count spam", `SPAM ${spamCount}`),
      createElement("span", "ledger-count normal", `NORMAL ${normalCount}`),
      createElement("span", `ledger-lean ${tone}`.trim(), leanText)
    );
    wordLedger.append(row);
  }
}

function updatePrediction(text) {
  const prediction = predict(text);
  if (!prediction) {
    resultClass.textContent = "—";
    resultClass.classList.remove("normal");
    scores.replaceChildren();
    evidence.replaceChildren();
    wordLedger.replaceChildren();
    predictionNote.textContent = "Add an English word so the model has something to compare.";
    predictionNote.classList.add("is-error");
    return;
  }

  predictionNote.classList.remove("is-error");
  resultClass.textContent = prediction.label.toUpperCase();
  resultClass.classList.toggle("normal", prediction.label === "normal");
  predictionNote.textContent = "Relative model scores from this small set of examples — not certainty.";
  renderScores(prediction);
  renderEvidence(prediction);
}

function refreshModel() {
  model = train(examples);
  renderExamples();
  renderPatterns();
  updatePrediction(messageInput.value);
}

teachForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = trainingText.value.trim();
  if (tokenize(text).length === 0) {
    teachStatus.textContent = "Please add at least one English word.";
    teachStatus.classList.add("is-error");
    trainingText.focus();
    return;
  }
  examples.push({ text, label: trainingLabel.value });
  trainingText.value = "";
  teachStatus.textContent = `Added as ${trainingLabel.value.toUpperCase()}. The model has learned from it.`;
  teachStatus.classList.remove("is-error");
  refreshModel();
  trainingText.focus();
});

predictForm.addEventListener("submit", (event) => {
  event.preventDefault();
  updatePrediction(messageInput.value);
});

document.querySelectorAll(".try-chip").forEach((button) => {
  button.addEventListener("click", () => {
    messageInput.value = button.dataset.message;
    updatePrediction(messageInput.value);
    messageInput.focus();
  });
});

refreshModel();
