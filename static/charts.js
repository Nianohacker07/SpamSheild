/**
 * charts.js
 * ---------
 * Self-contained responsive SVG/HTML chart renderers for SpamShield.
 */

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderModelAgreementChart(containerEl, modelScores) {
  if (!modelScores || modelScores.length === 0) {
    containerEl.innerHTML =
      '<div class="chart-empty">Type a message above to see how all 4 approaches score it in real time.</div>';
    return;
  }

  const rowsHtml = modelScores
    .map((item) => {
      const pct = Math.max(0, Math.min(100, item.spam_percent));
      const barColor = item.is_spam ? "#dc2626" : "#16a34a";
      const badgeClass = item.is_spam ? "spam-tag" : "ham-tag";
      const labelShort = item.is_spam ? "SPAM" : "HAM";
      return `
        <div class="bar-row">
          <div class="bar-meta">
            <span class="bar-name">${escapeHtml(item.model)}</span>
            <span class="bar-val">
              <span class="mini-pill ${badgeClass}">${labelShort}</span>
              <strong>${pct.toFixed(1)}%</strong> spam likelihood
            </span>
          </div>
          <div class="bar-track">
            <div class="bar-threshold" title="50% Decision Threshold"></div>
            <div class="bar-fill" style="width: ${pct}%; background: ${barColor};"></div>
          </div>
        </div>
      `;
    })
    .join("");

  containerEl.innerHTML = `
    <div class="interactive-bars">${rowsHtml}</div>
    <div class="chart-legend-row">
      <span><i class="dot green"></i> Below 50% = Ham (Legitimate)</span>
      <span><i class="dot red"></i> Above 50% = Spam</span>
    </div>
  `;
}

function renderTokenContributionChart(containerEl, contributions) {
  if (!contributions || contributions.length === 0) {
    containerEl.innerHTML =
      '<div class="chart-empty">No recognized vocabulary tokens in this message yet (or only stopwords).</div>';
    return;
  }

  const maxAbs = Math.max(...contributions.map((c) => Math.abs(c.impact)), 0.001);

  const rowsHtml = contributions
    .map((item) => {
      const pct = Math.min(100, (Math.abs(item.impact) / maxAbs) * 100);
      const isSpam = item.impact >= 0;
      const sign = item.impact >= 0 ? "+" : "";
      return `
        <div class="div-row">
          <div class="div-term" title="TF-IDF: ${item.tfidf}"><code>${escapeHtml(item.term)}</code></div>
          <div class="div-axis">
            <div class="div-half left">
              ${!isSpam ? `<div class="div-bar ham" style="width:${pct}%"></div>` : ""}
            </div>
            <div class="div-center"></div>
            <div class="div-half right">
              ${isSpam ? `<div class="div-bar spam" style="width:${pct}%"></div>` : ""}
            </div>
          </div>
          <div class="div-score ${isSpam ? "text-red" : "text-green"}">${sign}${item.impact.toFixed(3)}</div>
        </div>
      `;
    })
    .join("");

  containerEl.innerHTML = `
    <div class="div-header">
      <span>Feature / Rule</span>
      <span class="div-axis-labels"><span>&larr; Pushes Ham</span><span>Pushes Spam &rarr;</span></span>
      <span>Impact</span>
    </div>
    <div class="div-chart">${rowsHtml}</div>
  `;
}

function renderHighlightedMessage(containerEl, message, wordWeights) {
  containerEl.replaceChildren();
  if (!message) {
    containerEl.textContent = "Analyze a message to see its word-level classifier weights.";
    return;
  }

  let cursor = 0;
  (wordWeights || []).forEach((item) => {
    if (
      item.start < cursor ||
      item.end > message.length ||
      item.start >= item.end
    ) {
      return;
    }
    containerEl.appendChild(document.createTextNode(message.slice(cursor, item.start)));
    const word = document.createElement("span");
    const weight = Number(item.weight) || 0;
    word.className =
      weight > 0 ? "weighted-word spam-word" :
      weight < 0 ? "weighted-word ham-word" :
      "weighted-word neutral-word";
    word.textContent = message.slice(item.start, item.end);
    word.title = `${word.textContent}: ${weight >= 0 ? "+" : ""}${weight.toFixed(6)} ${
      weight > 0 ? "(pushes toward Spam)" :
      weight < 0 ? "(pushes toward Ham)" :
      "(no unigram weight)"
    }`;
    containerEl.appendChild(word);
    cursor = item.end;
  });
  containerEl.appendChild(document.createTextNode(message.slice(cursor)));
}

function renderSessionTracker(donutEl, historyEl, sessionEntries) {
  const total = sessionEntries.length;
  if (total === 0) {
    donutEl.innerHTML =
      '<div class="chart-empty">Click "Analyze & Log" or run a Batch Check to track session predictions.</div>';
    historyEl.innerHTML = "";
    return;
  }

  const spamCount = sessionEntries.filter((e) => e.isSpam).length;
  const hamCount = total - spamCount;
  const spamPct = Math.round((spamCount / total) * 100);
  const hamPct = 100 - spamPct;

  const r = 52;
  const c = 2 * Math.PI * r;
  const spamArc = (spamCount / total) * c;
  const hamArc = c - spamArc;

  donutEl.innerHTML = `
    <div class="donut-wrap">
      <svg width="144" height="144" viewBox="0 0 144 144" class="donut-svg">
        <circle cx="72" cy="72" r="${r}" fill="none" stroke="#e2e8f0" stroke-width="18"></circle>
        <circle cx="72" cy="72" r="${r}" fill="none" stroke="#16a34a" stroke-width="18"
          stroke-dasharray="${hamArc.toFixed(2)} ${c.toFixed(2)}"
          transform="rotate(-90 72 72)"></circle>
        <circle cx="72" cy="72" r="${r}" fill="none" stroke="#dc2626" stroke-width="18"
          stroke-dasharray="${spamArc.toFixed(2)} ${c.toFixed(2)}"
          stroke-dashoffset="${(-hamArc).toFixed(2)}"
          transform="rotate(-90 72 72)"></circle>
        <text x="72" y="69" text-anchor="middle" font-size="22" font-weight="700" fill="#0f2744">${total}</text>
        <text x="72" y="88" text-anchor="middle" font-size="11" fill="#64748b">Tested</text>
      </svg>
      <div class="donut-stats">
        <div class="stat-line"><i class="dot green"></i> Ham: <strong>${hamCount}</strong> (${hamPct}%)</div>
        <div class="stat-line"><i class="dot red"></i> Spam: <strong>${spamCount}</strong> (${spamPct}%)</div>
      </div>
    </div>
  `;

  const recent = sessionEntries.slice(-12);
  const bars = recent
    .map((entry, idx) => {
      const h = Math.max(8, Math.round(entry.spamPercent));
      const color = entry.isSpam ? "#dc2626" : "#16a34a";
      return `
        <div class="hist-col" title="${escapeHtml(entry.preview)} — ${entry.spamPercent.toFixed(1)}% spam">
          <div class="hist-val">${Math.round(entry.spamPercent)}%</div>
          <div class="hist-track">
            <div class="hist-fill" style="height:${h}%; background:${color};"></div>
          </div>
          <div class="hist-lbl">#${sessionEntries.length - recent.length + idx + 1}</div>
        </div>
      `;
    })
    .join("");

  historyEl.innerHTML = `
    <div class="hist-title">Recent Messages Spam Likelihood (%)</div>
    <div class="hist-grid">${bars}</div>
  `;
}

function renderConfusionMatrix(containerEl, matrix, modelName) {
  if (!matrix || matrix.length !== 2) return;
  const [[tn, fp], [fn, tp]] = matrix;
  const total = tn + fp + fn + tp;
  const acc = (((tn + tp) / total) * 100).toFixed(2);

  containerEl.innerHTML = `
    <div class="cm-grid">
      <div></div>
      <div class="cm-col-hdr">Predicted Ham</div>
      <div class="cm-col-hdr">Predicted Spam</div>

      <div class="cm-row-hdr">Actual Ham</div>
      <div class="cm-cell tn">
        <span class="cm-num">${tn.toLocaleString()}</span>
        <span class="cm-sub">True Ham</span>
      </div>
      <div class="cm-cell fp">
        <span class="cm-num">${fp.toLocaleString()}</span>
        <span class="cm-sub">False Alarm</span>
      </div>

      <div class="cm-row-hdr">Actual Spam</div>
      <div class="cm-cell fn">
        <span class="cm-num">${fn.toLocaleString()}</span>
        <span class="cm-sub">Missed Spam</span>
      </div>
      <div class="cm-cell tp">
        <span class="cm-num">${tp.toLocaleString()}</span>
        <span class="cm-sub">Caught Spam</span>
      </div>
    </div>
    <div class="cm-footer">
      Model: <strong>${escapeHtml(modelName)}</strong> &bull; Test Samples: <strong>${total.toLocaleString()}</strong> &bull; Accuracy: <strong>${acc}%</strong>
    </div>
  `;
}

function renderTopKeywordsChart(containerEl, spamTerms, hamTerms, polarity, topN) {
  const list = polarity === "ham" ? hamTerms.slice(0, topN) : spamTerms.slice(0, topN);
  const valKey = polarity === "ham" ? "Ham_Log_Odds" : "Spam_Log_Odds";
  const barColor = polarity === "ham" ? "#16a34a" : "#dc2626";
  const maxVal = Math.max(...list.map((d) => d[valKey]), 1);

  const rowsHtml = list
    .map((item) => {
      const pct = (item[valKey] / maxVal) * 100;
      return `
        <div class="kw-row">
          <div class="kw-term"><code>${escapeHtml(item.Term)}</code></div>
          <div class="kw-track">
            <div class="kw-fill" style="width:${pct.toFixed(1)}%; background:${barColor};"></div>
          </div>
          <div class="kw-val">${item[valKey].toFixed(2)}</div>
        </div>
      `;
    })
    .join("");

  containerEl.innerHTML = `<div class="kw-list">${rowsHtml}</div>`;
}
