async function runPipeline() {
  const text = document.getElementById('input-text').value.trim();
  if (!text) return;

  const btn = document.getElementById('run-btn');
  const status = document.getElementById('status');
  const errBox = document.getElementById('error-box');
  const results = document.getElementById('results');

  btn.disabled = true;
  status.innerHTML = '<span class="spinner"></span> Running argumentation pipeline…';
  errBox.style.display = 'none';
  results.style.display = 'none';

  try {
    const res = await fetch('/api/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });

    const data = await res.json();

    if (!res.ok || data.error) {
      errBox.textContent = data.error || 'Unknown error';
      errBox.style.display = 'block';
      status.innerHTML = '';
      return;
    }

    renderResults(data);
    results.style.display = 'block';
    status.innerHTML = '';

  } catch (e) {
    errBox.textContent = 'Failed to reach server: ' + e.message;
    errBox.style.display = 'block';
    status.innerHTML = '';
  } finally {
    btn.disabled = false;
  }
}

function renderResults(data) {
  renderDecision(data);
  renderContext(data);
  renderArguments(data);
  renderAttacks(data);
  renderOpposingClaims(data);
  renderFacts(data);
}

// ── Decision banner ──────────────────────────────────────────
function renderDecision(data) {
  const decision = (data.decision || '').toUpperCase();
  const banner = document.getElementById('decision-banner');

  banner.className = 'decision-banner ' + (
    decision === 'OPTION_A'  ? 'option-a'  :
    decision === 'OPTION_B'  ? 'option-b'  : 'undecided'
  );

  document.getElementById('decision-value').textContent = data.decision_label || decision;

  const metaEl = document.getElementById('decision-meta');
  if (decision === 'OPTION_A') {
    metaEl.textContent = `vs. ${data.option_b_label}`;
  } else if (decision === 'OPTION_B') {
    metaEl.textContent = `vs. ${data.option_a_label}`;
  } else {
    metaEl.textContent = '';
  }

  document.getElementById('decision-justification').textContent = data.justification || '';

  // Score totals row
  const totalsEl = document.getElementById('decision-totals');
  if (totalsEl) {
    totalsEl.innerHTML = `
      <div class="total-pill option-a">
        <div class="total-label">${data.option_a_label}</div>
        <div class="total-value">${data.option_a_total_display ?? 0}</div>
      </div>
      <div class="total-pill option-b">
        <div class="total-label">${data.option_b_label}</div>
        <div class="total-value">${data.option_b_total_display ?? 0}</div>
      </div>
    `;
  }
}

// ── Decision context ─────────────────────────────────────────
function renderContext(data) {
  document.getElementById('ctx-option-a').textContent = data.option_a_label || '';
  document.getElementById('ctx-option-b').textContent = data.option_b_label || '';
  document.getElementById('ctx-criterion').textContent = data.decision_criterion || '';

  document.getElementById('col-header-a').textContent = data.option_a_label || 'Option A';
  document.getElementById('col-header-b').textContent = data.option_b_label || 'Option B';
}

// ── Arguments ────────────────────────────────────────────────
function renderArguments(data) {
  const allArgs = data.arguments || [];
  const aArgs = allArgs.filter(a => a.claim === 'OPTION_A');
  const bArgs = allArgs.filter(a => a.claim === 'OPTION_B');

  const colA = document.getElementById('args-option-a');
  const colB = document.getElementById('args-option-b');
  colA.innerHTML = '';
  colB.innerHTML = '';

  aArgs.forEach(a => colA.appendChild(buildArgCard(a)));
  bArgs.forEach(a => colB.appendChild(buildArgCard(a)));

  if (aArgs.length === 0) colA.innerHTML = '<div class="empty-msg">No arguments produced for this option.</div>';
  if (bArgs.length === 0) colB.innerHTML = '<div class="empty-msg">No arguments produced for this option.</div>';
}

function buildArgCard(arg) {
  const div = document.createElement('div');
  const statusClass = arg.status; // accepted | defeated | undecided
  div.className = `arg-card ${statusClass}`;

  const supportText = Object.entries(arg.support || {})
    .map(([k, v]) => `${k}: ${v}`)
    .join(', ');

  div.innerHTML = `
    <div class="arg-header">
      <span class="arg-id">${arg.id}</span>
      <span class="arg-dimension">${arg.dimension}</span>
      <span class="arg-status-badge ${statusClass}">${statusClass}</span>
    </div>
    <div class="arg-reasoning">${arg.reasoning}</div>
    ${supportText ? `<div class="arg-support"><strong>support:</strong> ${supportText}</div>` : ''}
    <div class="arg-scores">
      <span class="score-chip">base: <strong>${arg.base_strength_display}</strong></span>
      <span class="score-chip">survival: <strong>${arg.survival_factor.toFixed(2)}</strong></span>
      <span class="score-chip final">score: <strong>${arg.score_display}</strong></span>
    </div>
  `;
  return div;
}

// ── Attacks (full detail) ────────────────────────────────────
function renderAttacks(data) {
  const attacksSection = document.getElementById('attacks-section');
  const attacksList = document.getElementById('attacks-list');
  const attacks = data.attacks || [];

  if (attacks.length === 0) {
    attacksSection.style.display = 'block';
    attacksList.innerHTML = '<div class="empty-msg">No attacks were generated by either critic.</div>';
    return;
  }

  attacksSection.style.display = 'block';
  attacksList.innerHTML = '';

  attacks.forEach(atk => {
    const div = document.createElement('div');
    div.className = `attack-card ${atk.attacker.toLowerCase()} type-${atk.attack_type}`;

    const groundingHtml = atk.attack_type === 'input_concern'
      ? `<div class="attack-grounding"><strong>input quote:</strong> "${atk.input_quote}"</div>`
      : `<div class="attack-grounding"><strong>counter-support:</strong> ${
          Object.entries(atk.counter_support || {}).map(([k, v]) => `${k}: ${v}`).join(', ')
        }</div>`;

    div.innerHTML = `
      <div class="attack-header">
        <span class="attack-id">${atk.id}</span>
        <span class="attack-type-badge type-${atk.attack_type}">${atk.attack_type}</span>
        <span class="attack-from">${atk.attacker.replace('_', ' ')}</span>
        <span class="attack-arrow">→</span>
        <span class="attack-target">${atk.target_argument_id}</span>
        <span class="attack-strength">strength: <strong>${atk.strength_display}</strong></span>
      </div>
      <div class="attack-reasoning">${atk.reasoning}</div>
      ${groundingHtml}
    `;
    attacksList.appendChild(div);
  });
}

// ── Case facts: Option A and Option B side-by-side ───────────
function renderFacts(data) {
  const wrap = document.getElementById('facts-wrap');
  if (!wrap) return;
  wrap.innerHTML = '';

  const aBlock = buildFactsBlock(data.option_a_label || 'Option A', data.option_a_facts || {}, 'option-a');
  const bBlock = buildFactsBlock(data.option_b_label || 'Option B', data.option_b_facts || {}, 'option-b');
  wrap.appendChild(aBlock);
  wrap.appendChild(bBlock);
}

function buildFactsBlock(label, facts, sideClass) {
  const wrapper = document.createElement('div');
  wrapper.className = `facts-block ${sideClass}`;

  const header = document.createElement('div');
  header.className = 'facts-header';
  header.textContent = label;
  wrapper.appendChild(header);

  const grid = document.createElement('div');
  grid.className = 'profile-grid';

  Object.entries(facts).forEach(([k, entry]) => {
    // Support both polarity format {value, polarity} and legacy scalar
    let value, polarity;
    if (entry !== null && typeof entry === 'object' && 'value' in entry) {
      value = entry.value;
      polarity = entry.polarity || 'supporting';
    } else {
      value = entry;
      polarity = 'supporting';
    }

    const item = document.createElement('div');
    item.className = `profile-attr polarity-${polarity}`;
    const valClass = value === true ? 'true' : value === false ? 'false' : '';
    const polarityIcon = polarity === 'supporting' ? '+' : '−';
    item.innerHTML = `
      <div class="attr-key">
        <span class="polarity-badge polarity-${polarity}" title="${polarity}">${polarityIcon}</span>
        ${k.replace(/_/g, ' ')}
      </div>
      <div class="attr-val ${valClass}">${String(value)}</div>
    `;
    grid.appendChild(item);
  });
  wrapper.appendChild(grid);
  return wrapper;
}

// ── Opposing claims ────────────────────────────────────────
function renderOpposingClaims(data) {
  const section = document.getElementById('opposing-claims-section');
  const list = document.getElementById('opposing-claims-list');
  const claims = data.opposing_claims || [];

  if (claims.length === 0) {
    section.style.display = 'none';
    return;
  }

  section.style.display = 'block';
  list.innerHTML = '';

  claims.forEach(opp => {
    const div = document.createElement('div');
    const againstSide = opp.claim === 'OPTION_A' ? 'option-a' : 'option-b';
    div.className = `opposing-claim-card against-${againstSide}`;
    const againstLabel = opp.claim === 'OPTION_A' ? data.option_a_label : data.option_b_label;
    const supportText = Object.entries(opp.support || {})
      .map(([k, v]) => `${k}: ${v}`).join(', ');
    div.innerHTML = `
      <div class="opposing-claim-header">
        <span class="opposing-claim-id">${opp.id}</span>
        <span class="opposing-claim-badge">opposing claim</span>
        <span class="opposing-claim-dimension">${opp.dimension}</span>
        <span class="opposing-claim-against">against ${againstLabel}</span>
        <span class="opposing-claim-penalty">penalty: <strong>${opp.score_display}</strong></span>
      </div>
      <div class="opposing-claim-reasoning">${opp.reasoning}</div>
      ${supportText ? `<div class="opposing-claim-support"><strong>grounded in:</strong> ${supportText}</div>` : ''}
    `;
    list.appendChild(div);
  });
}

// ── Auto-resize textarea ─────────────────────────────────────
const ta = document.getElementById('input-text');
ta.addEventListener('input', () => {
  ta.style.height = 'auto';
  ta.style.height = ta.scrollHeight + 'px';
});
ta.addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) runPipeline();
});
