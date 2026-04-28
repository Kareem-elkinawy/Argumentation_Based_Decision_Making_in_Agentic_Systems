async function runPipeline() {
  const text = document.getElementById('input-text').value.trim();
  if (!text) return;

  const btn = document.getElementById('run-btn');
  const status = document.getElementById('status');
  const errBox = document.getElementById('error-box');
  const results = document.getElementById('results');

  btn.disabled = true;
  status.innerHTML = '<span class="spinner"></span> Running pipeline…';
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
  renderVerdict(data);
  renderConditions(data);
  renderArguments(data);
  renderProfile(data);
  renderRules(data);
}

function renderVerdict(data) {
  const verdict = (data.verdict || '').toUpperCase();
  const banner = document.getElementById('verdict-banner');
  banner.className = 'verdict-banner ' + (
    verdict === 'PERMIT' ? 'permit' :
    verdict === 'DENY'   ? 'deny'   : 'conditional'
  );
  document.getElementById('verdict-value').textContent = verdict;
  document.getElementById('verdict-justification').textContent = data.justification || '';
}

function renderConditions(data) {
  const condSec = document.getElementById('conditions-section');
  const condList = document.getElementById('conditions-list');
  condList.innerHTML = '';
  if (data.conditions && data.conditions.length > 0) {
    condSec.style.display = 'block';
    data.conditions.forEach(c => {
      const li = document.createElement('li');
      li.textContent = c;
      condList.appendChild(li);
    });
  } else {
    condSec.style.display = 'none';
  }
}

function renderArguments(data) {
  const argsList = document.getElementById('args-list');
  argsList.innerHTML = '';
  const accepted = new Set(data.accepted_arguments || []);
  const defeated = new Set(data.defeated_arguments || []);

  (data.arguments || []).forEach(a => {
    const div = document.createElement('div');
    div.className = 'arg-item';
    const dotClass = accepted.has(a.id) ? 'accepted' : defeated.has(a.id) ? 'defeated' : 'neutral';
    div.innerHTML = `
      <div class="arg-dot ${dotClass}"></div>
      <div>
        <div class="arg-id">${a.id.replace(/GR(\d+)/, 'Rule$1')} · ${a.rule_type} · ${a.scope}</div>
        <div class="arg-desc">${a.description}</div>
      </div>
    `;
    argsList.appendChild(div);
  });
}

function renderProfile(data) {
  const profileGrid = document.getElementById('profile-grid');
  profileGrid.innerHTML = '';
  const profile = data.profile || {};
  Object.entries(profile).forEach(([k, v]) => {
    if (k === 'system_id') return;
    const div = document.createElement('div');
    div.className = 'profile-attr';
    const valClass = v === true ? 'true' : v === false ? 'false' : '';
    div.innerHTML = `
      <div class="attr-key">${k}</div>
      <div class="attr-val ${valClass}">${String(v)}</div>
    `;
    profileGrid.appendChild(div);
  });
}

function renderRules(data) {
  const rulesList = document.getElementById('rules-list');
  rulesList.innerHTML = '';
  (data.rules || []).forEach((r, i) => {
    const div = document.createElement('div');
    div.className = 'rule-item';
const attacks = r.attacks_rule
    ? `<div class="rule-attacks">attacks Rule ${r.attacks_rule.replace(/^GR(\d+)$/, '$1').replace(/^Rule(\d+)$/, '$1')}</div>`
      : '';
    div.innerHTML = `
      <div class="rule-name">Rule ${i + 1}</div>
      <div class="rule-meta">
        <span class="badge badge-${r.type}">${r.type}</span>
        <span class="badge badge-${(r.claim || '').toLowerCase()}">${r.claim}</span>
        <span class="badge badge-scope">${r.scope}</span>
      </div>
      <div class="rule-desc">${r.description}</div>
      ${attacks}
    `;
    rulesList.appendChild(div);
  });
}

const ta = document.getElementById('input-text');
ta.addEventListener('input', () => {
  ta.style.height = 'auto';
  ta.style.height = ta.scrollHeight + 'px';
});
ta.addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) runPipeline();
});