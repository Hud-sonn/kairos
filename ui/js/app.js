// ─── State ─────────────────────────────────────────────────────────────
const STATE = {
  orb: 'idle',
  detail: '',
  dashboardOpen: false,
  micActive: false,
  pendingPermissionCount: 0,
};

// ─── DOM refs ──────────────────────────────────────────────────────────
const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);

const orbContainer = $('#orb-container');
const orbLabel = $('#orb-label');
const orbDetail = $('#orb-status-detail');
const ambientGlow = $('#ambient-glow');
const dashboard = $('#dashboard');
const dockListen = $('#dock-listen');
const dockControl = $('#dock-control');
const dockDashboard = $('#dock-dashboard');
const dashboardClose = $('#dashboard-close');
const dashboardNewChat = $('#dashboard-new-chat');
const dashboardTabs = $$('.dashboard-tab');
const panes = {
  conversation: $('#pane-conversation'),
  transcript: $('#pane-transcript'),
  settings: $('#pane-settings'),
  actionlog: $('#pane-actionlog'),
  memory: $('#pane-memory'),
  logs: $('#pane-logs'),
};
const messagesContainer = $('#conversation-messages');
const chatInput = $('#chat-input');
const chatSend = $('#chat-send');
const toastContainer = $('#toast-container');
const permBanner = $('#perm-banner');
const onboarding = $('#onboarding-overlay');

// ─── Orb state management ──────────────────────────────────────────────
const ORB_CLASSES = ['orb-idle', 'orb-listening', 'orb-processing', 'orb-speaking', 'orb-error', 'orb-permission'];
const STATE_LABELS = {
  idle: 'Idle',
  listening: 'Listening',
  processing: 'Processing',
  speaking: 'Speaking',
  error: 'Error',
  permission: 'Needs Permission',
};
const STATE_CLASS = {
  idle: 'orb-idle',
  listening: 'orb-listening',
  processing: 'orb-processing',
  speaking: 'orb-speaking',
  error: 'orb-error',
  permission: 'orb-permission',
};

function setOrbState(state, detail) {
  STATE.orb = state || 'idle';
  STATE.detail = detail || '';
  ORB_CLASSES.forEach((c) => orbContainer.classList.remove(c));
  orbContainer.classList.add(STATE_CLASS[STATE.orb] || 'orb-idle');
  orbLabel.textContent = STATE_LABELS[STATE.orb] || 'Idle';
  orbDetail.textContent = STATE.detail;
  orbDetail.classList.toggle('show', !!STATE.detail);
}

// ─── Toast ─────────────────────────────────────────────────────────────
function showToast(msg, level = 'info') {
  const el = document.createElement('div');
  el.className = `toast ${level === 'error' ? 'error' : ''}`;
  el.textContent = msg;
  toastContainer.appendChild(el);
  setTimeout(() => el.remove(), 3000);
}

// ─── Conversation ──────────────────────────────────────────────────────
function addMessage(role, content, ts) {
  const el = document.createElement('div');
  el.className = `msg ${role}`;
  const time = ts || new Date().toLocaleTimeString();
  el.innerHTML = `${content}<div class="timestamp">${time}</div>`;
  messagesContainer.appendChild(el);
  messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

function clearConversation() {
  messagesContainer.innerHTML = '';
}

// ─── Permission banner (supports queue) ────────────────────────────────
let permissionQueue = [];
let permissionVisible = false;

function showPermissionBanner(data) {
  permissionQueue.push(data);
  STATE.pendingPermissionCount = permissionQueue.length;
  if (!permissionVisible) {
    showNextPermission();
  }
}

function showNextPermission() {
  if (permissionQueue.length === 0) {
    permBanner.classList.remove('show');
    permissionVisible = false;
    return;
  }
  permissionVisible = true;
  const data = permissionQueue[0];
  const cmdEl = permBanner.querySelector('.perm-cmd');
  const ctxEl = permBanner.querySelector('.perm-ctx');
  const countEl = permBanner.querySelector('.perm-count');
  if (cmdEl) cmdEl.textContent = `${data.command} (${data.category})`;
  if (ctxEl) ctxEl.textContent = data.context || '';
  if (countEl) countEl.textContent = permissionQueue.length > 1 ? `+${permissionQueue.length - 1} more` : '';
  permBanner.classList.add('show');
  // Auto-open dashboard if closed
  if (!STATE.dashboardOpen) toggleDashboard(true);
}

function resolveCurrentPermission() {
  if (permissionQueue.length > 0) {
    permissionQueue.shift();
  }
  STATE.pendingPermissionCount = permissionQueue.length;
  if (permissionQueue.length > 0) {
    showNextPermission();
  } else {
    permBanner.classList.remove('show');
    permissionVisible = false;
  }
}

function sendPermissionDecision(decision) {
  const current = permissionQueue[0];
  if (!current) return;
  const data = { action: current.category, decision };
  fetch('/api/permission', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  }).catch((err) => showToast('Failed to send permission: ' + err.message, 'error'));
  resolveCurrentPermission();
}

// ─── Dashboard ─────────────────────────────────────────────────────────
function toggleDashboard(open) {
  STATE.dashboardOpen = open !== undefined ? open : !STATE.dashboardOpen;
  dashboard.classList.toggle('open', STATE.dashboardOpen);
  const orbSection = $('#orb-section');
  if (orbSection) {
    orbSection.style.transform = STATE.dashboardOpen ? 'translateY(-30vh)' : 'translateY(0)';
  }
}

function switchPane(paneId) {
  dashboardTabs.forEach((t) => t.classList.toggle('active', t.dataset.pane === paneId));
  Object.values(panes).forEach((p) => p?.classList.remove('active'));
  const target = document.getElementById(paneId);
  if (target) target.classList.add('active');
}

// ─── Settings rendering ────────────────────────────────────────────────
function renderSettings(config) {
  const p = panes.settings;
  if (!p) return;
  const c = config || {};
  let html = '<div class="settings-form">';

  const fields = [
    { key: 'wake_word', label: 'Wake Word', type: 'text', default: 'kairos' },
    { key: 'vad_threshold', label: 'VAD Threshold', type: 'range', min: 0, max: 1, step: 0.05, default: 0.3 },
    { key: 'mic_device', label: 'Mic Device Index', type: 'number', default: '' },
    { key: 'tts_enabled', label: 'Text-to-Speech', type: 'checkbox', default: true },
    { key: 'stt_enabled', label: 'Speech-to-Text', type: 'checkbox', default: true },
    { key: 'auto_listen', label: 'Auto-listen after speaking', type: 'checkbox', default: false },
    { key: 'tts_voice', label: 'TTS Voice', type: 'select', options: ['alloy', 'echo', 'fable', 'onyx', 'nova', 'shimmer'], default: 'nova' },
  ];

  fields.forEach((f) => {
    const val = c[f.key] !== undefined ? c[f.key] : f.default;
    if (f.type === 'checkbox') {
      html += `<label class="setting-row"><span>${f.label}</span><input type="checkbox" data-key="${f.key}" ${val ? 'checked' : ''}></label>`;
    } else if (f.type === 'range') {
      html += `<div class="setting-row"><span>${f.label}</span><div class="range-wrap"><input type="range" data-key="${f.key}" min="${f.min}" max="${f.max}" step="${f.step}" value="${val}"><span class="range-val">${val}</span></div></div>`;
    } else if (f.type === 'select') {
      const opts = f.options.map((o) => `<option value="${o}" ${val === o ? 'selected' : ''}>${o}</option>`).join('');
      html += `<div class="setting-row"><span>${f.label}</span><select data-key="${f.key}">${opts}</select></div>`;
    } else {
      html += `<div class="setting-row"><span>${f.label}</span><input type="${f.type}" data-key="${f.key}" value="${val || ''}" placeholder="${f.default || ''}"></div>`;
    }
  });

  html += '</div>';
  p.innerHTML = html;

  // Auto-save on change
  p.querySelectorAll('input, select').forEach((el) => {
    el.addEventListener('change', () => {
      const key = el.dataset.key;
      let value;
      if (el.type === 'checkbox') value = el.checked;
      else if (el.type === 'number') value = el.value ? Number(el.value) : '';
      else value = el.value;
      saveSetting(key, value);
    });
  });
}

function saveSetting(key, value) {
  fetch('/api/settings', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ [key]: value }),
  }).catch((err) => showToast('Failed to save setting: ' + err.message, 'error'));
}

// ─── Onboarding ────────────────────────────────────────────────────────
let onboardingStep = 1;
const TOTAL_ONBOARDING_STEPS = 3;

function showOnboardingStep(step) {
  onboardingStep = step;
  $$('.onboarding-step').forEach((el) => el.classList.remove('active'));
  const target = document.getElementById(`onboarding-step-${step}`);
  if (target) target.classList.add('active');

  const prev = $('#onboarding-prev');
  const next = $('#onboarding-next');
  const done = $('#onboarding-done');

  prev.style.display = step > 1 ? '' : 'none';
  next.style.display = step < TOTAL_ONBOARDING_STEPS ? '' : 'none';
  done.style.display = step >= TOTAL_ONBOARDING_STEPS ? '' : 'none';
}

function completeOnboarding() {
  const apiKey = $('#onboarding-api-key')?.value?.trim();
  if (apiKey) {
    saveSetting('api_key', apiKey);
  }
  onboarding.classList.add('hidden');
  setTimeout(() => { onboarding.style.display = 'none'; }, 300);
}

// ─── SSE event source ──────────────────────────────────────────────────
function connectSSE() {
  const evtSource = new EventSource('/events');

  evtSource.addEventListener('state', (e) => {
    try {
      const d = JSON.parse(e.data);
      const raw = d.status || '';
      const mapped = { idle: 'idle', listening: 'listening', processing: 'processing', speaking: 'speaking', error: 'error' };
      // Override with permission state if permissions are pending
      const effectiveState = STATE.pendingPermissionCount > 0 && mapped[raw] === 'idle' ? 'permission' : mapped[raw];
      setOrbState(effectiveState || 'idle', d.transcript || '');
    } catch (_) {}
  });

  evtSource.addEventListener('conversation', (e) => {
    try {
      const d = JSON.parse(e.data);
      addMessage(d.role || 'assistant', d.content, d.timestamp);
    } catch (_) {}
  });

  evtSource.addEventListener('permission_request', (e) => {
    try {
      const d = JSON.parse(e.data);
      STATE.pendingPermissionCount++;
      showPermissionBanner(d);
      setOrbState('permission', `Waiting: ${d.command}`);
    } catch (_) {}
  });

  evtSource.addEventListener('action', (e) => {
    try {
      const d = JSON.parse(e.data);
      const p = panes.actionlog;
      if (p) {
        const el = document.createElement('div');
        el.className = `action-line ${d.status === 'pending' ? 'action-pending' : d.status === 'ok' ? 'action-ok' : ''}`;
        el.textContent = `[${d.timestamp || ''}] ${d.command || d.action || ''} — ${d.status || ''}`;
        p.appendChild(el);
        p.scrollTop = p.scrollHeight;
      }
      // Decrement pending count when a pending action resolves
      if (d.status === 'ok' || d.status === 'fail') {
        STATE.pendingPermissionCount = Math.max(0, STATE.pendingPermissionCount - 1);
        if (STATE.pendingPermissionCount === 0) {
          // Reset to idle — the next state event will pick it up
          setOrbState('idle', '');
        }
      }
    } catch (_) {}
  });

  evtSource.addEventListener('memory', (e) => {
    try {
      const d = JSON.parse(e.data);
      const p = panes.memory;
      if (p && d.summaries) {
        p.innerHTML = '';
        d.summaries.forEach((s) => {
          const el = document.createElement('div');
          el.className = 'memory-entry';
          el.textContent = typeof s === 'string' ? s : s.summary || JSON.stringify(s);
          p.appendChild(el);
        });
      }
    } catch (_) {}
  });

  evtSource.addEventListener('settings', (e) => {
    try {
      const d = JSON.parse(e.data);
      renderSettings(d);
    } catch (_) {}
  });

  evtSource.onerror = () => {
    // Will auto-reconnect
  };
}

// ─── Initialization ────────────────────────────────────────────────────
function init() {
  connectSSE();

  // Dock buttons
  dockListen?.addEventListener('click', () => {
    fetch('/api/voice/activate', { method: 'POST' }).catch(() => {});
    toggleDashboard(false);
  });
  dockControl?.addEventListener('click', () => {
    toggleDashboard(false);
  });
  dockDashboard?.addEventListener('click', () => toggleDashboard());

  // Dashboard
  dashboardClose?.addEventListener('click', () => toggleDashboard(false));
  dashboardNewChat?.addEventListener('click', () => {
    clearConversation();
    fetch('/api/chat/new', { method: 'POST' }).catch(() => {});
  });

  // Tabs
  dashboardTabs.forEach((tab) => {
    tab.addEventListener('click', () => switchPane(tab.dataset.pane));
  });

  // Chat send
  function sendChat() {
    const text = chatInput?.value?.trim();
    if (!text) return;
    addMessage('user', text);
    chatInput.value = '';
    fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    }).catch((err) => showToast('Chat failed: ' + err.message, 'error'));
  }
  chatSend?.addEventListener('click', sendChat);
  chatInput?.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); } });

  // Permission buttons
  $('#perm-allow')?.addEventListener('click', () => sendPermissionDecision('allow'));
  $('#perm-deny')?.addEventListener('click', () => sendPermissionDecision('deny'));
  $('#perm-always')?.addEventListener('click', () => sendPermissionDecision('always_allow'));
  $('#perm-always-deny')?.addEventListener('click', () => sendPermissionDecision('always_deny'));

  // Keyboard shortcuts
  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey && e.key === 'k') {
      e.preventDefault();
      toggleDashboard();
    }
    if (e.key === 'Escape') {
      if (STATE.dashboardOpen) toggleDashboard(false);
    }
  });

  // Onboarding
  $('#onboarding-next')?.addEventListener('click', () => showOnboardingStep(onboardingStep + 1));
  $('#onboarding-prev')?.addEventListener('click', () => showOnboardingStep(onboardingStep - 1));
  $('#onboarding-done')?.addEventListener('click', completeOnboarding);

  // Check if onboarding should show (fetch settings to see if API key exists)
  fetch('/api/settings')
    .then((r) => r.json())
    .then((cfg) => {
      if (cfg && cfg.api_key) {
        onboarding.style.display = 'none';
        onboarding.classList.add('hidden');
      }
      renderSettings(cfg);
    })
    .catch(() => {});
}

// ─── Start ──────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', init);
