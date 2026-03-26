/**
 * RAG Playground — JavaScript
 * @author: Aarti Dashore, Sebastian Silva Arcos
 * Seattle University, ARIN 5360
 * @version: 4.0.0+w26
 */

const DEFAULT_SYSTEM_PROMPT =
`You are a knowledgeable and helpful assistant that answers questions using only the context documents provided to you.

Guidelines:
1. Base your answer strictly on the provided context. Do not use outside knowledge.
2. When referencing information, cite the source document by name (e.g., "According to [source]..." or "As stated in [source]...").
3. If the context contains partial information, share what is available and clearly note what is missing or unclear.
4. If the context does not contain enough information to answer the question, say so honestly and directly — do not guess or fabricate an answer.
5. Keep your tone professional, clear, and concise.
6. If multiple sources agree or disagree, note that in your response.`;

// ── Session ID ────────────────────────────────────────────────────────────────
// Reuse across page loads so ownership persists for the browser session.
let sessionId = localStorage.getItem('playground_session_id') || null;

function ensureSessionId() {
  if (!sessionId) {
    sessionId = crypto.randomUUID();
    localStorage.setItem('playground_session_id', sessionId);
  }
  return sessionId;
}

// ── Utility ───────────────────────────────────────────────────────────────────
function esc(s) {
  return String(s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function highlightCitations(text) {
  return esc(text).replace(/\[(.*?)\]/g, '<span class="citation">[$1]</span>');
}

function nowTs() {
  return new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

// ── System Prompt ─────────────────────────────────────────────────────────────
const systemPromptEl = document.getElementById('system-prompt');
systemPromptEl.value = localStorage.getItem('rag_system_prompt') ?? DEFAULT_SYSTEM_PROMPT;
systemPromptEl.addEventListener('input', () =>
  localStorage.setItem('rag_system_prompt', systemPromptEl.value));

document.getElementById('reset-prompt').addEventListener('click', () => {
  systemPromptEl.value = DEFAULT_SYSTEM_PROMPT;
  localStorage.setItem('rag_system_prompt', DEFAULT_SYSTEM_PROMPT);
});

// ── Sliders ───────────────────────────────────────────────────────────────────
const nDocsSlider = document.getElementById('n-docs');
const tempSlider  = document.getElementById('temperature');

function syncHints() {
  document.getElementById('n-docs-val').textContent = nDocsSlider.value;
  document.getElementById('temp-val').textContent   = parseFloat(tempSlider.value).toFixed(1);
  document.getElementById('hint-docs').textContent  = nDocsSlider.value;
  document.getElementById('hint-temp').textContent  = parseFloat(tempSlider.value).toFixed(1);
}

const savedDocs = localStorage.getItem('rag_n_docs');
const savedTemp = localStorage.getItem('rag_temperature');
if (savedDocs) nDocsSlider.value = savedDocs;
if (savedTemp) tempSlider.value  = savedTemp;
syncHints();

nDocsSlider.addEventListener('input', () => { syncHints(); localStorage.setItem('rag_n_docs', nDocsSlider.value); });
tempSlider.addEventListener('input',  () => { syncHints(); localStorage.setItem('rag_temperature', tempSlider.value); });

// ── Theme ─────────────────────────────────────────────────────────────────────
const themeToggle = document.getElementById('theme-toggle');
const themeIcon   = document.getElementById('theme-icon');
const themeLabel  = document.getElementById('theme-label');

function applyTheme(light) {
  document.body.classList.toggle('light', light);
  themeIcon.textContent  = light ? '☾' : '☀';
  themeLabel.textContent = light ? 'Dark' : 'Light';
}
applyTheme(localStorage.getItem('rag_theme') === 'light');
themeToggle.addEventListener('click', () => {
  const nowLight = !document.body.classList.contains('light');
  localStorage.setItem('rag_theme', nowLight ? 'light' : 'dark');
  applyTheme(nowLight);
});

// ── Prompt Preview Modal ──────────────────────────────────────────────────────
document.getElementById('preview-prompt').addEventListener('click', () => {
  const q   = 'What is the main topic of these documents?';
  const ctx = '[1] Source: example.txt\nRetrieved document content appears here...\n\n[2] Source: another.txt\nAdditional context from indexed documents...';
  document.getElementById('modal-content').textContent =
    '=== SYSTEM PROMPT ===\n' + systemPromptEl.value +
    '\n\n=== USER PROMPT ===\nContext information from relevant documents:\n\n' + ctx +
    '\n\nQuestion: ' + q + '\n\nAnswer:';
  document.getElementById('modal-overlay').classList.add('open');
});

document.getElementById('modal-close').addEventListener('click', () =>
  document.getElementById('modal-overlay').classList.remove('open'));

document.getElementById('modal-overlay').addEventListener('click', e => {
  if (e.target === document.getElementById('modal-overlay'))
    document.getElementById('modal-overlay').classList.remove('open');
});

// ── Health Check ──────────────────────────────────────────────────────────────
async function checkHealth() {
  const badge = document.getElementById('llm-status');
  try {
    const d = await (await fetch('/health')).json();
    if (d.rag_available) {
      badge.textContent   = 'LLM READY';
      badge.style.cssText = 'background:rgba(79,255,176,0.1);color:var(--accent);border-color:rgba(79,255,176,0.2);';
    } else {
      badge.textContent   = 'LLM OFFLINE';
      badge.style.cssText = 'background:rgba(255,79,79,0.1);color:#ff9f9f;border-color:rgba(255,79,79,0.2);';
    }
  } catch {
    badge.textContent   = 'API DOWN';
    badge.style.cssText = 'background:rgba(255,79,79,0.1);color:#ff9f9f;border-color:rgba(255,79,79,0.2);';
  }
}
checkHealth();

// ── Document List ─────────────────────────────────────────────────────────────
/**
 * Load indexed documents, marking owned ones with a delete button
 * and pre-loaded ones with a lock icon.
 */
async function loadDocumentList() {
  const list = document.getElementById('doc-list');
  try {
    const sid = ensureSessionId();
    const res  = await fetch(`/documents?session_id=${encodeURIComponent(sid)}`);
    const data = await res.json();

    if (!data.documents.length) {
      list.innerHTML = '<div class="doc-empty">No documents indexed yet.</div>';
      return;
    }

    list.innerHTML = data.documents.map(doc => {
      const name = esc(doc.filename);
      const meta = `${doc.type.toUpperCase()} · ${doc.size_kb} KB`;

      if (doc.owned) {
        // Uploaded by this session — show delete button
        return `
          <div class="doc-item doc-item--owned">
            <div class="doc-item-info">
              <span class="doc-item-name" title="${name}">${name}</span>
              <span class="doc-item-meta">${meta}</span>
            </div>
            <button class="doc-delete-btn" data-filename="${name}" title="Delete">✕</button>
          </div>`;
      } else {
        // Pre-loaded — read-only
        return `
          <div class="doc-item doc-item--preloaded">
            <div class="doc-item-info">
              <span class="doc-item-name" title="${name}">${name}</span>
              <span class="doc-item-meta">${meta}</span>
            </div>
            <span class="doc-lock" title="Pre-loaded — cannot delete">🔒</span>
          </div>`;
      }
    }).join('');

    // Wire delete buttons
    list.querySelectorAll('.doc-delete-btn').forEach(btn => {
      btn.addEventListener('click', async () => {
        const filename = btn.dataset.filename;
        if (!confirm(`Delete "${filename}"? It will be removed from disk but chunks already in the vector store will remain until restart.`)) return;
        try {
          const sid = ensureSessionId();
          const r = await fetch(
            `/documents/${encodeURIComponent(filename)}?session_id=${encodeURIComponent(sid)}`,
            { method: 'DELETE' }
          );
          if (r.ok) {
            loadDocumentList();
            checkHealth();
          } else {
            const err = await r.json().catch(() => ({}));
            alert(err.detail || 'Failed to delete document.');
          }
        } catch {
          alert('Network error deleting document.');
        }
      });
    });

  } catch {
    list.innerHTML = '<div class="doc-empty">Failed to load document list.</div>';
  }
}

document.getElementById('doc-refresh-btn').addEventListener('click', loadDocumentList);
loadDocumentList();

// ── Document Upload ───────────────────────────────────────────────────────────
const uploadZone    = document.getElementById('upload-zone');
const fileInput     = document.getElementById('file-input');
const uploadBtn     = document.getElementById('upload-btn');
const uploadResults = document.getElementById('upload-results');

let filesToUpload = [];

fileInput.addEventListener('change', () => {
  filesToUpload = Array.from(fileInput.files);
  uploadBtn.disabled = filesToUpload.length === 0;
  renderFileList();
});

uploadZone.addEventListener('dragover', e => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
uploadZone.addEventListener('drop', e => {
  e.preventDefault();
  uploadZone.classList.remove('drag-over');
  filesToUpload = Array.from(e.dataTransfer.files)
    .filter(f => f.name.endsWith('.pdf') || f.name.endsWith('.txt'));
  uploadBtn.disabled = filesToUpload.length === 0;
  renderFileList();
});

function renderFileList() {
  uploadResults.innerHTML = filesToUpload.map(f => `
    <div class="upload-result-item">
      <span class="filename">${esc(f.name)}</span>
      <span class="status-ok">ready</span>
    </div>`).join('');
}

uploadBtn.addEventListener('click', async () => {
  if (!filesToUpload.length) return;
  uploadBtn.disabled    = true;
  uploadBtn.textContent = 'Uploading...';

  const sid      = ensureSessionId();
  const formData = new FormData();
  filesToUpload.forEach(f => formData.append('files', f));

  try {
    const res  = await fetch(
      `/documents/upload?session_id=${encodeURIComponent(sid)}`,
      { method: 'POST', body: formData }
    );
    const data = await res.json();

    // If the server minted or confirmed a session_id, store it
    if (data.session_id) {
      sessionId = data.session_id;
      localStorage.setItem('playground_session_id', sessionId);
    }

    uploadResults.innerHTML = data.results.map(r => `
      <div class="upload-result-item">
        <span class="filename">${esc(r.filename)}</span>
        ${r.status === 'indexed'
          ? `<span class="status-ok">${r.chunks} chunks</span>`
          : r.status === 'skipped'
          ? `<span class="status-warn">duplicate</span>`
          : `<span class="status-err">${esc(r.reason || r.status)}</span>`}
      </div>`).join('');

    filesToUpload   = [];
    fileInput.value = '';
    checkHealth();
    loadDocumentList();
  } catch (err) {
    uploadResults.innerHTML = `<div class="upload-result-item"><span class="status-err">Upload failed: ${esc(err.message)}</span></div>`;
  } finally {
    uploadBtn.textContent = 'Upload & Index';
    uploadBtn.disabled    = true;
  }
});

// ── Chat ──────────────────────────────────────────────────────────────────────
const conversation = [];

const thread    = document.getElementById('chat-thread');
const welcome   = document.getElementById('chat-welcome');
const chatInput = document.getElementById('chat-input');
const sendBtn   = document.getElementById('send-btn');

chatInput.addEventListener('input', () => {
  chatInput.style.height = 'auto';
  chatInput.style.height = Math.min(chatInput.scrollHeight, 140) + 'px';
});
chatInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
sendBtn.addEventListener('click', send);

function scrollBottom() { thread.scrollTo({ top: thread.scrollHeight, behavior: 'smooth' }); }
function hideWelcome()  { if (welcome) welcome.style.display = 'none'; }

function appendUser(text) {
  hideWelcome();
  const row = document.createElement('div');
  row.className = 'msg-row user';
  row.innerHTML = `
    <div class="msg-inner">
      <div class="msg-avatar">YOU</div>
      <div class="msg-bubble">${esc(text)}</div>
    </div>
    <div class="msg-time">${nowTs()}</div>`;
  thread.appendChild(row);
  scrollBottom();
}

function appendTyping() {
  const row = document.createElement('div');
  row.className = 'msg-row assistant';
  row.id = 'typing-indicator';
  row.innerHTML = `
    <div class="msg-inner">
      <div class="msg-avatar">AI</div>
      <div class="typing-bubble">
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
        <div class="typing-dot"></div>
      </div>
    </div>`;
  thread.appendChild(row);
  scrollBottom();
}

function removeTyping() { document.getElementById('typing-indicator')?.remove(); }

function buildSourcesHtml(context) {
  if (!context || !context.length) return '';
  const cards = context.map((doc, i) => {
    const source  = (doc.metadata && (doc.metadata.source || doc.metadata.filename))
                  || doc.filename || doc.source || `Document ${i + 1}`;
    const score   = doc.score != null ? parseFloat(doc.score).toFixed(3) : null;
    const text    = doc.text || doc.content || '';
    return `
      <div class="source-card" title="Click to expand">
        <div class="source-card-header">
          <span class="source-num">Source ${i + 1}</span>
          <span class="source-filename">${esc(source)}</span>
          ${score !== null ? `<span class="source-score">${score}</span>` : ''}
        </div>
        <div class="source-preview">${esc(text.slice(0, 200))}…</div>
        <div class="source-full">${esc(text)}</div>
      </div>`;
  }).join('');

  return `
    <div class="msg-sources">
      <button class="sources-toggle" aria-expanded="false">
        <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
          <polyline points="14 2 14 8 20 8"/>
        </svg>
        Sources (${context.length})
        <svg class="chevron" width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <polyline points="6 9 12 15 18 9"/>
        </svg>
      </button>
      <div class="sources-body">${cards}</div>
    </div>`;
}

function appendAssistant(data, elapsed) {
  const answer  = data.answer || data.response || '(no answer)';
  const context = data.context || data.results || data.sources || [];
  const words   = answer.trim().split(/\s+/).filter(Boolean).length;

  const row = document.createElement('div');
  row.className = 'msg-row assistant';
  row.innerHTML = `
    <div class="msg-inner">
      <div class="msg-avatar">AI</div>
      <div class="msg-bubble">${highlightCitations(answer)}</div>
    </div>
    <div class="msg-meta">
      <span>⏱ <strong>${elapsed}s</strong></span>
      <span>· docs: <strong>${data.context_count ?? context.length}</strong></span>
      <span>· words: <strong>${words}</strong></span>
    </div>
    ${buildSourcesHtml(context)}
    <div class="msg-time">${nowTs()}</div>`;

  const toggle = row.querySelector('.sources-toggle');
  const body   = row.querySelector('.sources-body');
  toggle?.addEventListener('click', () => {
    const open = body.classList.toggle('open');
    toggle.setAttribute('aria-expanded', String(open));
  });
  row.querySelectorAll('.source-card').forEach(card => {
    card.addEventListener('click', () => card.classList.toggle('expanded'));
  });

  thread.appendChild(row);
  scrollBottom();
  conversation.push({ role: 'assistant', content: answer, sources: context, ts: nowTs() });
}

function appendError(msg) {
  const row = document.createElement('div');
  row.className = 'msg-row assistant';
  row.innerHTML = `
    <div class="msg-inner">
      <div class="msg-avatar">AI</div>
      <div class="msg-bubble" style="border-left-color:var(--accent3);color:#ff9f9f;">${esc(msg)}</div>
    </div>
    <div class="msg-time">${nowTs()}</div>`;
  thread.appendChild(row);
  scrollBottom();
}

async function send() {
  const text = chatInput.value.trim();
  if (!text) return;

  chatInput.value        = '';
  chatInput.style.height = 'auto';
  sendBtn.disabled       = true;

  conversation.push({ role: 'user', content: text, ts: nowTs() });
  appendUser(text);
  appendTyping();

  const t0  = Date.now();
  const sid = ensureSessionId();

  try {
    const res = await fetch('/rag', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question:       text,
        n_context_docs: parseInt(nDocsSlider.value),
        temperature:    parseFloat(tempSlider.value),
        system_prompt:  systemPromptEl.value,
        session_id:     sid,
      }),
    });

    const elapsed = ((Date.now() - t0) / 1000).toFixed(2);

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error('Error ' + res.status + ': ' + (err.detail || 'Request failed'));
    }

    const data = await res.json();
    // Persist updated session_id returned by the backend
    if (data.session_id) {
      sessionId = data.session_id;
      localStorage.setItem('playground_session_id', sessionId);
    }

    removeTyping();
    appendAssistant(data, elapsed);

  } catch (err) {
    removeTyping();
    const isTout = err.message?.toLowerCase().includes('timeout') || err.name === 'AbortError';
    appendError(isTout
      ? "I'm taking too long to respond — please try again."
      : err.message || 'Network error: could not reach the API.');
    console.error('[RAG chat]', err);
  } finally {
    sendBtn.disabled = false;
    chatInput.focus();
  }
}

// ── Clear & Export ────────────────────────────────────────────────────────────
document.getElementById('clear-btn').addEventListener('click', () => {
  if (sessionId) {
    fetch(`/rag/session/${sessionId}`, { method: 'DELETE' }).catch(() => {});
    sessionId = null;
    localStorage.removeItem('playground_session_id');
  }
  conversation.length = 0;
  thread.querySelectorAll('.msg-row').forEach(r => r.remove());
  if (welcome) welcome.style.display = '';
});

document.getElementById('export-btn').addEventListener('click', () => {
  if (!conversation.length) { alert('Nothing to export yet.'); return; }
  const fmt = prompt('Export format: text or json', 'text');
  if (!fmt) return;
  let blob, name;
  if (fmt.trim() === 'json') {
    blob = new Blob([JSON.stringify(conversation, null, 2)], { type: 'application/json' });
    name = 'conversation.json';
  } else {
    const lines = conversation
      .map(m => `[${m.ts}] ${m.role.toUpperCase()}\n${m.content}`)
      .join('\n\n---\n\n');
    blob = new Blob([lines], { type: 'text/plain' });
    name = 'conversation.txt';
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
});