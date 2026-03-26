// Store searches in memory (clears on page refresh)
let questionHistory = [];
let currentResults = [];  // Track current results for export
let currentSessionId = null;  // Short-term memory session ID
let currentStreamController = null;  // AbortController for the active stream

// Q11: Default system prompt (matches rag.py DEFAULT_SYSTEM_PROMPT)
const DEFAULT_SYSTEM_PROMPT = `You are a knowledgeable and helpful assistant that answers questions using only the context documents provided to you.

Guidelines:
1. Base your answer strictly on the provided context. Do not use outside knowledge.
2. When referencing information, cite the source document by name (e.g., 'According to [source]...' or 'As stated in [source]...').
3. If the context contains partial information, share what is available and clearly note what is missing or unclear.
4. If the context does not contain enough information to answer the question, say so honestly and directly — do not guess or fabricate an answer.
5. Keep your tone professional, clear, and concise.
6. If multiple sources agree or disagree, note that in your response.
7. You also have access to the conversation history above. If the user asks about what was previously discussed, answer using that history directly.`;

// Q11: Load system prompt from localStorage on page load
function loadSystemPrompt() {
    const saved = localStorage.getItem('systemPrompt');
    const textarea = document.getElementById('systemPrompt');
    if (saved !== null) {
        textarea.value = saved;
    } else {
        textarea.value = DEFAULT_SYSTEM_PROMPT;
    }
}

// Q11: Save system prompt to localStorage
function saveSystemPrompt() {
    const prompt = document.getElementById('systemPrompt').value;
    localStorage.setItem('systemPrompt', prompt);
    alert('System prompt saved!');
}

// Q11: Reset system prompt to default
function resetSystemPrompt() {
    document.getElementById('systemPrompt').value = DEFAULT_SYSTEM_PROMPT;
    localStorage.setItem('systemPrompt', DEFAULT_SYSTEM_PROMPT);
}

// Q11: Get the current system prompt value
function getSystemPrompt() {
    return document.getElementById('systemPrompt').value.trim() || DEFAULT_SYSTEM_PROMPT;
}

// Initialize system prompt on page load
document.addEventListener('DOMContentLoaded', loadSystemPrompt);

function determineMethod(useHybrid, useReranking) {
    if (useHybrid && useReranking) return 'Hybrid + Reranking';
    if (useHybrid) return 'Hybrid';
    if (useReranking) return 'Semantic + Reranking';
    return 'Semantic Only';
}

function displayMetrics(method, count, duration) {
    document.getElementById('methodValue').textContent = method;
    document.getElementById('countValue').textContent = count;
    document.getElementById('timeValue').textContent = `${duration}s`;
}

/**
 * Escape HTML special characters to prevent XSS
 */
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text ?? '';
    return div.innerHTML;
}

/**
 * Highlight citations like [Document X] or [source]
 * Safe because we run it after escapeHtml.
 */
function highlightCitations(escapedText) {
    return escapedText.replace(/\[(.*?)\]/g, '<span class="citation">[$1]</span>');
}

async function performSearch() {
    const query = document.getElementById('queryInput').value;
    const useHybrid = document.getElementById('useHybrid').checked;
    const useReranking = document.getElementById('useReranking').checked;
    const nResults = parseInt(document.getElementById('numResults').value, 10) || 5;

    const startTime = performance.now();
    const resultsDiv = document.getElementById('results');
    const searchButton = document.getElementById('searchButton');

    if (!query.trim()) {
        resultsDiv.innerHTML = '<p class="error">Please enter a search query</p>';
        return;
    }

    resultsDiv.innerHTML = '<p class="loading">Searching...</p>';
    searchButton.disabled = true;

    try {
        const response = await fetch('/search', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                query,
                n_results: nResults,
                use_hybrid: useHybrid,
                use_reranking: useReranking
            })
        });

        const data = await response.json();

        if (!response.ok) {
            resultsDiv.innerHTML = `<p class="error">Error: ${escapeHtml(data.detail || 'Request failed')}</p>`;
            searchButton.disabled = false;
            return;
        }

        if (!data.results || data.results.length === 0) {
            resultsDiv.innerHTML = '<p class="no-results">No results found</p>';
            searchButton.disabled = false;
            return;
        }

        const elapsed = ((performance.now() - startTime) / 1000).toFixed(2);
        const method = determineMethod(useHybrid, useReranking);
        displayMetrics(method, data.results.length, elapsed);

        displayResults(data.results);

        // Store results and add to history
        currentResults = data.results;
        addToHistory(query, data.results);

        searchButton.disabled = false;

    } catch (error) {
        resultsDiv.innerHTML = `<p class="error">Failed to connect to server</p>`;
        searchButton.disabled = false;
    }
}

/**
 * RAG query using the streaming endpoint (/rag/stream).
 *
 * Tokens are appended incrementally to the results panel as they arrive.
 * A "Stop" button is shown during streaming; clicking it aborts the fetch.
 * The session_id cookie is read from the first line of the stream if the
 * backend prefixes it, otherwise it is carried over from the previous turn.
 *
 * @param {string} question - The user question to send.
 * @returns {Promise<string>} - The full accumulated answer text.
 */
async function performRAGQuery(question) {
    const systemPrompt = getSystemPrompt();
    const nResults = parseInt(document.getElementById('numResults').value, 10) || 3;

    const body = {
        question,
        n_context_docs: Math.min(nResults, 10),
        temperature: 0.7,
        system_prompt: systemPrompt,
    };

    if (currentSessionId) {
        body.session_id = currentSessionId;
    }

    // Show a streaming answer container and a Stop button
    const resultsDiv = document.getElementById('results');
    resultsDiv.innerHTML = `
        <div id="streamAnswer" class="stream-answer"></div>
        <button id="stopButton" onclick="stopGeneration()" class="stop-button">⏹ Stop</button>
    `;
    const answerEl = document.getElementById('streamAnswer');

    // Create an AbortController so we can cancel mid-stream
    currentStreamController = new AbortController();

    let fullAnswer = '';

    try {
        const response = await fetch('/rag/stream', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(body),
            signal: currentStreamController.signal,
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({}));
            answerEl.textContent = `Error: ${err.detail || response.statusText}`;
            return '';
        }

        // The backend returns a session_id header when streaming
        const returnedSessionId = response.headers.get('X-Session-Id');
        if (returnedSessionId) {
            currentSessionId = returnedSessionId;
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;

            const chunk = decoder.decode(value, { stream: true });
            fullAnswer += chunk;

            // Render incrementally — escape first, then highlight citations
            answerEl.innerHTML = highlightCitations(escapeHtml(fullAnswer));
        }

    } catch (err) {
        if (err.name === 'AbortError') {
            answerEl.innerHTML += '<em> [generation stopped]</em>';
        } else {
            answerEl.textContent = `Stream error: ${err.message}`;
        }
    } finally {
        // Hide the Stop button once streaming is done
        const stopBtn = document.getElementById('stopButton');
        if (stopBtn) stopBtn.style.display = 'none';
        currentStreamController = null;
    }

    return fullAnswer;
}

/**
 * Abort the currently running stream, if any.
 */
function stopGeneration() {
    if (currentStreamController) {
        currentStreamController.abort();
    }
}

/**
 * Clear conversation memory and start a fresh session.
 * Calls the backend DELETE endpoint, then resets the local session ID.
 */
async function clearConversationMemory() {
    if (currentSessionId) {
        try {
            await fetch(`/rag/session/${currentSessionId}`, { method: 'DELETE' });
        } catch (_) {
            // Best-effort — even if it fails, reset locally
        }
        currentSessionId = null;
    }
}

// Get health status from the server and show it in the health-status div
async function displayHealth() {
    try {
        const result = document.getElementById('health-status');
        result.innerHTML = `<p>Checking...</p>`;
        const response = await fetch('/health');
        const data = await response.json();
        result.innerHTML = `
            <p>${escapeHtml(data.status)} - ${escapeHtml(String(data.documents_indexed))} chunks indexed</p>
            <p>${escapeHtml(data.message)}</p>
        `;
    } catch (error) {
        document.getElementById('health-status').textContent = 'Error fetching health status';
    }
}

// Allow the Enter key to trigger search
document.getElementById('queryInput').addEventListener('keydown', function (event) {
    if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        performSearch();
    }
});

function reloadSearch(query) {
    document.getElementById('queryInput').value = query;
    performSearch();
}

/**
 * Display search results as expandable cards with metadata (Q13)
 */
function displayResults(results) {
    const resultsDiv = document.getElementById('results');

    if (!results || results.length === 0) {
        resultsDiv.innerHTML = '<div class="empty-state">No results found</div>';
        return;
    }

    let html = '';
    results.forEach((result, idx) => {
        const similarity = ((1 - result.distance / 2) * 100).toFixed(1);
        const source = result.metadata?.source || result.id;
        const page = result.metadata?.page;
        const chunkIndex = result.metadata?.chunk_index;

        const textEscaped = escapeHtml(result.text || '');
        const textWithCites = highlightCitations(textEscaped);

        html += `
            <details class="result-card">
                <summary class="result-header">
                    <span class="result-rank">#${idx + 1}</span>
                    <span class="result-score">${similarity}% match</span>
                    <span class="metadata-item">Source: ${escapeHtml(source)}</span>
                    ${page !== undefined ? `<span class="metadata-item">Page ${escapeHtml(String(page))}</span>` : ''}
                    ${chunkIndex !== undefined ? `<span class="metadata-item">Chunk ${escapeHtml(String(chunkIndex))}</span>` : ''}
                </summary>
                <div class="result-text">${textWithCites}</div>
            </details>
        `;
    });

    resultsDiv.innerHTML = html;
}

/**
 * Add a search to the history
 */
function addToHistory(question, results) {
    questionHistory.push({
        question: question,
        results: results,
        count: results.length,
        timestamp: new Date()
    });
    renderHistory();
}

/**
 * Render the history list in the left panel
 */
function renderHistory() {
    const historyList = document.getElementById('historyList');

    if (questionHistory.length === 0) {
        historyList.innerHTML = '<div class="empty-state">No searches yet</div>';
        return;
    }

    const html = questionHistory.map((entry, index) => {
        const displayQuestion = entry.question.length > 100
            ? entry.question.substring(0, 100) + '...'
            : entry.question;

        return `
            <div class="history-item" onclick="loadHistoryItem(${index})">
                <div class="history-question">${escapeHtml(displayQuestion)}</div>
                <div class="history-meta">
                    <span>${entry.count} results</span>
                    <span>${entry.timestamp.toLocaleTimeString()}</span>
                </div>
            </div>
        `;
    }).reverse().join('');

    historyList.innerHTML = html;
}

/**
 * Load a previous search from history
 */
function loadHistoryItem(index) {
    const entry = questionHistory[index];
    document.getElementById('queryInput').value = entry.question;
    currentResults = entry.results;
    displayResults(entry.results);
}

/**
 * Clear all search history and conversation memory
 */
function clearHistory() {
    if (confirm('Clear all search history and conversation memory?')) {
        questionHistory = [];
        currentResults = [];
        clearConversationMemory();
        renderHistory();
        document.getElementById('results').innerHTML =
            '<div class="empty-state">Enter a query to search</div>';
    }
}

/**
 * Export current results as JSON file
 */
function exportResults() {
    if (currentResults.length === 0) {
        alert('No results to export. Perform a search first.');
        return;
    }

    const dataStr = JSON.stringify(currentResults, null, 2);
    const blob = new Blob([dataStr], { type: 'application/json' });
    const url = URL.createObjectURL(blob);

    const a = document.createElement('a');
    a.href = url;
    a.download = `search-results-${new Date().toISOString().slice(0, 10)}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);

    URL.revokeObjectURL(url);
}

// ===== PROMPT PREVIEW =====

function formatContextDocs(results) {
    if (!results || results.length === 0) return "(no context retrieved)";
    return results.map((r, i) => {
        const source = r.metadata?.source || r.id || `Doc ${i+1}`;
        return `--- [${i+1}] ${source} ---\n${r.text}`;
    }).join("\n\n");
}

function addPromptSection(container, title, text) {
    const section = document.createElement("div");
    section.style.marginBottom = "12px";

    const h = document.createElement("h4");
    h.textContent = title;
    h.style.margin = "0 0 6px 0";

    const pre = document.createElement("pre");
    pre.textContent = text;
    pre.style.whiteSpace = "pre-wrap";
    pre.style.background = "#f6f8fa";
    pre.style.padding = "10px";
    pre.style.borderRadius = "8px";
    pre.style.border = "1px solid #ddd";

    section.appendChild(h);
    section.appendChild(pre);
    container.appendChild(section);
}

function showPromptPreview() {
    const modal = document.getElementById("promptPreviewModal");
    const body = document.getElementById("promptPreviewBody");

    const systemPrompt = getSystemPrompt();
    const question = document.getElementById("queryInput").value.trim();
    const context = formatContextDocs(currentResults);

    body.innerHTML = "";

    addPromptSection(body, "System Prompt", systemPrompt);
    addPromptSection(body, "Context Documents", context);
    addPromptSection(body, "User Question", question);

    const finalPrompt =
        "SYSTEM:\n" + systemPrompt +
        "\n\nCONTEXT DOCUMENTS:\n" + context +
        "\n\nUSER QUESTION:\n" + question;

    addPromptSection(body, "Final Prompt (sent to LLM)", finalPrompt);

    modal.showModal();
}

function closePromptPreview() {
    document.getElementById("promptPreviewModal").close();
}

// ===== DOCUMENT MANAGER =====

/**
 * Load and render the document list.
 * Files uploaded by this session show a Delete button.
 * Pre-loaded files show a lock icon — no delete.
 */
async function loadDocumentList() {
    const listEl = document.getElementById('documentList');
    listEl.innerHTML = '<div class="empty-state">Loading...</div>';

    try {
        const url = currentSessionId
            ? `/documents?session_id=${encodeURIComponent(currentSessionId)}`
            : '/documents';

        const response = await fetch(url);
        const data = await response.json();

        if (!data.documents || data.documents.length === 0) {
            listEl.innerHTML = '<div class="empty-state">No documents indexed</div>';
            return;
        }

        listEl.innerHTML = data.documents.map(doc => {
            const name = escapeHtml(doc.filename);
            const size = escapeHtml(String(doc.size_kb));
            const type = escapeHtml(doc.type);

            if (doc.owned) {
                // User uploaded this file — show delete button
                return `
                    <div class="doc-item doc-item--owned" id="doc-${name}">
                        <span class="doc-icon">${type === 'pdf' ? '📄' : '📝'}</span>
                        <span class="doc-name" title="${name}">${name}</span>
                        <span class="doc-size">${size} KB</span>
                        <button class="doc-delete-btn" onclick="deleteDocument('${name}')" title="Delete">🗑</button>
                    </div>`;
            } else {
                // Pre-loaded file — read-only
                return `
                    <div class="doc-item doc-item--preloaded" id="doc-${name}">
                        <span class="doc-icon">${type === 'pdf' ? '📄' : '📝'}</span>
                        <span class="doc-name" title="${name}">${name}</span>
                        <span class="doc-size">${size} KB</span>
                        <span class="doc-lock" title="Pre-loaded — cannot delete">🔒</span>
                    </div>`;
            }
        }).join('');

    } catch (err) {
        listEl.innerHTML = '<div class="empty-state error">Failed to load documents</div>';
    }
}

/**
 * Upload files to the server, associating them with the current session.
 * Refreshes the document list on completion.
 */
async function uploadFiles(files) {
    if (!files || files.length === 0) return;

    const statusEl = document.getElementById('uploadStatus');
    statusEl.textContent = `Uploading ${files.length} file(s)...`;

    // Ensure we have a session_id before uploading so ownership is recorded
    if (!currentSessionId) {
        currentSessionId = crypto.randomUUID();
    }

    const formData = new FormData();
    for (const file of files) {
        formData.append('files', file);
    }

    try {
        const response = await fetch(
            `/documents/upload?session_id=${encodeURIComponent(currentSessionId)}`,
            { method: 'POST', body: formData }
        );
        const data = await response.json();

        if (!response.ok) {
            statusEl.textContent = `Upload failed: ${data.detail || 'Unknown error'}`;
            return;
        }

        // Update session_id in case the server minted one
        if (data.session_id) currentSessionId = data.session_id;

        const indexed = data.results.filter(r => r.status === 'indexed').length;
        const skipped = data.results.filter(r => r.status === 'skipped').length;
        const failed  = data.results.filter(r => r.status === 'failed' || r.status === 'rejected').length;

        statusEl.textContent =
            `✓ ${indexed} indexed` +
            (skipped ? `, ${skipped} skipped` : '') +
            (failed  ? `, ${failed} failed`  : '');

        // Reset file input so the same file can be re-selected later
        document.getElementById('fileUploadInput').value = '';

        await loadDocumentList();

    } catch (err) {
        statusEl.textContent = `Upload error: ${err.message}`;
    }
}

/**
 * Delete a document the current session uploaded.
 * The backend enforces ownership — this is just the UI call.
 */
async function deleteDocument(filename) {
    if (!confirm(`Delete "${filename}"? This cannot be undone.`)) return;

    try {
        const url = `/documents/${encodeURIComponent(filename)}` +
            (currentSessionId ? `?session_id=${encodeURIComponent(currentSessionId)}` : '');

        const response = await fetch(url, { method: 'DELETE' });
        const data = await response.json();

        if (!response.ok) {
            alert(`Could not delete: ${data.detail || 'Unknown error'}`);
            return;
        }

        // Remove the item from the UI immediately
        const el = document.getElementById(`doc-${escapeHtml(filename)}`);
        if (el) el.remove();

        document.getElementById('uploadStatus').textContent = `✓ "${filename}" deleted`;

    } catch (err) {
        alert(`Delete error: ${err.message}`);
    }
}

// Auto-load document list on page load
document.addEventListener('DOMContentLoaded', loadDocumentList);