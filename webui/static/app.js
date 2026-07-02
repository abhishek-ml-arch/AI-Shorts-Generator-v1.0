// AI Shorts Generator — Web UI Frontend

let currentJobId = null;
let pollInterval = null;
let startTime = 0;

const form = document.getElementById('generate-form');
const progressSection = document.getElementById('progress-section');
const errorSection = document.getElementById('error-section');
const resultsSection = document.getElementById('results-section');
const btnGenerate = document.getElementById('btn-generate');
const progressBar = document.getElementById('progress-bar');
const progressStep = document.getElementById('progress-step');
const progressTime = document.getElementById('progress-time');
const logOutput = document.getElementById('log-output');
const errorMessage = document.getElementById('error-message');
const resultsGrid = document.getElementById('results-grid');

form.addEventListener('submit', async (e) => {
    e.preventDefault();

    const formData = new FormData(form);
    const fileInput = document.getElementById('video-file');
    const urlInput = document.getElementById('youtube-url');

    if (!fileInput.files.length && !urlInput.value.trim()) {
        alert('Please upload a video file or paste a YouTube URL.');
        return;
    }

    // Show progress
    form.style.display = 'none';
    progressSection.style.display = 'block';
    errorSection.style.display = 'none';
    resultsSection.style.display = 'none';
    btnGenerate.disabled = true;
    logOutput.textContent = '';
    startTime = Date.now();

    try {
        const resp = await fetch('/api/generate', {
            method: 'POST',
            body: formData,
        });
        const data = await resp.json();

        if (data.error) {
            showError(data.error);
            return;
        }

        currentJobId = data.job_id;
        startPolling();

    } catch (err) {
        showError('Failed to start generation: ' + err.message);
    }
});

function startPolling() {
    let logIndex = 0;
    pollInterval = setInterval(async () => {
        try {
            const resp = await fetch(`/api/jobs/${currentJobId}`);
            const job = await resp.json();

            // Update progress
            progressBar.style.width = (job.progress * 100) + '%';
            progressStep.textContent = job.step || 'Processing...';

            // Update time
            const elapsed = Math.round((Date.now() - startTime) / 1000);
            progressTime.textContent = formatTime(elapsed);

            // Update logs
            if (job.logs.length > logIndex) {
                const newLogs = job.logs.slice(logIndex);
                logOutput.textContent += newLogs.join('\n') + '\n';
                logIndex = job.logs.length;
                // Auto-scroll
                const container = document.getElementById('log-container');
                container.scrollTop = container.scrollHeight;
            }

            // Check completion
            if (job.status === 'completed') {
                stopPolling();
                showResults(job);
            } else if (job.status === 'failed') {
                stopPolling();
                showError(job.error || 'Generation failed. Check logs for details.');
            }
        } catch (err) {
            // Network error — keep polling
        }
    }, 1000);
}

function stopPolling() {
    if (pollInterval) {
        clearInterval(pollInterval);
        pollInterval = null;
    }
}

function showError(msg) {
    progressSection.style.display = 'none';
    errorSection.style.display = 'block';
    errorMessage.textContent = msg;
}

function showResults(job) {
    progressSection.style.display = 'none';
    resultsSection.style.display = 'block';
    resultsGrid.innerHTML = '';

    const clips = job.results || [];
    if (clips.length === 0) {
        resultsGrid.innerHTML = '<p style="color:var(--text-dim)">No clips were generated.</p>';
        return;
    }

    clips.forEach((clip, i) => {
        const duration = ((clip.end_time || 0) - (clip.start_time || 0)).toFixed(1);
        const filename = clip.clip_url ? clip.clip_url.split('/').pop() : '';
        const videoUrl = clip.clip_url ? `/api/serve/${currentJobId}/${filename}` : '';

        const card = document.createElement('div');
        card.className = 'clip-card';
        card.innerHTML = `
            <div class="clip-header">
                <span class="clip-title">#${i + 1} — ${escHtml(clip.title || 'Untitled')}</span>
                <span class="clip-score">${clip.score || '?'}</span>
            </div>
            <div class="clip-meta">
                ${duration}s &middot; ${clip.start_time?.toFixed(1)}s → ${clip.end_time?.toFixed(1)}s
            </div>
            ${clip.hook_sentence ? `<div class="clip-hook">"${escHtml(clip.hook_sentence)}"</div>` : ''}
            ${videoUrl ? `<video class="clip-video" controls preload="metadata" src="${videoUrl}"></video>` : ''}
            <div class="clip-actions">
                ${videoUrl ? `<a href="${videoUrl}" download="${filename}">Download</a>` : ''}
                ${clip.clip_url ? `<button onclick="openFolder()">Open Folder</button>` : ''}
                ${clip.error ? `<span style="color:var(--error);font-size:12px">Error: ${escHtml(clip.error)}</span>` : ''}
            </div>
        `;
        resultsGrid.appendChild(card);
    });
}

function resetUI() {
    form.style.display = 'block';
    progressSection.style.display = 'none';
    errorSection.style.display = 'none';
    resultsSection.style.display = 'none';
    btnGenerate.disabled = false;
    currentJobId = null;
}

async function openFolder() {
    const outputDir = document.getElementById('output-dir').value || 'output';
    await fetch('/api/open-folder', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: outputDir }),
    });
}

function formatTime(seconds) {
    const m = Math.floor(seconds / 60);
    const s = seconds % 60;
    return m > 0 ? `${m}m ${s}s` : `${s}s`;
}

function escHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}
