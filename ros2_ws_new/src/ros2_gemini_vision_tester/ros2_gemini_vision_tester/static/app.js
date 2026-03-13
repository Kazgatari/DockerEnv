const form = document.getElementById('uploadForm');
const imageInput = document.getElementById('imageInput');
const statusBox = document.getElementById('statusBox');
const resultImage = document.getElementById('resultImage');
const placeholder = document.getElementById('placeholder');
const objectList = document.getElementById('objectList');
const downloadBtn = document.getElementById('downloadBtn');
const processBtn = document.getElementById('processBtn');
const dropzone = document.getElementById('dropzone');

let lastResult = null;

function setStatus(cls, text) {
  statusBox.className = `status ${cls}`;
  statusBox.textContent = text;
}

function setMetric(id, value) {
  document.getElementById(id).textContent = value;
}

function renderObjectList(objects) {
  objectList.innerHTML = '';

  if (!objects || objects.length === 0) {
    objectList.innerHTML = '<div class="object-card">No objects detected.</div>';
    return;
  }

  for (const obj of objects) {
    const card = document.createElement('div');
    card.className = 'object-card';

    const attrs = (obj.attributes || [])
      .map((a) => `<div class="attr-line"><strong>${a.key}</strong>: ${a.value || ''}</div>`)
      .join('');

    const rels = (obj.relations || [])
      .map(
        (r) =>
          `<div class="rel-line">${r.type} -> #${r.target_object_id} (${r.target_label || 'unknown'})</div>`
      )
      .join('');

    card.innerHTML = `
      <div class="object-title">
        <strong>${obj.label || 'unknown'}</strong>
        <span class="badge">ID ${obj.object_id}</span>
      </div>
      <div>${attrs || '<div class="attr-line">No attributes</div>'}</div>
      <div style="margin-top:8px">${rels || '<div class="rel-line">No relations</div>'}</div>
    `;

    objectList.appendChild(card);
  }
}

function setResultImage(base64Data, mimeType) {
  resultImage.src = `data:${mimeType};base64,${base64Data}`;
  resultImage.style.display = 'block';
  placeholder.style.display = 'none';
}

async function processUpload(file) {
  const data = new FormData();
  data.append('image', file);

  processBtn.disabled = true;
  setStatus('processing', 'Processing image via ROS2 pipeline...');

  try {
    const response = await fetch('/api/process', {
      method: 'POST',
      body: data,
    });
    const payload = await response.json();

    if (!payload.ok) {
      throw new Error(payload.error || 'Unknown processing error');
    }

    const result = payload.result;
    lastResult = result;

    setResultImage(result.annotated_image_base64, result.annotated_image_mime);
    renderObjectList(result.objects || []);

    setMetric('mGemini', `${result.latency.gemini_api_latency_ms.toFixed(1)} ms`);
    setMetric('mSam3', `${result.latency.sam3_latency_ms.toFixed(1)} ms`);
    setMetric('mTotal', `${result.latency.total_latency_ms.toFixed(1)} ms`);
    setMetric('mObjects', `${(result.objects || []).length}`);
    setMetric('mRelations', `${result.relation_count || 0}`);

    const msg = result.processing_status === 'success'
      ? `Done. Job ${result.job_id.slice(0, 8)}.`
      : `Finished with status: ${result.processing_status}`;

    setStatus(result.processing_status === 'success' ? 'ok' : 'error', msg);
    downloadBtn.disabled = false;
  } catch (err) {
    setStatus('error', `Error: ${err.message}`);
  } finally {
    processBtn.disabled = false;
  }
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  if (!imageInput.files || imageInput.files.length === 0) {
    setStatus('error', 'Select an image before running the pipeline.');
    return;
  }
  processUpload(imageInput.files[0]);
});

downloadBtn.addEventListener('click', () => {
  if (!lastResult) {
    return;
  }

  const a = document.createElement('a');
  a.href = `data:${lastResult.annotated_image_mime};base64,${lastResult.annotated_image_base64}`;
  a.download = `gemini-vision-result-${lastResult.job_id.slice(0, 8)}.png`;
  a.click();
});

['dragenter', 'dragover'].forEach((ev) => {
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.add('drag');
  });
});

['dragleave', 'drop'].forEach((ev) => {
  dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove('drag');
  });
});

dropzone.addEventListener('drop', (event) => {
  const files = event.dataTransfer.files;
  if (!files || files.length === 0) {
    return;
  }

  imageInput.files = files;
  processUpload(files[0]);
});

setStatus('idle', 'Idle');
