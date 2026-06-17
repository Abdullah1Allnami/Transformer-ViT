// Global State
let currentMNISTTensor = null;
let currentMNISTLabel = null;
let currentInputSource = 'mnist'; // 'mnist' or 'upload'


// DOM Elements
const tabButtons = document.querySelectorAll('.tab-btn');
const tabContents = document.querySelectorAll('.tab-content');
const modelStatusBadge = document.getElementById('model-status-badge');

// Sidebar Inputs
const srcMnistRadio = document.getElementById('src-mnist');
const srcUploadRadio = document.getElementById('src-upload');
const mnistSelectorBlock = document.getElementById('mnist-selector-block');
const uploadSelectorBlock = document.getElementById('upload-selector-block');
const btnNextMnist = document.getElementById('btn-next-mnist');
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');

// Visual Parameters
const slideAlpha = document.getElementById('slide-alpha');
const valAlpha = document.getElementById('val-alpha');
const selectFusion = document.getElementById('select-fusion');
const slideDiscard = document.getElementById('slide-discard');
const valDiscard = document.getElementById('val-discard');

// Prediction Output
const predictedDigit = document.getElementById('predicted-digit');
const predictConfidence = document.getElementById('predict-confidence');
const digitMatchBox = document.getElementById('digit-match-box');
const digitMismatchBox = document.getElementById('digit-mismatch-box');
const probabilityChartBars = document.getElementById('probability-chart-bars');

// Image Targets
const imgInputOrig = document.getElementById('img-input-orig');
const imgPatches = document.getElementById('img-patches');
const imgRollout = document.getElementById('img-rollout');
const imgHeads = document.getElementById('img-heads');
const origLabelTxt = document.getElementById('orig-label-txt');

/* ==========================================================================
   Tab Navigation
   ========================================================================== */
tabButtons.forEach(btn => {
    btn.addEventListener('click', () => {
        // Toggle Active Button
        tabButtons.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        
        // Toggle Active Tab Content
        const targetTab = btn.getAttribute('data-tab');
        tabContents.forEach(content => {
            if (content.id === `tab-${targetTab}`) {
                content.classList.add('active');
            } else {
                content.classList.remove('active');
            }
        });
    });
});

/* ==========================================================================
   Model Status Loading
   ========================================================================== */
async function checkModelStatus() {
    try {
        const response = await fetch('/api/status');
        const data = await response.json();
        
        if (data.loaded) {
            modelStatusBadge.className = "badge badge-success";
            modelStatusBadge.innerHTML = `<i class="fa-solid fa-circle-check"></i> ViT Loaded (Acc: ${data.accuracy}%)`;
        } else {
            modelStatusBadge.className = "badge badge-warning";
            modelStatusBadge.innerHTML = `<i class="fa-solid fa-triangle-exclamation"></i> Using Random Weights`;
        }
    } catch (error) {
        console.error('Failed to fetch model status:', error);
        modelStatusBadge.className = "badge badge-error";
        modelStatusBadge.innerHTML = `<i class="fa-solid fa-circle-exclamation"></i> Connection Error`;
    }
}

/* ==========================================================================
   Input Source Selection
   ========================================================================== */
function handleInputSourceChange(src) {
    currentInputSource = src;
    if (src === 'mnist') {
        mnistSelectorBlock.classList.remove('hidden');
        uploadSelectorBlock.classList.add('hidden');
        if (currentMNISTTensor) {
            runInference();
        } else {
            loadRandomMNIST();
        }
    } else {
        mnistSelectorBlock.classList.add('hidden');
        uploadSelectorBlock.classList.remove('hidden');
        if (uploadedBase64Image) {
            runInference();
        } else {
            clearPredictions();
        }
    }
}

srcMnistRadio.addEventListener('change', () => handleInputSourceChange('mnist'));
srcUploadRadio.addEventListener('change', () => handleInputSourceChange('upload'));

/* ==========================================================================
   Load Random MNIST Digit
   ========================================================================== */
async function loadRandomMNIST() {
    btnNextMnist.disabled = true;
    btnNextMnist.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Loading...`;
    
    try {
        const response = await fetch('/api/random-digit');
        const data = await response.json();
        
        currentMNISTTensor = data.raw_tensor;
        currentMNISTLabel = data.label;
        
        imgInputOrig.src = data.image;
        origLabelTxt.innerText = `True Label: ${data.label}`;
        
        // Clear matching boxes
        digitMatchBox.classList.add('hidden');
        digitMismatchBox.classList.add('hidden');
        
        // Trigger prediction pipeline
        await runInference();
    } catch (error) {
        console.error('Error fetching MNIST digit:', error);
        alert('Failed to load random digit from MNIST dataset.');
    } finally {
        btnNextMnist.disabled = false;
        btnNextMnist.innerHTML = `<i class="fa-solid fa-shuffle"></i> Load Random Digit`;
    }
}

btnNextMnist.addEventListener('click', loadRandomMNIST);

/* ==========================================================================
   Upload File Logic
   ========================================================================== */
dropZone.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) handleImageFile(file);
});

// Drag & Drop event handlers
['dragenter', 'dragover'].forEach(eventName => {
    dropZone.addEventListener(eventName, (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    }, false);
});

['dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
    }, false);
});

dropZone.addEventListener('drop', (e) => {
    const file = e.dataTransfer.files[0];
    if (file) handleImageFile(file);
});

function handleImageFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please upload a valid image file.');
        return;
    }
    
    const reader = new FileReader();
    reader.readAsDataURL(file);
    reader.onload = () => {
        uploadedBase64Image = reader.result;
        imgInputOrig.src = uploadedBase64Image;
        origLabelTxt.innerText = "Custom Uploaded Image";
        currentMNISTLabel = null;
        
        digitMatchBox.classList.add('hidden');
        digitMismatchBox.classList.add('hidden');
        
        runInference();
    };
}

/* ==========================================================================
   Prediction Pipeline & Web Visualization Updates
   ========================================================================== */
async function runInference() {
    // Collect parameters
    const alpha = parseFloat(slideAlpha.value);
    const discard = parseFloat(slideDiscard.value);
    const fusion = selectFusion.value;
    
    let bodyData = {
        alpha: alpha,
        discard_ratio: discard,
        head_fusion: fusion
    };
    
    if (currentInputSource === 'mnist') {
        if (!currentMNISTTensor) return;
        bodyData.raw_tensor = currentMNISTTensor;
    } else {
        if (!uploadedBase64Image) return;
        bodyData.image = uploadedBase64Image;
    }
    
    // Set visual indicators to loading states
    imgPatches.style.opacity = 0.5;
    imgRollout.style.opacity = 0.5;
    imgHeads.style.opacity = 0.5;
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(bodyData)
        });
        
        const data = await response.json();
        if (data.error) throw new Error(data.error);
        
        // Update images
        imgPatches.src = data.patches_img;
        imgRollout.src = data.rollout_img;
        imgHeads.src = data.heads_img;
        
        imgPatches.style.opacity = 1.0;
        imgRollout.style.opacity = 1.0;
        imgHeads.style.opacity = 1.0;
        
        // Update predictions banner
        predictedDigit.innerText = data.prediction;
        const confidencePct = (data.probabilities[data.prediction] * 100).toFixed(1);
        predictConfidence.innerText = `${confidencePct}%`;
        
        // Update True/False label matches
        if (currentMNISTLabel !== null) {
            if (data.prediction === currentMNISTLabel) {
                digitMatchBox.classList.remove('hidden');
                digitMismatchBox.classList.add('hidden');
                predictedDigit.style.color = "var(--success)";
            } else {
                digitMatchBox.classList.add('hidden');
                digitMismatchBox.classList.remove('hidden');
                predictedDigit.style.color = "var(--error)";
            }
        } else {
            digitMatchBox.classList.add('hidden');
            digitMismatchBox.classList.add('hidden');
            predictedDigit.style.color = "var(--color-text-main)";
        }
        
        // Update probabilities bars
        renderProbabilityBars(data.probabilities, data.prediction);
        
    } catch (error) {
        console.error('Inference error:', error);
    }
}

function renderProbabilityBars(probabilities, prediction) {
    probabilityChartBars.innerHTML = '';
    
    probabilities.forEach((prob, digit) => {
        const row = document.createElement('div');
        row.className = 'prob-row';
        if (prob > 0.05) row.classList.add('active');
        if (digit === prediction) row.classList.add('winner');
        
        const label = document.createElement('div');
        label.className = 'prob-num';
        label.innerText = digit;
        
        const track = document.createElement('div');
        track.className = 'prob-bar-track';
        
        const fill = document.createElement('div');
        fill.className = 'prob-bar-fill';
        // Delay setting the width slightly to trigger the smooth CSS transition
        setTimeout(() => {
            fill.style.width = `${prob * 100}%`;
        }, 50);
        
        track.appendChild(fill);
        
        const pctLabel = document.createElement('div');
        pctLabel.className = 'prob-pct';
        pctLabel.innerText = `${(prob * 100).toFixed(1)}%`;
        
        row.appendChild(label);
        row.appendChild(track);
        row.appendChild(pctLabel);
        
        probabilityChartBars.appendChild(row);
    });
}

function clearPredictions() {
    predictedDigit.innerText = '-';
    predictConfidence.innerText = '0.0%';
    digitMatchBox.classList.add('hidden');
    digitMismatchBox.classList.add('hidden');
    probabilityChartBars.innerHTML = '';
    imgInputOrig.src = '/static/placeholder.png';
    imgPatches.src = '/static/placeholder.png';
    imgRollout.src = '/static/placeholder.png';
    imgHeads.src = '/static/placeholder.png';
    origLabelTxt.innerText = "Label: Unknown";
}

// Sliders and Selects listener triggers
slideAlpha.addEventListener('input', (e) => {
    valAlpha.innerText = e.target.value;
    runInference();
});

slideDiscard.addEventListener('input', (e) => {
    valDiscard.innerText = e.target.value;
    runInference();
});

selectFusion.addEventListener('change', runInference);

/* ==========================================================================
   Page Init
   ========================================================================== */
window.addEventListener('DOMContentLoaded', () => {
    checkModelStatus();
    loadRandomMNIST();
});
