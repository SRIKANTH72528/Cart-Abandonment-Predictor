// Global variables
let confusionMatrixChart = null;
let featureImportanceChart = null;
let features = [];

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    console.log('Page loaded, initializing app...');
    
    // First, fetch the features from the API
    fetch('/api/features')
        .then(response => {
            console.log('Features API response:', response.status);
            return response.json();
        })
        .then(data => {
            features = data.features;
            console.log('Features received:', features);
            buildForm();
            loadStats();
            setupFormListener();
        })
        .catch(error => {
            console.error('Error fetching features:', error);
            alert('Error loading features: ' + error.message);
        });
});

// Load and display statistics
function loadStats() {
    console.log('Loading stats...');
    fetch('/api/stats')
        .then(response => {
            console.log('Stats response:', response.status);
            if (!response.ok) throw new Error('Stats API error');
            return response.json();
        })
        .then(data => {
            console.log('Stats data:', data);
            document.getElementById('total-samples').textContent = data.total_samples;
            document.getElementById('abandoned-count').textContent = data.abandoned_count;
            document.getElementById('completed-count').textContent = data.completed_count;
            document.getElementById('accuracy').textContent = data.accuracy.toFixed(2) + '%';
            
            displayConfusionMatrix(data.confusion_matrix);
        })
        .catch(error => {
            console.error('Error loading stats:', error);
            document.getElementById('total-samples').textContent = 'Error';
        });
    
    // Load feature importance
    console.log('Loading feature importance...');
    fetch('/api/feature-importance')
        .then(response => {
            console.log('Features response:', response.status);
            if (!response.ok) throw new Error('Feature importance API error');
            return response.json();
        })
        .then(data => {
            console.log('Feature importance data:', data);
            displayFeatureImportance(data);
        })
        .catch(error => {
            console.error('Error loading features:', error);
        });
}

// Build form inputs dynamically
function buildForm() {
    const formInputs = document.getElementById('form-inputs');
    if (!formInputs) {
        console.error('form-inputs element not found');
        return;
    }
    
    console.log('Building form with features:', features);
    formInputs.innerHTML = '';
    
    const featureDescriptions = {
        'session_duration': { label: 'Session Duration (seconds)', min: 1, max: 90, step: 1 },
        'items_in_cart': { label: 'Items in Cart', min: 1, max: 10, step: 1 },
        'price_range': { label: 'Price Range ($)', min: 100, max: 2500, step: 100 },
        'customer_segment': { label: 'Customer Segment (1-3)', min: 1, max: 3, step: 1 },
        'discount_usage': { label: 'Discount Applied (0=No, 1=Yes)', min: 0, max: 1, step: 1 },
        'past_purchases': { label: 'Past Purchases', min: 0, max: 15, step: 1 }
    };
    
    if (features.length === 0) {
        console.warn('No features provided');
        formInputs.innerHTML = '<p class="alert alert-warning">No features available</p>';
        return;
    }
    
    features.forEach(feature => {
        const desc = featureDescriptions[feature] || { label: feature, min: 0, max: 100, step: 1 };
        
        const html = `
            <div class="form-group">
                <label for="${feature}" class="form-label">${desc.label}</label>
                <input 
                    type="number" 
                    class="form-control" 
                    id="${feature}" 
                    placeholder="Enter value"
                    min="${desc.min}"
                    max="${desc.max}"
                    step="${desc.step}"
                    value="${Math.round((desc.min + desc.max) / 2)}"
                    required
                >
            </div>
        `;
        formInputs.innerHTML += html;
    });
    console.log('Form built successfully');
}

// Setup form submission
function setupFormListener() {
    document.getElementById('prediction-form').addEventListener('submit', function(e) {
        e.preventDefault();
        
        const formData = {};
        features.forEach(feature => {
            formData[feature] = parseFloat(document.getElementById(feature).value);
        });
        
        fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(formData)
        })
        .then(response => response.json())
        .then(data => {
            displayPrediction(data);
        })
        .catch(error => {
            console.error('Error:', error);
            alert('Error making prediction');
        });
    });
}

// Display prediction result
function displayPrediction(data) {
    const resultDiv = document.getElementById('result');
    const resultTitle = document.getElementById('result-title');
    const resultText = document.getElementById('result-text');
    const progressBar = document.getElementById('progress-bar');
    const confidenceText = document.getElementById('confidence-text');
    const resultDetails = document.getElementById('result-details');
    
    const isAbandon = data.prediction === 1;
    const resultStatus = isAbandon ? 'WILL ABANDON' : 'WILL COMPLETE';
    const color = isAbandon ? 'danger' : 'success';
    const confidence = data.confidence;
    
    resultTitle.textContent = `Prediction: ${resultStatus}`;
    resultTitle.style.color = isAbandon ? '#dc3545' : '#28a745';
    
    resultText.innerHTML = `
        <strong>${resultStatus}</strong>
        <br>
        <small>This cart is likely to be ${isAbandon ? 'abandoned' : 'completed'}.</small>
    `;
    
    progressBar.style.width = confidence + '%';
    progressBar.style.backgroundColor = isAbandon ? '#dc3545' : '#28a745';
    confidenceText.textContent = confidence.toFixed(1) + '%';
    
    resultDetails.innerHTML = `
        Probability of abandoning: <strong>${data.prob_abandon.toFixed(2)}%</strong><br>
        Probability of completing: <strong>${data.prob_complete.toFixed(2)}%</strong><br>
        Confidence: <strong>${confidence.toFixed(2)}%</strong>
    `;
    
    resultDiv.style.display = 'block';
    resultDiv.classList.add('result-pulse');
    setTimeout(() => resultDiv.classList.remove('result-pulse'), 2000);
}

// Display confusion matrix
function displayConfusionMatrix(cm) {
    const ctx = document.getElementById('confusionMatrix').getContext('2d');
    
    if (confusionMatrixChart) {
        confusionMatrixChart.destroy();
    }
    
    confusionMatrixChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Not Abandoned', 'Abandoned'],
            datasets: [
                {
                    label: 'Predicted Not Abandoned',
                    data: [cm[0][0], cm[1][0]],
                    backgroundColor: '#28a745'
                },
                {
                    label: 'Predicted Abandoned',
                    data: [cm[0][1], cm[1][1]],
                    backgroundColor: '#dc3545'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: true,
                    position: 'top',
                },
                title: {
                    display: true,
                    text: 'Confusion Matrix'
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    stacked: false
                }
            }
        }
    });
}

// Display feature importance
function displayFeatureImportance(features) {
    const ctx = document.getElementById('featureImportance').getContext('2d');
    
    if (featureImportanceChart) {
        featureImportanceChart.destroy();
    }
    
    const labels = features.map(f => f.feature.replace(/_/g, ' ').toUpperCase());
    const coefficients = features.map(f => f.coefficient);
    const colors = coefficients.map(c => c > 0 ? '#007bff' : '#ff6b6b');
    
    featureImportanceChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Coefficient',
                data: coefficients,
                backgroundColor: colors,
                borderRadius: 5
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: true,
            plugins: {
                legend: {
                    display: false
                },
                title: {
                    display: true,
                    text: 'Feature Importance (Model Coefficients)'
                }
            },
            scales: {
                x: {
                    beginAtZero: true
                }
            }
        }
    });
}
