document.addEventListener('DOMContentLoaded', () => {
    const dropArea = document.getElementById('drop-area');
    const fileInput = document.getElementById('file-input');
    const fileListDiv = document.getElementById('file-list');
    const form = document.getElementById('analyze-form');
    const submitBtn = document.getElementById('submit-btn');
    const btnText = submitBtn.querySelector('.btn-text');
    const spinner = submitBtn.querySelector('.spinner');

    const resultsSection = document.getElementById('results-section');
    const resultsContainer = document.getElementById('results-container');
    const conclusionContainer = document.getElementById('conclusion-container');

    let selectedFiles = [];

    // Drag and Drop implementation
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropArea.addEventListener(eventName, highlight, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, unhighlight, false);
    });

    function highlight(e) {
        dropArea.classList.add('dragover');
    }

    function unhighlight(e) {
        dropArea.classList.remove('dragover');
    }

    dropArea.addEventListener('drop', handleDrop, false);

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
    }

    fileInput.addEventListener('change', function () {
        handleFiles(this.files);
    });

    function handleFiles(files) {
        // filter accepted file types
        const validExt = ['pdf', 'txt', 'docx', 'doc'];
        const validFiles = Array.from(files).filter(file => {
            const ext = file.name.split('.').pop().toLowerCase();
            return validExt.includes(ext);
        });

        if (validFiles.length !== files.length) {
            alert('Some files were ignored. Only .pdf, .txt, .docx, and .doc are supported.');
        }

        // Add to selected array (prevent absolute duplicates by name)
        validFiles.forEach(file => {
            if (!selectedFiles.find(f => f.name === file.name)) {
                selectedFiles.push(file);
            }
        });

        renderFileList();
    }

    function renderFileList() {
        fileListDiv.innerHTML = '';
        selectedFiles.forEach((file, index) => {
            const div = document.createElement('div');
            div.className = 'file-item';
            div.innerHTML = `
                <span>📄 ${file.name}</span>
                <button type="button" class="file-item-remove" data-index="${index}">&times;</button>
            `;
            fileListDiv.appendChild(div);
        });

        // Add remove handlers
        document.querySelectorAll('.file-item-remove').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const idx = parseInt(e.target.getAttribute('data-index'));
                selectedFiles.splice(idx, 1);
                renderFileList();
            });
        });
    }

    // Form submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        if (selectedFiles.length === 0) {
            alert("Please upload at least one resume document.");
            return;
        }

        const query = document.getElementById('query').value;
        const formData = new FormData();
        formData.append('query', query);
        selectedFiles.forEach(file => {
            formData.append('files', file);
        });

        setLoading(true);

        try {
            const response = await fetch('/analyze', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (data.error) {
                alert(`Error: ${data.error}`);
            } else {
                renderResults(data);
            }
        } catch (err) {
            console.error(err);
            alert("Failed to connect to the server.");
        } finally {
            setLoading(false);
        }
    });

    function setLoading(isLoading) {
        submitBtn.disabled = isLoading;
        if (isLoading) {
            btnText.style.display = 'none';
            spinner.style.display = 'block';
            resultsSection.classList.add('hidden');
        } else {
            btnText.style.display = 'inline-block';
            spinner.style.display = 'none';
        }
    }

    function renderResults(data) {
        resultsSection.classList.remove('hidden');

        // Clean containers
        resultsContainer.innerHTML = '';
        conclusionContainer.innerHTML = '';
        conclusionContainer.classList.add('hidden');

        if (!data.sources || data.sources.length === 0) {
            resultsContainer.innerHTML = `<p style="text-align:center;color:var(--text-muted);width:100%;">No matches found based on the RAG query.</p>`;
            return;
        }

        data.sources.forEach((source, index) => {
            const card = document.createElement('div');
            card.className = 'candidate-card';

            const skillsHtml = (source.candidate_skills || []).map(skill => `<span class="skill-tag">${skill}</span>`).join('');

            let warningsHtml = '';
            if (source.missing_skills && source.missing_skills.length > 0) {
                warningsHtml += `<span class="badge-danger">Missing: ${source.missing_skills.join(', ')}</span>`;
            }
            if (source.lacking_experience && source.lacking_experience > 0) {
                warningsHtml += `<span class="badge-warning">Short ${source.lacking_experience} yrs exp</span>`;
            }
            if (!warningsHtml && source.missing_skills !== undefined) {
                warningsHtml = `<span class="badge-warning" style="color:#34d399; border-color: rgba(52,211,153,0.3); background: rgba(52,211,153,0.1);">Perfect Match 🌟</span>`;
            }
            let sourceName = source.source;
            if (sourceName.length > 30) sourceName = sourceName.substring(0, 30) + '...';

            card.innerHTML = `
                <div class="card-header">
                    <div class="card-title">Rank #${index + 1}: ${sourceName}</div>
                    <div class="card-score">Score: ${source.final_score}</div>
                </div>
                <div class="card-body">
                    <div class="card-row">
                         <div class="card-label">Experience:</div>
                         <div>${source.candidate_experience > 0 ? source.candidate_experience + ' years' : 'Not found / Entry Level'}</div>
                    </div>
                    ${skillsHtml ? `
                    <div class="card-row">
                         <div class="card-label">Skills:</div>
                         <div>${skillsHtml}</div>
                    </div>
                    ` : ''}
                    ${warningsHtml ? `
                    <div class="card-row" style="margin-top: 4px;">
                         <div class="card-label">Match:</div>
                         <div>${warningsHtml}</div>
                    </div>
                    ` : ''}
                </div>
            `;
            resultsContainer.appendChild(card);
        });

        if (data.answer) {
            conclusionContainer.innerHTML = `<p><strong>AI Assistant Analysis:</strong><br/>${data.answer.replace(/\n/g, '<br/>')}</p>`;
            conclusionContainer.classList.remove('hidden');
        }
    }
});
