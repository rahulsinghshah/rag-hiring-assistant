document.addEventListener('DOMContentLoaded', () => {
    // Elements - Intake
    const tabUpload = document.getElementById('tab-upload');
    const tabLibrary = document.getElementById('tab-library');
    const libraryCountPill = document.getElementById('library-count-pill');
    const uploadPanel = document.getElementById('upload-panel');
    const libraryPanel = document.getElementById('library-panel');

    const form = document.getElementById('analyze-form');
    const queryInput = document.getElementById('query');
    const minExpInput = document.getElementById('min-exp');
    const requiredSkillsInput = document.getElementById('required-skills');
    const skillModeSelect = document.getElementById('skill-mode');
    const topKSelect = document.getElementById('top-k');

    const dropArea = document.getElementById('drop-area');
    const fileInput = document.getElementById('file-input');
    const queueCountBadge = document.getElementById('queue-count-badge');
    const clearFilesBtn = document.getElementById('clear-files-btn');
    const manifestWrapper = document.getElementById('manifest-wrapper');
    const manifestSearch = document.getElementById('manifest-search');
    const manifestTotalSize = document.getElementById('manifest-total-size');
    const fileListDiv = document.getElementById('file-list');

    const formError = document.getElementById('form-error');
    const submitBtn = document.getElementById('submit-btn');
    const btnText = submitBtn.querySelector('.btn-text');
    const spinner = submitBtn.querySelector('.spinner');

    // Elements - Results & Workbench
    const resultsSection = document.getElementById('results-section');
    const kpiScreened = document.getElementById('kpi-screened');
    const kpiMatched = document.getElementById('kpi-matched');
    const kpiTopScore = document.getElementById('kpi-top-score');
    const kpiAvgExp = document.getElementById('kpi-avg-exp');
    const parseWarning = document.getElementById('parse-warning');
    const conclusionContainer = document.getElementById('conclusion-container');

    const liveSearch = document.getElementById('live-search');
    const liveMinExp = document.getElementById('live-min-exp');
    const liveMinScore = document.getElementById('live-min-score');
    const liveFormat = document.getElementById('live-format');
    const liveSort = document.getElementById('live-sort');
    const liveLimit = document.getElementById('live-limit');
    const filterExactSkills = document.getElementById('filter-exact-skills');
    const filterMeetsExp = document.getElementById('filter-meets-exp');
    const skillFilterBar = document.getElementById('skill-filter-bar');
    const skillChipsContainer = document.getElementById('skill-chips-container');
    const resetFiltersBtn = document.getElementById('reset-filters-btn');
    const exportCsvBtn = document.getElementById('export-csv-btn');
    const resultsContainer = document.getElementById('results-container');

    // State
    let sourceMode = 'upload'; // 'upload' | 'library'
    let selectedFiles = [];
    let allScreenedCandidates = [];
    let lastFilteredCandidates = [];
    let activeSkillFilters = new Set();

    const VALID_EXT = new Set(['pdf', 'txt', 'docx', 'doc']);

    function escapeHtml(str) {
        return String(str ?? '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function formatBytes(bytes) {
        if (bytes < 1024) return `${bytes} B`;
        if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
        return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    }

    function showError(msg) {
        formError.textContent = msg;
        formError.classList.remove('hidden');
    }

    function clearError() {
        formError.textContent = '';
        formError.classList.add('hidden');
    }

    // Fetch health/archive count on load
    fetch('/health')
        .then((r) => r.json())
        .then((data) => {
            libraryCountPill.textContent = data.indexed_candidates ?? 0;
        })
        .catch(() => {
            libraryCountPill.textContent = '0';
        });

    // Source Mode Tabs
    function setSourceMode(mode) {
        sourceMode = mode;
        clearError();
        if (mode === 'upload') {
            tabUpload.classList.add('active');
            tabUpload.setAttribute('aria-selected', 'true');
            tabLibrary.classList.remove('active');
            tabLibrary.setAttribute('aria-selected', 'false');
            uploadPanel.classList.remove('hidden');
            libraryPanel.classList.add('hidden');
        } else {
            tabLibrary.classList.add('active');
            tabLibrary.setAttribute('aria-selected', 'true');
            tabUpload.classList.remove('active');
            tabUpload.setAttribute('aria-selected', 'false');
            libraryPanel.classList.remove('hidden');
            uploadPanel.classList.add('hidden');
        }
    }

    tabUpload.addEventListener('click', () => setSourceMode('upload'));
    tabLibrary.addEventListener('click', () => setSourceMode('library'));

    // Prompt Presets
    document.querySelectorAll('.preset-chip').forEach((chip) => {
        chip.addEventListener('click', () => {
            queryInput.value = chip.dataset.prompt || '';
            if (chip.dataset.exp !== undefined) minExpInput.value = chip.dataset.exp;
            if (chip.dataset.skills !== undefined) requiredSkillsInput.value = chip.dataset.skills;
            clearError();
        });
    });

    // Drag & Drop
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach((ev) => {
        dropArea.addEventListener(ev, (e) => {
            e.preventDefault();
            e.stopPropagation();
        });
    });

    ['dragenter', 'dragover'].forEach((ev) => {
        dropArea.addEventListener(ev, () => dropArea.classList.add('dragover'));
    });

    ['dragleave', 'drop'].forEach((ev) => {
        dropArea.addEventListener(ev, () => dropArea.classList.remove('dragover'));
    });

    dropArea.addEventListener('drop', (e) => {
        handleFiles(e.dataTransfer.files);
    });

    fileInput.addEventListener('change', function () {
        handleFiles(this.files);
        this.value = '';
    });

    function handleFiles(fileList) {
        clearError();
        const incoming = Array.from(fileList || []);
        let ignoredCount = 0;
        let capReached = false;

        incoming.forEach((file) => {
            const ext = file.name.split('.').pop().toLowerCase();
            if (!VALID_EXT.has(ext)) {
                ignoredCount += 1;
                return;
            }
            const alreadyQueued = selectedFiles.some(
                (f) => f.name === file.name && f.size === file.size && f.lastModified === file.lastModified
            );
            if (!alreadyQueued) {
                if (selectedFiles.length >= 100) {
                    capReached = true;
                    return;
                }
                selectedFiles.push(file);
            }
        });

        if (ignoredCount > 0) {
            showError(`${ignoredCount} unsupported file(s) were skipped. Accepted formats: .pdf, .doc, .docx, .txt.`);
        } else if (capReached) {
            showError('Maximum batch size is 100 resumes per screening run.');
        }

        renderFileManifest();
    }

    clearFilesBtn.addEventListener('click', () => {
        selectedFiles = [];
        manifestSearch.value = '';
        renderFileManifest();
    });

    manifestSearch.addEventListener('input', renderFileManifest);

    function renderFileManifest() {
        const count = selectedFiles.length;
        queueCountBadge.textContent = `${count} file${count === 1 ? '' : 's'} queued`;
        queueCountBadge.classList.toggle('ready', count >= 2);

        if (count === 0) {
            manifestWrapper.classList.add('hidden');
            clearFilesBtn.classList.add('hidden');
            fileListDiv.innerHTML = '';
            return;
        }

        manifestWrapper.classList.remove('hidden');
        clearFilesBtn.classList.remove('hidden');

        const totalBytes = selectedFiles.reduce((sum, f) => sum + f.size, 0);
        manifestTotalSize.textContent = `${count} files (${formatBytes(totalBytes)})`;

        const term = manifestSearch.value.trim().toLowerCase();
        fileListDiv.innerHTML = '';

        selectedFiles.forEach((file, idx) => {
            if (term && !file.name.toLowerCase().includes(term)) return;
            const ext = file.name.split('.').pop().toLowerCase();

            const item = document.createElement('div');
            item.className = 'file-pill';
            item.innerHTML = `
                <span class="file-pill-name" title="${escapeHtml(file.name)}">${escapeHtml(file.name)}</span>
                <span class="file-ext-tag">${escapeHtml(ext)}</span>
                <button type="button" class="file-item-remove" data-index="${idx}" title="Remove">&times;</button>
            `;
            fileListDiv.appendChild(item);
        });

        fileListDiv.querySelectorAll('.file-item-remove').forEach((btn) => {
            btn.addEventListener('click', () => {
                const idx = parseInt(btn.dataset.index, 10);
                selectedFiles.splice(idx, 1);
                renderFileManifest();
            });
        });
    }

    // Form Submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        clearError();

        const query = queryInput.value.trim();
        if (!query) {
            showError('Please enter a position mandate or search prompt.');
            return;
        }

        if (sourceMode === 'upload') {
            if (selectedFiles.length < 2) {
                showError('Please upload at least 2 candidate resumes (2–100 supported), or switch to "Built-In Archive" mode.');
                return;
            }
            if (selectedFiles.length > 100) {
                showError('Please keep the batch to 100 resumes or fewer.');
                return;
            }
        }

        setLoading(true);
        try {
            let response;
            const minExpVal = minExpInput.value.trim();
            const skillsVal = requiredSkillsInput.value.trim();
            const skillModeVal = skillModeSelect.value;

            if (sourceMode === 'upload') {
                const formData = new FormData();
                formData.append('query', query);
                // Fetch up to 200 candidates from the uploaded pool so live filters can slice Top 5/10/25/All cleanly
                formData.append('top_k', '200');
                if (minExpVal !== '') formData.append('min_experience', minExpVal);
                if (skillsVal !== '') formData.append('skills', skillsVal);
                formData.append('skill_mode', skillModeVal);

                selectedFiles.forEach((file) => formData.append('files', file));

                response = await fetch('/analyze', { method: 'POST', body: formData });
            } else {
                const params = new URLSearchParams({
                    q: query,
                    top_k: '200',
                    skill_mode: skillModeVal,
                });
                if (minExpVal !== '') params.set('min_experience', minExpVal);
                if (skillsVal !== '') params.set('skills', skillsVal);

                response = await fetch(`/query?${params.toString()}`);
            }

            const data = await response.json();
            if (!response.ok || data.error) {
                showError(data.error || 'Failed to screen candidate resumes.');
                return;
            }

            handleAnalysisResponse(data);
        } catch (err) {
            console.error(err);
            showError('Unable to reach the screening server. Please try again.');
        } finally {
            setLoading(false);
        }
    });

    function setLoading(isLoading) {
        submitBtn.disabled = isLoading;
        btnText.textContent = isLoading ? 'Screening Resumes...' : 'Evaluate & Rank Candidates';
        spinner.classList.toggle('hidden', !isLoading);
    }

    function handleAnalysisResponse(data) {
        allScreenedCandidates = Array.isArray(data.sources) ? data.sources : [];
        activeSkillFilters.clear();

        // Sync live limit with intake Top-N choice (1-100)
        const requestedTopN = Math.max(1, Math.min(100, parseInt(topKSelect.value, 10) || 10));
        liveLimit.value = String(requestedTopN);
        liveSearch.value = '';
        liveMinExp.value = '';
        liveMinScore.value = '0';
        liveFormat.value = 'all';
        liveSort.value = 'final_score';
        filterExactSkills.checked = false;
        filterMeetsExp.checked = false;

        // Parse warnings
        const failed = data.failed_files || [];
        if (failed.length > 0) {
            const names = failed.slice(0, 5).map((f) => escapeHtml(f.file)).join(', ');
            const extra = failed.length > 5 ? ` and ${failed.length - 5} more` : '';
            parseWarning.innerHTML = `<strong>Note:</strong> ${failed.length} file(s) could not be parsed (${names}${extra}).`;
            parseWarning.classList.remove('hidden');
        } else {
            parseWarning.classList.add('hidden');
        }

        // Executive Brief
        if (data.answer) {
            conclusionContainer.innerHTML = `<strong>Executive Screening Brief</strong>${escapeHtml(data.answer).replace(/\n/g, '<br>')}`;
            conclusionContainer.classList.remove('hidden');
        } else {
            conclusionContainer.classList.add('hidden');
        }

        kpiScreened.textContent = data.total_candidates ?? allScreenedCandidates.length;

        // Build dynamic skill filter chips from all detected skills
        const detectedSkills = data.all_detected_skills || [];
        if (detectedSkills.length > 0) {
            skillFilterBar.classList.remove('hidden');
            skillChipsContainer.innerHTML = '';
            detectedSkills.forEach((skill) => {
                const chip = document.createElement('button');
                chip.type = 'button';
                chip.className = 'skill-filter-chip';
                chip.textContent = skill;
                chip.addEventListener('click', () => {
                    if (activeSkillFilters.has(skill)) {
                        activeSkillFilters.delete(skill);
                        chip.classList.remove('active');
                    } else {
                        activeSkillFilters.add(skill);
                        chip.classList.add('active');
                    }
                    applyLiveFilters();
                });
                skillChipsContainer.appendChild(chip);
            });
        } else {
            skillFilterBar.classList.add('hidden');
        }

        resultsSection.classList.remove('hidden');
        applyLiveFilters();
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    // Live Filtering & Sorting
    [liveSearch, liveMinExp, liveMinScore, liveFormat, liveSort, liveLimit, filterExactSkills, filterMeetsExp].forEach(
        (el) => {
            el.addEventListener('input', applyLiveFilters);
            el.addEventListener('change', applyLiveFilters);
        }
    );

    resetFiltersBtn.addEventListener('click', () => {
        liveSearch.value = '';
        liveMinExp.value = '';
        liveMinScore.value = '0';
        liveFormat.value = 'all';
        liveSort.value = 'final_score';
        liveLimit.value = String(Math.max(1, Math.min(100, parseInt(topKSelect.value, 10) || 10)));
        filterExactSkills.checked = false;
        filterMeetsExp.checked = false;
        activeSkillFilters.clear();
        skillChipsContainer.querySelectorAll('.skill-filter-chip').forEach((c) => c.classList.remove('active'));
        applyLiveFilters();
    });

    function applyLiveFilters() {
        const q = liveSearch.value.trim().toLowerCase();
        const minExp = parseFloat(liveMinExp.value) || 0;
        const minScore = parseFloat(liveMinScore.value) || 0;
        const fmt = liveFormat.value;
        const sortField = liveSort.value;
        const limit = Math.max(1, Math.min(100, parseInt(liveLimit.value, 10) || 10));
        const exactSkillsOnly = filterExactSkills.checked;
        const meetsExpOnly = filterMeetsExp.checked;

        let filtered = allScreenedCandidates.filter((c) => {
            if (q) {
                const hay = `${c.source} ${c.text || ''} ${(c.candidate_skills || []).join(' ')}`.toLowerCase();
                if (!hay.includes(q)) return false;
            }
            if ((c.candidate_experience || 0) < minExp) return false;
            if ((c.final_score || 0) < minScore) return false;
            if (fmt !== 'all' && (c.file_type || '').toLowerCase() !== fmt) return false;
            if (exactSkillsOnly && (c.missing_skills || []).length > 0) return false;
            if (meetsExpOnly && (c.lacking_experience || 0) > 0) return false;

            if (activeSkillFilters.size > 0) {
                const candSkillSet = new Set(c.candidate_skills || []);
                for (const reqSkill of activeSkillFilters) {
                    if (!candSkillSet.has(reqSkill)) return false;
                }
            }
            return true;
        });

        filtered.sort((a, b) => (b[sortField] || 0) - (a[sortField] || 0));

        const sliced = filtered.slice(0, limit);
        lastFilteredCandidates = sliced;

        // Update KPI strip
        kpiMatched.textContent = `${sliced.length} / ${filtered.length}`;
        if (sliced.length > 0) {
            const topScore = Math.max(...sliced.map((c) => c.final_score || 0));
            const avgExp = sliced.reduce((sum, c) => sum + (c.candidate_experience || 0), 0) / sliced.length;
            kpiTopScore.textContent = `${topScore.toFixed(1)}%`;
            kpiAvgExp.textContent = `${avgExp.toFixed(1)} yrs`;
        } else {
            kpiTopScore.textContent = '0%';
            kpiAvgExp.textContent = '0 yrs';
        }

        renderCandidateCards(sliced);
    }

    function renderCandidateCards(candidates) {
        resultsContainer.innerHTML = '';

        if (candidates.length === 0) {
            resultsContainer.innerHTML = `
                <div class="empty-state">
                    <strong>No candidate dossiers match your current filters.</strong>
                    <p>Try lowering the minimum score/experience threshold or resetting active skill chips.</p>
                </div>
            `;
            return;
        }

        candidates.forEach((c, idx) => {
            const rankNum = String(idx + 1).padStart(2, '0');
            const card = document.createElement('article');
            card.className = `candidate-card${idx === 0 ? ' top-rank' : ''}`;

            const matchedSkills = c.matched_skills || [];
            const missingSkills = c.missing_skills || [];
            const matchedSet = new Set(matchedSkills);
            const otherSkills = (c.candidate_skills || []).filter((s) => !matchedSet.has(s));

            const expBadge =
                (c.required_experience || 0) > 0
                    ? c.lacking_experience > 0
                        ? `<span class="status-badge warn">${c.lacking_experience} yrs below target</span>`
                        : `<span class="status-badge ok">Meets ${c.required_experience}+ yrs target</span>`
                    : '';

            const matchedTagsHtml = matchedSkills.map((s) => `<span class="skill-tag matched">${escapeHtml(s)}</span>`).join('');
            const otherTagsHtml = otherSkills.map((s) => `<span class="skill-tag neutral">${escapeHtml(s)}</span>`).join('');
            const missingTagsHtml = missingSkills.map((s) => `<span class="skill-tag missing">${escapeHtml(s)}</span>`).join('');

            card.innerHTML = `
                <div class="card-top">
                    <div class="card-identity">
                        <div class="rank-crest">${rankNum}</div>
                        <div class="card-title-wrap">
                            <div class="card-title">${escapeHtml(c.source)}</div>
                            <div class="card-meta">
                                <span class="format-pill">${escapeHtml(c.file_type || 'doc')}</span>
                                <span>Experience: <strong>${c.candidate_experience > 0 ? `${c.candidate_experience} yrs` : 'Entry / Fresher'}</strong></span>
                                ${expBadge}
                            </div>
                        </div>
                    </div>
                    <div class="score-pill">${Number(c.final_score || 0).toFixed(1)}% Match</div>
                </div>

                <div class="metrics-row">
                    <div class="metric-item">
                        <div class="metric-head"><span>Semantic Fit</span><span>${Number(c.semantic_pct || 0).toFixed(1)}%</span></div>
                        <div class="metric-track"><div class="metric-fill" style="width:${Math.min(100, c.semantic_pct || 0)}%"></div></div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-head"><span>Skill Coverage</span><span>${Number(c.skill_match_pct || 0).toFixed(1)}%</span></div>
                        <div class="metric-track"><div class="metric-fill brass" style="width:${Math.min(100, c.skill_match_pct || 0)}%"></div></div>
                    </div>
                    <div class="metric-item">
                        <div class="metric-head"><span>Experience Fit</span><span>${Number(c.experience_match_pct || 0).toFixed(1)}%</span></div>
                        <div class="metric-track"><div class="metric-fill" style="width:${Math.min(100, c.experience_match_pct || 0)}%"></div></div>
                    </div>
                </div>

                <div class="skills-section">
                    ${matchedTagsHtml ? `<div class="tag-row"><span class="tag-row-label">Matched:</span>${matchedTagsHtml}</div>` : ''}
                    ${otherTagsHtml ? `<div class="tag-row"><span class="tag-row-label">Detected:</span>${otherTagsHtml}</div>` : ''}
                    ${missingTagsHtml ? `<div class="tag-row"><span class="tag-row-label">Missing:</span>${missingTagsHtml}</div>` : ''}
                </div>

                ${
                    c.text
                        ? `<button type="button" class="excerpt-toggle">Inspect Resume Excerpt</button>
                           <div class="excerpt-box hidden">${escapeHtml(c.text)}</div>`
                        : ''
                }
            `;

            const toggleBtn = card.querySelector('.excerpt-toggle');
            const excerptBox = card.querySelector('.excerpt-box');
            if (toggleBtn && excerptBox) {
                toggleBtn.addEventListener('click', () => {
                    const isHidden = excerptBox.classList.toggle('hidden');
                    toggleBtn.textContent = isHidden ? 'Inspect Resume Excerpt' : 'Hide Resume Excerpt';
                });
            }

            resultsContainer.appendChild(card);
        });
    }

    // Export Shortlist CSV
    exportCsvBtn.addEventListener('click', () => {
        if (!lastFilteredCandidates.length) return;
        const headers = [
            'Rank',
            'Candidate File',
            'Format',
            'Overall Score (%)',
            'Semantic Fit (%)',
            'Skill Coverage (%)',
            'Experience (Years)',
            'Matched Skills',
            'Missing Skills',
            'All Detected Skills',
        ];
        const csvEscape = (val) => `"${String(val ?? '').replace(/"/g, '""')}"`;
        const rows = lastFilteredCandidates.map((c, i) =>
            [
                i + 1,
                c.source,
                c.file_type,
                c.final_score,
                c.semantic_pct,
                c.skill_match_pct,
                c.candidate_experience,
                (c.matched_skills || []).join('; '),
                (c.missing_skills || []).join('; '),
                (c.candidate_skills || []).join('; '),
            ]
                .map(csvEscape)
                .join(',')
        );
        const csvContent = [headers.map(csvEscape).join(','), ...rows].join('\n');
        const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'candidate-shortlist.csv';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    });
});
