document.addEventListener('DOMContentLoaded', () => {
    // Topbar
    const tabUpload = document.getElementById('tab-upload');
    const tabLibrary = document.getElementById('tab-library');
    const libraryCountPill = document.getElementById('library-count-pill');
    const savedToggleBtn = document.getElementById('saved-toggle-btn');
    const savedCountEl = document.getElementById('saved-count');
    const exportCsvBtn = document.getElementById('export-csv-btn');

    // Intake
    const form = document.getElementById('analyze-form');
    const queryInput = document.getElementById('query');
    const minExpInput = document.getElementById('min-exp');
    const requiredSkillsInput = document.getElementById('required-skills');
    const skillModeSelect = document.getElementById('skill-mode');
    const topKInput = document.getElementById('top-k');
    const uploadPanel = document.getElementById('upload-panel');
    const libraryPanel = document.getElementById('library-panel');
    const dropArea = document.getElementById('drop-area');
    const fileInput = document.getElementById('file-input');
    const queueCountBadge = document.getElementById('queue-count-badge');
    const clearFilesBtn = document.getElementById('clear-files-btn');
    const manifestWrapper = document.getElementById('manifest-wrapper');
    const queueToggleBtn = document.getElementById('queue-toggle-btn');
    const queueDrawer = document.getElementById('queue-drawer');
    const queueChevron = document.getElementById('queue-chevron');
    const manifestSummary = document.getElementById('manifest-summary');
    const manifestSearch = document.getElementById('manifest-search');
    const fileListDiv = document.getElementById('file-list');
    const formError = document.getElementById('form-error');
    const submitBtn = document.getElementById('submit-btn');
    const btnText = submitBtn.querySelector('.btn-text');
    const spinner = submitBtn.querySelector('.spinner');

    // Filters
    const filterCard = document.getElementById('filter-card');
    const liveSearch = document.getElementById('live-search');
    const liveMinScore = document.getElementById('live-min-score');
    const scoreSliderVal = document.getElementById('score-slider-val');
    const liveMinExp = document.getElementById('live-min-exp');
    const liveLimit = document.getElementById('live-limit');
    const liveFormat = document.getElementById('live-format');
    const liveSort = document.getElementById('live-sort');
    const filterExactSkills = document.getElementById('filter-exact-skills');
    const filterMeetsExp = document.getElementById('filter-meets-exp');
    const skillFilterBar = document.getElementById('skill-filter-bar');
    const skillChipsContainer = document.getElementById('skill-chips-container');
    const resetFiltersBtn = document.getElementById('reset-filters-btn');

    // Feed
    const welcomeState = document.getElementById('welcome-state');
    const tryDemoBtn = document.getElementById('try-demo-btn');
    const focusUploadBtn = document.getElementById('focus-upload-btn');
    const loadingState = document.getElementById('loading-state');
    const loadingTitle = document.getElementById('loading-title');
    const resultsSection = document.getElementById('results-section');
    const kpiScreened = document.getElementById('kpi-screened');
    const kpiMatched = document.getElementById('kpi-matched');
    const kpiTopScore = document.getElementById('kpi-top-score');
    const kpiAvgExp = document.getElementById('kpi-avg-exp');
    const parseWarning = document.getElementById('parse-warning');
    const briefDetails = document.getElementById('brief-details');
    const conclusionContainer = document.getElementById('conclusion-container');
    const feedHeading = document.getElementById('feed-heading');
    const activeFilterSummary = document.getElementById('active-filter-summary');
    const viewCardsBtn = document.getElementById('view-cards-btn');
    const viewTableBtn = document.getElementById('view-table-btn');
    const resultsContainer = document.getElementById('results-container');

    // Drawer
    const drawerBackdrop = document.getElementById('drawer-backdrop');
    const dossierDrawer = document.getElementById('dossier-drawer');
    const drawerRank = document.getElementById('drawer-rank');
    const drawerTitle = document.getElementById('drawer-title');
    const drawerBody = document.getElementById('drawer-body');
    const drawerClose = document.getElementById('drawer-close');
    const drawerSaveBtn = document.getElementById('drawer-save-btn');

    // State
    const MAX_FILES = 150;
    const VALID_EXT = new Set(['pdf', 'txt', 'docx', 'doc']);

    let sourceMode = 'upload';
    let selectedFiles = [];
    let allScreenedCandidates = [];
    let lastFilteredCandidates = [];
    let activeSkillFilters = new Set();
    let savedSources = new Set();
    let showSavedOnly = false;
    let viewMode = 'cards'; // 'cards' | 'table'
    let activeDrawerCandidate = null;

    function esc(str) {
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

    // Load health status
    fetch('/health')
        .then((r) => r.json())
        .then((data) => {
            const count = data.indexed_candidates ?? 0;
            libraryCountPill.textContent = count;
            tryDemoBtn.textContent = `Try Sample Archive (${count} Resumes)`;
        })
        .catch(() => {
            libraryCountPill.textContent = '0';
        });

    // Source Switcher
    function setSourceMode(mode) {
        sourceMode = mode;
        clearError();
        const isUpload = mode === 'upload';
        tabUpload.classList.toggle('active', isUpload);
        tabUpload.setAttribute('aria-selected', String(isUpload));
        tabLibrary.classList.toggle('active', !isUpload);
        tabLibrary.setAttribute('aria-selected', String(!isUpload));
        uploadPanel.classList.toggle('hidden', !isUpload);
        libraryPanel.classList.toggle('hidden', isUpload);
    }

    tabUpload.addEventListener('click', () => setSourceMode('upload'));
    tabLibrary.addEventListener('click', () => setSourceMode('library'));

    // Welcome CTAs
    tryDemoBtn.addEventListener('click', () => {
        setSourceMode('library');
        if (!queryInput.value.trim()) {
            queryInput.value = 'Automation QA Engineer with 2+ years experience in Selenium, Manual Testing, SQL, and TestNG';
            minExpInput.value = '1';
            requiredSkillsInput.value = 'selenium, sql';
        }
        form.requestSubmit();
    });

    focusUploadBtn.addEventListener('click', () => {
        setSourceMode('upload');
        fileInput.click();
    });

    // Presets
    document.querySelectorAll('.preset').forEach((chip) => {
        chip.addEventListener('click', () => {
            queryInput.value = chip.dataset.prompt || '';
            minExpInput.value = chip.dataset.exp ?? '';
            requiredSkillsInput.value = chip.dataset.skills ?? '';
            clearError();
        });
    });

    // Saved Toggle
    savedToggleBtn.addEventListener('click', () => {
        showSavedOnly = !showSavedOnly;
        savedToggleBtn.classList.toggle('active', showSavedOnly);
        if (allScreenedCandidates.length > 0) applyLiveFilters();
    });

    function updateSavedCount() {
        savedCountEl.textContent = savedSources.size;
    }

    function toggleSaved(source) {
        if (savedSources.has(source)) {
            savedSources.delete(source);
        } else {
            savedSources.add(source);
        }
        updateSavedCount();
        if (activeDrawerCandidate && activeDrawerCandidate.source === source) {
            syncDrawerSaveBtn();
        }
        applyLiveFilters();
    }

    // Drag & Drop Queue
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
    dropArea.addEventListener('drop', (e) => handleFiles(e.dataTransfer.files));
    fileInput.addEventListener('change', function () {
        handleFiles(this.files);
        this.value = '';
    });

    queueToggleBtn.addEventListener('click', () => {
        const isHidden = queueDrawer.classList.toggle('hidden');
        queueChevron.innerHTML = isHidden ? 'Show list &#9662;' : 'Hide list &#9652;';
    });

    function handleFiles(fileList) {
        clearError();
        const incoming = Array.from(fileList || []);
        let ignored = 0;
        let hitCap = false;

        incoming.forEach((file) => {
            const ext = file.name.split('.').pop().toLowerCase();
            if (!VALID_EXT.has(ext)) {
                ignored += 1;
                return;
            }
            const exists = selectedFiles.some(
                (f) => f.name === file.name && f.size === file.size && f.lastModified === file.lastModified
            );
            if (!exists) {
                if (selectedFiles.length >= MAX_FILES) {
                    hitCap = true;
                    return;
                }
                selectedFiles.push(file);
            }
        });

        if (ignored > 0) {
            showError(`${ignored} unsupported file(s) skipped. Allowed: PDF, DOC, DOCX, TXT.`);
        } else if (hitCap) {
            showError(`Maximum ${MAX_FILES} resumes per batch on the free tier.`);
        }
        renderManifest();
    }

    clearFilesBtn.addEventListener('click', () => {
        selectedFiles = [];
        manifestSearch.value = '';
        renderManifest();
    });
    manifestSearch.addEventListener('input', renderManifest);

    function renderManifest() {
        const count = selectedFiles.length;
        queueCountBadge.textContent = `${count} queued`;
        queueCountBadge.classList.toggle('ready', count >= 2);
        clearFilesBtn.classList.toggle('hidden', count === 0);
        manifestWrapper.classList.toggle('hidden', count === 0);
        if (count === 0) return;

        const totalBytes = selectedFiles.reduce((s, f) => s + f.size, 0);
        manifestSummary.textContent = `${count} file${count === 1 ? '' : 's'} · ${formatBytes(totalBytes)}`;

        const term = manifestSearch.value.trim().toLowerCase();
        fileListDiv.innerHTML = '';
        selectedFiles.forEach((file, idx) => {
            if (term && !file.name.toLowerCase().includes(term)) return;
            const ext = file.name.split('.').pop().toLowerCase();
            const row = document.createElement('div');
            row.className = 'file-row';
            row.innerHTML = `
                <span class="file-row-name" title="${esc(file.name)}">${esc(file.name)}</span>
                <span class="file-row-meta">
                    <span class="ext-chip">${esc(ext)}</span>
                    <button type="button" class="file-remove" data-index="${idx}" title="Remove">&times;</button>
                </span>
            `;
            fileListDiv.appendChild(row);
        });
        fileListDiv.querySelectorAll('.file-remove').forEach((btn) => {
            btn.addEventListener('click', () => {
                selectedFiles.splice(parseInt(btn.dataset.index, 10), 1);
                renderManifest();
            });
        });
    }

    // Form Submit
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        clearError();

        const query = queryInput.value.trim();
        if (!query) {
            showError('Please enter a job description or search prompt.');
            return;
        }
        if (sourceMode === 'upload') {
            if (selectedFiles.length < 2) {
                showError('Upload at least 2 resumes (up to 150), or switch to Sample Archive.');
                return;
            }
        }

        setLoading(true);
        try {
            const minExpVal = minExpInput.value.trim();
            const skillsVal = requiredSkillsInput.value.trim();
            const skillModeVal = skillModeSelect.value;
            let response;

            if (sourceMode === 'upload') {
                loadingTitle.textContent = `Screening ${selectedFiles.length} uploaded resumes...`;
                const fd = new FormData();
                fd.append('query', query);
                fd.append('top_k', '200');
                if (minExpVal !== '') fd.append('min_experience', minExpVal);
                if (skillsVal !== '') fd.append('skills', skillsVal);
                fd.append('skill_mode', skillModeVal);
                selectedFiles.forEach((f) => fd.append('files', f));
                response = await fetch('/analyze', { method: 'POST', body: fd });
            } else {
                loadingTitle.textContent = 'Screening Sample Archive...';
                const params = new URLSearchParams({ q: query, top_k: '200', skill_mode: skillModeVal });
                if (minExpVal !== '') params.set('min_experience', minExpVal);
                if (skillsVal !== '') params.set('skills', skillsVal);
                response = await fetch(`/query?${params.toString()}`);
            }

            const data = await response.json();
            if (!response.ok || data.error) {
                showError(data.error || 'Failed to screen candidates.');
                loadingState.classList.add('hidden');
                if (allScreenedCandidates.length === 0) welcomeState.classList.remove('hidden');
                else resultsSection.classList.remove('hidden');
                return;
            }

            handleResults(data);
        } catch (err) {
            console.error(err);
            showError('Could not reach the screening server. Please try again.');
            loadingState.classList.add('hidden');
            if (allScreenedCandidates.length === 0) welcomeState.classList.remove('hidden');
            else resultsSection.classList.remove('hidden');
        } finally {
            setLoading(false);
        }
    });

    function setLoading(isLoading) {
        submitBtn.disabled = isLoading;
        btnText.textContent = isLoading ? 'Ranking...' : 'Rank Candidates';
        spinner.classList.toggle('hidden', !isLoading);
        if (isLoading) {
            welcomeState.classList.add('hidden');
            resultsSection.classList.add('hidden');
            loadingState.classList.remove('hidden');
        } else {
            loadingState.classList.add('hidden');
        }
    }

    function handleResults(data) {
        allScreenedCandidates = Array.isArray(data.sources) ? data.sources : [];
        activeSkillFilters.clear();
        showSavedOnly = false;
        savedToggleBtn.classList.remove('active');

        const topN = Math.max(1, Math.min(MAX_FILES, parseInt(topKInput.value, 10) || 10));
        liveLimit.value = String(topN);
        liveSearch.value = '';
        liveMinScore.value = '0';
        scoreSliderVal.textContent = '0%';
        liveMinExp.value = '';
        liveFormat.value = 'all';
        liveSort.value = 'final_score';
        filterExactSkills.checked = false;
        filterMeetsExp.checked = false;

        kpiScreened.textContent = data.total_candidates ?? allScreenedCandidates.length;

        const failed = data.failed_files || [];
        if (failed.length > 0) {
            const names = failed.slice(0, 4).map((f) => esc(f.file)).join(', ');
            const extra = failed.length > 4 ? ` +${failed.length - 4} more` : '';
            parseWarning.innerHTML = `<strong>Skipped ${failed.length} unreadable file(s):</strong> ${names}${extra}`;
            parseWarning.classList.remove('hidden');
        } else {
            parseWarning.classList.add('hidden');
        }

        if (data.answer) {
            conclusionContainer.innerHTML = esc(data.answer).replace(/\n/g, '<br>');
            briefDetails.classList.remove('hidden');
        } else {
            briefDetails.classList.add('hidden');
        }

        const detectedSkills = data.all_detected_skills || [];
        if (detectedSkills.length > 0) {
            skillFilterBar.classList.remove('hidden');
            skillChipsContainer.innerHTML = '';
            detectedSkills.forEach((sk) => {
                const b = document.createElement('button');
                b.type = 'button';
                b.className = 'skill-chip-btn';
                b.textContent = sk;
                b.addEventListener('click', () => {
                    if (activeSkillFilters.has(sk)) {
                        activeSkillFilters.delete(sk);
                        b.classList.remove('active');
                    } else {
                        activeSkillFilters.add(sk);
                        b.classList.add('active');
                    }
                    applyLiveFilters();
                });
                skillChipsContainer.appendChild(b);
            });
        } else {
            skillFilterBar.classList.add('hidden');
        }

        welcomeState.classList.add('hidden');
        filterCard.classList.remove('hidden');
        resultsSection.classList.remove('hidden');
        exportCsvBtn.disabled = false;
        applyLiveFilters();
    }

    // View Toggle
    viewCardsBtn.addEventListener('click', () => {
        viewMode = 'cards';
        viewCardsBtn.classList.add('active');
        viewTableBtn.classList.remove('active');
        renderResults(lastFilteredCandidates);
    });
    viewTableBtn.addEventListener('click', () => {
        viewMode = 'table';
        viewTableBtn.classList.add('active');
        viewCardsBtn.classList.remove('active');
        renderResults(lastFilteredCandidates);
    });

    // Live Filters
    liveMinScore.addEventListener('input', () => {
        scoreSliderVal.textContent = `${liveMinScore.value}%`;
    });
    [liveSearch, liveMinScore, liveMinExp, liveLimit, liveFormat, liveSort, filterExactSkills, filterMeetsExp].forEach(
        (el) => {
            el.addEventListener('input', applyLiveFilters);
            el.addEventListener('change', applyLiveFilters);
        }
    );

    resetFiltersBtn.addEventListener('click', () => {
        liveSearch.value = '';
        liveMinScore.value = '0';
        scoreSliderVal.textContent = '0%';
        liveMinExp.value = '';
        liveLimit.value = String(Math.max(1, Math.min(MAX_FILES, parseInt(topKInput.value, 10) || 10)));
        liveFormat.value = 'all';
        liveSort.value = 'final_score';
        filterExactSkills.checked = false;
        filterMeetsExp.checked = false;
        showSavedOnly = false;
        savedToggleBtn.classList.remove('active');
        activeSkillFilters.clear();
        skillChipsContainer.querySelectorAll('.skill-chip-btn').forEach((c) => c.classList.remove('active'));
        applyLiveFilters();
    });

    function applyLiveFilters() {
        const q = liveSearch.value.trim().toLowerCase();
        const minScore = parseFloat(liveMinScore.value) || 0;
        const minExp = parseFloat(liveMinExp.value) || 0;
        const limit = Math.max(1, Math.min(MAX_FILES, parseInt(liveLimit.value, 10) || 10));
        const fmt = liveFormat.value;
        const sortBy = liveSort.value;
        const exactOnly = filterExactSkills.checked;
        const meetsExpOnly = filterMeetsExp.checked;

        let filtered = allScreenedCandidates.filter((c) => {
            if (showSavedOnly && !savedSources.has(c.source)) return false;
            if (q) {
                const hay = `${c.source} ${c.text || ''} ${(c.candidate_skills || []).join(' ')}`.toLowerCase();
                if (!hay.includes(q)) return false;
            }
            if ((c.final_score || 0) < minScore) return false;
            if ((c.candidate_experience || 0) < minExp) return false;
            if (fmt !== 'all' && (c.file_type || '').toLowerCase() !== fmt) return false;
            if (exactOnly && (c.missing_skills || []).length > 0) return false;
            if (meetsExpOnly && (c.lacking_experience || 0) > 0) return false;
            if (activeSkillFilters.size > 0) {
                const set = new Set(c.candidate_skills || []);
                for (const sk of activeSkillFilters) if (!set.has(sk)) return false;
            }
            return true;
        });

        filtered.sort((a, b) => (b[sortBy] || 0) - (a[sortBy] || 0));
        const sliced = filtered.slice(0, limit);
        lastFilteredCandidates = sliced;

        kpiMatched.textContent = `${sliced.length} / ${filtered.length}`;
        if (sliced.length > 0) {
            const top = Math.max(...sliced.map((c) => c.final_score || 0));
            const avg = sliced.reduce((s, c) => s + (c.candidate_experience || 0), 0) / sliced.length;
            kpiTopScore.textContent = `${top.toFixed(1)}%`;
            kpiAvgExp.textContent = `${avg.toFixed(1)} yrs`;
        } else {
            kpiTopScore.textContent = '0%';
            kpiAvgExp.textContent = '0 yrs';
        }

        feedHeading.textContent = showSavedOnly ? 'Saved Shortlist' : 'Ranked Candidates';
        activeFilterSummary.textContent = `Showing top ${sliced.length} of ${filtered.length} matching candidate(s)`;

        renderResults(sliced);
    }

    function scoreRingSvg(score) {
        const clamped = Math.max(0, Math.min(100, Number(score || 0)));
        const r = 21;
        const circ = 2 * Math.PI * r;
        const offset = circ * (1 - clamped / 100);
        const color = clamped >= 70 ? '#163B2D' : clamped >= 45 ? '#9A7432' : '#71717A';
        return `
            <div class="score-ring-wrap">
                <svg class="score-ring" viewBox="0 0 52 52">
                    <circle cx="26" cy="26" r="${r}" fill="none" stroke="#E5E1D8" stroke-width="4.5"></circle>
                    <circle cx="26" cy="26" r="${r}" fill="none" stroke="${color}" stroke-width="4.5"
                        stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${offset.toFixed(1)}"
                        stroke-linecap="round" transform="rotate(-90 26 26)"></circle>
                    <text x="26" y="30" text-anchor="middle">${Math.round(clamped)}%</text>
                </svg>
                <span class="score-ring-lbl">Match</span>
            </div>
        `;
    }

    function renderResults(candidates) {
        resultsContainer.innerHTML = '';
        if (candidates.length === 0) {
            resultsContainer.innerHTML = `
                <div class="empty-box">
                    <strong>No candidates match the active filters</strong>
                    <span>Try lowering the minimum score, clearing skill chips, or turning off Saved-only view.</span>
                </div>
            `;
            return;
        }

        if (viewMode === 'table') {
            const wrap = document.createElement('div');
            wrap.className = 'table-wrap';
            const rows = candidates
                .map((c, idx) => {
                    const isSaved = savedSources.has(c.source);
                    const matchedCount = (c.matched_skills || []).length;
                    const totalReq = matchedCount + (c.missing_skills || []).length;
                    return `
                        <tr>
                            <td><span class="rank-tag">#${idx + 1}</span></td>
                            <td>
                                <strong>${esc(c.source)}</strong><br>
                                <span style="font-size:0.71rem;color:var(--muted)">${esc(c.experience_evidence || '')}</span>
                            </td>
                            <td><strong style="font-family:var(--font-mono);color:var(--brand)">${Number(c.final_score || 0).toFixed(1)}%</strong></td>
                            <td>${c.candidate_experience > 0 ? `${c.candidate_experience} yrs` : 'Fresher'}</td>
                            <td>${totalReq > 0 ? `${matchedCount}/${totalReq} skills` : `${(c.candidate_skills || []).length} detected`}</td>
                            <td><span class="ext-chip">${esc(c.file_type || 'doc')}</span></td>
                            <td style="white-space:nowrap">
                                <button type="button" class="btn-sm js-save ${isSaved ? 'saved' : ''}" data-idx="${idx}">${isSaved ? 'Saved' : 'Save'}</button>
                                <button type="button" class="btn-sm view js-view" data-idx="${idx}">View</button>
                            </td>
                        </tr>
                    `;
                })
                .join('');
            wrap.innerHTML = `
                <table class="cand-table">
                    <thead>
                        <tr><th>Rank</th><th>Candidate</th><th>Match</th><th>Experience</th><th>Skills</th><th>Type</th><th>Actions</th></tr>
                    </thead>
                    <tbody>${rows}</tbody>
                </table>
            `;
            resultsContainer.appendChild(wrap);
            bindRowActions(wrap, candidates);
            return;
        }

        candidates.forEach((c, idx) => {
            const isSaved = savedSources.has(c.source);
            const matched = c.matched_skills || [];
            const missing = c.missing_skills || [];
            const matchedSet = new Set(matched);
            const others = (c.candidate_skills || []).filter((s) => !matchedSet.has(s));
            const shownOthers = others.slice(0, 6);
            const extraCount = Math.max(0, others.length - shownOthers.length);

            const expStatus =
                (c.required_experience || 0) > 0
                    ? c.lacking_experience > 0
                        ? `<span class="status-chip warn">-${c.lacking_experience} yrs short</span>`
                        : `<span class="status-chip ok">Meets ${c.required_experience}+ yrs</span>`
                    : '';

            const pillsHtml = [
                ...matched.map((s) => `<span class="pill match">&#10003; ${esc(s)}</span>`),
                ...missing.map((s) => `<span class="pill miss">&times; ${esc(s)}</span>`),
                ...shownOthers.map((s) => `<span class="pill neutral">${esc(s)}</span>`),
                ...(extraCount > 0 ? [`<span class="pill more">+${extraCount} more</span>`] : []),
            ].join('');

            const card = document.createElement('article');
            card.className = `cand-card${idx === 0 ? ' top-hit' : ''}`;
            card.innerHTML = `
                <div class="cand-header">
                    <div class="cand-identity">
                        <div class="avatar">#${idx + 1}</div>
                        <div class="cand-title-group">
                            <div class="cand-title-line">
                                <span class="cand-name">${esc(c.source)}</span>
                                <span class="ext-chip">${esc(c.file_type || 'doc')}</span>
                            </div>
                            <div class="cand-sub">
                                <span><strong>${c.candidate_experience > 0 ? `${c.candidate_experience} yrs` : 'Entry / Fresher'}</strong></span>
                                ${c.experience_evidence ? `<span class="exp-source">&middot; ${esc(c.experience_evidence)}</span>` : ''}
                                ${expStatus}
                            </div>
                        </div>
                    </div>
                    ${scoreRingSvg(c.final_score)}
                </div>

                <div class="fit-grid">
                    <div class="fit-cell">
                        <div class="fit-top"><span>Semantic</span><b>${Number(c.semantic_pct || 0).toFixed(0)}%</b></div>
                        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, c.semantic_pct || 0)}%"></div></div>
                    </div>
                    <div class="fit-cell">
                        <div class="fit-top"><span>Skills</span><b>${Number(c.skill_match_pct || 0).toFixed(0)}%</b></div>
                        <div class="bar-track"><div class="bar-fill gold" style="width:${Math.min(100, c.skill_match_pct || 0)}%"></div></div>
                    </div>
                    <div class="fit-cell">
                        <div class="fit-top"><span>Experience</span><b>${Number(c.experience_match_pct || 0).toFixed(0)}%</b></div>
                        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, c.experience_match_pct || 0)}%"></div></div>
                    </div>
                    <div class="fit-cell">
                        <div class="fit-top"><span>TF-IDF</span><b>${Number(c.lexical_pct || 0).toFixed(0)}%</b></div>
                        <div class="bar-track"><div class="bar-fill slate" style="width:${Math.min(100, c.lexical_pct || 0)}%"></div></div>
                    </div>
                </div>

                ${pillsHtml ? `<div class="skill-row">${pillsHtml}</div>` : ''}

                <div class="cand-foot">
                    <span class="cand-snippet" title="${esc(c.text || '')}">${esc((c.text || '').slice(0, 120))}</span>
                    <div class="cand-btns">
                        <button type="button" class="btn-sm js-save ${isSaved ? 'saved' : ''}" data-idx="${idx}">
                            ${isSaved ? '&#9733; Saved' : '&#9734; Save'}
                        </button>
                        <button type="button" class="btn-sm view js-view" data-idx="${idx}">View Dossier</button>
                    </div>
                </div>
            `;
            resultsContainer.appendChild(card);
        });

        bindRowActions(resultsContainer, candidates);
    }

    function bindRowActions(container, list) {
        container.querySelectorAll('.js-save').forEach((btn) => {
            btn.addEventListener('click', () => {
                const cand = list[parseInt(btn.dataset.idx, 10)];
                if (cand) toggleSaved(cand.source);
            });
        });
        container.querySelectorAll('.js-view').forEach((btn) => {
            btn.addEventListener('click', () => {
                const idx = parseInt(btn.dataset.idx, 10);
                const cand = list[idx];
                if (cand) openDrawer(cand, idx + 1);
            });
        });
    }

    // Slide-Over Dossier Drawer
    function openDrawer(c, rank) {
        activeDrawerCandidate = c;
        drawerRank.textContent = `Rank #${String(rank).padStart(2, '0')} · ${String(c.file_type || 'doc').toUpperCase()}`;
        drawerTitle.textContent = c.source;

        const matched = (c.matched_skills || []).map((s) => `<span class="pill match">&#10003; ${esc(s)}</span>`).join('');
        const missing = (c.missing_skills || []).map((s) => `<span class="pill miss">&times; ${esc(s)}</span>`).join('');
        const allSkills = (c.candidate_skills || []).map((s) => `<span class="pill neutral">${esc(s)}</span>`).join('');

        drawerBody.innerHTML = `
            <div class="drawer-section">
                <h4>Overall Assessment</h4>
                <div class="kpi-row" style="grid-template-columns: repeat(2, 1fr); margin-bottom:0;">
                    <div class="kpi-box">
                        <span class="kpi-lbl">Match Score</span>
                        <strong class="accent-green">${Number(c.final_score || 0).toFixed(1)}%</strong>
                    </div>
                    <div class="kpi-box">
                        <span class="kpi-lbl">Experience</span>
                        <strong>${c.candidate_experience > 0 ? `${c.candidate_experience} yrs` : 'Fresher'}</strong>
                    </div>
                </div>
                <p style="font-size:0.77rem;color:var(--muted);margin-top:8px;">
                    Evidence: <strong>${esc(c.experience_evidence || 'Not stated')}</strong>
                </p>
            </div>

            <div class="drawer-section">
                <h4>Score Breakdown (ColumnTransformer)</h4>
                <div class="fit-grid" style="grid-template-columns: repeat(2, 1fr); margin-bottom:0;">
                    <div class="fit-cell"><div class="fit-top"><span>Semantic (HF+FAISS)</span><b>${Number(c.semantic_pct || 0).toFixed(1)}%</b></div><div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, c.semantic_pct || 0)}%"></div></div></div>
                    <div class="fit-cell"><div class="fit-top"><span>Skill Coverage</span><b>${Number(c.skill_match_pct || 0).toFixed(1)}%</b></div><div class="bar-track"><div class="bar-fill gold" style="width:${Math.min(100, c.skill_match_pct || 0)}%"></div></div></div>
                    <div class="fit-cell"><div class="fit-top"><span>Experience Fit</span><b>${Number(c.experience_match_pct || 0).toFixed(1)}%</b></div><div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, c.experience_match_pct || 0)}%"></div></div></div>
                    <div class="fit-cell"><div class="fit-top"><span>Lexical (TF-IDF)</span><b>${Number(c.lexical_pct || 0).toFixed(1)}%</b></div><div class="bar-track"><div class="bar-fill slate" style="width:${Math.min(100, c.lexical_pct || 0)}%"></div></div></div>
                </div>
            </div>

            ${(matched || missing) ? `<div class="drawer-section"><h4>Prompt Skill Match</h4><div class="skill-row" style="margin-bottom:0;">${matched}${missing}</div></div>` : ''}
            ${allSkills ? `<div class="drawer-section"><h4>All Detected Skills (${(c.candidate_skills || []).length})</h4><div class="skill-row" style="margin-bottom:0;">${allSkills}</div></div>` : ''}

            <div class="drawer-section">
                <h4>Best Matching Resume Excerpt</h4>
                <div class="drawer-excerpt">${esc(c.text || 'No excerpt available.')}</div>
            </div>
        `;

        syncDrawerSaveBtn();
        drawerBackdrop.classList.remove('hidden');
        dossierDrawer.classList.remove('hidden');
    }

    function syncDrawerSaveBtn() {
        if (!activeDrawerCandidate) return;
        const isSaved = savedSources.has(activeDrawerCandidate.source);
        drawerSaveBtn.textContent = isSaved ? 'Remove from Shortlist' : 'Save to Shortlist';
    }

    function closeDrawer() {
        drawerBackdrop.classList.add('hidden');
        dossierDrawer.classList.add('hidden');
        activeDrawerCandidate = null;
    }

    drawerClose.addEventListener('click', closeDrawer);
    drawerBackdrop.addEventListener('click', closeDrawer);
    drawerSaveBtn.addEventListener('click', () => {
        if (activeDrawerCandidate) toggleSaved(activeDrawerCandidate.source);
    });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') closeDrawer();
    });

    // Export CSV
    exportCsvBtn.addEventListener('click', () => {
        if (!lastFilteredCandidates.length) return;
        const headers = [
            'Rank', 'Candidate', 'Format', 'Overall Match (%)', 'Semantic (%)',
            'Skills (%)', 'Experience (Yrs)', 'Experience Evidence', 'TF-IDF (%)',
            'Matched Skills', 'Missing Skills', 'Saved',
        ];
        const csvEsc = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`;
        const rows = lastFilteredCandidates.map((c, i) =>
            [
                i + 1, c.source, c.file_type, c.final_score, c.semantic_pct,
                c.skill_match_pct, c.candidate_experience, c.experience_evidence,
                c.lexical_pct, (c.matched_skills || []).join('; '),
                (c.missing_skills || []).join('; '), savedSources.has(c.source) ? 'Yes' : 'No',
            ].map(csvEsc).join(',')
        );
        const blob = new Blob([[headers.map(csvEsc).join(','), ...rows].join('\n')], { type: 'text/csv;charset=utf-8;' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'talent-dossier-shortlist.csv';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    });
});
