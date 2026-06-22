// taskpane.js
// javascript for the phishing detector outlook add-in
// this file works with the current taskpane.html
// make sure api_server.py is running on port 5000 before testing

/* global Office */

var API_URL     = "http://localhost:5000";
var STORAGE_KEY = "phishing_detector_trusted";

// keeps track of the current email sender for trust buttons
var currentSender = "";

// tracks which model is active on the server
var activeModel = "random_forest";


// -------------------------------------------------------
// STEP 1 - OFFICE INITIALISATION
// runs when the add-in loads inside outlook
// -------------------------------------------------------

Office.onReady(function(info) {
    if (info.host === Office.HostType.Outlook) {
        checkApiHealth();
        renderTrustList();
        syncModelDropdown();
    }
});


// -------------------------------------------------------
// STEP 2 - API HEALTH CHECK
// checks if flask server is running on port 5000
// updates the green or red dot in the status bar
// -------------------------------------------------------

function checkApiHealth() {
    var dot  = document.getElementById("status-dot");
    var text = document.getElementById("status-text");

    dot.className    = "status-dot checking";
    text.textContent = "Checking API connection...";

    fetch(API_URL + "/health")
        .then(function(res) { return res.json(); })
        .then(function(data) {
            dot.className    = "status-dot online";
            text.textContent = "API connected - Active model: " + data.active_model_label;
            activeModel      = data.active_model;
            document.getElementById("model-select").value = activeModel;
        })
        .catch(function() {
            dot.className    = "status-dot";
            text.textContent = "API not connected";
            showError();
        });
}

function updateStatus(msg) {
    document.getElementById("status-text").textContent = msg;
}


// -------------------------------------------------------
// STEP 3 - MODEL SWITCHER
// sends request to api to change active model
// resets result card so user scans again with new model
// -------------------------------------------------------

function switchModel() {
    var select    = document.getElementById("model-select");
    var requested = select.value;

    if (requested === activeModel) {
        showToast("Already using this model");
        return;
    }

    fetch(API_URL + "/switch_model", {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify({ model: requested })
    })
    .then(function(res) { return res.json(); })
    .then(function(data) {
        if (data.success) {
            activeModel = data.active_model;
            updateStatus("Active model: " + data.active_model_label);
            showToast("Switched to " + data.active_model_label);

            // reset result card so user scans again
            document.getElementById("result-card").classList.remove("visible");
            document.getElementById("empty-state").style.display = "block";
        } else {
            showToast("Could not switch: " + (data.error || "unknown error"));
        }
    })
    .catch(function() {
        showToast("API not reachable. Make sure api_server.py is running.");
    });
}

function syncModelDropdown() {
    fetch(API_URL + "/models")
        .then(function(res) { return res.json(); })
        .then(function(data) {
            activeModel = data.active_model;
            document.getElementById("model-select").value = activeModel;
        })
        .catch(function() {
            // api not ready yet, leave default value
        });
}


// -------------------------------------------------------
// STEP 4 - TAB SWITCHING
// switches between scan tab and trusted list tab
// -------------------------------------------------------

function switchTab(tab) {
    document.getElementById("tab-scan").classList.toggle("active",      tab === "scan");
    document.getElementById("tab-trust").classList.toggle("active",     tab === "trust");
    document.getElementById("tab-scan-btn").classList.toggle("active",  tab === "scan");
    document.getElementById("tab-trust-btn").classList.toggle("active", tab === "trust");

    if (tab === "trust") {
        renderTrustList();
    }
}


// -------------------------------------------------------
// STEP 5 - SCAN EMAIL
// main function that runs when user clicks scan button
// reads email from outlook then calls the api
// -------------------------------------------------------

function scanEmail() {
    var btn = document.getElementById("scan-btn");

    btn.disabled  = true;
    btn.className = "scan-btn scanning";
    hideError();

    readEmailFromOutlook()
        .then(function(emailData) {
            currentSender = emailData.sender || "";

            // check trusted list first before calling ml model
            if (isTrusted(currentSender)) {
                var match = getTrustMatch(currentSender);
                showTrustedResult(currentSender, match);
                btn.disabled  = false;
                btn.className = "scan-btn";
                return;
            }

            // not trusted so call the api
            return callApi(emailData)
                .then(function(result) {
                    showResult(result);
                })
                .catch(function(err) {
                    showError(err.message || "Something went wrong. Please try again.");
                })
                .finally(function() {
                    btn.disabled  = false;
                    btn.className = "scan-btn";
                });
        })
        .catch(function(err) {
            showError(err.message || "Something went wrong. Please try again.");
            btn.disabled  = false;
            btn.className = "scan-btn";
        });
}


// -------------------------------------------------------
// STEP 6 - READ EMAIL FROM OUTLOOK
// uses office js api to get body, subject, sender
// returns a promise because office js is asynchronous
// -------------------------------------------------------

function readEmailFromOutlook() {
    return new Promise(function(resolve, reject) {
        var item = Office.context.mailbox.item;

        if (!item) {
            reject(new Error("No email selected. Please click on an email first."));
            return;
        }

        item.body.getAsync(Office.CoercionType.Text, function(result) {
            if (result.status === Office.AsyncResultStatus.Failed) {
                reject(new Error("Could not read email body: " + result.error.message));
                return;
            }

            var body    = result.value || "";
            var subject = item.subject || "";
            var sender  = "";

            if (item.from && item.from.emailAddress) {
                sender = item.from.emailAddress;
            } else if (item.from && item.from.displayName) {
                sender = item.from.displayName;
            }

            if (!body.trim() && !subject.trim()) {
                reject(new Error("This email appears to be empty."));
                return;
            }

            resolve({ text: body, subject: subject, sender: sender });
        });
    });
}


// -------------------------------------------------------
// STEP 7 - CALL THE FLASK API
// sends email data to /predict and returns the result
// -------------------------------------------------------

function callApi(emailData) {
    return fetch(API_URL + "/predict", {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify(emailData)
    })
    .then(function(res) {
        if (!res.ok) {
            return res.json().then(function(err) {
                throw new Error(err.error || "API error " + res.status);
            });
        }
        return res.json();
    })
    .catch(function(err) {
        if (err.message && err.message.toLowerCase().includes("failed to fetch")) {
            throw new Error("Cannot reach API. Make sure api_server.py is running on port 5000.");
        }
        throw err;
    });
}


// -------------------------------------------------------
// STEP 8 - SHOW TRUSTED RESULT
// shown when sender is on the trusted list
// skips the ml model and shows blue trusted banner
// -------------------------------------------------------

function showTrustedResult(sender, matchEntry) {
    document.getElementById("empty-state").style.display = "none";
    document.getElementById("result-card").classList.add("visible");

    // set banner to trusted style
    var banner = document.getElementById("result-banner");
    banner.className = "result-banner trusted";

    // result-icon exists in this html so set it
    var icon = document.getElementById("result-icon");
    if (icon) icon.textContent = "";

    document.getElementById("result-title").textContent = "Trusted Sender";

    var matchDesc = "Sender is on your trusted list";
    if (matchEntry) {
        if (matchEntry.type === "domain") {
            matchDesc = "Matched trusted domain: " + matchEntry.value;
        } else {
            matchDesc = "Matched trusted sender: " + matchEntry.value;
        }
    }
    document.getElementById("result-subtitle").textContent = matchDesc;
    document.getElementById("model-badge").textContent     = "Trusted List - ML scan skipped";

    // confidence bar - full blue
    // html uses id="confidence-value" not "confidence-pct"
    document.getElementById("confidence-value").textContent = "100%";
    var fill = document.getElementById("confidence-fill");
    fill.className = "confidence-fill trusted";
    setTimeout(function() { fill.style.width = "100%"; }, 50);

    // hide warning signs
    document.getElementById("warnings-section").style.display = "none";

    // stats - html uses id="stat-phishing-prob" and "stat-safe-prob"
    document.getElementById("stat-phishing-prob").textContent = "0%";
    document.getElementById("stat-safe-prob").textContent     = "100%";
    document.getElementById("stat-urls").textContent          = "--";

    // show remove from trust button
    renderTrustButtons(sender, true);
}


// -------------------------------------------------------
// STEP 9 - SHOW ML RESULT
// displays the prediction result from the api
// uses the correct IDs that match this taskpane.html
// -------------------------------------------------------

function showResult(data) {
    document.getElementById("empty-state").style.display = "none";
    document.getElementById("result-card").classList.add("visible");

    var isPhishing = data.is_phishing === 1;
    var confidence = data.confidence || 0;
    var phishProb  = data.phishing_probability || 0;
    var safeProb   = data.safe_probability || 0;
    var warnings   = data.warning_signs || [];
    var modelLabel = data.active_model_label || "ML Model";

    var cls, icon, title, subtitle;

    if (isPhishing && confidence >= 0.7) {
        cls      = "phishing";
        icon     = "";
        title    = "PHISHING DETECTED";
        subtitle = "High confidence. Do not click any links or reply to this email.";
    } else if (isPhishing) {
        cls      = "warning";
        icon     = "";
        title    = "Suspicious Email";
        subtitle = "Possible phishing. Be careful before clicking anything.";
    } else {
        cls      = "safe";
        icon     = "";
        title    = "Email Looks Safe";
        subtitle = "No phishing indicators were detected in this email.";
    }

    // set the banner
    document.getElementById("result-banner").className = "result-banner " + cls;

    // result-icon is in this html
    var iconEl = document.getElementById("result-icon");
    if (iconEl) iconEl.textContent = icon;

    document.getElementById("result-title").textContent    = title;
    document.getElementById("result-subtitle").textContent = subtitle;
    document.getElementById("model-badge").textContent     = "Model used: " + modelLabel;

    // confidence bar
    // this html uses id="confidence-value" not "confidence-pct"
    var pct = Math.round(confidence * 100);
    document.getElementById("confidence-value").textContent = pct + "%";
    var fill = document.getElementById("confidence-fill");
    fill.className = "confidence-fill " + cls;
    setTimeout(function() { fill.style.width = pct + "%"; }, 50);

    // warning signs
    var warnSection = document.getElementById("warnings-section");
    var warnList    = document.getElementById("warnings-list");
    warnList.innerHTML = "";

    if (warnings.length > 0) {
        warnSection.style.display = "block";
        warnings.forEach(function(w) {
            var item       = document.createElement("div");
            item.className = "warning-item";
            item.innerHTML = '<div class="warning-dot"></div><span>' + escapeHtml(w) + '</span>';
            warnList.appendChild(item);
        });
    } else {
        warnSection.style.display = "none";
    }

    // stats
    // this html uses id="stat-phishing-prob" and id="stat-safe-prob"
    document.getElementById("stat-phishing-prob").textContent = Math.round(phishProb * 100) + "%";
    document.getElementById("stat-safe-prob").textContent     = Math.round(safeProb * 100) + "%";
    document.getElementById("stat-urls").textContent          = data.num_urls !== undefined ? data.num_urls : "--";

    // show trust buttons
    renderTrustButtons(currentSender, false);
}


// -------------------------------------------------------
// STEP 10 - TRUST ACTION BUTTONS
// shown at the bottom of the result card
// -------------------------------------------------------

function renderTrustButtons(sender, isAlreadyTrusted) {
    var container = document.getElementById("trust-action");
    container.innerHTML = "";

    if (!sender) return;

    var domain = extractDomain(sender);

    if (isAlreadyTrusted) {
        var label       = document.createElement("div");
        label.className = "trust-action-label";
        label.textContent = "This sender is trusted: " + sender;
        container.appendChild(label);

        var removeBtn       = document.createElement("button");
        removeBtn.className = "trust-btn untrust";
        removeBtn.textContent = "Remove from Trusted List";
        removeBtn.onclick = function() {
            removeTrustEntry(sender);
            if (domain) removeTrustEntry("@" + domain);
            showToast("Removed from trusted list");
            scanEmail();
        };
        container.appendChild(removeBtn);

    } else {
        var label2       = document.createElement("div");
        label2.className = "trust-action-label";
        label2.textContent = "Do you want to trust this sender?";
        container.appendChild(label2);

        var emailBtn       = document.createElement("button");
        emailBtn.className = "trust-btn";
        emailBtn.textContent = "Trust " + sender;
        emailBtn.onclick = function() {
            addTrust(sender, "email");
            renderTrustButtons(sender, true);
            showToast("Trusted: " + sender);
        };
        container.appendChild(emailBtn);

        if (domain) {
            var domainBtn       = document.createElement("button");
            domainBtn.className = "trust-btn domain";
            domainBtn.textContent = "Trust all from @" + domain;
            domainBtn.onclick = function() {
                addTrust("@" + domain, "domain");
                renderTrustButtons(sender, true);
                showToast("Trusted domain: @" + domain);
            };
            container.appendChild(domainBtn);
        }
    }
}


// -------------------------------------------------------
// TRUSTED LIST - STORAGE
// saves trusted senders in localstorage so it persists
// -------------------------------------------------------

function getTrustList() {
    try {
        var raw = localStorage.getItem(STORAGE_KEY);
        return raw ? JSON.parse(raw) : [];
    } catch (e) {
        return [];
    }
}

function saveTrustList(list) {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
}

function isTrusted(email) {
    if (!email) return false;
    var lower = email.toLowerCase().trim();
    var list  = getTrustList();
    return list.some(function(entry) {
        var val = entry.value.toLowerCase();
        if (val.startsWith("@")) {
            return lower.endsWith(val);
        }
        return lower === val;
    });
}

function getTrustMatch(email) {
    if (!email) return null;
    var lower = email.toLowerCase().trim();
    var list  = getTrustList();
    for (var i = 0; i < list.length; i++) {
        var val = list[i].value.toLowerCase();
        if (val.startsWith("@")) {
            if (lower.endsWith(val)) return list[i];
        } else {
            if (lower === val) return list[i];
        }
    }
    return null;
}

function addTrust(value, type) {
    var list = getTrustList();
    var norm = value.toLowerCase().trim();
    var exists = list.some(function(e) { return e.value.toLowerCase() === norm; });
    if (!exists) {
        list.push({ value: norm, type: type, addedAt: new Date().toISOString() });
        saveTrustList(list);
    }
    renderTrustList();
}

function removeTrustEntry(value) {
    var norm = value.toLowerCase().trim();
    var list = getTrustList().filter(function(e) {
        return e.value.toLowerCase() !== norm;
    });
    saveTrustList(list);
    renderTrustList();
}

function clearAllTrust() {
    if (getTrustList().length === 0) return;
    saveTrustList([]);
    renderTrustList();
    showToast("Trusted list cleared");
}

function addTrustEntry() {
    var input = document.getElementById("trust-input");
    var raw   = (input.value || "").trim();

    if (!raw) { showToast("Please enter an email or domain"); return; }

    var isDomain = raw.startsWith("@");
    var isEmail  = !isDomain && raw.includes("@");

    if (!isDomain && !isEmail) {
        showToast("Format: person@email.com or @domain.com");
        return;
    }

    addTrust(raw, isDomain ? "domain" : "email");
    input.value = "";
    showToast("Added: " + raw);
}

function renderTrustList() {
    var list  = getTrustList();
    var body  = document.getElementById("trust-list-body");
    var count = document.getElementById("trust-count");

    if (!body || !count) return;

    count.textContent = list.length;

    if (list.length === 0) {
        body.innerHTML = '<div class="trust-empty">No trusted senders added yet.<br>Scan an email and click Trust to add one.</div>';
        return;
    }

    body.innerHTML = "";

    list.forEach(function(entry) {
        var isDomain = entry.type === "domain";
        var row      = document.createElement("div");
        row.className = "trust-entry";
        row.innerHTML =
            '<div class="trust-entry-icon ' + entry.type + '">' + (isDomain ? "🌐" : "✉️") + '</div>' +
            '<div class="trust-entry-info">' +
                '<div class="trust-entry-value">' + escapeHtml(entry.value) + '</div>' +
                '<div class="trust-entry-type">' + (isDomain ? "All senders from this domain" : "Specific email address") + '</div>' +
            '</div>' +
            '<button class="trust-remove-btn" title="Remove">x</button>';

        var removeBtn = row.querySelector(".trust-remove-btn");
        var entryVal  = entry.value;
        removeBtn.onclick = function() {
            removeTrustEntry(entryVal);
            showToast("Removed: " + entryVal);
        };

        body.appendChild(row);
    });
}


// -------------------------------------------------------
// HELPER FUNCTIONS
// -------------------------------------------------------

function extractDomain(email) {
    var match = email.match(/@([^@\s]+)$/);
    return match ? match[1].toLowerCase() : null;
}

function showError(msg) {
    var box       = document.getElementById("error-box");
    box.textContent = "Error: " + msg;
    box.classList.add("visible");
}

function hideError() {
    document.getElementById("error-box").classList.remove("visible");
}

function escapeHtml(str) {
    return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

var toastTimer = null;
function showToast(msg) {
    var toast       = document.getElementById("toast");
    toast.textContent = msg;
    toast.classList.add("show");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function() { toast.classList.remove("show"); }, 2500);
}