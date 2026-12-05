// app.js - Client-side inference and dynamic UI updates

document.addEventListener("DOMContentLoaded", () => {
  // 1. Theme Management (Light / Dark)
  const themeToggle = document.getElementById("themeToggle");
  const themeIcon = document.getElementById("themeIcon");
  const htmlEl = document.documentElement;

  const currentTheme = localStorage.getItem("credit_app_theme") ||
    (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");

  function applyTheme(theme) {
    htmlEl.setAttribute("data-theme", theme);
    themeIcon.textContent = theme === "dark" ? "☀️" : "🌙";
    localStorage.setItem("credit_app_theme", theme);
  }

  applyTheme(currentTheme);

  themeToggle.addEventListener("click", () => {
    const nextTheme = htmlEl.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(nextTheme);
  });

  // 2. Form & Controls
  const form = document.getElementById("scoringForm");
  const errorAlert = document.getElementById("errorAlert");
  const btnSubmit = document.getElementById("btnSubmit");
  const btnText = document.getElementById("btnText");
  const btnSpinner = document.getElementById("btnSpinner");

  // Result Elements
  const statusBadge = document.getElementById("statusBadge");
  const scoreValue = document.getElementById("scoreValue");
  const gaugeMeter = document.getElementById("gaugeMeter");
  const pdValue = document.getElementById("pdValue");
  const tierValue = document.getElementById("tierValue");
  const decisionBanner = document.getElementById("decisionBanner");
  const decisionText = document.getElementById("decisionText");
  const factorsList = document.getElementById("factorsList");

  // Preset Buttons
  const btnLowRisk = document.getElementById("btnLowRisk");
  const btnHighRisk = document.getElementById("btnHighRisk");

  const lowRiskPreset = {
    LIMIT_BAL: 200000, AGE: 42, SEX: 2, EDUCATION: 2, MARRIAGE: 1,
    PAY_1: -1, PAY_2: -1, PAY_3: -1, PAY_4: -1, PAY_5: -1, PAY_6: -1,
    BILL_AMT1: 15000, BILL_AMT2: 12000, BILL_AMT3: 14000, BILL_AMT4: 13000, BILL_AMT5: 16000, BILL_AMT6: 15000,
    PAY_AMT1: 12000, PAY_AMT2: 14000, PAY_AMT3: 13000, PAY_AMT4: 16000, PAY_AMT5: 15000, PAY_AMT6: 15000
  };

  const highRiskPreset = {
    LIMIT_BAL: 50000, AGE: 27, SEX: 1, EDUCATION: 3, MARRIAGE: 2,
    PAY_1: 3, PAY_2: 3, PAY_3: 2, PAY_4: 2, PAY_5: 2, PAY_6: 2,
    BILL_AMT1: 49000, BILL_AMT2: 48500, BILL_AMT3: 47800, BILL_AMT4: 46500, BILL_AMT5: 45900, BILL_AMT6: 44000,
    PAY_AMT1: 0, PAY_AMT2: 1500, PAY_AMT3: 0, PAY_AMT4: 0, PAY_AMT5: 1000, PAY_AMT6: 0
  };

  // Every field the API expects, in form order
  const FIELDS = [
    "LIMIT_BAL", "AGE", "SEX", "EDUCATION", "MARRIAGE",
    "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
  ];

  function populateForm(data) {
    for (const [key, val] of Object.entries(data)) {
      const input = document.getElementById(key);
      if (input) {
        input.value = val !== null ? val : "";
      }
    }
    errorAlert.classList.add("d-none");
  }

  btnLowRisk.addEventListener("click", () => populateForm(lowRiskPreset));
  btnHighRisk.addEventListener("click", () => populateForm(highRiskPreset));

  // 3. Score Gauge Animation (Arc circumference ~ 251.3)
  const TOTAL_ARC = 251.3;

  function updateGauge(score, tier) {
    // Clamp score between 300 and 850
    const clamped = Math.max(300, Math.min(850, score));
    const fraction = (clamped - 300) / (850 - 300);
    const offset = TOTAL_ARC * (1 - fraction);

    gaugeMeter.style.strokeDashoffset = offset;

    if (tier === "Low Risk") {
      gaugeMeter.style.stroke = "var(--success-color)";
    } else if (tier === "Moderate Risk") {
      gaugeMeter.style.stroke = "var(--warning-color)";
    } else {
      gaugeMeter.style.stroke = "var(--danger-color)";
    }
  }

  // 4. Submit & Prediction Call
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    errorAlert.classList.add("d-none");
    errorAlert.textContent = "";

    // Read form values (empty box -> null so the server reports it as missing)
    const payload = {};
    FIELDS.forEach((id) => {
      const raw = document.getElementById(id).value.trim();
      payload[id] = raw === "" ? null : Number(raw);
    });

    // UI Loading state
    btnSubmit.disabled = true;
    btnSpinner.classList.remove("d-none");
    btnText.textContent = "Calculating Default Risk...";

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify(payload)
      });

      const data = await response.json();

      if (!response.ok) {
        const errorMsg = data.messages ? data.messages.join("<br>") : (data.error || "Prediction request failed.");
        errorAlert.innerHTML = errorMsg;
        errorAlert.classList.remove("d-none");
        return;
      }

      // Render Result Card
      scoreValue.textContent = data.credit_score;
      pdValue.textContent = data.probability_of_default_pct;
      tierValue.textContent = data.risk_tier;

      // Update Gauge
      updateGauge(data.credit_score, data.risk_tier);

      // Status Badge
      statusBadge.className = "status-badge";
      decisionBanner.className = "decision-banner";

      if (data.risk_tier === "Low Risk") {
        statusBadge.classList.add("badge-low-risk");
        statusBadge.textContent = "Low Risk (Approved)";
        decisionBanner.classList.add("banner-success");
      } else if (data.risk_tier === "Moderate Risk") {
        statusBadge.classList.add("badge-moderate-risk");
        statusBadge.textContent = "Moderate Risk (Conditional)";
        decisionBanner.classList.add("banner-warning");
      } else {
        statusBadge.classList.add("badge-high-risk");
        statusBadge.textContent = "High Risk (Declined)";
        decisionBanner.classList.add("banner-danger");
      }

      decisionText.textContent = data.decision;

      // Render Factors
      factorsList.innerHTML = "";
      if (data.factors && data.factors.length > 0) {
        data.factors.forEach((f) => {
          const li = document.createElement("li");
          li.textContent = f;
          factorsList.appendChild(li);
        });
      } else {
        const li = document.createElement("li");
        li.textContent = "None (Standard financial profile)";
        factorsList.appendChild(li);
      }

    } catch (err) {
      errorAlert.textContent = "Network error connecting to /predict endpoint: " + err.message;
      errorAlert.classList.remove("d-none");
    } finally {
      btnSubmit.disabled = false;
      btnSpinner.classList.add("d-none");
      btnText.textContent = "Evaluate Creditworthiness";
    }
  });

  // Automatically trigger low-risk evaluation on load so UI is populated
  populateForm(lowRiskPreset);
});
