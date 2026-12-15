const API = {
  metrics: "/api/metrics",
  retrain: "/api/model/retrain",
  predict: "/api/predict",
  predictions: "/api/predictions",
  datasetSummary: "/api/dataset/summary",
  actuals: (id) => `/api/predictions/${id}/actuals`,
};

const els = {
  headerModelText: document.getElementById("header-model-text"),
  retrainBtn: document.getElementById("retrain-btn"),
  kpiKgSaved: document.getElementById("kpi-kg-saved"),
  kpiMealsSaved: document.getElementById("kpi-meals-saved"),
  kpiCostSaved: document.getElementById("kpi-cost-saved"),
  kpiForecastsCount: document.getElementById("kpi-forecasts-count"),
  kpiLiveMae: document.getElementById("kpi-live-mae"),
  kpiActualsCount: document.getElementById("kpi-actuals-count"),
  kpiDatasetWaste: document.getElementById("kpi-dataset-waste"),
  kpiDatasetRange: document.getElementById("kpi-dataset-range"),
  forecastForm: document.getElementById("forecast-form"),
  predictBtn: document.getElementById("predict-btn"),
  predictionDate: document.getElementById("prediction_date"),
  weekdayPreview: document.getElementById("weekday-preview"),
  forecastError: document.getElementById("forecast-error"),
  forecastResult: document.getElementById("forecast-result"),
  resultModelBadge: document.getElementById("result-model-badge"),
  resultMetaText: document.getElementById("result-meta-text"),
  resPredictedDemand: document.getElementById("res-predicted-demand"),
  resRecommendedPrep: document.getElementById("res-recommended-prep"),
  resBaselinePrep: document.getElementById("res-baseline-prep"),
  resSavingsSummary: document.getElementById("res-savings-summary"),
  barPredicted: document.getElementById("bar-predicted"),
  barRecommended: document.getElementById("bar-recommended"),
  barBaseline: document.getElementById("bar-baseline"),
  barPredictedNum: document.getElementById("bar-predicted-num"),
  barRecommendedNum: document.getElementById("bar-recommended-num"),
  barBaselineNum: document.getElementById("bar-baseline-num"),
  evalSplitSummary: document.getElementById("eval-split-summary"),
  modelComparisonBody: document.getElementById("model-comparison-body"),
  featureImportanceList: document.getElementById("feature-importance-list"),
  datasetBreakdownList: document.getElementById("dataset-breakdown-list"),
  historyMealFilter: document.getElementById("history-meal-filter"),
  predictionsTableBody: document.getElementById("predictions-table-body"),
  actualsModal: document.getElementById("actuals-modal"),
  modalContext: document.getElementById("modal-context"),
  modalPredictionId: document.getElementById("modal-prediction-id"),
  actualConsumedInput: document.getElementById("actual_consumed_qty"),
  actualPreparedInput: document.getElementById("actual_prepared_qty"),
  actualsForm: document.getElementById("actuals-form"),
  modalError: document.getElementById("modal-error"),
  closeModalBtn: document.getElementById("close-modal-btn"),
  cancelModalBtn: document.getElementById("cancel-modal-btn"),
  toast: document.getElementById("toast"),
};

function showToast(message) {
  els.toast.textContent = message;
  els.toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => els.toast.classList.add("hidden"), 3500);
}

function formatErrorDetail(payload, fallback) {
  if (!payload) return fallback;
  if (typeof payload.detail === "string") return payload.detail;
  if (Array.isArray(payload.detail) && payload.detail.length > 0) {
    return payload.detail
      .map((err) => `${(err.loc || []).slice(-1)[0] || "field"}: ${err.msg}`)
      .join(" | ");
  }
  return fallback;
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(formatErrorDetail(data, `Request failed (${response.status})`));
  }
  return data;
}

function updateWeekdayHint() {
  const val = els.predictionDate.value;
  if (!val) {
    els.weekdayPreview.textContent = "Weekday: —";
    return;
  }
  const [y, m, d] = val.split("-").map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d));
  const weekday = dt.toLocaleDateString("en-US", { weekday: "long", timeZone: "UTC" });
  els.weekdayPreview.textContent = `Weekday: ${weekday}`;
}

function renderMetrics(data) {
  const winner = data.candidates.find((c) => c.is_winner) || data.candidates[0];
  els.headerModelText.textContent = `${data.active_model} · R² ${winner.r2.toFixed(3)} · MAE ${winner.mae.toFixed(1)}`;
  els.evalSplitSummary.textContent = `Train: ${data.train_rows} rows | Holdout Test: ${data.test_rows} rows | Cleaned: ${data.preprocessing.rows_clean}/${data.preprocessing.rows_raw}`;

  els.modelComparisonBody.innerHTML = data.candidates
    .map(
      (c) => `
      <tr>
        <td><strong>${c.model_name}</strong></td>
        <td>${c.mae.toFixed(2)}</td>
        <td>${c.rmse.toFixed(2)}</td>
        <td>${c.r2.toFixed(4)}</td>
        <td>
          ${
            c.is_winner
              ? '<span class="badge badge-success">Active Winner</span>'
              : '<span class="badge badge-muted">Candidate</span>'
          }
        </td>
      </tr>`
    )
    .join("");

  const maxImp = Math.max(...data.feature_importances.map((f) => f.importance), 0.01);
  els.featureImportanceList.innerHTML = data.feature_importances
    .slice(0, 6)
    .map((item) => {
      const pct = Math.min(100, (item.importance / maxImp) * 100);
      return `
        <div class="importance-item">
          <span title="${item.feature}">${item.feature}</span>
          <div class="bar-track">
            <div class="bar-fill fill-green" style="width: ${pct.toFixed(1)}%"></div>
          </div>
          <span class="bar-num">${(item.importance * 100).toFixed(1)}%</span>
        </div>`;
    })
    .join("");
}

function renderDatasetSummary(data) {
  els.kpiDatasetWaste.textContent = `${data.overall_waste_rate_pct.toFixed(1)}%`;
  els.kpiDatasetRange.textContent = `${data.total_records} records (${data.date_start} → ${data.date_end})`;

  els.datasetBreakdownList.innerHTML = data.meal_breakdown
    .map(
      (m) => `
      <div class="breakdown-card">
        <strong>${m.meal_type}</strong>
        <div class="muted">Avg Consumed: ${m.avg_consumed} / Prep: ${m.avg_prepared}</div>
        <div>Waste Rate: <span class="accent-amber">${m.waste_rate_pct.toFixed(1)}%</span> (${m.avg_wasted} meals/day)</div>
      </div>`
    )
    .join("");
}

function renderForecastResult(entry) {
  els.forecastResult.classList.remove("hidden");
  els.resultModelBadge.textContent = entry.model_used;
  els.resultMetaText.textContent = `${entry.prediction_date} (${entry.weekday}) · ${entry.meal_type.toUpperCase()} · +${entry.safety_buffer_pct}% buffer`;

  els.resPredictedDemand.textContent = `${entry.predicted_demand} meals`;
  els.resRecommendedPrep.textContent = `${entry.recommended_prep_qty} meals`;
  els.resBaselinePrep.textContent = `${entry.baseline_prep_qty} meals`;
  els.resSavingsSummary.textContent = `${entry.estimated_waste_saved_meals} meals (${entry.estimated_waste_saved_kg.toFixed(1)} kg · $${entry.estimated_cost_saved.toFixed(2)})`;

  const maxVal = Math.max(entry.predicted_demand, entry.recommended_prep_qty, entry.baseline_prep_qty, 1);
  els.barPredicted.style.width = `${(entry.predicted_demand / maxVal) * 100}%`;
  els.barRecommended.style.width = `${(entry.recommended_prep_qty / maxVal) * 100}%`;
  els.barBaseline.style.width = `${(entry.baseline_prep_qty / maxVal) * 100}%`;

  els.barPredictedNum.textContent = entry.predicted_demand;
  els.barRecommendedNum.textContent = entry.recommended_prep_qty;
  els.barBaselineNum.textContent = entry.baseline_prep_qty;
}

function renderPredictions(data) {
  const { summary, items } = data;
  els.kpiKgSaved.textContent = `${summary.total_waste_saved_kg.toFixed(1)} kg`;
  els.kpiMealsSaved.textContent = `${summary.total_waste_saved_meals} meals saved vs baseline`;
  els.kpiCostSaved.textContent = `$${summary.total_cost_saved_usd.toFixed(2)}`;
  els.kpiForecastsCount.textContent = `${summary.total_forecasts} forecasts logged`;
  els.kpiLiveMae.textContent =
    summary.avg_abs_prediction_error_meals !== null
      ? `${summary.avg_abs_prediction_error_meals.toFixed(1)} meals`
      : "—";
  els.kpiActualsCount.textContent = `${summary.actuals_logged_count} actuals recorded`;

  if (!items.length) {
    els.predictionsTableBody.innerHTML =
      '<tr><td colspan="9" class="muted">No forecasts logged yet for this filter.</td></tr>';
    return;
  }

  els.predictionsTableBody.innerHTML = items
    .map((row) => {
      const tags = [
        `${row.temperature_c}°C`,
        row.is_rainy ? "Rain" : "Dry",
        row.is_holiday ? "Holiday" : null,
        row.campus_event !== "none" ? row.campus_event.replace("_", " ") : null,
      ]
        .filter(Boolean)
        .join(" · ");

      const actualText =
        row.actual_consumed_qty !== null ? `${row.actual_consumed_qty} meals` : '<span class="muted">Pending</span>';

      let errorBadge = '<span class="muted">—</span>';
      if (row.prediction_error !== null) {
        const sign = row.prediction_error > 0 ? "+" : "";
        const cls = Math.abs(row.prediction_error) <= 30 ? "badge-success" : "badge-warn";
        errorBadge = `<span class="badge ${cls}">${sign}${row.prediction_error}</span>`;
      }

      return `
        <tr>
          <td>${row.prediction_date}<br><small class="muted">${row.weekday}</small></td>
          <td style="text-transform:capitalize"><strong>${row.meal_type}</strong></td>
          <td><small class="muted">${tags}</small></td>
          <td>${row.predicted_demand}</td>
          <td><strong>${row.recommended_prep_qty}</strong></td>
          <td>${actualText}</td>
          <td>${errorBadge}</td>
          <td>${row.estimated_waste_saved_kg.toFixed(1)} kg<br><small class="muted">$${row.estimated_cost_saved.toFixed(2)}</small></td>
          <td>
            <button
              type="button"
              class="btn btn-secondary btn-sm log-actuals-btn"
              data-id="${row.id}"
              data-date="${row.prediction_date}"
              data-meal="${row.meal_type}"
              data-predicted="${row.predicted_demand}"
              data-rec="${row.recommended_prep_qty}"
              data-actual="${row.actual_consumed_qty ?? ""}"
              data-prepared="${row.actual_prepared_qty ?? ""}"
            >
              ${row.actual_consumed_qty !== null ? "Edit Actuals" : "Log Actuals"}
            </button>
          </td>
        </tr>`;
    })
    .join("");
}

async function loadPredictions() {
  const mealFilter = els.historyMealFilter.value;
  const url = mealFilter ? `${API.predictions}?meal_type=${encodeURIComponent(mealFilter)}` : API.predictions;
  const data = await fetchJson(url);
  renderPredictions(data);
}

async function loadInitialDashboard() {
  try {
    const [metrics, summary, predictions] = await Promise.all([
      fetchJson(API.metrics),
      fetchJson(API.datasetSummary),
      fetchJson(API.predictions),
    ]);
    renderMetrics(metrics);
    renderDatasetSummary(summary);
    renderPredictions(predictions);
  } catch (err) {
    showToast(`Failed to load dashboard: ${err.message}`);
  }
}

els.predictionDate.addEventListener("change", updateWeekdayHint);
els.historyMealFilter.addEventListener("change", loadPredictions);

els.retrainBtn.addEventListener("click", async () => {
  els.retrainBtn.disabled = true;
  els.retrainBtn.textContent = "Retraining...";
  try {
    const metrics = await fetchJson(API.retrain, {
      method: "POST",
      body: JSON.stringify({ test_size: 0.2, random_state: 42 }),
    });
    renderMetrics(metrics);
    showToast(`Retrained models. Active winner: ${metrics.active_model}`);
  } catch (err) {
    showToast(`Retrain error: ${err.message}`);
  } finally {
    els.retrainBtn.disabled = false;
    els.retrainBtn.textContent = "Retrain Models";
  }
});

els.forecastForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  els.forecastError.classList.add("hidden");
  els.predictBtn.disabled = true;
  els.predictBtn.textContent = "Forecasting...";

  const baselineVal = document.getElementById("baseline_prep_qty").value.trim();
  const payload = {
    prediction_date: els.predictionDate.value,
    meal_type: document.getElementById("meal_type").value,
    is_holiday: document.getElementById("is_holiday").checked,
    temperature_c: Number(document.getElementById("temperature_c").value),
    is_rainy: document.getElementById("is_rainy").checked,
    campus_event: document.getElementById("campus_event").value,
    enrolled_students: Number(document.getElementById("enrolled_students").value),
    safety_buffer_pct: Number(document.getElementById("safety_buffer_pct").value),
    baseline_prep_qty: baselineVal ? Number(baselineVal) : null,
  };

  try {
    const entry = await fetchJson(API.predict, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    renderForecastResult(entry);
    await loadPredictions();
    showToast("Forecast saved to tracker.");
  } catch (err) {
    els.forecastError.textContent = err.message;
    els.forecastError.classList.remove("hidden");
  } finally {
    els.predictBtn.disabled = false;
    els.predictBtn.textContent = "Predict Demand & Prep Qty";
  }
});

els.predictionsTableBody.addEventListener("click", (e) => {
  const btn = e.target.closest(".log-actuals-btn");
  if (!btn) return;
  els.modalError.classList.add("hidden");
  els.modalPredictionId.value = btn.dataset.id;
  els.modalContext.textContent = `${btn.dataset.date} · ${btn.dataset.meal.toUpperCase()} (Predicted: ${btn.dataset.predicted}, Rec. Prep: ${btn.dataset.rec})`;
  els.actualConsumedInput.value = btn.dataset.actual || btn.dataset.predicted;
  els.actualPreparedInput.value = btn.dataset.prepared || "";
  els.actualsModal.classList.remove("hidden");
});

function closeModal() {
  els.actualsModal.classList.add("hidden");
}

els.closeModalBtn.addEventListener("click", closeModal);
els.cancelModalBtn.addEventListener("click", closeModal);

els.actualsForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  els.modalError.classList.add("hidden");
  const id = els.modalPredictionId.value;
  const prepVal = els.actualPreparedInput.value.trim();

  const payload = {
    actual_consumed_qty: Number(els.actualConsumedInput.value),
    actual_prepared_qty: prepVal ? Number(prepVal) : null,
  };

  try {
    await fetchJson(API.actuals(id), {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
    closeModal();
    await loadPredictions();
    showToast("Actual consumption logged and accuracy updated.");
  } catch (err) {
    els.modalError.textContent = err.message;
    els.modalError.classList.remove("hidden");
  }
});

// Initialize default service date to today
const today = new Date().toISOString().split("T")[0];
els.predictionDate.value = today;
updateWeekdayHint();
loadInitialDashboard();
