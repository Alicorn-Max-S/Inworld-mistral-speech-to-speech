// @ts-check
/**
 * ModelSettings — the model pickers in the Settings window.
 *
 * Five controls over three different mechanisms:
 *
 *   • Mistral model + thinking level, Inworld model — pure configuration, so
 *     they ride `session.update` and take effect on the next response with no
 *     reconnect. They travel in a vendor-namespaced `s2s` block because none of
 *     them are OpenAI Realtime fields.
 *   • Inworld voice — the same, but through the standard
 *     `session.audio.output.voice`; main.js already owns that select, this
 *     module only fills in the options.
 *   • Local STT preset — loads different weights into RAM, so it is NOT live:
 *     it goes to the server over `/api/stt-model` and only between
 *     conversations. The cards are disabled while a call is running.
 *
 * The STT cards' speed/accuracy bars are drawn from `/api/stt-models`, which
 * serves measured numbers; the fill percentages arrive pre-computed and the raw
 * RTFx / WER print next to every bar. A model nobody has benchmarked shows
 * "not measured" rather than a bar of made-up length — see
 * src/speech_to_speech/STT/model_registry.py.
 */

import { $, escHtml } from "./dom.js";

/** Inworld voices. Hardcoded because the List Voices endpoint was removed. */
export const INWORLD_VOICES = [
  "Alex", "Ashley", "Craig", "Deborah", "Dennis", "Dominus", "Edward", "Elizabeth",
  "Hades", "Heitor", "Julia", "Maitê", "Mark", "Olivia", "Pixie", "Priya",
  "Ronald", "Sarah", "Shaun", "Theodore", "Timothy", "Wendy",
];

/** Inworld models. The note carries the vendor's published full-stack P90
 *  latency, shown inline in the option so the trade-off is visible at the point
 *  of choosing — kept terse so it doesn't widen the select past the modal. */
export const INWORLD_MODELS = [
  { id: "inworld-tts-1.5-mini", label: "TTS 1.5 Mini", note: "1B · <130 ms · 15 langs" },
  { id: "inworld-tts-1.5-max", label: "TTS 1.5 Max", note: "8B · <250 ms · 15 langs" },
  { id: "inworld-tts-2", label: "TTS 2 (preview)", note: "<250 ms · 15 + 90 exp." },
];

const THINKING_LEVELS = [
  { id: "none", label: "Off (fastest)" },
  { id: "low", label: "Low" },
  { id: "medium", label: "Medium" },
  { id: "high", label: "High" },
];

export const DEFAULTS = {
  voice: "Ashley",
  ttsModel: "inworld-tts-1.5-mini",
  llmModel: "mistral-small-latest",
  reasoningEffort: "none",
  sttModel: "parakeet-tdt",
};

const KEYS = {
  llmModel: "s2s.model.llm",
  reasoningEffort: "s2s.model.reasoningEffort",
  ttsModel: "s2s.model.tts",
  sttModel: "s2s.model.stt",
};

/** @param {string} key @param {string} fallback */
function load(key, fallback) {
  try {
    return localStorage.getItem(key) || fallback;
  } catch {
    return fallback;
  }
}

/** @param {string} key @param {string} value */
function save(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* private mode — the picker still works, it just won't be remembered */
  }
}

/** Format a bar's numeric label, or say plainly that nobody has measured it. */
function figure(value, suffix) {
  return typeof value === "number" ? `${value}${suffix}` : "not measured";
}

export class ModelSettings {
  /**
   * @param {object} opts
   * @param {() => void} opts.onLiveChange Called when a live-applicable pick changes.
   */
  constructor({ onLiveChange }) {
    this._onLiveChange = onLiveChange;

    /** @type {HTMLSelectElement} */ this._llmModel = $("#llm-model");
    /** @type {HTMLElement} */ this._llmHint = $("#llm-model-hint");
    /** @type {HTMLSelectElement} */ this._reasoning = $("#reasoning-effort");
    /** @type {HTMLElement} */ this._reasoningHint = $("#reasoning-hint");
    /** @type {HTMLSelectElement} */ this._ttsModel = $("#tts-model");
    /** @type {HTMLSelectElement} */ this._voice = $("#voice");
    /** @type {HTMLElement} */ this._sttList = $("#stt-presets");
    /** @type {HTMLElement} */ this._sttHint = $("#stt-hint");

    this.llmModel = load(KEYS.llmModel, DEFAULTS.llmModel);
    this.reasoningEffort = load(KEYS.reasoningEffort, DEFAULTS.reasoningEffort);
    this.ttsModel = load(KEYS.ttsModel, DEFAULTS.ttsModel);
    this.sttModel = load(KEYS.sttModel, DEFAULTS.sttModel);

    /** @type {{id:string, name?:string, reasoning:boolean}[]} */
    this._llmCatalog = [];
    /** @type {any[]} */
    this._sttCatalog = [];
    /** Whether this deploy can switch STT at all (`/api/config` sttSwitch). */
    this._sttSwitchable = false;
    /** True while a conversation is live — STT loads are refused then. */
    this._conversationActive = false;
    this._sttBusy = false;

    this._fillStaticOptions();
    this._wire();
  }

  // ── setup ────────────────────────────────────────────────────────────────

  _fillStaticOptions() {
    this._voice.innerHTML = INWORLD_VOICES.map(
      (v) => `<option value="${escHtml(v)}">${escHtml(v)}</option>`,
    ).join("");

    this._ttsModel.innerHTML = INWORLD_MODELS.map(
      (m) => `<option value="${escHtml(m.id)}">${escHtml(m.label)} — ${escHtml(m.note)}</option>`,
    ).join("");
    this._ttsModel.value = this.ttsModel;
    if (!this._ttsModel.value) this._ttsModel.value = DEFAULTS.ttsModel;

    this._reasoning.innerHTML = THINKING_LEVELS.map(
      (t) => `<option value="${t.id}">${escHtml(t.label)}</option>`,
    ).join("");
    this._reasoning.value = this.reasoningEffort;

    // Something sensible before /api/mistral-models answers, so the control is
    // never an empty select.
    this._renderLlmOptions([{ id: this.llmModel, reasoning: true }]);
  }

  _wire() {
    this._llmModel.addEventListener("change", () => {
      this.llmModel = this._llmModel.value;
      save(KEYS.llmModel, this.llmModel);
      this._syncReasoningAvailability();
      this._onLiveChange();
    });
    this._reasoning.addEventListener("change", () => {
      this.reasoningEffort = this._reasoning.value;
      save(KEYS.reasoningEffort, this.reasoningEffort);
      this._onLiveChange();
    });
    this._ttsModel.addEventListener("change", () => {
      this.ttsModel = this._ttsModel.value;
      save(KEYS.ttsModel, this.ttsModel);
      this._onLiveChange();
    });
  }

  /** Fetch both catalogues. Failures degrade to the fallback lists, never throw. */
  async load(config = {}) {
    this._sttSwitchable = !!config.sttSwitch;
    await Promise.all([this._loadLlmModels(), this._loadSttModels()]);
  }

  async _loadLlmModels() {
    try {
      const res = await fetch("api/mistral-models");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      this._llmCatalog = Array.isArray(data.models) ? data.models : [];
      this._renderLlmOptions(this._llmCatalog);
      this._llmHint.textContent =
        data.source === "live"
          ? "Applies to the next reply — no need to reconnect."
          : "Showing a built-in list: the live model list could not be fetched.";
    } catch (err) {
      console.warn("[models] Mistral model list failed:", err);
      this._llmHint.textContent = "Showing a built-in list: the live model list could not be fetched.";
    }
    this._syncReasoningAvailability();
  }

  /** @param {{id:string, name?:string, reasoning?:boolean}[]} models */
  _renderLlmOptions(models) {
    const known = models.some((m) => m.id === this.llmModel);
    // Keep a stored pick the server no longer lists rather than silently
    // switching the user onto a different model behind their back.
    const options = known ? models : [...models, { id: this.llmModel, reasoning: true }];
    this._llmModel.innerHTML = options
      .map((m) => `<option value="${escHtml(m.id)}">${escHtml(m.name || m.id)}</option>`)
      .join("");
    this._llmModel.value = this.llmModel;
  }

  /** Grey the thinking control out when the chosen model has no adjustable one. */
  _syncReasoningAvailability() {
    const entry = this._llmCatalog.find((m) => m.id === this.llmModel);
    // Unknown model (fallback list, or one the API didn't return) → leave the
    // control usable; the backend validates and reports a clear error.
    const supported = !entry || entry.reasoning;
    this._reasoning.disabled = !supported;
    this._reasoningHint.textContent = supported
      ? "How long the model may think before answering. Off is fastest and the right default for voice."
      : `${this.llmModel} has no adjustable thinking level.`;
    if (!supported && this.reasoningEffort !== "none") {
      this.reasoningEffort = "none";
      this._reasoning.value = "none";
      save(KEYS.reasoningEffort, "none");
    }
  }

  async _loadSttModels() {
    try {
      const res = await fetch("api/stt-models");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (!data.available) {
        this._sttCatalog = [];
        this._renderStt();
        return;
      }
      const presets = new Set(data.presets || []);
      this._sttCatalog = (data.models || []).filter((m) => presets.has(m.id));
      if (!this._sttCatalog.some((m) => m.id === this.sttModel) && this._sttCatalog.length) {
        this.sttModel = this._sttCatalog[0].id;
      }
    } catch (err) {
      console.warn("[models] STT registry failed:", err);
      this._sttCatalog = [];
    }
    this._renderStt();
  }

  // ── STT presets ──────────────────────────────────────────────────────────

  _renderStt() {
    if (!this._sttCatalog.length) {
      this._sttList.innerHTML =
        '<p class="stt-empty">The model registry is unavailable, so the transcription presets can\'t be listed.</p>';
      this._sttHint.textContent = "";
      return;
    }

    this._sttList.innerHTML = this._sttCatalog.map((m) => this._sttCard(m)).join("");
    for (const el of this._sttList.querySelectorAll(".stt-card")) {
      el.addEventListener("click", () => this._selectStt(/** @type {HTMLElement} */ (el).dataset.model || ""));
    }
    this._syncSttAvailability();
  }

  /** @param {any} m */
  _sttCard(m) {
    const selected = m.id === this.sttModel;
    const params = m.params_m >= 1000 ? `${(m.params_m / 1000).toFixed(2)}B` : `${Math.round(m.params_m)}M`;
    const languages = m.languages === 1 ? "1 language" : `${m.languages} languages`;
    const measured = m.measured_on
      ? `measured on ${escHtml(m.measured_on)}`
      : "not benchmarked yet — run <code>make bench-stt</code>";

    return `
      <button type="button" class="stt-card${selected ? " selected" : ""}" data-model="${escHtml(m.id)}"
              aria-pressed="${selected}">
        <span class="stt-card-head">
          <span class="stt-card-name">${escHtml(m.label)}</span>
          <span class="stt-card-tag">${escHtml(m.preset || "")}</span>
        </span>
        <span class="stt-card-meta">${params} · ${languages} · ${escHtml(m.license)} · ${escHtml(m.streaming)} streaming</span>
        ${this._bar("Speed", m.bars?.speed, figure(m.rtfx, " RTFx"))}
        ${this._bar("Accuracy", m.bars?.accuracy, figure(m.wer, "% WER"))}
        <span class="stt-card-source">${measured}</span>
      </button>`;
  }

  /**
   * One bar. The width IS the ratio — half the throughput is half the bar — and
   * the raw number always prints beside it so nothing hides behind a rectangle.
   * @param {string} label @param {number|null|undefined} pct @param {string} value
   */
  _bar(label, pct, value) {
    const known = typeof pct === "number";
    return `
      <span class="stt-bar-row">
        <span class="stt-bar-label">${label}</span>
        <span class="stt-bar${known ? "" : " unmeasured"}">
          <span class="stt-bar-fill" style="width:${known ? pct : 0}%"></span>
        </span>
        <span class="stt-bar-value">${escHtml(value)}</span>
      </span>`;
  }

  /** @param {string} modelId */
  async _selectStt(modelId) {
    if (!modelId || modelId === this.sttModel || this._sttBusy) return;
    if (this._conversationActive || !this._sttSwitchable) return;

    this._sttBusy = true;
    this._syncSttAvailability();
    this._sttHint.textContent = `Loading ${modelId}… this takes a few seconds.`;

    try {
      const res = await fetch("api/stt-model", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: modelId }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || data.error || `HTTP ${res.status}`);
      this.sttModel = data.current || modelId;
      save(KEYS.sttModel, this.sttModel);
      this._sttBusy = false;
      this._renderStt();
      this._sttHint.textContent = "Loaded. It transcribes the next conversation.";
      return;
    } catch (err) {
      console.warn("[models] STT switch failed:", err);
      this._sttBusy = false;
      this._renderStt();
      this._sttHint.textContent = `Could not switch: ${err instanceof Error ? err.message : String(err)}`;
    }
  }

  /** Reflect why the cards are (or aren't) clickable right now. */
  _syncSttAvailability() {
    const locked = this._conversationActive || !this._sttSwitchable || this._sttBusy;
    this._sttList.classList.toggle("busy", this._sttBusy);
    for (const el of this._sttList.querySelectorAll(".stt-card")) {
      const card = /** @type {HTMLButtonElement} */ (el);
      card.disabled = locked;
    }
    if (this._sttBusy) return;
    if (!this._sttSwitchable) {
      this._sttHint.textContent =
        "This deploy has no pinned speech-to-speech server, so the transcription model can only be changed on the server itself.";
    } else if (this._conversationActive) {
      this._sttHint.textContent = "End the conversation to load a different transcription model.";
    } else {
      this._sttHint.textContent = "Loads a different model on the server — seconds, and only between conversations.";
    }
  }

  // ── public surface ───────────────────────────────────────────────────────

  /** @param {boolean} active */
  setConversationActive(active) {
    this._conversationActive = active;
    this._syncSttAvailability();
  }

  /** Re-assert the stored picks onto the controls (called when Settings opens). */
  syncUi() {
    this._llmModel.value = this.llmModel;
    this._reasoning.value = this.reasoningEffort;
    this._ttsModel.value = this.ttsModel;
    this._syncReasoningAvailability();
    this._syncSttAvailability();
  }

  /** Read the live-applicable picks back off the form. */
  readFromForm() {
    this.llmModel = this._llmModel.value || DEFAULTS.llmModel;
    this.reasoningEffort = this._reasoning.disabled ? "none" : this._reasoning.value || DEFAULTS.reasoningEffort;
    this.ttsModel = this._ttsModel.value || DEFAULTS.ttsModel;
    save(KEYS.llmModel, this.llmModel);
    save(KEYS.reasoningEffort, this.reasoningEffort);
    save(KEYS.ttsModel, this.ttsModel);
    return this.selection();
  }

  /** The `s2s` block sent in `session.update`. Voice rides the standard field. */
  selection() {
    return {
      llm_model: this.llmModel,
      reasoning_effort: this.reasoningEffort,
      tts_model: this.ttsModel,
    };
  }
}
