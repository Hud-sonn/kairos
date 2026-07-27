# KAIROS — MVP.md

**Repo:** `kairos`
**Author:** Hiro Hudson (Solus Ren)
**Brand family:** Solus (no surname)
**Platform:** Linux (X11) desktop only
**Status:** Build starting. UI/frontend work is paused — see Non-Goals.

---

## 1. What This Is

Kairos is an OS-level voice assistant for Linux built to feel alive, not turn-based. It doesn't wait for the user to finish talking before it starts thinking, it can be interrupted mid-response without finishing a scripted line, and it tries to judge when the user is actually done talking — not just when they've been quiet for a fixed number of milliseconds.

Name origin: *kairos* (καιρός), Greek for "the right/opportune moment."

---

## 2. Non-Goals (this phase)

- **No UI/frontend work right now.** Design direction (orb-based state visualization) is settled conceptually but not being built yet. Backend/systems come first. `ui/` folder exists as a placeholder only.
- No Windows support. Linux/X11 only.
- No local reasoning model. API-brain only (BYO key). Local reasoning is a future phase.
- No video-call screen-hiding (X11 has no OS-level equivalent to Windows' `SetWindowDisplayAffinity`). Coarse mitigation only: suspend screen-reading when a known call app process is detected.
- No mobile version of Kairos itself. SolusArc inherits the turn-taking philosophy separately, within Android's real constraints.
- Not a KeyShield feature. Fully separate project, separate repo.

---

## 3. Full Feature Set (v1)

### 3.1 Voice Pipeline

Full-duplex. Target: "feels alive," not perfect endpointing.

- **VAD:** Silero VAD — local, always listening, cheap.
- **STT:** user-selectable — local (faster-whisper) or API (default: Groq Whisper). Config-driven, not hardcoded.
- **Endpoint classifier:** fires at natural pause points only — punctuation-like breaks, short silence blips (~200-300ms), or every N new characters, whichever comes first. NOT on every word.
- **Speculative reasoning:** fires when classifier confidence is high the user is "probably done." Brain starts drafting before user fully stops. Discarded/updated if user keeps talking. Aggressiveness threshold is tunable, not fixed.
- **TTS:** Coqui/XTTS — local, open source, supports voice cloning for a custom voice.
- **Barge-in:** full duplex — STT/VAD stay live during TTS playback. Any user speech cuts output immediately, no finishing the line.

**Layered silence handling:**

| Silence duration | Classifier confidence | Behavior |
|---|---|---|
| < ~1s | — | Nothing. Normal speech rhythm. |
| ~1.5–2.5s | Low | Light nudge — small local/scripted cue, not a full brain call |
| ~4–5s+ | Still unresolved | Explicit check-in: "you good, go on?" |

### 3.2 Reasoning ("The Brain")

- User-selectable, BYO API key, switchable anytime.
- Supported: Groq, Gemini, OpenRouter, GPT-5.4 (space reserved), others as configured.
- Independent from voice/STT selection — reasoning model choice and voice model choice are separate settings.
- Screen-reading enabled when permission granted, feeds directly into reasoning context.

### 3.3 Memory — Three Layers

| Layer | Solves | Tech |
|---|---|---|
| Own chat memory | "What was said" | Standard session persistence |
| Graphiti (on FalkorDB) | "What's true/known" — temporal, structured facts | Graphiti framework + FalkorDB backend (chosen over Neo4j for RAM weight) |
| Obsidian | "Where it's written for the user to see" | Existing markdown vault if configured; falls back to Graphiti's own store if not |

**Graphify** (separate, complementary): builds a queryable knowledge graph of a *codebase* (via tree-sitter), used when Kairos is actively helping with a dev project. Not part of personal memory — project-context only, invoked on demand.

**Fallback if FalkorDB proves too heavy:** plain SQLite + lightweight local embeddings. Loses temporal reasoning, zero background service overhead.

### 3.4 OS Control

- Platform: X11 (scriptable — xdotool, wmctrl).
- Capability tier: full control — clicks, typing, form-filling, window management.
- **Permission system is mandatory, not optional.** Every action outside a pre-approved "safe" category requires confirmation before firing. No silent full-control actions in v1.
- Screen-reading grounds OS-control decisions in what's actually on screen.

### 3.5 Activation

- Startup: user choice — auto-start on boot, or manual start.
- Wake (once active): by name ("Kairos") or clap-detection (audio transient detector).

### 3.6 UI/Frontend (design settled, build deferred)

- Visual language: orb-based state representation (idle/listening/thinking/speaking), replacing earlier pill-bar concept.
- Palette: burnt ember-gold `#c4a35a` / bright ember `#e0bc73`, bone `#e8e0d5`, grey `#8a8681`, near-black base.
- Typography: Space Grotesk (UI), JetBrains Mono (system/transcript text).
- Form factor: compact always-present indicator + expandable full dashboard (memory browser, transcript, action log, settings).
- **This section is reference only for when UI work resumes — do not build against it yet.**

---

## 4. Tech Stack

- **Language:** Python (voice pipeline, brain, memory, OS control glue) — matches ecosystem for Silero/faster-whisper/Coqui/Graphiti
- **VAD:** Silero VAD
- **STT:** faster-whisper (local) or Groq Whisper API (default)
- **TTS:** Coqui/XTTS
- **Reasoning:** Groq / Gemini / OpenRouter / GPT-5.4 — router pattern, BYO key
- **Memory:** Graphiti + FalkorDB (Redis-based), Obsidian (markdown), Graphify (codebase graphs, on-demand)
- **OS control:** xdotool, wmctrl
- **Config:** YAML-based local config file

---

## 5. Build Sequencing

1. **Phase 1 — Skeleton (current phase):** Project structure, config/settings system, basic VAD→STT→TTS pipeline wired end-to-end (rough is fine). No OS control, no memory, no classifier tuning yet.
2. **Phase 2 — Turn-taking polish:** Endpoint classifier tuning, speculative reasoning + cancellation, barge-in. This is the "feels alive" bar — expect weeks of iteration against real usage, not a fixed deadline.
3. **Phase 3 — Screen awareness + OS control:** Permission system hardened first, then click/type control gated behind it. Adversarial-test against real workflows before trusting it.
4. **Phase 4 — Memory layer:** Graphiti/FalkorDB + Obsidian integration, Graphify hookup for dev-project context.
5. **Phase 5 — UI:** Orb-based compact indicator → full dashboard, onboarding, permission UI. Picks up the paused design work.

Reasoning models, voice pipeline components, and memory layers are designed to be swappable throughout — nothing here is a one-way door.

---

## 6. Open Items / Deferred

- Video-call screen-hiding on X11 — no clean solution exists, coarse mitigation only.
- Local reasoning model support — explicitly deferred.
- Windows support — explicitly deferred.
- Exact speculative-call aggressiveness threshold — tune once real usage data exists.
- Exact endpoint classifier N-character/pause trigger values — tune once real usage data exists.
- UI build — paused, resumes in Phase 5.

---

## 7. Hardware Constraint (context for all decisions)

Toshiba T350 — Intel i5 M480, ~5.7GB RAM, HDD, Linux Mint KDE Plasma, no GPU. Every dependency choice in this doc (FalkorDB over Neo4j, XTTS as local TTS, API-first STT/reasoning) is shaped by this constraint. Flag any new dependency that risks breaking it before adding.
