# ISO 14971 Risk Analysis — OptiscanAI Clinical Screening Platform

## Document Control

| Field | Value |
|-------|-------|
| Product | OptiscanAI Clinical Screening Platform v3.0.0 |
| Standard | ISO 14971:2019 — Application of risk management to medical devices |
| Classification | IEC 62304 Class B (non-serious injury potential with mitigation) |
| Date | 2026-12-31 |
| Status | Draft — Pending MoH Technical Review |

---

## 1. Intended Use

AI-assisted screening tool for multi-label retinal disease detection from fundus photographs. Operated by trained Community Health Workers (CHWs) in primary healthcare settings in Uganda. **Not a diagnostic device** — all positive findings require confirmation by a qualified ophthalmologist.

### 1.1 Intended Users
- Community Health Workers (CHWs) with basic training (5-day curriculum)
- Clinical officers at primary care facilities
- Ophthalmologists (for result review and confirmation)

### 1.2 Intended Environment
- Primary healthcare centres in rural Uganda
- Intermittent or no internet connectivity (offline-first design)
- Mid-range Android devices (4GB RAM minimum)
- Variable lighting conditions (clinic fluorescent, outdoor, dim indoor)

---

## 2. Hazard Identification

| ID | Hazard | Hazardous Situation | Harm |
|----|--------|---------------------|------|
| H-01 | False negative (missed disease) | Patient with sight-threatening DR not referred | Delayed treatment, potential vision loss |
| H-02 | False positive (over-referral) | Healthy patient referred unnecessarily | Unnecessary anxiety, wasted resources, loss of trust |
| H-03 | Fundus gate failure | Non-fundus image accepted for inference | Incorrect screening result |
| H-04 | Offline data loss | Prediction audit trail corrupted or lost | Regulatory non-compliance, untraceable decisions |
| H-05 | Model drift | Performance degrades on new population data | Systematic misclassification |
| H-06 | Wrong patient association | Results linked to incorrect patient ID | Treatment given to wrong person |
| H-07 | Consent violation | Patient data processed without valid consent | PDP Act 2019 violation |
| H-08 | Adversarial input | Manipulated image bypasses gate | Arbitrary classification output |
| H-09 | Device degradation | Low-quality phone camera produces poor images | Reduced gate/model accuracy |
| H-10 | Language miscommunication | Luganda clinical terms mistranslated | CHW takes wrong action |
| H-11 | Connectivity-dependent failure | System fails silently when offline | CHW believes screening unavailable |
| H-12 | Referral not completed | Referral generated but patient does not attend | Disease progression without treatment |
| H-13 | Local LLM/RAG hallucination or stale guideline | Grounding failure produces unsupported clinical narrative or mismatched guideline | Misinformed clinician action |
| H-14 | Local ASR/TTS error or priming bias | `ggml-base-q5_1` mis-transcribes accent, `_CLINICAL_INITIAL_PROMPT` primes disease terms, or TTS silently fails | Incorrect history capture or missed spoken alert |

---

## 3. Risk Estimation & Evaluation

| ID | Severity | Probability | Risk Level | Acceptable? |
|----|----------|-------------|------------|-------------|
| H-01 | Serious | Occasional | HIGH | No — requires mitigation |
| H-02 | Minor | Probable | MEDIUM | Acceptable with monitoring |
| H-03 | Moderate | Remote | LOW | Acceptable |
| H-04 | Moderate | Remote | LOW | Acceptable |
| H-05 | Serious | Occasional | HIGH | No — requires mitigation |
| H-06 | Serious | Remote | MEDIUM | Acceptable with controls |
| H-07 | Moderate | Occasional | MEDIUM | Acceptable with controls |
| H-08 | Moderate | Improbable | LOW | Acceptable |
| H-09 | Moderate | Occasional | MEDIUM | Acceptable with controls |
| H-10 | Moderate | Remote | LOW | Acceptable |
| H-11 | Minor | Occasional | LOW | Acceptable |
| H-12 | Serious | Probable | HIGH | No — requires mitigation |
| H-13 | Moderate | Occasional | MEDIUM | Acceptable with controls |
| H-14 | Moderate | Occasional | MEDIUM | Acceptable with controls |

---

## 4. Risk Control Measures

### H-01: False Negative (Missed Disease) — HIGH RISK
| Control | Implementation | Verification |
|---------|---------------|-------------|
| Per-class precision-floor thresholds (min 0.10) | `src/models/retinal_foundation_hybrid_v2.py` — threshold optimization | Validated in `tests/test_hybrid_v2.py` |
| Test-Time Augmentation (6 views) | `predict_with_tta()` in teacher model | Reduces false negatives by averaging |
| Mandatory human review for uncertain cases | Human-in-the-loop review queue | `backend/app/routers/review.py` |
| "AI-assisted screening — confirm with ophthalmologist" disclaimer | Displayed on all results + referral letters | UI + `referral_letter.py` |
| Continuous performance monitoring | Drift detection (PSI + KS test) | `backend/app/core/drift_detector.py` |

### H-05: Model Drift — HIGH RISK
| Control | Implementation | Verification |
|---------|---------------|-------------|
| Automated drift detection | PSI + KS test on prediction distributions | `drift_detector.py`, runs every 100 predictions (`config.py:67`) |
| Active learning loop | Low-confidence samples flagged for expert review | `active_learning.py` |
| Federated learning updates | Privacy-preserving model improvement from clinic data | `federated_client.py` (FlowerLoRAClient) |
| Quarterly re-validation | Scheduled clinical validation on held-out set | Post-market plan in MoH submission |

### H-12: Referral Not Completed — HIGH RISK
| Control | Implementation | Verification |
|---------|---------------|-------------|
| SMS referral notification | Sent to patient + facility | `africastalking/sms.py` |
| DHIS2 referral tracking | Referral event in national system | `dhis2/client.py` |
| Mobile money transport support | Payment for transport to referral facility | `mobile_money/client.py` |
| Referral completion rate monitoring | Tracked in DHIS2 aggregate reporting | Target: >= 60% completion |

### H-13: Local LLM/RAG Hallucination or Stale Guideline — MEDIUM RISK
| Control | Implementation | Verification |
|---------|---------------|-------------|
| Grounding guardrail + priority preservation | `src/narrator/guided_narrator.py` (`ClinicalGuardrailEngine`) | `tests/test_local_gguf_and_hardening.py` (`test_guardrail_grounding_and_priority_preservation`) |
| Circuit breaker + deterministic fallback | `src/agents/llm.py`, `src/serving/circuit_breaker.py` | `tests/test_local_gguf_and_hardening.py` (`test_llm_circuit_breaker_opens_and_short_circuits`) |
| Offline bundle path-traversal guard | `backend/app/offline_bundle.py` | `tests/test_local_gguf_and_hardening.py` (`test_offline_bundle_blocks_path_traversal`) |

### H-14: Local ASR/TTS Error or Priming Bias — MEDIUM RISK
| Control | Implementation | Verification |
|---------|---------------|-------------|
| Loud TTS failure (`502`/`503`, no silent HTTP `200`) | `backend/app/routers/voice.py`, `backend/app/core/tts_engine.py` | `tests/test_local_voice.py` (`test_voice_synthesize_returns_502_when_tts_produces_empty_pcm`) |
| English-only prompt scoping + text log review | `backend/app/core/asr_engine.py` (`_CLINICAL_INITIAL_PROMPT`), `frontend/src/components/VoiceFirstChat.tsx` | `tests/test_local_voice.py` (`test_asr_whisper_cpp_backend_respects_locale`) |
| Mandatory clinician review + audio stop on patient switch | `frontend/src/components/review-page.tsx`, `results-panel.tsx`, `clinical-narrative-panel.tsx` | `frontend` build + manual assistive review tracked in `docs/31-standards-and-traceability.md` |

---

## 5. Residual Risk Assessment

After all controls are applied:

| ID | Residual Risk | Acceptable? |
|----|--------------|-------------|
| H-01 | LOW (precision floors + human review + disclaimer) | Yes |
| H-05 | LOW (drift detection + federated updates + quarterly review) | Yes |
| H-12 | MEDIUM (SMS + DHIS2 + mobile money, but patient compliance variable) | Yes, with monitoring |
| H-13 | LOW (grounding guardrail + circuit breaker + deterministic fallback + path-traversal guard) | Yes |
| H-14 | LOW (loud `502`/`503` TTS errors + English-only prompt scoping + text log review + mandatory clinician review) | Yes |

**Overall residual risk (for mitigated hazards H-01, H-05, H-12, H-13, H-14): ACCEPTABLE** — Remaining hazard control tables (H-02–H-04, H-06–H-11), acceptability matrix, and MoH technical sign-off remain pending prior to clinical deployment.

---

## 6. Post-Market Surveillance Plan

1. **Continuous monitoring**: Drift detection on every 100th prediction
2. **Quarterly clinical review**: Re-validate on held-out Ugandan fundus images
3. **Bias audit**: Monthly automated audit across device/lighting/geographic subgroups
4. **Incident reporting**: Automated alerts when F1 drops >5% from baseline
5. **User feedback**: CHW satisfaction surveys at pilot sites
6. **Regulatory updates**: Annual review against evolving Uganda NDA and MoH guidelines
