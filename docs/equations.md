# Equations and Scoring

This page is the math reference for the SAE Steering plugin. Each modality follows the same shape: **Input · Per-iteration weight · Composition · Code**. Every formula is paired with a short code snippet so the math and the implementation can be checked side by side.

**Notation rules used throughout this page.**

- Single-letter symbols ($w$, $\delta_c$, $\alpha$, $\beta$, $\gamma$, $\tau$, $\lambda$) are reserved for math.
- Multi-letter names that refer to *functions or fields* are typeset with `\mathrm{...}` (e.g. $\mathrm{score}(s, c)$, $\mathrm{cf}(i)$). This keeps `direction(s)` from being rendered as $d \cdot i \cdot r \cdot e \cdot c \cdot t \cdot \dots$
- Implementation identifiers — Python variable names, config keys, session keys, files — are rendered as `code`.
- Every numeric constant in a formula is either a **config key** (researcher-tunable; see the Appendix) or **hardcoded**. Inline math sections only use the symbol; the Appendix is the single source of truth for values and scopes.

**See also.**

- [`tech-docs.md` Section 6](tech-docs.md#6-steering-modalities-and-the-iteration-loop) — the iteration loop that consumes these weights.
- [`design-decisions.md` Section 6](design-decisions.md#6-text-steering-composition-is-a-configurable-mode-fr-09), [Section 7](design-decisions.md#7-nfr-12-text-steering-ambiguity-degrades-gracefully), [Section 8](design-decisions.md#8-reranking-strategy-as-a-typed-enum-fr-10--schema-and-dispatch-contract) — rationale for composition modes, the no-match fallback, and the reranking enum.
- [`formative-examples.md` Section 3](formative-examples.md#3-add-a-new-dataset), [Section 5](formative-examples.md#5-add-a-new-reranking-strategy) — how to add a new modality / a new reranking strategy.

## Contents

### Steering modalities

1. [Common framework](#1-common-framework)  
   The shared modality interface and cluster→neuron expansion.
2. [Sliders (FR-05/06)](#2-sliders-fr-0506)  
   Slider deltas, amplification, and per-iteration accumulation.
3. [Toggles (FR-07)](#3-toggles-fr-07)  
   Signed fixed-magnitude weights.
4. [Text steering (FR-09)](#4-text-steering-fr-09)  
   Segmentation, token/phrase scoring, top-K, and composition modes.
5. [Example-based steering (FR-08)](#5-example-based-steering-fr-08)  
   Mean activation over liked examples and top-K selection.
6. [Reset (FR-12)](#6-reset-fr-12)  
   Session clearing + audit contract.

### Base recommender and reranking

7. [ELSA seed re-weighting from likes](#7-elsa-seed-re-weighting-from-likes)  
   How likes bias the seed embedding.
8. [Final ranking — cross-strategy summary](#8-final-ranking--cross-strategy-summary)  
   How each strategy combines the three building blocks.
9. [Notation summary](#9-notation-summary)  
   Symbol table used across equations.
10. [Reranking strategies](#10-reranking-strategies-reranking_strategy-config-key)  
    `feature-conditioned`, `latent-perturbation`, `constrained-subset`.
11. [Latent share steering (`latent-share`)](#11-latent-share-steering-latent-share)  
    Concept-share edits of the user's SAE code, grounded text, and steering suggestions.
12. [Latent additive steering (`latent-additive`)](#12-latent-additive-steering-latent-additive)  
    The textbook additive edit $z' = z + \beta \sum_c v_c p_c$ of the user's SAE code, decoded like Section 11.
13. [Latent centroid steering (`latent-centroid`)](#13-latent-centroid-steering-latent-centroid)  
    A step of the user's ELSA representation along each concept's centroid difference.
14. [Text evidence T0–T2 (`text_evidence`)](#14-text-evidence-t0t2-text_evidence)  
15. [Latent encoder steering (`latent-encoder`)](#15-latent-encoder-steering-latent-encoder)  
    What a phrase is matched against: concept names, + metadata, + reviews of the supporting movies.

### Reference

- [Appendix: What is configurable](#appendix-what-is-configurable)  
  Config keys, defaults, and scopes.

## 1. Common framework

All four user-facing modalities in `server/plugins/steering/modalities/` implement the same strategy interface:

```16:22:server/plugins/steering/modalities/base.py
class SteeringModality:
    """Small strategy interface for one user-facing steering modality."""

    modality_id: str = ""

    def apply(self, data: Dict[str, Any], *, conf: dict, active_model: dict) -> SteeringResult:
        raise NotImplementedError
```

A `SteeringResult` is a triple `(features, adjustments, metadata)`. The `adjustments` field is a dictionary from cluster id to a real weight:

$$
\mathrm{adjustments} : c \mapsto w(c), \qquad w(c) \in [-1, 1].
$$

Semantics: $w(c) > 0$ means **boost** items whose neurons fire in cluster $c$; $w(c) < 0$ means **suppress** them.

### 1.1 Cluster-to-neuron expansion

The recommender ranks items by an inner product against a per-**neuron** profile, not a per-cluster one. The bridge is `expand_feature_adjustments`: each cluster-level value $\delta_c$ is fanned out to every neuron $n$ in that cluster's neuron set $M[c]$; overlapping clusters sum:

$$
\Delta_n \;=\; \sum_{c : n \in M[c]} \delta_c
$$

Adjustments with $|\delta_c| < 10^{-4}$ are dropped before the expansion.

```38:52:server/plugins/steering/recommendation/semantic_registry.py
def expand_feature_adjustments(raw_adjustments: dict, cluster_map: dict = None) -> dict:
    feature_adjustments = {}
    cluster_map = cluster_map or {}
    for key, val in (raw_adjustments or {}).items():
        delta = float(val)
        if abs(delta) < 0.0001:
            continue
        neuron_ids = cluster_map.get(key)
        if neuron_ids:
            for nid in neuron_ids:
                skey = str(nid)
                feature_adjustments[skey] = feature_adjustments.get(skey, 0.0) + delta
        else:
            feature_adjustments[key] = feature_adjustments.get(key, 0.0) + delta
    return feature_adjustments
```

### 1.2 How the expanded vector enters ranking

Each item $i$ has a row $f_i \in \mathbb{R}^n$ of SAE activations (where $n$ is the SAE feature count, e.g. $1024$ for `TopKSAE-1024`). The recommender builds a sparse profile $a \in \mathbb{R}^n$ with $a_n = \Delta_n$ (after expansion), and computes the SAE score as the inner product:

$$
\mathrm{sae}(i) \;=\; f_i^\top a.
$$

Implemented as a matrix-vector product over the whole catalogue:

```476:485:server/plugins/steering/recommendation/sae_recommender.py
        sae_scores = (
            torch.matmul(self.item_features, sae_profile)
            if has_adjustments
            else torch.zeros(n_items_total, device=device)
        )
```

The full final score (CF + genre + the strategy-specific SAE contribution + a small tiebreak term) is in [Section 8](#8-final-ranking--cross-strategy-summary) and [Section 10](#10-reranking-strategies-reranking_strategy-config-key); the per-modality sections below cover only how each modality produces its slice of $\delta_c$.

## 2. Sliders (FR-05/06)

#### Input

The UI sends a dictionary $\mathrm{raw}: c \mapsto \delta_c \in [-1, 1]$, one slider per visible cluster.

#### Per-iteration weight

`SliderSteering` multiplies each non-trivial value by a fixed amplification $\alpha = 2.0$ (`SLIDER_AMPLIFICATION`, hardcoded):

$$
w_{\mathrm{slider}}(c) \;=\; \alpha \cdot \delta_c, \qquad |\delta_c| > 10^{-3}.
$$

Values with $|\delta_c| \le 10^{-3}$ are discarded.

```16:28:server/plugins/steering/modalities/sliders.py
class SliderSteering(SteeringModality):
    modality_id = Modalities.SLIDERS

    def apply(self, data: Dict[str, Any], *, conf: dict, active_model: dict) -> SteeringResult:
        raw_adjustments = data.get("adjustments", {}) or {}
        adjustments = {
            str(feature_id): round(float(value) * SLIDER_AMPLIFICATION, 4)
            for feature_id, value in raw_adjustments.items()
            if abs(float(value)) > 0.001
        }
        return SteeringResult(
            features=[], adjustments=adjustments, metadata={"raw_adjustments": raw_adjustments}
        )
```

#### Composition across iterations

Sliders **accumulate**, not replace. The iteration controller keeps a `previous_adjustments` map from neuron id to weight in the session, and after expanding the cluster-level deltas to neurons, adds the amplified increment per neuron:

$$
\Delta_n^{(t)} \;=\; \Delta_n^{(t-1)} \,+\, \alpha \cdot \delta_n^{(t)}.
$$

```161:170:server/plugins/steering/service/iteration_controller.py
    for key, val in feature_adjustments.items():
        skey = str(key)
        prev = float(previous_adjustments.get(skey, 0))
        raw_delta = float(val)
        new = raw_delta * SLIDER_AMPLIFICATION
        if abs(raw_delta) > 0.001:
            previous_adjustments[skey] = round(prev + new, 4)
        elif skey in previous_adjustments and abs(prev) < 0.001:
            del previous_adjustments[skey]
```

The cumulative neuron map is persisted in `session["cumulative_adjustments"]`. A subsequent slider refresh (`compute_updated_sliders`) hides clusters already touched in this phase so the participant always sees fresh content to steer with — touched clusters are filtered out of the next pool, **not** erased from the cumulative map.

### 2.1 Interaction-history mode (`cumulative` vs `reset`)

The study-level `interaction_mode` config key (default `cumulative`, surfaced in the admin UI as "Interaction History Mode") controls whether the per-iteration steering memory survives into the next iteration of the *same* approach.

| Mode | What happens at the top of iteration $t+1$ |
| --- | --- |
| `cumulative` | `previous_adjustments` is loaded from `session["cumulative_adjustments"]`; new deltas accumulate on top per the formula above; `session["user_touched_features"]` grows monotonically until the approach ends; `update_elsa_seed_with_likes(L, …)` keeps the ELSA seed re-weighted by the current liked set (see [Section 7](#7-elsa-seed-re-weighting-from-likes)). |
| `reset` | `cumulative_adjustments`, `user_touched_features`, `last_text_steering`, `last_example_steering`, `excluded_movies_from_text` and `boosted_liked_ids` are cleared; `update_elsa_seed_with_likes(set(), …)` rebuilds the seed from `elicitation_selected_movies` alone (no like re-weighting). Audit rows still capture the current iteration's adjustments and liked set. |

Switching between approaches always clears the per-approach state (`_do_advance_phase` in `routes/study.py`), regardless of the mode, so no active steering signal can leak from one approach into the next. The text-steering scope guard described in [Section 4.5](#45-top-k-and-composition-across-iterations) also rejects any residual entry whose `(study_guid, phase)` does not match the current one.

## 3. Toggles (FR-07)

#### Input

The UI sends $\mathrm{raw} : c \mapsto \delta_c \in \mathbb{R}$, where only the **sign** is meaningful: positive means boost, negative means suppress, and near-zero means unset.

#### Per-iteration weight

Each touched cluster gets a fixed-magnitude weight $\beta$ (`toggle_default_weight`; default `0.65`), signed by the user's choice:

$$
w_{\mathrm{toggle}}(c) \;=\; \mathrm{sign}(\delta_c) \cdot \beta, \qquad |\delta_c| > 10^{-3}.
$$

```13:32:server/plugins/steering/modalities/toggles.py
class ToggleSteering(SteeringModality):
    modality_id = Modalities.TOGGLES

    def apply(self, data: Dict[str, Any], *, conf: dict, active_model: dict) -> SteeringResult:
        raw_adjustments = data.get("adjustments", {}) or {}
        default_weight = float(
            active_model.get(
                "toggle_default_weight", conf.get("toggle_default_weight", DEFAULT_TOGGLE_WEIGHT)
            )
        )
        adjustments = {}
        for feature_id, value in raw_adjustments.items():
            numeric = float(value)
            if abs(numeric) <= 0.001:
                continue
            sign = 1.0 if numeric > 0 else -1.0
            adjustments[str(feature_id)] = round(sign * default_weight, 4)
```

#### Composition across iterations

Toggles share the slider accumulation path (the iteration controller treats every post-expansion neuron delta uniformly; the slider amplification $\alpha = 2$ is applied again at the neuron step). The practical consequence is that two consecutive *boost* actions on the same cluster **reinforce** it, while a *boost* followed by a *suppress* mostly cancels out.

## 4. Text steering (FR-09)

#### Input

A free-form participant query $Q$, with $|Q| \le \mathrm{max\_chars}$ (`text_steering.max_query_chars`, study-level; default `200`). The route returns HTTP 400 if $Q$ is longer.

### 4.1 Segmentation

$Q$ is split on the regex `_SEGMENT_BOUNDARY_RE = [.;]|\bbut\b|\bhowever\b`. Each non-empty chunk becomes a segment $s_i$ with three derived quantities:

| Quantity | Domain | Definition |
| --- | --- | --- |
| $\mathrm{direction}(s_i)$ | $\{+1, -1\}$ | $-1$ iff any marker in `_NEGATIVE_HINTS` (`not`, `no`, `never`, `don't`, `i hate`, …) appears in $s_i$; otherwise $+1$. |
| $\mathrm{intensity}(s_i)$ | $\{0.65, 1.0, 1.35\}$ | $1.35$ for "much/way/a lot more|less", "strongly", "definitely"; $0.65$ for "slightly", "a bit", "somewhat", "kind of"; $1.0$ otherwise. |
| $\mathrm{tokens}(s_i)$ | finite multiset of strings | Alphanumeric tokens of length $\ge 2$, lower-cased, with `_STOP_WORDS` removed. |

The hint lists, segmentation regex, intensity ladder, and stop-word list are **hardcoded** in `modalities/text.py`.

```102:118:server/plugins/steering/modalities/text.py
def _split_query(query: str) -> List[Dict]:
    chunks = _SEGMENT_BOUNDARY_RE.split(query or "")
    segments = []
    for chunk in chunks:
        text = chunk.strip()
        if not text:
            continue
        lowered = text.lower()
        direction = -1 if any(marker in lowered for marker in _NEGATIVE_HINTS) else 1
        segments.append(
            {
                "text": text,
                "direction": direction,
                "intensity": _intensity_multiplier(lowered),
                "tokens": _tokenize(text),
            }
        )
```

### 4.2 Cluster scoring

For each cluster $c$ with label $\ell_c$ and description $d_c$, and each segment $s_i$, define the haystack $h_c = \ell_c \cup d_c$ (whitespace-joined). The per-segment score is

$$
\mathrm{score}(s_i, c) \;=\; 3 \cdot \mathbb{1}[\mathrm{text}(s_i) \subseteq h_c] \;+\; \sum_{t \in \mathrm{tokens}(s_i)} w(t, c) \;+\; \frac{|\mathrm{tokens}(s_i) \cap \mathrm{tokens}(h_c)|}{|\mathrm{tokens}(s_i)|},
$$

with per-token weight

$$
w(t, c) \;=\;
\begin{cases}
2.5  & t \in \mathrm{tokens}(\ell_c), \\
1.25 & t \in \mathrm{tokens}(d_c), \\
0.75 & t \in h_c \text{ but no token match}, \\
0    & \text{otherwise.}
\end{cases}
$$

```132:156:server/plugins/steering/modalities/text.py
def _score_cluster(segment: Dict, cluster: Dict) -> float:
    label = (cluster.get("label") or "").lower()
    description = (cluster.get("description") or "").lower()
    haystack = f"{label} {description}".strip()
    if not haystack:
        return 0.0
    score = 0.0
    phrase = segment.get("text", "").lower().strip()
    if phrase and phrase in haystack:
        score += 3.0
    tokens = segment.get("tokens") or []
    if not tokens:
        return score
    label_tokens = set(_tokenize(label))
    desc_tokens = set(_tokenize(description))
    for token in tokens:
        if token in label_tokens:
            score += 2.5
        elif token in desc_tokens:
            score += 1.25
        elif token in haystack:
            score += 0.75
    coverage = len([token for token in tokens if token in haystack]) / max(len(tokens), 1)
    score += coverage
    return score
```

### 4.3 Aggregation across segments

Let $S_c = \{ i : \mathrm{score}(s_i, c) > 0 \}$ be the segments that contribute to cluster $c$. Then

$$
\mathrm{total}(c) \;=\; \sum_{i \in S_c} \mathrm{score}(s_i, c),
$$

$$
\overline{\mathrm{dir}}(c) \;=\;
\begin{cases}
+1 & \text{if } \sum_{i \in S_c} \mathrm{direction}(s_i) \ge 0, \\
-1 & \text{otherwise,}
\end{cases}
\qquad
\overline{\mathrm{int}}(c) \;=\; \frac{1}{|S_c|} \sum_{i \in S_c} \mathrm{intensity}(s_i).
$$

### 4.4 Weight assignment

With baseline $w^\ast =$ `text_steering_weight` (default `0.55`), bounds $[0.25, 0.95]$ and $[0.1, 0.95]$ hardcoded:

$$
w_0(c) \;=\; \mathrm{clip}\!\left( w^\ast + \tfrac{\mathrm{total}(c)}{10},\; 0.25,\; 0.95 \right),
$$

$$
w(c) \;=\; \overline{\mathrm{dir}}(c) \cdot \mathrm{clip}\!\left( w_0(c) \cdot \overline{\mathrm{int}}(c),\; 0.1,\; 0.95 \right).
$$

```186:202:server/plugins/steering/modalities/text.py
        avg_direction = 1 if not direction_votes else (1 if sum(direction_votes) >= 0 else -1)
        avg_intensity = (intensity_sum / contributing_segments) if contributing_segments else 1.0
        normalized_weight = min(0.95, max(0.25, default_weight + (total_score / 10.0)))
        normalized_weight = min(0.95, max(0.1, normalized_weight * avg_intensity))
        cluster_id = cluster.get("cluster_id") or cluster.get("id")
        scored.append(
            {
                "id": cluster_id,
                "label": cluster.get("label") or str(cluster_id),
                "description": cluster.get("description", ""),
                "weight": round(normalized_weight * avg_direction, 2),
                "direction": "boost" if avg_direction >= 0 else "suppress",
                "match_score": round(total_score, 3),
                "intensity": round(avg_intensity, 2),
                "member_ids": cluster.get("member_ids") or cluster.get("neuron_ids") or [],
            }
        )
```

### 4.5 `top-K` and composition across iterations

The top `text_steering_top_k` clusters (default `6`) by $|w(c)|$ survive; the others are dropped. Their $(c, w(c))$ map is the iteration's text adjustments — call it $T_t$ at iteration $t$.

Composition with the previous iteration's map $T_{t-1}$ is governed by the active approach's `text_composition_mode` (study-level fallback `text_steering.composition_mode`). The three supported modes:

#### 4.5.1 `replace` (default)

$$
T_t^{\mathrm{eff}} \;=\; T_t.
$$

The current prompt's weights replace any previous map entirely. Previous text adjustments are **discarded**, regardless of which clusters they targeted. This is the right default when each prompt expresses a fresh request.

| Cluster | $T_{t-1}$ | $T_t$ | $T_t^{\mathrm{eff}}$ |
| --- | --- | --- | --- |
| $c_{17}$ | $+0.6$ | — | — |
| $c_{42}$ | $-0.4$ | $+0.5$ | $+0.5$ |

Last prompt was *"more sci-fi, less romance"*; the new prompt is *"more romance"*. The sci-fi boost is gone, the romance direction has flipped to positive.

#### 4.5.2 `add`

$$
T_t^{\mathrm{eff}}(c) \;=\; \mathrm{clip}\!\bigl( T_{t-1}(c) + T_t(c),\; -0.95,\; +0.95 \bigr), \qquad T_{t-1}(c) = 0 \text{ for } c \notin T_{t-1}.
$$

Per-cluster weights from the two iterations are summed. Clusters that appear in only one of $T_{t-1}, T_t$ carry through (treating the missing side as $0$). The sum is clipped per cluster to $[-0.95, +0.95]$ so repeated reinforcement cannot drive the weight unboundedly. Use this when prompts are *layered refinements* of an evolving query.

| Cluster | $T_{t-1}$ | $T_t$ | $T_t^{\mathrm{eff}}$ |
| --- | --- | --- | --- |
| $c_{17}$ | $+0.6$ | — | $+0.6$ |
| $c_{42}$ | $-0.4$ | $+0.5$ | $+0.1$ |
| $c_{99}$ | — | $+0.3$ | $+0.3$ |

The sci-fi boost is kept, romance partially flips from $-0.4$ to $+0.1$, and a new cluster $c_{99}$ enters at $+0.3$.

#### 4.5.3 `intersect`

$$
T_t^{\mathrm{eff}}(c) \;=\; T_t(c), \qquad c \in T_{t-1} \cap T_t.
$$

The intersection of the two prompts' cluster sets, valued by the **current** iteration's weights. Clusters that appear in only one prompt are dropped. Useful for diagnostic studies that test how much expressiveness survives a narrowing pipeline.

| Cluster | $T_{t-1}$ | $T_t$ | $T_t^{\mathrm{eff}}$ |
| --- | --- | --- | --- |
| $c_{17}$ | $+0.6$ | — | — |
| $c_{42}$ | $-0.4$ | $+0.5$ | $+0.5$ |
| $c_{99}$ | — | $+0.3$ | — |

Only the cluster both prompts agree on survives; new clusters and old clusters are both pruned.

#### 4.5.4 Why `replace` and `add` look similar in casual use

When two consecutive prompts target the same single cluster with the same sign, `replace` and `add` produce **almost identical** $T^{\mathrm{eff}}$ — `replace` writes $T_t(c)$, `add` writes $T_{t-1}(c) + T_t(c)$, but both drive the same single direction so the qualitative recommendation behaviour looks similar.

The differences become visible when:

- prompts target **different clusters** — `add` keeps the old one, `replace` discards it;
- prompts have **opposite signs** for the same cluster — `add` (partially) cancels them out, `replace` jumps cleanly to the new direction;
- prompts are **repeated reinforcements** — `add` saturates at $\pm 0.95$ after enough iterations, `replace` always stays at the latest single-iteration magnitude.

Reference implementation (one function, ten lines):

```44:56:server/plugins/steering/routes/steering/actions.py
def _compose_text_adjustments(mode: str, previous: dict, current: dict) -> dict:
    mode = (mode or DEFAULT_TEXT_COMPOSITION_MODE).strip().lower()
    if mode not in SUPPORTED_TEXT_COMPOSITION_MODES:
        mode = DEFAULT_TEXT_COMPOSITION_MODE
    if not previous or mode == "replace":
        return dict(current or {})
    if mode == "intersect":
        keys = set(previous.keys()) & set((current or {}).keys())
        return {key: float(current[key]) for key in keys}
    merged = {key: float(value) for key, value in (previous or {}).items()}
    for key, value in (current or {}).items():
        merged[key] = round(max(-0.95, min(0.95, float(merged.get(key, 0.0)) + float(value))), 2)
    return merged
```

#### NFR-12 no-match

If $\mathrm{total}(c) \le 0$ for **all** clusters, the route returns `status = no-match` with HTTP 200, a `SaeTextSteeringQuery` row is still written (empty matches), and the UI shows *"We could not match your text to any feature, try different wording."*

#### Scope

The "previous prompt" $T_{t-1}$ is namespaced by `(study_guid, phase_index)`. A prompt issued in approach A's phase $0$ cannot accidentally compose with a prompt issued later in approach B's phase $1$, even though both share a Flask session. See [`design-decisions.md` Section 21](design-decisions.md#21-text-steering-state-is-namespaced-by-study_guid-phase_index-and-the-ui-surface-is-reset-per-iteration) for the leakage fix.

## 5. Example-based steering (FR-08)

#### Input

A set of example movie ids $E = \{e_1, \dots, e_n\}$ (typically the participant's current likes, plus any explicitly picked example movies).

### 5.1 Mean activation

For the active SAE, look each $e_j$ up in `recommender.item_features` and take the element-wise mean across the matched rows (movies not present in the SAE matrix are silently skipped):

$$
\mu \;=\; \frac{1}{|E^\ast|} \sum_{e \in E^\ast} \mathrm{sae\_activation}(e),
$$

where $E^\ast \subseteq E$ is the matched subset and $\mathrm{sae\_activation}(e) \in \mathbb{R}^n$.

### 5.2 Per-cluster score and weight

For each cluster $c$ with neuron set $M[c]$, define

$$
\mathrm{score}_e(c) \;=\; \frac{1}{|M[c]|} \sum_{n \in M[c]} \mu_n.
$$

Only clusters with $\mathrm{score}_e(c) > 0$ survive. The weight is bounded with strength $s = $ `example_selection_weight` (default `0.65`) and a sub-linear score boost (factor `0.6`, upper bound `0.95` — both hardcoded):

$$
w_e(c) \;=\; \mathrm{clip}\!\bigl(\, s \cdot (1 + 0.6 \cdot \mathrm{score}_e(c)),\; 0,\; 0.95 \,\bigr).
$$

The top `example_selection_top_k` clusters (default `6`) by $\mathrm{score}_e(c)$ are written to `sae_example_steering` + children; the others are dropped.

```62:87:server/plugins/steering/modalities/examples.py
    mean_activation = np.mean(np.asarray(activations), axis=0)
    cluster_rows: List[Dict] = []
    for cluster in semantic_clusters.get("clusters", []):
        neuron_ids = cluster.get("neuron_ids", [])
        values = [float(mean_activation[nid]) for nid in neuron_ids if nid < len(mean_activation)]
        if not values:
            continue
        cluster_score = float(np.mean(values))
        if cluster_score <= 0:
            continue
        strength = min(1.0, max(0.0, float(default_weight)))
        weight = min(0.95, max(0.0, strength * (1.0 + (cluster_score * 0.6))))
        cluster_rows.append(
            {
                "id": cluster.get("cluster_id"),
                "label": cluster.get("label") or str(cluster.get("cluster_id")),
                "description": cluster.get("description", ""),
                "weight": round(weight, 2),
                "direction": "boost",
                "activation_score": round(cluster_score, 4),
                "member_ids": neuron_ids,
            }
        )

    cluster_rows.sort(key=lambda row: (-row["activation_score"], row["label"].lower()))
    cluster_rows = cluster_rows[:top_k]
```

#### Direction

Example-based steering produces only positive weights (`direction = boost`); suppression has no analogue here because the UI has no "anti-example" concept.

#### Composition

Whether example weights are merged with the slider/toggle cumulative map is governed by the per-approach flag `use_selected_movies_as_examples` (default `false`).

- When **on**, the iteration controller runs `ExampleSteering` on the participant's current likes every iteration and merges its output with the cumulative slider/toggle map via `_merge_adjustments` (additive, then values with $|\cdot| < 10^{-3}$ are dropped).
- When **off**, likes drive only the ELSA seed re-weighting ([Section 7](#7-elsa-seed-re-weighting-from-likes)); the example modality is invoked only by an explicit `POST /apply-example-steering` call.

In either case, example adjustments do not stack across iterations on their own — each call to `/apply-example-steering` overwrites `session["last_example_steering"]`.

```181:195:server/plugins/steering/service/iteration_controller.py
    example_adjustments = {}
    example_metadata = {}
    if active_model_cfg.get("use_selected_movies_as_examples") and current_liked_set:
        example_result = get_modality_strategy(Modalities.EXAMPLES).apply(
            {"example_movie_ids": list(current_liked_set)},
            conf=conf,
            active_model=active_model_cfg,
        )
        example_adjustments = expand_feature_adjustments(
            raw_adjustments=example_result.adjustments,
            cluster_map=cluster_map,
        )
        example_metadata = example_result.metadata or {}

    recommendation_adjustments = _merge_adjustments(feature_adjustments, example_adjustments)
```

## 6. Reset (FR-12)

Reset is a degenerate modality: it has no weights of its own. `POST /reset` clears the in-session steering state **and** the in-session liked-movie state, then writes one `SaeResetAction` row plus a `SaeSteeringEvent` envelope so the audit timeline records when the participant chose to start over.

The preference-elicitation pool $E_0$ (the movies the participant picked before steering started) is **never** touched — only the post-elicitation memory. Three simultaneous identities at iteration $t+1$:

*Neuron offsets wiped.*

$$
\Delta^{(t+1)}_n \;=\; 0 \quad \forall n.
$$

*Liked set wiped.*

$$
L^{(t+1)} \;=\; \varnothing.
$$

*ELSA seed reverts to the elicitation mean.*

$$
\hat{s}^{(t+1)} \;=\; \frac{1}{|E_0|} \sum_{m \in E_0} \mathrm{emb}(m).
$$

The session keys explicitly emptied are: `cumulative_adjustments`, `feature_adjustments`, `user_touched_features`, `excluded_movies_from_text`, `last_text_steering`, `last_example_steering`, `boosted_liked_ids`, and the current phase's entry in `persistent_liked_by_phase`. `update_elsa_seed_with_likes(set(), …)` is then called so the ELSA seed ([Section 7](#7-elsa-seed-re-weighting-from-likes)) reverts to the elicitation-only mean.

The frontend mirrors this: `resetAllControls()` zeroes every slider's `featureAdjustments`, drops the detected-tags container, empties `likedMovies` and `likedInIteration`, and re-syncs every previously-highlighted recommendation card so the heart selection visually disappears.

The single `SaeResetAction` row in the DB is the source of truth that the reset happened — individual per-movie unlikes are deliberately not re-logged (see [`design-decisions.md` Section 5](design-decisions.md#5-reset-is-a-dedicated-endpoint-not-a-flag-on-adjust-features)).

## 7. ELSA seed re-weighting from likes

The ELSA seed embedding $\hat{s} \in \mathbb{R}^d$ is a weighted mean of two pools: the original elicitation movies $E_0$ (weight `1` each, hardcoded) and the participant's current liked movies $L$, capped at the first $K$ ids (sorted ascending) and weighted by $\lambda$ per liked movie:

$$
\hat{s} \;=\; \frac{\sum_{m \in E_0} \mathrm{emb}(m) \;+\; \lambda \cdot \sum_{m \in L^{\le K}} \mathrm{emb}(m)}{|E_0| \;+\; \lambda \cdot |L^{\le K}|},
$$

where $L^{\le K} = \mathrm{sorted}(L)[\,:K]$ and the cardinalities count only ids that resolve in `recommender.item_ids`.

| Symbol | Meaning | Source |
| --- | --- | --- |
| $E_0$ | Preference-elicitation movies | `session["elicitation_selected_movies"]` |
| $L$ | Current liked movies in this approach | from the request body each iteration |
| $\lambda$ | Per-like weight | `selection_signal_weight` (default `0.5`, or `0.25` if the approach uses sliders/toggles/hybrid) |
| $K$ | `like_cap`, max likes counted | `10`, hardcoded at the call site in `iteration_controller.py` |

The seed is **recomputed from the elicitation pool every iteration** — it is not a running blend $(1-\lambda) \hat{s}_\mathrm{old} + \lambda \cdot \dots$ The seed is then consumed by the recommender as the query vector for the CF term (see [Section 1.2](#12-how-the-expanded-vector-enters-ranking) and [Section 10](#10-reranking-strategies-reranking_strategy-config-key)).

When `interaction_mode` is `reset` ([Section 2.1](#21-interaction-history-mode-cumulative-vs-reset)), the iteration controller calls `update_elsa_seed_with_likes(set(), …)` so $L$ is forced empty and $\hat{s}$ collapses to the pure elicitation mean — no like signal carries into the next iteration. In `cumulative` mode, the controller passes the participant's actual liked set, giving the formula above.

```27:54:server/plugins/steering/service/engine.py
        id_to_idx = {int(mid): i for i, mid in enumerate(recommender.item_ids)}
        original_movies = session.get("elicitation_selected_movies", [])

        weighted_sum = np.zeros(recommender.item_embeddings.shape[1], dtype=np.float32)
        total_weight = 0.0

        for mid in original_movies:
            idx = id_to_idx.get(int(mid))
            if idx is not None:
                emb = recommender.item_embeddings[idx]
                if isinstance(emb, _torch.Tensor):
                    emb = emb.cpu().numpy()
                weighted_sum += emb.astype(np.float32)
                total_weight += 1.0

        effective_liked = sorted(int(x) for x in current_liked_ids)[: max(0, int(like_cap))]
        for mid in effective_liked:
            idx = id_to_idx.get(int(mid))
            if idx is not None:
                emb = recommender.item_embeddings[idx]
                if isinstance(emb, _torch.Tensor):
                    emb = emb.cpu().numpy()
                weighted_sum += emb.astype(np.float32) * like_weight
                total_weight += like_weight

        if total_weight > 0:
            new_seed = weighted_sum / total_weight
            session["elsa_seed"] = [round(float(v), 6) for v in new_seed]
```

## 8. Final ranking — cross-strategy summary

All three reranking strategies use the same three per-item building blocks:

$$
\mathrm{cf}(i) \;=\; \cos(e_i,\, \hat{s}) \cdot w_{\mathrm{cf}}, \qquad
\mathrm{genre}(i) \;=\; j_i \cdot w_g, \qquad
\mathrm{sae}(i) \;=\; f_i^\top a.
$$

What changes is **how** the SAE signal enters the final score:

| Strategy | Final score $\mathrm{score}(i)$ | Where SAE enters | Has $\gamma$ / clamp? |
| --- | --- | --- | --- |
| `feature-conditioned` | $\mathrm{cf}(i) + \mathrm{genre}(i) + \mathrm{clip}(\gamma \cdot \mathrm{sae}(i), -c, +c) + w_{\mathrm{prior}} \cdot \tilde{\mathrm{base}}(i)$ | additive score term | yes (adaptive) |
| `latent-perturbation` | $\cos(e_i,\, \hat{s}') \cdot w_{\mathrm{cf}} + \mathrm{genre}(i)$, with $\hat{s}'$ from the rotated seed | seed rotation, then CF | no (fixed $\alpha$) |
| `constrained-subset` | $\mathrm{cf}(i) + \mathrm{genre}(i)$ on items where $\mathrm{sae}(i) \ge \tau^\ast$; $-\infty$ otherwise (fallback to base if mask is empty) | hard filter, then CF | no (fixed $\tau$) |

The full math for each strategy is in [Section 10](#10-reranking-strategies-reranking_strategy-config-key); the rationale for the *set* of strategies is in [`design-decisions.md` Section 23](design-decisions.md#23-reranking-strategies-reranking_strategy-config-key).

## 9. Notation summary

| Symbol | Shape | Meaning |
| --- | --- | --- |
| $e_i$ | $\mathbb{R}^d$ | Row $i$ of `recommender.item_embeddings` — the ELSA dense embedding for item $i$. $d$ is the CF embedding dim (typically $256$). |
| $\hat{s}$ | $\mathbb{R}^d$ | The user seed embedding (`session["elsa_seed"]`, see [Section 7](#7-elsa-seed-re-weighting-from-likes)), $L_2$-normalised at use time. |
| $f_i$ | $\mathbb{R}^n$ | Row $i$ of `recommender.item_features` — the SAE feature activations for item $i$. $n$ is the SAE feature count ($1024$ for `TopKSAE-1024`). |
| $a$ | $\mathbb{R}^n$ | The per-neuron *sae_profile* built from `feature_adjustments` after cluster-to-neuron expansion ([Section 1.1](#11-cluster-to-neuron-expansion)). Sparse. |
| $W_{\mathrm{dec}}$ | $\mathbb{R}^{n \times d}$ | SAE decoder weight (`sae_model.decoder_w`), mapping feature space back to embedding space. |
| $j_i$ | $\mathbb{R}_{\ge 0}$ | Genre Jaccard bonus for item $i$ (precomputed by the caller). |
| $w_{\mathrm{cf}}, w_g$ | scalars | Blend weights from `build_blend_plan(feature_adjustments)`. Two regimes: `profile_prior` (no explicit steering) and `steering_primary` (any non-zero $a$). |
| $M[c]$ | finite set of $n$ | Neuron set of cluster $c$. |

## 10. Reranking strategies (`reranking_strategy` config key)

The study-level config key `reranking_strategy` controls how the three building blocks (CF, genre, SAE) are combined into the final per-item score. Five legal values are enumerated in `constants.py` (comments omitted); this section covers the first three, the two latent strategies are in [Section 11](#11-latent-share-steering-latent-share) and [Section 12](#12-latent-additive-steering-latent-additive):

```56:85:server/plugins/steering/constants.py
DEFAULT_RERANKING_STRATEGY = "feature-conditioned"
SUPPORTED_RERANKING_STRATEGIES = {
    "feature-conditioned",
    "latent-perturbation",
    "constrained-subset",
    "latent-share",
    "latent-additive",
}
```

A value outside this set silently becomes `feature-conditioned` (`normalize_reranking_strategy` in `study_config.py`).

The strategy is captured at approach-run creation (`SaeApproachRun.reranking_strategy`) and threaded through the recommender call:

```117:127:server/plugins/steering/recommendation/service.py
        rec_payload = recommender.get_recommendations(
            feature_adjustments=neuron_adjustments,
            n_items=max(k * 15, 300),
            exclude_items=exclude_movie_ids,
            allowed_ids=allowed_ids,
            seed_embedding=elsa_seed,
            genre_bonus=genre_bonus,
            return_debug=True,
            reranking_strategy=reranking_strategy,
            reranking_params=reranking_params,
        )
```

All three strategies share the per-item building blocks defined in [Section 8](#8-final-ranking--cross-strategy-summary); they differ in *where* the SAE signal enters.

### 10.1 `feature-conditioned` (default — additive blend)

This is the production default; it is what every existing pilot has used and what the dashboard analytics have been validated against. The SAE signal is added to the base $\mathrm{cf} + \mathrm{genre}$ score with **adaptive** gain $\gamma$ and per-iteration clamp $c$:

$$
\mathrm{score}(i) \;=\;
\underbrace{\mathrm{cf}(i) + \mathrm{genre}(i)}_{\mathrm{base}(i)}
\;+\; \underbrace{\mathrm{clip}\!\bigl(\gamma \cdot \mathrm{sae}(i),\; -c,\; +c\bigr)}_{\text{steering}(i)}
\;+\; \underbrace{w_{\mathrm{prior}} \cdot \tilde{\mathrm{base}}(i)}_{\text{tiebreak}},
$$

where $\tilde{\mathrm{base}}(i) \in [0, 1]$ is the min–max normalised $\mathrm{base}$ score over allowed items (zero when the span is too small).

Three regimes for $(\gamma, c)$ — computed per iteration over the allowed candidate set $\mathcal{A}$:

| Regime | When | $\gamma$ | $c$ |
| --- | --- | --- | --- |
| **No adjustments** | $\lVert a \rVert = 0$ | $0$ | $0$ |
| **Steering primary** | blend plan is `steering_primary` (any $\lvert a_n \rvert > 10^{-6}$) | $1$ | $\max_{i \in \mathcal{A}} \lvert \mathrm{sae}(i) \rvert$ |
| **Moderate, big pool** | otherwise and $\lvert \mathcal{A} \rvert \ge 10$ | $\mathrm{clip}\!\left(0.30 \cdot \frac{\mathrm{IQR}(\mathrm{base})}{\mathrm{IQR}(\mathrm{sae})},\; 0.03,\; 0.35\right)$ | $\max\!\bigl(0.35 \cdot \mathrm{span}(\mathrm{base}),\; 0.05 \cdot \mathrm{span}(\mathrm{sae})\bigr)$ |
| **Moderate, small pool** | otherwise and $\lvert \mathcal{A} \rvert < 10$ | $0.15$ | $2.0$ |

Here $\mathrm{IQR}$ is the inter-quartile range and $\mathrm{span}$ is the $p_{05} \to p_{95}$ range, both taken over $\mathcal{A}$. The adaptive $\gamma$ scales the SAE term to match the dispersion of the base score, so neither signal dominates by accident.

Source: `recommendation/sae_recommender.py`, the `feature-conditioned` branch in `get_recommendations`.

### 10.2 `latent-perturbation` (rotate the seed; pure CF rank)

Instead of *adding* an SAE-score term after the CF term, this strategy **moves the user-seed embedding** by an SAE-derived direction and then ranks with pure CF on the moved seed. Conceptually: *the user's steering is a refinement of who they are, not a post-hoc bump of what they see.*

**Direction decoding** (SAE decoder back to embedding space):

$$
d \;=\; W_{\mathrm{dec}}^{\top} a \;\in\; \mathbb{R}^d, \qquad
\hat{d} \;=\; \frac{d}{\lVert d \rVert}.
$$

**Perturbed seed** (with $\hat{s}$ already $L_2$-normalised):

$$
\hat{s}' \;=\; \frac{\hat{s} + \alpha \cdot \hat{d}}{\bigl\lVert \hat{s} + \alpha \cdot \hat{d} \bigr\rVert}.
$$

**Final score:**

$$
\mathrm{score}(i) \;=\; \cos(e_i,\; \hat{s}') \cdot w_{\mathrm{cf}} \;+\; \mathrm{genre}(i).
$$

**No additive steering term.** The debug payload reports `steering_score = 0` for every item; the observable influence shows up as a change in `cf_score`.

**Parameter.** $\alpha \in [0, 1]$ (`latent_perturbation_alpha`, default `0.30`). Larger $\alpha$ means a more aggressive rotation. The value is intentionally capped well below `1.0` because the seed is normalised — pushing $\alpha \to 1$ moves the seed almost entirely onto the decoded direction, which often falls outside the CF-trained manifold and degenerates into noise.

Source: `recommendation/sae_recommender.py`, the `latent-perturbation` branch and the `_decode_sae_profile_to_embedding_space` helper.

### 10.3 `constrained-subset` (hard $\tau$ filter, CF rank inside)

This strategy enforces a **hard membership constraint**: an item only enters the recommendation list if its SAE score is at least a fraction $\tau$ of the strongest positive SAE score in the allowed candidate set. Within the surviving subset, ranking is by base $\mathrm{cf} + \mathrm{genre}$ (no additive SAE term).

Let $\mathcal{A}$ be the allowed candidate set, $S = \{\mathrm{sae}(i) : i \in \mathcal{A}\}$, and $S^+ = \{ s \in S : s > 0 \}$. Define the threshold

$$
\tau^\ast \;=\;
\begin{cases}
\tau \cdot \max(S^+) & \text{if } S^+ \ne \varnothing, \\
0 & \text{otherwise,}
\end{cases}
$$

and the per-item mask

$$
m_i \;=\; \mathbb{1}\bigl[\,\mathrm{sae}(i) \ge \tau^\ast\,\bigr].
$$

**Final score:**

$$
\mathrm{score}(i) \;=\;
\begin{cases}
\mathrm{cf}(i) + \mathrm{genre}(i) & m_i = 1, \\
-\infty & \text{otherwise.}
\end{cases}
$$

**Fallback.** If $\sum_i m_i = 0$ (e.g. the user has not adjusted anything, so every SAE score is $0$, or every item is genuinely below the bar), the filter is silently dropped and ranking falls back to pure base CF + genre. The recommender never returns an empty list because of this strategy.

**Parameter.** $\tau \in [0, 1]$ (`constrained_subset_tau`, default `0.25`). Larger $\tau$ means a stricter filter — too high and the fallback kicks in often; too low and the strategy degenerates into "no filter, just CF rank".

Source: `recommendation/sae_recommender.py`, the `constrained-subset` branch.

### 10.4 Why all three strategies exist

| Property | `feature-conditioned` | `latent-perturbation` | `constrained-subset` |
| --- | --- | --- | --- |
| SAE enters as | additive score term | seed rotation, then CF | hard filter, then CF |
| Has adaptive gain / clamp? | yes (adaptive $\gamma, c$) | no (single $\alpha$) | no (single $\tau$) |
| Top-1 can be "off-target"? | yes — steering can fail to clear $\mathrm{base} + \mathrm{clamp}$ | yes — rotation is gentle | no when the filter has survivors (every returned item satisfies the SAE threshold by construction); on fallback the strategy is honest about it via `debug.constrained_subset_survivors` |
| Falls back when SAE signal is empty? | yes — steering term becomes $0$ | yes — no perturbation applied | yes — mask is dropped if no positive SAE score |
| Suitable as | baseline | ablation: "is the SAE signal informative even without explicit boosting?" | upper bound of *guaranteed* steering, ignoring CF gradients |

The production system stays on `feature-conditioned` because that is what has been piloted. The other two are available as research toggles and are persisted on every `SaeApproachRun` row so retrospective analysis can match strategy to outcome.

A fourth value, `latent-share`, does not combine the three building blocks at all: it edits the user's SAE code and ranks by ELSA alone. It is described separately in [Section 11](#11-latent-share-steering-latent-share). A fifth value, `latent-additive`, does the same with the plain additive edit of the code ([Section 12](#12-latent-additive-steering-latent-additive)). Both latent strategies need the participant's seed; without one (no elicited movie resolves to an embedding) they fall through to the generic path, which has no branch for them, so the controls have no effect.

## 11. Latent share steering (`latent-share`)

`latent-share` reads the user's SAE code as a **distribution over concepts** and steers by moving mass towards or away from concepts, in the style of Knots to Knobs. A slider, a text request and a suggestion all produce the same thing — signed values on the concept sliders — and all go through one operator. There is no genre bonus, gain, clamp or post-hoc reranking: with no edit the list is exactly the ELSA list.

Source: `recommendation/latent_steering.py` (math), `recommendation/latent_runtime.py` (wiring), `modalities/text_grounded.py` (text), `routes/steering/actions.py::steering_suggestions` (suggestions endpoint).

### 11.1 The user as concept shares

The seed $h$ (`session["elsa_seed"]`, the mean embedding of the elicited movies) is standardised and encoded exactly as in SAE training:

$$
x = \frac{h - \bar{h}}{\sigma}, \qquad
z = \mathrm{TopK}_k\bigl(\mathrm{ReLU}((x - b_{\mathrm{dec}}) W_{\mathrm{enc}} + b_{\mathrm{enc}})\bigr) \in \mathbb{R}^n_{\ge 0},
$$

with $\sigma$ the sample standard deviation of $h$. Let $m = \lVert z \rVert_1$ be the code's mass and $\bar{z} = z / m$ its **neuron shares**. The share of concept (cluster) $c$ is $\pi_c = \sum_{n \in M[c]} \bar{z}_n$. A neuron belongs to at most one cluster (for `TopKSAE-1024`, 1023 of the 1024 neurons are in one), so $\sum_c \pi_c \le 1$; an unclustered neuron keeps its share and is never steered directly.

### 11.2 The operator and the decoder

Every control — a slider, a text phrase, a suggestion — is a set of **signed steps** $s_c \in [-1, 1]$, each measured as a fraction of the profile mass $m$ and taken towards ($s_c > 0$) or away from ($s_c < 0$) a concept's pattern $p_c$:

$$
z' = (1 - A)\, z + m \sum_c s_c\, p_c, \qquad A = \sum_c \max(s_c, 0).
$$

The target $p_c$ is a distribution over the cluster's neurons. It is the user's own pattern inside the cluster ($z_{M[c]} / \sum z_{M[c]}$) if the user has any mass there, and otherwise the cluster's catalogue-mean activation pattern.

- **A positive step** is a convex combination. For one concept it is exactly the Knots to Knobs operator, $\bar{z}' = (1 - \alpha)\bar{z} + \alpha p$. The mass $m$ and non-negativity are kept, and the concept's share becomes $(1 - s_c)\pi_c + s_c$. If $A > 0.95$, the positive steps are scaled so that $A = 0.95$, which keeps a sliver of the original profile.
- **A negative step** moves the same amount of mass *away* from the concept. On a concept the user owns, it first removes their own mass there, and $\lvert s_c \rvert > \pi_c$ goes past removal. On a concept the user does not have, it still acts, unlike an attenuation of the user's share would. The code may then be negative on those neurons, which the linear decoder handles like any other edit. The negative steps are capped at a total of $1$ (the profile's own mass).

The two directions are deliberately not mirror images of each other on the simplex. An attenuation $\bar{z} \odot (1 - b\,\mathbb{1}_{M[c]})$ cannot touch concepts the user lacks. It is also weak on everything but the user's dominant concept, because the collaborative neighbourhood keeps recommending the same movies through the concepts that were left in place. On the app-flow benchmark of [Section 11.5](#115-offline-check), a full step away cut the share of concept-carrying movies on the next page by 74 % for the user's concepts #2–4. For concepts the user does not have but that appear on the page, the cut was 60 %. Attenuation cut 57 % and 0 % respectively. Only on the user's dominant concept, whose share exceeds $\alpha_{\max}$, did attenuation cut more (75 % vs 64 %).

**Slider values.** Each concept slider carries $v_c \in [-1, 1]$, and its step is $s_c = \alpha_{\max} v_c$. A slider at either end therefore moves $\alpha_{\max}$ of the profile towards or away from the concept. The iteration controller stores $v_c \cdot$ `SLIDER_AMPLIFICATION` on every neuron of the cluster ([Section 2](#2-sliders-fr-0506)). The runtime reads it back as $v_c = \mathrm{clip}(\mathrm{mean}_{n \in M[c]} a_n / 2.0,\, -1,\, 1)$.

**Decoding.** The edit is decoded as a *change* to the seed, so the SAE reconstruction error stays in place:

$$
h' = h + \sigma\, s\, (z' - z)\, W_{\mathrm{dec}}, \qquad
s = \frac{\lVert x \rVert}{\lVert z W_{\mathrm{dec}} + b_{\mathrm{dec}} \rVert},
$$

where $s$ fixes the scale of the decoder, which was trained with a cosine loss and so has no fixed scale of its own. Items are ranked by $\mathrm{score}(i) = \hat{e}_i^{\top} h'$ with $\hat{e}_i$ the $L_2$-normalised item embedding. With no edit, $z' = z$ and $h' = h$, so the ranking is pure ELSA.

**Reported influence.** `latent_share_moved_share` is $\tfrac{1}{2}\lVert z' - z \rVert_1 / m$, the fraction of the profile that moved; with only positive steps it is the total-variation distance between the shares before and after. The influence label is *Low* below $0.05$, *Medium* below $0.15$ and *High* otherwise.

### 11.3 Grounded text

A request is split into signed phrases. Clauses are separated by punctuation or "but". Inside a clause, a cue word starts a new phrase with its own sign: *less, no, not, without, avoid, …* lower and *more, want, …* raise, so "comedy without romance" raises comedy and lowers romance. Words before the first cue and parts joined by "and" inherit the sign of the previous phrase, so "less romance and violence" lowers both. A comma passes the sign on as well, until the next cue word or the end of the sentence ("less romance, violence and gore" lowers all three; once a comma has ended a clause, each later comma of the sentence separates items of the list, as "and" does), except before a part that opens a new statement or names a quantity or degree ("I like", "give me", "something", "some", "a bit of", "very"), which starts again with "more". The word "love" is a cue only as a verb ("I love dark thrillers", "love comedies"); as a noun it is content ("a love story"). A "like <title>" reference that names a catalogue title is kept whole, so cue words inside a title do not split it; "like" after a subject or adverb ("I'd like action") is the verb, not a title cue. Each phrase is resolved in this order:

1. **"like <title>"**: fuzzy title match (`difflib`, cutoff $0.75$). The phrase profile is that movie's concept activations.
2. **An exact concept label** ("Romantic Stories"): that concept, with value $\pm 1$.
3. **Words**: unigrams and bigrams after stop-word removal, matched against a movie×term index built from user tags (`tags.csv`) and genres.

The term weight is $w_{i,t} = (1 + \log c_{i,t}) \cdot \mathrm{idf}_t$, where $c_{i,t}$ is how many tag assignments of movie $i$ contain term $t$. Here $\mathrm{idf}_t = \log(N / \mathrm{df}_t)$ if $\mathrm{df}_t \ge 3$ and $0$ otherwise. A phrase matches movie $i$ with $r_i = \sum_{t \in q} w_{i,t}\, \mathrm{idf}_t / \lVert \mathrm{idf}_q \rVert$.

With $C_{i,c} = \sum_{n \in M[c]} f_{i,n}$ the activation of concept $c$ in movie $i$, a phrase becomes a **concept contrast**: the mean concept activation of the movies it describes minus the catalogue mean,

$$
\kappa_c = \frac{\sum_i r_i\, C_{i,c}}{\sum_i r_i} - \mu_c, \qquad
\ell_c = \frac{\kappa_c}{\sigma_c},
$$

where $\mu_c, \sigma_c$ are the mean and standard deviation of $C_{\cdot,c}$ over the catalogue and $\ell_c$ is the standardised contrast (lift). For "like <title>", the movie's own activations replace the weighted mean. A phrase is one slider step in total, split over its concepts in proportion to their score:

- **"more X"** spreads $+1$ over the **3 concepts with the largest lift** $\ell_c > 0$: the concepts most *specific* to X.
- **"less X"** spreads $-1$ over the **10 concepts with the largest contrast** $\kappa_c > 0$: the concepts X is *made of*.

The asymmetry is the main empirical result behind this design ([Section 11.5](#115-offline-check)). To add X, a few specific concepts suffice: their movies enter the list. To remove X, the edit has to push against every direction in which X movies differ from the catalogue, otherwise the collaborative neighbourhood brings X back. In the SAE code, a phrase like "superhero" is spread over many concepts. Its full contrast decoded through $W_{\mathrm{dec}}$ has cosine $0.75$ with the ELSA-space concept activation vector of X, against $0.33$ for its top-3 part.

**Relation to a closed-form text→concept map.** A ridge map from the movie×term matrix $T$ to the centred concept activations, $W = (T^{\top}T + \lambda I)^{-1} T^{\top}(C - \mu)$, gives a phrase with query vector $q$ the contrast $\kappa = qW$. In the dual form this is $\kappa = (qT^{\top})(TT^{\top} + \lambda I)^{-1}(C - \mu)$, which for $\lambda \to \infty$ becomes proportional to $(qT^{\top})(C - \mu) = \sum_i r_i (C_{i,\cdot} - \mu)$. That is exactly the TF-IDF-weighted mean contrast above. On the held-out benchmark the ridge map improved monotonically with $\lambda$: "less X" went from $0.34 / 0.13$ right / wrong direction at $\lambda = 0.1$ to $0.65 / 0.05$ at $\lambda = 100$, against $0.71 / 0.03$ for the limit. The plugin therefore uses the limit, which needs no inversion, no $\lambda$ and no vocabulary cap. A small $\lambda$ estimates the *partial* effect of a tag with the co-occurring tags held fixed, whereas a request like "superhero" means the *marginal* "movies like those tagged superhero".

Grounding does not depend on the participant, so the same phrase always yields the same slider values. Values of all phrases are summed, clipped to $[-1, 1]$ and dropped below $0.01$. They then act as slider values on the same concept sliders the participant sees ([Section 11.2](#112-the-operator-and-the-decoder)). The UI snaps them to its $0.05$ slider grid.

The term index is built once from `tags.csv` / `movies.csv` and cached as `data/text_index_<dataset>.npz`.

**Dense grounding (optional, `STEERING_TEXT_ENCODER`).** Word phrases can instead go through a sentence encoder (recommended: `BAAI/bge-small-en-v1.5`). Each movie gets a document: "<Title> (<year>). Genres: …. <plot> Tags: <its 20 most frequent tags>." Let $e_i$ be the document's embedding, $\tilde e_i = e_i - \bar e$ its centred version and $q_0$ the mean embedding of the concept labels, the centre of the query side. Four maps from the encoder's space onto the concepts are available (`STEERING_TEXT_MAP`): the fusion (the default) of a document map and a word map, each of which can also be used alone, and the ridge map. The text evidence variants T0–T2 of the thesis are a fifth option ([Section 14](#14-text-evidence-t0t2-text_evidence)); a study picks one per approach (`text_evidence`).

*Prototype map (`prototype`).* Each concept gets a prototype, the activation-weighted mean of the centred documents, and a phrase scores every concept by cosine:

$$
p_c = \frac{\sum_i C_{i,c}\, \tilde e_i}{\sum_i C_{i,c}}, \qquad
\ell_c(q) = \cos\big(\mathrm{enc}(q) - q_0,\; p_c\big).
$$

$\ell_c$ is used as the lift for both "more X" and "less X". The prototype map is the $\lambda \to \infty$ limit of the ridge map below, normalised per concept, so it needs no $\lambda$, no cross-validation and no $\sigma$. Because each concept's score is a cosine, a heavy-tailed concept (a franchise with a few movies and very large activations) cannot win a phrase by scale alone. With `all-MiniLM-L6-v2` and `bge-small-en-v1.5`, it was the best or tied variant on every grounding diagnostic: cross-validated text → concept AUC, and whether a concept's own label grounds onto it.

*Ridge map (`ridge`).* With $\tilde E$ the centred embedding matrix and $Z = (C - \mu)/\sigma$ the standardised concept activations, one ridge map from the encoder's space onto the concepts is fitted on the catalogue:

$$
W = (\tilde E^{\top}\tilde E + \lambda I)^{-1}\tilde E^{\top} Z, \qquad
\kappa(q) = \sigma \odot \big((\mathrm{enc}(q) - q_0)\, W\big),
$$

where $q_0$ is the mean embedding of the concept labels, the centre of the query side. $\kappa(q)$ is the predicted concept contrast of a movie the phrase describes. It replaces the TF-IDF contrast above; the slider values and the operator are unchanged. One difference in concept selection: "less X" also ranks by lift $\kappa_c/\sigma_c$. The map's errors are comparable on the standardised scale, so ranking by $\kappa = \sigma \odot \hat z$ would rank broad, high-$\sigma$ concepts by their noise.

This is the ridge map of the paragraph above with dense features in place of term counts. As $\lambda \to \infty$ it becomes $\kappa \propto \sum_i \langle \mathrm{enc}(q) - q_0, \tilde e_i\rangle (C_i - \mu)$, the similarity-weighted contrast. $\lambda$ minimises generalised cross-validation over the catalogue, so it is set by how well text predicts the concepts of held-out movies, not by any steering result.

*Word map (`words`).* The encoder finds the words, the tags give them meaning. Every term $w$ the words path can match has the contrast of the one-word phrase $w$ (its idf cancels in the weighted mean),

$$
\kappa_w = \frac{\sum_i (1 + \log c_{i,w})\, C_{i,\cdot}}{\sum_i (1 + \log c_{i,w})} - \mu .
$$

A phrase $q$ is a posterior over the terms in the encoder's space, and its contrast is the expectation:

$$
p(w \mid q) \propto \exp\!\big(\cos(\mathrm{enc}(q) - q_0,\; \mathrm{enc}(w) - q_0) / \tau\big) \quad (\text{the } k = 50 \text{ nearest terms}), \qquad
\kappa(q) = \sum_w p(w \mid q)\, \kappa_w .
$$

This is a kernel regression (Nadaraya 1964) with a von Mises–Fisher kernel on the encoder's sphere.
- A phrase that is a term reads as that term, exactly as on the words path. A typo or a paraphrase borrows its nearest terms.
- "More X" ranks by $\kappa_c(q)/\sigma_c$ and "less X" by $\kappa_c(q)$, as words do.
- $\tau$ is chosen from $\{0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1\}$ by leave-one-out on the vocabulary. Every term's standardised contrast is predicted from its neighbours, and the score is the cosine centred on the average term, so regressing to generic concepts scores 0. No steering phrase is seen; on MovieLens it chooses $\tau = 0.05$.
- The oracle that knows which term a phrase means is the special case $p(w \mid q) = 1$ for that term. The word map therefore leaves only one thing to the encoder: finding the term.

*Fusion (default, `fusion`).* The prototype map's and the word map's concept scores, each standardised over the concepts and summed:

$$
s_c(q) = \mathrm{std}\big(\ell(q)\big)_c + \mathrm{std}\big(s^{\mathrm{words}}(q)\big)_c ,
$$

where $\mathrm{std}(x)_c = (x_c - \bar x)/\mathrm{sd}(x)$ is taken over the concepts and $s^{\mathrm{words}}$ is the word map's score for the phrase's sign. The two sources complement each other: the documents carry phrase-level meaning (paraphrases), the words carry names, exact terms and typos.

**Why the fusion is the default.** The research benchmark measures the lever (thesis repo, `bench-taste/bench_e5.py`, E5/E5b): the change in the share of held-out-tagged movies on a real profile's next page, at equal disruption (25 % of the page replaced); 110 profiles, 127 phrases. Against the prototype map on full documents (0.089 "more" / 0.055 "less"):
- fusion: 0.103 / 0.064. It is the only map better for both signs: +0.014 [+0.006, +0.024] and +0.009 [+0.005, +0.014], 95 % CIs over target terms;
- word map alone: 0.101 / 0.061;
- the words path without an encoder: 0.095 / 0.060;
- a phrase grounded through the tags of the term it means: 0.129 / 0.079.

Negation never reaches the encoder: the parser strips the cue words and keeps the sign. Titles and exact concept labels still resolve as before. Each part of a map is cached as `data/text_map_<model>_<dataset>_<encoder>_<part>.npz` (`<part>` = `prototype`, `ridge` or `words`; the fusion uses the first and the last). An unreadable or outdated cache is rebuilt.

**Evidence.** Every phrase names up to three movies it was read as, and with the word map up to three terms. The interface shows them next to the concept badges ("“falling in love” read as: “falling love”, “fall love” — About Time · …"). A mis-reading is then visible before the list moves. The evidence is the part of the computation that weighs the movies, so it is faithful to the grounding rather than a separate search:

- prototype map: the largest $\langle \mathrm{enc}(q) - q_0, \tilde e_i \rangle$, the terms every prototype score averages;
- ridge map: the largest dual weights $\alpha_i = \tilde e_i (\tilde E^{\top}\tilde E + \lambda I)^{-1}(\mathrm{enc}(q) - q_0)$, with $\sum_i \alpha_i Z_i$ equal to the prediction;
- words: the largest TF-IDF matches $r_i$, the weights of the mean contrast;
- word map and fusion: the terms with the largest $p(w \mid q) \ge 0.05$, the weights of the expected contrast (the fusion also shows the prototype map's movies);
- a concept label: that concept's strongest movies; a title: the movie itself.

### 11.4 Steering suggestions

Suggestions are personalised from the participant's current profile. *Explore* chips name concepts the participant does not have yet. *Trim* chips name dominant concepts. Clicking a chip only appends "more/less <label>" to the text field; nothing is applied until the participant submits.

**Concept EASE over dataset users.** Each dataset user $u$ is represented like a participant after elicitation: $h_u$ is the mean embedding of the movies they rated at least $4.0$. It is encoded by the SAE and read as concept shares $\pi^{(u)}$ ([Section 11.1](#111-the-user-as-concept-shares)). With $G = \sum_u \pi^{(u)} \pi^{(u)\top}$, the closed form of EASE (Steck, 2019) gives

$$
P = (G + \lambda I)^{-1}, \qquad
B = I - P\, \mathrm{diag}(1 / \mathrm{diag}(P)), \qquad
\lambda = 0.5 \cdot \mathrm{mean}(\mathrm{diag}(G)),
$$

so $B_{cc} = 0$. This is collaborative filtering over concepts instead of items. The explore score of concept $c$ is $(\pi^{\top} B)_c$, computed over concepts with $\pi_c < 0.02$. $G$ needs one pass over `ratings.csv`; for `ml-32m-filtered` that is $\approx 31$k users and $2.95$M likes in about 3 s. It is cached as `data/concept_gram_<model>_<dataset>.npz` and rebuilt when the cluster ids change.

**Faithfulness filter.** Each candidate is previewed with the operator of [Section 11.2](#112-the-operator-and-the-decoder) at the study's $\alpha_{\max}$: $v_c = +1$ (a full step towards) for explore and $v_c = -1$ (a full step away) for trim. Under `latent-additive` the preview uses the additive edit of [Section 12](#12-latent-additive-steering-latent-additive) at the study's $\beta_{\mathrm{add}}$ instead, so the filter tests the edit the participant will get. The top-10 before and after are compared, excluding elicited and liked movies. A candidate is shown only if at least two movies **carrying the concept** ($C_{i,c} > 0$) enter the top-10 (explore) or leave it (trim). Without this check, a concept can pass "the list changed" while the movies that enter have nothing to do with its label. At most 4 explore and 2 trim chips are shown. The chip's tooltip previews up to 3 entering movies, those carrying the concept first.

Shown chips and clicks are logged as `ui-event`s with `source = "steering-suggestions"`.

### 11.5 Offline check

The design choices above were made on an offline benchmark that mirrors the app flow. It is a sanity check, not a substitute for the user study.

**Setup.**

- **Profiles:** 10 seed profiles (e.g. *Spider-Man*; *The Notebook* + *Pride & Prejudice*; *Toy Story* + *Finding Nemo*; *The Godfather* + *Goodfellas*).
- **Pages:** iteration 1 is the ELSA top-20. It is then excluded, as the app does, and iteration 2 is the next 20 after one request. The control is the next 20 without the request.
- **Requests:** "more X" and "less X" for 25 tag/genre terms (romance, horror, superhero, dystopia, heist, …).
- **Held-out effect:** tags are split by user. Grounding uses only even users' tags plus genres. The effect is measured with odd users' tags only, as the change in the share of the page tagged with X. This keeps the grounding from grading itself.
- **Reported metrics:** the share of requests that moved the page in the right or wrong direction, and the overlap with the control page. *Targeting* is effect / (replaced movies × room left), where $1$ means the replaced movies are X at the base rate, i.e. the request did not aim at X at all.

| Request | Design | Effect | Right / wrong direction | Overlap | Targeting |
| --- | --- | --- | --- | --- | --- |
| more X | top-3 lift, one step towards | $+0.40$ | $0.97 / 0.02$ | $0.40$ | $0.84$ |
| less X | top-3 lift, attenuation (previous design) | $+0.03$ | $0.43 / 0.08$ | $0.89$ | $0.68$ |
| less X | top-10 contrast, one step away (**current**) | $+0.07$ | $0.71 / 0.03$ | $0.83$ | $1.23$ |
| less X | *reference:* subtract the ELSA-space CAV of X (no SAE) | $+0.09$ | $0.75 / 0.01$ | $0.83$ | $1.39$ |

Removing is much harder than adding even for the best linear direction in ELSA space (the CAV row): the movies most similar to the user stay similar along most other directions. The current design gets close to that reference while staying inside the SAE concept space and the slider scale. Variants that were tried and rejected on the same benchmark:

- Bayesian conditioning of the shares on ¬X, $\pi'_c \propto \pi_c (1 - P(X \mid c))$: effect $+0.04$.
- Attenuation with max-normalised weights: $+0.06$, but $7$ % wrong direction.
- Fewer concepts for "less X": 3 / 5 / 7 concepts gave targeting $0.87 / 1.03 / 1.08$.
- A ridge text→concept map with finite $\lambda$ (see [Section 11.3](#113-grounded-text)): worse than its $\lambda \to \infty$ limit for every $\lambda \in \{0.1, 1, 10, 100\}$ on "less X", and equal at best on "more X".
- Raising with the dense contrast: $+0.05$ to $+0.07$ instead of $+0.40$.
- Decoding without the reconstruction error: stronger lowering, but with no edit, a *Spider-Man* profile's next page fell from $0.60$ to $0.35$ superhero movies, so the "no edit = ELSA" guarantee would be lost.

## 12. Latent additive steering (`latent-additive`)

`latent-additive` is the textbook latent steering edit (thesis, Eq. 2.11 and 2.12) on the same concept sliders as `latent-share`. Only the edit differs. The user state ([Section 11.1](#111-the-user-as-concept-shares)), the slider values $v_c$, the decoder ([Section 11.2](#112-the-operator-and-the-decoder)), grounded text ([Section 11.3](#113-grounded-text)) and the suggestions ([Section 11.4](#114-steering-suggestions)) are the same, and so are the initial list (pure ELSA) and the gating of grounded text and suggestions (`is_latent_strategy` in `constants.py`).

Source: `ShareSteering.edit_additive_from_cluster_values` in `recommendation/latent_steering.py`, selected by `operator="latent-additive"` in `LatentRuntime.rank` / `LatentRuntime.suggest` (`recommendation/latent_runtime.py`).

### 12.1 The edit

$$
z' = z + \beta_{\mathrm{add}} \sum_c v_c\, p_c, \qquad v_c \in [-1, 1].
$$

$p_c$ is the target of [Section 11.2](#112-the-operator-and-the-decoder): the user's own pattern inside the cluster, or the cluster's catalogue-mean pattern if the user has no mass there. It is always taken from the unedited code $z$, is non-negative and sums to $1$ over the cluster's neurons. $\beta_{\mathrm{add}}$ (`latent_additive_beta`) is measured in raw SAE activation units and is the same for every user.

- **Single unit.** For a single-unit concept, $p_c = e_j$, so the edit is exactly $z' = z + \alpha\, e_j$ with $\alpha = \beta_{\mathrm{add}} v_c$ (Eq. 2.11). For `TopKSAE-1024`, 556 of the 668 concepts are single units. Several concepts give Eq. 2.12; the units of a multi-unit concept are weighted by $p_c$.
- **No normalisation.** The edit has no scaling by the profile mass $m$, no $(1 - A)$ shrink, no caps, no clip and no re-applied TopK. A step towards a concept the user lacks adds active units beyond the $k$ of the code. A step away can push the code below zero: on a concept the user owns once $\beta_{\mathrm{add}} \lvert v_c \rvert$ exceeds the user's activation there, $\sum_{n \in M[c]} z_n$, and on a concept the user lacks immediately, along its prototype. The linear decoder handles both, as for the steps away of `latent-share`.
- **Superposition.** Clusters are disjoint, so the edit for several concepts, and its score change, is the sum of the single-concept ones, in any order.
- **Zero code.** Unlike the `latent-share` operator, there is no early return when $m = 0$: the edit still adds $\beta_{\mathrm{add}} v_c p_c$. The reported influence below then divides by $\max(m, 10^{-12})$ and reads *High*. This was not observed: the smallest mass in the sample of [Section 12.5](#125-the-default-value) is $9.8$.

### 12.2 Decoding

Decoding is the same as in [Section 11.2](#112-the-operator-and-the-decoder), with the reconstruction error kept: $h' = h + \sigma\, s\, (z' - z)\, W_{\mathrm{dec}}$. With no edit the list is therefore exactly the ELSA list.

Eq. 2.11 instead decodes the whole edited code, $(D_c \circ D_s)(z')$. The score change $\hat{e}_i^{\top} \sigma s\, (z' - z) W_{\mathrm{dec}}$ is the change a full decode gives under the same rescaling. Only the base differs: ELSA's own $h$ instead of the SAE reconstruction of it. So `latent-additive` applies the textbook *edit*, but not the literal textbook pipeline; [Section 11.5](#115-offline-check) shows that full decoding loses "no edit = ELSA".

### 12.3 Reported influence

`latent_additive_moved_share` is $\tfrac{1}{2}\lVert z' - z \rVert_1 / m$, the same formula as `latent_share_moved_share`, with the same labels: *Low* below $0.05$, *Medium* below $0.15$ and *High* otherwise. It is also reported as `steering_ratio`. Because the clusters are disjoint and each $p_c$ sums to $1$, it has a closed form (up to the float32 rounding of the catalogue prototypes):

$$
\tfrac{1}{2}\lVert z' - z \rVert_1 / m \;=\; \frac{\beta_{\mathrm{add}} \sum_c \lvert v_c \rvert}{2m}.
$$

One full slider, in either direction, at the default $\beta_{\mathrm{add}} = 3.7$ therefore reads *Low* only for $m > 37$ and *High* for $m < 12.3$: the label depends on the user's mass. Under `latent-share` a full step away always reports $\alpha_{\max}/2 = 0.10$, whatever the user, and a full step towards reports $\alpha_{\max}(1 - \pi_c)$.

The debug payload carries `latent_additive_beta`, `latent_additive_moved_share` and `latent_additive_cluster_values` in place of the three `latent_share_*` keys. All other keys, including `influence_level`, are the same.

### 12.4 Relation to `latent-share`

With $s_c = \alpha_{\max} v_c$ and $A = \sum_c \max(s_c, 0)$, the operator of [Section 11.2](#112-the-operator-and-the-decoder) is

$$
z'_{\mathrm{share}} \;=\; (1 - A)\, z + m\, \alpha_{\max} \sum_c v_c\, p_c \;=\; z'_{\mathrm{add}}\big|_{\beta_{\mathrm{add}} = \alpha_{\max} m} - A\, z,
$$

as long as neither cap binds, i.e. $A \le 0.95$ and $\alpha_{\max} \sum_{v_c < 0} \lvert v_c \rvert \le 1$. Therefore:

- **Steps away only** ($A = 0$): the two edits coincide when $\beta_{\mathrm{add}} = \alpha_{\max} m$. `latent-share` removes a fixed *fraction* of the user's mass, `latent-additive` a fixed *amount* of activation.
- **Steps towards:** `latent-share` also shrinks the whole profile by $(1 - A)$. It keeps the mass $m$, and a lone step raises the concept's share to $(1 - s_c)\pi_c + s_c$. `latent-additive` adds $\beta_{\mathrm{add}} v_c$ of mass and leaves the rest of the profile in place, so a lone step raises the share to $(\pi_c m + \beta_{\mathrm{add}} v_c) / (m + \beta_{\mathrm{add}} v_c)$.
- **Caps:** `latent-share` scales the positive steps to $A = 0.95$ and the negative steps to a total of $1$. `latent-additive` has no caps. At $\alpha_{\max} = 0.2$ the negative cap of `latent-share` binds once $\sum_{v_c < 0} \lvert v_c \rvert > 1 / \alpha_{\max} = 5$, for example with six sliders fully down. A "less X" phrase adds $-1$ in total, spread over up to 10 concepts. Beyond that point, the two edits differ even for steps away only.

The runtime clips each concept's accumulated slider value to $[-1, 1]$ ("Slider values" in [Section 11.2](#112-the-operator-and-the-decoder)). In cumulative mode, repeated presses on one concept therefore saturate at $\beta_{\mathrm{add}}$ of activation, just as they saturate at $\alpha_{\max}$ of the mass under `latent-share`.

### 12.5 The default value

`DEFAULT_LATENT_ADDITIVE_BETA = 3.7` $= 0.2 \times 18.5$. The value $18.5$ is the median code mass $m$ of seeds built the way a participant's seed is built. The sample is 2000 dataset users with at least 20 likes (rating $\ge 4$), and each seed is the mean embedding of 5 random liked movies. The spread of $m$ in that sample is $p_{10} = 14.5$, $p_{90} = 26.9$, minimum $9.8$.

For a typical user, a full slider therefore adds or removes as much activation at the concept as `latent-share` does at $\alpha_{\max} = 0.2$ ($\alpha_{\max} m = 3.7$ at the median); a full step away is then the same edit ([Section 12.4](#124-relation-to-latent-share)). The moved share of one full slider is $0.100$ at the median, $0.128$ at $p_{10}$ and $0.069$ at $p_{90}$, all *Medium*. Unlike $\alpha_{\max}$, $\beta_{\mathrm{add}}$ is not rescaled per user. Like $\alpha_{\max}$, it is not on the create-study form: it is set in the study's settings JSON, either at study level or per approach (`models[*].latent_additive_beta`).

**Comparing the operators.** `reranking_strategy` is study-level, so `latent-share` and `latent-additive` cannot be the two approaches of one study; a comparison needs separate studies. In side-by-side mode, the iterations use the active approach's knobs for both columns (`iteration_controller.py`), so a $\beta_{\mathrm{add}}$ set only on the second approach has no effect after the initial list.

---

## 13. Latent centroid steering (`latent-centroid`)

`latent-centroid` keeps everything of `latent-share` ([Section 11](#11-latent-share-steering-latent-share)): the concept sliders and their values $v_c \in [-1, 1]$, the user state, grounded text, the suggestions and the gating (`is_latent_strategy`). Only the step differs. It does not move mass between the SAE units of a concept; it moves the user's ELSA representation towards the movies that *activate* the concept.

Source: `ShareSteering.centroids`, `ShareSteering.centroid_shift` and `ShareSteering.edit_centroid_from_cluster_values` in `recommendation/latent_steering.py`, selected by `operator="latent-centroid"` in `LatentRuntime.rank` / `LatentRuntime.suggest`. The knob is `latent_centroid_beta` (study level or `models[*].latent_centroid_beta`), default `DEFAULT_LATENT_CENTROID_BETA = 2.15`.

### 13.1 The step

For every concept $c$, with $C_{ic}$ the concept activation of movie $i$ ([Section 1.1](#11-cluster-to-neuron-expansion)) and $\hat e_i$ its unit-norm ELSA embedding,

$$
\delta_c \;=\; \frac{\sum_i C_{ic}\, \hat e_i}{\sum_i C_{ic}} \;-\; \frac{1}{n}\sum_i \hat e_i ,
\qquad
h' \;=\; h + \beta_{\mathrm{cent}} \sum_c v_c\, \delta_c .
$$

$\delta_c$ is the activation-weighted centroid of the movies that activate the concept, minus the catalogue mean: a difference in means, computed once for all 668 concepts (`ShareSteering.centroids`, concepts × $d$). The step is the same direction for every user and linear in the values, so several sliders add up exactly, and $v = 0$ leaves $h$ unchanged.

**Why.** The concept labels were written from the movies that activate a unit ([`llm_labels`]). A step through the decoder raises other movies: over the 668 concepts, the 20 movies a decoder step raises most share a median of 0.10 of the 20 most activating movies, and they are markedly more popular; the centroid step shares 0.60 (thesis repo, `bench-taste/out/concept_effects.txt`). At equal disruption of the page the centroid step also moves the list further towards or away from held-out tagged movies than the operator, with the same slider values from the concepts' texts (`bench-taste/out/e8_bge-small-en-v1.5_fresh.txt`, decision D10). The step is the recommender form of difference-in-means steering (CAA, persona vectors) and of concept-activation-vector critiquing, with the examples chosen by the SAE instead of by hand.

### 13.2 As an edit of the code, and the decoding

The decoder $W_{\mathrm{dec}}$ ($d_s \times d$, $d_s = 1024 > d = 512$) has full row rank, so every $\delta_h$ is the decoding of some code change. The runtime uses the minimum-norm one,

$$
u \;=\; \frac{\delta_h\, W_{\mathrm{dec}}^{+}}{\sigma\, s}, \qquad z' = z + u, \qquad h' = h + \sigma\, s\, (z' - z)\, W_{\mathrm{dec}} = h + \delta_h ,
$$

with $W_{\mathrm{dec}}^{+}$ the pseudo-inverse (computed once) and $\sigma, s$ the user's standardisation and decoder scale of [Section 11.2](#112-the-operator-and-the-decoder). The decoding with the reconstruction error kept is therefore unchanged, `scores(state, z')` ranks by $\langle \hat e_i, h + \delta_h \rangle$, and no edit gives exactly the ELSA list. The check `max |u W_dec - delta| = 5e-16` is in `bench-taste/out/calibrate_centroid.txt`.

### 13.3 Reported influence

`latent_centroid_moved_share` is $\lVert \delta_h \rVert / \lVert h \rVert$, the relative size of the step in ELSA space; it is also `steering_ratio`. The L1 size of $u$ is not reported: the minimum-norm code edit spreads over all 1,024 units, and its L1 norm (about $2.4\, m$ for one full slider) says nothing about the list. The labels *Low* / *Medium* / *High* use thresholds of their own for this operator, $0.30$ and $0.90$ (`LATENT_INFLUENCE_THRESHOLDS`): for a typical seed of 5 movies ($\lVert h \rVert = 0.47$) one full slider on the median concept gives $0.57$ and a quarter slider $0.14$, so a quarter slider reads *Low*, one full slider *Medium* and two full sliders *High*, as under `latent-share`, where a full step away reports $0.10$.

### 13.4 The default value

$\beta_{\mathrm{cent}} = 2.15$ makes one full slider replace on average the same share of the top-20 page as `latent-share` at $\alpha_{\max} = 0.2$: $0.49$ against $0.50$ on the slider chapter's offline protocol (300 dataset users, seeds of 5 random likes, the 16 shown concepts moved one at a time; `bench-taste/calibrate_centroid.py`). At that value the page stays about as close to the user's taste ($0.735$ against $0.745$ of the unedited page's mean cosine), the replaced share no longer grows with the profile mass (correlation $+0.08$ against $+0.44$), a full step away replaces more ($0.59$ against $0.44$), and a quarter step replaces $0.21$ against $0.15$ with $9\,\%$ dead moves against $6\,\%$. The spread of the replaced share over moves is somewhat larger (CV $0.45$ against $0.38$), because $\lVert \delta_c \rVert$ differs between concepts (median $0.12$, from $0.09$ to $0.38$ between the 10th and 90th percentile).

**What is given up.** The reading of a slider as a *share* of the profile (Knots to Knobs) and the user's own within-concept pattern $p_c$: the step is a catalogue-wide direction. The concepts, their names and the sliders are the same.

## 14. Text evidence T0–T2 (`text_evidence`)

The thesis (Chapter 6, sections tx-request and tx-evidence) compares *what* a phrase is matched against. Each concept $c$ gets evidence from up to five sources $a$, and the variants add them up:

| Variant | Sources |
| --- | --- |
| `t0` | text: the concept's own "label: description" |
| `t1` | text, genres, plot, tags |
| `t2` | text, genres, plot, tags, reviews |

Source: `EvidenceConceptMap` in `recommendation/latent_steering.py`, loaded by `LatentRuntime` (`recommendation/latent_runtime.py`). The artifact is built offline in the thesis repo (`bench-taste/build_text_evidence.py` → `embed_text_evidence.py` → `build_evidence_map.py`); the app only reads it.

### 14.1 Supporting movies and records

The **supporting movies** $I_c$ of concept $c$ are the 20 movies with the largest positive activation $C_{ic}$ among the movies that have every source: genres (not "(no genres listed)"), a plot (`plots.csv`), at least one user tag (`tags.csv`) and at least 5 reviews in MovieLens Tag Genome 2021. A concept gets fewer than 20 if fewer qualify. The same movies serve T1 and T2, so T2 differs from T1 only by the reviews. Each supporting movie has one record per source:

- genres: "Genres: " + its genres;
- plot: the plot;
- tags: "Tags: " + its 20 most frequent tags (all users; `tags_even` uses only even-numbered users, for the benchmark's held-out tag check);
- reviews: at most 10 distinct reviews, ranked by `sha1("<movieId>:<line>")` (reproducible), each cut to 2,000 characters. The record's embedding is the mean of the reviews' unit embeddings.

Records and the concept texts are embedded on the encoder's document side; phrases and concept labels on the query side (`encoder_prefixes`).

### 14.2 Prototypes and the score

For a source $a \ne$ text, with $e_{i,a}$ movie $i$'s record embedding and $\tilde e_{i,a}$ the same centred on its mean over all supporting movies that have the record,

$$
p_{c,a} = \frac{\sum_{i \in I_c} C_{ic}\, \tilde e_{i,a}}{\sum_{i \in I_c} C_{ic}} ,
$$

over the supporting movies that have the record ($\mathrm{has}_{c,a}$ is true if there is any). For the text, $p_{c,\mathrm{text}}$ is the concept text's embedding centred on its mean over the 668 concepts. A phrase $q$ is centred on $q_0$, the mean query-side embedding of the concept labels, and compared with every prototype:

$$
\tilde q = \frac{\mathrm{enc}(q) - q_0}{\lVert \mathrm{enc}(q) - q_0 \rVert}, \qquad
z_{c,a}(q) = \frac{\cos(\tilde q, p_{c,a}) - m_a}{s_a}, \qquad
s_c(q) = \sum_{a \in \text{variant}} z_{c,a}(q),
$$

where $m_a, s_a$ are the mean and standard deviation of the cosines over the concepts with $\mathrm{has}_{c,a}$, and $z_{c,a} = 0$ for the others. Standardising per source puts the sources on one scale, so none wins by the spread of its cosines. The score does not depend on the phrase's sign: "more X" and "less X" rank the concepts the same way. As for every dense map, a phrase's slider step is then split over the 3 ("more") or 10 ("less") best concepts in proportion to $s_c$ ([Section 11.3](#113-grounded-text)).

**Evidence.** The participant sees the 3 supporting movies with the largest $C_{ic}$ of the best-scoring concept: the movies whose records the concept's prototype averages.

### 14.3 The artifact and the configuration

One file per encoder, `server/plugins/steering/data/text_map_<model>_<dataset>_<encoder>_evidence.npz` (the text map cache prefix + `_evidence`): `prototypes` (6 sources × 668 × $d$, rows not normalised), `has`, `query_mean` ($q_0$), `supporting` / `supporting_weight` (668 × 20 catalogue rows and $C_{ic}$, padded with −1 / 0), `item_ids`, `cluster_ids`, `encoder` and `stats_json`. The runtime refuses an artifact whose `encoder` differs from `STEERING_TEXT_ENCODER` or whose `cluster_ids` differ from the semantic clusters, and names `bench-taste/build_evidence_map.py` when the file is missing. For `BAAI/bge-small-en-v1.5` it holds 50,687 reviews of 5,098 supporting movies (Tag Genome 2021 has 2,624,608); 661 of the 668 concepts have 20 supporting movies, the smallest has 6.

The kind is the config key `text_evidence` ∈ {`fusion`, `prototype`, `ridge`, `words`, `t0`, `t1`, `t2`}, per approach (`models[*].text_evidence`), else study level, else the server's `STEERING_TEXT_MAP`, else `fusion` (`normalize_text_evidence` in `study_config.py`). The runtime keeps one grounder per kind, so approaches of one study can use different kinds; they share the tag index and the encoder. The kind of every grounded prompt is logged in the `text-steering-parsed` event (`text_evidence`). `GET /sae_steering/text-evidence-stats?kind=t2` returns the artifact's stats with `kind`, `sources` and `available`; the create page shows them under the "Text evidence" select.

## 15. Latent encoder steering (`latent-encoder`)

`latent-encoder` is the second step operator next to `latent-centroid` ([Section 13](#13-latent-centroid-steering-latent-centroid)): sliders, user state, grounded text, suggestions and gating are the same, and so is the way the step is decoded (the minimum-norm code edit whose decoding with the error kept is the step). Only the direction differs. The interface study keeps `latent-centroid`; this operator completes the framework.

Source: `ShareSteering.encoder_directions`, `encoder_shift` and `edit_encoder_from_cluster_values` in `recommendation/latent_steering.py`, selected by `operator="latent-encoder"`. Knob `latent_encoder_beta`, default `DEFAULT_LATENT_ENCODER_BETA = 12.0123`.

For a concept $c$ with units $M$, let $W_{e,M}$ be the encoder rows of $M$ ($|M| \times d$), $P = I - \mathbf{1}\mathbf{1}^\top/d$ the centring projector of the input standardisation and $w_c$ the concept's prototype over $M$ (non-negative, sums to 1). The direction is

$$d_c = (W_{e,M} P)^{+}\, w_c, \qquad W_{e,M}\, d_c = w_c, \qquad \mathbf{1}^\top d_c = 0,$$

the minimum-norm centred input change that raises the pre-activations of the units of $c$ by their prototype weights. It is computed once per SAE. The step is

$$h' = h + \beta\, \sigma_h \sum_c v_c\, d_c, \qquad v_c \in [-1, 1],$$

with $\sigma_h$ the per-user standard deviation of the standardisation (`UserState.sigma`), so the change in the standardised input is $\beta\, v\, d_c$. The reported moved share is $\lVert \delta_h \rVert / \lVert h \rVert$, with the centroid operator's influence bands.

**Default.** $\beta_{\mathrm{enc}} = 12.0123$ gives the same list change as `latent-share` at $\alpha_{\max} = 0.2$ (offline protocol M3, `bench-taste/out/spike_encoder_step.txt`).

## 16. Text-centroid: the request picks the examples (`text_evidence = "text-centroid"`)

Design A of the thesis text line. Instead of grounding a phrase on concepts ([Sections 11.3](#113-grounded-text), [14](#14-text-evidence-t0t2-text_evidence)), the phrase picks **example movies**, and the step is the centroid step ([Section 13](#13-latent-centroid-steering-latent-centroid)) with those movies in place of a concept's. No model is trained. The option is config-only (like the encoder option); the thesis decides whether the study uses it (a pre-registered gate), so the knobs below are **placeholders** until then.

Source: `recommendation/text_centroid.py` (the maths, numpy only), `LatentRuntime.text_centroid` and the `text_vector` argument of `rank` (`recommendation/latent_runtime.py`), `modalities/text_grounded.py` (`apply_text_centroid`), `service/iteration_controller.py` (`_with_text_vector`).

**Parsing (reused).** The request is split by `parse_request` into signed clauses; `read_intensity` gives the strength $s \in \{0.5, 1\}$ (intensity words may only weaken: "a bit", "a little", "slightly", "somewhat" give 0.5; "much", "very", "a lot", "really", "way" are dropped and ignored), and a negation ("no ... at all", "without any", "none") sets $-1$ on every concept of the phrase, whatever the phrase's weights (in design A it flips the vector with strength 1). A clause's cue words, intensity words and the config `stoplist` are dropped, and the rest is the phrase $q_p$ that is embedded; a clause with nothing left is skipped. The sign $\sigma_p \in \{+1, -1\}$ comes from the cue words, because a sentence encoder embeds "more X" and "less X" almost alike.

**The vector of a phrase.** With $\mathrm{enc}$ the app's sentence encoder (query side) and $q_0$ the artifact's neutral embedding (the mean query-side embedding of the concept labels), the query is centred and normalised, $\tilde q = (\mathrm{enc}(q) - q_0)/\lVert \mathrm{enc}(q) - q_0 \rVert$. The artifact holds one unit text vector $t_i$ per movie (reviews or documents, centred on their mean over the movies). $N_k(q)$ are the $k$ movies with the largest $\langle \tilde q, t_i \rangle$ (ties by catalogue order), and

$$d(q) = \sum_{i \in N_k(q)} w_i\, e_i - \bar e, \qquad w_i = \frac{1}{k} \ \text{(uniform)} \ \text{ or } \ \frac{\exp(\cos_i/\tau)}{\sum_{j \in N_k} \exp(\cos_j/\tau)} \ \text{(softmax)},$$

with $e_i$ the unit ELSA item embeddings and $\bar e$ their catalogue mean: the form of $\delta_c$ in Section 13 with the sentence choosing the examples.

**The step.** The request's vector is $d = \sum_p \sigma_p s_p\, d(q_p)$ (clauses add) and

$$h' = h + \beta\, d, \qquad \beta = \beta_{\mathrm{centroid}}\ (\texttt{latent\_centroid\_beta}),$$

added to the sliders' step in ELSA space and decoded as one edit (`rank(..., text_vector=d)`); a slider moved by the participant adds its $\beta\, v\, \delta_c$ on top. The vector is recomputed from the stored request at every recommendation (`last_text_steering.query`), so a new request replaces the old one and a reset drops it. It acts under the step operators `latent-centroid` and `latent-encoder`; under any other strategy the read-back below acts instead (as in snap mode).

**Interpretability.** (1) *Evidence:* per phrase the first `evidence_movies` movies of $N_k(q)$ in rank order. (2) *Read-back:* the vector read onto the concepts by least squares, $v_c = \langle \delta_c, d \rangle / \lVert \delta_c \rVert^2$, clipped to $[-1, 1]$, snapped to the slider grid, the `readback_top` concepts by $|v_c|$; the interface shows them as **read-only** slider values and they are **not** sent as adjustments (`display_only`). The logged `fidelity` is $\cos(d, \sum_c v_c \delta_c)$ over the shown concepts. (3) *Snap:* with `snap_to_sliders` the read-back values are the adjustments and act through the normal centroid step $\beta \sum_c v_c \delta_c$ instead of $\beta\, d$, so the participant can correct them.

**The artifact and the configuration.** One file per encoder, `data/text_centroid_<encoder>.npz`, built offline by `bench-taste/build_text_centroid_artifact.py` (numpy, seconds) from the existing embeddings: `movie_ids`, `vectors` (unit rows), `neutral`, `source` (`reviews`: movies with reviews; `doc`: title, genres, plot, tags) and `encoder`. The runtime refuses an artifact whose encoder differs from `STEERING_TEXT_ENCODER`. The config key `text_centroid` (study level; `models[*].text_centroid` over it) holds `k` (20), `source` (`reviews`), `weights` (`uniform`), `softmax_tau` (0.05), `stoplist`, `snap_to_sliders` (false), `readback_top` (5), `evidence_movies` (5); `source` names the artifact the study expects: the runtime refuses an artifact of the other source. The `text-steering-parsed` event logs `text_evidence = "text-centroid"` and `text_centroid` (source, k, weights, whether the read-back acted, the read-back values and their fidelity, per phrase the coefficient and the evidence movie ids).

## 17. Text-bridge: sentence, vector, bridge, SAE steering (`text_evidence = "text-bridge"`)

The thesis text line (PLAN_AMENDMENTS A11): one closed-form vector operation, no retrieval of concepts, no intensity tuning, no generative model at request time. The method and its knobs are **frozen by the thesis** (`bench-taste/out/text_bridge_freeze.txt`, chosen on development data only) and carried by the artifact; the config keys only select the form and may override for ablations.

Source: `recommendation/text_bridge.py` (the maths, numpy only), `LatentRuntime.text_bridge` (`recommendation/latent_runtime.py`), `modalities/text_grounded.py` (`apply_text_bridge`), `service/iteration_controller.py` (`_with_text_vector`). Artifact: `data/text_bridge_<encoder>.npz`, written by `bench-taste/build_text_bridge_artifact.py` from the freeze; the builder checks that the app's step equals the thesis benchmark's step (parity, cosine 1.000000 on 40 phrases).

**Clauses.** The request is split by the grounded text's parser into signed clauses ($\sigma_k = \pm 1$ from English cue words such as *less, no, not, without*); intensity words are removed and ignored (every clause has weight 1). The words left are read by a Unicode-aware tokenizer (so non-English words survive; cue words stay English).

**Request vector per clause.** $\tilde q_k = (\mathrm{enc}(q_k) - \bar q)/\lVert \mathrm{enc}(q_k) - \bar q \rVert$ with $\bar q$ the artifact's neutral mean (the mean of the 668 concept labels embedded the same way). The frozen bridge embeds the clause **like a document** (`query_prompt = false`: no query prompt).

**The bridge** $f$ maps the text space into the recommender's user space (512-d). Both forms are a difference in means with sentence-chosen weights:

$$\text{kernel (frozen): } f(\tilde q) = \sum_i \mathrm{softmax}_i\big(\beta\, z_i(\tilde q)\big)\, e_i - c,\qquad z_i = \frac{\langle \tilde x_i, \tilde q\rangle - \mathrm{mean}}{\mathrm{sd}},$$

over every artifact row (the 6,666 movies with user reviews, $\tilde x_i$ their centred Qwen3 review means; no top-$k$ cut), $c$ the mean of those movies' embeddings (`centre`), $\beta = 1$; **linear**: $f(\tilde q) = W^\top \tilde q$ (a spectral filter of the centred review-text matrix). Either form may project out a popularity direction $p$ (`popularity`, if stored): $f \leftarrow f - (f\cdot p)p$.

**SAE code, per clause.** With a dictionary $\hat D$ of unit-norm atoms $d_j$ (`atom_kind`: decoder rows `decoder` (frozen), per-unit centroids `unit`, per-concept centroids `concept`), each clause gets its own code $a_k = \mathrm{OMP}_K(\hat D, f(\tilde q_k))$ (frozen: signed, $K = 20$; `nonneg` selects non-negative OMP with NNLS refits). The logged **residual** is $\lVert f_k - \hat D a_k\rVert / \lVert f_k\rVert$: what the SAE cannot express of the clause.

**The step.** Every clause moves $h$ by one full slider step along its coded direction, with its sign:

$$h' = h + s \sum_k \sigma_k\, \frac{\hat D a_k}{\lVert \hat D a_k\rVert}, \qquad s = \texttt{step\_norm} = \beta_{\text{slider}} \cdot \mathrm{median}_c \lVert \delta_c\rVert = 0.2645 .$$

The step is added in ELSA space and decoded as one edit; `rank(..., text_vector=...)` receives step$/\beta$, so that its $\beta \cdot$ `text_vector` equals the step. `dictionary = "dense"` is the ablation without the SAE ($f_k$ in place of $\hat D a_k$). Needs a step operator (`latent-centroid` or `latent-encoder`); there is no slider path.

**Interface.** The sentence does **not** set the sliders and is not combined with them. The concepts it moved are shown read-only: the top `top_n` atoms by $|a_j|$ as labelled signed bars (an atom's label is the slider concept that holds its SAE unit). **Logged** (text-steering event, `text_bridge`): form, $\beta$, $K$, dictionary and atom kind, per clause the query, sign, code (atom id, label, signed coefficient) and residual, the step norm and the latency in ms of embedding, bridge and OMP.

---

## Appendix: What is configurable

Every numeric constant in the formulas above is either a **config key** (researcher can change it per study or per approach) or **hardcoded** (intentionally fixed in code). This table is the single source of truth; inline mentions only use the symbol.

| Symbol in formulas | Code name | Default | Scope | Read from |
| --- | --- | --- | --- | --- |
| $\alpha$ (slider amplification) | `SLIDER_AMPLIFICATION` | `2.0` | **hardcoded** | `constants.py` |
| $\beta$ (toggle magnitude) | `toggle_default_weight` | `0.65` | per-approach (study-level fallback) | `active_model` → `conf` |
| $w^\ast$ (text baseline) | `text_steering_weight` | `0.55` | per-approach (study-level fallback) | `active_model` → `conf` |
| `top-K` (text) | `text_steering_top_k` | `6` | per-approach (study-level fallback) | `active_model` → `conf` |
| text composition | `text_composition_mode` ∈ {`replace`, `add`, `intersect`} | `replace` | per-approach (study-level fallback `text_steering.composition_mode`) | `active_model` → `conf["text_steering"]` |
| $\mathrm{max\_chars}$ | `text_steering.max_query_chars` | `200` | study-level | `conf["text_steering"]` |
| $s$ (example strength) | `example_selection_weight` | `0.65` | per-approach (study-level fallback) | `active_model` → `conf` |
| `top-K` (examples) | `example_selection_top_k` | `6` | per-approach (study-level fallback) | `active_model` → `conf` |
| Examples merged with sliders? | `use_selected_movies_as_examples` | `false` | per-approach (study-level fallback) | `active_model` → `conf` |
| $\lambda$ (like weight for seed) | `selection_signal_weight` | `0.5` (or `0.25` with sliders/toggles/hybrid) | per-approach (study-level fallback) | `active_model` → `conf` |
| $K$ (`like_cap`) | — | `10` | **hardcoded** at the call site | `iteration_controller.py` |
| SAE checkpoint | `sae` | `DEFAULT_TOPK_SAE_MODEL_ID` | per-approach | `active_model` |
| Reranking strategy | `reranking_strategy` ∈ {`feature-conditioned`, `latent-perturbation`, `constrained-subset`, `latent-share`, `latent-additive`, `latent-centroid`, `latent-encoder`} | `feature-conditioned` | study-level | `conf` |
| $\alpha_{\max}$ (latent share) | `latent_share_alpha_max` | `0.20` | study-level (or per-approach via `models[*].latent_share_alpha_max`) | `conf` |
| $\beta_{\mathrm{add}}$ (latent additive) | `latent_additive_beta` | `3.7` | study-level (or per-approach via `models[*].latent_additive_beta`) | `active_model` → `conf` |
| $\beta_{\mathrm{cent}}$ (latent centroid) | `latent_centroid_beta` | `2.15` | study-level (or per-approach via `models[*].latent_centroid_beta`) | `active_model` → `conf` |
| $\beta_{\mathrm{enc}}$ (latent encoder) | `latent_encoder_beta` | `12.0123` | study-level (or per-approach via `models[*].latent_encoder_beta`) | `active_model` → `conf` |
| Text map / text evidence (grounded text) | `text_evidence` ∈ {`fusion`, `prototype`, `ridge`, `words`, `t0`, `t1`, `t2`, `text-centroid`} | `STEERING_TEXT_MAP`, else `fusion` | per-approach (study-level fallback) | `active_model` → `conf` |
| $k$, $w_i$, $\tau$, snap, read-back size (text-centroid, [Section 16](#16-text-centroid-the-request-picks-the-examples-text_evidence--text-centroid)) | `text_centroid` = {`k`, `source`, `weights`, `softmax_tau`, `stoplist`, `snap_to_sliders`, `readback_top`, `evidence_movies`} | 20, `reviews`, `uniform`, 0.05, see §16, false, 5, 5 (placeholders until the thesis gate) | study-level, per-approach over it (`models[*].text_centroid`) | `active_model` → `conf` |
| Step caps $0.95$ (towards) / $1.0$ (away), text concepts 3 ("more") / 10 ("less"), explore threshold $\pi_c < 0.02$, like threshold $4.0$, EASE $\lambda$ factor $0.5$, text `min_df` $3$ / title cutoff $0.75$, suggestions 4 explore + 2 trim, $\ge 2$ concept movies in the top-10 | `MAX_TOTAL_RAISE`, `MAX_TOTAL_LOWER`, `TEXT_RAISE_CONCEPTS`, `TEXT_LOWER_CONCEPTS`, `POSITIVE_RATING`, … | as shown | **hardcoded** | `recommendation/latent_steering.py` |
| $\alpha$ (latent perturbation) | `latent_perturbation_alpha` | `0.30` | study-level (or per-approach via `models[*].latent_perturbation_alpha`) | `conf` |
| $\tau$ (constrained subset) | `constrained_subset_tau` | `0.25` | study-level (or per-approach via `models[*].constrained_subset_tau`) | `conf` |
| $\gamma, c$ (`feature-conditioned`) | adaptive | computed per iteration from candidate-set quantiles | **hardcoded** | `recommendation/sae_recommender.py` |
| Token-match weights `2.5 / 1.25 / 0.75`, phrase bonus `3.0`, coverage term | — | as shown | **hardcoded** | `modalities/text.py` |
| Intensity ladder $\{0.65, 1.0, 1.35\}$, `_NEGATIVE_HINTS`, `_INTENSITY_*`, `_STOP_WORDS` | — | as shown | **hardcoded** | `modalities/text.py` |
| Weight bounds $[0.25, 0.95]$, $[0.1, 0.95]$ (text); $[0, 0.95]$ (examples); $[-0.95, 0.95]$ (text `add` mode) | — | as shown | **hardcoded** | `modalities/text.py`, `modalities/examples.py`, `routes/steering/actions.py` |
| Example score boost factor `0.6` | — | `0.6` | **hardcoded** | `modalities/examples.py` |
| Drop thresholds $10^{-3}$ (slider/toggle) and $10^{-4}$ (cluster expansion) | — | as shown | **hardcoded** | `modalities/*.py`, `recommendation/semantic_registry.py` |

*"Per-approach (study-level fallback)"* means that each approach in `conf["models"]` carries its own value; if it is unset on the approach, `normalize_study_config` copies the study-level value down before the iteration loop reads it. Researchers do not need to set both — the create-study form fills the approach values from the study-level defaults.
