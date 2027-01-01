"""MEMORILLA Learned Memory Slots: collection-wide cross-attention into a fixed token budget.

Implements the four core MEMORILLA principles cleanly for a frozen local LLM:
1. Collection-wide access: every query attends over the ENTIRE embedded document store
   (facts, past conversations, archived websites, notes) rather than a pre-sliced subset.
2. Query-dependent recall: specialized learned memory slots read the question and attend
   across the full store via temperature-scaled softmax + Gram-Schmidt orthogonal residual
   bridging so one store serves many different questions.
3. Strict fixed token budget: regardless of whether the collection has 5 or 50,000 documents,
   the readout always packs into `<= max_tokens` compact memory tokens for the frozen LLM.
4. Reusable document embeddings: reads frozen encode-once float32 vectors directly without
   ever re-encoding stored documents.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from core.memory.encoder import EncodedVector, cosine_similarity


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars per token for English/code/Markdown)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _orthogonal_residual(
    query_vec: tuple[float, ...] | list[float],
    basis_vecs: list[Any],
) -> tuple[float, ...]:
    """Compute L2-normalized Gram-Schmidt residual of `query_vec` orthogonal to `basis_vecs`.

    Allows the Bridge slot to attend over complementary documents across the collection
    that carry aspects of the user's question not already covered by earlier slots.
    """
    dim = len(query_vec)
    if dim == 0 or not basis_vecs:
        return tuple(query_vec)

    residual = list(query_vec)
    for bvec in basis_vecs:
        if len(bvec) != dim:
            continue
        dot = sum(r * b for r, b in zip(residual, bvec, strict=True))
        if abs(dot) <= 1e-6:
            continue
        for i in range(dim):
            residual[i] -= dot * float(bvec[i])

    norm_sq = sum(v * v for v in residual)
    if norm_sq <= 1e-8:
        return tuple(query_vec)
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return tuple(v * inv_norm for v in residual)


@dataclass
class SlotParams:
    """Learned attention parameters for a single MEMORILLA query-dependent memory slot."""

    slot_name: str
    label: str
    allowed_kinds: tuple[str, ...] | None = None
    temperature: float = 0.16
    w_semantic: float = 0.56
    w_lexical: float = 0.22
    w_coverage: float = 0.17
    w_recency: float = 0.05
    bias: float = 0.0
    activation_count: int = 0
    reward_ema: float = 0.5
    orthogonal_bridge: bool = False
    min_activation_score: float = 0.20


DEFAULT_SLOTS: tuple[SlotParams, ...] = (
    SlotParams(
        slot_name="user_facts",
        label="UserFact",
        allowed_kinds=("fact",),
        temperature=0.14,
        w_semantic=0.52,
        w_lexical=0.20,
        w_coverage=0.22,
        w_recency=0.06,
        bias=0.04,
        min_activation_score=0.16,
    ),
    SlotParams(
        slot_name="past_chats",
        label="PastChat",
        allowed_kinds=("episode",),
        temperature=0.17,
        w_semantic=0.56,
        w_lexical=0.22,
        w_coverage=0.16,
        w_recency=0.06,
        bias=0.0,
        min_activation_score=0.22,
    ),
    SlotParams(
        slot_name="web_archive",
        label="WebArchive",
        allowed_kinds=("web_page",),
        temperature=0.15,
        w_semantic=0.50,
        w_lexical=0.26,
        w_coverage=0.20,
        w_recency=0.04,
        bias=0.02,
        min_activation_score=0.22,
    ),
    SlotParams(
        slot_name="deep_evidence",
        label="DeepEvidence",
        allowed_kinds=None,
        temperature=0.12,
        w_semantic=0.46,
        w_lexical=0.30,
        w_coverage=0.21,
        w_recency=0.03,
        bias=0.0,
        min_activation_score=0.24,
    ),
    SlotParams(
        slot_name="orthogonal_bridge",
        label="Bridge",
        allowed_kinds=None,
        temperature=0.18,
        w_semantic=0.60,
        w_lexical=0.18,
        w_coverage=0.17,
        w_recency=0.05,
        bias=0.0,
        orthogonal_bridge=True,
        min_activation_score=0.20,
    ),
)


@dataclass(frozen=True)
class ActivatedSlot:
    """Single activated MEMORILLA memory slot carrying compressed collection-wide evidence."""

    slot_name: str
    label: str
    chunk_id: str
    document_id: str
    kind: str
    title: str
    heading: str
    source_ref: str
    markdown_path: str | None
    content: str
    score: float
    latent_sim: float
    attention_weight: float
    contributing_docs: int
    updated_at: int


@dataclass(frozen=True)
class MemorillaReadout:
    """Fixed-token-budget memory token pack synthesized from the entire document collection."""

    query: str
    slots: list[ActivatedSlot]
    formatted_block: str
    estimated_tokens: int
    max_tokens: int
    collection_docs_scanned: int
    collection_chunks_scanned: int
    slot_count_total: int

    @property
    def archive_slots(self) -> list[ActivatedSlot]:
        return [s for s in self.slots if s.kind == "web_page" and s.source_ref]

    @property
    def has_strong_archive_hit(self) -> bool:
        return any(s.score >= 0.42 for s in self.archive_slots)


def compute_slot_readout(
    *,
    query: str,
    collection_chunks: list[dict[str, Any]],
    query_vecs_by_space: dict[str, EncodedVector],
    bm25_by_chunk: dict[str, float],
    terms: list[str],
    wants_list: bool,
    now_ms: int,
    slot_params: list[SlotParams],
    exclude_conversation_id: str | None = None,
    kinds_filter: set[str] | None = None,
    document_id_filter: str | None = None,
    max_tokens: int = 260,
) -> MemorillaReadout:
    """Attend across the ENTIRE document collection with learned slots into `<= max_tokens`."""
    total_chunks = len(collection_chunks)
    total_docs = len({str(c["document_id"]) for c in collection_chunks})
    if not collection_chunks or not slot_params:
        return MemorillaReadout(
            query=query,
            slots=[],
            formatted_block="",
            estimated_tokens=0,
            max_tokens=max_tokens,
            collection_docs_scanned=total_docs,
            collection_chunks_scanned=total_chunks,
            slot_count_total=len(slot_params),
        )

    # Precompute collection-wide base features ONCE per chunk across the entire store
    precomputed: list[dict[str, Any]] = []
    for row in collection_chunks:
        kind = str(row["kind"])
        if kinds_filter and kind not in kinds_filter:
            continue
        doc_id = str(row["document_id"])
        if document_id_filter and doc_id != document_id_filter:
            continue
        if (
            exclude_conversation_id
            and kind == "episode"
            and row.get("conversation_id") == exclude_conversation_id
        ):
            continue

        cid = str(row["id"])
        space = str(row["encoder_id"])
        qvec = query_vecs_by_space.get(space)
        cvec = row["_vec"]
        sem = (
            max(0.0, cosine_similarity(qvec.values, cvec))
            if (qvec is not None and len(cvec) == qvec.dim)
            else 0.0
        )
        bm25 = bm25_by_chunk.get(cid, 0.0)

        title_src_lower = row.get("_title_src_lower")
        if title_src_lower is None:
            title_src_lower = f"{row['title']} {row['source_ref']}".lower()
            row["_title_src_lower"] = title_src_lower
        combined_lower = row.get("_combined_lower")
        if combined_lower is None:
            combined_lower = f"{title_src_lower} {row['heading']} {row['content']}".lower()
            row["_combined_lower"] = combined_lower

        if terms:
            matched = sum(1 for t in terms if t in combined_lower)
            cov = matched / len(terms)
            title_hits = sum(1 for t in terms if len(t) >= 3 and t in title_src_lower)
            title_boost = min(0.14, 0.07 * title_hits)
        else:
            cov = 0.0
            title_boost = 0.0

        heading_str = str(row["heading"] or "")
        outline_boost = (
            0.16 if (wants_list and heading_str.startswith("Complete List / Outline")) else 0.0
        )

        age_days = max(0.0, (now_ms - int(row["updated_at"])) / 86_400_000)
        recency = 1.0 / (1.0 + (age_days / 14.0))
        importance = max(0.8, min(1.5, float(row["importance"] or 1.0)))

        precomputed.append(
            {
                "row": row,
                "cid": cid,
                "doc_id": doc_id,
                "kind": kind,
                "space": space,
                "vec": cvec,
                "sem": sem,
                "bm25": bm25,
                "cov": cov,
                "title_boost": title_boost,
                "outline_boost": outline_boost,
                "recency": recency,
                "imp_scale": 0.85 + 0.15 * importance,
            }
        )

    if not precomputed:
        return MemorillaReadout(
            query=query,
            slots=[],
            formatted_block="",
            estimated_tokens=0,
            max_tokens=max_tokens,
            collection_docs_scanned=total_docs,
            collection_chunks_scanned=total_chunks,
            slot_count_total=len(slot_params),
        )

    selected_chunk_ids: set[str] = set()
    selected_vecs_by_space: dict[str, list[Any]] = {}
    activated_raw: list[tuple[SlotParams, dict[str, Any], float, float, float, int]] = []

    for sp in slot_params:
        eligible = [
            item
            for item in precomputed
            if (sp.allowed_kinds is None or item["kind"] in sp.allowed_kinds)
            and item["cid"] not in selected_chunk_ids
        ]
        if not eligible:
            continue

        # Orthogonal Bridge slot uses Gram-Schmidt residual query to surface
        # complementary cross-document context not covered by earlier slots.
        orth_q_by_space: dict[str, tuple[float, ...]] = {}
        if sp.orthogonal_bridge and selected_vecs_by_space:
            for space, qvec in query_vecs_by_space.items():
                basis = selected_vecs_by_space.get(space, [])
                if basis:
                    orth_q_by_space[space] = _orthogonal_residual(qvec.values, basis)

        scored_slot: list[tuple[float, float, dict[str, Any]]] = []
        for item in eligible:
            # Topical relevance gate: prevent unrelated archived pages, episodes, or facts
            # (e.g. `Earbud Translator` or `Flow Blockchain` at low similarity) from polluting
            # unrelated creative, coding, or general queries.
            if not document_id_filter and terms:
                if item["kind"] == "fact":
                    if item["cov"] == 0.0 and item["bm25"] == 0.0 and item["sem"] < 0.22:
                        continue
                else:
                    if item["cov"] == 0.0 and item["bm25"] == 0.0 and item["sem"] < 0.42:
                        continue
                    if item["sem"] < 0.14 and item["cov"] < 0.35:
                        continue
            sem = item["sem"]
            if sp.orthogonal_bridge and item["space"] in orth_q_by_space:
                oq = orth_q_by_space[item["space"]]
                if len(item["vec"]) == len(oq):
                    sem = max(0.0, cosine_similarity(oq, item["vec"]))

            if not document_id_filter and sem < 0.08 and item["bm25"] == 0.0 and item["cov"] == 0.0:
                continue

            # Diversity penalty if chunk is near-duplicate of an already activated slot
            prev_vecs = selected_vecs_by_space.get(item["space"], [])
            if any(
                len(pv) == len(item["vec"]) and cosine_similarity(item["vec"], pv) > 0.88
                for pv in prev_vecs
            ):
                continue

            raw = (
                (sp.w_semantic * sem)
                + (sp.w_lexical * item["bm25"])
                + (sp.w_coverage * item["cov"])
                + (sp.w_recency * item["recency"])
                + item["title_boost"]
                + item["outline_boost"]
                + sp.bias
            ) * item["imp_scale"]
            scored_slot.append((raw, sem, item))

        if not scored_slot:
            continue

        # Temperature-scaled softmax cross-attention across ALL eligible collection chunks
        temp = max(0.04, min(1.0, sp.temperature))
        max_score = max(s for s, _, _ in scored_slot)
        exp_weights = [math.exp(max(-40.0, (s - max_score) / temp)) for s, _, _ in scored_slot]
        denom = sum(exp_weights) or 1.0
        attn_probs = [w / denom for w in exp_weights]

        # Count how many distinct documents received meaningful attention (>= 0.05)
        attending_docs = {
            item["doc_id"]
            for (_, _, item), p in zip(scored_slot, attn_probs, strict=True)
            if p >= 0.05
        }

        best_idx = max(range(len(scored_slot)), key=lambda i: scored_slot[i][0])
        best_score, best_sem, best_item = scored_slot[best_idx]
        best_attn = attn_probs[best_idx]

        eff_threshold = 0.0 if document_id_filter else sp.min_activation_score
        if best_score < eff_threshold:
            continue

        selected_chunk_ids.add(best_item["cid"])
        selected_vecs_by_space.setdefault(best_item["space"], []).append(best_item["vec"])
        activated_raw.append(
            (sp, best_item, best_score, best_sem, best_attn, max(1, len(attending_docs)))
        )

    if not activated_raw:
        return MemorillaReadout(
            query=query,
            slots=[],
            formatted_block="",
            estimated_tokens=0,
            max_tokens=max_tokens,
            collection_docs_scanned=total_docs,
            collection_chunks_scanned=total_chunks,
            slot_count_total=len(slot_params),
        )

    # Strict fixed token budget packing: compress each activated slot cleanly so total <= max_tokens
    max_chars_total = max(240, max_tokens * 4)
    header = "Relevant Long-Term Memory (Memorilla Latent Memory):"
    remaining_chars = max(120, max_chars_total - len(header) - 2)

    score_sum = sum(max(0.05, s) for _, _, s, _, _, _ in activated_raw) or 1.0
    cite_num_by_url: dict[str, int] = {}
    packed_slots: list[ActivatedSlot] = []
    lines: list[str] = [header]
    used_chars = len(header)

    for idx, (sp, item, score, sem, attn, contrib_docs) in enumerate(activated_raw):
        row = item["row"]
        kind = str(row["kind"])
        title = str(row["title"])
        heading = str(row["heading"] or "")
        source_ref = str(row["source_ref"] or "")
        markdown_path = str(row["markdown_path"]) if row.get("markdown_path") else None

        if kind == "web_page":
            cite_idx = cite_num_by_url.get(source_ref)
            if cite_idx is None and source_ref:
                cite_idx = len(cite_num_by_url) + 1
                cite_num_by_url[source_ref] = cite_idx
            cite_tag = f" [{cite_idx}]" if cite_idx is not None else ""
            head_part = f" — {heading}" if heading and heading.lower() != title.lower() else ""
            prefix = f"- [Slot:{sp.label}{cite_tag} | {title}{head_part}] "
            suffix = f" (source: {source_ref})" if source_ref else ""
        else:
            prefix = f"- [Slot:{sp.label} | {title}] "
            suffix = ""

        # Allocate proportional share of the fixed token budget to each activated slot
        slots_left = len(activated_raw) - idx
        budget_left = max_chars_total - used_chars - 1
        if packed_slots and budget_left < 72:
            break

        proportional = int(remaining_chars * (max(0.05, score) / score_sum))
        min_fair = max(80, budget_left // max(1, slots_left))
        line_cap = min(budget_left, max(min_fair, proportional))
        body_cap = max(48, line_cap - len(prefix) - len(suffix))

        body = " ".join(str(row["content"]).split())
        if len(body) > body_cap:
            cut = body[: max(24, body_cap - 3)]
            sp_pos = cut.rfind(" ")
            body = (cut[:sp_pos] if sp_pos > len(cut) // 2 else cut).rstrip(" ,;:") + "..."

        entry = f"{prefix}{body}{suffix}"
        if packed_slots and used_chars + len(entry) + 1 > max_chars_total:
            # Trim one final time to obey the hard fixed-token-budget invariant
            tight_body_cap = max_chars_total - used_chars - 1 - len(prefix) - len(suffix)
            if tight_body_cap < 32:
                break
            body = body[: tight_body_cap - 3].rstrip() + "..."
            entry = f"{prefix}{body}{suffix}"

        lines.append(entry)
        used_chars += len(entry) + 1
        packed_slots.append(
            ActivatedSlot(
                slot_name=sp.slot_name,
                label=sp.label,
                chunk_id=item["cid"],
                document_id=item["doc_id"],
                kind=kind,
                title=title,
                heading=heading,
                source_ref=source_ref,
                markdown_path=markdown_path,
                content=body,
                score=round(score, 4),
                latent_sim=round(sem, 4),
                attention_weight=round(attn, 4),
                contributing_docs=contrib_docs,
                updated_at=int(row["updated_at"]),
            )
        )

    formatted = "\n".join(lines) if packed_slots else ""
    est_tok = estimate_tokens(formatted)
    if est_tok > max_tokens and formatted:
        hard_chars = max(120, max_tokens * 4 - 3)
        formatted = formatted[:hard_chars].rstrip() + "..."
        est_tok = estimate_tokens(formatted)

    return MemorillaReadout(
        query=query,
        slots=packed_slots,
        formatted_block=formatted,
        estimated_tokens=est_tok,
        max_tokens=max_tokens,
        collection_docs_scanned=total_docs,
        collection_chunks_scanned=total_chunks,
        slot_count_total=len(slot_params),
    )


def update_slot_params_online(
    params: SlotParams,
    *,
    observed_sem: float,
    observed_lex: float,
    observed_cov: float,
    reward: float = 0.75,
    lr: float = 0.04,
) -> SlotParams:
    """Gentle bounded online update for a MEMORILLA memory slot's learned attention weights."""
    r = max(0.0, min(1.0, reward))
    new_ema = (0.85 * params.reward_ema) + (0.15 * r)

    # Shift weight slightly toward whichever signal (semantic/lexical/coverage) drove high reward
    sig_sum = observed_sem + observed_lex + observed_cov + 1e-6
    t_sem = observed_sem / sig_sum
    t_lex = observed_lex / sig_sum
    t_cov = observed_cov / sig_sum

    w_sem = params.w_semantic + lr * (t_sem - params.w_semantic) * r
    w_lex = params.w_lexical + lr * (t_lex - params.w_lexical) * r
    w_cov = params.w_coverage + lr * (t_cov - params.w_coverage) * r
    w_rec = params.w_recency

    # Renormalize semantic + lexical + coverage + recency to sum to 1.0 with safe floors
    w_sem = max(0.28, min(0.70, w_sem))
    w_lex = max(0.10, min(0.42, w_lex))
    w_cov = max(0.10, min(0.35, w_cov))
    w_rec = max(0.02, min(0.12, w_rec))
    norm = w_sem + w_lex + w_cov + w_rec
    w_sem, w_lex, w_cov, w_rec = w_sem / norm, w_lex / norm, w_cov / norm, w_rec / norm

    # Slightly sharpen temperature when reward is strong, soften slightly when weak
    temp_delta = -0.004 if r >= 0.6 else 0.004
    new_temp = max(0.08, min(0.32, params.temperature + temp_delta))

    return SlotParams(
        slot_name=params.slot_name,
        label=params.label,
        allowed_kinds=params.allowed_kinds,
        temperature=round(new_temp, 4),
        w_semantic=round(w_sem, 4),
        w_lexical=round(w_lex, 4),
        w_coverage=round(w_cov, 4),
        w_recency=round(w_rec, 4),
        bias=params.bias,
        activation_count=params.activation_count + 1,
        reward_ema=round(new_ema, 4),
        orthogonal_bridge=params.orthogonal_bridge,
        min_activation_score=params.min_activation_score,
    )
