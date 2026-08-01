from __future__ import annotations

import json
import re
from typing import Optional, List

from querygym import BaseReformulator, QueryItem, ReformulationResult, register_method


@register_method("contrastive_qr")
class ContrastiveQR(BaseReformulator):
    """
    ContrastiveQR: Document-space contrastive query reformulation.

    Operates in a single dense mode controlled by cfg.params["mode"]
    (always "dense"): outputs full natural-language queries. The positive
    query is a richly expanded sentence targeting the true intent; negative
    queries are standalone distractor queries. Output is JSON with keys
    "positive_query" (str) and "negative_queries" (list[str]).

    The positive query can be generated two ways, controlled by
    cfg.params["positive_method"]:
      - "prompt" (default): single LLM call with _DENSE_POSITIVE_TEMPLATE
        that expands the query toward the primary intent only.
      - "prf": expand toward the primary intent using terminology from
        up to ``prf_positive_k`` (default 3) on-intent PRF snippets
        selected from the original-query top-``prf_k`` pool. Requires
        retrieved-doc contexts (pipeline auto-fetches them).

    Pipeline:
        Phase I:   Intent & Distractor Identification
        Phase II:  Positive generation (full query)
        Phase III: Negative generation (full queries)
        Phase IV:  Integration (JSON)
    """

    VERSION = "1.1"
    REQUIRES_CONTEXT = False
    CONCATENATION_STRATEGY = "generated_only"

    # ------------------------------------------------------------------ #
    # Shared prompts
    # ------------------------------------------------------------------ #

    _SYSTEM_PROMPT = (
        "You are an expert search query analyst specializing in intent "
        "disambiguation and contrastive query reformulation. You always "
        "respond with valid JSON only — no markdown fences, no commentary."
    )

    _INTENT_TEMPLATE = (
        "Analyze the following search query and identify:\n"
        "1. The PRIMARY user intent (most likely meaning the user wants).\n"
        "2. Two to three DISTRACTOR meanings caused by polysemy, "
        "adjacent topics, or common misconceptions.\n\n"
        "Query: \"{query}\"\n\n"
        "Respond ONLY with a JSON object:\n"
        '{{"primary_intent": "<concise description of the true intent>", '
        '"distractors": ["<distractor 1>", "<distractor 2>", ...]}}'
    )

    # PRF-grounded Phase I: distractors are anchored in the ACTUAL candidate
    # pool (top-k docs the original query retrieved) instead of guessed from the
    # query text alone. This makes the negative queries target topics that are
    # genuinely present among the retrieved docs — i.e. the false-positives the
    # contrastive penalty must demote — rather than hypothetical polysemy that
    # may not exist in the corpus.
    _INTENT_TEMPLATE_PRF = (
        "Analyze the following search query together with the documents that a "
        "retriever actually returned for it, and identify:\n"
        "1. The PRIMARY user intent (most likely meaning the user wants).\n"
        "2. Two to three DISTRACTOR meanings. Each distractor MUST correspond to "
        "a topic that ACTUALLY APPEARS in the retrieved documents below but does "
        "NOT match the primary intent (off-target themes, wrong senses, or "
        "adjacent topics that are present in the candidate pool). Prefer "
        "distractors you can point to in these documents over hypothetical ones. "
        "If the documents look uniformly on-topic, return fewer (or no) "
        "distractors rather than inventing them.\n\n"
        "Query: \"{query}\"\n\n"
        "Retrieved documents (candidate pool):\n{contexts}\n\n"
        "Respond ONLY with a JSON object:\n"
        '{{"primary_intent": "<concise description of the true intent>", '
        '"distractors": ["<distractor 1>", "<distractor 2>", ...]}}'
    )

    # Per-snippet character cap when embedding retrieved docs into the PRF Phase I
    # prompt, to keep the prompt bounded regardless of corpus document length.
    _PRF_SNIPPET_MAX_CHARS = 400

    # ------------------------------------------------------------------ #
    # Dense-mode prompts (full natural-language queries)
    # ------------------------------------------------------------------ #

    _DENSE_POSITIVE_TEMPLATE = (
        "Given a user's original query and its identified primary intent, "
        "generate a single rich expanded query that precisely targets "
        "ONLY the primary intent. Include synonyms, related terms, and "
        "specificity markers that will maximize retrieval precision for this intent.\n\n"
        "Original query: \"{query}\"\n"
        "Primary intent: \"{primary_intent}\"\n\n"
        "Respond ONLY with a JSON object:\n"
        '{{"positive_query": "<expanded query string>"}}'
    )

    _DENSE_NEGATIVE_TEMPLATE = (
        "For each distractor meaning below, write a fully-formed standalone "
        "search query as if a real user were searching for that distractor topic. "
        "Each query should be keyword-rich and unambiguously target its distractor.\n\n"
        "Original query: \"{query}\"\n"
        "Distractors:\n{distractors_list}\n\n"
        "Respond ONLY with a JSON object:\n"
        '{{"negative_queries": ["<query for distractor 1>", "<query for distractor 2>", ...]}}'
    )

    _DENSE_POSITIVE_TEMPLATE_PRF = (
        "Given a user's original query, its identified primary intent, and "
        "a few retrieved documents that match that intent, "
        "generate a single rich expanded query that precisely targets ONLY "
        "the primary intent. Prefer terminology, entities, and short phrases "
        "that APPEAR in the documents below — so the expansion uses corpus "
        "vocabulary rather than invented paraphrase.\n\n"
        "Original query: \"{query}\"\n"
        "Primary intent: \"{primary_intent}\"\n\n"
        "On-intent retrieved documents (use terminology from these):\n"
        "{contexts}\n\n"
        "Respond ONLY with a JSON object:\n"
        '{{"positive_query": "<expanded query string>"}}'
    )

    # Select which PRF pool docs match the primary intent (for positive=prf).
    _SELECT_ON_INTENT_DOCS_TEMPLATE = (
        "Given a search query's primary intent, its distractors, and numbered "
        "retrieved documents, pick up to {k} document numbers whose content "
        "best matches the PRIMARY intent. Exclude documents that mainly "
        "reflect a distractor meaning. If fewer than {k} clearly match, "
        "return fewer — do not pad with off-intent docs.\n\n"
        "Original query: \"{query}\"\n"
        "Primary intent: \"{primary_intent}\"\n"
        "Distractors:\n{distractors_list}\n\n"
        "Retrieved documents:\n{contexts}\n\n"
        "Respond ONLY with a JSON object:\n"
        '{{"on_intent_docs": [<1-based document numbers>]}}'
    )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def reformulate(
        self, q: QueryItem, contexts: Optional[List[str]] = None
    ) -> ReformulationResult:
        mode = self.cfg.params.get("mode", "dense")
        temperature = float(self.cfg.llm.get("temperature", 0.7))
        max_tokens = int(self.cfg.llm.get("max_tokens", 512))

        # --- Phase I: Intent & Distractor Identification (shared) ---
        # PRF grounding: when enabled and the caller supplied retrieved-doc
        # contexts for this query, feed the top docs into the intent/distractor
        # prompt so distractors are drawn from the real candidate pool.
        prf_grounded = bool(self.cfg.params.get("prf_grounded", False))
        prf_contexts = list(contexts) if contexts else []
        prf_used = prf_grounded and bool(prf_contexts)
        if prf_used:
            intent_prompt = self._INTENT_TEMPLATE_PRF.format(
                query=q.text, contexts=self._format_prf_contexts(prf_contexts)
            )
        else:
            intent_prompt = self._INTENT_TEMPLATE.format(query=q.text)

        msgs_step1 = [
            {"role": "system", "content": self._SYSTEM_PROMPT},
            {"role": "user", "content": intent_prompt},
        ]
        raw_step1 = self.llm.chat(msgs_step1, temperature=temperature, max_completion_tokens=max_tokens)
        step1 = self._safe_json_parse(raw_step1)

        if step1 is None:
            return self._fallback_result(q, raw_step1, "step1_parse_error", mode)

        primary_intent = step1.get("primary_intent", q.text)
        if not isinstance(primary_intent, str):
            primary_intent = q.text
        distractors = step1.get("distractors", [])
        if not isinstance(distractors, list):
            distractors = []

        if not distractors:
            return self._fallback_result(q, raw_step1, "no_distractors_identified", mode)

        distractors_formatted = "\n".join(
            f"  {i + 1}. {d}" for i, d in enumerate(distractors)
        )

        return self._reformulate_dense(
            q, primary_intent, distractors, distractors_formatted,
            raw_step1, temperature, max_tokens, prf_used,
            prf_contexts=prf_contexts,
        )

    # ------------------------------------------------------------------ #
    # Dense pipeline
    # ------------------------------------------------------------------ #

    def _reformulate_dense(
        self,
        q: QueryItem,
        primary_intent: str,
        distractors: List[str],
        distractors_formatted: str,
        raw_step1: str,
        temperature: float,
        max_tokens: int,
        prf_used: bool = False,
        prf_contexts: Optional[List[str]] = None,
    ) -> ReformulationResult:
        """Phase II-IV for dense retrievers: full natural-language queries."""

        positive_method = str(self.cfg.params.get("positive_method", "prompt")).lower()

        # --- Phase II: Positive Query ---
        expansion_query = ""
        prf_positive_used = False
        prf_positive_doc_idxs: List[int] = []
        raw_step2_select = ""

        if positive_method == "prf":
            ctx_list = list(prf_contexts) if prf_contexts else []
            prf_pos_k = int(self.cfg.params.get("prf_positive_k", 3))
            if ctx_list:
                on_intent, prf_positive_doc_idxs, raw_step2_select = (
                    self._select_on_intent_contexts(
                        q.text,
                        primary_intent,
                        distractors_formatted,
                        ctx_list,
                        prf_pos_k,
                        temperature,
                        max_tokens,
                    )
                )
                pos_prompt = self._DENSE_POSITIVE_TEMPLATE_PRF.format(
                    query=q.text,
                    primary_intent=primary_intent,
                    contexts=self._format_prf_contexts(on_intent),
                )
                prf_positive_used = True
            else:
                # No snippets available: degrade to plain intent expansion.
                pos_prompt = self._DENSE_POSITIVE_TEMPLATE.format(
                    query=q.text, primary_intent=primary_intent
                )
        elif positive_method == "prompt":
            pos_prompt = self._DENSE_POSITIVE_TEMPLATE.format(
                query=q.text, primary_intent=primary_intent
            )
        else:
            raise ValueError(
                f"Unknown positive_method '{positive_method}' "
                "(choose 'prompt' or 'prf')"
            )
        msgs = [
            {"role": "system", "content": self._SYSTEM_PROMPT},
            {"role": "user", "content": pos_prompt},
        ]
        raw_step2 = self.llm.chat(msgs, temperature=temperature, max_completion_tokens=max_tokens)
        step2 = self._safe_json_parse(raw_step2)

        if step2 is None:
            return self._fallback_result(q, raw_step2, "step2_parse_error", "dense")

        expansion_query = step2.get("positive_query", q.text)
        if not isinstance(expansion_query, str) or not expansion_query.strip():
            expansion_query = q.text

        positive_query = expansion_query

        # --- Phase III: Negative Queries ---
        msgs = [
            {"role": "system", "content": self._SYSTEM_PROMPT},
            {"role": "user", "content": self._DENSE_NEGATIVE_TEMPLATE.format(
                query=q.text, distractors_list=distractors_formatted
            )},
        ]
        raw_step3 = self.llm.chat(msgs, temperature=temperature, max_completion_tokens=max_tokens)
        step3 = self._safe_json_parse(raw_step3)

        if step3 is None:
            return self._fallback_result(q, raw_step3, "step3_parse_error", "dense")

        negative_queries = step3.get("negative_queries", [])
        if not isinstance(negative_queries, list):
            negative_queries = []

        # --- Phase IV: JSON assembly ---
        output = {
            "positive_query": positive_query,
            "negative_queries": negative_queries,
        }
        reformulated_str = json.dumps(output, ensure_ascii=False)

        return ReformulationResult(
            qid=q.qid,
            original=q.text,
            reformulated=reformulated_str,
            metadata={
                "mode": "dense",
                "positive_method": positive_method,
                "prf_grounded": prf_used,
                "prf_positive": prf_positive_used,
                "prf_positive_doc_idxs": prf_positive_doc_idxs if prf_positive_used else None,
                "primary_intent": primary_intent,
                "distractors": distractors,
                "positive_query": positive_query,
                "negative_queries": negative_queries,
                "raw_step1": raw_step1,
                "raw_step2_select": raw_step2_select or None,
                "raw_step2": raw_step2,
                "raw_step3": raw_step3,
            },
        )

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _select_on_intent_contexts(
        self,
        query: str,
        primary_intent: str,
        distractors_formatted: str,
        contexts: List[str],
        k: int,
        temperature: float,
        max_tokens: int,
    ) -> tuple[List[str], List[int], str]:
        """Pick up to ``k`` on-intent PRF snippets for the positive prompt.

        Asks the LLM which 1-based doc numbers match ``primary_intent`` (not
        distractors). Falls back to the first ``k`` retrieval-ranked snippets
        if parsing fails or the model returns nothing usable.

        Returns ``(selected_snippets, zero_based_indices, raw_llm_output)``.
        """
        k = max(1, int(k))
        numbered = self._format_prf_contexts(contexts)
        msgs = [
            {"role": "system", "content": self._SYSTEM_PROMPT},
            {"role": "user", "content": self._SELECT_ON_INTENT_DOCS_TEMPLATE.format(
                k=k,
                query=query,
                primary_intent=primary_intent,
                distractors_list=distractors_formatted,
                contexts=numbered,
            )},
        ]
        raw = self.llm.chat(msgs, temperature=temperature, max_completion_tokens=max_tokens)
        parsed = self._safe_json_parse(raw)
        idxs: List[int] = []
        if isinstance(parsed, dict):
            raw_idxs = parsed.get("on_intent_docs", [])
            if isinstance(raw_idxs, list):
                seen = set()
                for x in raw_idxs:
                    try:
                        i = int(x)
                    except (TypeError, ValueError):
                        continue
                    # 1-based from the prompt → 0-based into contexts
                    if 1 <= i <= len(contexts) and (i - 1) not in seen:
                        seen.add(i - 1)
                        idxs.append(i - 1)
                    if len(idxs) >= k:
                        break
        if not idxs:
            idxs = list(range(min(k, len(contexts))))
        selected = [contexts[i] for i in idxs]
        return selected, idxs, raw

    @classmethod
    def _format_prf_contexts(cls, contexts: List[str]) -> str:
        """Render retrieved-doc snippets as a numbered block for the PRF prompt.

        Each snippet is whitespace-collapsed and truncated to
        ``_PRF_SNIPPET_MAX_CHARS`` so a few long corpus documents cannot blow
        past the model's context window. Empty/whitespace-only snippets are
        skipped.
        """
        lines: List[str] = []
        for ctx in contexts:
            text = " ".join(str(ctx).split())
            if not text:
                continue
            if len(text) > cls._PRF_SNIPPET_MAX_CHARS:
                text = text[: cls._PRF_SNIPPET_MAX_CHARS].rstrip() + "..."
            lines.append(f"  {len(lines) + 1}. {text}")
        return "\n".join(lines)

    @staticmethod
    def _safe_json_parse(text: str) -> Optional[dict]:
        """Parse JSON from LLM output, stripping markdown fences and whitespace."""
        if not text:
            return None

        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, ValueError):
            pass
        # Fallback: decode the first complete JSON object from the first '{'.
        # A greedy {.*} match spans to the LAST '}' and fails when the model
        # appends prose (or a second brace) after otherwise-valid JSON. Only a
        # dict is a valid result (callers do data.get(...)); otherwise give up.
        start = cleaned.find("{")
        if start != -1:
            try:
                obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
                if isinstance(obj, dict):
                    return obj
            except (json.JSONDecodeError, ValueError):
                pass
        return None

    def _fallback_result(
        self, q: QueryItem, raw_output: str, error_type: str, mode: str
    ) -> ReformulationResult:
        """Fallback when an LLM step fails to parse."""
        fallback = json.dumps(
            {"positive_query": q.text, "negative_queries": []},
            ensure_ascii=False,
        )
        return ReformulationResult(
            qid=q.qid,
            original=q.text,
            reformulated=fallback,
            metadata={"error": error_type, "raw_output": raw_output, "mode": mode},
        )
