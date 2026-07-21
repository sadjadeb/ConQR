from __future__ import annotations

import json
import re
from typing import Optional, List

from querygym import BaseReformulator, QueryItem, ReformulationResult, register_method


@register_method("contrastive_qr")
class ContrastiveQR(BaseReformulator):
    """
    ContrastiveQR: Document-space contrastive query reformulation.

    Supports two retriever modes controlled by cfg.params["mode"]:

      - "dense" (default): Outputs full natural-language queries. The positive
        query is a richly expanded sentence targeting the true intent; negative
        queries are standalone distractor queries. Output is JSON with keys
        "positive_query" (str) and "negative_queries" (list[str]).

        The positive query can be generated two ways, controlled by
        cfg.params["positive_method"]:
          - "prompt" (default): single LLM call with _DENSE_POSITIVE_TEMPLATE
            that expands the query toward the primary intent.
          - "mugi": delegate positive generation to QueryGym's MuGI method
            (multi pseudo-document generation + adaptive query repetition).
            MuGI expands the original query text; the primary intent is not fed
            in. MuGI options can be tuned via cfg.params["mugi"] (a dict, e.g.
            {"num_docs": 5, "mode": "zs", "parallel": True}). Sparse mode always
            uses the keyword prompt regardless of this setting.

      - "sparse": Outputs keyword vocabularies formatted as a Boolean query
        suitable for lexical retrievers (BM25, etc.). The LLM generates a
        positive keyword set (V_pos) and a negative keyword set (V_neg),
        then the class assembles them into:
          (orig OR pos_kw1 OR pos_kw2 ...) NOT (neg1 OR neg2 ...)
        Output is a plain Boolean query string.

    Pipeline (both modes share Phase I):
        Phase I:   Intent & Distractor Identification
        Phase II:  Positive generation (dense=full query, sparse=keyword set)
        Phase III: Negative generation (dense=full queries, sparse=keyword set)
        Phase IV:  Integration (dense=JSON, sparse=Boolean string)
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

    # ------------------------------------------------------------------ #
    # Sparse-mode prompts (keyword sets for Boolean queries)
    # ------------------------------------------------------------------ #

    _SPARSE_POSITIVE_TEMPLATE = (
        "Given the search query and its primary intent, generate a set of "
        "highly specific keywords and short phrases (1-2 words each) that are "
        "synonymous with or strongly related to the PRIMARY intent ONLY. "
        "These will be used as positive anchoring terms in a Boolean retrieval query.\n\n"
        "Original query: \"{query}\"\n"
        "Primary intent: \"{primary_intent}\"\n\n"
        "Respond ONLY with a JSON object:\n"
        '{{"positive_keywords": ["<keyword1>", "<keyword2>", ...]}}'
    )

    _SPARSE_NEGATIVE_TEMPLATE = (
        "For EACH distractor meaning below, generate the most discriminative "
        "keywords (1-2 words each) that act as signatures for that irrelevant "
        "topic. These terms will be EXCLUDED from retrieval results via Boolean NOT. "
        "Combine all distractor keywords into a single flat list.\n\n"
        "Original query: \"{query}\"\n"
        "Distractors:\n{distractors_list}\n\n"
        "Respond ONLY with a JSON object:\n"
        '{{"negative_keywords": ["<keyword1>", "<keyword2>", ...]}}'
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

        if mode == "sparse":
            return self._reformulate_sparse(
                q, primary_intent, distractors, distractors_formatted,
                raw_step1, temperature, max_tokens, prf_used,
            )
        else:
            return self._reformulate_dense(
                q, primary_intent, distractors, distractors_formatted,
                raw_step1, temperature, max_tokens, prf_used,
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
    ) -> ReformulationResult:
        """Phase II-IV for dense retrievers: full natural-language queries."""

        positive_method = str(self.cfg.params.get("positive_method", "prompt")).lower()

        # --- Phase II: Positive Query ---
        if positive_method == "mugi":
            positive_query, raw_step2 = self._generate_positive_mugi(q, temperature, max_tokens)
            if not positive_query.strip():
                positive_query = q.text
        else:
            msgs = [
                {"role": "system", "content": self._SYSTEM_PROMPT},
                {"role": "user", "content": self._DENSE_POSITIVE_TEMPLATE.format(
                    query=q.text, primary_intent=primary_intent
                )},
            ]
            raw_step2 = self.llm.chat(msgs, temperature=temperature, max_completion_tokens=max_tokens)
            step2 = self._safe_json_parse(raw_step2)

            if step2 is None:
                return self._fallback_result(q, raw_step2, "step2_parse_error", "dense")

            positive_query = step2.get("positive_query", q.text)
            if not isinstance(positive_query, str) or not positive_query.strip():
                positive_query = q.text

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
                "primary_intent": primary_intent,
                "distractors": distractors,
                "positive_query": positive_query,
                "negative_queries": negative_queries,
                "raw_step1": raw_step1,
                "raw_step2": raw_step2,
                "raw_step3": raw_step3,
            },
        )

    # ------------------------------------------------------------------ #
    # Sparse pipeline
    # ------------------------------------------------------------------ #

    def _reformulate_sparse(
        self,
        q: QueryItem,
        primary_intent: str,
        distractors: List[str],
        distractors_formatted: str,
        raw_step1: str,
        temperature: float,
        max_tokens: int,
        prf_used: bool = False,
    ) -> ReformulationResult:
        """Phase II-IV for sparse/lexical retrievers: Boolean keyword query."""

        # --- Phase II: Positive Keywords ---
        msgs = [
            {"role": "system", "content": self._SYSTEM_PROMPT},
            {"role": "user", "content": self._SPARSE_POSITIVE_TEMPLATE.format(
                query=q.text, primary_intent=primary_intent
            )},
        ]
        raw_step2 = self.llm.chat(msgs, temperature=temperature, max_completion_tokens=max_tokens)
        step2 = self._safe_json_parse(raw_step2)

        if step2 is None:
            return self._fallback_result(q, raw_step2, "step2_parse_error", "sparse")

        positive_keywords = step2.get("positive_keywords", [q.text])
        if not isinstance(positive_keywords, list):
            positive_keywords = [q.text]

        # --- Phase III: Negative Keywords ---
        msgs = [
            {"role": "system", "content": self._SYSTEM_PROMPT},
            {"role": "user", "content": self._SPARSE_NEGATIVE_TEMPLATE.format(
                query=q.text, distractors_list=distractors_formatted
            )},
        ]
        raw_step3 = self.llm.chat(msgs, temperature=temperature, max_completion_tokens=max_tokens)
        step3 = self._safe_json_parse(raw_step3)

        if step3 is None:
            return self._fallback_result(q, raw_step3, "step3_parse_error", "sparse")

        negative_keywords = step3.get("negative_keywords", [])
        if not isinstance(negative_keywords, list):
            negative_keywords = []

        # --- Phase IV: Boolean Integration ---
        # Split original query terms into semantic groups for the AND clause
        query_terms = q.text.strip().split()
        boolean_query = self._build_boolean_query(
            query_terms, positive_keywords, negative_keywords
        )

        return ReformulationResult(
            qid=q.qid,
            original=q.text,
            reformulated=boolean_query,
            metadata={
                "mode": "sparse",
                "prf_grounded": prf_used,
                "primary_intent": primary_intent,
                "distractors": distractors,
                "positive_keywords": positive_keywords,
                "negative_keywords": negative_keywords,
                "boolean_query": boolean_query,
                "raw_step1": raw_step1,
                "raw_step2": raw_step2,
                "raw_step3": raw_step3,
            },
        )

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    # Defaults applied when positive_method="mugi". Override per-key via
    # cfg.params["mugi"]. temperature/max_tokens default high to preserve
    # MuGI's intended pseudo-document diversity and length.
    _MUGI_DEFAULTS = {
        "num_docs": 5,
        "mode": "zs",
        "parallel": True,
        "temperature": 1.0,
        "max_tokens": 1024,
    }

    def _generate_positive_mugi(self, q: QueryItem, temperature: float, max_tokens: int):
        """
        Generate the dense positive query via QueryGym's MuGI method.

        Reuses this reformulator's LLM client and prompt bank so MuGI's prompts
        (mugi.zeroshot.v1 / mugi.fewshot.v1) resolve from the same bundle.
        Returns (positive_query, raw_metadata_json) where the second element is
        a JSON string of MuGI's metadata for inspection/persistence.
        """
        from querygym import MethodConfig
        from querygym.methods.mugi import MuGI

        mugi_params = dict(self._MUGI_DEFAULTS)
        overrides = self.cfg.params.get("mugi")
        if isinstance(overrides, dict):
            mugi_params.update(overrides)

        mugi_cfg = MethodConfig(
            name="mugi",
            params=mugi_params,
            llm={
                **self.cfg.llm,
                "temperature": mugi_params.get("temperature", temperature),
                "max_completion_tokens": mugi_params.get("max_tokens", max_tokens),
            },
            seed=self.cfg.seed,
            retries=self.cfg.retries,
        )
        mugi = MuGI(mugi_cfg, self.llm, self.prompts)
        result = mugi.reformulate(q)
        return result.reformulated, json.dumps(result.metadata, ensure_ascii=False)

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
    def _build_boolean_query(
        query_terms: List[str],
        positive_keywords: List[str],
        negative_keywords: List[str],
    ) -> str:
        """
        Assemble a Boolean query string from keyword sets.

        Format:
          (original_terms OR pos_kw1 OR pos_kw2 ...) NOT (neg_kw1 OR neg_kw2 ...)

        Original query terms and positive keywords are merged into a single
        OR group (deduplicated, case-insensitive); negative keywords form a
        trailing NOT group.

        NOTE: this string is a human-readable representation saved for inspection.
        Sparse retrieval does NOT execute it as a string (Pyserini's bag-of-words
        search would treat NOT/parentheses as ordinary terms); it builds a real
        BooleanQuery with MUST_NOT clauses via retrieval.bm25_boolean_search.
        """
        # Merge original terms into positive set (deduplicated, case-insensitive)
        seen = set()
        all_positive = []
        for term in query_terms + positive_keywords:
            key = term.lower().strip()
            if key and key not in seen:
                seen.add(key)
                all_positive.append(term.strip())

        if not all_positive:
            # No usable positive terms: avoid emitting a degenerate "()" clause.
            return " ".join(query_terms).strip()
        pos_clause = "(" + " OR ".join(all_positive) + ")"

        if negative_keywords:
            neg_deduped = []
            neg_seen = set()
            for kw in negative_keywords:
                key = kw.lower().strip()
                if key and key not in neg_seen:
                    neg_seen.add(key)
                    neg_deduped.append(kw.strip())
            neg_clause = " NOT (" + " OR ".join(neg_deduped) + ")"
        else:
            neg_clause = ""

        return pos_clause + neg_clause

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
        if mode == "sparse":
            fallback = q.text
        else:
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
