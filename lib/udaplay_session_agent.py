from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from lib.udaplay_research_agent import (
    retrieve_game,
    evaluate_retrieval,
    game_web_search,
    initialize_rag,
    _get_vector_store,
)


class State(str, Enum):
    RETRIEVE = "retrieve"
    EVALUATE = "evaluate"
    WEB_SEARCH = "web_search"
    PERSIST = "persist"
    REPORT = "report"


@dataclass
class StepTrace:
    state: str
    tool: Optional[str] = None
    tool_input: Optional[Dict[str, Any]] = None
    tool_output_preview: Optional[Dict[str, Any]] = None


def _extract_explicit_title(question: str) -> Optional[str]:
    # Quoted: “...”, "...", '...'
    m = re.findall(r"[\"\“\”']([^\"\“\”']+)[\"\“\”']", question)
    if m:
        return m[0].strip() or None

    # Heuristic: look for known titles in local dataset via simple search keywords
    # Keep minimal; session memory is the main mechanism.
    return None


def _is_pronoun_followup(question: str) -> bool:
    q = question.casefold().strip()
    return any(q.startswith(p) for p in ["it ", "it?", "its ", "this ", "that ", "he ", "she ", "they ", "o ", "bu "]) or (
        " it " in q or " its " in q or " bu " in q
    )


class UdaPlaySessionAgent:
    """Stateful agent that can handle multiple queries in a session.

    - Maintains conversation state (last referenced game/company and prior Q/A)
    - Uses a state machine per question: retrieve → evaluate → web fallback → persist → report
    - Produces a structured report with tool usage trace and citations
    """

    def __init__(
        self,
        *,
        games_dir: str = "data/games",
        auto_ingest: bool = True,
    ):
        load_dotenv()
        self.games_dir = games_dir
        self.history: List[Dict[str, Any]] = []
        self.last_entity: Optional[str] = None
        self.last_entity_type: Optional[str] = None

        if auto_ingest:
            # Embeddings require OPENAI_API_KEY; if missing, we still allow web-only operation.
            try:
                initialize_rag(games_dir=games_dir)
            except Exception:
                pass

    def ask(self, question: str, k: int = 5) -> str:
        resolved_question, context_note = self._resolve_question(question)

        trace: List[StepTrace] = []
        retrieval: Optional[Dict[str, Any]] = None
        evaluation: Optional[Dict[str, Any]] = None
        web: Optional[Dict[str, Any]] = None

        state = State.RETRIEVE
        for _ in range(10):
            if state == State.RETRIEVE:
                trace.append(StepTrace(state=state.value, tool="retrieve_game", tool_input={"query": resolved_question, "k": k}))
                try:
                    retrieval = retrieve_game(query=resolved_question, k=k)
                except Exception as exc:
                    retrieval = {"hits": [], "error": f"retrieve_game failed: {type(exc).__name__}: {exc}"}
                trace[-1].tool_output_preview = self._preview_retrieval(retrieval)
                state = State.EVALUATE
                continue

            if state == State.EVALUATE:
                trace.append(
                    StepTrace(
                        state=state.value,
                        tool="evaluate_retrieval",
                        tool_input={"question": resolved_question, "retrieval": {"k": k, "hits": (retrieval or {}).get("hits", [])[:1]}},
                    )
                )
                evaluation = evaluate_retrieval(question=resolved_question, retrieval=retrieval or {})
                trace[-1].tool_output_preview = {
                    "intent": evaluation.get("intent"),
                    "confidence": evaluation.get("confidence"),
                    "should_web_search": evaluation.get("should_web_search"),
                    "reason": evaluation.get("reason"),
                    "top_hit": evaluation.get("top_hit"),
                }
                state = State.WEB_SEARCH if evaluation.get("should_web_search") else State.REPORT
                continue

            if state == State.WEB_SEARCH:
                trace.append(StepTrace(state=state.value, tool="game_web_search", tool_input={"query": resolved_question, "max_results": 5}))
                web = game_web_search(query=resolved_question, max_results=5)
                trace[-1].tool_output_preview = self._preview_web(web)
                state = State.PERSIST
                continue

            if state == State.PERSIST:
                self._persist_web_if_possible(resolved_question, web)
                trace.append(StepTrace(state=state.value, tool=None, tool_input=None, tool_output_preview={"persisted": bool(web and (web.get("answer") or "").strip())}))
                state = State.REPORT
                continue

            if state == State.REPORT:
                report = self._render_report(
                    question=question,
                    resolved_question=resolved_question,
                    context_note=context_note,
                    retrieval=retrieval,
                    evaluation=evaluation,
                    web=web,
                    trace=trace,
                )
                self._update_session_memory(question, retrieval, evaluation, web, report)
                return report

        fallback = "Agent failed to produce a report (state limit reached)."
        self.history.append({"question": question, "answer": fallback})
        return fallback

    def _resolve_question(self, question: str) -> Tuple[str, Optional[str]]:
        explicit = _extract_explicit_title(question)
        if explicit:
            self.last_entity = explicit
            self.last_entity_type = "game"
            return question, None

        if self.last_entity and _is_pronoun_followup(question):
            # Resolve pronoun follow-up by appending the last entity.
            resolved = f"{question.strip()} (context: {self.last_entity})"
            return resolved, f"Resolved follow-up using session context: {self.last_entity}"

        return question, None

    def _update_session_memory(
        self,
        question: str,
        retrieval: Optional[Dict[str, Any]],
        evaluation: Optional[Dict[str, Any]],
        web: Optional[Dict[str, Any]],
        report: str,
    ) -> None:
        # Update last_entity from top retrieval title if available.
        try:
            hits = (retrieval or {}).get("hits") or []
            if hits:
                meta = hits[0].get("metadata") or {}
                title = meta.get("title")
                if title:
                    self.last_entity = title
                    self.last_entity_type = "game"
        except Exception:
            pass

        self.history.append(
            {
                "question": question,
                "evaluation": evaluation,
                "used_web": bool(evaluation and evaluation.get("should_web_search")),
                "sources": self._collect_sources(retrieval, web),
                "report": report,
            }
        )

    def _collect_sources(self, retrieval: Optional[Dict[str, Any]], web: Optional[Dict[str, Any]]) -> List[str]:
        sources: List[str] = []
        hits = (retrieval or {}).get("hits") or []
        if hits:
            meta = hits[0].get("metadata") or {}
            if meta.get("title"):
                sources.append(f"local_json:{meta['title']}")
        if web:
            for r in (web.get("results") or [])[:8]:
                if r.get("url"):
                    sources.append(r["url"])
        return sources

    def _persist_web_if_possible(self, resolved_question: str, web: Optional[Dict[str, Any]]) -> None:
        if not web or web.get("error"):
            return
        answer = (web.get("answer") or "").strip()
        if not answer:
            return

        urls = [r.get("url") for r in (web.get("results") or []) if r.get("url")]
        store = _get_vector_store()
        doc_id = f"web:{abs(hash(resolved_question))}"
        metadata = {
            "title": "web_fact",
            "source": "tavily",
            "question": resolved_question[:200],
            "urls": json.dumps(urls, ensure_ascii=False)[:2000],
        }
        store.upsert_document(doc_id=doc_id, document=answer, metadata=metadata)

    def _preview_retrieval(self, retrieval: Dict[str, Any]) -> Dict[str, Any]:
        hits = (retrieval or {}).get("hits") or []
        if not hits:
            return {"hits": 0}
        top = hits[0]
        meta = top.get("metadata") or {}
        return {
            "hits": len(hits),
            "top_title": meta.get("title"),
            "top_distance": top.get("distance"),
            "top_source": meta.get("source"),
        }

    def _preview_web(self, web: Dict[str, Any]) -> Dict[str, Any]:
        if web.get("error"):
            return {"error": web.get("error")}
        results = web.get("results") or []
        urls = [r.get("url") for r in results if r.get("url")]
        ans = (web.get("answer") or "").strip()
        return {
            "has_answer": bool(ans),
            "results": len(results),
            "top_urls": urls[:3],
        }

    def _render_report(
        self,
        *,
        question: str,
        resolved_question: str,
        context_note: Optional[str],
        retrieval: Optional[Dict[str, Any]],
        evaluation: Optional[Dict[str, Any]],
        web: Optional[Dict[str, Any]],
        trace: List[StepTrace],
    ) -> str:
        hits = (retrieval or {}).get("hits") or []
        local_doc = hits[0].get("document") if hits else ""
        local_meta = hits[0].get("metadata") if hits else {}
        local_title = (local_meta or {}).get("title")
        local_source = (local_meta or {}).get("source")

        conf = float((evaluation or {}).get("confidence") or 0.0)
        used_web = bool(evaluation and evaluation.get("should_web_search"))
        web_answer = ((web or {}).get("answer") or "").strip() if web else ""

        answer = web_answer
        if not answer and local_doc:
            # Keep it simple: return the most relevant local document chunk.
            answer = local_doc
        if not answer:
            answer = "I couldn't find a reliable answer from the local dataset or web search."

        sources = self._collect_sources(retrieval, web)

        lines: List[str] = []
        lines.append("## Answer")
        lines.append(answer)
        lines.append("")
        lines.append("## Confidence")
        lines.append(f"- {conf}")
        lines.append("")
        lines.append("## Sources")
        if sources:
            for s in sources:
                lines.append(f"- {s}")
        else:
            lines.append("- (none)")

        lines.append("")
        lines.append("## Tool usage")
        if context_note:
            lines.append(f"- Context: {context_note}")
        lines.append(f"- Web fallback: {used_web}")
        if local_title:
            lines.append(f"- Top local hit: {local_title} ({local_source})")
        for step in trace:
            if step.tool:
                lines.append(f"- {step.state}: {step.tool} input={step.tool_input} output_preview={step.tool_output_preview}")
            else:
                lines.append(f"- {step.state}: output_preview={step.tool_output_preview}")

        if self.history:
            lines.append("")
            lines.append("## Session memory")
            lines.append(f"- Prior turns stored: {len(self.history)}")
            if self.last_entity:
                lines.append(f"- Last referenced: {self.last_entity}")
        return "\n".join(lines)
