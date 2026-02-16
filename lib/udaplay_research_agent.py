from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from lib.llm import LLM
from lib.messages import SystemMessage, UserMessage
from lib.tooling import tool
from lib.vector_store_manager import VectorStoreManager


_vector_store: Optional[VectorStoreManager] = None


def _get_vector_store() -> VectorStoreManager:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStoreManager(
            persist_dir=os.getenv("UDAPLAY_CHROMA_DIR", ".udaplay_chroma"),
            collection_name=os.getenv("UDAPLAY_CHROMA_COLLECTION", "udaplay_games"),
        )
    return _vector_store


def initialize_rag(games_dir: str = "data/games") -> Dict[str, Any]:
    """Ingest local JSON game files into the vector store."""
    store = _get_vector_store()
    return store.ingest_games_from_dir(games_dir=games_dir)


def _detect_intent(question: str) -> str:
    q = question.casefold()
    if "release" in q or "when" in q or "ne zaman" in q or "çık" in q:
        return "release_date"
    if "platform" in q or "launched" in q or "hangi platform" in q:
        return "platforms"
    if "develop" in q or "who made" in q or "kim geliştirdi" in q or "kim yaptı" in q:
        return "developer"
    if "publisher" in q or "published" in q or "yayın" in q:
        return "publisher"
    if "genre" in q or "type of game" in q or "tür" in q:
        return "genres"
    if "description" in q or "what is" in q or "nedir" in q:
        return "description"
    if "right now" in q or "currently" in q or "working on" in q or "şu an" in q:
        return "time_sensitive"
    return "general"


def _extract_titles_from_question(question: str) -> List[str]:
    # quoted title: “...”, "...", '...'
    m = re.findall(r"[\"\“\”']([^\"\“\”']+)[\"\“\”']", question)
    return [t.strip() for t in m if t.strip()]


@tool
def retrieve_game(query: str, k: int = 5) -> Dict[str, Any]:
    """Semantic search over the local game dataset (RAG primary retrieval)."""
    store = _get_vector_store()
    return store.semantic_search(query=query, k=k)


@tool
def evaluate_retrieval(question: str, retrieval: Dict[str, Any]) -> Dict[str, Any]:
    """Assess retrieval quality and decide whether to fall back to web search."""
    intent = _detect_intent(question)
    hits: List[Dict[str, Any]] = (retrieval or {}).get("hits") or []
    if not hits:
        return {
            "intent": intent,
            "confidence": 0.05,
            "should_web_search": True,
            "reason": "No local matches returned from vector store.",
        }

    top = hits[0]
    dist = top.get("distance")
    meta = top.get("metadata") or {}

    # Distance thresholds are heuristic; smaller distance implies better match.
    if isinstance(dist, (int, float)):
        if dist <= 0.35:
            base = 0.9
        elif dist <= 0.6:
            base = 0.7
        elif dist <= 0.9:
            base = 0.45
        else:
            base = 0.25
    else:
        base = 0.6

    # Title match boost
    title = str(meta.get("title") or "")
    q_norm = question.casefold()
    if title and title.casefold() in q_norm:
        base = min(0.95, base + 0.1)

    # If the question is time-sensitive, prefer web.
    time_sensitive = intent == "time_sensitive"
    should_web = time_sensitive or base < 0.75

    return {
        "intent": intent,
        "confidence": round(float(base), 2),
        "should_web_search": bool(should_web),
        "reason": "Time-sensitive question" if time_sensitive else "Low/medium confidence from local retrieval",
        "top_hit": {
            "id": top.get("id"),
            "title": title,
            "distance": dist,
            "source": meta.get("source"),
        },
    }


@tool
def game_web_search(query: str, max_results: int = 5) -> Dict[str, Any]:
    """Web search fallback using Tavily (secondary retrieval)."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return {"error": "TAVILY_API_KEY is not set"}

    from tavily import TavilyClient

    client = TavilyClient(api_key=api_key)
    result = client.search(
        query=query,
        max_results=max_results,
        include_answer=True,
        include_raw_content=False,
    )

    try:
        json.dumps(result)
    except TypeError:
        result = json.loads(json.dumps(result, default=str))

    return result


class AgentState(str, Enum):
    RETRIEVE = "retrieve"
    EVALUATE = "evaluate"
    WEB_SEARCH = "web_search"
    PERSIST = "persist"
    REPORT = "report"


@dataclass
class AgentRun:
    question: str
    retrieval: Optional[Dict[str, Any]] = None
    evaluation: Optional[Dict[str, Any]] = None
    web: Optional[Dict[str, Any]] = None
    report: Optional[str] = None
    sources: Optional[List[str]] = None
    confidence: Optional[float] = None


class UdaPlayResearchAgent:
    """State-machine agent implementing: retrieve → evaluate → (web) → persist → report."""

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        use_llm: bool = True,
    ):
        load_dotenv()
        self.use_llm = use_llm
        self.llm = LLM(model=model, temperature=temperature)

    def answer(self, question: str, k: int = 5) -> str:
        run = AgentRun(question=question, sources=[])
        state = AgentState.RETRIEVE

        # hard limit to avoid loops
        for _ in range(10):
            if state == AgentState.RETRIEVE:
                run.retrieval = retrieve_game(query=question, k=k)
                state = AgentState.EVALUATE
                continue

            if state == AgentState.EVALUATE:
                run.evaluation = evaluate_retrieval(question=question, retrieval=run.retrieval or {})
                run.confidence = float(run.evaluation.get("confidence") or 0.0)
                if run.evaluation.get("should_web_search"):
                    state = AgentState.WEB_SEARCH
                else:
                    state = AgentState.REPORT
                continue

            if state == AgentState.WEB_SEARCH:
                run.web = game_web_search(query=question, max_results=5)
                state = AgentState.PERSIST
                continue

            if state == AgentState.PERSIST:
                self._persist_web_if_possible(run)
                state = AgentState.REPORT
                continue

            if state == AgentState.REPORT:
                run.report = self._render_report(run)
                return run.report

        return "Agent failed to produce a report (state limit reached)."

    def _persist_web_if_possible(self, run: AgentRun) -> None:
        web = run.web or {}
        if web.get("error"):
            return

        answer = (web.get("answer") or "").strip()
        results = web.get("results") or []
        urls = [r.get("url") for r in results if r.get("url")]

        if urls:
            run.sources = (run.sources or []) + urls

        if not answer:
            return

        store = _get_vector_store()
        doc_id = f"web:{abs(hash(run.question))}"
        metadata = {
            "title": "web_fact",
            "source": "tavily",
            "question": run.question[:200],
            "urls": json.dumps(urls, ensure_ascii=False)[:2000],
        }
        store.upsert_document(doc_id=doc_id, document=answer, metadata=metadata)

    def _render_report(self, run: AgentRun) -> str:
        retrieval_hits = (run.retrieval or {}).get("hits") or []
        top_meta = (retrieval_hits[0].get("metadata") if retrieval_hits else {}) or {}
        local_source = "local_json" if top_meta else None
        title = top_meta.get("title")
        intent = (run.evaluation or {}).get("intent") or _detect_intent(run.question)

        local_fact = self._best_local_fact(intent, top_meta)
        web_answer = ((run.web or {}).get("answer") or "").strip() if run.web else ""

        sources: List[str] = []
        if title and local_source:
            sources.append(f"local_json:{title}")
        if run.web:
            for r in (run.web.get("results") or [])[:8]:
                if r.get("url"):
                    sources.append(r["url"])

        confidence = run.confidence if run.confidence is not None else 0.0

        # Compose answer text
        if self.use_llm:
            try:
                return self._llm_report(run, local_fact=local_fact, web_answer=web_answer, sources=sources)
            except Exception:
                # fallback if quota/rate limit
                pass

        answer_text = web_answer or local_fact or "I couldn't find enough information in the local dataset."

        lines: List[str] = []
        lines.append("## Answer")
        lines.append(answer_text)
        lines.append("")
        lines.append("## Confidence")
        lines.append(f"- {confidence}")
        lines.append("")
        lines.append("## Evidence")
        if local_fact:
            lines.append(f"- Local (RAG): {local_fact}")
        if web_answer:
            lines.append(f"- Web (Tavily): {web_answer}")
        if not local_fact and not web_answer:
            lines.append("- (none)")
        lines.append("")
        lines.append("## Sources")
        if sources:
            for s in sources:
                lines.append(f"- {s}")
        else:
            lines.append("- (none)")
        lines.append("")
        lines.append("## Workflow")
        lines.append(f"- Web fallback: {bool(run.evaluation and run.evaluation.get('should_web_search'))}")
        lines.append(f"- Retrieval top title: {title or '(none)'}")
        return "\n".join(lines)

    def _best_local_fact(self, intent: str, meta: Dict[str, Any]) -> str:
        if not meta:
            return ""
        title = meta.get("title") or "This game"
        if intent == "release_date" and meta.get("release_date"):
            return f"{title} release date: {meta.get('release_date')}"
        if intent == "publisher" and meta.get("publisher"):
            return f"{title} publisher: {meta.get('publisher')}"
        if intent == "developer" and meta.get("developer"):
            return f"{title} developer: {meta.get('developer')}"
        if intent == "platforms" and meta.get("platforms"):
            return f"{title} platforms: {meta.get('platforms')}"
        if intent == "genres" and meta.get("genres"):
            return f"{title} genres: {meta.get('genres')}"
        return ""

    def _llm_report(self, run: AgentRun, *, local_fact: str, web_answer: str, sources: List[str]) -> str:
        sys = (
            "You are UdaPlay, an AI research agent for video games. "
            "Given RAG retrieval evidence and optional web evidence, produce a clean report with: "
            "Answer, Confidence (0-1), Key facts, Sources. "
            "If web evidence conflicts with local evidence, mention it and prefer web for time-sensitive info."
        )
        confidence = run.confidence if run.confidence is not None else 0.0
        user = {
            "question": run.question,
            "confidence": confidence,
            "local_fact": local_fact,
            "web_answer": web_answer,
            "sources": sources,
        }
        msg = self.llm.invoke([
            SystemMessage(content=sys),
            UserMessage(content=json.dumps(user, ensure_ascii=False)),
        ])
        return msg.content or ""
