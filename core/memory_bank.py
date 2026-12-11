"""Dual-Backend Memory Bank for RedRSI-RL (`core/memory_bank.py`).

Supports TWO complementary backends simultaneously:
  1. **Local JSON Memory Bank** (`memory/experience_bank.json`):
     - Ships with sanitized open-source engineering knowledge from public
       `verl-project/verl` and `THUDM/slime` PRs/commits ONLY.
     - Supports RSI self-writeback (`record_rsi_experience`) after each round so
       verified optimizations and failure lessons accumulate across rounds/runs.
  2. **Pluggable External Memory Skill Adapter** (`REDRSI_MEMORY_SKILL` or config):
     - Supports invoking a local skill script/CLI or querying an external HTTP
       memory center endpoint configured via environment/YAML (zero hardcoded
       internal URLs in the open-source codebase).

Every query, hit, writeback, and citation is recorded to `<run_dir>/memory_audit.jsonl`
so both the WebUI "记忆库" tab and Workflow Canvas Memory nodes display exact
per-round retrieval provenance.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JSON_BANK = REPO_ROOT / "memory" / "experience_bank.json"


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", (text or "").lower()) if len(t) >= 2]


class MemoryBank:
    """Unified JSON + Memory-Skill Experience Bank with per-run audit logging."""

    def __init__(
        self,
        json_path: str | Path | None = None,
        run_dir: str | Path | None = None,
        skill_cmd: str | None = None,
        skill_url: str | None = None,
        skill_token: str | None = None,
    ) -> None:
        self.json_path = Path(json_path) if json_path else DEFAULT_JSON_BANK
        self.run_dir = Path(run_dir) if run_dir else None
        self.audit_path = (self.run_dir / "memory_audit.jsonl") if self.run_dir else None
        self.skill_cmd = (skill_cmd or os.environ.get("REDRSI_MEMORY_SKILL_CMD", "")).strip()
        self.skill_url = (skill_url or os.environ.get("REDRSI_MEMORY_SKILL_URL", "")).strip()
        self.skill_token = (skill_token or os.environ.get("REDRSI_MEMORY_SKILL_TOKEN", "")).strip()
        self._records: list[dict[str, Any]] = self._load_json_bank()

    def _load_json_bank(self) -> list[dict[str, Any]]:
        if not self.json_path.is_file():
            return []
        try:
            raw = json.loads(self.json_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("records"), list):
                return raw["records"]
            if isinstance(raw, list):
                return raw
        except Exception:
            pass
        return []

    def _save_json_bank(self) -> None:
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "description": "RedRSI-RL Experience Bank (Public verl/slime PRs + RSI self-accumulated lessons)",
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "count": len(self._records),
            "records": self._records,
        }
        self.json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _append_audit(self, event: dict[str, Any]) -> None:
        if not self.audit_path:
            return
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        event.setdefault("timestamp", time.time())
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _query_skill_backend(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Query optional external Memory Skill (CLI command or HTTP endpoint)."""
        results: list[dict[str, Any]] = []
        if self.skill_cmd:
            try:
                proc = subprocess.run(
                    self.skill_cmd,
                    input=json.dumps({"query": query, "top_k": top_k}),
                    shell=True,
                    text=True,
                    capture_output=True,
                    timeout=20,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    parsed = json.loads(proc.stdout.strip())
                    items = parsed if isinstance(parsed, list) else parsed.get("results", [])
                    for idx, it in enumerate(items[:top_k]):
                        if isinstance(it, dict):
                            results.append({
                                "id": str(it.get("id") or f"skill_{idx}"),
                                "source": str(it.get("source") or "memory_skill"),
                                "kind": str(it.get("kind") or "skill_memory"),
                                "title": str(it.get("title") or it.get("summary") or "")[:160],
                                "summary": str(it.get("summary") or it.get("content") or "")[:500],
                                "score": float(it.get("score", 1.0)),
                                "backend": "memory_skill_cmd",
                            })
            except Exception:
                pass

        if self.skill_url:
            try:
                body = json.dumps({"query": query, "top_k": top_k}).encode("utf-8")
                headers = {"Content-Type": "application/json"}
                if self.skill_token:
                    headers["Authorization"] = f"Bearer {self.skill_token}"
                req = urllib.request.Request(self.skill_url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=15) as resp:
                    parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
                    items = parsed if isinstance(parsed, list) else parsed.get("results", [])
                    for idx, it in enumerate(items[:top_k]):
                        if isinstance(it, dict):
                            results.append({
                                "id": str(it.get("id") or f"skill_http_{idx}"),
                                "source": str(it.get("source") or "memory_skill_http"),
                                "kind": str(it.get("kind") or "skill_memory"),
                                "title": str(it.get("title") or it.get("summary") or "")[:160],
                                "summary": str(it.get("summary") or it.get("content") or "")[:500],
                                "score": float(it.get("score", 1.0)),
                                "backend": "memory_skill_http",
                            })
            except Exception:
                pass
        return results

    def query(
        self,
        query: str,
        *,
        step: int = 0,
        agent_id: str = "plan_root",
        top_k: int = 6,
    ) -> list[dict[str, Any]]:
        """Retrieve top-K relevant memories across JSON bank + optional Memory Skill."""
        q_tokens = set(_tokenize(query))
        scored: list[tuple[float, dict[str, Any]]] = []

        for rec in self._records:
            haystack = " ".join([
                str(rec.get("title", "")),
                str(rec.get("summary", "")),
                " ".join(rec.get("tags") or []),
                str(rec.get("source", "")),
            ])
            h_tokens = set(_tokenize(haystack))
            if not q_tokens:
                overlap = 0.1
            else:
                overlap = len(q_tokens & h_tokens) / max(1, len(q_tokens))
            if overlap <= 0:
                continue
            # Slight boost for RSI self-verified lessons from prior rounds
            boost = 0.25 if rec.get("kind") == "rsi_lesson" else 0.0
            scored.append((overlap + boost, rec))

        scored.sort(key=lambda x: x[0], reverse=True)
        hits: list[dict[str, Any]] = []
        for sc, rec in scored[:top_k]:
            hits.append({
                "id": rec.get("id", ""),
                "source": rec.get("source", "json_bank"),
                "kind": rec.get("kind", "pr"),
                "title": rec.get("title", ""),
                "summary": rec.get("summary", ""),
                "tags": rec.get("tags") or [],
                "score": round(sc, 4),
                "backend": "json_bank",
            })

        # Merge optional external Memory Skill hits
        skill_hits = self._query_skill_backend(query, top_k=max(2, top_k // 2))
        merged = (skill_hits + hits)[:top_k]

        self._append_audit({
            "action": "query",
            "step": step,
            "agent_id": agent_id,
            "query": query[:300],
            "hit_count": len(merged),
            "backends_used": sorted({h.get("backend", "json_bank") for h in merged}) or ["json_bank"],
            "hits": [
                {
                    "id": h["id"],
                    "source": h["source"],
                    "kind": h["kind"],
                    "title": h["title"][:140],
                    "score": h["score"],
                    "backend": h["backend"],
                    "cited": False,
                }
                for h in merged
            ],
        })
        return merged

    def mark_cited(self, step: int, agent_id: str, cited_ids: list[str]) -> None:
        if not cited_ids:
            return
        self._append_audit({
            "action": "cite",
            "step": step,
            "agent_id": agent_id,
            "cited_ids": list(dict.fromkeys(cited_ids)),
        })

    def write_lesson(
        self,
        *,
        step: int,
        task_name: str,
        title: str,
        summary: str,
        outcome: str,
        speedup: float | None = None,
        tags: list[str] | None = None,
        persist_to_repo_bank: bool = True,
    ) -> dict[str, Any]:
        """Write an RSI round lesson into the JSON bank and record audit trail."""
        raw_id = hashlib.sha256(f"{task_name}:{step}:{title}:{time.time()}".encode()).hexdigest()[:12]
        entry = {
            "id": f"rsi_{raw_id}",
            "kind": "rsi_lesson",
            "source": f"redrsi-rl/{task_name}",
            "title": title[:180],
            "summary": summary[:600],
            "outcome": outcome,
            "speedup": speedup,
            "tags": sorted(set(tags or [task_name, outcome])),
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self._records.insert(0, entry)
        if persist_to_repo_bank:
            try:
                self._save_json_bank()
            except Exception:
                pass
        # Also write per-run local bank copy
        if self.run_dir:
            run_bank = self.run_dir / "memory_bank_writes.jsonl"
            with run_bank.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._append_audit({
            "action": "write",
            "step": step,
            "agent_id": "controller",
            "record_id": entry["id"],
            "title": entry["title"],
            "outcome": outcome,
            "speedup": speedup,
        })
        return entry

    def format_prompt_context(self, hits: list[dict[str, Any]]) -> str:
        if not hits:
            return ""
        lines = ["[MEMORY BANK RETRIEVAL — Cite relevant IDs if applied]"]
        for h in hits:
            lines.append(f"- [{h['id']}] ({h['source']} | {h['kind']}): {h['title']}")
            if h.get("summary"):
                lines.append(f"  {h['summary'][:220]}")
        return "\n".join(lines)


def load_memory_snapshot(run_dir: Path, json_path: Path | None = None) -> dict[str, Any]:
    """Load memory bank overview + per-run audit events for WebUI '记忆库' tab & Canvas inspector."""
    bank_p = json_path or DEFAULT_JSON_BANK
    records: list[dict[str, Any]] = []
    if bank_p.is_file():
        try:
            raw = json.loads(bank_p.read_text(encoding="utf-8"))
            records = raw.get("records", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        except Exception:
            records = []

    audit_events: list[dict[str, Any]] = []
    audit_p = run_dir / "memory_audit.jsonl"
    if audit_p.is_file():
        for line in audit_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s:
                try:
                    audit_events.append(json.loads(s))
                except json.JSONDecodeError:
                    pass

    cited_set: set[str] = set()
    for ev in audit_events:
        if ev.get("action") == "cite":
            cited_set.update(ev.get("cited_ids") or [])
    for ev in audit_events:
        if ev.get("action") == "query":
            for h in ev.get("hits") or []:
                if h.get("id") in cited_set:
                    h["cited"] = True

    writes: list[dict[str, Any]] = []
    writes_p = run_dir / "memory_bank_writes.jsonl"
    if writes_p.is_file():
        for line in writes_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s:
                try:
                    writes.append(json.loads(s))
                except json.JSONDecodeError:
                    pass

    sources: dict[str, int] = {}
    for r in records:
        src = str(r.get("source") or "unknown")
        sources[src] = sources.get(src, 0) + 1

    return {
        "bank_path": str(bank_p),
        "total_records": len(records),
        "sources": sources,
        "skill_configured": bool(os.environ.get("REDRSI_MEMORY_SKILL_CMD") or os.environ.get("REDRSI_MEMORY_SKILL_URL")),
        "audit_events": audit_events[-100:],
        "writes": writes[-50:],
        "sample_records": records[:120],
    }
