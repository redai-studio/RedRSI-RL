"""Unified Codex LLM Client (`codex_api/client.py`).

Supports:
1. `codex exec` CLI invocation with model, proxy, working directory, and multi-turn
   session context preamble.
2. HTTP OpenAI / Codex Responses (`/v1/responses`) or Chat Completions
   (`/v1/chat/completions`) API via `CODEX_API_KEY` + `CODEX_BASE_URL` (+ optional proxy).
3. Deterministic context-aware offline synthesis fallback (`mode="offline"` or
   automatic fallback when offline/unconfigured) so RSI campaigns, `PlanAgent`, and
   smoke tests run out of the box without external credentials.
4. Multi-turn context retention persisted to `session_history.jsonl` (seamlessly
   reloaded across `--pause` / `--resume`).
5. Exact + fallback token usage accounting (`prompt_tokens`, `completion_tokens`,
   `total_tokens`) aggregated globally and per agent role.
6. Live human steering instruction injection (`inject_steering` + `control_inbox.jsonl`
   polling) injected directly into the next LLM prompt!
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _estimate_tokens(text: str) -> int:
    """Lightweight deterministic token estimator (~4 chars/token) when backend omits usage."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class CodexConfig:
    """Configuration for `CodexClient`."""

    mode: str = "auto"  # auto | cli | codex | openai | anthropic | http | offline
    model: str = field(default_factory=lambda: os.environ.get("CODEX_MODEL", "gpt-5.4"))
    api_key: str = field(
        default_factory=lambda: os.environ.get("CODEX_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("ANTHROPIC_API_KEY", "")
    )
    base_url: str = field(
        default_factory=lambda: os.environ.get("CODEX_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("ANTHROPIC_BASE_URL")
        or "https://api.openai.com/v1"
    )
    endpoint_style: str = field(
        default_factory=lambda: os.environ.get(
            "CODEX_ENDPOINT_STYLE",
            "anthropic" if (os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("OPENAI_API_KEY") and not os.environ.get("CODEX_API_KEY")) else "chat_completions",
        )
    )  # chat_completions | responses | anthropic
    proxy: str = field(
        default_factory=lambda: os.environ.get("CODEX_PROXY")
        or os.environ.get("HTTPS_PROXY")
        or os.environ.get("HTTP_PROXY", "")
    )
    codex_bin: str = field(default_factory=lambda: os.environ.get("CODEX_BIN", "codex"))
    reasoning_effort: str = field(
        default_factory=lambda: os.environ.get("CODEX_REASONING_EFFORT", "high")
    )
    session_file: str | None = None
    control_inbox_file: str | None = None
    max_context_turns: int = 8
    timeout_s: int = 600
    allow_offline_fallback: bool = True

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        if d.get("api_key"):
            key = d["api_key"]
            d["api_key"] = f"{key[:4]}...{key[-4:]}" if len(key) > 8 else "***"
        return d


@dataclass
class CodexResponse:
    """Structured response from a single Codex turn."""

    turn_id: int
    agent_id: str
    backend: str
    model: str
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_s: float
    applied_steering: list[str] = field(default_factory=list)
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class CodexClient:
    """Unified multi-turn Codex client with token accounting and live steering injection."""

    def __init__(self, config: CodexConfig | None = None) -> None:
        self.config = config or CodexConfig()
        self._lock = threading.Lock()
        self._history: list[dict[str, Any]] = []
        self._pending_steering: list[dict[str, Any]] = []
        self._sticky_steering: list[str] = []
        self._consumed_inbox_offset: int = 0
        self._usage_totals = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "call_count": 0,
        }
        self._usage_by_agent: dict[str, dict[str, int]] = {}

        if self.config.session_file:
            self._load_existing_session(Path(self.config.session_file))

    # ------------------------------------------------------------------
    # Session & Steering Management
    # ------------------------------------------------------------------
    def _load_existing_session(self, path: Path) -> None:
        """Reload multi-turn history and token counters from `session_history.jsonl`."""
        if not path.exists():
            return
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            self._history.append(rec)
            usage = rec.get("usage", {})
            p_tok = int(usage.get("prompt_tokens", 0))
            c_tok = int(usage.get("completion_tokens", 0))
            t_tok = int(usage.get("total_tokens", p_tok + c_tok))
            self._usage_totals["prompt_tokens"] += p_tok
            self._usage_totals["completion_tokens"] += c_tok
            self._usage_totals["total_tokens"] += t_tok
            self._usage_totals["call_count"] += 1
            agent_id = str(rec.get("agent_id", "default"))
            bucket = self._usage_by_agent.setdefault(
                agent_id,
                {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0},
            )
            bucket["prompt_tokens"] += p_tok
            bucket["completion_tokens"] += c_tok
            bucket["total_tokens"] += t_tok
            bucket["calls"] += 1

    def inject_steering(
        self,
        instruction: str,
        source: str = "human",
        sticky: bool = False,
    ) -> None:
        """Queue a live human steering instruction to be injected into upcoming prompt(s)."""
        cleaned = instruction.strip()
        if not cleaned:
            return
        with self._lock:
            if sticky and cleaned not in self._sticky_steering:
                self._sticky_steering.append(cleaned)
            self._pending_steering.append(
                {
                    "instruction": cleaned,
                    "source": source,
                    "timestamp": time.time(),
                }
            )

    def _poll_control_inbox(self) -> None:
        """Check `control_inbox.jsonl` for newly appended `inject` messages if configured."""
        if not self.config.control_inbox_file:
            return
        inbox = Path(self.config.control_inbox_file)
        if not inbox.exists():
            return
        lines = inbox.read_text(encoding="utf-8").splitlines()
        while self._consumed_inbox_offset < len(lines):
            raw = lines[self._consumed_inbox_offset].strip()
            self._consumed_inbox_offset += 1
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if msg.get("action") == "inject" and msg.get("instruction"):
                instr = str(msg["instruction"]).strip()
                if instr:
                    self._pending_steering.append(
                        {
                            "instruction": instr,
                            "source": str(msg.get("source", "control_inbox")),
                            "timestamp": float(msg.get("timestamp", time.time())),
                        }
                    )
                    if msg.get("sticky", False) and instr not in self._sticky_steering:
                        self._sticky_steering.append(instr)

    def pop_steering_for_prompt(self) -> list[str]:
        """Atomically drain pending steering directives (plus sticky directives)."""
        with self._lock:
            self._poll_control_inbox()
            directives = list(self._sticky_steering)
            for item in self._pending_steering:
                instr = item["instruction"]
                if instr not in directives:
                    directives.append(instr)
            self._pending_steering.clear()
            return directives

    def peek_pending_steering(self) -> list[str]:
        with self._lock:
            return [x["instruction"] for x in self._pending_steering] + list(self._sticky_steering)

    def get_usage_summary(self) -> dict[str, Any]:
        """Return cumulative and per-agent token usage accounting."""
        with self._lock:
            return {
                **self._usage_totals,
                "by_agent": {k: dict(v) for k, v in self._usage_by_agent.items()},
                "history_turns": len(self._history),
            }

    def get_recent_context(self, max_turns: int | None = None, agent_id: str | None = None) -> list[dict[str, Any]]:
        """Retrieve recent conversation turns for multi-turn context retention."""
        limit = max_turns if max_turns is not None else self.config.max_context_turns
        with self._lock:
            if agent_id:
                filtered = [
                    h for h in self._history if h.get("agent_id") in (agent_id, "plan_root", "coordinator")
                ]
                return filtered[-limit:]
            return list(self._history[-limit:])

    # ------------------------------------------------------------------
    # Backend Resolution & Execution
    # ------------------------------------------------------------------
    def resolve_backend(self) -> str:
        """Determine active backend (`cli`, `openai`, `anthropic`, or `offline`)."""
        mode = (self.config.mode or "auto").lower()
        if mode in ("cli", "codex"):
            return "cli"
        if mode == "anthropic":
            return "anthropic"
        if mode in ("openai", "http"):
            return "anthropic" if (self.config.endpoint_style or "").lower() == "anthropic" else "http"
        if mode == "offline":
            return "offline"
        if os.environ.get("CODEX_OFFLINE", "0") == "1":
            return "offline"
        if self.config.api_key:
            return "anthropic" if (self.config.endpoint_style or "").lower() == "anthropic" else "http"
        if shutil.which(self.config.codex_bin):
            return "cli"
        return "offline"

    def complete(
        self,
        prompt: str,
        *,
        system_prompt: str = "You are an expert ML systems & GPU/NPU kernel optimization engineer.",
        agent_id: str = "default",
        cwd: str | Path | None = None,
        include_history: bool = True,
        write_access: bool = False,
        extra_writable_dirs: list[str | Path] | None = None,
        timeout_s: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CodexResponse:
        """Execute a multi-turn Codex completion with steering injection and usage logging."""
        t0 = time.time()
        applied_steering = self.pop_steering_for_prompt()
        recent_turns = self.get_recent_context(agent_id=agent_id) if include_history else []

        effective_prompt = prompt
        if applied_steering:
            steering_block = "\n".join(f"- {s}" for s in applied_steering)
            effective_prompt = (
                "<HUMAN_STEERING_DIRECTIVE>\n"
                "CRITICAL LIVE HUMAN GUIDANCE — PRIORITIZE THESE INSTRUCTIONS IN THIS STEP:\n"
                f"{steering_block}\n"
                "</HUMAN_STEERING_DIRECTIVE>\n\n"
                f"{prompt}"
            )

        backend = self.resolve_backend()
        raw_meta: dict[str, Any] = dict(metadata or {})
        usage_dict: dict[str, int] | None = None
        content = ""

        try:
            if backend in ("http", "anthropic"):
                content, usage_dict, http_meta = self._call_http(
                    system_prompt=system_prompt,
                    user_prompt=effective_prompt,
                    recent_turns=recent_turns,
                    force_anthropic=(backend == "anthropic"),
                )
                raw_meta.update(http_meta)
            elif backend == "cli":
                content, usage_dict, cli_meta = self._call_codex_cli(
                    system_prompt=system_prompt,
                    user_prompt=effective_prompt,
                    recent_turns=recent_turns,
                    cwd=cwd,
                    write_access=write_access,
                    extra_writable_dirs=extra_writable_dirs,
                    timeout_s=timeout_s,
                )
                raw_meta.update(cli_meta)
            else:
                content, usage_dict, off_meta = self._call_offline_synthesizer(
                    system_prompt=system_prompt,
                    user_prompt=effective_prompt,
                    applied_steering=applied_steering,
                    agent_id=agent_id,
                    metadata=raw_meta,
                )
                raw_meta.update(off_meta)
        except Exception as exc:
            # Never silently fall back to offline mock when caller explicitly requested cli/openai/anthropic/http
            explicit_real = (self.config.mode or "auto").lower() in ("cli", "codex", "http", "openai", "anthropic")
            if explicit_real or not self.config.allow_offline_fallback or backend == "offline":
                raise
            raw_meta["fallback_from_backend"] = backend
            raw_meta["fallback_error"] = str(exc)
            backend = "offline_fallback"
            content, usage_dict, off_meta = self._call_offline_synthesizer(
                system_prompt=system_prompt,
                user_prompt=effective_prompt,
                applied_steering=applied_steering,
                agent_id=agent_id,
                metadata=raw_meta,
            )
            raw_meta.update(off_meta)

        latency_s = round(time.time() - t0, 4)
        context_text = system_prompt + "\n" + "\n".join(
            f"{t.get('prompt', '')}\n{t.get('response', '')}" for t in recent_turns
        ) + "\n" + effective_prompt

        prompt_tokens = (
            int(usage_dict["prompt_tokens"])
            if usage_dict and "prompt_tokens" in usage_dict
            else _estimate_tokens(context_text)
        )
        completion_tokens = (
            int(usage_dict["completion_tokens"])
            if usage_dict and "completion_tokens" in usage_dict
            else _estimate_tokens(content)
        )
        total_tokens = (
            int(usage_dict["total_tokens"])
            if usage_dict and "total_tokens" in usage_dict
            else (prompt_tokens + completion_tokens)
        )

        with self._lock:
            turn_id = len(self._history) + 1
            record = {
                "turn_id": turn_id,
                "timestamp": time.time(),
                "agent_id": agent_id,
                "backend": backend,
                "model": self.config.model,
                "system_prompt": system_prompt,
                "prompt": prompt,
                "applied_steering": applied_steering,
                "response": content,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                },
                "latency_s": latency_s,
                "metadata": raw_meta,
            }
            self._history.append(record)
            self._usage_totals["prompt_tokens"] += prompt_tokens
            self._usage_totals["completion_tokens"] += completion_tokens
            self._usage_totals["total_tokens"] += total_tokens
            self._usage_totals["call_count"] += 1

            bucket = self._usage_by_agent.setdefault(
                agent_id,
                {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0},
            )
            bucket["prompt_tokens"] += prompt_tokens
            bucket["completion_tokens"] += completion_tokens
            bucket["total_tokens"] += total_tokens
            bucket["calls"] += 1

            if self.config.session_file:
                s_path = Path(self.config.session_file)
                s_path.parent.mkdir(parents=True, exist_ok=True)
                with s_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        return CodexResponse(
            turn_id=turn_id,
            agent_id=agent_id,
            backend=backend,
            model=self.config.model,
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_s=latency_s,
            applied_steering=applied_steering,
            raw_metadata=raw_meta,
        )

    # ------------------------------------------------------------------
    # HTTP OpenAI / Codex Responses & Chat Completions Backend
    # ------------------------------------------------------------------
    def _build_opener(self) -> urllib.request.OpenerDirector:
        if self.config.proxy:
            proxy_handler = urllib.request.ProxyHandler(
                {"http": self.config.proxy, "https": self.config.proxy}
            )
            return urllib.request.build_opener(proxy_handler)
        return urllib.request.build_opener()

    def _call_http(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        recent_turns: list[dict[str, Any]],
        force_anthropic: bool = False,
    ) -> tuple[str, dict[str, int], dict[str, Any]]:
        style = "anthropic" if force_anthropic else (self.config.endpoint_style or "chat_completions").lower()
        base = self.config.base_url.rstrip("/")
        if style == "anthropic":
            if base == "https://api.openai.com/v1":
                base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1").rstrip("/")
            url = base if base.endswith("/messages") else f"{base}/messages"
            headers = {
                "Content-Type": "application/json",
                "x-api-key": self.config.api_key,
                "anthropic-version": os.environ.get("ANTHROPIC_VERSION", "2023-06-01"),
            }
            messages_ant: list[dict[str, str]] = []
            for turn in recent_turns:
                messages_ant.append({"role": "user", "content": str(turn.get("prompt", ""))})
                messages_ant.append({"role": "assistant", "content": str(turn.get("response", ""))})
            messages_ant.append({"role": "user", "content": user_prompt})
            payload: dict[str, Any] = {
                "model": self.config.model,
                "max_tokens": int(os.environ.get("ANTHROPIC_MAX_TOKENS", "8192")),
                "system": system_prompt,
                "messages": messages_ant,
            }
            req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            opener = self._build_opener()
            with opener.open(req, timeout=self.config.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            blocks = body.get("content") or []
            text = "\n".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text")
            u = body.get("usage") or {}
            pt = int(u.get("input_tokens", 0))
            ct = int(u.get("output_tokens", 0))
            return text, {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}, {
                "http_url": url,
                "response_id": body.get("id", ""),
                "api_style": "anthropic",
            }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }

        if self.config.endpoint_style == "responses":
            url = f"{base}/responses"
            input_items: list[dict[str, Any]] = [
                {"role": "system", "content": system_prompt}
            ]
            for turn in recent_turns:
                input_items.append({"role": "user", "content": str(turn.get("prompt", ""))})
                input_items.append({"role": "assistant", "content": str(turn.get("response", ""))})
            input_items.append({"role": "user", "content": user_prompt})
            payload = {
                "model": self.config.model,
                "input": input_items,
                "reasoning": {"effort": self.config.reasoning_effort},
            }
        else:
            url = f"{base}/chat/completions"
            messages: list[dict[str, str]] = [
                {"role": "system", "content": system_prompt}
            ]
            for turn in recent_turns:
                messages.append({"role": "user", "content": str(turn.get("prompt", ""))})
                messages.append({"role": "assistant", "content": str(turn.get("response", ""))})
            messages.append({"role": "user", "content": user_prompt})
            payload = {"model": self.config.model, "messages": messages}

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        opener = self._build_opener()
        with opener.open(req, timeout=self.config.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        if self.config.endpoint_style == "responses":
            text = body.get("output_text", "")
            if not text:
                chunks: list[str] = []
                for item in body.get("output", []):
                    for c in item.get("content", []):
                        if "text" in c:
                            chunks.append(c["text"])
                text = "\n".join(chunks)
            u = body.get("usage", {})
            usage = {
                "prompt_tokens": int(u.get("input_tokens", u.get("prompt_tokens", 0))),
                "completion_tokens": int(u.get("output_tokens", u.get("completion_tokens", 0))),
                "total_tokens": int(u.get("total_tokens", 0)),
            }
        else:
            choices = body.get("choices", [{}])
            text = str(choices[0].get("message", {}).get("content", ""))
            u = body.get("usage", {})
            usage = {
                "prompt_tokens": int(u.get("prompt_tokens", 0)),
                "completion_tokens": int(u.get("completion_tokens", 0)),
                "total_tokens": int(u.get("total_tokens", 0)),
            }

        if usage["total_tokens"] == 0:
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        return text, usage, {"http_url": url, "response_id": body.get("id", "")}

    # ------------------------------------------------------------------
    # `codex exec` CLI Backend
    # ------------------------------------------------------------------
    def _call_codex_cli(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        recent_turns: list[dict[str, Any]],
        cwd: str | Path | None = None,
        write_access: bool = False,
        extra_writable_dirs: list[str | Path] | None = None,
        timeout_s: int | None = None,
    ) -> tuple[str, dict[str, int] | None, dict[str, Any]]:
        history_snippets: list[str] = []
        for t in recent_turns[-4:]:
            p_short = str(t.get("prompt", ""))[:500]
            r_short = str(t.get("response", ""))[:700]
            history_snippets.append(f"[Turn {t.get('turn_id')}]\nUser: {p_short}\nAssistant: {r_short}")

        composed = f"[SYSTEM]\n{system_prompt}\n\n"
        if history_snippets:
            composed += "[SESSION_CONTEXT]\n" + "\n---\n".join(history_snippets) + "\n\n"
        composed += f"[TASK]\n{user_prompt}"

        cmd = [
            self.config.codex_bin,
            "exec",
        ]
        if self.config.model and self.config.model.lower() not in ("auto", "default"):
            cmd.extend(["--model", self.config.model])
        cmd.extend([
            "-c",
            f'model_reasoning_effort="{self.config.reasoning_effort}"',
            "--skip-git-repo-check",
            "--json",
        ])
        if cwd:
            cmd.extend(["-C", str(Path(cwd).resolve())])
        sandbox_override = os.environ.get("CODEX_SANDBOX_MODE", "").strip()
        if write_access:
            if sandbox_override and sandbox_override != "danger-full-access":
                cmd.extend(["-s", sandbox_override])
            else:
                # Inside isolated git worktrees / containers (incl. Linux kernels without Landlock),
                # bypass approvals & Landlock sandbox so Codex can directly edit files and run checks.
                cmd.append("--dangerously-bypass-approvals-and-sandbox")
        else:
            linux_no_bwrap = os.name == "posix" and os.uname().sysname.lower() == "linux" and shutil.which("bwrap") is None
            if sandbox_override == "danger-full-access" or (not sandbox_override and linux_no_bwrap):
                # Containers without bubblewrap (`bwrap`) fail closed under `-s read-only`;
                # bypass bwrap and enforce read-only behavior via system instructions.
                cmd.append("--dangerously-bypass-approvals-and-sandbox")
                composed = (
                    "[READ_ONLY_MODE]\nDo NOT modify, create, or delete any repository files in this turn; "
                    "only inspect files and output your analysis/plan.\n\n"
                    + composed
                )
            else:
                cmd.extend(["-s", sandbox_override or "read-only"])
        for d in extra_writable_dirs or []:
            cmd.extend(["--add-dir", str(Path(d).resolve())])
        cmd.append(composed)

        env = dict(os.environ)
        if self.config.proxy:
            env["HTTPS_PROXY"] = self.config.proxy
            env["HTTP_PROXY"] = self.config.proxy
        if self.config.api_key:
            env.setdefault("OPENAI_API_KEY", self.config.api_key)
            env.setdefault("CODEX_API_KEY", self.config.api_key)

        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s or self.config.timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"`codex exec` exited with {proc.returncode}: {proc.stderr.strip()[:400]}"
            )

        text_chunks: list[str] = []
        usage: dict[str, int] | None = None
        for line in proc.stdout.splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            try:
                evt = json.loads(line_s)
            except json.JSONDecodeError:
                text_chunks.append(line_s)
                continue

            if isinstance(evt, dict):
                if evt.get("type") in ("message", "agent_message", "item.completed"):
                    msg_text = (
                        evt.get("content")
                        or evt.get("text")
                        or evt.get("item", {}).get("text", "")
                    )
                    if isinstance(msg_text, str) and msg_text:
                        text_chunks.append(msg_text)
                if "usage" in evt and isinstance(evt["usage"], dict):
                    u = evt["usage"]
                    p_tok = int(u.get("input_tokens", u.get("prompt_tokens", 0)))
                    c_tok = int(u.get("output_tokens", u.get("completion_tokens", 0)))
                    usage = {
                        "prompt_tokens": p_tok,
                        "completion_tokens": c_tok,
                        "total_tokens": int(u.get("total_tokens", p_tok + c_tok)),
                    }

        final_text = "\n".join(text_chunks).strip() or proc.stdout.strip()
        return final_text, usage, {"cli_cmd": cmd[:4]}

    # ------------------------------------------------------------------
    # Context-Aware Deterministic Offline Synthesizer
    # ------------------------------------------------------------------
    def _call_offline_synthesizer(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        applied_steering: list[str],
        agent_id: str,
        metadata: dict[str, Any],
    ) -> tuple[str, dict[str, int], dict[str, Any]]:
        """Deterministic domain-aware synthesis so tests and local runs work offline."""
        digest = hashlib.sha256((agent_id + "|" + user_prompt).encode("utf-8")).hexdigest()[:10]
        steering_summary = "; ".join(applied_steering) if applied_steering else "baseline_auto_plan"

        # Determine requested optimization strategy based on steering or step/agent
        lower = (" ".join(applied_steering) + " " + user_prompt).lower()

        # Agent-driven stage planning (`stage_architect`) & closed-loop stage evolution (`stage_evolver`)
        if agent_id == "stage_architect":
            if any(k in lower for k in ("squad", "f1", "curation", "qa", "dataset")):
                stages = [
                    {
                        "id": "corpus_span_curation",
                        "title": "Noisy Span Curation & Deduplication",
                        "objective": "Clean corrupted training spans before tuning model head or LR",
                        "focus_scopes": ["train.py", "rsi_optim_config.json"],
                        "required_subgates": ["smoke", "parity"],
                    },
                    {
                        "id": "head_and_schedule_cotune",
                        "title": "QA Head & Learning-Rate Joint Co-Tuning",
                        "objective": "Co-tune QA head logits and LR schedule on curated data",
                        "focus_scopes": ["model/*.py", "train.py", "rsi_optim_config.json"],
                        "required_subgates": ["smoke", "parity", "perf"],
                    },
                ]
            elif any(k in lower for k in ("moe", "inkling", "grouped", "expert")):
                stages = [
                    {
                        "id": "grouped_gemm_dispatch",
                        "title": "Token-Sorted Grouped GEMM Dispatch",
                        "objective": "Vectorize expert routing and grouped GEMM kernels",
                        "focus_scopes": ["kernels/*.py"],
                        "required_subgates": ["smoke", "parity", "perf"],
                    },
                    {
                        "id": "hbm_activation_fusion",
                        "title": "Epilogue Fusion & Activation HBM Compression",
                        "objective": "Compress saved MoE activations via fused SwiGLU/RMSNorm",
                        "focus_scopes": ["kernels/*.py", "model/*.py"],
                        "required_subgates": ["smoke", "parity", "perf"],
                    },
                    {
                        "id": "ddp_overlap_and_compile",
                        "title": "Checkpoint Removal & DDP Bucket Overlap",
                        "objective": "Exploit freed HBM to overlap communication and whole-block compile",
                        "focus_scopes": ["model/*.py", "train.py", "rsi_optim_config.json"],
                        "required_subgates": ["smoke", "parity", "perf"],
                    },
                ]
            elif any(k in lower for k in ("dapo", "rollout", "sglang", "coupled")):
                stages = [
                    {
                        "id": "rollout_tp_concurrency",
                        "title": "Rollout Serving TP & Request Concurrency",
                        "objective": "Maximize rollout generation throughput and KV efficiency",
                        "focus_scopes": ["train.py", "rsi_optim_config.json"],
                        "required_subgates": ["smoke", "parity", "perf"],
                    },
                    {
                        "id": "coupled_actor_and_overlap",
                        "title": "Actor Triton Kernels & Async Weight-Sync Overlap",
                        "objective": "Co-optimize actor Policy/KL kernels and rollout-actor overlap",
                        "focus_scopes": ["kernels/*.py", "model/*.py", "train.py"],
                        "required_subgates": ["smoke", "parity", "perf"],
                    },
                ]
            else:
                stages = [
                    {
                        "id": "runnability_bootstrap",
                        "title": "0->1 Smoke & Compilation Bootstrap",
                        "objective": "Ensure single-step forward/backward executes without errors",
                        "focus_scopes": ["train.py", "model/*.py"],
                        "required_subgates": ["smoke"],
                    },
                    {
                        "id": "numerical_alignment",
                        "title": "Operator & Gradient Numerical Alignment",
                        "objective": "Align numerical parity within tolerance before speed tuning",
                        "focus_scopes": ["kernels/*.py", "model/*.py"],
                        "required_subgates": ["smoke", "parity"],
                    },
                    {
                        "id": "kernel_and_sync_fusion",
                        "title": "Host-Sync Elimination & Kernel Fusion",
                        "objective": "Eliminate host syncs and fuse memory-bound Triton kernels",
                        "focus_scopes": ["kernels/*.py", "model/*.py"],
                        "required_subgates": ["smoke", "parity", "perf"],
                    },
                    {
                        "id": "graph_and_system_cotune",
                        "title": "CUDA Graph & Distributed System Co-Tuning",
                        "objective": "Capture CUDA Graphs and overlap distributed communication",
                        "focus_scopes": ["kernels/*.py", "model/*.py", "train.py", "rsi_optim_config.json"],
                        "required_subgates": ["smoke", "parity", "perf"],
                    },
                ]
            content = json.dumps({"determined_by": "stage_architect_agent", "stages": stages}, indent=2)
            p_tok = _estimate_tokens(system_prompt + "\n" + user_prompt)
            c_tok = _estimate_tokens(content)
            return content, {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok}, {"offline_digest": digest}

        if agent_id == "stage_evolver":
            decision = "advance" if ("smoke_ok=true" in lower and ("improved=true" in lower or "rounds_in_stage>=2" in lower)) else "stay"
            if "smoke_ok=false" in lower:
                decision = "replan_emergency_smoke"
            content = json.dumps(
                {
                    "determined_by": "stage_evolver_agent",
                    "decision": decision,
                    "reason": "Agent evaluated round metrics, gate outputs, and scheduler telemetry Psi_t.",
                },
                indent=2,
            )
            p_tok = _estimate_tokens(system_prompt + "\n" + user_prompt)
            c_tok = _estimate_tokens(content)
            return content, {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok}, {"offline_digest": digest}
        strategies: list[str] = []
        if "gemm" in lower or "moe" in lower or "grouped" in lower:
            strategies.append("triton_grouped_gemm_autotune")
        if "flash" in lower or "attention" in lower or "kv" in lower:
            strategies.append("flash_attn_warp_specialized_fwd_bwd")
        if "rmsnorm" in lower or "swiglu" in lower or "fuse" in lower or "fusion" in lower:
            strategies.append("fused_rmsnorm_swiglu_epilogue")
        if "rollout" in lower or "sglang" in lower or "overlap" in lower:
            strategies.append("async_rollout_radix_overlap")
        if not strategies:
            pool = [
                "fused_rmsnorm_swiglu_epilogue",
                "triton_grouped_gemm_autotune",
                "flash_attn_warp_specialized_fwd_bwd",
                "selective_activation_checkpoint_overlap",
            ]
            idx = int(digest[:4], 16) % len(pool)
            strategies.append(pool[idx])

        response_payload = {
            "agent_id": agent_id,
            "synthesis_digest": digest,
            "steering_honored": steering_summary,
            "selected_strategies": strategies,
            "knobs": {
                "triton_num_warps": 8 if "gemm" in lower else 4,
                "triton_num_stages": 4 if "gemm" in lower or "flash" in lower else 3,
                "enable_kernel_fusion": True,
                "enable_cuda_graphs": "graph" in lower or int(digest[4:6], 16) % 2 == 0,
                "overlap_comm_compute": True,
                "micro_batch_boost": 1.12 if applied_steering else 1.08,
            },
            "summary": (
                f"Synthesized optimization plan ({', '.join(strategies)}) for {agent_id}; "
                f"steering={steering_summary}"
            ),
        }
        content = json.dumps(response_payload, indent=2)
        p_tok = _estimate_tokens(system_prompt + "\n" + user_prompt)
        c_tok = _estimate_tokens(content)
        return (
            content,
            {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            },
            {"offline_digest": digest},
        )
