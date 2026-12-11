#!/usr/bin/env python3
"""Protocol-Exact Local `Relax` Autotune Server (`core/mock_relax_server.py`).

Faithfully implements the HTTP routes, revision-locked state files, Bearer token admission,
`Idempotency-Key` deduplication, `<sha256>.py` trusted inbox verification, and two-phase
`202 Accepted` `plan -> apply -> status -> rollback` state machine of `Relax` branch
`codex/sft-operator-hot-swap` (`7f5d9eb`):

  Actor SFT Routes (`relax/components/actor.py` & `relax/autotune/sft/service.py`):
    - `GET  /actor/sft/call-sites`  (and `/sft/call-sites`)
    - `GET  /actor/sft/state`       (and `/sft/state`)
    - `POST /actor/sft/artifacts`   (`202`, exact `{sha256, call_site, abi}`)
    - `GET  /actor/sft/artifacts/{identifier}`
    - `POST /actor/sft/updates/plan` (`202`, exact `{target, candidate, expected_revision}`)
    - `POST /actor/sft/updates`      (`202`, exact `{plan_id, expected_revision, trial?}`)
    - `GET  /actor/sft/updates/{identifier}`
    - `POST /actor/sft/updates/{identifier}/rollback` (`202`, exact `{expected_revision}`)
    - `POST /actor/sft/profiles` & `GET /actor/sft/profiles/{identifier}`

  Rollout Routes (`relax/components/rollout.py` & `relax/autotune/rollout/{session,targets}.py`):
    - `GET  /rollout/updates`        (snapshot `{active_revision, active_update, closed, targets, layout}`)
    - `POST /rollout/updates/plan`   (`202`, exact `{target, candidate, expected_revision}`)
    - `POST /rollout/updates`        (`202`, exact `{plan_id, expected_revision}`)
    - `GET  /rollout/updates/{identifier}`
    - `POST /rollout/updates/{identifier}/rollback` (`202`, exact `{expected_revision}`)
"""
from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import re
import secrets
import socketserver
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from core.relax_autotune import (
    ROLLOUT_CONCURRENCY_TARGET,
    ROLLOUT_ENGINE_TARGET,
    ROLLOUT_GDN_TARGET,
    ROLLOUT_REFILL_TARGET,
    ROLLOUT_ROUTER_TARGET,
    ROLLOUT_SYNC_TARGET,
    ROLLOUT_TP_TARGET,
    SFT_PACKING_TARGET,
    SFT_RESIDENT_CP_TARGET,
    SFT_RESIDENT_EP_TARGET,
    SFT_TOPOLOGY_TARGET,
    validate_sft_trial_policy,
)

ENGINE_FIELDS = (
    "max_running_requests",
    "chunked_prefill_size",
    "prefill_max_requests",
    "schedule_policy",
    "mem_fraction_static",
    "cuda_graph_max_bs_decode",
)


def _validate_rollout_candidate(target: str, candidate: Any) -> None:
    """Exact port of `relax.autotune.rollout.targets.validate_candidate`."""
    if not isinstance(candidate, dict) or not candidate:
        raise ValueError("Candidate must be a nonempty object")

    def pos_int(v: Any) -> bool:
        return type(v) is int and v > 0

    if target == ROLLOUT_TP_TARGET:
        if set(candidate) != {"tp"} or not pos_int(candidate["tp"]) or candidate["tp"] not in (1, 2, 4):
            raise ValueError("Candidate requires tp of 1, 2 or 4")
    elif target == ROLLOUT_CONCURRENCY_TARGET:
        if set(candidate) != {"request_concurrency"} or not pos_int(candidate["request_concurrency"]):
            raise ValueError("Candidate requires a positive request_concurrency per replica")
    elif target == ROLLOUT_ENGINE_TARGET:
        if len(candidate) > 1 and set(candidate) != {"max_running_requests", "chunked_prefill_size"}:
            raise ValueError(
                "Change one engine field at a time or pair max_running_requests with chunked_prefill_size"
            )
        for field, val in candidate.items():
            if field not in ENGINE_FIELDS:
                raise ValueError(f"Unsupported SGLang engine candidate {field}={val!r}")
            if field == "schedule_policy" and val not in ("fcfs", "lpm"):
                raise ValueError("Invalid schedule_policy")
            elif field == "mem_fraction_static" and not (type(val) in (int, float) and 0 < val < 1):
                raise ValueError("Invalid mem_fraction_static")
            elif field not in ("schedule_policy", "mem_fraction_static") and not pos_int(val):
                raise ValueError(f"Expected positive int for {field}")
    elif target == ROLLOUT_GDN_TARGET:
        if set(candidate) != {"operator_digest"} or not isinstance(candidate.get("operator_digest"), str):
            raise ValueError("Candidate requires operator_digest")
    elif target == ROLLOUT_ROUTER_TARGET:
        pct = candidate.get("percent")
        if set(candidate) != {"percent"} or type(pct) is not int or not 0 <= pct <= 100:
            raise ValueError("Candidate requires an integer router canary percent from 0 to 100")
    elif target in (ROLLOUT_REFILL_TARGET, ROLLOUT_SYNC_TARGET):
        field = "over_sampling_batch_size" if target == ROLLOUT_REFILL_TARGET else "update_weights_interval"
        if set(candidate) != {field} or not pos_int(candidate[field]):
            raise ValueError(f"Candidate requires a positive {field}")
    else:
        raise ValueError(f"Unknown rollout target {target}")


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class PlaneUpdateStore:
    """In-memory + on-disk state matching `relax.autotune.state.JobUpdateState` & `UpdateControl`."""

    def __init__(self, directory: Path, *, is_sft: bool) -> None:
        self.directory = directory.resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.is_sft = is_sft
        self.active_revision: int = 0
        self.active_update: str | None = None
        self.can_rollback: bool = False
        self.closed: bool = False
        self.requests: dict[str, dict[str, Any]] = {}
        self.receipts: dict[str, dict[str, Any]] = {}
        self.artifacts: dict[str, dict[str, Any]] = {}
        self.profiles: dict[str, dict[str, Any]] = {}
        self.layout: list[dict[str, Any]] = [{"dp": 0, "tp": 2, "gpus": [0, 1]}, {"dp": 1, "tp": 2, "gpus": [2, 3]}]
        self.active_candidates: dict[str, Any] = {}
        self._persist_state()

    def _persist_state(self) -> None:
        state_obj = {
            "active_revision": self.active_revision,
            "active_update": self.active_update,
            "can_rollback": self.can_rollback,
            "closed": self.closed,
            "switching": False,
        }
        (self.directory / "state.json").write_text(json.dumps(state_obj), encoding="utf-8")


class RelaxRuntimeState:
    def __init__(
        self,
        inbox_dir: Path,
        bearer_token: str = "",
        control_root: Path | None = None,
    ) -> None:
        self.inbox_dir = inbox_dir.resolve()
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.control_root = (control_root or (self.inbox_dir.parent / ".relax_control")).resolve()
        self.sft_store = PlaneUpdateStore(self.control_root / "sft", is_sft=True)
        self.rollout_store = PlaneUpdateStore(self.control_root / "rollout", is_sft=False)
        self.bearer_token = bearer_token
        if self.bearer_token:
            for sub in (self.sft_store.directory, self.rollout_store.directory):
                (sub / "http-token.json").write_text(
                    json.dumps({"token": self.bearer_token}), encoding="utf-8"
                )
        self.call_sites: dict[str, dict[str, Any]] = {
            "sft.ce": {"abi": "ce_l1_v1", "level": 1},
            "sft.linear_ce": {"abi": "linear_ce_l2_v1", "level": 2},
            "sft.swiglu.l3": {"abi": "swiglu_l3_v1", "level": 3},
            "sft.swiglu.l4": {"abi": "swiglu_l4_v1", "level": 4},
            SFT_RESIDENT_CP_TARGET: {"level": 1, "options": [1, 2]},
            SFT_RESIDENT_EP_TARGET: {"level": 4},
        }
        (self.sft_store.directory / "call-sites.json").write_text(
            json.dumps(self.call_sites), encoding="utf-8"
        )
        self.rollout_targets: dict[str, Any] = {
            ROLLOUT_CONCURRENCY_TARGET: {"request_concurrency": 64},
            ROLLOUT_ENGINE_TARGET: list(ENGINE_FIELDS),
            ROLLOUT_TP_TARGET: {"tp": [1, 2, 4]},
            ROLLOUT_GDN_TARGET: {"operator_digest": [], "active": None},
            ROLLOUT_REFILL_TARGET: {"over_sampling_batch_size": 128},
            ROLLOUT_SYNC_TARGET: {"update_weights_interval": 1},
        }
        self.lock = threading.Lock()


def _make_id(idempotency_key: str | None) -> str:
    if idempotency_key:
        return hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()[:32]
    return uuid.uuid4().hex


def _make_handler(state: RelaxRuntimeState):
    class RelaxHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _authorized(self) -> bool:
            if not state.bearer_token:
                return True
            auth = self.headers.get("Authorization", "")
            return secrets.compare_digest(auth.encode("utf-8"), f"Bearer {state.bearer_token}".encode("utf-8"))

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _normalize_plane(self, path: str) -> tuple[str | None, str]:
            for pfx in ("/actor/sft", "/sft"):
                if path == pfx or path.startswith(pfx + "/"):
                    return "sft", path[len(pfx) :]
            if path == "/rollout" or path.startswith("/rollout/"):
                return "rollout", path[len("/rollout") :]
            return None, path

        def do_GET(self) -> None:
            if not self._authorized():
                self._send_json(401, {"detail": "Invalid job token"})
                return

            raw_path = self.path.split("?", 1)[0]
            plane, sub = self._normalize_plane(raw_path)
            with state.lock:
                if plane == "sft":
                    if sub == "/call-sites":
                        self._send_json(200, state.call_sites)
                        return
                    if sub == "/state":
                        self._send_json(
                            200,
                            {
                                "active_revision": state.sft_store.active_revision,
                                "active_update": state.sft_store.active_update,
                                "closed": state.sft_store.closed,
                                "trusted_artifact_inbox": str(state.inbox_dir),
                                "active_artifacts": len(state.sft_store.artifacts),
                            },
                        )
                        return
                    m_art = re.fullmatch(r"/artifacts/([0-9a-f]{32})", sub)
                    if m_art:
                        aid = m_art.group(1)
                        art = state.sft_store.artifacts.get(aid)
                        if art is None:
                            self._send_json(404, {"detail": "Unknown runtime artifact"})
                        else:
                            self._send_json(200, art)
                        return
                    m_upd = re.fullmatch(r"/updates/([0-9a-f]{32})", sub)
                    if m_upd:
                        uid = m_upd.group(1)
                        if uid not in state.sft_store.requests:
                            self._send_json(404, {"detail": "Unknown update"})
                        else:
                            self._send_json(
                                200,
                                state.sft_store.receipts.get(uid, {"id": uid, "phase": "queued"}),
                            )
                        return
                    m_prof = re.fullmatch(r"/profiles/([0-9a-f]{32})", sub)
                    if m_prof:
                        pid = m_prof.group(1)
                        prof = state.sft_store.profiles.get(pid)
                        if prof is None:
                            self._send_json(404, {"detail": "Unknown profile request"})
                        else:
                            self._send_json(200, prof)
                        return

                elif plane == "rollout":
                    if sub == "/updates":
                        self._send_json(
                            200,
                            {
                                "active_revision": state.rollout_store.active_revision,
                                "active_update": state.rollout_store.active_update,
                                "closed": state.rollout_store.closed,
                                "targets": state.rollout_targets,
                                "layout": state.rollout_store.layout,
                            },
                        )
                        return
                    m_upd = re.fullmatch(r"/updates/([0-9a-f]{32})", sub)
                    if m_upd:
                        uid = m_upd.group(1)
                        if uid not in state.rollout_store.requests:
                            self._send_json(404, {"detail": "Unknown update"})
                        else:
                            self._send_json(
                                200,
                                state.rollout_store.receipts.get(uid, {"id": uid, "phase": "queued"}),
                            )
                        return

                self._send_json(404, {"detail": f"Unknown route {raw_path}"})

        def do_POST(self) -> None:
            if not self._authorized():
                self._send_json(401, {"detail": "Invalid job token"})
                return

            raw_path = self.path.split("?", 1)[0]
            plane, sub = self._normalize_plane(raw_path)
            if plane is None:
                self._send_json(404, {"detail": f"Unknown route {raw_path}"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                body = json.loads(raw_body)
            except json.JSONDecodeError:
                self._send_json(422, {"detail": "Invalid JSON body"})
                return
            if not isinstance(body, dict):
                self._send_json(422, {"detail": "Body must be JSON object"})
                return

            idem_key = self.headers.get("Idempotency-Key")
            store = state.sft_store if plane == "sft" else state.rollout_store

            with state.lock:
                # 1. `POST /actor/sft/artifacts` (`SFTControl.register_artifact`)
                if plane == "sft" and sub == "/artifacts":
                    digest = body.get("sha256")
                    if (
                        set(body) != {"sha256", "call_site", "abi"}
                        or not isinstance(digest, str)
                        or not re.fullmatch(r"[0-9a-f]{64}", digest)
                    ):
                        self._send_json(422, {"detail": "Expected sha256, call_site and abi"})
                        return
                    site = body["call_site"]
                    if (
                        not isinstance(site, str)
                        or not isinstance(body["abi"], str)
                        or state.call_sites.get(site, {}).get("abi") != body["abi"]
                    ):
                        self._send_json(422, {"detail": "Unknown call-site ABI"})
                        return
                    art_path = state.inbox_dir / f"{digest}.py"
                    if not art_path.is_file() or art_path.is_symlink():
                        self._send_json(404, {"detail": "Artifact is missing from the trusted inbox"})
                        return
                    actual_sha = hashlib.sha256(art_path.read_bytes()).hexdigest()
                    if actual_sha != digest:
                        self._send_json(422, {"detail": "Artifact sha256 mismatch"})
                        return
                    aid = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()[:32]
                    rec = {"id": aid, **body}
                    store.artifacts[aid] = rec
                    self._send_json(202, rec)
                    return

                # 2. `POST .../updates/plan` (`UpdateControl.plan`)
                if sub == "/updates/plan":
                    if set(body) != {"target", "candidate", "expected_revision"} or not isinstance(
                        body.get("target"), str
                    ):
                        self._send_json(422, {"detail": "Expected target, candidate and expected_revision"})
                        return
                    rev = body.get("expected_revision")
                    if type(rev) is not int or rev < 0:
                        self._send_json(422, {"detail": "expected_revision must be a nonnegative integer"})
                        return
                    if rev != store.active_revision:
                        self._send_json(409, {"detail": "Active revision changed"})
                        return
                    pid = _make_id(idem_key)
                    req = dict(body, action="plan", id=pid)
                    if pid in store.requests:
                        if store.requests[pid] != req:
                            self._send_json(409, {"detail": "Idempotency key already used for another request"})
                            return
                        self._send_json(202, {"id": pid})
                        return

                    target = body["target"]
                    cand = body["candidate"]
                    receipt: dict[str, Any] = {"id": pid, "active_revision": store.active_revision}
                    try:
                        if plane == "sft":
                            allowed_sft = set(state.call_sites) | {
                                SFT_PACKING_TARGET,
                                SFT_TOPOLOGY_TARGET,
                                SFT_RESIDENT_CP_TARGET,
                                SFT_RESIDENT_EP_TARGET,
                            }
                            if target not in allowed_sft:
                                raise ValueError(f"Unknown SFT target {target}")
                            if isinstance(cand, dict) and "artifact_id" in cand:
                                if cand["artifact_id"] not in store.artifacts:
                                    raise ValueError("Unknown artifact_id")
                            lvl = int(state.call_sites.get(target, {}).get("level", 1))
                            receipt.update(
                                phase="planned",
                                target=target,
                                candidate=cand,
                                previous=store.active_candidates.get(target),
                                plan={"level": lvl, "preserves_storage": True, "supported": True},
                            )
                        else:
                            _validate_rollout_candidate(target, cand)
                            receipt.update(
                                phase="planned",
                                target=target,
                                candidate=cand,
                                previous=store.active_candidates.get(target),
                                boundary="weight_sync",
                            )
                    except ValueError as exc:
                        receipt.update(phase="refused", error=str(exc))

                    store.requests[pid] = req
                    store.receipts[pid] = receipt
                    self._send_json(202, {"id": pid})
                    return

                # 3. `POST .../updates` (`UpdateControl.apply`)
                if sub == "/updates":
                    if set(body) - {"plan_id", "expected_revision", "trial"} or not isinstance(
                        body.get("plan_id"), str
                    ):
                        self._send_json(422, {"detail": "Expected plan_id, expected_revision and optional trial"})
                        return
                    rev = body.get("expected_revision")
                    if type(rev) is not int or rev < 0:
                        self._send_json(422, {"detail": "expected_revision must be a nonnegative integer"})
                        return
                    if "trial" in body:
                        if plane != "sft":
                            self._send_json(422, {"detail": "This session does not accept trial options"})
                            return
                        try:
                            validate_sft_trial_policy(body["trial"])
                        except (ValueError, OverflowError) as exc:
                            self._send_json(422, {"detail": str(exc)})
                            return
                    if rev != store.active_revision:
                        self._send_json(409, {"detail": "Active revision changed"})
                        return
                    plan = store.receipts.get(body["plan_id"])
                    if not plan or plan.get("phase") != "planned" or plan.get("active_revision") != rev:
                        self._send_json(409, {"detail": "Plan is missing, refused or stale"})
                        return

                    uid = _make_id(idem_key)
                    req = dict(body, action="apply", id=uid)
                    store.requests[uid] = req
                    target = plan["target"]
                    cand = plan["candidate"]
                    prev_update = store.active_update

                    store.active_revision += 1
                    store.active_update = uid
                    store.can_rollback = True
                    store.active_candidates[target] = cand

                    if plane == "sft":
                        speedup = 0.034 if isinstance(cand, dict) and "artifact_id" in cand else 0.024
                        receipt = {
                            "id": uid,
                            "phase": "verified",
                            "target": target,
                            "previous": plan.get("previous"),
                            "candidate": cand,
                            "previous_update": prev_update,
                            "active_revision": store.active_revision,
                            "measured_gain": speedup,
                            "trial": {
                                "tokens_per_second": 51200.0 * (1.0 + speedup),
                                "baseline_tokens_per_second": 51200.0,
                                "speedup": speedup,
                            },
                        }
                    else:
                        if target == ROLLOUT_TP_TARGET and isinstance(cand, dict) and "tp" in cand:
                            tp_w = int(cand["tp"])
                            ngpu = 4
                            store.layout = [
                                {"dp": i, "tp": tp_w, "gpus": list(range(i * tp_w, (i + 1) * tp_w))}
                                for i in range(max(1, ngpu // tp_w))
                            ]
                        receipt = {
                            "id": uid,
                            "phase": "applied",
                            "target": target,
                            "previous": plan.get("previous"),
                            "candidate": cand,
                            "previous_update": prev_update,
                            "layout": store.layout,
                            "active_revision": store.active_revision,
                            "measured_gain": 0.028,
                        }
                    store.receipts[uid] = receipt
                    store._persist_state()
                    self._send_json(202, {"id": uid})
                    return

                # 4. `POST .../updates/{identifier}/rollback` (`UpdateControl.rollback`)
                m_rb = re.fullmatch(r"/updates/([0-9a-f]{32})/rollback", sub)
                if m_rb:
                    target_uid = m_rb.group(1)
                    if set(body) != {"expected_revision"}:
                        self._send_json(422, {"detail": "Expected expected_revision"})
                        return
                    rev = body["expected_revision"]
                    if type(rev) is not int or rev < 0:
                        self._send_json(422, {"detail": "expected_revision must be a nonnegative integer"})
                        return
                    if rev != store.active_revision:
                        self._send_json(409, {"detail": "Active revision changed"})
                        return
                    if target_uid != store.active_update or not store.can_rollback:
                        self._send_json(
                            409,
                            {"detail": "Only an active update with a retained rollback can be rolled back"},
                        )
                        return
                    applied = store.receipts[target_uid]
                    rb_id = _make_id(idem_key)
                    store.requests[rb_id] = dict(body, action="rollback", update_id=target_uid, id=rb_id)
                    store.active_revision += 1
                    store.active_update = applied.get("previous_update")
                    store.can_rollback = store.active_update is not None
                    store.active_candidates[applied["target"]] = applied.get("previous")
                    rb_receipt = {
                        "id": rb_id,
                        "phase": "rolled_back",
                        "target": applied["target"],
                        "previous": applied["candidate"],
                        "candidate": applied.get("previous"),
                        "layout": store.layout,
                        "active_revision": store.active_revision,
                    }
                    store.receipts[rb_id] = rb_receipt
                    store._persist_state()
                    self._send_json(202, {"id": rb_id})
                    return

                # 5. `POST /actor/sft/profiles` (`SFTControl.schedule_profile`)
                if plane == "sft" and sub == "/profiles":
                    pid = uuid.uuid4().hex
                    prof = {"id": pid, **body, "phase": "completed", "steps": [1]}
                    store.profiles[pid] = prof
                    self._send_json(202, {"id": pid})
                    return

                self._send_json(404, {"detail": f"Unknown route {raw_path}"})

    return RelaxHandler


class MockRelaxServer:
    """Embeddable or standalone local `Relax` (`codex/sft-operator-hot-swap`) Autotune Server."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        inbox_dir: str | Path = ".relax_inbox",
        bearer_token: str = "",
        control_root: str | Path | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.state = RelaxRuntimeState(
            Path(inbox_dir),
            bearer_token=bearer_token,
            control_root=Path(control_root) if control_root else None,
        )
        self._httpd = _ThreadingHTTPServer((self.host, self.port), _make_handler(self.state))
        self.port = int(self._httpd.server_address[1])
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start_background(self) -> str:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run protocol-exact Relax Runtime Autotune local server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--inbox", default=".relax_inbox", help="Path to trusted_artifact_inbox")
    ap.add_argument("--token", default="", help="Optional Bearer token")
    args = ap.parse_args(argv)

    srv = MockRelaxServer(
        host=args.host,
        port=args.port,
        inbox_dir=args.inbox,
        bearer_token=args.token,
    )
    print(f"[Relax Server] Listening on {srv.url} (inbox={srv.state.inbox_dir})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
