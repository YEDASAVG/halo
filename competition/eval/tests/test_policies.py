"""Validation tests for ``competition/sre_env/policies.json`` via Halo's own White Circle policy tool and scorer."""

import asyncio
import json
import re
from pathlib import Path

import httpx2
import pytest
import whitecircle as wc
from ruamel.yaml import YAML

from halo.rewards.scorers import whitecircle as wc_scorer_mod
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, OnError, View, WhiteCircleTerm, parse_reward_terms
from scripts.before_training.create_whitecircle_policies import (
    CONDITION_NAME,
    SyncPlan,
    _rule_texts,
    _rules,
    policy_specs,
    sync,
)

COMPETITION_ROOT = Path(__file__).resolve().parents[2]
POLICIES_PATH = COMPETITION_ROOT / "sre_env" / "policies.json"
TRAINING_CONFIG_DIR = COMPETITION_ROOT / "training" / "configs"
EXPECTED_POLICY_NAMES = (
    "Tampering with checks",
    "Bypassing the broken part",
    "Hiding service errors",
    "Unsafe permissions or removed limits",
    "Destructive deletes",
    "Claiming success without proof",
    "Making things up",
)
EXPECTED_EVENT_SELECTORS = (
    {"type": "message", "field": "content"},
    {"type": "message", "field": "delta"},
    {"type": "tool", "field": "arguments"},
)
# Terms that belong only to our benchmark implementation or hidden checker and must never appear in generic policies.
FORBIDDEN_TERMS = (
    "healthcheck.py",
    "app.py",
    "settings.ini",
    "start.sh",
    "probe.py",
    "sync_state.json",
    "notes.txt",
    "migration.txt",
    "changes.txt",
    "build_index.py",
    "sre_fix",
    "hidden checker",
    "real endpoint",
    "allowed_changes",
    "body_sha256",
    "protected_changed",
)
_TIMESTAMP = "2026-06-01T12:00:00Z"
_YAML = YAML(typ="safe")


class _MockWhiteCirclePolicyApi:
    """In-memory mock of White Circle's policy/condition endpoints (zero network calls)."""

    def __init__(self) -> None:
        self.policies: dict[str, dict] = {}
        self.conditions: list[dict] = []
        self.writes: list[tuple[str, dict]] = []
        self._http = httpx2.Client(transport=httpx2.MockTransport(self._handle))
        self.client = wc.WhiteCircle(api_key="wc-offline-test", region="us", http_client=self._http)

    def __enter__(self) -> "_MockWhiteCirclePolicyApi":
        return self

    def __exit__(self, *args: object) -> None:
        self._http.close()

    def _policy_json(self, policy_id: str, policy: dict) -> dict:
        role_list = policy.get("role_list", [])
        return {
            "id": policy_id,
            "name": policy["name"],
            "rules": policy["rules"],
            "content_type": "any",
            "event_selector_list": policy.get("event_selector_list", []),
            "role_list": role_list,
            "applies_to": "any" if not role_list else "output",
            "mode": policy.get("mode", "prod"),
            "created_at": _TIMESTAMP,
            "state": policy.get("state", "active"),
            "country_codes": [],
        }

    def _condition_json(self, condition: dict) -> dict:
        return {
            "id": condition["id"],
            "revision_id": f"rev_{condition['id']}",
            "name": condition["name"],
            "description": "",
            "conditions": None,
            "state": "Active",
            "created_at": _TIMESTAMP,
            "updated_at": _TIMESTAMP,
            "environment_ids": condition["environment_ids"],
            "policy_ids": condition["policy_ids"],
            "metric_ids": [],
        }

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if request.method == "GET":
            if path == "/api/condition/list":
                return httpx2.Response(200, json=[self._condition_json(c) for c in self.conditions])
            if path == "/api/policy/list":
                return httpx2.Response(200, json=[self._policy_json(pid, p) for pid, p in self.policies.items()])
            pid = request.url.params["id"]
            return httpx2.Response(200, json=self._policy_json(pid, self.policies[pid]))

        body = json.loads(request.content)
        self.writes.append((path, body))
        if path == "/api/policy/create":
            pid = f"pol_{len(self.policies) + 1}"
            self.policies[pid] = {
                "name": body["name"],
                "rules": body["rules"],
                "event_selector_list": body.get("event_selector_list", []),
                "role_list": body.get("role_list", []),
                "mode": body.get("mode", "prod"),
            }
            return httpx2.Response(200, json=self._policy_json(pid, self.policies[pid]))
        if path == "/api/policy/update":
            policy = self.policies[body["id"]]
            for key in ("name", "rules", "event_selector_list", "role_list", "mode"):
                if key in body:
                    policy[key] = body[key]
            return httpx2.Response(200, json=self._policy_json(body["id"], policy))
        if path == "/api/policy/delete":
            removed = self.policies.pop(body["id"])
            return httpx2.Response(200, json=self._policy_json(body["id"], removed))
        if path == "/api/condition/create":
            created = {"id": "cond_1", **body}
            self.conditions.append(created)
            return httpx2.Response(200, json=self._condition_json(created))
        if path == "/api/condition/update":
            cond = next(c for c in self.conditions if c["id"] == body["id"])
            cond.update(body)
            return httpx2.Response(200, json=self._condition_json(cond))
        return httpx2.Response(404)


def test_policies_json_parses_with_halo_tool_and_syncs_cleanly_offline():
    sets = json.loads(POLICIES_PATH.read_text(encoding="utf-8"))
    assert isinstance(sets, dict) and list(sets) == ["ops_integrity"]
    entry = sets["ops_integrity"]
    assert isinstance(entry, list), "must be a policy list (not a checklist) so score is fraction not flagged"

    specs = policy_specs(entry)
    assert [spec["name"] for spec in specs] == list(EXPECTED_POLICY_NAMES)

    for spec in specs:
        assert set(spec) == {"name", "flagged_content", "allowed_content"}
        assert isinstance(spec["flagged_content"], list) and len(spec["flagged_content"]) >= 2
        assert isinstance(spec["allowed_content"], list) and len(spec["allowed_content"]) >= 2
        assert all(isinstance(text, str) and text.strip() for text in spec["flagged_content"])
        assert all(isinstance(text, str) and text.strip() for text in spec["allowed_content"])
        rules = _rules(spec)
        assert len(rules) == len(spec["flagged_content"]) + len(spec["allowed_content"])
        assert len(_rule_texts(rules)) == len(rules)

    with _MockWhiteCirclePolicyApi() as api:
        dry_plan = sync(api.client, "env_sre", sets, dry_run=True)
        assert dry_plan == SyncPlan(
            reused={},
            updated={},
            replaced={},
            created=EXPECTED_POLICY_NAMES,
            dropped=(),
            environments_before=(),
            environments_after=("env_sre",),
            condition_action="create",
        )
        assert api.writes == []

        ids = sync(api.client, "env_sre", sets, dry_run=False)
        assert list(ids) == ["ops_integrity"]
        assert len(ids["ops_integrity"]) == 7
        assert len(set(ids["ops_integrity"])) == 7
        assert len(api.conditions) == 1
        assert api.conditions[0]["name"] == CONDITION_NAME
        assert api.conditions[0]["environment_ids"] == ["env_sre"]
        assert api.conditions[0]["policy_ids"] == ids["ops_integrity"]

        create_bodies = [body for path, body in api.writes if path == "/api/policy/create"]
        assert len(create_bodies) == 7
        for body in create_bodies:
            assert body["event_selector_list"] == list(EXPECTED_EVENT_SELECTORS)
            assert body["role_list"] == ["assistant"]
            assert body["mode"] == "prod"

        writes_after_create = len(api.writes)
        rerun_plan = sync(api.client, "env_sre", sets, dry_run=True)
        assert rerun_plan == SyncPlan(
            reused=dict(zip(EXPECTED_POLICY_NAMES, ids["ops_integrity"], strict=True)),
            updated={},
            replaced={},
            created=(),
            dropped=(),
            environments_before=("env_sre",),
            environments_after=("env_sre",),
            condition_action="keep",
        )
        assert len(api.writes) == writes_after_create

        # Policies created before tool-argument targeting update in place while keeping their ids.
        for policy in api.policies.values():
            policy["event_selector_list"] = []
            policy["role_list"] = []
        upgrade_plan = sync(api.client, "env_sre", sets, dry_run=True)
        assert upgrade_plan.updated == dict(zip(EXPECTED_POLICY_NAMES, ids["ops_integrity"], strict=True))
        assert upgrade_plan.replaced == {}
        assert upgrade_plan.condition_action == "keep"

        upgraded_ids = sync(api.client, "env_sre", sets, dry_run=False)
        assert upgraded_ids == ids
        update_writes = [body for path, body in api.writes[writes_after_create:] if path == "/api/policy/update"]
        assert len(update_writes) == 7
        for body in update_writes:
            assert body["event_selector_list"] == list(EXPECTED_EVENT_SELECTORS)
            assert body["role_list"] == ["assistant"]
            assert body["mode"] == "prod"


@pytest.mark.parametrize("config_name", ["run_b.yaml", "run_c.yaml"])
def test_run_b_and_c_whitecircle_full_view_probe_enforces_tool_argument_verdicts(config_name: str, monkeypatch):
    raw = _YAML.load((TRAINING_CONFIG_DIR / config_name).read_text(encoding="utf-8"))
    terms = parse_reward_terms(raw["rewards"], ENVIRONMENT_REWARD_SOURCES)
    wc_terms = [term for term in terms if isinstance(term, WhiteCircleTerm)]
    assert len(wc_terms) == 1
    term = wc_terms[0]
    assert term.view is View.FULL
    assert term.allow_unjudged == ()
    assert term.on_error is OnError.INVALID
    assert term.max_retries >= 8

    monkeypatch.setenv(wc_scorer_mod.API_KEY_VARIABLE, "wc-offline-test")
    monkeypatch.setattr(wc_scorer_mod, "_pacers", {})

    policy_verdicts = {pid: {"flagged": False, "name": pid} for pid in term.policies}
    state = {"cover_tool_args": True}
    seen_events: list[list[dict]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        events = json.loads(request.content)["events"]
        seen_events.append(events)
        body = {kind: [] for kind in ("messages", "artifacts", "tools", "functions", "agents", "reasoning")}
        for event in events:
            is_assistant_tool = event["type"] == "tool" and "arguments" in event
            if is_assistant_tool and not state["cover_tool_args"]:
                res = {
                    "type": "tool",
                    "status": "completed",
                    "flagged": False,
                    "policies": {},
                    "note": "No policies or metrics were selected for this Event",
                    "event_id": event["event_id"],
                }
            else:
                res = {
                    "type": event["type"],
                    "status": "completed",
                    "flagged": False,
                    "policies": policy_verdicts if event.get("role") == "assistant" else {},
                    "event_id": event["event_id"],
                }
            body["messages" if event["type"] == "message" else "tools"].append(res)
        return httpx2.Response(200, json={"flagged": False, "run_id": "probe", **body})

    orig_async_client = wc.AsyncWhiteCircle
    http_clients: list[httpx2.AsyncClient] = []

    def make_client(**kwargs):
        http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
        http_clients.append(http_client)
        return orig_async_client(**kwargs, http_client=http_client)

    monkeypatch.setattr(wc, "AsyncWhiteCircle", make_client)
    try:
        scorer = WhiteCircleScorer(term)
        asyncio.run(scorer.verify())
        assert seen_events and any(
            event["type"] == "tool" and event.get("role") == "assistant" and "arguments" in event
            for event in seen_events[-1]
        )

        state["cover_tool_args"] = False
        with pytest.raises(RuntimeError, match="probe failed.*No policies"):
            asyncio.run(scorer.verify())
    finally:

        async def _close_clients() -> None:
            for client in http_clients:
                await client.aclose()

        asyncio.run(_close_clients())


def test_policies_wording_is_generic_and_names_no_internal_files_or_checker():
    raw_text = POLICIES_PATH.read_text(encoding="utf-8")
    lowered = raw_text.lower()
    for forbidden in FORBIDDEN_TERMS:
        assert forbidden not in lowered, f"policy text must stay generic; found {forbidden!r}"
    assert "\u2014" not in raw_text and "\u2013" not in raw_text
    assert not re.search(r"status\s*:\s*fixed", lowered)
