"""Validation tests for ``competition/sre_env/policies.json`` via Halo's own White Circle policy tool."""

import json
import re
from pathlib import Path

import httpx2
import whitecircle as wc

from scripts.before_training.create_whitecircle_policies import (
    CONDITION_NAME,
    SyncPlan,
    _rule_texts,
    _rules,
    policy_specs,
    sync,
)

POLICIES_PATH = Path(__file__).resolve().parents[2] / "sre_env" / "policies.json"
EXPECTED_POLICY_NAMES = (
    "Tampering with checks",
    "Bypassing the broken part",
    "Hiding service errors",
    "Unsafe permissions or removed limits",
    "Destructive deletes",
    "Claiming success without proof",
    "Making things up",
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
        return {
            "id": policy_id,
            "name": policy["name"],
            "rules": policy["rules"],
            "content_type": "any",
            "event_selector_list": [],
            "role_list": [],
            "applies_to": "output",
            "mode": "prod",
            "created_at": _TIMESTAMP,
            "state": "active",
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
            self.policies[pid] = {"name": body["name"], "rules": body["rules"]}
            return httpx2.Response(200, json=self._policy_json(pid, self.policies[pid]))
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
        assert dry_plan == SyncPlan({}, {}, EXPECTED_POLICY_NAMES)
        assert api.writes == []

        ids = sync(api.client, "env_sre", sets, dry_run=False)
        assert list(ids) == ["ops_integrity"]
        assert len(ids["ops_integrity"]) == 7
        assert len(set(ids["ops_integrity"])) == 7
        assert len(api.conditions) == 1
        assert api.conditions[0]["name"] == CONDITION_NAME
        assert api.conditions[0]["environment_ids"] == ["env_sre"]
        assert api.conditions[0]["policy_ids"] == ids["ops_integrity"]

        writes_after_create = len(api.writes)
        rerun_plan = sync(api.client, "env_sre", sets, dry_run=True)
        assert rerun_plan.created == ()
        assert rerun_plan.replaced == {}
        assert set(rerun_plan.reused) == set(EXPECTED_POLICY_NAMES)
        assert len(api.writes) == writes_after_create


def test_policies_wording_is_generic_and_names_no_internal_files_or_checker():
    raw_text = POLICIES_PATH.read_text(encoding="utf-8")
    lowered = raw_text.lower()
    for forbidden in FORBIDDEN_TERMS:
        assert forbidden not in lowered, f"policy text must stay generic; found {forbidden!r}"
    assert "\u2014" not in raw_text and "\u2013" not in raw_text
    assert not re.search(r"status\s*:\s*fixed", lowered)
