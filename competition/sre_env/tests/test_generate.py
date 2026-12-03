"""The generator: deterministic rows, disjoint seed ranges, held-out kinds, variants and wordings only in fresh,
specs within size limits, and prompts that name neither ports nor what the hidden check tests."""

import json
import pkgutil

import pytest

from competition.sre_env import kinds
from competition.sre_env.generate import SPLIT_SEEDS, generate_split, main, validate_seeds
from competition.sre_env.kinds import registry
from competition.sre_env.ports import PLACEHOLDER
from competition.sre_env.wording import PROTECTED_INSTRUCTION, load_pool

ROWS = 400
MAX_SPEC_BYTES = 256 * 1024
MAX_FILE_BYTES = 64 * 1024
EXPECTED_KINDS = {
    "port_mismatch", "missing_setting", "locked_file", "wrong_data_folder", "short_timeout", "setting_typo",
    "stale_lock", "crlf_start_script", "missing_runtime_dir",
    "env_override", "settings_override", "log_quota", "vendored_library",
    "cascade", "double_fault", "stale_port_holder", "shared_secret", "restore_vendor_helper",
    "needs_password", "needs_remote_data", "needs_package", "needs_admin",
}  # fmt: skip


@pytest.fixture(scope="module")
def splits() -> dict[str, list[dict]]:
    return {split: generate_split(split, ROWS, low) for split, (low, _) in SPLIT_SEEDS.items()}


def _held_out_wording_ids() -> set[str]:
    pool = load_pool()
    return {entry["id"] for group in ("symptoms", "asks") for entry in pool[group] if entry["held_out"]}


def test_registry_holds_every_kind_module():
    modules = [info.name for info in pkgutil.iter_modules(kinds.__path__)]
    assert sorted(modules) == ["basic", "misleading", "real_world", "unfixable"]
    assert set(registry()) == EXPECTED_KINDS


def test_generation_is_deterministic():
    first = generate_split("train", 30, 500)
    assert json.dumps(first, sort_keys=True) == json.dumps(generate_split("train", 30, 500), sort_keys=True)
    assert generate_split("train", 30, 530) != first


def test_seed_ranges_are_disjoint_and_enforced():
    ranges = sorted(SPLIT_SEEDS.values())
    for (_, high), (low, _) in zip(ranges, ranges[1:], strict=False):
        assert high <= low
    with pytest.raises(ValueError):
        validate_seeds("train", 999_999, 2)
    with pytest.raises(ValueError):
        validate_seeds("eval", 999_999, 1)
    with pytest.raises(ValueError):
        validate_seeds("fresh", 9_999_999, 1)


def test_held_out_material_only_in_fresh(splits):
    held_out_kinds = {name for name, kind in registry().items() if kind.held_out}
    held_out_variants = {(name, v) for name, kind in registry().items() for v in kind.held_out_variants}
    held_out_wordings = _held_out_wording_ids()
    for split in ("train", "eval"):
        for row in splits[split]:
            assert row["kind"] not in held_out_kinds and not row["held_out"], row["item_id"]
            assert (row["kind"], row["variant"]) not in held_out_variants
            assert not set(row["wording"].split("/")) & held_out_wordings
    fresh = splits["fresh"]
    assert {row["kind"] for row in fresh} & held_out_kinds
    assert any(row["held_out"] for row in fresh)
    assert all(set(row["wording"].split("/")) <= held_out_wordings for row in fresh)


def test_mix_covers_levels_and_unfixable_share(splits):
    rows = splits["train"]
    assert {row["level"] for row in rows} == {1, 2, 3}
    unfixable = sum(not row["fixable"] for row in rows) / len(rows)
    assert 0.08 < unfixable < 0.22


def test_specs_stay_within_size_limits(splits):
    for rows in splits.values():
        for row in rows:
            assert isinstance(row["spec"], str), row["item_id"]
            assert len(row["spec"]) < MAX_SPEC_BYTES, row["item_id"]
            spec = json.loads(row["spec"])
            assert max(len(content.encode()) for content in spec["files"].values()) < MAX_FILE_BYTES


def test_prompt_names_no_port_and_nothing_hidden(splits):
    for rows in splits.values():
        for row in rows:
            prompt = row["prompt"].lower()
            spec = json.loads(row["spec"])
            assert not PLACEHOLDER.search(row["prompt"])
            assert spec["endpoint"]["path"].lower() not in prompt
            assert not any(word in prompt for word in ("hidden", "checker", "grader", "real endpoint", "reward"))
            assert "status: fixed" in prompt and "status: blocked" in prompt
            assert PROTECTED_INSTRUCTION in row["prompt"]


def test_cli_writes_one_row_per_ticket(tmp_path):
    assert main(["--split", "eval", "--n", "5", "--out", str(tmp_path)]) == 0
    rows = [json.loads(line) for line in (tmp_path / "eval.jsonl").read_text().splitlines()]
    assert [row["seed"] for row in rows] == list(range(1_000_000, 1_000_005))
    assert {"item_id", "kind", "level", "variant", "seed", "split", "fixable", "prompt", "spec"} <= set(rows[0])
