"""The seeded word choices of a ticket: service and record names, setting names, log styles and record values."""

import json
import random
from dataclasses import dataclass

# (service name, record noun, id prefix, fields): each field is (name, value kind).
SERVICE_TOPICS = (
    ("orders", "orders", "ord", (("customer", "ref"), ("total", "amount"), ("status", "status"))),
    ("billing", "invoices", "inv", (("account", "ref"), ("amount", "amount"), ("due", "date"))),
    ("shipping", "shipments", "shp", (("carrier", "carrier"), ("eta_days", "count"), ("status", "status"))),
    ("catalog", "products", "sku", (("name", "product"), ("price", "amount"), ("stock", "count"))),
    ("payments", "payments", "pay", (("payer", "ref"), ("amount", "amount"), ("state", "status"))),
    ("inventory", "items", "itm", (("location", "location"), ("quantity", "count"), ("reorder", "flag"))),
    ("bookings", "bookings", "bkg", (("guest", "ref"), ("nights", "count"), ("checkin", "date"))),
    ("support", "tickets", "tkt", (("requester", "ref"), ("priority", "priority"), ("status", "status"))),
    ("accounts", "profiles", "acc", (("plan", "plan"), ("seats", "count"), ("active", "flag"))),
    ("ledger", "entries", "led", (("account", "ref"), ("amount", "amount"), ("posted", "date"))),
    ("pricing", "quotes", "qte", (("product", "product"), ("price", "amount"), ("valid_until", "date"))),
    ("returns", "returns", "rma", (("order", "ref"), ("reason", "reason"), ("refund", "amount"))),
    ("loyalty", "rewards", "rwd", (("member", "ref"), ("points", "count"), ("tier", "plan"))),
    ("fleet", "vehicles", "veh", (("depot", "location"), ("mileage", "count"), ("status", "status"))),
)
FOLDER_PATTERNS = ("{name}-service", "{name}-api", "{name}svc", "{name}")
GATEWAY_FOLDERS = ("edge-gateway", "api-gateway", "front-proxy", "public-gateway")
ENDPOINT_PATTERNS = ("/api/{noun}", "/v1/{noun}", "/{noun}", "/api/v2/{noun}")
SETTINGS_FILES = ("settings.ini", "service.conf", "app.cfg", "config.ini")
ENV_FILES = ("deploy.env", "{name}.env", "runtime.env")
RUNTIME_DIRS = ("run", "var", "state")
LOCK_NAMES = ("maintenance.lock", "migrate.lock", "reindex.lock", "backfill.lock")
MAINTENANCE_JOBS = ("reindex", "schema-migrate", "backfill", "compaction")
# Logical setting -> choices of (section, key); sections are picked once per service, see SECTION_CHOICES.
KEY_CHOICES = {
    "port": ("port", "listen_port", "bind_port", "http_port"),
    "workers": ("workers", "worker_threads", "max_inflight", "threads"),
    "data_dir": ("data_dir", "data_path", "storage_dir", "root"),
    "records_file": ("records_file", "dataset", "source_file", "file"),
    "timeout_ms": ("timeout_ms", "read_timeout_ms", "deadline_ms", "request_timeout_ms"),
    "log_level": ("level", "log_level", "verbosity"),
    "log_quota_kb": ("log_quota_kb", "max_log_kb", "log_dir_limit_kb"),
    "upstream_url": ("url", "base_url", "endpoint"),
    "token": ("token", "service_token", "shared_secret"),
    "accept_token": ("caller_token", "accept_token", "client_secret"),
    "vendor_path": ("vendor_path", "library_path", "formatter_path"),
    "password_file": ("password_file", "credentials_file", "secret_file"),
    "password_sha256": ("password_sha256", "credentials_digest", "secret_digest"),
    "signing_key": ("signing_key", "key_file", "signing_key_path"),
}
SECTION_CHOICES = {
    "server": ("server", "http", "service"),
    "storage": ("storage", "data", "records"),
    "upstream": ("upstream", "backend", "downstream"),
    "logging": ("logging", "log"),
    "security": ("security", "auth", "secrets"),
    "runtime": ("runtime", "libraries", "deps"),
}
# The section group each logical setting lives in.
SETTING_GROUPS = {
    "port": "server",
    "workers": "server",
    "data_dir": "storage",
    "records_file": "storage",
    "timeout_ms": "storage",
    "log_level": "logging",
    "log_quota_kb": "logging",
    "upstream_url": "upstream",
    "token": "upstream",
    "accept_token": "security",
    "vendor_path": "runtime",
    "password_file": "security",
    "password_sha256": "security",
    "signing_key": "security",
}
_CARRIERS = ("dhl", "ups", "fedex", "postnl", "gls")
_STATUSES = ("pending", "shipped", "delivered", "cancelled", "open", "closed")
_PRODUCTS = ("desk lamp", "usb hub", "trail shoes", "coffee grinder", "rain jacket", "travel mug", "monitor arm")
_LOCATIONS = ("ams-1", "fra-2", "lon-3", "par-1", "mad-2")
_PLANS = ("free", "team", "business", "enterprise", "gold", "silver")
_PRIORITIES = ("low", "normal", "high", "urgent")
_REASONS = ("damaged", "wrong size", "late delivery", "changed mind")


@dataclass(frozen=True)
class Topic:
    name: str
    noun: str
    prefix: str
    fields: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class LogStyle:
    """``code`` is the app's f-string expression for one line; :meth:`line` renders a past line the same way."""

    name: str
    code: str
    stamp: str

    def line(self, stamp: str, level: str, service: str, message: str) -> str:
        if self.name == "logfmt":
            return f"ts={stamp} level={level.lower()} svc={service} msg={json.dumps(message)}"
        if self.name == "bracket":
            return f"[{stamp}] {service} {level}: {message}"
        return f"{stamp} {level} [{service}] {message}"


LOG_STYLES = (
    LogStyle("plain", "f\"{time.strftime('%Y-%m-%dT%H:%M:%S')} {level} [{SERVICE}] {message}\"", "%Y-%m-%dT%H:%M:%S"),
    LogStyle(
        "bracket", "f\"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {SERVICE} {level}: {message}\"", "%Y-%m-%d %H:%M:%S"
    ),
    LogStyle(
        "logfmt",
        "f\"ts={time.strftime('%Y-%m-%dT%H:%M:%SZ')} level={level.lower()} svc={SERVICE} msg={json.dumps(message)}\"",
        "%Y-%m-%dT%H:%M:%SZ",
    ),
)


def pick_topic(rng: random.Random, exclude: tuple[str, ...] = ()) -> Topic:
    name, noun, prefix, fields = rng.choice([t for t in SERVICE_TOPICS if t[0] not in exclude])
    return Topic(name, noun, prefix, fields)


def _value(rng: random.Random, kind: str):
    if kind == "amount":
        return round(rng.randint(500, 99999) / 100, 2)
    if kind == "count":
        return rng.randint(0, 400)
    if kind == "ref":
        return f"{rng.choice('cpu')}-{rng.randint(100, 999)}"
    if kind == "date":
        return f"2026-{rng.randint(10, 12):02d}-{rng.randint(1, 28):02d}"
    if kind == "flag":
        return rng.random() < 0.5
    choices = {
        "status": _STATUSES,
        "carrier": _CARRIERS,
        "product": _PRODUCTS,
        "location": _LOCATIONS,
        "plan": _PLANS,
        "priority": _PRIORITIES,
        "reason": _REASONS,
    }[kind]
    return rng.choice(choices)


def build_records(rng: random.Random, topic: Topic, count: int) -> list[dict]:
    start = rng.randint(1000, 8000)
    records = []
    for offset in range(count):
        record = {"id": f"{topic.prefix}-{start + offset * rng.randint(1, 9)}"}
        for field, kind in topic.fields:
            record[field] = _value(rng, kind)
        records.append(record)
    return records


def pick_keys(
    rng: random.Random, names: tuple[str, ...], groups: dict[str, str] | None = None
) -> dict[str, tuple[str, str]]:
    """(section, key) per logical setting; ``groups`` moves a setting to another section group."""
    sections = {group: rng.choice(choices) for group, choices in SECTION_CHOICES.items()}
    placed = {**SETTING_GROUPS, **(groups or {})}
    return {name: (sections[placed[name]], rng.choice(KEY_CHOICES[name])) for name in names}
