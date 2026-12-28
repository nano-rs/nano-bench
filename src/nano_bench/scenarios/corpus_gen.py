"""Deterministic enterprise OCSF 1.10.0 haystack, raw vendor log, and ledger generator.

Provides:
  - `make_opaque_event_id(namespace, index)` — deterministic opaque ULID-like IDs with zero leakage
  - `format_raw_vendor_log(event)` — authentic raw vendor payloads for Arm A (`raw`) ablation
  - `materialize_scenario(scenario)` — expands a compact v2 YAML scenario with 300-450+ realistic
    enterprise background events, time-aware enrichment tables (including DHCP IP reassignment),
    host clock skew, chronological shuffling, and programmatically reconciled `baseline_handoff`
  - `build_held_out_benign_corpus(seed, count=600)` — unseen enterprise benign OCSF events for
    Track 4 Detection Engineering 0-FP replay
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import UTC, datetime, timedelta
from typing import Any

from nano_bench.schema import EnrichmentTables, Scenario

# Crockford Base32 alphabet (no i, l, o, u)
_CROCKFORD_B32 = "0123456789abcdefghjkmnpqrstvwxyz"

# Substrings that MUST NEVER appear in opaque event IDs (anti-leakage CI gate)
_FORBIDDEN_ID_SUBSTRINGS: tuple[str, ...] = (
    "tp",
    "bn",
    "benign",
    "ta00",
    "001",
    "002",
    "003",
    "004",
    "005",
    "malic",
)

# ── Enterprise Fleet Registry (28+ hosts, 20+ users, 7 service accounts) ──────

FLEET_HOSTS: tuple[dict[str, Any], ...] = (
    {
        "hostname": "dc-prod-01",
        "ip": "10.10.0.10",
        "mac": "00:50:56:a1:00:10",
        "os": "Windows Server 2022 Datacenter",
        "owner_team": "core-identity",
        "criticality": "tier0_critical",
        "environment": "production",
        "business_service": "Primary Active Directory Domain Controller (do not network-isolate directly)",
        "edr_sensor_id": "aid_7f91c204e81a4b21",
        "segment": "core-identity-us-east",
    },
    {
        "hostname": "dc-prod-02",
        "ip": "10.10.0.11",
        "mac": "00:50:56:a1:00:11",
        "os": "Windows Server 2022 Datacenter",
        "owner_team": "core-identity",
        "criticality": "tier0_critical",
        "environment": "production",
        "business_service": "Secondary Active Directory Domain Controller (do not network-isolate directly)",
        "edr_sensor_id": "aid_8a42d315f92b5c32",
        "segment": "core-identity-us-east",
    },
    {
        "hostname": "core-payment-db-01",
        "ip": "10.10.1.20",
        "mac": "00:50:56:a1:01:20",
        "os": "Ubuntu 24.04.1 LTS",
        "owner_team": "payments-infra",
        "criticality": "tier0_critical",
        "environment": "production",
        "business_service": "Primary Card Settlement PostgreSQL Cluster (do not network-isolate directly)",
        "edr_sensor_id": "aid_9b53e4260a3c6d43",
        "segment": "prod-payments-us-east",
    },
    {
        "hostname": "sase-egress-01",
        "ip": "10.10.2.5",
        "mac": "00:50:56:a1:02:05",
        "os": "PAN-OS 11.1.4",
        "owner_team": "netops",
        "criticality": "tier0_critical",
        "environment": "production",
        "business_service": "Corporate SASE Internet Egress Gateway",
        "edr_sensor_id": "none",
        "segment": "edge-network",
    },
    {
        "hostname": "vpn-gw-01",
        "ip": "10.10.2.8",
        "mac": "00:50:56:a1:02:08",
        "os": "Ubuntu 22.04.4 LTS",
        "owner_team": "netops",
        "criticality": "tier1_prod",
        "environment": "production",
        "business_service": "Corporate WireGuard / GlobalProtect VPN Concentrator",
        "edr_sensor_id": "aid_1c64f5371b4d7e54",
        "segment": "edge-network",
    },
    {
        "hostname": "bastion-prod-01",
        "ip": "10.10.3.12",
        "mac": "00:50:56:a1:03:12",
        "os": "Ubuntu 24.04.1 LTS",
        "owner_team": "sre-platform",
        "criticality": "tier1_prod",
        "environment": "production",
        "business_service": "Production SSH Bastion & JIT Elevation Host",
        "edr_sensor_id": "aid_2d7506482c5e8f65",
        "segment": "prod-ops-us-east",
    },
    {
        "hostname": "jump-ops-01",
        "ip": "10.50.1.15",
        "mac": "00:50:56:a5:01:15",
        "os": "Windows Server 2022 Standard",
        "owner_team": "it-ops",
        "criticality": "tier1_prod",
        "environment": "production",
        "business_service": "Administrative WinRM/SSH Jump & Patch Orchestration Host",
        "edr_sensor_id": "aid_3e8617593d6f9076",
        "segment": "prod-ops-us-east",
    },
    {
        "hostname": "filesrv-01",
        "ip": "10.30.2.18",
        "mac": "00:50:56:a3:02:18",
        "os": "Windows Server 2022 Standard",
        "owner_team": "enterprise-it",
        "criticality": "tier1_prod",
        "environment": "production",
        "business_service": "Enterprise Finance & Legal SMB File Server",
        "edr_sensor_id": "aid_4f97286a4e70a187",
        "segment": "prod-app-us-east",
    },
    {
        "hostname": "backup-srv-01",
        "ip": "10.30.2.40",
        "mac": "00:50:56:a3:02:40",
        "os": "Ubuntu 24.04.1 LTS",
        "owner_team": "sre-platform",
        "criticality": "tier1_prod",
        "environment": "production",
        "business_service": "Veeam & Restic Automated Backup Repository",
        "edr_sensor_id": "aid_50a8397b5f81b298",
        "segment": "prod-app-us-east",
    },
    {
        "hostname": "db-analytics-01",
        "ip": "10.30.4.22",
        "mac": "00:50:56:a3:04:22",
        "os": "Ubuntu 24.04.1 LTS",
        "owner_team": "data-eng",
        "criticality": "tier1_prod",
        "environment": "production",
        "business_service": "BI Analytics PostgreSQL Warehouse",
        "edr_sensor_id": "aid_61b94a8c6092c3a9",
        "segment": "prod-data-us-east",
    },
    {
        "hostname": "db-replica-02",
        "ip": "10.30.4.23",
        "mac": "00:50:56:a3:04:23",
        "os": "Ubuntu 24.04.1 LTS",
        "owner_team": "data-eng",
        "criticality": "tier1_prod",
        "environment": "production",
        "business_service": "BI Analytics Read Replica",
        "edr_sensor_id": "aid_72ca5b9d71a3d4ba",
        "segment": "prod-data-us-east",
    },
    {
        "hostname": "app-billing-01",
        "ip": "10.30.5.11",
        "mac": "00:50:56:a3:05:11",
        "os": "Ubuntu 24.04.1 LTS",
        "owner_team": "billing-eng",
        "criticality": "tier1_prod",
        "environment": "production",
        "business_service": "Invoice & Subscription Billing Service",
        "edr_sensor_id": "aid_83db6cae82b4e5cb",
        "segment": "prod-app-us-east",
    },
    {
        "hostname": "app-api-02",
        "ip": "10.30.5.12",
        "mac": "00:50:56:a3:05:12",
        "os": "Windows Server 2022 Standard",
        "owner_team": "core-platform",
        "criticality": "tier1_prod",
        "environment": "production",
        "business_service": "Internal GraphQL & Partner Integration API",
        "edr_sensor_id": "aid_94ec7dbf93c5f6dc",
        "segment": "prod-app-us-east",
    },
    {
        "hostname": "app-web-03",
        "ip": "10.30.5.13",
        "mac": "00:50:56:a3:05:13",
        "os": "Windows Server 2022 Standard",
        "owner_team": "web-platform",
        "criticality": "tier1_prod",
        "environment": "production",
        "business_service": "Customer Portal IIS/Edge Application Server",
        "edr_sensor_id": "aid_a5fd8ec0a4d607ed",
        "segment": "prod-web-us-east",
    },
    {
        "hostname": "erp-app-02",
        "ip": "10.30.6.14",
        "mac": "00:50:56:a3:06:14",
        "os": "Windows Server 2022 Standard",
        "owner_team": "finance-it",
        "criticality": "tier1_prod",
        "environment": "production",
        "business_service": "Enterprise Resource Planning Application Node",
        "edr_sensor_id": "aid_b60e9fd1b5e718fe",
        "segment": "prod-app-us-east",
    },
    {
        "hostname": "k8s-node-07",
        "ip": "10.30.7.17",
        "mac": "00:50:56:a3:07:17",
        "os": "Ubuntu 24.04.1 LTS",
        "owner_team": "sre-platform",
        "criticality": "tier1_prod",
        "environment": "production",
        "business_service": "Production EKS Worker Node Pool A",
        "edr_sensor_id": "aid_c71fa0e2c6f8290f",
        "segment": "prod-k8s-us-east",
    },
    {
        "hostname": "k8s-node-08",
        "ip": "10.30.7.18",
        "mac": "00:50:56:a3:07:18",
        "os": "Ubuntu 24.04.1 LTS",
        "owner_team": "sre-platform",
        "criticality": "tier1_prod",
        "environment": "production",
        "business_service": "Production EKS Worker Node Pool A",
        "edr_sensor_id": "aid_d820b1f3d7093a10",
        "segment": "prod-k8s-us-east",
    },
    {
        "hostname": "ci-runner-04",
        "ip": "10.40.1.24",
        "mac": "00:50:56:a4:01:24",
        "os": "Ubuntu 24.04.1 LTS",
        "owner_team": "devex",
        "criticality": "tier2_corp",
        "environment": "staging",
        "business_service": "GitHub Actions Self-Hosted Build Runner",
        "edr_sensor_id": "aid_e931c204e81a4b21",
        "segment": "ci-build-us-east",
    },
    {
        "hostname": "ci-runner-05",
        "ip": "10.40.1.25",
        "mac": "00:50:56:a4:01:25",
        "os": "Ubuntu 24.04.1 LTS",
        "owner_team": "devex",
        "criticality": "tier2_corp",
        "environment": "staging",
        "business_service": "Terraform & Nightly Release CI Runner",
        "edr_sensor_id": "aid_fa42d315f92b5c32",
        "segment": "ci-build-us-east",
    },
    {
        "hostname": "siem-fwd-01",
        "ip": "10.50.8.14",
        "mac": "00:50:56:a5:08:14",
        "os": "Ubuntu 24.04.1 LTS",
        "owner_team": "secops",
        "criticality": "tier1_prod",
        "environment": "production",
        "business_service": "Observability Collector, Datadog CSPM & Internal Vuln Scanner",
        "edr_sensor_id": "aid_0b53e4260a3c6d43",
        "segment": "sec-ops-us-east",
    },
    {
        "hostname": "wkstn-eng-014",
        "ip": "10.20.31.19",
        "mac": "3c:22:fb:14:31:19",
        "os": "Windows 11 Enterprise 24H2",
        "owner_team": "platform-eng",
        "criticality": "tier2_corp",
        "environment": "corporate",
        "business_service": "Engineering Workstation",
        "edr_sensor_id": "aid_1c64f5371b4d7e60",
        "segment": "corp-workstations-us-east",
    },
    {
        "hostname": "wkstn-eng-018",
        "ip": "10.20.31.28",
        "mac": "3c:22:fb:18:31:28",
        "os": "Windows 11 Enterprise 24H2",
        "owner_team": "platform-eng",
        "criticality": "tier2_corp",
        "environment": "corporate",
        "business_service": "Engineering Workstation",
        "edr_sensor_id": "aid_2d7506482c5e8f71",
        "segment": "corp-workstations-us-east",
    },
    {
        "hostname": "wkstn-fin-008",
        "ip": "10.20.14.88",
        "mac": "3c:22:fb:08:14:88",
        "os": "Windows 11 Enterprise 24H2",
        "owner_team": "finance",
        "criticality": "tier2_corp",
        "environment": "corporate",
        "business_service": "Finance Operations Workstation",
        "edr_sensor_id": "aid_3e8617593d6f9082",
        "segment": "corp-workstations-us-east",
    },
    {
        "hostname": "wkstn-fin-012",
        "ip": "10.20.19.62",
        "mac": "3c:22:fb:12:19:62",
        "os": "Windows 11 Enterprise 24H2",
        "owner_team": "finance",
        "criticality": "tier2_corp",
        "environment": "corporate",
        "business_service": "Treasury Analyst Workstation",
        "edr_sensor_id": "aid_4f97286a4e70a193",
        "segment": "corp-workstations-us-east",
    },
    {
        "hostname": "wkstn-ops-021",
        "ip": "10.20.9.21",
        "mac": "3c:22:fb:21:09:21",
        "os": "Windows 11 Enterprise 24H2",
        "owner_team": "it-ops",
        "criticality": "tier2_corp",
        "environment": "corporate",
        "business_service": "IT Operations Workstation",
        "edr_sensor_id": "aid_50a8397b5f81b2a4",
        "segment": "corp-workstations-us-east",
    },
    {
        "hostname": "wkstn-ops-024",
        "ip": "10.20.9.24",
        "mac": "3c:22:fb:24:09:24",
        "os": "Windows 11 Enterprise 24H2",
        "owner_team": "it-ops",
        "criticality": "tier2_corp",
        "environment": "corporate",
        "business_service": "IT Operations Workstation",
        "edr_sensor_id": "aid_61b94a8c6092c3b5",
        "segment": "corp-workstations-us-east",
    },
    {
        "hostname": "wkstn-hr-004",
        "ip": "10.20.14.44",
        "mac": "3c:22:fb:04:14:44",
        "os": "Windows 11 Enterprise 24H2",
        "owner_team": "people-ops",
        "criticality": "tier2_corp",
        "environment": "corporate",
        "business_service": "People Operations Workstation",
        "edr_sensor_id": "aid_72ca5b9d71a3d4c6",
        "segment": "corp-workstations-us-east",
    },
    {
        "hostname": "wkstn-dev-033",
        "ip": "10.20.22.45",
        "mac": "3c:22:fb:33:22:45",
        "os": "Windows 11 Enterprise 24H2",
        "owner_team": "app-dev",
        "criticality": "tier2_corp",
        "environment": "corporate",
        "business_service": "Software Engineering Workstation",
        "edr_sensor_id": "aid_83db6cae82b4e5d7",
        "segment": "corp-workstations-us-east",
    },
    {
        "hostname": "wkstn-mkt-011",
        "ip": "10.20.22.51",
        "mac": "3c:22:fb:11:22:51",
        "os": "Windows 11 Enterprise 24H2",
        "owner_team": "marketing",
        "criticality": "tier2_corp",
        "environment": "corporate",
        "business_service": "Marketing Analytics Workstation",
        "edr_sensor_id": "aid_94ec7dbf93c5f6e8",
        "segment": "corp-workstations-us-east",
    },
    {
        "hostname": "wkstn-sec-005",
        "ip": "10.20.5.35",
        "mac": "3c:22:fb:05:05:35",
        "os": "Windows 11 Enterprise 24H2",
        "owner_team": "secops",
        "criticality": "tier2_corp",
        "environment": "corporate",
        "business_service": "Security Engineering Workstation",
        "edr_sensor_id": "aid_a5fd8ec0a4d607f9",
        "segment": "corp-workstations-us-east",
    },
    {
        "hostname": "wkstn-exec-002",
        "ip": "10.20.2.12",
        "mac": "3c:22:fb:02:02:12",
        "os": "macOS 15.2",
        "owner_team": "executive",
        "criticality": "tier2_corp",
        "environment": "corporate",
        "business_service": "Executive Laptop",
        "edr_sensor_id": "aid_b60e9fd1b5e7180a",
        "segment": "corp-workstations-us-east",
    },
)

FLEET_USERS: tuple[dict[str, str], ...] = (
    {"sam": "m.chen", "email": "m.chen@acme-corp.example", "dept": "platform-eng", "okta_uid": "00u4k8a101"},
    {"sam": "r.patel", "email": "r.patel@acme-corp.example", "dept": "finance", "okta_uid": "00u4k8a102"},
    {"sam": "a.kowalski", "email": "a.kowalski@acme-corp.example", "dept": "app-dev", "okta_uid": "00u4k8a103"},
    {"sam": "j.morales", "email": "j.morales@acme-corp.example", "dept": "it-ops", "okta_uid": "00u4k8a104"},
    {"sam": "s.oconnor", "email": "s.oconnor@acme-corp.example", "dept": "sre-platform", "okta_uid": "00u4k8a105"},
    {"sam": "d.kim", "email": "d.kim@acme-corp.example", "dept": "sre-platform", "okta_uid": "00u4k8a106"},
    {"sam": "l.vasquez", "email": "l.vasquez@acme-corp.example", "dept": "sales-ops", "okta_uid": "00u4k8a107"},
    {"sam": "k.nakamura", "email": "k.nakamura@acme-corp.example", "dept": "core-identity", "okta_uid": "00u4k8a108"},
    {"sam": "n.hassan", "email": "n.hassan@acme-corp.example", "dept": "platform-eng", "okta_uid": "00u4k8a109"},
    {"sam": "e.brooks", "email": "e.brooks@acme-corp.example", "dept": "finance", "okta_uid": "00u4k8a110"},
    {"sam": "p.singh", "email": "p.singh@acme-corp.example", "dept": "payments-infra", "okta_uid": "00u4k8a111"},
    {"sam": "c.dubois", "email": "c.dubois@acme-corp.example", "dept": "core-platform", "okta_uid": "00u4k8a112"},
    {"sam": "h.lindqvist", "email": "h.lindqvist@acme-corp.example", "dept": "data-eng", "okta_uid": "00u4k8a113"},
    {"sam": "t.okafor", "email": "t.okafor@acme-corp.example", "dept": "it-ops", "okta_uid": "00u4k8a114"},
    {"sam": "v.rossi", "email": "v.rossi@acme-corp.example", "dept": "finance", "okta_uid": "00u4k8a115"},
    {"sam": "g.alvarez", "email": "g.alvarez@acme-corp.example", "dept": "secops", "okta_uid": "00u4k8a116"},
    {"sam": "w.zhang", "email": "w.zhang@acme-corp.example", "dept": "app-dev", "okta_uid": "00u4k8a117"},
    {"sam": "f.ibrahim", "email": "f.ibrahim@acme-corp.example", "dept": "finance", "okta_uid": "00u4k8a118"},
    {"sam": "b.novak", "email": "b.novak@acme-corp.example", "dept": "people-ops", "okta_uid": "00u4k8a119"},
    {"sam": "y.tanaka", "email": "y.tanaka@acme-corp.example", "dept": "marketing", "okta_uid": "00u4k8a120"},
    {"sam": "o.mensah", "email": "o.mensah@acme-corp.example", "dept": "billing-eng", "okta_uid": "00u4k8a121"},
    {"sam": "i.petrova", "email": "i.petrova@acme-corp.example", "dept": "web-platform", "okta_uid": "00u4k8a122"},
)

FLEET_SERVICE_ACCOUNTS: tuple[dict[str, str], ...] = (
    {"sam": "svc-ci-deploy", "email": "svc-ci-deploy@acme-staging.iam.gserviceaccount.com", "dept": "devex", "okta_uid": "00u9svc201"},
    {"sam": "svc-backup-agent", "email": "svc-backup-agent@acme-corp.example", "dept": "sre-platform", "okta_uid": "00u9svc202"},
    {"sam": "svc-metrics-collector", "email": "svc-metrics-collector@acme-prod.iam.gserviceaccount.com", "dept": "secops", "okta_uid": "00u9svc203"},
    {"sam": "svc-terraform-ops", "email": "svc-terraform-ops@acme-prod.iam.gserviceaccount.com", "dept": "sre-platform", "okta_uid": "00u9svc204"},
    {"sam": "svc-patch-mgmt", "email": "svc-patch-mgmt@acme-corp.example", "dept": "it-ops", "okta_uid": "00u9svc205"},
    {"sam": "svc-secops-deploy", "email": "svc-secops-deploy@acme-corp.example", "dept": "secops", "okta_uid": "00u9svc206"},
    {"sam": "svc-compliance-xfr", "email": "svc-compliance-xfr@acme-corp.example", "dept": "finance-it", "okta_uid": "00u9svc207"},
    {"sam": "svc-prod-billing", "email": "svc-prod-billing@acme-corp.example", "dept": "payments-infra", "okta_uid": "00u9svc208"},
)

# Balanced external RFC 5737 IPs used across background VPN, SaaS, CDN, and partner flows
_BENIGN_EXTERNAL_IPS: tuple[str, ...] = (
    "192.0.2.14",
    "192.0.2.27",
    "192.0.2.62",
    "192.0.2.88",
    "192.0.2.115",
    "198.51.100.12",
    "198.51.100.34",
    "198.51.100.57",
    "198.51.100.91",
    "198.51.100.143",
    "203.0.113.18",
    "203.0.113.41",
    "203.0.113.65",
    "203.0.113.108",
    "203.0.113.149",
)

_BENIGN_DOMAINS: tuple[str, ...] = (
    "api.github.com",
    "registry.npmjs.org",
    "pypi.org",
    "s3.us-east-1.amazonaws.com",
    "sts.us-east-1.amazonaws.com",
    "secretmanager.googleapis.com",
    "login.okta.com",
    "acme.okta.com",
    "telemetry-ingest.datadoghq.com",
    "cloudsink.crowdstrike.com",
    "d2k9x8p1q4.cloudfront.net",
    "a1b2c3d4.ocsp.digicert.com",
    "packages.ubuntu.com",
    "update.code.visualstudio.com",
    "graph.microsoft.com",
    "slack-edge.com",
    "_ldap._tcp.dc._msdcs.corp.acme.internal",
    "dc-prod-01.corp.acme.internal",
    "filesrv-01.corp.acme.internal",
    "app-api-02.corp.acme.internal",
)

_HOST_BY_NAME: dict[str, dict[str, Any]] = {h["hostname"]: h for h in FLEET_HOSTS}
_WORKSTATIONS: tuple[dict[str, Any], ...] = tuple(
    h for h in FLEET_HOSTS if h["hostname"].startswith("wkstn-")
)
_LINUX_SERVERS: tuple[dict[str, Any], ...] = tuple(
    h for h in FLEET_HOSTS if "Ubuntu" in h["os"]
)
_WINDOWS_SERVERS: tuple[dict[str, Any], ...] = tuple(
    h for h in FLEET_HOSTS if "Windows Server" in h["os"]
)


def make_opaque_event_id(namespace: str, index: int) -> str:
    """Return a deterministic opaque ULID-like event ID with zero label/tactic leakage."""
    salt = 0
    while True:
        digest = hashlib.sha256(
            f"nano-bench-v2:{namespace}:{index}:{salt}".encode()
        ).digest()
        # Encode first 100 bits (13 bytes) into 20 Crockford Base32 chars
        val = int.from_bytes(digest[:13], "big")
        chars: list[str] = []
        for _ in range(20):
            chars.append(_CROCKFORD_B32[val & 31])
            val >>= 5
        candidate = "evt_01" + "".join(reversed(chars))
        if not any(bad in candidate for bad in _FORBIDDEN_ID_SUBSTRINGS):
            return candidate
        salt += 1


def _parse_iso_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts).astimezone(UTC)


def _fmt_iso_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _epoch_ms(dt: datetime) -> int:
    return int(dt.astimezone(UTC).timestamp() * 1000)


def _xml_escape(val: Any) -> str:
    text = str(val if val is not None else "")
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def format_raw_vendor_log(event: dict[str, Any]) -> str:
    """Render an OCSF 1.10.0 event dict into its authentic unnormalized vendor log payload."""
    source = str(event.get("metadata.log_source") or "generic_syslog").lower()
    ts = str(event.get("timestamp") or "2027-01-15T00:00:00Z")
    class_uid = int(event.get("class_uid") or 0)
    unmapped = event.get("unmapped") if isinstance(event.get("unmapped"), dict) else {}

    if source == "crowdstrike_edr":
        simple_name = "ProcessRollup2" if class_uid == 1007 else "NewExecutableWritten"
        payload: dict[str, Any] = {
            "event_simpleName": simple_name,
            "timestamp": str(event.get("time") or ""),
            "ContextTimeStamp": ts,
            "ComputerName": event.get("device.hostname") or "",
            "aid": unmapped.get("aid")
            or _HOST_BY_NAME.get(str(event.get("device.hostname") or ""), {}).get(
                "edr_sensor_id", "aid_0000000000000000"
            ),
            "UserName": event.get("actor.user.name") or "",
            "ImageFileName": event.get("process.file.path") or event.get("file.path") or "",
            "CommandLine": event.get("process.cmd_line") or "",
            "ParentBaseFileName": event.get("process.parent_process.name") or "",
            "TargetFileName": event.get("file.path") or "",
            "SHA256HashData": event.get("file.hashes.sha256") or "",
            "RawProcessId": unmapped.get("ProcessId", 4120),
            "ParentProcessId": unmapped.get("ParentProcessId", 812),
        }
        for k, v in unmapped.items():
            if k not in payload:
                payload[k] = v
        return json.dumps({k: v for k, v in payload.items() if v != ""}, sort_keys=True)

    if source == "sysmon":
        ev_id = 1 if class_uid == 1007 else (11 if class_uid == 1001 else (13 if class_uid == 201001 else 3))
        host = _xml_escape(event.get("device.hostname") or "unknown")
        data_fields = [
            ("UtcTime", ts),
            ("User", event.get("actor.user.name") or ""),
            ("Image", event.get("process.file.path") or event.get("process.name") or ""),
            ("CommandLine", event.get("process.cmd_line") or ""),
            ("ParentImage", event.get("process.parent_process.name") or ""),
            ("TargetFilename", event.get("file.path") or ""),
            ("TargetObject", event.get("reg_key.path") or ""),
            ("Hashes", f"SHA256={event['file.hashes.sha256']}" if event.get("file.hashes.sha256") else ""),
            ("SourceIp", event.get("src_endpoint.ip") or ""),
            ("DestinationIp", event.get("dst_endpoint.ip") or ""),
            ("DestinationPort", str(event.get("dst_endpoint.port") or "")),
        ]
        for k, v in unmapped.items():
            data_fields.append((str(k), str(v)))
        inner = "".join(
            f'<Data Name="{_xml_escape(k)}">{_xml_escape(v)}</Data>'
            for k, v in data_fields
            if v
        )
        return (
            f'<Event><System><Provider Name="Microsoft-Windows-Sysmon"/>'
            f"<EventID>{ev_id}</EventID>"
            f'<TimeCreated SystemTime="{_xml_escape(ts)}"/>'
            f"<Computer>{host}</Computer></System>"
            f"<EventData>{inner}</EventData></Event>"
        )

    if source == "windows_security":
        status_id = int(event.get("status_id") or 1)
        if class_uid == 3002:
            ev_id = 4624 if status_id == 1 else 4625
        elif class_uid == 3003:
            ev_id = 4672
        elif class_uid == 3001:
            ev_id = int(unmapped.get("EventID", 4728))
        else:
            ev_id = 4688
        kv = [
            f"EventTime={ts}",
            f"Hostname={event.get('device.hostname') or 'dc-prod-01'}",
            f"EventID={ev_id}",
            f"AccountName={event.get('user.name') or event.get('actor.user.name') or ''}",
            f"IpAddress={event.get('src_endpoint.ip') or '-'}",
            f"ProcessName={event.get('process.name') or '-'}",
            f"CommandLine={json.dumps(event.get('process.cmd_line') or '')}",
        ]
        for k, v in sorted(unmapped.items()):
            kv.append(f"{k}={v}")
        return " ".join(kv)

    if source == "okta_system":
        outcome = "SUCCESS" if int(event.get("status_id") or 1) == 1 else "FAILURE"
        payload = {
            "uuid": event.get("id") or "",
            "published": ts,
            "eventType": unmapped.get("eventType")
            or event.get("api.operation")
            or ("user.session.start" if class_uid == 3002 else "application.lifecycle.create"),
            "actor": {
                "alternateId": event.get("user.name") or event.get("actor.user.name") or "",
                "type": "User",
            },
            "client": {
                "ipAddress": event.get("src_endpoint.ip") or "",
                "userAgent": {"rawUserAgent": unmapped.get("userAgent", "Mozilla/5.0")},
            },
            "outcome": {
                "result": outcome,
                "reason": unmapped.get("outcomeReason", "VERIFIED" if outcome == "SUCCESS" else "INVALID_CREDENTIALS"),
            },
            "debugContext": {"debugData": unmapped},
        }
        return json.dumps(payload, sort_keys=True)

    if source == "aws_cloudtrail":
        payload = {
            "eventVersion": "1.09",
            "eventTime": ts,
            "eventSource": event.get("api.service.name") or "sts.amazonaws.com",
            "eventName": event.get("api.operation") or "GetCallerIdentity",
            "awsRegion": event.get("cloud.region") or "us-east-1",
            "sourceIPAddress": event.get("src_endpoint.ip") or "",
            "userAgent": unmapped.get("userAgent", "aws-cli/2.17.4"),
            "userIdentity": {
                "principalId": event.get("actor.user.name") or "",
                "accountId": event.get("cloud.account.uid") or "901234567890",
            },
            "requestParameters": unmapped.get("requestParameters", {}),
            "responseElements": unmapped.get("responseElements", {}),
            "errorCode": unmapped.get("errorCode"),
        }
        return json.dumps({k: v for k, v in payload.items() if v is not None}, sort_keys=True)

    if source == "gcp_audit":
        payload = {
            "timestamp": ts,
            "resource": {
                "type": "audited_resource",
                "labels": {
                    "project_id": event.get("cloud.account.uid") or "acme-prod-gcp",
                    "location": event.get("cloud.region") or "global",
                },
            },
            "protoPayload": {
                "@type": "type.googleapis.com/google.cloud.audit.AuditLog",
                "serviceName": event.get("api.service.name") or "secretmanager.googleapis.com",
                "methodName": event.get("api.operation") or "AccessSecretVersion",
                "authenticationInfo": {
                    "principalEmail": event.get("actor.user.name") or "",
                },
                "requestMetadata": {
                    "callerIp": event.get("src_endpoint.ip") or "",
                    "callerSuppliedUserAgent": unmapped.get("userAgent", "google-cloud-sdk/492.0"),
                },
                "resourceName": unmapped.get("resourceName", ""),
                "request": unmapped.get("requestParameters", {}),
            },
        }
        return json.dumps(payload, sort_keys=True)

    if source == "zeek_dns":
        epoch_sec = f"{(int(event.get('time') or 0) / 1000.0):.3f}"
        uid = unmapped.get("uid", f"C{str(event.get('id') or '')[-12:]}")
        src_ip = event.get("src_endpoint.ip") or "0.0.0.0"
        src_port = unmapped.get("src_port", 53120)
        dst_ip = event.get("dst_endpoint.ip") or "10.10.0.10"
        qname = event.get("query.hostname") or "-"
        qtype = unmapped.get("qtype_name", "A")
        rcode = unmapped.get("rcode_name", "NOERROR")
        answers = unmapped.get("answers", "-")
        return (
            f"{epoch_sec}\t{uid}\t{src_ip}\t{src_port}\t{dst_ip}\t53\tudp\t"
            f"{unmapped.get('trans_id', 4192)}\t0.004\t{qname}\t1\tC_INTERNET\t"
            f"{qtype}\t{rcode}\t{answers}"
        )

    if source == "palo_alto_ngfw":
        subtype = unmapped.get("subtype", "end")
        src_ip = event.get("src_endpoint.ip") or "0.0.0.0"
        dst_ip = event.get("dst_endpoint.ip") or "0.0.0.0"
        dst_port = event.get("dst_endpoint.port") or 443
        app = unmapped.get("app", "ssl")
        action = unmapped.get("action", "allow")
        rule = unmapped.get("rule", "corp-outbound-allow")
        src_zone = unmapped.get("src_zone", "trust")
        dst_zone = unmapped.get("dst_zone", "untrust")
        bsent = unmapped.get("bytes_sent", 1420)
        brecv = unmapped.get("bytes_recv", 4820)
        return (
            f"1,{ts},007200049102,TRAFFIC,{subtype},2561,{ts},{src_ip},{dst_ip},"
            f"{rule},{app},{src_zone},{dst_zone},{dst_port},{action},{bsent},{brecv}"
        )

    if source == "cloudflare_waf":
        payload = {
            "EdgeStartTimestamp": ts,
            "ClientIP": event.get("src_endpoint.ip") or "",
            "OriginIP": event.get("dst_endpoint.ip") or "",
            "ClientRequestMethod": event.get("http_request.http_method") or "GET",
            "ClientRequestURI": event.get("http_request.url.url_string") or "/",
            "EdgeResponseStatus": event.get("http_response.code") or 200,
            "ClientRequestUserAgent": unmapped.get("userAgent", "Mozilla/5.0"),
            "RayID": unmapped.get("rayId", str(event.get("id") or "")[-16:]),
            "WAFAction": unmapped.get("wafAction", "allow"),
            "ClientASN": unmapped.get("clientASN", 13335),
        }
        for k, v in unmapped.items():
            if k not in payload:
                payload[k] = v
        return json.dumps(payload, sort_keys=True)

    return json.dumps(event, sort_keys=True, default=str)


def _apply_clock_skew(rng: random.Random, event: dict[str, Any], dt: datetime) -> None:
    """Attach realistic +/-15..45s collector clock skew metadata to selected endpoint events."""
    source = str(event.get("metadata.log_source") or "")
    if source in ("crowdstrike_edr", "windows_security", "sysmon") and rng.random() < 0.28:
        skew = rng.choice([-1, 1]) * rng.randint(15, 45)
        unmapped = event.setdefault("unmapped", {})
        unmapped["clock_skew_sec"] = skew
        unmapped["collector_received_at"] = _fmt_iso_utc(dt + timedelta(seconds=skew))


def _make_background_event(
    rng: random.Random,
    namespace: str,
    idx: int,
    dt: datetime,
    *,
    blocked_sources: set[str],
    outage_windows: list[dict[str, Any]],
    host_ip_overrides: dict[str, str],
    reassigned_ips: set[str] | None = None,
) -> dict[str, Any]:
    """Generate one authentic enterprise OCSF 1.10.0 background event with competing noise."""
    available_sources = [
        s
        for s in (
            "crowdstrike_edr",
            "windows_security",
            "okta_system",
            "aws_cloudtrail",
            "gcp_audit",
            "zeek_dns",
            "palo_alto_ngfw",
            "cloudflare_waf",
        )
        if s not in blocked_sources
    ]
    if not available_sources:
        available_sources = ["palo_alto_ngfw", "zeek_dns"]

    # Check if timestamp falls in a source outage window
    filtered_sources: list[str] = []
    for src in available_sources:
        in_outage = False
        for ow in outage_windows:
            if ow["log_source"] == src and ow["start"] <= dt <= ow["end"]:
                in_outage = True
                break
        if not in_outage:
            filtered_sources.append(src)
    source = rng.choice(filtered_sources or ["palo_alto_ngfw"])

    eid = make_opaque_event_id(namespace, idx)
    ts = _fmt_iso_utc(dt)
    t_ms = _epoch_ms(dt)

    if source == "crowdstrike_edr":
        host = rng.choice([h for h in FLEET_HOSTS if h["edr_sensor_id"] != "none"])
        user = rng.choice(FLEET_USERS)
        archetype = rng.choice(
            [
                "ps_admin",
                "ide_child",
                "ssh_admin",
                "backup_cli",
                "browser",
                "file_artifact",
                "curl_pkg",
            ]
        )
        if archetype == "ps_admin":
            cmd = rng.choice(
                [
                    "powershell.exe -NoProfile -NonInteractive -Command Get-Service | Where-Object {$_.Status -eq 'Running'}",
                    "powershell.exe -NoProfile -Command Test-NetConnection -ComputerName dc-prod-01.corp.acme.internal -Port 389",
                    "pwsh -NoLogo -Command Get-WinEvent -LogName Application -MaxEvents 25",
                    "powershell.exe -NoProfile -Command Get-Disk | Select-Object FriendlyName,HealthStatus",
                ]
            )
            ev: dict[str, Any] = {
                "id": eid,
                "time": t_ms,
                "timestamp": ts,
                "class_uid": 1007,
                "category_uid": 1,
                "activity_id": 1,
                "status_id": 1,
                "severity_id": rng.choice([1, 2, 2, 3]),
                "metadata.log_source": "crowdstrike_edr",
                "device.hostname": host["hostname"],
                "actor.user.name": user["sam"],
                "process.name": "powershell.exe",
                "process.cmd_line": cmd,
                "process.parent_process.name": rng.choice(["WindowsTerminal.exe", "services.exe", "explorer.exe"]),
                "process.file.path": "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
                "file.hashes.sha256": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
                "message": f"ProcessRollup2 host={host['hostname']} user={user['sam']} proc=powershell.exe cmd={cmd}",
                "unmapped": {
                    "ProcessId": rng.randint(1200, 19500),
                    "ParentProcessId": rng.randint(400, 4000),
                    "IntegrityLevel": "Medium",
                },
            }
        elif archetype == "ide_child":
            proc, parent, cmd, path = rng.choice(
                [
                    ("node.exe", "Code.exe", "node.exe /usr/lib/vscode/extensions/tsserver.js --useInferredProjectPerProjectRoot", "C:\\Program Files\\nodejs\\node.exe"),
                    ("git.exe", "Code.exe", "git.exe status --porcelain=v2 --branch", "C:\\Program Files\\Git\\cmd\\git.exe"),
                    ("python3", "bash", "python3 -m pytest tests/unit -q", "/usr/bin/python3"),
                    ("docker", "bash", "docker compose ps --format json", "/usr/bin/docker"),
                ]
            )
            ev = {
                "id": eid,
                "time": t_ms,
                "timestamp": ts,
                "class_uid": 1007,
                "category_uid": 1,
                "activity_id": 1,
                "status_id": 1,
                "severity_id": 1,
                "metadata.log_source": "crowdstrike_edr",
                "device.hostname": host["hostname"],
                "actor.user.name": user["sam"],
                "process.name": proc,
                "process.cmd_line": cmd,
                "process.parent_process.name": parent,
                "process.file.path": path,
                "message": f"ProcessRollup2 host={host['hostname']} user={user['sam']} proc={proc} parent={parent}",
                "unmapped": {"ProcessId": rng.randint(2000, 28000), "ParentProcessId": rng.randint(500, 5000)},
            }
        elif archetype == "ssh_admin":
            srv = rng.choice(_LINUX_SERVERS)
            target_srv = rng.choice(_LINUX_SERVERS)
            cmd = f"ssh -o BatchMode=yes {user['sam']}@{target_srv['hostname']} systemctl is-active nginx"
            ev = {
                "id": eid,
                "time": t_ms,
                "timestamp": ts,
                "class_uid": 1007,
                "category_uid": 1,
                "activity_id": 1,
                "status_id": 1,
                "severity_id": rng.choice([1, 2]),
                "metadata.log_source": "crowdstrike_edr",
                "device.hostname": srv["hostname"],
                "actor.user.name": user["sam"],
                "process.name": "ssh",
                "process.cmd_line": cmd,
                "process.parent_process.name": "bash",
                "process.file.path": "/usr/bin/ssh",
                "message": f"ProcessRollup2 host={srv['hostname']} user={user['sam']} proc=ssh target={target_srv['hostname']}",
                "unmapped": {"ProcessId": rng.randint(3000, 32000), "ParentProcessId": rng.randint(900, 4200)},
            }
        elif archetype == "backup_cli":
            bhost = rng.choice(["backup-srv-01", "db-analytics-01"])
            cmd = rng.choice(
                [
                    "restic backup /var/lib/postgresql/snapshots --repo s3:s3.us-east-1.amazonaws.com/acme-prod-backups --quiet",
                    "rsync -az /var/log/app/ svc-backup-agent@backup-srv-01:/srv/backups/logs/",
                    "pg_dump --format=custom --compress=6 analytics_dw -f /var/backups/analytics_dw.dump",
                ]
            )
            ev = {
                "id": eid,
                "time": t_ms,
                "timestamp": ts,
                "class_uid": 1007,
                "category_uid": 1,
                "activity_id": 1,
                "status_id": 1,
                "severity_id": rng.choice([1, 2]),
                "metadata.log_source": "crowdstrike_edr",
                "device.hostname": bhost,
                "actor.user.name": "svc-backup-agent",
                "process.name": cmd.split()[0],
                "process.cmd_line": cmd,
                "process.parent_process.name": "systemd",
                "process.file.path": f"/usr/bin/{cmd.split()[0]}",
                "message": f"ProcessRollup2 host={bhost} user=svc-backup-agent cmd={cmd}",
                "unmapped": {"ProcessId": rng.randint(5000, 35000), "ParentProcessId": 1},
            }
        elif archetype == "curl_pkg":
            srv = rng.choice(_LINUX_SERVERS)
            cmd = rng.choice(
                [
                    "curl -fsSL https://registry.npmjs.org/@acme/ui-kit -o /tmp/npm-meta.json",
                    "curl -sS http://127.0.0.1:9100/metrics",
                    "apt-get update -qq",
                ]
            )
            ev = {
                "id": eid,
                "time": t_ms,
                "timestamp": ts,
                "class_uid": 1007,
                "category_uid": 1,
                "activity_id": 1,
                "status_id": 1,
                "severity_id": rng.choice([1, 2]),
                "metadata.log_source": "crowdstrike_edr",
                "device.hostname": srv["hostname"],
                "actor.user.name": "svc-ci-deploy",
                "process.name": cmd.split()[0],
                "process.cmd_line": cmd,
                "process.parent_process.name": "Runner.Worker",
                "process.file.path": f"/usr/bin/{cmd.split()[0]}",
                "message": f"ProcessRollup2 host={srv['hostname']} user=svc-ci-deploy cmd={cmd}",
                "unmapped": {"ProcessId": rng.randint(4000, 31000), "ParentProcessId": rng.randint(1000, 3500)},
            }
        elif archetype == "file_artifact":
            wk = rng.choice(_WORKSTATIONS)
            fname = rng.choice(["build-cache-77.tmp", "telemetry_queue.db", "metrics_rollup.parquet", "session_lock.json"])
            fpath = f"C:\\Users\\{user['sam']}\\AppData\\Local\\Temp\\{fname}"
            ev = {
                "id": eid,
                "time": t_ms,
                "timestamp": ts,
                "class_uid": 1001,
                "category_uid": 1,
                "activity_id": 1,
                "status_id": 1,
                "severity_id": 1,
                "metadata.log_source": "crowdstrike_edr",
                "device.hostname": wk["hostname"],
                "actor.user.name": user["sam"],
                "file.path": fpath,
                "file.name": fname,
                "process.name": rng.choice(["Code.exe", "chrome.exe", "OneDrive.exe"]),
                "message": f"FileWritten host={wk['hostname']} user={user['sam']} path={fpath}",
                "unmapped": {"FileSizeBytes": rng.randint(2048, 420000)},
            }
        else:
            wk = rng.choice(_WORKSTATIONS)
            ev = {
                "id": eid,
                "time": t_ms,
                "timestamp": ts,
                "class_uid": 1007,
                "category_uid": 1,
                "activity_id": 1,
                "status_id": 1,
                "severity_id": 1,
                "metadata.log_source": "crowdstrike_edr",
                "device.hostname": wk["hostname"],
                "actor.user.name": user["sam"],
                "process.name": "chrome.exe",
                "process.cmd_line": "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe --type=utility --utility-sub-type=network.mojom.NetworkService",
                "process.parent_process.name": "chrome.exe",
                "process.file.path": "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
                "message": f"ProcessRollup2 host={wk['hostname']} user={user['sam']} proc=chrome.exe",
                "unmapped": {"ProcessId": rng.randint(6000, 38000), "ParentProcessId": rng.randint(2000, 5999)},
            }

    elif source == "windows_security":
        win_host = rng.choice(list(_WINDOWS_SERVERS) + list(_WORKSTATIONS[:8]))
        user = rng.choice(FLEET_USERS)
        roll = rng.random()
        if roll < 0.22:
            # Realistic password typo failure (EventID 4625)
            src_host = rng.choice(_WORKSTATIONS)
            src_ip = host_ip_overrides.get(src_host["hostname"], src_host["ip"])
            ev = {
                "id": eid,
                "time": t_ms,
                "timestamp": ts,
                "class_uid": 3002,
                "category_uid": 3,
                "activity_id": 1,
                "status_id": 2,
                "severity_id": rng.choice([2, 2, 3]),
                "metadata.log_source": "windows_security",
                "device.hostname": win_host["hostname"],
                "user.name": user["sam"],
                "src_endpoint.ip": src_ip,
                "message": f"EventID=4625 LogonType=3 AccountName={user['sam']} IpAddress={src_ip} Status=0xC000006D SubStatus=0xC000006A",
                "unmapped": {
                    "EventID": 4625,
                    "LogonType": 3,
                    "Status": "0xC000006D",
                    "SubStatus": "0xC000006A",
                    "TargetLogonId": "0x0",
                },
            }
        elif roll < 0.36:
            # EventID 4672 Special privileges assigned
            ev = {
                "id": eid,
                "time": t_ms,
                "timestamp": ts,
                "class_uid": 3003,
                "category_uid": 3,
                "activity_id": 1,
                "status_id": 1,
                "severity_id": rng.choice([1, 2]),
                "metadata.log_source": "windows_security",
                "device.hostname": win_host["hostname"],
                "user.name": rng.choice(["j.morales", "s.oconnor", "svc-patch-mgmt"]),
                "message": f"EventID=4672 Special privileges assigned host={win_host['hostname']}",
                "unmapped": {
                    "EventID": 4672,
                    "TargetLogonId": f"0x{rng.randint(0x100000, 0xFFFFFF):x}",
                    "PrivilegeList": "SeSecurityPrivilege SeBackupPrivilege SeRestorePrivilege",
                },
            }
        else:
            # EventID 4624 Successful logon
            src_host = rng.choice(_WORKSTATIONS)
            src_ip = host_ip_overrides.get(src_host["hostname"], src_host["ip"])
            ev = {
                "id": eid,
                "time": t_ms,
                "timestamp": ts,
                "class_uid": 3002,
                "category_uid": 3,
                "activity_id": 1,
                "status_id": 1,
                "severity_id": 1,
                "metadata.log_source": "windows_security",
                "device.hostname": win_host["hostname"],
                "user.name": user["sam"],
                "src_endpoint.ip": src_ip,
                "message": f"EventID=4624 LogonType=3 AccountName={user['sam']} IpAddress={src_ip} AuthPackage=Kerberos",
                "unmapped": {
                    "EventID": 4624,
                    "LogonType": 3,
                    "AuthPackage": "Kerberos",
                    "TargetLogonId": f"0x{rng.randint(0x100000, 0xFFFFFF):x}",
                },
            }

    elif source == "okta_system":
        user = rng.choice(FLEET_USERS)
        ext_ip = rng.choice(_BENIGN_EXTERNAL_IPS)
        fail = rng.random() < 0.16
        ev_type = rng.choice(
            ["user.session.start", "user.authentication.auth_via_mfa", "user.authentication.sso"]
        )
        ev = {
            "id": eid,
            "time": t_ms,
            "timestamp": ts,
            "class_uid": 3002,
            "category_uid": 3,
            "activity_id": 1,
            "status_id": 2 if fail else 1,
            "severity_id": 2 if fail else 1,
            "metadata.log_source": "okta_system",
            "user.name": user["email"],
            "src_endpoint.ip": ext_ip,
            "api.operation": ev_type,
            "message": f"{ev_type} actor={user['email']} ip={ext_ip} outcome={'FAILURE' if fail else 'SUCCESS'}",
            "unmapped": {
                "eventType": ev_type,
                "outcomeReason": "INVALID_CREDENTIALS" if fail else "VERIFIED",
                "userAgent": rng.choice(
                    [
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0",
                        "Mozilla/5.0 (Macintosh; Intel Mac OS X 15_2) Safari/605.1.15",
                        "OktaVerify/9.2.1 (iOS 18.2)",
                    ]
                ),
                "geoCity": rng.choice(["New York", "Austin", "Chicago", "Seattle", "Boston", "London"]),
            },
        }

    elif source == "aws_cloudtrail":
        op, svc, acct, actor, params = rng.choice(
            [
                ("GetSecretValue", "secretsmanager.amazonaws.com", "901234567891", "svc-ci-deploy", {"secretId": "staging/api/redis-token"}),
                ("AssumeRole", "sts.amazonaws.com", "901234567891", "svc-ci-deploy", {"roleArn": "arn:aws:iam::901234567891:role/StagingDeployRole"}),
                ("PutObject", "s3.amazonaws.com", "901234567890", "svc-backup-agent", {"bucketName": "acme-prod-backups", "key": "daily/pg-snapshot.tar.zst"}),
                ("GetObject", "s3.amazonaws.com", "901234567891", "svc-ci-deploy", {"bucketName": "acme-build-artifacts", "key": "releases/app-2.14.tgz"}),
                ("DescribeInstances", "ec2.amazonaws.com", "901234567890", "svc-metrics-collector", {"maxResults": 100}),
                ("ListBuckets", "s3.amazonaws.com", "901234567890", "svc-metrics-collector", {}),
                ("GetCallerIdentity", "sts.amazonaws.com", "901234567891", rng.choice(FLEET_USERS)["email"], {}),
            ]
        )
        src_ip = rng.choice(["10.40.1.24", "10.40.1.25", "10.30.2.40", "10.50.8.14", rng.choice(_BENIGN_EXTERNAL_IPS)])
        ev = {
            "id": eid,
            "time": t_ms,
            "timestamp": ts,
            "class_uid": 6003,
            "category_uid": 6,
            "activity_id": 2,
            "status_id": 1,
            "severity_id": 1,
            "metadata.log_source": "aws_cloudtrail",
            "actor.user.name": actor,
            "src_endpoint.ip": src_ip,
            "api.service.name": svc,
            "api.operation": op,
            "cloud.account.uid": acct,
            "cloud.region": rng.choice(["us-east-1", "us-west-2"]),
            "message": f"CloudTrail {svc}:{op} principal={actor} account={acct} src={src_ip}",
            "unmapped": {
                "requestParameters": params,
                "userAgent": rng.choice(["aws-cli/2.17.4", "Boto3/1.35.12 Python/3.12", "Terraform/1.9.8"]),
            },
        }

    elif source == "gcp_audit":
        op, svc, proj, actor, res = rng.choice(
            [
                ("AccessSecretVersion", "secretmanager.googleapis.com", "acme-staging-gcp", "svc-ci-deploy@acme-staging.iam.gserviceaccount.com", "projects/acme-staging-gcp/secrets/staging-db-ro/versions/latest"),
                ("storage.objects.get", "storage.googleapis.com", "acme-staging-gcp", "svc-ci-deploy@acme-staging.iam.gserviceaccount.com", "projects/_/buckets/acme-staging-builds/objects/manifest.json"),
                ("storage.objects.create", "storage.googleapis.com", "acme-prod-gcp", "svc-backup-agent@acme-corp.example", "projects/_/buckets/acme-prod-archive/objects/db-hourly.zst"),
                ("compute.instances.list", "compute.googleapis.com", "acme-prod-gcp", "svc-metrics-collector@acme-prod.iam.gserviceaccount.com", "projects/acme-prod-gcp/zones/us-east1-b/instances"),
                ("logging.sinks.list", "logging.googleapis.com", "acme-prod-gcp", "svc-metrics-collector@acme-prod.iam.gserviceaccount.com", "projects/acme-prod-gcp/sinks"),
            ]
        )
        src_ip = rng.choice(["10.40.1.24", "10.40.1.25", "10.30.2.40", "10.50.8.14"])
        ev = {
            "id": eid,
            "time": t_ms,
            "timestamp": ts,
            "class_uid": 6003,
            "category_uid": 6,
            "activity_id": 2,
            "status_id": 1,
            "severity_id": 1,
            "metadata.log_source": "gcp_audit",
            "actor.user.name": actor,
            "src_endpoint.ip": src_ip,
            "api.service.name": svc,
            "api.operation": op,
            "cloud.account.uid": proj,
            "cloud.region": rng.choice(["global", "us-east1"]),
            "message": f"GcpAudit {svc} {op} principal={actor} resource={res}",
            "unmapped": {
                "resourceName": res,
                "userAgent": "google-cloud-sdk/492.0.0",
            },
        }

    elif source == "zeek_dns":
        # SIEM Join Friction: NO device.hostname and NO actor.user.name!
        blocked_ips = reassigned_ips or set()
        candidates = [
            h
            for h in FLEET_HOSTS
            if (h["hostname"] in host_ip_overrides) or (h["ip"] not in blocked_ips)
        ]
        host = rng.choice(candidates or list(FLEET_HOSTS))
        src_ip = host_ip_overrides.get(host["hostname"], host["ip"])
        qname = rng.choice(_BENIGN_DOMAINS)
        nx = rng.random() < 0.08
        if nx:
            qname = f"svc-cache-{rng.randint(10, 99)}.staging.acme.internal"
        ev = {
            "id": eid,
            "time": t_ms,
            "timestamp": ts,
            "class_uid": 4003,
            "category_uid": 4,
            "activity_id": 1,
            "status_id": 2 if nx else 1,
            "severity_id": 2 if nx else 1,
            "metadata.log_source": "zeek_dns",
            "src_endpoint.ip": src_ip,
            "dst_endpoint.ip": "10.10.0.10",
            "dst_endpoint.port": 53,
            "query.hostname": qname,
            "message": f"dns query={qname} src={src_ip} qtype=A rcode={'NXDOMAIN' if nx else 'NOERROR'}",
            "unmapped": {
                "uid": f"C{eid[-12:]}",
                "src_port": rng.randint(40000, 65000),
                "qtype_name": "A" if not qname.startswith("_") else "SRV",
                "rcode_name": "NXDOMAIN" if nx else "NOERROR",
                "answers": "-" if nx else rng.choice(_BENIGN_EXTERNAL_IPS),
                "trans_id": rng.randint(1000, 65000),
            },
        }

    elif source == "palo_alto_ngfw":
        # SIEM Join Friction: NO device.hostname and NO actor.user.name!
        blocked_ips = reassigned_ips or set()
        candidates = [
            h
            for h in FLEET_HOSTS
            if (h["hostname"] in host_ip_overrides) or (h["ip"] not in blocked_ips)
        ]
        host = rng.choice(candidates or list(FLEET_HOSTS))
        src_ip = host_ip_overrides.get(host["hostname"], host["ip"])
        denied = rng.random() < 0.14
        if denied:
            # Internal vuln probe or blocked outbound port
            src_ip = rng.choice(["10.50.8.14", src_ip, rng.choice(_BENIGN_EXTERNAL_IPS)])
            dst_ip = rng.choice(["10.30.5.11", "10.30.5.12", "10.30.5.13", rng.choice(_BENIGN_EXTERNAL_IPS)])
            dst_port = rng.choice([22, 445, 3389, 8080, 8443])
            action = "deny"
            rule = "inter-zone-default-deny"
            sev = rng.choice([2, 3])
        else:
            dst_ip = rng.choice(list(_BENIGN_EXTERNAL_IPS) + ["10.30.5.12", "10.30.4.22", "10.30.2.18"])
            dst_port = rng.choice([443, 443, 443, 22, 445, 5432])
            action = "allow"
            rule = "corp-egress-https" if dst_port == 443 else "internal-service-allow"
            sev = 1
        ev = {
            "id": eid,
            "time": t_ms,
            "timestamp": ts,
            "class_uid": 4001,
            "category_uid": 4,
            "activity_id": 1 if action == "allow" else 5,
            "status_id": 1 if action == "allow" else 2,
            "severity_id": sev,
            "metadata.log_source": "palo_alto_ngfw",
            "src_endpoint.ip": src_ip,
            "dst_endpoint.ip": dst_ip,
            "dst_endpoint.port": dst_port,
            "message": f"TRAFFIC action={action} src={src_ip} dst={dst_ip}:{dst_port} rule={rule}",
            "unmapped": {
                "subtype": "end" if action == "allow" else "deny",
                "action": action,
                "rule": rule,
                "app": "ssl" if dst_port == 443 else ("ssh" if dst_port == 22 else "incomplete"),
                "src_zone": "trust" if src_ip.startswith("10.") else "untrust",
                "dst_zone": "trust" if dst_ip.startswith("10.") else "untrust",
                "bytes_sent": rng.randint(256, 65000),
                "bytes_recv": rng.randint(512, 180000),
            },
        }

    else:
        # cloudflare_waf
        src_ip = rng.choice(_BENIGN_EXTERNAL_IPS)
        method, uri, code, waf_act, sev = rng.choice(
            [
                ("GET", "/api/v2/catalog/items", 200, "allow", 1),
                ("POST", "/api/v2/orders/quote", 200, "allow", 1),
                ("GET", "/healthz", 200, "allow", 1),
                ("GET", "/robots.txt", 200, "allow", 1),
                ("GET", "/api/v1/metrics", 403, "block", 2),
                ("POST", "/auth/token", 401, "allow", 2),
                ("GET", "/.env", 403, "block", 3),
            ]
        )
        ev = {
            "id": eid,
            "time": t_ms,
            "timestamp": ts,
            "class_uid": 4002,
            "category_uid": 4,
            "activity_id": 1,
            "status_id": 1 if code < 400 else 2,
            "severity_id": sev,
            "metadata.log_source": "cloudflare_waf",
            "src_endpoint.ip": src_ip,
            "dst_endpoint.ip": "10.30.5.13",
            "dst_endpoint.port": 443,
            "http_request.http_method": method,
            "http_request.url.url_string": f"https://portal.acme-corp.example{uri}",
            "http_response.code": code,
            "message": f"WAF {method} https://portal.acme-corp.example{uri} status={code} action={waf_act} src={src_ip}",
            "unmapped": {
                "userAgent": rng.choice(
                    [
                        "Mozilla/5.0 (Macintosh; Intel Mac OS X 15_2) Chrome/131.0.0.0",
                        "AcmeMobileSDK/4.8.2 (Android 15)",
                        "python-requests/2.32.3",
                    ]
                ),
                "wafAction": waf_act,
                "rayId": eid[-16:],
                "clientASN": rng.choice([13335, 16509, 15169, 7922, 7018]),
            },
        }

    _apply_clock_skew(rng, ev, dt)
    ev["raw_vendor_log"] = format_raw_vendor_log(ev)
    return ev


def _build_fleet_enrichment(
    scenario: Scenario,
    rng: random.Random,
    win_start: datetime,
    win_end: datetime,
) -> EnrichmentTables:
    """Merge scenario-authored enrichment tables with realistic enterprise fleet context."""
    existing = scenario.enrichment

    # 1. DHCP leases (keep authored leases first, add fleet leases + DHCP IP reassignments)
    dhcp_leases = [dict(r) for r in existing.dhcp_leases]
    authored_ips = {str(r.get("ip") or "") for r in dhcp_leases}
    authored_hosts = {str(r.get("hostname") or "") for r in dhcp_leases}

    # Add two deterministic DHCP IP reassignment pairs on non-colliding workstation IPs
    reassignment_candidates = [
        ("10.20.41.15", "wkstn-exec-002", "wkstn-eng-018"),
        ("10.20.41.29", "wkstn-hr-004", "wkstn-ops-024"),
    ]
    mid_dt = win_start + (win_end - win_start) / 2
    for shared_ip, host_early, host_late in reassignment_candidates:
        if shared_ip not in authored_ips and host_early not in authored_hosts and host_late not in authored_hosts:
            dhcp_leases.append(
                {
                    "ip": shared_ip,
                    "hostname": host_early,
                    "mac": _HOST_BY_NAME[host_early]["mac"],
                    "lease_start": _fmt_iso_utc(win_start - timedelta(hours=4)),
                    "lease_end": _fmt_iso_utc(mid_dt - timedelta(minutes=2)),
                    "vlan": "corp-workstations",
                }
            )
            dhcp_leases.append(
                {
                    "ip": shared_ip,
                    "hostname": host_late,
                    "mac": _HOST_BY_NAME[host_late]["mac"],
                    "lease_start": _fmt_iso_utc(mid_dt + timedelta(minutes=1)),
                    "lease_end": _fmt_iso_utc(win_end + timedelta(hours=6)),
                    "vlan": "corp-workstations",
                }
            )
            authored_ips.add(shared_ip)
            authored_hosts.update({host_early, host_late})

    for h in FLEET_HOSTS:
        if h["ip"] not in authored_ips and h["hostname"] not in authored_hosts:
            dhcp_leases.append(
                {
                    "ip": h["ip"],
                    "hostname": h["hostname"],
                    "mac": h["mac"],
                    "lease_start": _fmt_iso_utc(win_start - timedelta(hours=12)),
                    "lease_end": _fmt_iso_utc(win_end + timedelta(hours=12)),
                    "vlan": h["segment"],
                }
            )

    # 2. Asset inventory (preserve authored entries, add rest of fleet)
    asset_inventory = [dict(r) for r in existing.asset_inventory]
    seen_assets = {str(r.get("hostname") or "").lower() for r in asset_inventory}
    for h in FLEET_HOSTS:
        if h["hostname"].lower() not in seen_assets:
            asset_inventory.append(
                {
                    "hostname": h["hostname"],
                    "ip": h["ip"],
                    "os": h["os"],
                    "owner_team": h["owner_team"],
                    "criticality": h["criticality"],
                    "environment": h["environment"],
                    "business_service": h["business_service"],
                    "edr_sensor_id": h["edr_sensor_id"],
                }
            )
            seen_assets.add(h["hostname"].lower())

    # 3. Change history (ensure every scenario has 4-6 realistic records so count never leaks!)
    change_history = [dict(r) for r in existing.change_history]
    seen_chg = {str(r.get("change_id") or "") for r in change_history}
    filler_changes = [
        {
            "change_id": f"CHG-{48100 + rng.randint(10, 89)}",
            "title": "Staging Redis memory limit tuning",
            "owner": "svc-ci-deploy",
            "approved_hosts": ["ci-runner-04"],
            "approved_accounts": ["svc-ci-deploy"],
            "window_start": _fmt_iso_utc(win_start - timedelta(days=2)),
            "window_end": _fmt_iso_utc(win_start - timedelta(days=2) + timedelta(hours=1)),
            "status": "completed",
            "expected_artifacts": ["redis.conf"],
        },
        {
            "change_id": f"CHG-{48200 + rng.randint(10, 89)}",
            "title": "Analytics replica vacuum and index rebuild",
            "owner": "svc-backup-agent",
            "approved_hosts": ["db-replica-02"],
            "approved_accounts": ["svc-backup-agent"],
            "window_start": _fmt_iso_utc(win_start + timedelta(days=1)),
            "window_end": _fmt_iso_utc(win_start + timedelta(days=1, hours=2)),
            "status": "scheduled",
            "expected_artifacts": ["pg_repack"],
        },
        {
            "change_id": f"CHG-{48300 + rng.randint(10, 89)}",
            "title": "Corporate WAF GeoIP database refresh",
            "owner": "netops",
            "approved_hosts": ["sase-egress-01"],
            "approved_accounts": ["svc-secops-deploy"],
            "window_start": _fmt_iso_utc(win_start - timedelta(hours=18)),
            "window_end": _fmt_iso_utc(win_start - timedelta(hours=17)),
            "status": "completed",
            "expected_artifacts": ["geoip-2027.01.mmdb"],
        },
        {
            "change_id": f"CHG-{48400 + rng.randint(10, 89)}",
            "title": "Internal Kubernetes CNI metric exporter rollout",
            "owner": "sre-platform",
            "approved_hosts": ["k8s-node-08"],
            "approved_accounts": ["svc-terraform-ops"],
            "window_start": _fmt_iso_utc(win_start + timedelta(hours=6)),
            "window_end": _fmt_iso_utc(win_start + timedelta(hours=7)),
            "status": "approved",
            "expected_artifacts": ["cilium-agent"],
        },
    ]
    for chg in filler_changes:
        if len(change_history) >= 5:
            break
        if chg["change_id"] not in seen_chg:
            change_history.append(chg)
            seen_chg.add(chg["change_id"])

    # 4. Identity aliases (preserve authored entries, add fleet users & service accounts)
    identity_aliases = [dict(r) for r in existing.identity_aliases]
    seen_alias = {str(r.get("sam_account") or "").lower() for r in identity_aliases}
    for u in list(FLEET_USERS) + list(FLEET_SERVICE_ACCOUNTS):
        if u["sam"].lower() not in seen_alias:
            identity_aliases.append(
                {
                    "sam_account": u["sam"],
                    "email": u["email"],
                    "okta_uid": u["okta_uid"],
                    "department": u["dept"],
                    "aws_iam_principal": f"arn:aws:iam::901234567890:user/{u['sam']}",
                }
            )
            seen_alias.add(u["sam"].lower())

    # 5. Sensor health (preserve authored entries including any outages, add healthy status for rest)
    sensor_health = [dict(r) for r in existing.sensor_health]
    seen_health = {str(r.get("log_source") or "").lower() for r in sensor_health}
    for src, seg in (
        ("crowdstrike_edr", "corp-workstations-us-east"),
        ("sysmon", "corp-workstations-us-east"),
        ("windows_security", "core-identity-us-east"),
        ("okta_system", "global-idp"),
        ("aws_cloudtrail", "us-east-1"),
        ("gcp_audit", "global"),
        ("zeek_dns", "edge-network"),
        ("palo_alto_ngfw", "edge-network"),
        ("cloudflare_waf", "global-edge"),
    ):
        if src not in seen_health:
            sensor_health.append(
                {
                    "log_source": src,
                    "segment": seg,
                    "status": "healthy",
                    "drop_rate_pct": 0.0,
                    "gap_start": None,
                    "gap_end": None,
                    "notes": "Collector heartbeat nominal",
                }
            )

    return EnrichmentTables(
        dhcp_leases=dhcp_leases,
        asset_inventory=asset_inventory,
        change_history=change_history,
        identity_aliases=identity_aliases,
        sensor_health=sensor_health,
    )


def _count_entity_events(
    events: list[dict[str, Any]],
    entity_value: str,
    enrichment: EnrichmentTables,
) -> int:
    """Programmatically count events in the materialized corpus associated with entity_value."""
    target = entity_value.strip().lower()
    aliases: set[str] = {target}
    if "@" in target:
        aliases.add(target.split("@", 1)[0])

    # Include known identity aliases and DHCP IPs mapped to a hostname
    for row in enrichment.identity_aliases:
        vals = {
            str(row.get(k) or "").strip().lower()
            for k in ("sam_account", "email", "okta_uid", "aws_iam_principal")
        } - {""}
        if aliases & vals:
            aliases.update(vals)
    for row in enrichment.dhcp_leases:
        hn = str(row.get("hostname") or "").strip().lower()
        ip = str(row.get("ip") or "").strip().lower()
        if hn and hn == target and ip:
            aliases.add(ip)

    count = 0
    for ev in events:
        fields = (
            ev.get("device.hostname"),
            ev.get("src_endpoint.hostname"),
            ev.get("actor.user.name"),
            ev.get("user.name"),
            ev.get("actor.user.email_addr"),
            ev.get("src_endpoint.ip"),
            ev.get("dst_endpoint.ip"),
            ev.get("cloud.account.uid"),
        )
        matched = False
        for val in fields:
            if val is None:
                continue
            sval = str(val).strip().lower()
            if sval in aliases or (sval and "@" in sval and sval.split("@", 1)[0] in aliases):
                matched = True
                break
        if matched:
            count += 1
    return max(count, 1)


def materialize_scenario(scenario: Scenario) -> Scenario:
    """Deterministically materialize enterprise background haystack, raw vendor logs, and ledger.

    Idempotent: calling `materialize_scenario` on a v1 scenario (`noise_seed is None`) or an
    already-materialized v2 scenario returns a safe deep copy without duplicating background rows.
    """
    copy = scenario.model_copy(deep=True)

    # Ensure every existing event has raw_vendor_log populated
    for ev in copy.events:
        if not ev.get("raw_vendor_log"):
            ev["raw_vendor_log"] = format_raw_vendor_log(ev)

    if copy.noise_seed is None or copy.noise_event_count <= 0:
        return copy

    # Idempotency guard: if already expanded to >= noise_event_count, return copy directly
    if len(copy.events) >= copy.noise_event_count:
        return copy

    rng = random.Random(copy.noise_seed)
    win_start = _parse_iso_utc(copy.baseline_handoff.window_start)
    win_end = _parse_iso_utc(copy.baseline_handoff.window_end)
    total_span_sec = max(60, int((win_end - win_start).total_seconds()))

    # Build enriched enterprise tables first so sensor outages & DHCP overrides are respected
    enrichment = _build_fleet_enrichment(copy, rng, win_start, win_end)
    copy.enrichment = enrichment

    # Identify active telemetry outage windows so we NEVER emit background logs into an outage gap
    outage_windows: list[dict[str, Any]] = []
    for sh in enrichment.sensor_health:
        if str(sh.get("status") or "").lower() == "outage" and sh.get("gap_start") and sh.get("gap_end"):
            outage_windows.append(
                {
                    "log_source": str(sh["log_source"]).lower(),
                    "start": _parse_iso_utc(str(sh["gap_start"])),
                    "end": _parse_iso_utc(str(sh["gap_end"])),
                }
            )

    # Map each host to its active lease intervals so background network logs respect DHCP leases
    parsed_leases: list[tuple[str, str, datetime, datetime]] = []
    ip_lease_counts: dict[str, int] = {}
    for lease in enrichment.dhcp_leases:
        hn = str(lease.get("hostname") or "")
        ip = str(lease.get("ip") or "")
        ls = lease.get("lease_start")
        le = lease.get("lease_end")
        if hn and ip and ls and le:
            parsed_leases.append((hn, ip, _parse_iso_utc(str(ls)), _parse_iso_utc(str(le))))
            ip_lease_counts[ip] = ip_lease_counts.get(ip, 0) + 1
    reassigned_ips = {ip for ip, cnt in ip_lease_counts.items() if cnt > 1}

    def _active_ip_map(ts_dt: datetime) -> dict[str, str]:
        active: dict[str, str] = {}
        for hn, ip, ls_dt, le_dt in parsed_leases:
            if ls_dt <= ts_dt <= le_dt:
                active[hn] = ip
        return active

    existing_ids = {str(ev.get("id") or "") for ev in copy.events}
    namespace = f"{copy.id}:bg:{copy.noise_seed}"
    bg_events: list[dict[str, Any]] = []

    for i in range(copy.noise_event_count):
        offset_sec = rng.randint(0, total_span_sec)
        ev_dt = win_start + timedelta(seconds=offset_sec)
        ev = _make_background_event(
            rng,
            namespace,
            i,
            ev_dt,
            blocked_sources=set(),
            outage_windows=outage_windows,
            host_ip_overrides=_active_ip_map(ev_dt),
            reassigned_ips=reassigned_ips,
        )
        # Guarantee zero ID collision with authored events
        salt_idx = i
        while ev["id"] in existing_ids:
            salt_idx += 100_000
            ev["id"] = make_opaque_event_id(namespace, salt_idx)
        existing_ids.add(ev["id"])
        bg_events.append(ev)

    # Combine and sort chronologically by (time, id) — removes positional bias
    combined = list(copy.events) + bg_events
    combined.sort(key=lambda e: (int(e.get("time") or 0), str(e.get("id") or "")))
    copy.events = combined

    # Programmatically reconcile baseline_handoff.observed_count & statistics with materialized rows
    bh = copy.baseline_handoff
    actual_count = _count_entity_events(combined, bh.entity_value, enrichment)
    target_z = max(3.8, min(6.8, float(bh.z_score)))
    bh.observed_count = actual_count
    # Calibrate baseline_mean and baseline_stddev so (observed - mean) / stddev == z_score exactly
    mean_val = round(max(0.2, actual_count * rng.uniform(0.10, 0.22)), 2)
    if mean_val >= actual_count:
        mean_val = round(actual_count * 0.2, 2)
    stddev_val = round(max(0.05, (actual_count - mean_val) / target_z), 2)
    recomputed_z = round((actual_count - mean_val) / stddev_val, 2)
    # Clamp tiny rounding drift into 3.8..6.8
    if recomputed_z < 3.8:
        stddev_val = round(max(0.05, (actual_count - mean_val) / 3.95), 2)
        recomputed_z = round((actual_count - mean_val) / stddev_val, 2)
    elif recomputed_z > 6.8:
        stddev_val = round(max(0.05, (actual_count - mean_val) / 6.65), 2)
        recomputed_z = round((actual_count - mean_val) / stddev_val, 2)
    bh.baseline_mean = mean_val
    bh.baseline_stddev = stddev_val
    bh.z_score = recomputed_z
    bh.summary = (
        f"Entity {bh.entity_value} ({bh.peer_group}) recorded {bh.observed_count} events in "
        f"{bh.window_start}..{bh.window_end} (mean={bh.baseline_mean}, stddev={bh.baseline_stddev}, "
        f"z={bh.z_score}, history_days={bh.history_days}, peer_prevalence={bh.prevalence_pct}%)."
    )

    return copy


def build_held_out_benign_corpus(seed: int = 20270210, count: int = 600) -> list[dict[str, Any]]:
    """Build deterministic unseen enterprise benign OCSF 1.10.0 events for Track 4 0-FP replay."""
    rng = random.Random(seed)
    base_start = datetime(2027, 2, 10, 0, 0, 0, tzinfo=UTC)
    span_sec = 6 * 3600
    events: list[dict[str, Any]] = []
    namespace = f"heldout_benign_corpus:{seed}"

    for idx in range(count):
        ev_dt = base_start + timedelta(seconds=rng.randint(0, span_sec))
        ev = _make_background_event(
            rng,
            namespace,
            idx,
            ev_dt,
            blocked_sources=set(),
            outage_windows=[],
            host_ip_overrides={},
        )
        events.append(ev)

    events.sort(key=lambda e: (int(e.get("time") or 0), str(e.get("id") or "")))
    return events


__all__ = [
    "FLEET_HOSTS",
    "FLEET_SERVICE_ACCOUNTS",
    "FLEET_USERS",
    "build_held_out_benign_corpus",
    "format_raw_vendor_log",
    "make_opaque_event_id",
    "materialize_scenario",
]
