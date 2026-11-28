# nids-triage

Alert-budgeted incident triage for flow-based network intrusion detection.

Instead of labelling every flow, the system turns flows into a short, ranked list of
incidents (one host, one time window) under a fixed alerts-per-hour budget, explains each
one, maps it to MITRE ATT&CK and security controls, and reports honestly how it behaves on
attack families it has never seen.

Status: under construction. See `TODO.md` for the plan.
