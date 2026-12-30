# Controllable AI Suite

Standalone Python implementations addressing four control problems for generative AI: interpretability, reality grounding, strict boundary control, and continual learning with forgetting. Pure Python, no external dependencies.

## Contents

- `llm_control_plane.py` -- control plane for production LLMs and autonomous agents
  - Indirect prompt-injection defense by taint tracking
  - Policy-as-code: schema validation, allowed domains, rate limits, secret/PII masking
  - Groundedness gate, human-in-the-loop approval tokens by risk level
  - GDPR chained forgetting, SHA-256 tamper-evident audit log
  - Measured: 10,000 policy + taint + groundedness + audit checks in 0.264 s (37,820 req/sec)
- `controllable_ai_prod.py` -- practical neuro-symbolic and physics-grounding engine (v3)
  - O(1) indexing, undo-log differential rollback, differential invariant checks
  - JSON persistence, SHA-256 audit log, interactive CLI (`--cli`), benchmark (`--bench`)
- `llm_control_plane_server.py` -- HTTP API gateway version: external `policy.json` with hot reload, HMAC-signed approval tokens, persistent audit log with chain verification, admin-key authentication, `--self-test` end-to-end mode
- `llm_control_plane_v2.py` -- enhanced control plane: cumulative risk budget against split attacks, counterfactual repair hints, what-if shadow policy replay
- `llm_gateway_client.py` -- minimal client to insert around existing LLM calls (external data, tool execution, final response)
- `policy.json` -- example external policy
- `controllable_ai.py` -- continuous-value physics engine and proof-tree prototype (v2)

## Quick start

```bash
python3 llm_control_plane.py
python3 llm_control_plane_server.py --self-test
python3 controllable_ai_prod.py --bench
python3 controllable_ai.py
```

## License

Apache-2.0. See LICENSE, NOTICE, and DISCLAIMER.

## Maintenance Status & Disclaimer

This repository is published as-is for archival and reference purposes only. It is not actively maintained and no future updates are planned. Issues and pull requests are not accepted. The code and documentation include AI-generated content, and real-world behaviour and safety constraints are unverified. No warranty of any kind; use, modification, and redistribution are at your own risk. You may fork the repository and continue development independently. Licensed under the Apache License 2.0.
