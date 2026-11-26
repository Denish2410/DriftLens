# Security

| Threat | Mitigation | Where |
|---|---|---|
| Broken authentication | bcrypt (12 rounds) password hashes; short-lived HS256 access tokens (30 min) and refresh tokens (7 days) carrying a per-user `token_version`; logout and password change increment it, revoking every outstanding token; access tokens are rejected as refresh tokens and vice versa. Login uses a dummy hash for unknown users to reduce timing differences. | `core/security.py`, `api/v1/auth.py` |
| Cross-user data access | Every project route resolves the project through `owned_project`; nested entities are looked up through their project (`repositories/scoped.py`), so foreign ids return 404 without revealing existence. Covered by `test_cross_user_access_is_denied_everywhere`. | |
| SQL injection | SQLAlchemy parameterised queries only; sort fields are whitelisted and validated by regex. | `repositories/scoped.py` |
| XSS | React escapes all output; HTML report export escapes every value and is served with `Content-Security-Policy: default-src 'none'`. nginx adds `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`. | `services/reports.py`, `frontend/nginx.conf` |
| CSRF | The API uses bearer tokens in the `Authorization` header (no cookies), so browsers do not attach credentials cross-site. CORS is restricted to configured origins. | `main.py` |
| Unsafe uploads / resource exhaustion | Streaming size limit (default 50 MB), row and column caps, CSV/JSON only, pandas parsing without code execution, unique non-empty headers. | `services/storage.py` |
| Path traversal | Files are stored under server-generated UUID names; user filenames are never used as paths; every resolved path must stay inside the storage root. | `services/storage.py` |
| Unsafe model deserialisation | No endpoint accepts model files. Only DriftLens-trained artifacts are loaded, after verifying their SHA-256 and that the path is inside the storage root. External models are monitored metadata-only. | `ml_engine/models/adapters.py`, `services/registry.py` |
| CSV formula injection | Text cells starting with `= + - @ \t \r` are prefixed with `'` (numbers untouched). | `ml_engine/reporting/csv_safety.py` |
| Unrestricted background jobs | Per-user concurrent experiment limit (default 3, HTTP 429), RQ job timeout, capped trials/severities/rows, worker CPU/memory limits in compose. | `workers/runner.py` |
| Ingestion abuse | Project-scoped API keys stored only as SHA-256 digests, revocable; token-bucket rate limit per project; batch size caps; idempotent prediction ids. | `services/ingestion.py` |
| Sensitive data leakage | Error responses never include stack traces or paths; logs never serialise frame locals (a real issue found and fixed during development); feature redaction / hashing for ingested events; SDK can drop features before they leave the client. | `core/errors.py`, `core/logging.py` |
| Secret exposure | Secrets only via environment / Codespaces secrets; the app refuses the placeholder secret key; `.env` is git-ignored. | `core/config.py` |
| Dependency vulnerabilities | `pip-audit` and `npm audit` run in CI. | `.github/workflows/ci.yml` |

## Known limitations

* The refresh token is kept in `sessionStorage`; a successful XSS could read it. An
  httpOnly cookie flow with CSRF protection would be stronger.
* The ingestion rate limiter is in-process; behind several API replicas it should move to Redis.
* There is no account lockout or email verification.

## Reporting

Please report vulnerabilities privately to the repository owner rather than opening a public issue.
