# Security Policy

## Reporting a Vulnerability
Please report security issues privately by opening a security advisory or contacting the repository maintainers directly. Do not disclose vulnerabilities publicly until a fix is released.

## Security Architecture & Controls

1. **Secrets Management**
   - `GEMINI_API_KEY` and all service credentials are read exclusively from environment variables or Google Cloud Secret Manager.
   - No API keys, OAuth tokens, or credentials are stored in source files, client-side JavaScript, or container images.
   - `.env` is gitignored; `.env.example` contains only empty placeholders.

2. **Prompt Injection & Input Sanitization**
   - All free-text inputs (telemetry captions, operator notes, external metadata) pass through `agents/security.py:sanitize_prompt_text()` before entering any Gemini prompt.
   - Control characters, instruction-override patterns, and excessive lengths are stripped or escaped.
   - Gemini outputs are validated against strict Pydantic schemas (`schemas.py`); coordinates, counts, distances, and priority scores are computed exclusively by deterministic Python code.

3. **Web Service Hardening (`viz/app.py`)**
   - File upload size limits (`AEGIS_MAX_UPLOAD_MB`, default 50 MB) and strict MIME/extension allowlists.
   - Per-IP sliding-window rate limiting on API endpoints.
   - Security headers on all HTTP responses: `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`.

4. **Privacy & Ethical Safeguards**
   - People are detected and tracked strictly as anonymous point coordinates (`class: "person"`, numeric `track_id`).
   - No facial recognition, biometric identification, or PII collection is performed.
