"""Provider-agnostic context-window and retry-policy error classification."""

from email.utils import parsedate_to_datetime
import math
import re
import time
from typing import Any, Dict, List, Optional, Tuple


class ContextLengthError(RuntimeError):
    """A provider rejected a request because its input context is too long."""


def _unwrap_provider_error(error: Any) -> Any:
    provider_error = getattr(error, 'provider_error', None)
    return provider_error if provider_error is not None else error


def _iter_error_dicts(payload: Any) -> Tuple[Dict[str, Any], ...]:
    """Return error dicts from a dict or list-wrapped error payload."""
    items = payload if isinstance(payload, (list, tuple)) else (payload,)
    result: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        result.append(item)
        nested = item.get('error')
        if isinstance(nested, dict):
            result.append(nested)
    return tuple(result)


def _error_payload_dicts(error: Any) -> Tuple[Dict[str, Any], ...]:
    error = _unwrap_provider_error(error)
    dicts: List[Dict[str, Any]] = []
    body = getattr(error, 'body', None)
    if body is not None:
        dicts.extend(_iter_error_dicts(body))
    response = getattr(error, 'response', None)
    if response is not None:
        try:
            data = response.json()
        except Exception:
            data = None
        if data is not None:
            dicts.extend(_iter_error_dicts(data))
    return tuple(dicts)


def provider_status_code(error: Any) -> Optional[int]:
    """Return the HTTP status code associated with a provider error, if known."""
    error = _unwrap_provider_error(error)
    response = getattr(error, 'response', None)
    status_code = getattr(error, 'status_code', None)
    if status_code is None and response is not None:
        status_code = getattr(response, 'status_code', None)
    if status_code is not None:
        try:
            return int(status_code)
        except (TypeError, ValueError):
            return None
    return None


def provider_error_message(error: Any) -> str:
    error = _unwrap_provider_error(error)
    for item in _error_payload_dicts(error):
        nested = item.get('error')
        if isinstance(nested, dict) and nested.get('message'):
            return str(nested['message'])
        if item.get('message'):
            return str(item['message'])
    response = getattr(error, 'response', None)
    if response is not None:
        text = getattr(response, 'text', '')
        if text:
            return str(text)
    return str(error)


def provider_error_code(error: Any) -> str:
    error = _unwrap_provider_error(error)
    values = [getattr(error, 'code', '')]
    for item in _error_payload_dicts(error):
        values.extend((item.get('code', ''), item.get('type', ''), item.get('status', '')))
    return ' '.join(str(value).lower() for value in values if value)


_DURATION_UNITS = {'ms': 0.001, 's': 1.0, 'm': 60.0, 'h': 3600.0}
_DURATION_PART = (
    r'\d+(?:\.\d+)?\s*'
    r'(?:ms|seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)(?![a-z])'
)


def _parse_duration_seconds(raw_value: Any) -> Optional[float]:
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        seconds = float(raw_value)
        return seconds if math.isfinite(seconds) and seconds >= 0 else None
    if not isinstance(raw_value, str):
        return None
    text = raw_value.strip().lower()
    if re.fullmatch(r'\d+(?:\.\d+)?', text):
        value = float(text)
    elif re.fullmatch(rf'(?:{_DURATION_PART}\s*)+', text):
        # Providers also write compound values such as "6m0s".
        value = sum(
            float(number) * _DURATION_UNITS[unit if unit == 'ms' else unit[0]]
            for number, unit in re.findall(
                r'(\d+(?:\.\d+)?)\s*([a-z]+)', text
            )
        )
    else:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _header_value(headers: Any, name: str) -> Optional[str]:
    if headers is None:
        return None
    target = name.lower()
    if hasattr(headers, 'items'):
        for key, value in headers.items():
            if str(key).lower() == target:
                return str(value)
    elif hasattr(headers, 'get'):
        val = headers.get(name) or headers.get(target)
        if val is not None:
            return str(val)
    return None


def provider_retry_delay(error: Any) -> Optional[float]:
    """Extract the provider-requested retry delay in seconds, if specified.

    Checks HTTP ``retry-after`` / ``retry-after-ms`` headers, Google RPC
    ``RetryInfo.retryDelay`` entries in dict or list-wrapped error bodies, and
    ``retry in Xs`` / ``try again in 6m0s`` phrases in the error message.

    >>> provider_retry_delay(RuntimeError('Please retry in 43.164290187s.'))
    43.164290187
    >>> provider_retry_delay(RuntimeError('Please try again in 6m0s.'))
    360.0
    >>> provider_retry_delay(RuntimeError('transient network glitch')) is None
    True
    """
    error = _unwrap_provider_error(error)
    response = getattr(error, 'response', None)
    headers = getattr(response, 'headers', None) if response is not None else None
    if headers is not None:
        retry_after = _header_value(headers, 'retry-after')
        if retry_after is not None:
            parsed = _parse_duration_seconds(retry_after)
            if parsed is not None:
                return parsed
            try:
                target_dt = parsedate_to_datetime(retry_after)
                if target_dt is not None:
                    return max(0.0, target_dt.timestamp() - time.time())
            except (TypeError, ValueError, OverflowError):
                pass
        retry_after_ms = _header_value(headers, 'retry-after-ms')
        if retry_after_ms is not None:
            try:
                ms_val = float(str(retry_after_ms).strip())
                if math.isfinite(ms_val) and ms_val >= 0:
                    return ms_val / 1000.0
            except (TypeError, ValueError):
                pass

    for item in _error_payload_dicts(error):
        details = item.get('details')
        if not isinstance(details, list):
            continue
        for detail in details:
            if not isinstance(detail, dict):
                continue
            detail_type = str(detail.get('@type', ''))
            if 'retryinfo' in detail_type.lower() or 'retryDelay' in detail:
                parsed = _parse_duration_seconds(detail.get('retryDelay'))
                if parsed is not None:
                    return parsed

    for text in (provider_error_message(error), str(error)):
        match = re.search(
            rf'\b(?:retry|try\s+again)\s+in\s+((?:{_DURATION_PART}\s*)+)',
            text,
            re.IGNORECASE,
        )
        if match is not None:
            parsed = _parse_duration_seconds(match.group(1))
            if parsed is not None:
                return parsed
    return None


def is_quota_exhausted(error: Any) -> bool:
    """Return whether waiting minutes cannot help: a daily or billing quota is used up.

    >>> is_quota_exhausted(RuntimeError('Exceeded per-day quota for model'))
    True
    >>> is_quota_exhausted(RuntimeError('Rate limit: requests per minute'))
    False
    """
    error = _unwrap_provider_error(error)
    # Match the OpenAI code only: Gemini words per-minute limits the same way.
    if 'insufficient_quota' in provider_error_code(error).split():
        return True
    for item in _error_payload_dicts(error):
        details = item.get('details')
        if not isinstance(details, list):
            continue
        for detail in details:
            if not isinstance(detail, dict):
                continue
            quota_ids = [detail.get('quotaId')]
            violations = detail.get('violations')
            if isinstance(violations, list):
                for violation in violations:
                    if isinstance(violation, dict):
                        quota_ids.append(violation.get('quotaId'))
            for quota_id in quota_ids:
                if quota_id and 'perday' in str(quota_id).lower():
                    return True

    for text in (provider_error_message(error), str(error)):
        lowered = text.lower()
        patterns = (
            r'\bper[-\s]?day\b.{0,40}\b(?:quota|limit|requests?)\b',
            r'\b(?:quota|limit|requests?)\b.{0,40}\bper[-\s]?day\b',
            r'\bdaily\s+(?:quota|limit|requests?\s+limit)\b',
            r'\brequests?\s+per\s+day\b',
            r'\bgeneraterequestsperday\b',
        )
        if any(re.search(pattern, lowered) for pattern in patterns):
            return True
    return False


def is_context_length_error(error: Any) -> bool:
    """Recognize only provider errors that clearly describe oversized input.

    >>> is_context_length_error(RuntimeError('maximum context length exceeded'))
    True
    >>> is_context_length_error(RuntimeError('max_tokens is invalid'))
    False
    """

    status_code = provider_status_code(error)
    if status_code is not None and status_code not in (400, 413, 422):
        return False

    normalized_code = re.sub(
        r'[^a-z0-9]+',
        '_',
        provider_error_code(error),
    ).strip('_')
    recognized_codes = (
        'context_length_exceeded',
        'context_window_exceeded',
        'input_too_long',
        'prompt_too_long',
        'too_many_input_tokens',
    )
    if any(code in normalized_code for code in recognized_codes):
        return True

    message = provider_error_message(error).lower()
    patterns = (
        r'\b(?:maximum|max)\s+context\s+(?:length|window)\b',
        r'\bcontext\s+(?:length|window)\b.{0,80}\b(?:exceed|overflow|too\s+long)',
        r'\b(?:exceed|overflow|too\s+long).{0,80}\bcontext\s+(?:length|window)\b',
        r'\b(?:maximum|max)\s+input\s+tokens?\b',
        r'\binput\s+tokens?\b.{0,80}\b(?:exceed|too\s+many)\b',
        r'\bprompt\s+(?:is\s+)?too\s+long\b',
    )
    return any(re.search(pattern, message) for pattern in patterns)
