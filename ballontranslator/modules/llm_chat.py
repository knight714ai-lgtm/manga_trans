"""Shared request dispatch for Chat Completions and API/subscription Responses."""

from __future__ import annotations

import os
import re
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Optional, Tuple, TYPE_CHECKING

from .context.errors import (
    is_quota_exhausted,
    provider_error_message,
    provider_retry_delay,
    provider_status_code,
)
from .context.token_usage import format_completion_token_usage
from .http_proxy import create_http_client
from .exceptions import (
    LLMApiKeyRequiredError,
    LLMAuthenticationError,
    LLMContentBlockedError,
    LLMOutputLimitError,
    LLMQuotaExhaustedError,
    LLMRequestRejectedError,
    LLMRequestStopped,
    LLMUserActionRequiredError,
)
from ballontranslator.utils.llm_profiles import (
    LLMProfile,
    PROVIDER_DEFAULTS,
    THINKING_AUTO,
    THINKING_DISABLED,
    normalize_thinking_level,
    resolve_api_key,
)

if TYPE_CHECKING:
    from .codex import CodexChatSession, CodexTurnState
    from .openai_responses import OpenAIResponsesSession

OPENAI_MAX_TOKENS_MODELS = frozenset({
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4o",
    "gpt-4o-mini",
})
_CHAT_COMPLETIONS_SUFFIX = '/chat/completions'


def _normalized_base_url(url: str) -> str:
    return str(url or '').strip().rstrip('/')


def _openai_sdk_base_url(url: str) -> str:
    """Return the API base expected by the OpenAI SDK chat resource.

    Provider documentation often presents the complete HTTP endpoint, while
    ``client.chat.completions.create`` adds that endpoint path itself.

    >>> _openai_sdk_base_url('https://example.test/v1/chat/completions/')
    'https://example.test/v1'
    >>> _openai_sdk_base_url('https://example.test/v1')
    'https://example.test/v1'
    """
    base_url = str(url or '').strip()
    endpoint_url = base_url.rstrip('/')
    if endpoint_url.endswith(_CHAT_COMPLETIONS_SUFFIX):
        parent_url = endpoint_url[:-len(_CHAT_COMPLETIONS_SUFFIX)]
        if parent_url:
            return parent_url
    return base_url


def _uses_provider_base_url(base_url: str, provider: str) -> bool:
    provider_url = _normalized_base_url(
        PROVIDER_DEFAULTS[provider]['base_url']
    ).lower()
    base_url = _normalized_base_url(base_url).lower()
    return base_url == provider_url or base_url.startswith(
        f'{provider_url}/'
    )


def gpt_model_version(model: str) -> Optional[Tuple[int, int]]:
    """Recognize GPT IDs, including gateway namespaces and model suffixes.

    >>> gpt_model_version('openai/gpt-5.6-luna')
    (5, 6)
    >>> gpt_model_version('gpt-4o-mini')
    (4, 0)
    >>> gpt_model_version('custom-gpt-6') is None
    True
    """
    name = str(model or '').strip().rsplit('/', 1)[-1].lower()
    match = re.match(r'^gpt-(\d+)(?:\.(\d+)|o)?(?:[-:]|$)', name)
    return (int(match[1]), int(match[2] or 0)) if match else None


def openai_chat_completion_args(
    profile: LLMProfile,
    model: str,
) -> Dict[str, Any]:
    """Map provider-neutral profile values to OpenAI chat API arguments.

    Native OpenAI models default to ``max_completion_tokens`` so future model
    names do not need version-pattern guesses. Only explicitly listed older
    models and compatibility endpoints retain ``max_tokens``. GPT-5.5+ models
    omit temperature and top_p regardless of the endpoint, including gateways.

    >>> profile = LLMProfile.from_provider('OpenAI')
    >>> openai_chat_completion_args(profile, 'gpt-5.5')
    {'max_completion_tokens': 8192}
    >>> openai_chat_completion_args(profile, 'gpt-4o')['temperature']
    0.1
    """
    if profile.backend == 'codex':
        return {}
    base_url = _normalized_base_url(_openai_sdk_base_url(profile.base_url))
    openai_base_url = _normalized_base_url(
        PROVIDER_DEFAULTS['OpenAI']['base_url']
    )
    model_name = str(model or '').strip().rsplit('/', 1)[-1].lower()
    is_native_openai = not base_url or base_url == openai_base_url
    args: Dict[str, Any] = {}
    gpt_version = gpt_model_version(model)
    if gpt_version is None or gpt_version < (5, 5):
        args['top_p'] = float(profile.top_p)
        args['temperature'] = float(profile.temperature)
    token_limit_key = (
        'max_completion_tokens'
        if is_native_openai and model_name not in OPENAI_MAX_TOKENS_MODELS
        else 'max_tokens'
    )
    args[token_limit_key] = int(profile.max_tokens)

    thinking_level = normalize_thinking_level(profile.thinking_level)
    if thinking_level == THINKING_AUTO:
        return args
    if thinking_level != THINKING_DISABLED:
        args['reasoning_effort'] = thinking_level
        return args
    if _uses_provider_base_url(base_url, 'DeepSeek'):
        args['extra_body'] = {'thinking': {'type': 'disabled'}}
    elif _uses_provider_base_url(base_url, 'OpenRouter'):
        args['extra_body'] = {'reasoning': {'effort': 'none'}}
    else:
        args['reasoning_effort'] = 'none'
    return args


def openai_json_response_format(
    profile: LLMProfile,
    name: str,
    schema: Dict[str, Any],
) -> Dict[str, Any]:
    """Build the profile-compatible JSON response format.

    >>> profile = LLMProfile.from_provider('LM Studio')
    >>> openai_json_response_format(profile, 'demo', {'type': 'object'})['type']
    'json_schema'
    >>> profile.json_schema_response_format = False
    >>> openai_json_response_format(profile, 'demo', {})
    {'type': 'json_object'}
    """
    if not profile.json_schema_response_format:
        return {'type': 'json_object'}
    return {
        'type': 'json_schema',
        'json_schema': {
            'name': name,
            'strict': True,
            'schema': schema,
        },
    }


@dataclass(frozen=True)
class LLMChatResult:
    content: str
    usage: Any = None
    finish_reason: str = ''
    prompt_cache_diagnostics: object = None
    codex_response_items: Tuple[Dict[str, object], ...] = ()
    codex_cache_key: str = ''
    codex_account_generation: Optional[int] = None


class LLMChatRequestError(RuntimeError):
    """A normalized provider status error from Chat Completions."""

    def __init__(self, provider_error: Exception) -> None:
        self.provider_error = provider_error
        super().__init__(provider_error_message(provider_error))


class _ChatThrottleBucket:
    """Thread-safe monotonic sliding-window throttle shared per endpoint identity."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.request_timestamps: Deque[float] = deque()
        self.last_request_time: float = 0.0


_CHAT_THROTTLE_LOCK = threading.Lock()
_CHAT_THROTTLES: Dict[Tuple[str, ...], _ChatThrottleBucket] = {}


def _shared_chat_throttle_bucket(key: Tuple[str, ...]) -> _ChatThrottleBucket:
    with _CHAT_THROTTLE_LOCK:
        bucket = _CHAT_THROTTLES.get(key)
        if bucket is None:
            bucket = _ChatThrottleBucket()
            _CHAT_THROTTLES[key] = bucket
        return bucket


class LLMChatRequester:
    """Issue one profile-backed API or Codex chat request.

    Prompt construction and retries stay with the owning Translator or OCR
    module; this boundary owns only transport and provider normalization.

    >>> LLMChatRequester().client is None
    True
    """

    dummy_api_key = 'dummy-key'

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.client: Any = None
        self.client_cache_key: Optional[
            Tuple[str, Optional[str], str]
        ] = None
        self.last_request_time = 0.0
        self._request_timestamps: Deque[float] = deque()
        self._default_throttle = _ChatThrottleBucket()
        self._throttle_context = threading.local()
        self.stop_event: Optional[threading.Event] = None
        self._codex_sessions: Dict[Tuple[str, str, int], CodexChatSession] = {}
        self._openai_session: Optional[OpenAIResponsesSession] = None
        self._openai_session_identity: Optional[Tuple] = None

    def set_stop_event(
        self,
        stop_event: Optional[threading.Event],
    ) -> None:
        if stop_event is not self.stop_event:
            for session in self._codex_sessions.values():
                session.close()
            self._codex_sessions.clear()
            if self._openai_session is not None:
                self._openai_session.close()
                self._openai_session = None
        self.stop_event = stop_event

    def _wait(self, seconds: float) -> None:
        if seconds <= 0:
            return
        if self.stop_event is not None:
            if self.stop_event.wait(seconds):
                raise LLMRequestStopped()
            return
        time.sleep(seconds)

    @staticmethod
    def _openai_module() -> Any:
        import openai  # type: ignore

        return openai

    def _http_client(self, proxy: str) -> Any:
        return create_http_client(proxy)

    @staticmethod
    def _api_key_for_profile(profile: LLMProfile) -> str:
        api_key = resolve_api_key(profile).strip()
        if profile.require_api_key and not api_key:
            raise LLMApiKeyRequiredError(profile.id, profile.name)
        return api_key

    def _client_api_key_for_profile(self, profile: LLMProfile) -> str:
        api_key = self._api_key_for_profile(profile)
        if not api_key:
            self.logger.debug(
                f'LLM profile "{profile.name or profile.id}" does not require '
                'an API key; using a dummy API key for OpenAI-compatible '
                'client initialization.'
            )
            return self.dummy_api_key
        return api_key

    def _initialize_client(self, profile: LLMProfile) -> Any:
        api_key = self._client_api_key_for_profile(profile)
        configured_base_url = str(profile.base_url or '').strip()
        base_url = _openai_sdk_base_url(configured_base_url) or None
        proxy = str(self.get_param_value('proxy') or '')
        cache_key = (api_key, base_url, proxy)
        if self.client is not None and self.client_cache_key == cache_key:
            return self.client

        if configured_base_url and base_url != configured_base_url:
            self.logger.warning(
                f'LLM profile "{profile.name or profile.id}" Base URL ends '
                f'with {_CHAT_COMPLETIONS_SUFFIX}; using its parent URL as '
                'the OpenAI-compatible API base.'
            )

        openai = self._openai_module()
        previous_client = self.client
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=self._http_client(proxy),
            max_retries=0,
        )
        self.client_cache_key = cache_key
        if previous_client is not None:
            previous_client.close()
        return self.client

    def _throttle_bucket(self) -> _ChatThrottleBucket:
        key = getattr(self._throttle_context, 'key', None)
        if key is None:
            return self._default_throttle
        return _shared_chat_throttle_bucket(key)

    @staticmethod
    def _throttle_key_for_profile(profile: LLMProfile) -> Tuple[str, ...]:
        base_url = _normalized_base_url(_openai_sdk_base_url(profile.base_url)).lower()
        api_key = resolve_api_key(profile).strip()
        credential_key = api_key if api_key else f'profile:{profile.id}'
        return (str(profile.backend or ''), base_url, credential_key)

    def _respect_delay(self) -> None:
        rpm = max(0, int(self.get_param_value('max requests per minute') or 0))
        delay = max(0.0, float(self.get_param_value('delay') or 0.0))
        bucket = self._throttle_bucket()
        while True:
            wait_time = 0.0
            with bucket.lock:
                now = time.monotonic()
                while bucket.request_timestamps and now - bucket.request_timestamps[0] >= 60.0:
                    bucket.request_timestamps.popleft()
                if rpm > 0 and len(bucket.request_timestamps) >= rpm:
                    wait_time = max(wait_time, 60.0 - (now - bucket.request_timestamps[0]))
                if delay > 0.0 and bucket.last_request_time > 0.0:
                    since_last = now - bucket.last_request_time
                    if since_last < delay:
                        wait_time = max(wait_time, delay - since_last)
                if wait_time <= 0.0:
                    bucket.last_request_time = now
                    bucket.request_timestamps.append(now)
                    self.last_request_time = now
                    self._request_timestamps = bucket.request_timestamps
                    return
            self._wait(wait_time)

    def _handle_retry_error(
        self,
        error: Exception,
        retry_attempt: int,
        max_attempts: int,
        *,
        profile: Optional[LLMProfile] = None,
        model: str = '',
        failure_label: str = 'LLM request',
    ) -> Optional[float]:
        """Classify terminal provider errors and wait via ``self._wait`` before retrying."""
        if isinstance(error, LLMContentBlockedError):
            raise error
        provider_error = (
            error.provider_error
            if isinstance(error, LLMChatRequestError)
            else error
        )
        status_code = provider_status_code(provider_error)
        profile_id = profile.id if profile is not None else ''
        profile_name = (profile.name or profile.id) if profile is not None else ''
        selected_model = model or (profile.model if profile is not None else '')

        if status_code in (403, 404):
            raise LLMRequestRejectedError(
                profile_id,
                profile_name,
                model=selected_model,
                status_code=status_code,
                reason=provider_error_message(provider_error),
            ) from error

        if status_code == 429:
            if is_quota_exhausted(provider_error):
                raise LLMQuotaExhaustedError(
                    profile_id,
                    profile_name,
                    model=selected_model,
                    reason=provider_error_message(provider_error),
                ) from error
            requested_delay = provider_retry_delay(provider_error)
            if requested_delay is not None and requested_delay > 300.0:
                raise LLMQuotaExhaustedError(
                    profile_id,
                    profile_name,
                    model=selected_model,
                    reason=f'provider requested {requested_delay:.1f}s wait',
                ) from error
            if retry_attempt >= max_attempts:
                return None
            retry_timeout = float(self.get_param_value('retry timeout') or 0)
            if requested_delay is not None:
                wait_seconds = max(retry_timeout, requested_delay + 1.0)
                self.logger.warning(
                    f'{failure_label}: Provider rate limit (429); '
                    f'waiting {wait_seconds:.1f} s as requested '
                    f'(attempt {retry_attempt}/{max_attempts}).'
                )
            else:
                base_wait = max(retry_timeout, 1.0)
                wait_seconds = min(
                    max(60.0, retry_timeout),
                    base_wait * (2 ** max(0, retry_attempt - 1)),
                )
                self.logger.warning(
                    f'{failure_label}: Provider rate limit (429); '
                    f'backing off {wait_seconds:.1f} s '
                    f'(attempt {retry_attempt}/{max_attempts}).'
                )
            self._wait(wait_seconds)
            return wait_seconds

        if retry_attempt >= max_attempts:
            return None
        retry_timeout = float(self.get_param_value('retry timeout') or 0)
        self.logger.warning(
            f'{failure_label} failed due to {error}. Attempt: {retry_attempt}'
        )
        self._wait(retry_timeout)
        return retry_timeout

    def _codex_websocket_enabled(self) -> bool:
        return os.environ.get('BALLOONTRANS_CODEX_WEBSOCKET') != '0'

    def _check_request_current(self, stop_event: Optional[threading.Event]) -> None:
        if stop_event is not self.stop_event or (stop_event is not None and stop_event.is_set()):
            raise LLMRequestStopped()

    def request_chat_completion(
        self,
        profile: LLMProfile,
        api_args: Dict[str, Any],
        *,
        codex_turn: Optional[CodexTurnState] = None,
    ) -> LLMChatResult:
        """Perform one request; feature owners decide whether to retry it."""
        # Throttling and client/session setup can overlap a run change. Never
        # adopt the replacement run's token for this request's existing inputs.
        stop_event = self.stop_event
        self._check_request_current(stop_event)
        if profile.backend == 'codex':
            if self._openai_session is not None:
                self._openai_session.close()
                self._openai_session = None
            from .codex import CodexChatSession, account, request_chat_completion
            self._throttle_context.key = self._throttle_key_for_profile(profile)
            try:
                self._respect_delay()
            finally:
                self._throttle_context.key = None
            self._check_request_current(stop_event)
            identity = (profile.id, str(api_args['model']), account.generation)
            proxy = str(self.get_param_value('proxy') or '')
            websocket = self._codex_websocket_enabled()
            session = self._codex_sessions.get(identity)
            if (session is None or session.closed or session.proxy != proxy
                    or session.websocket != websocket):
                for old_identity in tuple(self._codex_sessions):
                    if old_identity[2] != identity[2]:
                        self._codex_sessions.pop(old_identity).close()
                cache_key = session.cache_key if session is not None else str(uuid.uuid4())
                if session is not None:
                    session.close()
                session = self._codex_sessions[identity] = CodexChatSession(
                    cache_key, proxy, account_generation=identity[2], websocket=websocket)
            self._check_request_current(stop_event)
            result = request_chat_completion(
                profile, api_args, stop_event,
                session.cache_key, proxy, session=session, turn=codex_turn,
            )
            self._check_request_current(stop_event)
            return result
        if profile.backend != 'openai':
            raise LLMUserActionRequiredError('This LLM profile backend is unavailable.')
        openai = self._openai_module()
        client = self._initialize_client(profile)
        self._throttle_context.key = self._throttle_key_for_profile(profile)
        try:
            self._respect_delay()
        finally:
            self._throttle_context.key = None
        self._check_request_current(stop_event)
        # Only the direct OpenAI endpoint has a known Responses WS contract.
        # Check the SDK's resolved URL, including OPENAI_BASE_URL overrides.
        from .openai_responses import OpenAIResponsesSession
        base_url = str(getattr(client, 'base_url', '')).rstrip('/')
        model = str(api_args.get('model', ''))
        native = base_url == 'https://api.openai.com/v1'
        version = gpt_model_version(model)
        responses_model = ((version or (0, 0)) >= (4, 1) or model.startswith('gpt-4o')
                           or re.match(r'^o[1-9](?:-|$)', model) is not None)
        responses_model = responses_model and model not in ('o1-preview', 'o1-mini')
        use_responses = native and responses_model
        identity = (profile.id, model, self.client_cache_key)
        session = self._openai_session
        cache_key = (session.cache_key if session is not None and identity == self._openai_session_identity
                     else None)
        if session is not None and (not use_responses or session.closed or identity != self._openai_session_identity):
            session.close()
            self._openai_session = session = None
        if use_responses:
            if session is None:
                headers = {key: value for key, value in client.default_headers.items()
                           if isinstance(value, str) and key.lower() not in ('accept', 'content-type')}
                # Newer SDKs add auth during HTTP request preparation, outside
                # default_headers. Our WebSocket bypasses that preparation.
                headers['Authorization'] = f'Bearer {client.api_key}'
                self._openai_session = session = OpenAIResponsesSession(
                    base_url + '/responses', cache_key or str(uuid.uuid4()),
                    str(self.get_param_value('proxy') or ''), headers)
                self._openai_session_identity = identity
            self._check_request_current(stop_event)
            result = session.request_chat(api_args, profile, stop_event)
            if result is not None:
                self._check_request_current(stop_event)
                return result
        self._check_request_current(stop_event)
        try:
            completion = client.chat.completions.create(**api_args)
        except Exception as error:
            self._check_request_current(stop_event)
            if isinstance(error, getattr(openai, 'AuthenticationError')):
                raise LLMAuthenticationError(profile.id, profile.name) from error
            if isinstance(error, getattr(openai, 'APIStatusError')):
                raise LLMChatRequestError(error) from error
            raise

        self._check_request_current(stop_event)
        choice = next(iter(getattr(completion, 'choices', ())), None)
        message = getattr(choice, 'message', None)
        content = getattr(message, 'content', None)
        if content is None:
            content = getattr(choice, 'text', '')
        result = LLMChatResult(
            content=str(content or ''),
            usage=getattr(completion, 'usage', None),
            finish_reason=str(
                getattr(choice, 'finish_reason', '') or ''
            ),
            prompt_cache_diagnostics=getattr(completion, 'prompt_cache_diagnostics', None),
        )
        if result.finish_reason.strip().lower() == 'length':
            usage = format_completion_token_usage(result)
            model = str(api_args.get('model', '')).replace(
                '\r', ' '
            ).replace('\n', ' ')
            details = ', '.join(
                part for part in (
                    f'profile_id={profile.id!r}',
                    f'model={model!r}',
                    usage,
                    'finish_reason=length',
                    f'chars={len(result.content)}',
                    f'content={result.content!r}',
                )
                if part
            )
            self.logger.debug(f'LLM output-limited response: {details}')
            raise LLMOutputLimitError(
                profile.id,
                profile.name,
                profile.max_tokens,
                str(profile.thinking_level or THINKING_AUTO),
            )
        # Gemini appends its own reason: "content_filter: PROHIBITED_CONTENT".
        if result.finish_reason.strip().lower().startswith('content_filter'):
            error = LLMContentBlockedError(
                profile.name or profile.id,
                ' '.join(result.finish_reason.split()),
            )
            self.logger.warning(f'{error} {format_completion_token_usage(result)}')
            raise error
        return result
