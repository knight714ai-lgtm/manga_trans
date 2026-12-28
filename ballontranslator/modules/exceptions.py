from typing import Optional


class LLMUserActionRequiredError(Exception):
    """Mark an LLM failure that automatic retries cannot resolve.

    Retry owners catch this base once, while UI boundaries may still provide
    specialized handling for individual subclasses.

    >>> issubclass(LLMApiKeyRequiredError, LLMUserActionRequiredError)
    True
    """


class CodexSignInRequiredError(LLMUserActionRequiredError):
    """Require explicit ChatGPT sign-in without exposing provider diagnostics.

    >>> CodexSignInRequiredError(invalid=True).invalid
    True
    """

    def __init__(self, invalid: bool = False) -> None:
        self.invalid = bool(invalid)
        message = (
            'Codex sign-in is invalid or expired. Sign in with ChatGPT again.'
            if self.invalid else 'Sign in with ChatGPT to use Codex.'
        )
        super().__init__(message)


class LLMApiKeyRequiredError(LLMUserActionRequiredError):
    """Raised when an LLM profile requires a key before a request can run.

    Example:
        >>> err = LLMApiKeyRequiredError('profile-1', 'Profile 1')
        >>> err.profile_name
        'Profile 1'
    """

    def __init__(self, profile_id: str, profile_name: str = ''):
        self.profile_id = profile_id
        self.profile_name = profile_name or profile_id
        super().__init__(f'API key is required for LLM profile "{self.profile_name}".')


class LLMAuthenticationError(LLMUserActionRequiredError):
    """Report rejected request credentials without opening the missing-key dialog.

    >>> isinstance(LLMAuthenticationError('openai'), LLMApiKeyRequiredError)
    False
    """

    def __init__(self, profile_id: str, profile_name: str = '') -> None:
        self.profile_id = profile_id
        self.profile_name = profile_name or profile_id
        super().__init__(
            f'Authentication failed for LLM profile "{self.profile_name}". '
            'The provider rejected the request credentials. Check the API key and endpoint.'
        )


class LLMModelRequiredError(LLMUserActionRequiredError):
    """Raised when an LLM profile is enabled but has no request model.

    Example:
        >>> err = LLMModelRequiredError('profile-1', 'Profile 1', target='vision_model')
        >>> err.is_vision
        True
    """

    def __init__(
        self,
        profile_id: str,
        profile_name: str = '',
        vision: bool = False,
        target: str = 'model',
    ):
        self.profile_id = profile_id
        self.profile_name = profile_name or profile_id
        if vision and target == 'model':
            target = 'vision_model'
        if target not in {'model', 'vision_model', 'image_model'}:
            target = 'model'
        self.target = target
        self.is_vision = target == 'vision_model'
        self.is_image = target == 'image_model'
        model_label = {
            'model': 'model',
            'vision_model': 'vision model',
            'image_model': 'image model',
        }[target]
        super().__init__(f'{model_label.capitalize()} is required for LLM profile "{self.profile_name}".')


class LLMBaseURLRequiredError(LLMUserActionRequiredError):
    """Raised when an LLM profile needs a request URL before a task can run.

    Example:
        >>> err = LLMBaseURLRequiredError('profile-1', 'Profile 1', target='image_base_url')
        >>> err.target
        'image_base_url'
    """

    def __init__(self, profile_id: str, profile_name: str = '', target: str = 'base_url'):
        self.profile_id = profile_id
        self.profile_name = profile_name or profile_id
        if target not in {'base_url', 'image_base_url'}:
            target = 'base_url'
        self.target = target
        url_label = {
            'base_url': 'base URL',
            'image_base_url': 'image base URL',
        }[target]
        super().__init__(f'{url_label.capitalize()} is required for LLM profile "{self.profile_name}".')


class LLMOutputLimitError(LLMUserActionRequiredError):
    """Raised when a chat completion explicitly stops at its output limit.

    >>> error = LLMOutputLimitError('profile-1', 'Profile 1', 8192, 'low')
    >>> 'Max Tokens: 8192' in str(error)
    True
    """

    def __init__(
        self,
        profile_id: str,
        profile_name: str,
        max_tokens: int,
        thinking_level: str,
    ) -> None:
        self.profile_id = profile_id
        self.profile_name = profile_name or profile_id
        self.max_tokens = int(max_tokens)
        self.thinking_level = thinking_level
        super().__init__(
            f'LLM output limit reached for profile "{self.profile_name}" '
            f'(Max Tokens: {self.max_tokens}; '
            f'Thinking Level: {self.thinking_level}). '
            f'Please increase Max Tokens or lower or disable Thinking Level, '
            f'then retry.'
        )


class LLMMemoryCompactionError(LLMUserActionRequiredError):
    """Raised after a memory-compaction request exhausts ordinary retries.

    >>> error = LLMMemoryCompactionError(
    ...     'profile-1', 'Profile 1', 3, 'bad JSON')
    >>> 'after 3 attempts' in str(error)
    True
    """

    def __init__(
        self,
        profile_id: str,
        profile_name: str,
        attempts: int,
        reason: str,
    ) -> None:
        self.profile_id = profile_id
        self.profile_name = profile_name or profile_id
        self.attempts = int(attempts)
        attempt_label = 'attempt' if self.attempts == 1 else 'attempts'
        super().__init__(
            f'LLM memory compaction failed for profile "{self.profile_name}" '
            f'after {self.attempts} {attempt_label}: {reason}'
        )


class LLMQuotaExhaustedError(LLMUserActionRequiredError):
    """Raised when provider quota is exhausted or retry delay is impractical.

    >>> err = LLMQuotaExhaustedError('gemini', 'Gemini', model='gemini-3.1-flash-lite')
    >>> isinstance(err, LLMUserActionRequiredError)
    True
    >>> 'Gemini' in str(err) and 'gemini-3.1-flash-lite' in str(err)
    True
    """

    def __init__(
        self,
        profile_id: str,
        profile_name: str = '',
        model: str = '',
        reason: str = '',
    ) -> None:
        self.profile_id = profile_id
        self.profile_name = profile_name or profile_id
        self.model = model
        self.reason = reason
        model_part = f' (model "{model}")' if model else ''
        reason_part = f': {reason}' if reason else ''
        super().__init__(
            f'LLM quota exhausted for profile "{self.profile_name}"{model_part}{reason_part}. '
            'Please try again later, switch to another model, or upgrade to a paid plan.'
        )


class LLMProxyError(LLMUserActionRequiredError):
    """Raised when the configured proxy cannot be used; the request is not sent.

    >>> 'direct' in str(LLMProxyError('ValueError'))
    True
    """

    def __init__(self, reason: str = '') -> None:
        reason_part = f' ({reason})' if reason else ''
        super().__init__(
            f'The configured proxy could not be used{reason_part}, and no direct '
            'connection was made. Check the proxy setting, for example '
            'http://127.0.0.1:7890.'
        )


class LLMRequestRejectedError(LLMUserActionRequiredError):
    """Raised when a provider rejects a request with a non-retryable status (403/404).

    >>> err = LLMRequestRejectedError('openai', 'OpenAI', model='bad-model', status_code=404)
    >>> isinstance(err, LLMUserActionRequiredError)
    True
    >>> err.status_code
    404
    """

    def __init__(
        self,
        profile_id: str,
        profile_name: str = '',
        model: str = '',
        status_code: Optional[int] = None,
        reason: str = '',
    ) -> None:
        self.profile_id = profile_id
        self.profile_name = profile_name or profile_id
        self.model = model
        self.status_code = status_code
        self.reason = reason
        model_part = f' (model "{model}")' if model else ''
        status_part = f' (HTTP {status_code})' if status_code is not None else ''
        reason_part = f': {reason}' if reason else ''
        super().__init__(
            f'LLM request rejected{status_part} for profile "{self.profile_name}"{model_part}{reason_part}. '
            'Please check the model name, endpoint URL, and API permissions.'
        )


class LLMContentBlockedError(RuntimeError):
    """Raised when a provider's content filter withholds the answer.

    Sending the same request again is refused again, so it is never retried.
    Other pages are unaffected: this must not stop a run.

    >>> isinstance(LLMContentBlockedError('Gemini'), LLMUserActionRequiredError)
    False
    """

    def __init__(self, profile_name: str, reason: str = '') -> None:
        self.profile_name = profile_name
        reason_part = f' ({reason})' if reason else ''
        super().__init__(
            f'The content filter of "{profile_name}" blocked this request{reason_part}.'
        )


class LLMRequestStopped(Exception):
    """Raised when an in-flight LLM request loop is stopped cooperatively.

    Example:
        >>> issubclass(LLMRequestStopped, Exception)
        True
    """

    pass


class ModuleRunError(RuntimeError):
    """Raised when a runtime module cannot complete its current task.

    The exception marks a stage failure after a module was selected and prepared,
    so callers can distinguish invalid empty results from an execution failure.

    Example:
        >>> err = ModuleRunError('ocr', 'demo', 'backend unavailable')
        >>> str(err)
        'ocr module demo failed to run: backend unavailable'
    """

    def __init__(self, module_key: str, module_name: str = '', message: str = ''):
        self.module_key = module_key
        self.module_name = module_name

        detail = f'{module_key} module'
        if module_name:
            detail += f' {module_name}'
        detail += ' failed to run'
        if message:
            detail += f': {message}'

        super().__init__(detail)
