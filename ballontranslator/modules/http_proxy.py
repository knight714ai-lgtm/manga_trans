"""Shared HTTP client construction for modules with a user-entered proxy."""

from typing import Any

from .exceptions import LLMProxyError


def normalize_proxy_url(proxy: str) -> str:
    """Accept the common ``host:port`` spelling as an HTTP proxy.

    >>> normalize_proxy_url('127.0.0.1:7890')
    'http://127.0.0.1:7890'
    >>> normalize_proxy_url('socks5://127.0.0.1:1080')
    'socks5://127.0.0.1:1080'
    """
    proxy = proxy.strip()
    return proxy if not proxy or '://' in proxy else f'http://{proxy}'


def create_http_client(proxy: str = '', **client_kwargs: Any) -> Any:
    """Build an ``httpx.Client``, never bypassing a proxy that cannot be used."""
    import httpx  # type: ignore

    proxy = normalize_proxy_url(proxy)
    if not proxy:
        return httpx.Client(**client_kwargs)
    try:
        mounts = {
            scheme: httpx.HTTPTransport(proxy=proxy)
            for scheme in ('http://', 'https://')
        }
        return httpx.Client(mounts=mounts, **client_kwargs)
    except Exception as error:
        # Drop the cause: httpx messages can repeat the proxy credentials.
        reason = type(error).__name__
    raise LLMProxyError(reason)
