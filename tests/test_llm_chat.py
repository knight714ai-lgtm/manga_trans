import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import httpx

from ballontranslator.modules.context.errors import (
    is_quota_exhausted,
    provider_retry_delay,
)
from ballontranslator.modules.exceptions import (
    LLMContentBlockedError,
    LLMAuthenticationError,
    LLMOutputLimitError,
    LLMQuotaExhaustedError,
    LLMRequestRejectedError,
    LLMRequestStopped,
)
from ballontranslator.modules.llm_chat import (
    LLMChatRequester,
    LLMChatRequestError,
    openai_chat_completion_args,
    openai_json_response_format,
)
from ballontranslator.utils.llm_profiles import default_profile


class FakeAuthError(Exception):
    pass


class FakeStatusError(Exception):
    def __init__(self, message: str = 'provider says no') -> None:
        self.response = SimpleNamespace(
            json=lambda: {'error': {'message': message}},
            text='raw',
        )
        super().__init__('status')


class FakeOpenAI:
    AuthenticationError = FakeAuthError
    APIStatusError = FakeStatusError


class RequesterHarness(LLMChatRequester):
    def __init__(self) -> None:
        super().__init__()
        self.values = {
            'delay': 0.0,
            'max requests per minute': 0,
            'proxy': '',
            'retry timeout': 7.0,
        }
        self.logs = []
        self.logger = SimpleNamespace(
            debug=self.logs.append,
            error=self.logs.append,
            warning=self.logs.append,
        )

    def get_param_value(self, name: str):
        return self.values[name]


class LLMChatRequesterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.requester = RequesterHarness()
        self.profile = default_profile('OpenAI')
        self.profile.api_key = 'sk-demo'

    def test_provider_args_preserve_native_openai_compatibility(self):
        self.assertEqual(
            openai_chat_completion_args(self.profile, 'gpt-5.5'),
            {'max_completion_tokens': 8192},
        )
        self.assertEqual(
            openai_chat_completion_args(self.profile, 'gpt-4o'),
            {
                'top_p': 1.0,
                'temperature': 0.1,
                'max_tokens': 8192,
            },
        )

        self.profile.base_url = 'https://openrouter.ai/api/v1'
        self.assertEqual(
            openai_chat_completion_args(self.profile, 'openai/gpt-5.5'),
            {'max_tokens': 8192},
        )

        self.profile.base_url = (
            'https://api.openai.com/v1/chat/completions'
        )
        self.assertEqual(
            openai_chat_completion_args(self.profile, 'gpt-5.5'),
            {'max_completion_tokens': 8192},
        )

    def test_gpt_sampling_omission_is_endpoint_independent(self) -> None:
        for provider in ('OpenAI', 'OpenRouter', 'LM Studio'):
            profile = default_profile(provider)
            for model in ('gpt-5.5', 'gpt-5.6-luna', 'gpt-6-astra', 'openai/gpt-5.6-luna'):
                with self.subTest(provider=provider, model=model):
                    args = openai_chat_completion_args(profile, model)
                    self.assertNotIn('temperature', args)
                    self.assertNotIn('top_p', args)
                    token_key = 'max_completion_tokens' if provider == 'OpenAI' else 'max_tokens'
                    self.assertEqual(args, {token_key: profile.max_tokens})
            for model in ('gpt-5.4', 'gpt-4o', 'deepseek-v4-flash'):
                with self.subTest(provider=provider, model=model):
                    args = openai_chat_completion_args(profile, model)
                    self.assertEqual(args['temperature'], profile.temperature)
                    self.assertEqual(args['top_p'], profile.top_p)

    def test_reasoning_control_maps_provider_specific_disable_requests(self):
        self.profile.thinking_level = 'None'
        automatic = openai_chat_completion_args(
            self.profile,
            'gpt-5.5',
        )
        self.assertNotIn('reasoning_effort', automatic)
        self.assertNotIn('extra_body', automatic)

        self.profile.thinking_level = 'Disabled'
        native_openai = openai_chat_completion_args(
            self.profile,
            'gpt-5.5',
        )
        self.assertEqual(native_openai['reasoning_effort'], 'none')

        self.profile.base_url = (
            'https://api.deepseek.com/v1/chat/completions'
        )
        deepseek = openai_chat_completion_args(
            self.profile,
            'deepseek-v4-flash-vision-exp',
        )
        self.assertEqual(
            deepseek['extra_body'],
            {'thinking': {'type': 'disabled'}},
        )
        self.assertNotIn('reasoning_effort', deepseek)

        self.profile.base_url = 'https://openrouter.ai/api/v1'
        openrouter = openai_chat_completion_args(
            self.profile,
            'deepseek/deepseek-v4-flash-vision-exp',
        )
        self.assertEqual(
            openrouter['extra_body'],
            {'reasoning': {'effort': 'none'}},
        )

        self.profile.thinking_level = 'low'
        explicit = openai_chat_completion_args(
            self.profile,
            'deepseek/deepseek-v4-flash-vision-exp',
        )
        self.assertEqual(explicit['reasoning_effort'], 'low')
        self.assertNotIn('extra_body', explicit)

    def test_json_response_format_preserves_strict_and_compatible_shapes(self):
        schema = {'type': 'object', 'properties': {}}
        self.profile.json_schema_response_format = True

        strict = openai_json_response_format(
            self.profile,
            'demo_response',
            schema,
        )
        self.profile.json_schema_response_format = False
        compatible = openai_json_response_format(
            self.profile,
            'demo_response',
            schema,
        )

        self.assertEqual(strict, {
            'type': 'json_schema',
            'json_schema': {
                'name': 'demo_response',
                'strict': True,
                'schema': schema,
            },
        })
        self.assertIs(strict['json_schema']['schema'], schema)
        self.assertEqual(compatible, {'type': 'json_object'})

    def test_request_returns_normalized_content_and_usage(self):
        usage = SimpleNamespace(total_tokens=3)
        completion = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content='hello'),
                finish_reason='stop',
            )],
            usage=usage,
        )
        completions = SimpleNamespace(create=mock.Mock(return_value=completion))
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        api_args = {'model': 'gpt-5.5', 'messages': []}

        with (
            mock.patch.object(
                self.requester, '_openai_module', return_value=FakeOpenAI
            ),
            mock.patch.object(
                self.requester, '_initialize_client', return_value=client
            ),
            mock.patch.object(self.requester, '_respect_delay') as delay,
        ):
            result = self.requester.request_chat_completion(
                self.profile, api_args
            )

        delay.assert_called_once_with()
        completions.create.assert_called_once_with(**api_args)
        self.assertEqual(result.content, 'hello')
        self.assertIs(result.usage, usage)
        self.assertEqual(result.finish_reason, 'stop')

    def test_request_raises_actionable_output_limit(self):
        self.profile.max_tokens = 1234
        self.profile.thinking_level = 'low'
        usage = SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=1234,
            total_tokens=1244,
        )
        completion = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content='{"partial":'),
                finish_reason='length',
            )],
            usage=usage,
        )
        client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=mock.Mock(return_value=completion)
            )
        ))

        with (
            mock.patch.object(
                self.requester, '_openai_module', return_value=FakeOpenAI
            ),
            mock.patch.object(
                self.requester, '_initialize_client', return_value=client
            ),
            mock.patch.object(self.requester, '_respect_delay'),
        ):
            with self.assertRaisesRegex(
                LLMOutputLimitError,
                r'Max Tokens: 1234.*Thinking Level: low',
            ):
                self.requester.request_chat_completion(
                    self.profile,
                    {'model': 'demo-model', 'messages': []},
                )

    def test_blocked_answer_is_reported_and_never_retried(self):
        completion = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=None),
                finish_reason='content_filter: PROHIBITED_CONTENT',
            )],
            usage=None,
        )
        client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=mock.Mock(return_value=completion))
        ))
        with (
            mock.patch.object(
                self.requester, '_openai_module', return_value=FakeOpenAI
            ),
            mock.patch.object(
                self.requester, '_initialize_client', return_value=client
            ),
            mock.patch.object(self.requester, '_respect_delay'),
            self.assertRaisesRegex(
                LLMContentBlockedError, 'PROHIBITED_CONTENT'
            ) as caught,
        ):
            self.requester.request_chat_completion(
                self.profile, {'model': 'demo-model', 'messages': []},
            )
        with self.assertRaises(LLMContentBlockedError):
            self.requester._handle_retry_error(caught.exception, 1, 5)

    def test_request_normalizes_authentication_and_status_errors(self):
        def client_for(error: Exception):
            completions = SimpleNamespace(
                create=mock.Mock(side_effect=error)
            )
            return SimpleNamespace(
                chat=SimpleNamespace(completions=completions)
            )

        with (
            mock.patch.object(
                self.requester, '_openai_module', return_value=FakeOpenAI
            ),
            mock.patch.object(self.requester, '_respect_delay'),
            mock.patch.object(
                self.requester,
                '_initialize_client',
                return_value=client_for(FakeAuthError('bad key')),
            ),
        ):
            with self.assertRaisesRegex(LLMAuthenticationError, 'Authentication failed'):
                self.requester.request_chat_completion(self.profile, {})

        provider_error = FakeStatusError()
        with (
            mock.patch.object(
                self.requester, '_openai_module', return_value=FakeOpenAI
            ),
            mock.patch.object(self.requester, '_respect_delay'),
            mock.patch.object(
                self.requester,
                '_initialize_client',
                return_value=client_for(provider_error),
            ),
        ):
            with self.assertRaisesRegex(
                LLMChatRequestError, 'provider says no'
            ) as caught:
                self.requester.request_chat_completion(self.profile, {})
        self.assertIs(caught.exception.provider_error, provider_error)

    def test_client_is_reused_for_the_same_profile_and_proxy(self):
        client = object()
        openai = SimpleNamespace(OpenAI=mock.Mock(return_value=client))
        http_client = object()
        with (
            mock.patch.object(
                self.requester, '_openai_module', return_value=openai
            ),
            mock.patch.object(
                self.requester, '_http_client', return_value=http_client
            ),
        ):
            first = self.requester._initialize_client(self.profile)
            second = self.requester._initialize_client(self.profile)

        self.assertIs(first, client)
        self.assertIs(second, client)
        openai.OpenAI.assert_called_once_with(
            api_key='sk-demo',
            base_url='https://api.openai.com/v1',
            http_client=http_client,
            max_retries=0,
        )

    def test_full_chat_endpoint_is_requested_once(self):
        requested_urls = []

        def respond(request: httpx.Request) -> httpx.Response:
            requested_urls.append(str(request.url))
            return httpx.Response(200, json={
                'id': 'chatcmpl-test',
                'object': 'chat.completion',
                'created': 0,
                'model': 'test-model',
                'choices': [{
                    'index': 0,
                    'message': {'role': 'assistant', 'content': 'ok'},
                    'finish_reason': 'stop',
                }],
            })

        self.profile.base_url = (
            'https://openrouter.ai/api/v1/chat/completions/'
        )
        with (
            httpx.Client(transport=httpx.MockTransport(respond)) as http_client,
            mock.patch.object(
                self.requester, '_http_client', return_value=http_client
            ),
            mock.patch.object(self.requester, '_respect_delay'),
        ):
            result = self.requester.request_chat_completion(
                self.profile,
                {'model': 'test-model', 'messages': []},
            )

        self.assertEqual(result.content, 'ok')
        self.assertEqual(
            requested_urls,
            ['https://openrouter.ai/api/v1/chat/completions'],
        )

    def test_wait_remains_stop_aware(self):
        stop_event = threading.Event()
        stop_event.set()
        self.requester.set_stop_event(stop_event)

        with self.assertRaises(LLMRequestStopped):
            self.requester._wait(5)

    def test_provider_retry_delay_and_daily_quota_parsing(self):
        gemini_body = [{
            'error': {
                'code': 429,
                'status': 'RESOURCE_EXHAUSTED',
                'message': (
                    'Quota exceeded for metric: generativelanguage.googleapis.com/'
                    'generate_content_free_tier_requests, limit: 15, '
                    'model: gemini-3.1-flash-lite. Please retry in 43.164290187s.'
                ),
                'details': [
                    {
                        '@type': 'type.googleapis.com/google.rpc.QuotaFailure',
                        'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier',
                        'quotaValue': '15',
                    },
                    {
                        '@type': 'type.googleapis.com/google.rpc.RetryInfo',
                        'retryDelay': '43s',
                    },
                ],
            }
        }]
        gemini_err = LLMChatRequestError(SimpleNamespace(
            status_code=429,
            body=gemini_body,
            response=SimpleNamespace(
                status_code=429,
                headers={},
                json=lambda: gemini_body,
                text='',
            ),
        ))
        self.assertEqual(provider_retry_delay(gemini_err), 43.0)
        self.assertFalse(is_quota_exhausted(gemini_err))

        header_err = SimpleNamespace(
            status_code=429,
            response=SimpleNamespace(
                status_code=429,
                headers={'Retry-After': '12.5'},
                json=lambda: {},
                text='rate limit',
            ),
        )
        self.assertEqual(provider_retry_delay(header_err), 12.5)

        header_ms_err = SimpleNamespace(
            status_code=429,
            response=SimpleNamespace(
                status_code=429,
                headers={'Retry-After-Ms': '2500'},
                json=lambda: {},
                text='rate limit',
            ),
        )
        self.assertEqual(provider_retry_delay(header_ms_err), 2.5)

        msg_err = SimpleNamespace(
            status_code=429,
            response=SimpleNamespace(
                status_code=429,
                headers={},
                json=lambda: {'error': {'message': 'Please retry in 43.16s.'}},
                text='',
            ),
        )
        self.assertAlmostEqual(provider_retry_delay(msg_err), 43.16)

        plain_err = RuntimeError('temporary connection reset')
        self.assertIsNone(provider_retry_delay(plain_err))

        daily_err = SimpleNamespace(
            status_code=429,
            body=[{
                'error': {
                    'details': [{
                        '@type': 'type.googleapis.com/google.rpc.QuotaFailure',
                        'violations': [{
                            'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier',
                        }],
                    }],
                },
            }],
            response=SimpleNamespace(status_code=429, headers={}, json=lambda: {}, text=''),
        )
        self.assertTrue(is_quota_exhausted(daily_err))

    def test_handle_retry_error_policy_for_429_403_404_and_quota(self):
        err_429 = LLMChatRequestError(SimpleNamespace(
            status_code=429,
            body=[{'error': {'details': [{'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '43s'}]}}],
            response=SimpleNamespace(status_code=429, headers={}, json=lambda: {}, text='rate limit'),
        ))
        waits = []
        with mock.patch.object(self.requester, '_wait', side_effect=waits.append):
            self.requester._handle_retry_error(
                err_429, 1, 5, profile=self.profile, model='gemini-3.1-flash-lite',
            )
        self.assertEqual(waits, [44.0])

        # 429 without delay falls back to exponential backoff capped at 60s.
        bare_429 = LLMChatRequestError(SimpleNamespace(
            status_code=429,
            response=SimpleNamespace(status_code=429, headers={}, json=lambda: {'error': {'message': 'slow down'}}, text=''),
        ))
        backoff_waits = []
        with mock.patch.object(self.requester, '_wait', side_effect=backoff_waits.append):
            for attempt in range(1, 5):
                self.requester._handle_retry_error(
                    bare_429, attempt, 6, profile=self.profile, model='demo',
                )
        self.assertEqual(backoff_waits, [7.0, 14.0, 28.0, 56.0])

        # Edge cases for 429 backoff without provider delay:
        # retry timeout == 0 floors at 1s; retry timeout > 60s is not clamped to 60s.
        zero_waits = []
        self.requester.values['retry timeout'] = 0.0
        with mock.patch.object(self.requester, '_wait', side_effect=zero_waits.append):
            for attempt in range(1, 4):
                self.requester._handle_retry_error(
                    bare_429, attempt, 5, profile=self.profile, model='demo',
                )
        self.assertEqual(zero_waits, [1.0, 2.0, 4.0])

        high_waits = []
        self.requester.values['retry timeout'] = 90.0
        with mock.patch.object(self.requester, '_wait', side_effect=high_waits.append):
            for attempt in range(1, 3):
                self.requester._handle_retry_error(
                    bare_429, attempt, 5, profile=self.profile, model='demo',
                )
        self.assertEqual(high_waits, [90.0, 90.0])
        self.requester.values['retry timeout'] = 7.0

        # Delay > 300s or daily quota raises immediately without waiting.
        long_429 = LLMChatRequestError(SimpleNamespace(
            status_code=429,
            response=SimpleNamespace(status_code=429, headers={'Retry-After': '301'}, json=lambda: {}, text=''),
        ))
        with mock.patch.object(self.requester, '_wait') as wait_mock:
            with self.assertRaises(LLMQuotaExhaustedError):
                self.requester._handle_retry_error(long_429, 1, 5, profile=self.profile, model='demo')
            wait_mock.assert_not_called()

        for status in (403, 404):
            rejected = LLMChatRequestError(SimpleNamespace(
                status_code=status,
                response=SimpleNamespace(status_code=status, headers={}, json=lambda: {'error': {'message': 'nope'}}, text=''),
            ))
            with mock.patch.object(self.requester, '_wait') as wait_mock:
                with self.assertRaises(LLMRequestRejectedError) as caught:
                    self.requester._handle_retry_error(rejected, 1, 5, profile=self.profile, model='bad-model')
                self.assertEqual(caught.exception.status_code, status)
                wait_mock.assert_not_called()

    def test_sliding_window_rpm_waits_for_oldest_and_expires_old_timestamps(self):
        self.requester.values['max requests per minute'] = 2
        clock = [100.0]
        waits = []

        def fake_time():
            return clock[0]

        def fake_wait(seconds):
            waits.append(seconds)
            clock[0] += seconds

        with mock.patch('ballontranslator.modules.llm_chat.time.monotonic', side_effect=fake_time), \
                mock.patch.object(self.requester, '_wait', side_effect=fake_wait):
            self.requester._respect_delay()  # t=100
            clock[0] = 130.0
            self.requester._respect_delay()  # t=130 (2 in window)
            clock[0] = 140.0
            self.requester._respect_delay()  # t=140 -> waits 20s until oldest (100) is 60s old -> t=160
            clock[0] = 221.0
            self.requester._respect_delay()  # t=221 -> >60s passed since 130 & 160, no wait

        self.assertEqual(waits, [20.0])

    def test_shared_throttle_coordinates_across_requesters_on_same_profile(self):
        second = RequesterHarness()
        self.requester.values['max requests per minute'] = 2
        second.values['max requests per minute'] = 2
        clock = [50.0]
        waits = []

        def fake_monotonic():
            return clock[0]

        def make_wait(req):
            def _wait(seconds):
                waits.append((req, seconds))
                clock[0] += seconds
            return _wait

        key = self.requester._throttle_key_for_profile(self.profile)
        from ballontranslator.modules import llm_chat
        with mock.patch.dict(llm_chat._CHAT_THROTTLES, {}, clear=True), \
                mock.patch('ballontranslator.modules.llm_chat.time.monotonic', side_effect=fake_monotonic), \
                mock.patch.object(self.requester, '_wait', side_effect=make_wait('first')), \
                mock.patch.object(second, '_wait', side_effect=make_wait('second')):
            self.requester._throttle_context.key = key
            second._throttle_context.key = key
            try:
                self.requester._respect_delay()  # t=50
                clock[0] = 70.0
                second._respect_delay()  # t=70 (shared bucket now has 2 requests)
                clock[0] = 80.0
                second._respect_delay()  # t=80 -> must wait 30s until t=110
            finally:
                self.requester._throttle_context.key = None
                second._throttle_context.key = None

        self.assertEqual(waits, [('second', 30.0)])


if __name__ == '__main__':
    unittest.main()
