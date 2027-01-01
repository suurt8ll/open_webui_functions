import base64
import io
import sys
from pathlib import Path
from typing import cast
from unittest.mock import ANY, AsyncMock, MagicMock, call, patch

import pytest
import pytest_asyncio
import yaml
from aiocache.base import BaseCache
from PIL import Image

# --- Mock problematic Open WebUI modules BEFORE they are imported by your plugin ---
mock_chats_module = MagicMock()
mock_files_module = MagicMock()
mock_functions_module = MagicMock()
mock_storage_module = MagicMock()
mock_misc_module = MagicMock()

# Use AsyncMock for async methods in Chats
mock_chats_module.Chats = MagicMock()
mock_chats_module.Chats.get_chat_by_id_and_user_id = AsyncMock()

mock_files_module.FileForm = MagicMock()
mock_files_module.Files = MagicMock()
# Mock the return of get_function_by_id for toggle filter tests
mock_functions_module.Functions.get_function_by_id.return_value = MagicMock(is_active=True, is_global=True)
mock_storage_module.Storage = MagicMock()
# Provide a default return value for pop_system_message to avoid TypeErrors in tests that don't set it.
mock_misc_module.pop_system_message.return_value = (None, [])

sys.modules['open_webui.models.chats'] = mock_chats_module
sys.modules['open_webui.models.files'] = mock_files_module
sys.modules['open_webui.models.functions'] = mock_functions_module
sys.modules['open_webui.storage.provider'] = mock_storage_module
sys.modules['open_webui.utils.misc'] = mock_misc_module


from plugins.filters.gemini_manifold_companion import (
    EventEmitter,
    Filter,
    ResolvedOptions,
    _SharedValves,
)
from plugins.filters.gemini_manifold_companion import (
    _resolve_options as _companion_resolve_options,
)
from plugins.pipes.gemini_manifold import (
    _THINKING_LEVELS,
    FilesAPIError,
    GeminiContentBuilder,
    ImageInput,
    ImageTaskError,
    MaskedEditError,
    MaskedEditPlan,
    MaskedEditPreparer,
    Pipe,
    _resolve_options,
    contents_for_image_task,
    estimate_request_size,
    search_suggestions_markdown,
)  # gemini_types is google.genai.types
from plugins.pipes.gemini_manifold import (
    ResolvedOptions as PipeResolvedOptions,
)
from plugins.pipes.gemini_manifold import (
    types as gemini_types,
)

# FIXME: resolve Pylance complaints

# region Test Constants
# General Users
USER_EMAIL_REGULAR = 'regular_user@example.com'
USER_EMAIL_UNPRIVILEGED = 'unprivileged_user@example.com'
USER_EMAIL_WHITELISTED = 'whitelisted_user@example.com'

# Admin Credentials
ADMIN_FREE_KEY = 'admin_default_free_key'
ADMIN_PAID_KEY = 'admin_default_paid_key'
ADMIN_GEMINI_BASE_URL = 'https://admin.default.gemini.api.com'
ADMIN_VERTEX_PROJECT = 'admin_default_vertex_project'
ADMIN_VERTEX_LOCATION = 'admin_default_vertex_location'

# User Credentials
USER_FREE_KEY = 'user_specific_free_key'
USER_PAID_KEY = 'user_specific_paid_key'
USER_GEMINI_BASE_URL = 'https://user.specific.gemini.api.com'
USER_VERTEX_PROJECT = 'user_specific_vertex_project'
USER_VERTEX_LOCATION = 'user_specific_vertex_location'
# endregion Test Constants


# region Fixtures
@pytest.fixture
def mock_pipe_valves_data():
    """
    Fixture to provide a base set of valves data.
    Updated to include all fields from Pipe.Valves for robust Pydantic initialization.
    """
    return {
        'GEMINI_FREE_API_KEY': ADMIN_FREE_KEY,
        'GEMINI_PAID_API_KEY': ADMIN_PAID_KEY,
        'USER_MUST_PROVIDE_AUTH_CONFIG': False,
        'AUTH_WHITELIST': None,
        'GEMINI_API_BASE_URL': ADMIN_GEMINI_BASE_URL,
        'USE_VERTEX_AI': False,
        'VERTEX_PROJECT': None,
        'VERTEX_LOCATION': 'global',
        'MODEL_WHITELIST': '*',
        'MODEL_BLACKLIST': None,
        'CACHE_MODELS': True,
        'THINKING_BUDGET': 8192,
        'SHOW_THINKING_SUMMARY': True,
        'USE_FILES_API': True,
        'THINKING_MODEL_PATTERN': r'gemini-2.5',
    }


@pytest_asyncio.fixture
async def pipe_instance_fixture(mock_pipe_valves_data):
    """
    Helper fixture to setup a Pipe instance with mocked genai.Client constructor
    and yields both the pipe instance and the mock constructor.
    """
    mock_gemini_client_actual_instance = MagicMock()

    with patch(
        'plugins.pipes.gemini_manifold.genai.Client',
        return_value=mock_gemini_client_actual_instance,
    ) as MockedGenAIClientConstructor:
        pipe = Pipe()
        # Initialize with base data from mock_pipe_valves_data
        pipe.valves = Pipe.Valves(**mock_pipe_valves_data)
        # Yield both the pipe instance and the mock for genai.Client constructor
        yield pipe, MockedGenAIClientConstructor

    # Teardown: Clear caches to ensure clean state for subsequent tests
    Pipe._get_or_create_genai_client.cache_clear()
    if hasattr(pipe._get_genai_models, 'cache'):
        cache_instance = getattr(pipe._get_genai_models, 'cache')
        if cache_instance:
            await cast(BaseCache, cache_instance).clear()


# endregion Fixtures


# region Test _get_or_create_genai_client
def test_pipe_initialization_with_api_key_prefers_free(mock_pipe_valves_data):
    """
    Tests that when both free and paid API keys are available, the free key is preferred by default.
    """
    mock_gemini_client_instance = MagicMock()

    with patch(
        'plugins.pipes.gemini_manifold.genai.Client',
        return_value=mock_gemini_client_instance,
    ) as MockedGenAIClientConstructor:
        try:
            pipe_instance = Pipe()
            pipe_instance.valves = Pipe.Valves(**mock_pipe_valves_data)

            assert isinstance(pipe_instance.valves, Pipe.Valves)
            assert pipe_instance.valves.GEMINI_FREE_API_KEY == ADMIN_FREE_KEY
            assert pipe_instance.valves.GEMINI_PAID_API_KEY == ADMIN_PAID_KEY

            # Trigger client creation
            pipe_instance._get_user_client(pipe_instance.valves, USER_EMAIL_REGULAR)

            MockedGenAIClientConstructor.assert_called_once_with(
                api_key=ADMIN_FREE_KEY,  # Should prefer the free key
                http_options=gemini_types.HttpOptions(base_url=ADMIN_GEMINI_BASE_URL, api_version='v1beta'),
            )
        finally:
            Pipe._get_or_create_genai_client.cache_clear()


def test_get_user_client_no_auth_provided_raises_error(mock_pipe_valves_data):
    """
    Tests that genai.Client is NOT called and an error is raised when no API keys
    or Vertex project are provided.
    """
    # Configure valves to have no API keys and no Vertex AI project
    mock_pipe_valves_data['GEMINI_FREE_API_KEY'] = None
    mock_pipe_valves_data['GEMINI_PAID_API_KEY'] = None
    mock_pipe_valves_data['USE_VERTEX_AI'] = False
    mock_pipe_valves_data['VERTEX_PROJECT'] = None

    with patch('plugins.pipes.gemini_manifold.genai.Client') as MockedGenAIClientConstructor:
        pipe_instance = Pipe()
        pipe_instance.valves = Pipe.Valves(**mock_pipe_valves_data)

        with pytest.raises(ValueError, match='Neither VERTEX_PROJECT nor a Gemini API key'):
            pipe_instance._get_user_client(pipe_instance.valves, USER_EMAIL_REGULAR)

        MockedGenAIClientConstructor.assert_not_called()
        Pipe._get_or_create_genai_client.cache_clear()


@pytest.mark.parametrize(
    'keys_provided, expected_key',
    [
        (
            {'GEMINI_FREE_API_KEY': 'free_only_key', 'GEMINI_PAID_API_KEY': None},
            'free_only_key',
        ),
        (
            {'GEMINI_FREE_API_KEY': None, 'GEMINI_PAID_API_KEY': 'paid_only_key'},
            'paid_only_key',
        ),
    ],
)
def test_client_creation_uses_available_gemini_api_key(pipe_instance_fixture, keys_provided, expected_key):
    """
    Tests that the Gemini Developer API client is created using whichever API key (free or paid) is available.
    """
    pipe, MockedGenAIClientConstructor = pipe_instance_fixture
    Pipe._get_or_create_genai_client.cache_clear()

    pipe.valves.GEMINI_FREE_API_KEY = keys_provided['GEMINI_FREE_API_KEY']
    pipe.valves.GEMINI_PAID_API_KEY = keys_provided['GEMINI_PAID_API_KEY']
    pipe.valves.USE_VERTEX_AI = False

    pipe._get_user_client(pipe.valves, USER_EMAIL_REGULAR)

    MockedGenAIClientConstructor.assert_called_once_with(
        api_key=expected_key,
        http_options=gemini_types.HttpOptions(base_url=ADMIN_GEMINI_BASE_URL, api_version='v1beta'),
    )
    Pipe._get_or_create_genai_client.cache_clear()


def test_client_creation_uses_vertex_ai_when_configured(pipe_instance_fixture):
    """
    Tests that Vertex AI client is created when USE_VERTEX_AI is True and VERTEX_PROJECT is provided.
    """
    pipe, MockedGenAIClientConstructor = pipe_instance_fixture
    Pipe._get_or_create_genai_client.cache_clear()

    pipe.valves.USE_VERTEX_AI = True
    pipe.valves.VERTEX_PROJECT = 'test_vertex_project_id'
    pipe.valves.VERTEX_LOCATION = 'europe-west4'

    pipe._get_user_client(pipe.valves, USER_EMAIL_REGULAR)

    MockedGenAIClientConstructor.assert_called_once_with(
        vertexai=True, project='test_vertex_project_id', location='europe-west4'
    )
    Pipe._get_or_create_genai_client.cache_clear()


def test_client_creation_falls_back_to_gemini_api_with_warning(pipe_instance_fixture):
    """
    Tests fallback to Gemini Developer API with a warning when USE_VERTEX_AI is True,
    but VERTEX_PROJECT is not provided.
    """
    pipe, MockedGenAIClientConstructor = pipe_instance_fixture
    Pipe._get_or_create_genai_client.cache_clear()

    pipe.valves.USE_VERTEX_AI = True
    pipe.valves.VERTEX_PROJECT = None
    pipe.valves.GEMINI_FREE_API_KEY = 'fallback_free_key'
    pipe.valves.GEMINI_PAID_API_KEY = 'fallback_paid_key'  # Should not be used

    with patch('plugins.pipes.gemini_manifold.log.warning') as mock_log_warning:
        pipe._get_user_client(pipe.valves, USER_EMAIL_REGULAR)
        mock_log_warning.assert_called_once_with(
            'Vertex AI is enabled but no project is set. Using Gemini Developer API.'
        )

    MockedGenAIClientConstructor.assert_called_once_with(
        api_key='fallback_free_key',  # Should fall back to the free key
        http_options=gemini_types.HttpOptions(base_url=ADMIN_GEMINI_BASE_URL, api_version='v1beta'),
    )
    Pipe._get_or_create_genai_client.cache_clear()


# endregion Test _get_or_create_genai_client


# region Test USER_MUST_PROVIDE_AUTH_CONFIG=True scenarios
def test_user_must_auth_no_user_key_provided_errors(pipe_instance_fixture):
    """
    USER_MUST_PROVIDE_AUTH_CONFIG=True. User provides no keys. Expected: ValueError.
    """
    pipe, MockedGenAIClientConstructor = pipe_instance_fixture
    Pipe._get_or_create_genai_client.cache_clear()

    pipe.valves.USER_MUST_PROVIDE_AUTH_CONFIG = True
    pipe.valves.AUTH_WHITELIST = None

    user_valves_instance = Pipe.UserValves(GEMINI_FREE_API_KEY=None, GEMINI_PAID_API_KEY=None)
    merged_valves = _resolve_options(pipe.valves, user_valves_instance, USER_EMAIL_UNPRIVILEGED, body={}, metadata={})

    with pytest.raises(ValueError, match='Please set GEMINI_FREE_API_KEY or GEMINI_PAID_API_KEY'):
        pipe._get_user_client(merged_valves, USER_EMAIL_UNPRIVILEGED)

    MockedGenAIClientConstructor.assert_not_called()
    Pipe._get_or_create_genai_client.cache_clear()


def test_user_must_auth_user_provides_gemini_key_uses_user_creds(pipe_instance_fixture):
    """
    USER_MUST_PROVIDE_AUTH_CONFIG=True. User provides their own Gemini key.
    Expected: Gemini client with user's credentials, ignoring admin's.
    """
    pipe, MockedGenAIClientConstructor = pipe_instance_fixture
    Pipe._get_or_create_genai_client.cache_clear()

    pipe.valves.USER_MUST_PROVIDE_AUTH_CONFIG = True
    pipe.valves.AUTH_WHITELIST = None
    pipe.valves.GEMINI_FREE_API_KEY = ADMIN_FREE_KEY
    pipe.valves.GEMINI_PAID_API_KEY = ADMIN_PAID_KEY

    user_valves_instance = Pipe.UserValves(
        GEMINI_FREE_API_KEY=USER_FREE_KEY,
        GEMINI_PAID_API_KEY=None,
        GEMINI_API_BASE_URL=USER_GEMINI_BASE_URL,
    )
    merged_valves = _resolve_options(pipe.valves, user_valves_instance, USER_EMAIL_UNPRIVILEGED, body={}, metadata={})

    pipe._get_user_client(merged_valves, USER_EMAIL_UNPRIVILEGED)

    MockedGenAIClientConstructor.assert_called_once_with(
        api_key=USER_FREE_KEY,
        http_options=gemini_types.HttpOptions(base_url=USER_GEMINI_BASE_URL, api_version='v1beta'),
    )
    Pipe._get_or_create_genai_client.cache_clear()


def test_user_must_auth_user_tries_vertex_no_user_gemini_key_errors(
    pipe_instance_fixture,
):
    """
    USER_MUST_PROVIDE_AUTH_CONFIG=True. User tries Vertex without providing a fallback Gemini key.
    Expected: ValueError because Vertex usage is denied and no fallback is available.
    """
    pipe, MockedGenAIClientConstructor = pipe_instance_fixture
    Pipe._get_or_create_genai_client.cache_clear()

    pipe.valves.USER_MUST_PROVIDE_AUTH_CONFIG = True
    pipe.valves.AUTH_WHITELIST = None

    user_valves_instance = Pipe.UserValves(
        USE_VERTEX_AI=True,
        VERTEX_PROJECT='user_tries_this_project',
        GEMINI_FREE_API_KEY=None,
        GEMINI_PAID_API_KEY=None,
    )
    merged_valves = _resolve_options(pipe.valves, user_valves_instance, USER_EMAIL_UNPRIVILEGED, body={}, metadata={})

    assert merged_valves.USE_VERTEX_AI is False
    assert merged_valves.GEMINI_FREE_API_KEY is None
    assert merged_valves.GEMINI_PAID_API_KEY is None

    with pytest.raises(ValueError, match='User must provide their own authentication configuration'):
        pipe._get_user_client(merged_valves, USER_EMAIL_UNPRIVILEGED)

    MockedGenAIClientConstructor.assert_not_called()
    Pipe._get_or_create_genai_client.cache_clear()


def test_user_must_auth_user_tries_vertex_with_user_gemini_key_falls_back(
    pipe_instance_fixture,
):
    """
    USER_MUST_PROVIDE_AUTH_CONFIG=True. User tries Vertex but provides a Gemini key.
    Expected: Falls back to Gemini Developer API using the user's provided key.
    """
    pipe, MockedGenAIClientConstructor = pipe_instance_fixture
    Pipe._get_or_create_genai_client.cache_clear()

    pipe.valves.USER_MUST_PROVIDE_AUTH_CONFIG = True
    pipe.valves.AUTH_WHITELIST = None

    user_valves_instance = Pipe.UserValves(
        USE_VERTEX_AI=True,
        GEMINI_FREE_API_KEY=USER_FREE_KEY,
        GEMINI_PAID_API_KEY=USER_PAID_KEY,
        GEMINI_API_BASE_URL=USER_GEMINI_BASE_URL,
    )
    merged_valves = _resolve_options(pipe.valves, user_valves_instance, USER_EMAIL_UNPRIVILEGED, body={}, metadata={})

    assert merged_valves.USE_VERTEX_AI is False
    assert merged_valves.VERTEX_PROJECT is None
    assert merged_valves.GEMINI_FREE_API_KEY == USER_FREE_KEY
    assert merged_valves.GEMINI_PAID_API_KEY == USER_PAID_KEY

    pipe._get_user_client(merged_valves, USER_EMAIL_UNPRIVILEGED)

    MockedGenAIClientConstructor.assert_called_once_with(
        api_key=USER_FREE_KEY,  # Should prefer user's free key for fallback
        http_options=gemini_types.HttpOptions(base_url=USER_GEMINI_BASE_URL, api_version='v1beta'),
    )
    Pipe._get_or_create_genai_client.cache_clear()


# endregion Test USER_MUST_PROVIDE_AUTH_CONFIG=True scenarios


# region Test USER_MUST_PROVIDE_AUTH_CONFIG=True with whitelisted user
def test_whitelist_user_no_uservalves_uses_admin_gemini_config(pipe_instance_fixture):
    """
    Whitelisted user with no UserValves uses admin's Gemini config.
    """
    pipe, MockedGenAIClientConstructor = pipe_instance_fixture
    Pipe._get_or_create_genai_client.cache_clear()

    pipe.valves.USER_MUST_PROVIDE_AUTH_CONFIG = True
    pipe.valves.AUTH_WHITELIST = USER_EMAIL_WHITELISTED
    pipe.valves.USE_VERTEX_AI = False

    user_valves_instance = Pipe.UserValves()
    merged_valves = _resolve_options(pipe.valves, user_valves_instance, USER_EMAIL_WHITELISTED, body={}, metadata={})

    pipe._get_user_client(merged_valves, USER_EMAIL_WHITELISTED)

    MockedGenAIClientConstructor.assert_called_once_with(
        api_key=ADMIN_FREE_KEY,
        http_options=gemini_types.HttpOptions(base_url=ADMIN_GEMINI_BASE_URL, api_version='v1beta'),
    )
    Pipe._get_or_create_genai_client.cache_clear()


def test_whitelist_user_no_uservalves_uses_admin_vertex_config(pipe_instance_fixture):
    """
    Whitelisted user with no UserValves uses admin's Vertex config.
    """
    pipe, MockedGenAIClientConstructor = pipe_instance_fixture
    Pipe._get_or_create_genai_client.cache_clear()

    pipe.valves.USER_MUST_PROVIDE_AUTH_CONFIG = True
    pipe.valves.AUTH_WHITELIST = USER_EMAIL_WHITELISTED
    pipe.valves.USE_VERTEX_AI = True
    pipe.valves.VERTEX_PROJECT = ADMIN_VERTEX_PROJECT

    user_valves_instance = Pipe.UserValves()
    merged_valves = _resolve_options(pipe.valves, user_valves_instance, USER_EMAIL_WHITELISTED, body={}, metadata={})

    pipe._get_user_client(merged_valves, USER_EMAIL_WHITELISTED)

    MockedGenAIClientConstructor.assert_called_once_with(
        vertexai=True,
        project=ADMIN_VERTEX_PROJECT,
        location=pipe.valves.VERTEX_LOCATION,
    )
    Pipe._get_or_create_genai_client.cache_clear()


def test_whitelist_user_provides_own_gemini_key_overrides_admin(pipe_instance_fixture):
    """
    Whitelisted user provides their own Gemini key, which overrides admin's config.
    """
    pipe, MockedGenAIClientConstructor = pipe_instance_fixture
    Pipe._get_or_create_genai_client.cache_clear()

    pipe.valves.USER_MUST_PROVIDE_AUTH_CONFIG = True
    pipe.valves.AUTH_WHITELIST = USER_EMAIL_WHITELISTED
    pipe.valves.USE_VERTEX_AI = False
    # Explicitly remove the admin's free key for this test case to ensure
    # we are testing the user's paid key override without ambiguity.
    pipe.valves.GEMINI_FREE_API_KEY = None
    pipe.valves.GEMINI_PAID_API_KEY = 'admin_paid_key_to_be_overridden'

    user_valves_instance = Pipe.UserValves(GEMINI_PAID_API_KEY=USER_PAID_KEY)
    merged_valves = _resolve_options(pipe.valves, user_valves_instance, USER_EMAIL_WHITELISTED, body={}, metadata={})

    pipe._get_user_client(merged_valves, USER_EMAIL_WHITELISTED)

    MockedGenAIClientConstructor.assert_called_once_with(
        api_key=USER_PAID_KEY,
        http_options=gemini_types.HttpOptions(base_url=ADMIN_GEMINI_BASE_URL, api_version='v1beta'),
    )
    Pipe._get_or_create_genai_client.cache_clear()


# endregion Test USER_MUST_PROVIDE_AUTH_CONFIG=True with whitelisted user


# region Test user's ability to override admin's settings
def test_user_opts_out_of_admin_vertex_to_user_gemini(pipe_instance_fixture):
    """
    Admin uses Vertex. User opts-out to use their own Gemini key.
    """
    pipe, MockedGenAIClientConstructor = pipe_instance_fixture
    Pipe._get_or_create_genai_client.cache_clear()

    pipe.valves.USER_MUST_PROVIDE_AUTH_CONFIG = False
    pipe.valves.USE_VERTEX_AI = True
    pipe.valves.VERTEX_PROJECT = ADMIN_VERTEX_PROJECT

    user_valves_instance = Pipe.UserValves(
        USE_VERTEX_AI=False,
        GEMINI_FREE_API_KEY=USER_FREE_KEY,
        GEMINI_API_BASE_URL=USER_GEMINI_BASE_URL,
    )
    merged_valves = _resolve_options(pipe.valves, user_valves_instance, USER_EMAIL_REGULAR, body={}, metadata={})

    pipe._get_user_client(merged_valves, USER_EMAIL_REGULAR)

    MockedGenAIClientConstructor.assert_called_once_with(
        api_key=USER_FREE_KEY,
        http_options=gemini_types.HttpOptions(base_url=USER_GEMINI_BASE_URL, api_version='v1beta'),
    )
    Pipe._get_or_create_genai_client.cache_clear()


def test_user_opts_in_to_vertex_from_admin_gemini(pipe_instance_fixture):
    """
    Admin uses Gemini. User opts-in to use their own Vertex project.
    """
    pipe, MockedGenAIClientConstructor = pipe_instance_fixture
    Pipe._get_or_create_genai_client.cache_clear()

    pipe.valves.USER_MUST_PROVIDE_AUTH_CONFIG = False
    pipe.valves.USE_VERTEX_AI = False

    user_valves_instance = Pipe.UserValves(
        USE_VERTEX_AI=True,
        VERTEX_PROJECT=USER_VERTEX_PROJECT,
        VERTEX_LOCATION=USER_VERTEX_LOCATION,
    )
    merged_valves = _resolve_options(pipe.valves, user_valves_instance, USER_EMAIL_REGULAR, body={}, metadata={})

    pipe._get_user_client(merged_valves, USER_EMAIL_REGULAR)

    MockedGenAIClientConstructor.assert_called_once_with(
        vertexai=True, project=USER_VERTEX_PROJECT, location=USER_VERTEX_LOCATION
    )
    Pipe._get_or_create_genai_client.cache_clear()


# endregion Test user's ability to override admin's settings


# region Test Toggleable Paid API Filter


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'toggle_status, expected_api_key',
    [
        (
            (True, True),
            ADMIN_PAID_KEY,
        ),
        (
            (True, False),
            ADMIN_FREE_KEY,
        ),
        (
            (False, False),
            ADMIN_FREE_KEY,
        ),
    ],
)
async def test_paid_api_toggle_selects_correct_key(pipe_instance_fixture, toggle_status, expected_api_key):
    """
    Tests that the 'gemini_paid_api' toggle correctly selects the paid or free key.
    """
    pipe, MockedGenAIClientConstructor = pipe_instance_fixture
    Pipe._get_or_create_genai_client.cache_clear()

    # Provide both the model ID and the canonical ID required by the new pipe logic
    model_id = 'gemini-pro'
    __metadata__ = {'model': {'id': model_id}, 'canonical_model_id': model_id}

    # Ensure both keys are present in the initial valves
    pipe.valves.GEMINI_FREE_API_KEY = ADMIN_FREE_KEY
    pipe.valves.GEMINI_PAID_API_KEY = ADMIN_PAID_KEY

    # Mock the request app state which is now required early in pipe()
    mock_request = MagicMock()
    mock_request.app.state._state = {
        'gemini_model_config': {
            model_id: {'pricing': {'free_tier': True}},
        },
        'gemini_dummy_event_emitter': EventEmitter(None),
    }

    def mock_toggle_side_effect(filter_id, metadata):
        if filter_id == 'gemini_paid_api':
            return toggle_status
        return (False, False)

    with (
        patch.object(pipe, '_get_toggleable_feature_status', side_effect=mock_toggle_side_effect) as mock_toggle_status,
        patch.object(pipe, '_get_user_client', wraps=pipe._get_user_client),
        patch.object(pipe, '_check_companion_filter_version'),
        patch('plugins.pipes.gemini_manifold._resolve_options', return_value=pipe.valves),
    ):
        try:
            # We expect this to get quite far now with the fixed metadata
            await pipe.pipe(
                body={'model': model_id, 'messages': []},
                __user__={'email': 'test@test.com'},
                __request__=mock_request,
                __metadata__=__metadata__,
            )
        except Exception:
            # Still catching exceptions as we aren't mocking the full builder/network stack
            pass

        assert mock_toggle_status.called
        args, _ = mock_toggle_status.call_args
        assert args[0] == 'gemini_paid_api'
        assert args[1]['model']['id'] == model_id

        # Assert the genai Client was initialized with the correct key
        MockedGenAIClientConstructor.assert_called()
        # Find the call that matches our expected key
        api_keys_used = [call.kwargs.get('api_key') for call in MockedGenAIClientConstructor.call_args_list]
        assert expected_api_key in api_keys_used

    Pipe._get_or_create_genai_client.cache_clear()


# endregion Test Toggleable Paid API Filter


# region Test _get_genai_models
# TODO: Add tests for _get_genai_models
# endregion Test _get_genai_models


# region Test GeminiContentBuilder
@pytest.mark.asyncio
async def test_builder_build_contents_simple_user_text(pipe_instance_fixture):
    """
    Tests conversion of a simple user text message into genai.types.Content.
    """
    # Reset mocks for test isolation
    mock_chats_module.reset_mock()
    mock_misc_module.reset_mock()

    pipe_instance, _ = pipe_instance_fixture
    messages_body = [{'role': 'user', 'content': 'Hello!'}]
    mock_event_emitter = MagicMock(spec=EventEmitter)
    mock_event_emitter.start_time = 1234567890.0  # Mock the required start_time
    mock_user_data = {
        'id': 'test_user_id',
        'email': 'test@example.com',
        'name': 'Test User',
        'role': 'user',
    }
    # Create a mock for the new dependency
    mock_files_api_manager = MagicMock()

    # The builder fetches chat history, mock it to return None for this test
    mock_chats_module.Chats.get_chat_by_id_and_user_id.return_value = None
    # The builder uses pop_system_message, mock its behavior
    mock_misc_module.pop_system_message.return_value = (None, messages_body)

    builder = GeminiContentBuilder(
        messages_body=messages_body,  # type: ignore
        metadata_body={'chat_id': 'test_chat_id'},  # type: ignore
        user_data=mock_user_data,  # type: ignore
        event_emitter=mock_event_emitter,
        options=pipe_instance.valves,
        files_api_manager=mock_files_api_manager,  # Pass the new mock
    )

    with patch('plugins.pipes.gemini_manifold.types.Part.from_text') as mock_part_from_text:
        # The mock Part object needs a 'text' attribute for the new check in `build_contents`.
        mock_text_part = MagicMock(spec=gemini_types.Part)
        mock_text_part.text = 'Hello!'
        mock_part_from_text.return_value = mock_text_part

        contents = await builder.build_contents()

        mock_misc_module.pop_system_message.assert_called_once_with(messages_body)
        mock_part_from_text.assert_called_once_with(text='Hello!')
        assert len(contents) == 1
        content_item = contents[0]
        assert content_item.role == 'user'
        assert content_item.parts is not None
        assert len(content_item.parts) == 1
        assert content_item.parts[0] == mock_text_part
        # A warning toast is emitted when messages_db is not found
        # The call uses positional arguments (msg, toastType), so we match that here.
        mock_event_emitter.emit_toast.assert_called_once_with(ANY, 'warning')


@pytest.mark.asyncio
async def test_builder_build_contents_youtube_link_mixed_with_text(
    pipe_instance_fixture,
):
    """
    Tests that a user message with text and a YouTube URL is correctly
    parsed into interleaved text and file_data parts.
    """
    # Reset mocks for test isolation
    mock_chats_module.reset_mock()
    mock_misc_module.reset_mock()

    pipe_instance, _ = pipe_instance_fixture
    # Ensure we test the non-Vertex AI path for file_data creation
    pipe_instance.valves.USE_VERTEX_AI = False

    # Arrange: Inputs
    youtube_url = 'https://www.youtube.com/watch?v=kpwNjdEPz7E'
    text_before_raw = 'Look at this: '
    text_after_raw = " it's great!"
    text_before_stripped = text_before_raw.strip()
    text_after_stripped = text_after_raw.strip()
    user_content_string = f'{text_before_raw}{youtube_url}{text_after_raw}'
    messages_body = [{'role': 'user', 'content': user_content_string}]
    mock_event_emitter = MagicMock(spec=EventEmitter)
    mock_event_emitter.start_time = 1234567890.0  # Mock the required start_time
    mock_user_data = {
        'id': 'test_user_id',
        'email': 'test@example.com',
        'name': 'Test User',
        'role': 'user',
    }
    # Create a mock for the new dependency
    mock_files_api_manager = MagicMock()

    # Mock DB and system prompt extraction
    mock_chats_module.Chats.get_chat_by_id_and_user_id.return_value = None
    mock_misc_module.pop_system_message.return_value = (None, messages_body)

    builder = GeminiContentBuilder(
        messages_body=messages_body,  # type: ignore
        metadata_body={'chat_id': 'test_chat_id'},  # type: ignore
        user_data=mock_user_data,  # type: ignore
        event_emitter=mock_event_emitter,
        options=pipe_instance.valves,
        files_api_manager=mock_files_api_manager,  # Pass the new mock
    )

    # Mock part objects need 'text' attribute for new checks
    mock_text_part_before_obj = MagicMock(spec=gemini_types.Part, name='TextPartBefore')
    mock_text_part_before_obj.text = text_before_stripped
    mock_text_part_after_obj = MagicMock(spec=gemini_types.Part, name='TextPartAfter')
    mock_text_part_after_obj.text = text_after_stripped

    with patch('plugins.pipes.gemini_manifold.types.Part.from_text') as mock_part_from_text:

        def from_text_side_effect(text):
            if text == text_before_stripped:
                return mock_text_part_before_obj
            if text == text_after_stripped:
                return mock_text_part_after_obj
            generic_mock = MagicMock(spec=gemini_types.Part, name=f'GenericTextPart_{text[:10]}')
            generic_mock.text = text
            return generic_mock

        mock_part_from_text.side_effect = from_text_side_effect

        # Act
        contents = await builder.build_contents()

        # Assert
        assert len(contents) == 1
        content_item = contents[0]
        assert content_item.role == 'user'
        assert content_item.parts is not None
        assert len(content_item.parts) == 3

        # Assertions for correct part segmentation and ordering
        assert mock_part_from_text.call_count == 2
        expected_calls = [
            call(text=text_before_stripped),
            call(text=text_after_stripped),
        ]
        mock_part_from_text.assert_has_calls(expected_calls, any_order=True)

        # Part 1: Text before the YouTube link
        assert content_item.parts[0] is mock_text_part_before_obj

        # Part 2: The YouTube link
        youtube_part = content_item.parts[1]
        assert isinstance(youtube_part, gemini_types.Part)
        assert hasattr(youtube_part, 'file_data')
        assert youtube_part.file_data is not None
        assert youtube_part.file_data.file_uri == youtube_url
        # A real file part should have a falsy .text attribute
        assert not youtube_part.text

        # Part 3: Text after the YouTube link
        assert content_item.parts[2] is mock_text_part_after_obj

        # A warning toast is emitted when messages_db is not found
        # The call uses positional arguments (msg, toastType), so we match that here.
        mock_event_emitter.emit_toast.assert_called_once_with(ANY, 'warning')


@pytest.mark.asyncio
async def test_builder_build_contents_user_text_with_pdf(pipe_instance_fixture):
    """
    Tests conversion of a user message with text and an attached PDF file.
    """
    # Reset mocks for test isolation
    mock_chats_module.reset_mock()
    mock_misc_module.reset_mock()

    pipe_instance, _ = pipe_instance_fixture

    # Arrange: Inputs
    user_text_content = 'Please analyze this PDF.'
    pdf_file_id = 'test-pdf-id-001'
    fake_pdf_bytes = b'%PDF-1.4 fake content...'
    pdf_mime_type = 'application/pdf'
    messages_body = [{'role': 'user', 'content': user_text_content}]
    mock_event_emitter = MagicMock(spec=EventEmitter)
    mock_event_emitter.start_time = 1234567890.0  # Mock the required start_time
    mock_user_data = {
        'id': 'test_user_id',
        'email': 'test@example.com',
        'name': 'Test User',
        'role': 'user',
    }

    # Mock the chat object returned by the DB
    mock_chat_from_db = MagicMock()
    mock_chat_from_db.chat = {
        'history': {
            'currentId': 'f72886c4-5420-46ce-bb0b-b95286835d51',
            'messages': {
                'f72886c4-5420-46ce-bb0b-b95286835d51': {
                    'id': '742262d1-ea16-41c5-9cf4-2e07006decf1',
                    'parentId': None,
                    'role': 'user',
                    'content': user_text_content,
                    'files': [{'id': pdf_file_id, 'type': 'file'}],
                },
            },
        }
    }

    # Mock the DB call and system prompt extraction
    mock_chats_module.Chats.get_chat_by_id_and_user_id.return_value = mock_chat_from_db
    mock_misc_module.pop_system_message.return_value = (None, messages_body)

    # Create a mock for the new dependency and its methods
    mock_files_api_manager = AsyncMock()
    mock_files_api_manager.client.vertexai = False
    mock_gemini_file = MagicMock()
    mock_gemini_file.uri = 'gs://fake-bucket/fake-file.pdf'
    mock_gemini_file.mime_type = pdf_mime_type
    mock_files_api_manager.get_or_upload_file.return_value = mock_gemini_file

    builder = GeminiContentBuilder(
        messages_body=messages_body,  # type: ignore
        metadata_body={
            'chat_id': 'test_chat_id',
            'features': {'upload_documents': True},  # type: ignore
        },
        user_data=mock_user_data,  # type: ignore
        event_emitter=mock_event_emitter,
        options=pipe_instance.valves,
        files_api_manager=mock_files_api_manager,
    )

    # REMOVED: No longer need to create a mock Part object for text.
    # mock_text_part_obj = MagicMock(spec=gemini_types.Part, name="TextPart")

    # Patch _get_file_data to be async.
    # REMOVED: The patch for `types.Part.from_text` is removed to let the real method run.
    with patch(
        'plugins.pipes.gemini_manifold.GeminiContentBuilder._get_file_data',
        new_callable=AsyncMock,
        return_value=(fake_pdf_bytes, pdf_mime_type),
    ) as mock_get_file_data:
        # Act
        contents = await builder.build_contents()

        # Assert
        mock_chats_module.Chats.get_chat_by_id_and_user_id.assert_called_once_with(
            id='test_chat_id', user_id='test_user_id'
        )
        mock_get_file_data.assert_awaited_once_with(pdf_file_id)

        mock_files_api_manager.get_or_upload_file.assert_awaited_once_with(
            file_bytes=fake_pdf_bytes,
            mime_type=pdf_mime_type,
            owui_file_id=pdf_file_id,
            status_queue=ANY,
        )

        # This assertion is no longer needed as we are not mocking `from_text`
        # mock_part_from_text.assert_called_once_with(text=user_text_content)

        assert len(contents) == 1
        user_content_obj = contents[0]
        assert user_content_obj.role == 'user'
        assert user_content_obj.parts is not None
        assert len(user_content_obj.parts) == 2

        # Assert the PDF part was created correctly
        pdf_part = user_content_obj.parts[0]
        assert isinstance(pdf_part, gemini_types.Part)
        assert pdf_part.file_data is not None
        assert pdf_part.file_data.file_uri == mock_gemini_file.uri
        assert pdf_part.file_data.mime_type == mock_gemini_file.mime_type

        # CHANGED: Assert the text part by inspecting its properties, not its identity
        text_part = user_content_obj.parts[1]
        assert isinstance(text_part, gemini_types.Part)
        assert text_part.text == user_text_content

        mock_event_emitter.assert_not_called()


# endregion Test GeminiContentBuilder


# region Test companion filter `_resolve_options`
@pytest.fixture
def companion_filter_fixture():
    """Instantiates the companion filter once for option-resolution tests."""
    return Filter()


def test_companion_resolve_admin_defaults_only(companion_filter_fixture):
    """`body=None` and no user valves resolve to plain admin valve defaults."""
    f = companion_filter_fixture
    resolved = _companion_resolve_options(f.valves, None, None)

    assert isinstance(resolved, ResolvedOptions)
    assert resolved.model_dump() == f.valves.model_dump()
    assert resolved.get_custom_params() == {}


def test_companion_resolve_user_valves_override(companion_filter_fixture):
    """User valves (pydantic instance) override admin defaults."""
    f = companion_filter_fixture
    user_valves = f.UserValves(URL_RESOLVE_TIMEOUT=99)
    resolved = _companion_resolve_options(f.valves, user_valves, None)

    assert resolved.URL_RESOLVE_TIMEOUT == 99
    assert resolved.USE_PERMISSIVE_SAFETY == f.valves.USE_PERMISSIVE_SAFETY


def test_companion_resolve_body_key_wins_over_valves(companion_filter_fixture):
    """Body keys beat admin valves and user valves, case-insensitively."""
    f = companion_filter_fixture
    user_valves = f.UserValves(URL_RESOLVE_TIMEOUT=99)
    resolved = _companion_resolve_options(f.valves, user_valves, {'url_resolve_timeout': 123})

    assert resolved.URL_RESOLVE_TIMEOUT == 123


def test_companion_resolve_body_options_and_level_priority(companion_filter_fixture):
    """`body['options']` entries merge in, but body-level keys win."""
    f = companion_filter_fixture
    resolved = _companion_resolve_options(
        f.valves,
        None,
        {'URL_RESOLVE_TIMEOUT': 55, 'options': {'URL_RESOLVE_TIMEOUT': 77}},
    )

    assert resolved.URL_RESOLVE_TIMEOUT == 55


def test_companion_resolve_options_entry_used_without_body_key(
    companion_filter_fixture,
):
    """`body['options']` entries apply when the body-level key is absent."""
    f = companion_filter_fixture
    resolved = _companion_resolve_options(f.valves, None, {'options': {'URL_RESOLVE_TIMEOUT': 77}})

    assert resolved.URL_RESOLVE_TIMEOUT == 77


def test_companion_resolve_none_values_skipped(companion_filter_fixture):
    """`None` values from user valves and body are ignored."""
    f = companion_filter_fixture
    user_valves = f.UserValves(URL_RESOLVE_TIMEOUT=None, MODEL_CONFIG_PATH=None)
    resolved = _companion_resolve_options(
        f.valves,
        user_valves,
        {'url_resolve_timeout': None, 'model_config_path': None},
    )

    assert resolved.URL_RESOLVE_TIMEOUT == f.valves.URL_RESOLVE_TIMEOUT
    assert resolved.MODEL_CONFIG_PATH == f.valves.MODEL_CONFIG_PATH


def test_companion_resolve_empty_string_skipped(companion_filter_fixture):
    """Empty-string values from user valves and body are ignored."""
    f = companion_filter_fixture
    user_valves = f.UserValves(MODEL_CONFIG_PATH='')
    resolved = _companion_resolve_options(f.valves, user_valves, {'model_config_path': ''})

    assert resolved.MODEL_CONFIG_PATH == f.valves.MODEL_CONFIG_PATH


def test_companion_resolve_unknown_key_becomes_custom_param(
    companion_filter_fixture,
):
    """Unknown body keys are adopted as extras, valve fields stay excluded."""
    f = companion_filter_fixture
    resolved = _companion_resolve_options(f.valves, None, {'MY_CUSTOM_THING': 'hello', 'use_permissive_safety': True})

    assert resolved.USE_PERMISSIVE_SAFETY is True
    assert resolved.get_custom_params() == {'MY_CUSTOM_THING': 'hello'}


def test_companion_resolve_body_none_ignores_body(companion_filter_fixture):
    """`body=None` (outlet fallback) resolves from valves only."""
    f = companion_filter_fixture
    resolved = _companion_resolve_options(f.valves, None, None)

    assert resolved.model_dump() == f.valves.model_dump()


def test_companion_admin_only_fields_empty(companion_filter_fixture):
    """No admin-only fields exist today; pins the expected default state."""
    assert Filter.Valves.model_fields.keys() == _SharedValves.model_fields.keys()


# endregion Test companion filter `_resolve_options`


def test_companion_permissive_safety_settings():
    settings = {s.category: s.threshold for s in Filter._get_permissive_safety_settings()}
    harm, block = gemini_types.HarmCategory, gemini_types.HarmBlockThreshold
    assert settings == {
        harm.HARM_CATEGORY_HARASSMENT: block.OFF,
        harm.HARM_CATEGORY_HATE_SPEECH: block.OFF,
        harm.HARM_CATEGORY_SEXUALLY_EXPLICIT: block.OFF,
        harm.HARM_CATEGORY_DANGEROUS_CONTENT: block.OFF,
        harm.HARM_CATEGORY_CIVIC_INTEGRITY: block.BLOCK_NONE,
    }


@pytest.mark.asyncio
async def test_companion_emits_image_search_sources_without_supports(companion_filter_fixture):
    """Image search sources link to the page containing the image, even when the response has no supports."""
    f = companion_filter_fixture
    emitter = MagicMock()
    chunks = [
        gemini_types.GroundingChunk(
            image=gemini_types.GroundingChunkImage(
                source_uri='https://example.com/butterflies',
                image_uri='https://example.com/img/timareta.jpg',
                title='Timareta butterflies',
                domain='example.com',
            )
        ),
        gemini_types.GroundingChunk(web=gemini_types.GroundingChunkWeb(uri='https://example.org/', title='org')),
    ]
    await f._resolve_and_emit_sources(grounding_chunks=chunks, supports=[], emitter=emitter, valves=f.valves)
    emitter.emit_sources.assert_called_once()
    source = emitter.emit_sources.call_args.args[0]
    assert [m['source'] for m in source['metadata']] == ['https://example.com/butterflies', 'https://example.org/']
    assert 'Image search result' in source['document'][0]


# region Test THINKING_CONFIG_RULES thinking levels


@pytest.mark.parametrize('level', ['MINIMAL', 'LOW', 'MEDIUM', 'HIGH', 'XHIGH', 'xhigh'])
def test_thinking_config_rules_accepts_every_sdk_level(level):
    """Every level name the SDK knows is accepted as a plain value and inside a regex rule."""
    assert Pipe.Valves(THINKING_CONFIG_RULES=level).THINKING_CONFIG_RULES == level
    rules = f'{{"gemini-4-hydrogen": "{level}"}}'
    assert Pipe.Valves(THINKING_CONFIG_RULES=rules).THINKING_CONFIG_RULES == rules
    assert level.upper() in gemini_types.ThinkingLevel.__members__


@pytest.mark.parametrize('rules', ['XXHIGH', '{"gemini-4-hydrogen": "XXHIGH"}'])
def test_thinking_config_rules_rejects_unknown_level(rules):
    with pytest.raises(ValueError):
        Pipe.Valves(THINKING_CONFIG_RULES=rules)


@pytest.mark.parametrize('rules', ['XHIGH', '{"gemini-4-hydrogen": "xhigh", ".*": "LOW"}'])
def test_resolve_thinking_config_xhigh(rules):
    """XHIGH resolves to a thinking level that maps onto the SDK enum."""
    budget, level = Pipe._resolve_thinking_config(rules, 'gemini-4-hydrogen')
    assert (budget, level) == (None, 'XHIGH')
    assert gemini_types.ThinkingConfig(thinking_level=gemini_types.ThinkingLevel[level]).thinking_level == 'XHIGH'


# endregion Test THINKING_CONFIG_RULES thinking levels


# region Test image generation config (Nano Banana 3)
_MODELS_YAML_PATH = Path(__file__).resolve().parents[1] / 'plugins' / 'pipes' / 'gemini_models.yaml'


@pytest.fixture(scope='module')
def models_yaml_config() -> dict:
    with _MODELS_YAML_PATH.open(encoding='utf-8') as f:
        return yaml.safe_load(f)


async def _build_config(pipe: Pipe, model_id: str, config: dict, body: dict | None = None, **option_overrides):
    """Runs Pipe._build_gen_content_config for `model_id` with toggle filters reported as unavailable."""
    options = PipeResolvedOptions(**{**pipe.valves.model_dump(), **option_overrides})
    metadata = {'canonical_model_id': model_id, 'features': {}}
    with patch.object(pipe, '_get_toggleable_feature_status', AsyncMock(return_value=(False, False))):
        return await pipe._build_gen_content_config(body or {}, metadata, options, config, MagicMock())  # type: ignore[arg-type]


def test_nano_banana_3_yaml_entry(models_yaml_config):
    entry = models_yaml_config['gemini-nano-banana-3']
    assert entry['capabilities']['image_generation'] is True
    image_cfg = entry['image_generation']
    assert image_cfg['resolutions'] == ['1K', '2K', '4K', '8K']
    assert image_cfg['background'] is True
    assert image_cfg['masked_editing'] is True
    assert entry['pricing']['image_output'][0]['price_per_million'] == 30.0


@pytest.mark.parametrize('value', ['transparent', ' Transparent ', 'TRANSPARENT'])
def test_image_background_option_is_case_insensitive(value):
    assert Pipe.Valves(IMAGE_BACKGROUND=value).IMAGE_BACKGROUND == 'TRANSPARENT'


def test_image_background_option_rejects_unknown_value():
    with pytest.raises(ValueError):
        Pipe.Valves(IMAGE_BACKGROUND='checkerboard')


def test_image_background_chat_param_resolves(pipe_instance_fixture):
    """A hand-typed chat param (`image_background: transparent`) reaches the resolved options."""
    pipe, _ = pipe_instance_fixture
    options = _resolve_options(pipe.valves, None, USER_EMAIL_REGULAR, {'image_background': 'transparent'}, {})  # type: ignore[arg-type]
    assert options.IMAGE_BACKGROUND == 'TRANSPARENT'


@pytest.mark.asyncio
async def test_nano_banana_3_config_sends_8k_and_background(pipe_instance_fixture, models_yaml_config):
    pipe, _ = pipe_instance_fixture
    conf = await _build_config(
        pipe,
        'gemini-nano-banana-3',
        models_yaml_config,
        body={'max_tokens': 1000},
        IMAGE_RESOLUTION='8K',
        IMAGE_BACKGROUND='TRANSPARENT',
    )
    assert conf.response_modalities == ['TEXT', 'IMAGE']
    assert conf.image_config is not None
    assert conf.image_config.image_size == '8K'
    assert conf.image_config.background == gemini_types.Background.TRANSPARENT
    # Image models never get max_output_tokens.
    assert conf.max_output_tokens is None


@pytest.mark.asyncio
async def test_background_not_sent_to_models_without_support(pipe_instance_fixture, models_yaml_config):
    pipe, _ = pipe_instance_fixture
    conf = await _build_config(
        pipe, 'gemini-nano-banana-2.1', models_yaml_config, IMAGE_RESOLUTION='2K', IMAGE_BACKGROUND='TRANSPARENT'
    )
    assert conf.image_config is not None
    assert conf.image_config.image_size == '2K'
    assert conf.image_config.background is None


@pytest.mark.asyncio
async def test_unset_aspect_ratio_does_not_warn(pipe_instance_fixture, models_yaml_config):
    pipe, _ = pipe_instance_fixture
    with patch('plugins.pipes.gemini_manifold._log_and_toast') as mock_toast:
        conf = await _build_config(pipe, 'gemini-nano-banana-3', models_yaml_config)
    mock_toast.assert_not_called()
    assert conf.image_config is None


@pytest.mark.asyncio
async def test_text_model_keeps_max_output_tokens(pipe_instance_fixture, models_yaml_config):
    pipe, _ = pipe_instance_fixture
    conf = await _build_config(
        pipe, 'gemini-4-neon', models_yaml_config, body={'max_tokens': 1000}, IMAGE_BACKGROUND='TRANSPARENT'
    )
    assert conf.max_output_tokens == 1000
    assert conf.response_modalities == ['TEXT']
    assert conf.image_config is None


@pytest.mark.parametrize(
    'is_image_model, resolution, expected',
    [
        (True, '8K', True),
        (True, '4K', True),
        (True, '2K', True),
        (True, '1K', False),
        (True, None, False),
        # IMAGE_RESOLUTION is global: it must not disable streaming for text models.
        (False, '4K', False),
    ],
)
def test_needs_non_streaming_call(is_image_model, resolution, expected):
    assert Pipe._needs_non_streaming_call(is_image_model, resolution) is expected


def test_image_tasks_always_use_non_streaming_call():
    assert Pipe._needs_non_streaming_call(True, None, 'UPSCALE') is True
    assert Pipe._needs_non_streaming_call(True, '1K', 'SVG_LAYERING') is True


async def _build_task_config(
    pipe: Pipe, model_id: str, config: dict, image_task: str | None, features: dict | None = None, **option_overrides
):
    """Like `_build_config`, with an image task and UI feature toggles. Returns the config and the toast mock."""
    options = PipeResolvedOptions(**{**pipe.valves.model_dump(), **option_overrides})
    metadata = {'canonical_model_id': model_id, 'features': features or {}}
    with (
        patch.object(pipe, '_get_toggleable_feature_status', AsyncMock(return_value=(False, False))),
        patch('plugins.pipes.gemini_manifold._log_and_toast') as mock_toast,
    ):
        conf = await pipe._build_gen_content_config({}, metadata, options, config, MagicMock(), image_task)  # type: ignore[arg-type]
    return conf, mock_toast


def test_gemini_4_helium_aliases_gemini_helium(models_yaml_config):
    helium = models_yaml_config['gemini-helium']
    assert models_yaml_config['gemini-4-helium'] == helium
    assert helium['capabilities']['thinking'] is True
    assert helium['pricing']['free_tier'] is True
    assert helium['pricing']['excluded_features'] == ['search_grounding', 'grounding_google_maps']


def test_image_model_thinking_levels_in_yaml(models_yaml_config):
    assert models_yaml_config['gemini-nano-banana-3']['thinking_levels'] == ['MINIMAL', 'MEDIUM', 'HIGH']
    assert models_yaml_config['gemini-nano-banana-2.1']['thinking_levels'] == ['MINIMAL', 'MEDIUM', 'HIGH']
    assert models_yaml_config['gemini-3.1-flash-image']['thinking_levels'] == ['MINIMAL', 'HIGH']
    assert models_yaml_config['gemini-3.1-flash-lite-image']['thinking_levels'] == ['MINIMAL', 'HIGH']


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'model_id, level, expected',
    [
        ('gemini-nano-banana-3', 'HIGH', 'HIGH'),
        ('gemini-nano-banana-3', 'LOW', None),
        ('gemini-nano-banana-3', 'XHIGH', None),
        ('gemini-3.1-flash-image', 'MEDIUM', None),
        # A level in the model's `thinking_levels` is kept.
        ('gemini-4-neon', 'LOW', 'LOW'),
        # gemini-helium has no version number in its id; it must still be treated as Gemini 3+.
        ('gemini-helium', 'MINIMAL', 'MINIMAL'),
        ('gemini-4-helium', 'XHIGH', 'XHIGH'),
    ],
)
async def test_unsupported_thinking_level_is_dropped(
    pipe_instance_fixture, models_yaml_config, model_id, level, expected
):
    pipe, _ = pipe_instance_fixture
    conf, mock_toast = await _build_task_config(pipe, model_id, models_yaml_config, None, THINKING_CONFIG_RULES=level)
    assert conf.thinking_config is not None
    assert conf.thinking_config.thinking_level == expected
    assert mock_toast.called is (expected is None)


def test_thinking_levels_lists_use_known_levels(models_yaml_config):
    for model_id, entry in models_yaml_config.items():
        levels = entry.get('thinking_levels')
        if levels is not None:
            assert levels, model_id
            assert set(levels) <= set(_THINKING_LEVELS), model_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'model_id, level, expected',
    [
        # The API rejects these levels with a 400 error (checked live on 2026-12-19), so the pipe must not send them.
        ('gemini-4-neon', 'MINIMAL', None),
        ('gemini-4-hydrogen', 'MINIMAL', None),
        ('gemini-4-carbon', 'XHIGH', None),
        ('gemini-4-argon', 'MINIMAL', None),
        ('gemini-3.8-flash', 'XHIGH', None),
        ('gemini-3.1-pro-preview', 'MINIMAL', None),
        ('gemini-3.6-flash', 'XHIGH', None),
        # Supported levels are still sent.
        ('gemini-4-neon', 'XHIGH', 'XHIGH'),
        ('gemini-4-argon', 'HIGH', 'HIGH'),
        ('gemini-3.6-flash', 'MINIMAL', 'MINIMAL'),
    ],
)
async def test_text_model_thinking_levels(pipe_instance_fixture, models_yaml_config, model_id, level, expected):
    pipe, _ = pipe_instance_fixture
    conf, mock_toast = await _build_task_config(pipe, model_id, models_yaml_config, None, THINKING_CONFIG_RULES=level)
    assert conf.thinking_config is not None
    assert conf.thinking_config.thinking_level == expected
    assert mock_toast.called is (expected is None)


def test_gemini_4_argon_aliases_carbon(models_yaml_config):
    carbon = models_yaml_config['gemini-4-carbon']
    assert models_yaml_config['gemini-4-argon'] == carbon
    # Introductory pricing ended on 2026-11-30.
    assert carbon['pricing']['input'][0]['price_per_million'] == 4.0
    assert carbon['pricing']['output'][0]['price_per_million'] == 20.0
    assert carbon['pricing']['caching'][0]['price_per_million'] == 0.2


@pytest.mark.parametrize(
    'model_id, served_by',
    [
        ('gemini-3.7-flash', 'gemini-3.8-flash'),
        ('gemini-3.5-flash', 'gemini-3.6-flash'),
        ('gemini-3.1-flash-lite-preview', 'gemini-3.1-flash-lite'),
        ('gemini-2.5-pro', 'gemini-3.8-flash'),
        ('gemini-2.5-flash', 'gemini-3.5-flash-lite'),
    ],
)
def test_rerouted_models_alias_the_model_that_serves_them(models_yaml_config, model_id, served_by):
    assert models_yaml_config[model_id] == models_yaml_config[served_by]


@pytest.mark.parametrize('model_id', ['gemini-2.0-flash', 'gemini-2.0-flash-lite', 'gemini-3-pro-preview'])
def test_shut_down_models_are_removed(models_yaml_config, model_id):
    assert model_id not in models_yaml_config


def test_gemini_3_8_flash_standard_pricing(models_yaml_config):
    pricing = models_yaml_config['gemini-3.8-flash']['pricing']
    assert pricing['input'][0]['price_per_million'] == 1.5
    assert pricing['output'][0]['price_per_million'] == 7.5
    assert pricing['caching'][0]['price_per_million'] == 0.15


@pytest.mark.parametrize('value', ['upscale', ' Upscale ', 'UPSCALE'])
def test_image_task_option_is_case_insensitive(value):
    assert Pipe.Valves(IMAGE_TASK=value).IMAGE_TASK == 'UPSCALE'


def test_resolve_image_task(models_yaml_config):
    nb3 = models_yaml_config['gemini-nano-banana-3']['image_generation']
    nb21 = models_yaml_config['gemini-nano-banana-2.1']['image_generation']
    emitter = MagicMock()
    with patch('plugins.pipes.gemini_manifold._log_and_toast') as mock_toast:
        assert Pipe._resolve_image_task('gemini-nano-banana-3', nb3, 'UPSCALE', emitter) == 'UPSCALE'
        assert Pipe._resolve_image_task('gemini-nano-banana-3', nb3, None, emitter) is None
        # Text models ignore the option quietly; image models without the task say so.
        assert Pipe._resolve_image_task('gemini-4-neon', {}, 'UPSCALE', emitter) is None
        mock_toast.assert_not_called()
        assert Pipe._resolve_image_task('gemini-nano-banana-2.1', nb21, 'SVG_LAYERING', emitter) is None
        mock_toast.assert_called_once()


@pytest.mark.asyncio
async def test_upscale_config(pipe_instance_fixture, models_yaml_config):
    """Upscaling sends only the task and size: no aspect ratio, background, thinking or tools."""
    pipe, _ = pipe_instance_fixture
    conf, mock_toast = await _build_task_config(
        pipe,
        'gemini-nano-banana-3',
        models_yaml_config,
        'UPSCALE',
        features={'google_search_tool': True},
        IMAGE_RESOLUTION='4K',
        IMAGE_ASPECT_RATIO='16:9',
        IMAGE_BACKGROUND='TRANSPARENT',
        THINKING_CONFIG_RULES='HIGH',
    )
    assert conf.image_config == gemini_types.ImageConfig(task='UPSCALE', image_size='4K')
    assert conf.response_modalities == ['IMAGE']
    assert conf.thinking_config is None
    assert not conf.tools
    mock_toast.assert_called_once()  # Search was requested but is turned off.


@pytest.mark.asyncio
async def test_upscale_config_ignores_unsupported_resolution(pipe_instance_fixture, models_yaml_config):
    pipe, _ = pipe_instance_fixture
    conf, _ = await _build_task_config(
        pipe, 'gemini-nano-banana-3', models_yaml_config, 'UPSCALE', IMAGE_RESOLUTION='1K'
    )
    assert conf.image_config == gemini_types.ImageConfig(task='UPSCALE')


@pytest.mark.asyncio
async def test_svg_layering_config(pipe_instance_fixture, models_yaml_config):
    pipe, _ = pipe_instance_fixture
    conf, _ = await _build_task_config(
        pipe,
        'gemini-nano-banana-3',
        models_yaml_config,
        'SVG_LAYERING',
        features={'google_search_tool': True},
        IMAGE_RESOLUTION='2K',
        IMAGE_ASPECT_RATIO='3:4',
    )
    assert conf.image_config is not None
    assert conf.image_config.task == gemini_types.ImageTask.SVG_LAYERING
    assert (conf.image_config.image_size, conf.image_config.aspect_ratio) == ('2K', '3:4')
    assert conf.response_modalities == ['TEXT', 'IMAGE']
    assert not conf.tools


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'model_id, image_search_option, expect_image_search',
    [
        ('gemini-nano-banana-3', True, True),
        ('gemini-3.1-flash-image', True, True),
        ('gemini-nano-banana-3', False, False),
        # Models that do not declare `image_generation.image_search` keep plain web search.
        ('gemini-3-pro-image', True, False),
        ('gemini-4-neon', True, False),
    ],
)
async def test_image_search_grounding_tool(
    pipe_instance_fixture, models_yaml_config, model_id, image_search_option, expect_image_search
):
    pipe, _ = pipe_instance_fixture
    conf, _ = await _build_task_config(
        pipe,
        model_id,
        models_yaml_config,
        None,
        features={'google_search_tool': True},
        IMAGE_SEARCH_GROUNDING=image_search_option,
    )
    assert conf.tools is not None
    search = conf.tools[0].google_search
    assert search is not None
    if expect_image_search:
        assert search.search_types == gemini_types.SearchTypes(
            web_search=gemini_types.WebSearch(), image_search=gemini_types.ImageSearch()
        )
    else:
        assert search.search_types is None


def _png_part(data: bytes = b'png', **kwargs) -> gemini_types.Part:
    return gemini_types.Part(inline_data=gemini_types.Blob(data=data, mime_type='image/png'), **kwargs)


def test_upscale_sends_only_the_attached_images():
    attached = _png_part(b'attached')
    contents = [
        gemini_types.Content(role='user', parts=[gemini_types.Part(text='make a cat')]),
        gemini_types.Content(role='model', parts=[_png_part(b'old', thought_signature=b'sig')]),
        gemini_types.Content(role='user', parts=[gemini_types.Part(text='upscale this'), attached]),
    ]
    sent, status = contents_for_image_task('UPSCALE', contents)
    assert sent == [gemini_types.Content(role='user', parts=[attached])]
    assert status == 'Upscaling 1 image attached'


def test_upscale_uses_the_images_of_the_latest_reply():
    """Without attachments, the final (non-thought) images of the latest reply with images are upscaled."""
    svg = gemini_types.Part(inline_data=gemini_types.Blob(data=b'<svg/>', mime_type='image/svg+xml'))
    contents = [
        gemini_types.Content(role='user', parts=[gemini_types.Part(text='two layers')]),
        gemini_types.Content(
            role='model',
            parts=[
                _png_part(b'thought', thought=True),
                gemini_types.Part(text='Here you go', thought_signature=b'sig-text'),
                _png_part(b'layer0', thought_signature=b'sig0'),
                _png_part(b'layer1', thought_signature=b'sig1'),
                svg,
            ],
        ),
        gemini_types.Content(role='user', parts=[gemini_types.Part(text='nice')]),
        gemini_types.Content(role='model', parts=[gemini_types.Part(text='Thanks!')]),
        gemini_types.Content(role='user', parts=[gemini_types.Part(text='upscale')]),
    ]
    sent, status = contents_for_image_task('UPSCALE', contents)
    # The images are sent as plain user parts, without the reply's thought signatures.
    assert sent == [gemini_types.Content(role='user', parts=[_png_part(b'layer0'), _png_part(b'layer1')])]
    assert status == 'Upscaling 2 images from an earlier reply'


def test_upscale_without_images_raises():
    contents = [gemini_types.Content(role='user', parts=[gemini_types.Part(text='upscale')])]
    with pytest.raises(ImageTaskError, match='needs an image'):
        contents_for_image_task('UPSCALE', contents)


def test_upscale_rejects_more_than_14_images():
    contents = [gemini_types.Content(role='user', parts=[_png_part() for _ in range(15)])]
    with pytest.raises(ImageTaskError, match='at most 14'):
        contents_for_image_task('UPSCALE', contents)


def test_svg_layering_sends_only_the_latest_message():
    latest = gemini_types.Content(role='user', parts=[gemini_types.Part(text='a jazz poster')])
    contents = [
        gemini_types.Content(role='user', parts=[gemini_types.Part(text='hi')]),
        gemini_types.Content(role='model', parts=[gemini_types.Part(text='hello')]),
        latest,
    ]
    sent, _ = contents_for_image_task('SVG_LAYERING', contents)
    assert sent == [latest]


@pytest.mark.asyncio
async def test_svg_output_is_offered_as_a_download(pipe_instance_fixture):
    pipe, _ = pipe_instance_fixture
    url = '/api/v1/files/abc/content'
    with patch.object(pipe, '_upload_image', AsyncMock(return_value=url)):
        svg_md, _ = await pipe._process_image_part(
            gemini_types.Blob(data=b'<svg/>', mime_type='image/svg+xml'),
            {},
            MagicMock(),  # type: ignore[arg-type]
        )
        png_md, _ = await pipe._process_image_part(
            gemini_types.Blob(data=b'png', mime_type='image/png'),
            {},
            MagicMock(),  # type: ignore[arg-type]
        )
    assert f'[Download the layered SVG]({url})' in svg_md
    assert not svg_md.lstrip().startswith('!')
    assert png_md == f'![Generated Image]({url})'


# endregion Test image generation config (Nano Banana 3)


# region Test masked editing (Nano Banana 3)
def _encode(img: Image.Image, fmt: str = 'PNG', **save_kwargs) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format=fmt, **save_kwargs)
    return buffer.getvalue()


def _photo(size: tuple[int, int]) -> Image.Image:
    """A noisy RGB image: plenty of mid-gray pixels, so it never looks like a mask."""
    return Image.effect_noise(size, 64).convert('RGB')


def _mask(size: tuple[int, int], box: tuple[int, int, int, int] | None = (10, 10, 100, 100)) -> Image.Image:
    img = Image.new('L', size, 0)
    if box:
        img.paste(255, box)
    return img


def _image(key: str, name: str | None, data: bytes, mime_type: str = 'image/png') -> ImageInput:
    return ImageInput(key, name, f"'{name or key}'", data, mime_type)


def _decode(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


@pytest.mark.parametrize(
    'name, expected',
    [
        ('mask.png', True),
        ('photo_mask.png', True),
        ('Mask-2.PNG', True),
        ('inpaint masks.png', True),
        ('photo.mask.png', True),
        ('masked_photo.png', False),
        ('damask.png', False),
        ('photo.png', False),
        (None, False),
    ],
)
def test_is_mask_name(name, expected):
    assert MaskedEditPreparer.is_mask_name(name) is expected


def test_prepare_passes_base_through_and_binarizes_mask():
    base_bytes = _encode(_photo((1000, 800)), 'JPEG')
    # A soft-edged mask exported at half size: it is scaled up and made strictly binary.
    soft_mask = _mask((500, 400), (50, 50, 200, 200)).resize((250, 200)).resize((500, 400), Image.Resampling.BILINEAR)
    prepared = MaskedEditPreparer.prepare(
        _image('b', 'photo.jpg', base_bytes, 'image/jpeg'), _image('m', 'mask.png', _encode(soft_mask))
    )
    assert prepared.base_data == base_bytes  # Within limits and not rotated: sent untouched.
    assert prepared.base_mime_type == 'image/jpeg'
    assert prepared.size == prepared.original_size == (1000, 800)
    mask = _decode(prepared.mask_data)
    assert mask.format == 'PNG'
    assert mask.size == (1000, 800)
    assert set(mask.getdata()) == {0, 255}


def test_prepare_treats_transparent_mask_pixels_as_kept():
    """White strokes on a transparent layer: only the strokes are editable."""
    rgba = Image.new('RGBA', (600, 600), (255, 255, 255, 0))
    rgba.paste((255, 255, 255, 255), (0, 0, 60, 60))
    prepared = MaskedEditPreparer.prepare(
        _image('b', 'photo.png', _encode(_photo((600, 600)))), _image('m', 'mask.png', _encode(rgba))
    )
    mask = _decode(prepared.mask_data)
    assert mask.getpixel((5, 5)) == 255
    assert mask.getpixel((300, 300)) == 0


@pytest.mark.parametrize(
    'base_size, expected_size',
    [
        ((3000, 3000), (2048, 2048)),  # Over the 2K pixel budget.
        ((300, 200), (768, 512)),  # Under the 512px minimum side.
    ],
)
def test_prepare_scales_base_and_mask_into_limits(base_size, expected_size):
    prepared = MaskedEditPreparer.prepare(
        _image('b', 'photo.jpg', _encode(_photo(base_size), 'JPEG'), 'image/jpeg'),
        _image('m', 'mask.png', _encode(_mask(base_size, (0, 0, 150, 150)))),
    )
    assert prepared.original_size == base_size
    assert prepared.size == expected_size
    assert _decode(prepared.base_data).size == expected_size
    assert prepared.base_mime_type == 'image/jpeg'
    assert _decode(prepared.mask_data).size == expected_size


def test_prepare_applies_exif_orientation_to_base():
    exif = Image.Exif()
    exif[0x0112] = 6  # Rotated 90 degrees: stored 800x600, displayed 600x800.
    base_bytes = _encode(_photo((800, 600)), 'JPEG', exif=exif)
    prepared = MaskedEditPreparer.prepare(
        _image('b', 'camera.jpg', base_bytes, 'image/jpeg'), _image('m', 'mask.png', _encode(_mask((600, 800))))
    )
    assert prepared.size == (600, 800)
    base = _decode(prepared.base_data)
    assert base.size == (600, 800)
    assert base.getexif().get(0x0112) is None  # Re-encoded upright, so the server cannot rotate it again.


@pytest.mark.parametrize(
    'base_size, mask, error',
    [
        ((800, 600), _mask((800, 600), None), 'no white area'),
        ((800, 600), _mask((600, 600)), 'same size'),
        ((4500, 500), _mask((4500, 500)), '8:1'),
    ],
)
def test_prepare_rejects_unusable_masks(base_size, mask, error):
    with pytest.raises(MaskedEditError, match=error):
        MaskedEditPreparer.prepare(
            _image('b', 'photo.png', _encode(_photo(base_size))), _image('m', 'mask.png', _encode(mask))
        )


def test_find_plan_named_mask_with_one_other_image():
    photo = _image('p', 'photo.png', _encode(_photo((800, 600))))
    mask = _image('m', 'mask.png', _encode(_mask((800, 600))))
    assert MaskedEditPreparer.find_plan([mask, photo]) == MaskedEditPlan(mask=mask, base=photo, explicit=True)


def test_find_plan_named_mask_alone_has_no_base():
    mask = _image('m', 'mask.png', _encode(_mask((800, 600))))
    assert MaskedEditPreparer.find_plan([mask]) == MaskedEditPlan(mask=mask, base=None, explicit=True)


def test_find_plan_named_mask_picks_base_with_matching_shape():
    square = _image('s', 'square.png', _encode(_photo((700, 700))))
    wide = _image('w', 'wide.png', _encode(_photo((1600, 1200))))
    mask = _image('m', 'mask.png', _encode(_mask((800, 600))))
    plan = MaskedEditPreparer.find_plan([square, mask, wide])
    assert plan is not None and plan.base == wide


def test_find_plan_named_mask_without_matching_base_raises():
    images = [
        _image('a', 'a.png', _encode(_photo((700, 700)))),
        _image('b', 'b.png', _encode(_photo((700, 700)))),
        _image('m', 'mask.png', _encode(_mask((800, 600)))),
    ]
    with pytest.raises(MaskedEditError, match='same shape'):
        MaskedEditPreparer.find_plan(images)


def test_find_plan_rejects_two_named_masks():
    masks = [_image(key, f'{key}_mask.png', _encode(_mask((800, 600)))) for key in ('a', 'b')]
    with pytest.raises(MaskedEditError, match='Only one mask'):
        MaskedEditPreparer.find_plan(masks)


def test_find_plan_recognizes_unnamed_mask_from_pixels():
    photo = _image('p', None, _encode(_photo((800, 600))))
    mask = _image('m', None, _encode(_mask((800, 600))))
    assert MaskedEditPreparer.find_plan([photo, mask]) == MaskedEditPlan(mask=mask, base=photo, explicit=False)


@pytest.mark.parametrize(
    'images',
    [
        # Black and white, but a different size than the photo.
        [_encode(_photo((800, 600))), _encode(_mask((400, 300)))],
        # Two black-and-white images: ambiguous.
        [_encode(_photo((800, 600))), _encode(_mask((800, 600))), _encode(_mask((800, 600), (0, 0, 5, 5)))],
        # Only photos.
        [_encode(_photo((800, 600))), _encode(_photo((800, 600)))],
        # A single image.
        [_encode(_mask((800, 600)))],
    ],
)
def test_find_plan_ignores_unnamed_images_that_are_not_clearly_a_mask(images):
    assert MaskedEditPreparer.find_plan([_image(str(n), None, data) for n, data in enumerate(images)]) is None


def _masked_builder(pipe: Pipe, messages_body: list, chat_id: str = 'test_chat_id', masked_editing: bool = True):
    event_emitter = MagicMock(spec=EventEmitter)
    files_api_manager = AsyncMock()
    files_api_manager.client.vertexai = False
    mock_misc_module.pop_system_message.return_value = (None, messages_body)
    builder = GeminiContentBuilder(
        messages_body=messages_body,  # type: ignore
        metadata_body={'chat_id': chat_id, 'features': {}},  # type: ignore
        user_data={'id': 'test_user_id', 'email': 'test@example.com', 'name': 'Test User', 'role': 'user'},  # type: ignore
        event_emitter=event_emitter,
        options=pipe.valves,
        files_api_manager=files_api_manager,
        masked_editing=masked_editing,
    )
    return builder, event_emitter, files_api_manager


def _chat_with_messages(*messages: dict) -> MagicMock:
    """A DB chat whose history is `messages`, linked in order."""
    history, parent = {}, None
    for n, message in enumerate(messages):
        history[f'msg-{n}'] = {'id': f'msg-{n}', 'parentId': parent, **message}
        parent = f'msg-{n}'
    chat = MagicMock()
    chat.chat = {'history': {'currentId': parent, 'messages': history}}
    return chat


def _image_file(file_id: str, name: str) -> dict:
    return {'id': file_id, 'type': 'image', 'name': name, 'content_type': 'image/png'}


@pytest.mark.asyncio
async def test_builder_sends_named_mask_as_tagged_parts(pipe_instance_fixture):
    pipe, _ = pipe_instance_fixture
    file_data = {'photo-id': _encode(_photo((800, 600))), 'mask-id': _encode(_mask((800, 600)))}
    files = [_image_file('photo-id', 'photo.png'), _image_file('mask-id', 'mask.png')]
    messages_body = [{'role': 'user', 'content': 'Replace the masked area with a window.'}]
    mock_chats_module.Chats.get_chat_by_id_and_user_id.return_value = _chat_with_messages(
        {'role': 'user', 'content': messages_body[0]['content'], 'files': files}
    )
    builder, event_emitter, files_api_manager = _masked_builder(pipe, messages_body)

    with patch.object(
        GeminiContentBuilder,
        '_get_file_data',
        AsyncMock(side_effect=lambda file_id: (file_data[file_id], 'image/png')),
    ):
        contents = await builder.build_contents()

    parts = contents[0].parts
    assert [p.image_metadata.reference_type if p.image_metadata else None for p in parts] == [
        gemini_types.ImageReferenceType.BASE_IMAGE,
        gemini_types.ImageReferenceType.MASK,
        None,
    ]
    assert parts[0].inline_data.data == file_data['photo-id']
    assert parts[2].text == messages_body[0]['content']
    # The images are not also sent as plain attachments.
    files_api_manager.get_or_upload_file.assert_not_awaited()
    event_emitter.emit_toast.assert_called_once()
    assert event_emitter.emit_toast.call_args.args[1] == 'info'


@pytest.mark.asyncio
async def test_builder_stops_on_unusable_named_mask(pipe_instance_fixture):
    pipe, _ = pipe_instance_fixture
    file_data = {'photo-id': _encode(_photo((800, 600))), 'mask-id': _encode(_mask((800, 600), None))}
    files = [_image_file('photo-id', 'photo.png'), _image_file('mask-id', 'mask.png')]
    messages_body = [{'role': 'user', 'content': 'Edit it.'}]
    mock_chats_module.Chats.get_chat_by_id_and_user_id.return_value = _chat_with_messages(
        {'role': 'user', 'content': 'Edit it.', 'files': files}
    )
    builder, _, _ = _masked_builder(pipe, messages_body)

    with patch.object(
        GeminiContentBuilder,
        '_get_file_data',
        AsyncMock(side_effect=lambda file_id: (file_data[file_id], 'image/png')),
    ):
        with pytest.raises(MaskedEditError, match='no white area'):
            await builder.build_contents()


@pytest.mark.asyncio
async def test_builder_ignores_masks_for_models_without_masked_editing(pipe_instance_fixture):
    pipe, _ = pipe_instance_fixture
    files = [_image_file('photo-id', 'photo.png'), _image_file('mask-id', 'mask.png')]
    builder, _, _ = _masked_builder(pipe, [{'role': 'user', 'content': 'Edit it.'}], masked_editing=False)

    with patch.object(GeminiContentBuilder, '_get_file_data', AsyncMock()) as get_file_data:
        parts, consumed = await builder._prepare_masked_edit(0, files, None)  # type: ignore[arg-type]
    assert (parts, consumed) == ([], set())
    get_file_data.assert_not_awaited()


@pytest.mark.asyncio
async def test_builder_leaves_masks_out_of_earlier_messages(pipe_instance_fixture):
    pipe, _ = pipe_instance_fixture
    messages_body = [
        {'role': 'user', 'content': 'Edit it.'},
        {'role': 'assistant', 'content': 'Done.'},
        {'role': 'user', 'content': 'Now make it darker.'},
    ]
    builder, _, _ = _masked_builder(pipe, messages_body)
    files = [_image_file('photo-id', 'photo.png'), _image_file('mask-id', 'mask.png')]

    parts, consumed = await builder._prepare_masked_edit(0, files, None)  # type: ignore[arg-type]
    assert parts == []
    assert consumed == {'mask-id'}


@pytest.mark.asyncio
async def test_builder_recognizes_mask_in_temporary_chat(pipe_instance_fixture):
    """Temporary chats have no DB files or names: the mask is recognized from its pixels."""
    pipe, _ = pipe_instance_fixture

    def data_uri(data: bytes) -> str:
        return f'data:image/png;base64,{base64.b64encode(data).decode()}'

    photo = _encode(_photo((800, 600)))
    messages_body = [
        {
            'role': 'user',
            'content': [
                {'type': 'image_url', 'image_url': {'url': data_uri(photo)}},
                {'type': 'image_url', 'image_url': {'url': data_uri(_encode(_mask((800, 600))))}},
                {'type': 'text', 'text': 'Add a cat here.'},
            ],
        }
    ]
    builder, _, files_api_manager = _masked_builder(pipe, messages_body, chat_id='local:temp')

    contents = await builder.build_contents()

    parts = contents[0].parts
    assert parts[0].image_metadata.reference_type == gemini_types.ImageReferenceType.BASE_IMAGE
    assert parts[0].inline_data.data == photo
    assert parts[1].image_metadata.reference_type == gemini_types.ImageReferenceType.MASK
    assert [p.text for p in parts[2:]] == ['Add a cat here.']
    files_api_manager.get_or_upload_file.assert_not_awaited()


@pytest.mark.asyncio
async def test_builder_applies_lone_mask_to_latest_generated_image(pipe_instance_fixture):
    pipe, _ = pipe_instance_fixture
    builder, _, _ = _masked_builder(pipe, [{'role': 'user', 'content': 'Make the sky purple.'}])
    generated = _encode(_photo((1024, 768)), 'JPEG')
    contents = [
        gemini_types.Content(role='user', parts=[gemini_types.Part.from_text(text='A city at dusk.')]),
        gemini_types.Content(
            role='model',
            parts=[
                gemini_types.Part.from_text(text='Here it is.'),
                gemini_types.Part.from_bytes(data=generated, mime_type='image/jpeg'),
            ],
        ),
        gemini_types.Content(role='user', parts=[gemini_types.Part.from_text(text='Make the sky purple.')]),
    ]
    mask = _image('mask-id', 'mask.png', _encode(_mask((1024, 768))))

    await builder._apply_lone_mask(contents, mask)

    parts = contents[-1].parts
    assert parts[0].image_metadata.reference_type == gemini_types.ImageReferenceType.BASE_IMAGE
    assert parts[0].inline_data.data == generated
    assert parts[1].image_metadata.reference_type == gemini_types.ImageReferenceType.MASK
    assert parts[2].text == 'Make the sky purple.'


@pytest.mark.asyncio
async def test_builder_lone_mask_without_generated_image_raises(pipe_instance_fixture):
    pipe, _ = pipe_instance_fixture
    builder, _, _ = _masked_builder(pipe, [{'role': 'user', 'content': 'Edit.'}])
    contents = [gemini_types.Content(role='user', parts=[gemini_types.Part.from_text(text='Edit.')])]
    with pytest.raises(MaskedEditError, match='no image to apply it to'):
        await builder._apply_lone_mask(contents, _image('m', 'mask.png', _encode(_mask((800, 600)))))


# endregion Test masked editing (Nano Banana 3)


def teardown_module(module):
    """Cleans up sys.modules after tests in this file are done."""
    del sys.modules['open_webui.models.chats']
    del sys.modules['open_webui.models.files']
    del sys.modules['open_webui.models.functions']
    del sys.modules['open_webui.storage.provider']
    del sys.modules['open_webui.utils.misc']


# region Test request size (Files API offload)


def test_estimate_request_size_counts_inline_data_as_base64():
    small = [
        gemini_types.Content(role='user', parts=[gemini_types.Part.from_bytes(data=b'x' * 3, mime_type='image/png')])
    ]
    big = [
        gemini_types.Content(role='user', parts=[gemini_types.Part.from_bytes(data=b'x' * 300, mime_type='image/png')])
    ]
    assert estimate_request_size(big) - estimate_request_size(small) == 400 - 4
    assert estimate_request_size(small, 'system') - estimate_request_size(small) == len('system')


def _sized_history() -> tuple[list[gemini_types.Content], dict[str, gemini_types.Part]]:
    """A chat whose generated images are sent inline: one large, one small, plus a masked edit and an SVG."""
    parts = {
        'large': gemini_types.Part(
            inline_data=gemini_types.Blob(data=b'L' * 900, mime_type='image/png'), thought_signature=b'sig-large'
        ),
        'small': gemini_types.Part(inline_data=gemini_types.Blob(data=b's' * 300, mime_type='image/png')),
        'svg': gemini_types.Part(inline_data=gemini_types.Blob(data=b'<svg/>' * 60, mime_type='image/svg+xml')),
        'base': gemini_types.Part(
            inline_data=gemini_types.Blob(data=b'B' * 60, mime_type='image/png'),
            image_metadata=gemini_types.ImageMetadata(reference_type=gemini_types.ImageReferenceType.BASE_IMAGE),
        ),
    }
    contents = [
        gemini_types.Content(role='user', parts=[gemini_types.Part.from_text(text='Draw it.')]),
        gemini_types.Content(role='model', parts=[parts['small'], parts['svg'], parts['large']]),
        gemini_types.Content(role='user', parts=[parts['base'], gemini_types.Part.from_text(text='Edit it.')]),
    ]
    return contents, parts


@pytest.fixture
def small_request_limit(monkeypatch) -> int:
    """Scales the 100 MB limit down so that `_sized_history` fits once its large image (1200 bytes as base64) is
    replaced by a Files API reference (about 60 bytes), but not before. Returns the target size."""
    target = estimate_request_size(_sized_history()[0]) - 1200 + 100
    monkeypatch.setattr('plugins.pipes.gemini_manifold.INLINE_REQUEST_TARGET_BYTES', target)
    monkeypatch.setattr('plugins.pipes.gemini_manifold.INLINE_REQUEST_LIMIT_BYTES', target + 100)
    return target


@pytest.mark.asyncio
async def test_fit_request_size_sends_largest_files_via_files_api(pipe_instance_fixture, small_request_limit):
    pipe, _ = pipe_instance_fixture
    builder, event_emitter, files_api_manager = _masked_builder(pipe, [])
    files_api_manager.get_or_upload_file.return_value = gemini_types.File(uri='files/large', mime_type='image/png')
    contents, parts = _sized_history()
    assert estimate_request_size(contents) > small_request_limit + 100

    await builder.fit_request_size(contents)

    files_api_manager.get_or_upload_file.assert_awaited_once()
    assert files_api_manager.get_or_upload_file.await_args.kwargs['file_bytes'] == b'L' * 900
    large = parts['large']
    assert large.inline_data is None
    assert large.file_data == gemini_types.FileData(file_uri='files/large', mime_type='image/png')
    # Only the way the file is sent changes: the part keeps its thought signature and its place.
    assert large.thought_signature == b'sig-large'
    assert contents[1].parts[2] is large
    for name in ('small', 'svg', 'base'):
        assert parts[name].inline_data is not None
    assert estimate_request_size(contents) <= small_request_limit
    assert any('Files API' in c.args[0] for c in event_emitter.emit_status.call_args_list)
    event_emitter.emit_toast.assert_not_called()


@pytest.mark.asyncio
async def test_fit_request_size_leaves_small_requests_alone(pipe_instance_fixture):
    pipe, _ = pipe_instance_fixture
    builder, event_emitter, files_api_manager = _masked_builder(pipe, [])
    contents, parts = _sized_history()
    await builder.fit_request_size(contents)
    files_api_manager.get_or_upload_file.assert_not_awaited()
    assert parts['large'].inline_data is not None
    event_emitter.emit_toast.assert_not_called()


@pytest.mark.asyncio
async def test_fit_request_size_skips_vertex_ai(pipe_instance_fixture, small_request_limit):
    pipe, _ = pipe_instance_fixture
    builder, event_emitter, files_api_manager = _masked_builder(pipe, [])
    builder.vertexai = True
    contents, _ = _sized_history()
    await builder.fit_request_size(contents)
    files_api_manager.get_or_upload_file.assert_not_awaited()
    event_emitter.emit_toast.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('chat_id', 'use_files_api', 'reason'),
    [('test_chat_id', False, 'USE_FILES_API is off'), ('local:temp', True, 'temporary chats')],
)
async def test_fit_request_size_warns_without_files_api(
    pipe_instance_fixture, small_request_limit, chat_id, use_files_api, reason
):
    pipe, _ = pipe_instance_fixture
    builder, event_emitter, files_api_manager = _masked_builder(pipe, [], chat_id=chat_id)
    builder.options = builder.options.model_copy(update={'USE_FILES_API': use_files_api})
    contents, parts = _sized_history()

    await builder.fit_request_size(contents)

    files_api_manager.get_or_upload_file.assert_not_awaited()
    assert parts['large'].inline_data is not None
    event_emitter.emit_toast.assert_called_once()
    msg, level = event_emitter.emit_toast.call_args.args
    assert reason in msg and level == 'warning'


@pytest.mark.asyncio
async def test_fit_request_size_keeps_file_inline_when_upload_fails(pipe_instance_fixture, small_request_limit):
    pipe, _ = pipe_instance_fixture
    builder, event_emitter, files_api_manager = _masked_builder(pipe, [])
    files_api_manager.get_or_upload_file.side_effect = FilesAPIError('upload failed')
    contents, parts = _sized_history()

    await builder.fit_request_size(contents)

    assert parts['large'].inline_data is not None and parts['large'].file_data is None
    event_emitter.emit_toast.assert_called_once()
    assert event_emitter.emit_toast.call_args.args[1] == 'warning'


# endregion Test request size (Files API offload)


# region Test search suggestions
_RENDERED_SUGGESTIONS = (
    '<style>.chip { border: 1px solid; }</style>'
    '<div class="container"><svg class="logo-light"><path d="M0 0"/></svg><div class="carousel">'
    '<a class="chip" href="https://www.google.com/search?q=euro+2024&amp;client=app-vertex-grounding">euro 2024</a>\n'
    '<a class="chip" href="https://www.google.com/search?q=%22final%22+score+(2024)">&quot;final&quot; [score]</a>'
    '</div></div>'
)
_SUGGESTIONS_LINE = (
    'Google Search suggestions: '
    '[euro 2024](https://www.google.com/search?q=euro+2024&client=app-vertex-grounding)'
    ' · ["final" \\[score\\]](https://www.google.com/search?q=%22final%22+score+%282024%29)'
)


def _grounding_metadata(rendered_content: str | None, queries: list[str] | None = None):
    entry_point = None if rendered_content is None else gemini_types.SearchEntryPoint(rendered_content=rendered_content)
    return gemini_types.GroundingMetadata(web_search_queries=queries, search_entry_point=entry_point)


def test_search_suggestions_markdown_links_to_googles_results_pages():
    """Each of Google's suggestions becomes a link with Google's own text and URL."""
    assert search_suggestions_markdown(_grounding_metadata(_RENDERED_SUGGESTIONS, ['q'])) == _SUGGESTIONS_LINE


@pytest.mark.parametrize('rendered_content', [None, ''])
def test_search_suggestions_markdown_is_empty_without_suggestions(rendered_content):
    """Search queries alone are not suggestions: Google sends the suggestions only with grounded replies."""
    assert search_suggestions_markdown(_grounding_metadata(rendered_content, ['q'])) == ''


def test_search_suggestions_markdown_skips_links_to_other_sites():
    html = (
        '<a class="chip" href="https://example.com/search?q=a">a</a>'
        '<a class="chip" href="javascript:alert(1)">b</a>'
        '<a class="chip" href="https://www.google.com.evil.example/search?q=c">c</a>'
        '<a class="chip" href="https://www.google.com/search?q=d">d</a>'
    )
    line = search_suggestions_markdown(_grounding_metadata(html))
    assert line == 'Google Search suggestions: [d](https://www.google.com/search?q=d)'


def test_search_suggestions_markdown_falls_back_to_the_search_queries():
    """If Google changes the suggestions HTML so that no link is found, the queries are linked instead."""
    metadata = _grounding_metadata('<div>new format</div>', ['euro 2024 final', 'trophy & cup'])
    assert search_suggestions_markdown(metadata) == (
        'Google Search suggestions: [euro 2024 final](https://www.google.com/search?q=euro+2024+final)'
        ' · [trophy & cup](https://www.google.com/search?q=trophy+%26+cup)'
    )


async def _run_response_processor(pipe, chunks, metadata):
    """Runs the pipe's response processor over API response chunks and returns what it yields."""

    async def stream():
        for chunk in chunks:
            yield chunk

    mock_chats_module.Chats.upsert_message_to_chat_by_id_and_message_id = AsyncMock()
    with (
        patch.object(pipe, '_get_usage_data', return_value=None),
        patch.object(pipe, '_do_post_processing', new=AsyncMock()),
    ):
        return [item async for item in pipe._unified_response_processor(stream(), MagicMock(), MagicMock(), metadata)]


def _grounded_chunks():
    def chunk(text, grounding_metadata=None):
        content = gemini_types.Content(role='model', parts=[gemini_types.Part(text=text)])
        return gemini_types.GenerateContentResponse(
            candidates=[gemini_types.Candidate(content=content, grounding_metadata=grounding_metadata)]
        )

    return [chunk('The final was '), chunk('in Berlin.', _grounding_metadata(_RENDERED_SUGGESTIONS, ['q']))]


@pytest.mark.asyncio
async def test_search_suggestions_end_a_grounded_reply():
    """The suggestions are the last piece of the reply and part of `original_content`, but not of the stored parts.

    The stored parts are what goes back to the model. `original_content` is what the reply is compared with to tell
    whether the user edited it, so the suggestions must be in it.
    """
    yielded = await _run_response_processor(Pipe(), _grounded_chunks(), {'chat_id': 'c1', 'message_id': 'm1'})
    deltas = [item['choices'][0]['delta']['content'] for item in yielded if 'choices' in item]
    assert deltas == ['The final was ', 'in Berlin.', f'\n\n---\n{_SUGGESTIONS_LINE}']

    stored = mock_chats_module.Chats.upsert_message_to_chat_by_id_and_message_id.call_args.kwargs['message']
    assert stored['original_content'] == f'The final was in Berlin.\n\n---\n{_SUGGESTIONS_LINE}'
    assert [part['text'] for part in stored['gemini_parts']] == ['The final was ', 'in Berlin.']


@pytest.mark.asyncio
async def test_search_suggestions_are_not_added_to_task_replies():
    """Titles, tags and other Open WebUI tasks are not shown as replies."""
    metadata = {'chat_id': 'c1', 'message_id': 'm1', 'task': 'title_generation'}
    yielded = await _run_response_processor(Pipe(), _grounded_chunks(), metadata)
    deltas = [item['choices'][0]['delta']['content'] for item in yielded if 'choices' in item]
    assert deltas == ['The final was ', 'in Berlin.']


# endregion Test search suggestions
