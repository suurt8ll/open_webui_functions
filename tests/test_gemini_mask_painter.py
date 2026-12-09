import json
import shutil
import subprocess
from unittest.mock import AsyncMock

import pytest

from plugins.actions.gemini_mask_painter import MAX_IMAGES, Action, find_chat_images, painter_script


def _reply(*file_ids: str, text: str = 'Here you go.') -> dict:
    images = ' '.join(f'![Generated Image](/api/v1/files/{file_id}/content)' for file_id in file_ids)
    return {'role': 'assistant', 'content': f'{text}\n\n{images}'}


def test_clicked_reply_images_come_first_then_newest_to_oldest():
    messages = [
        {'role': 'user', 'content': 'Draw a cat.'},
        _reply('old-1', 'old-2'),
        {'role': 'user', 'content': 'Now a dog.'},
        _reply('new-1', 'old-1'),
    ]
    assert find_chat_images(messages) == [
        {'url': '/api/v1/files/new-1/content', 'label': 'This reply, image 1'},
        {'url': '/api/v1/files/old-1/content', 'label': 'This reply, image 2'},
        {'url': '/api/v1/files/old-2/content', 'label': 'An earlier message'},
    ]


def test_only_open_webui_file_links_are_used():
    """The painter loads images with the user's token, so links to other sites must be ignored."""
    messages = [
        {
            'role': 'assistant',
            'content': '![a](https://example.com/a.png) ![b](/api/v1/files/../../x/content) '
            '![c](//example.com/api/v1/files/abc/content) ![d](/api/v1/files/ok-id/content)',
        }
    ]
    assert [image['url'] for image in find_chat_images(messages)] == ['/api/v1/files/ok-id/content']


def test_text_parts_of_list_content_are_searched():
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': '![x](/api/v1/files/abc/content)'}]}]
    assert find_chat_images(messages) == [{'url': '/api/v1/files/abc/content', 'label': 'This reply'}]


def test_number_of_images_is_capped():
    messages = [_reply(*(f'id-{n}' for n in range(MAX_IMAGES + 5)))]
    assert len(find_chat_images(messages)) == MAX_IMAGES


def test_no_images():
    assert find_chat_images([{'role': 'assistant', 'content': 'No pictures here.'}, {'role': 'user'}]) == []


def test_painter_script_embeds_the_config_as_json():
    images = [{'url': '/api/v1/files/abc/content', 'label': 'This reply — “quoted”'}]
    script = painter_script(images)
    assert '__CONFIG__' not in script
    assert f'const CONFIG = {json.dumps({"images": images})};' in script
    # Non-ASCII is escaped, so the config is a plain JavaScript literal whatever the labels contain.
    assert '\\u201cquoted\\u201d' in script


@pytest.mark.skipif(shutil.which('node') is None, reason='node is not installed')
def test_painter_script_is_valid_javascript(tmp_path):
    """Open WebUI runs the script as the body of an async function."""
    path = tmp_path / 'painter.js'
    path.write_text(f'(async () => {{ {painter_script([])} }});', encoding='utf-8')
    result = subprocess.run(['node', '--check', str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.asyncio
async def test_action_opens_the_painter_with_the_chat_images():
    event_call = AsyncMock(return_value='opened')
    body = {'messages': [{'role': 'user', 'content': 'Draw.'}, _reply('img-1')]}
    await Action().action(body, __event_call__=event_call)
    event_call.assert_awaited_once()
    event = event_call.await_args.args[0]
    assert event['type'] == 'execute'
    assert '"/api/v1/files/img-1/content"' in event['data']['code']


@pytest.mark.asyncio
async def test_action_without_event_call_does_nothing():
    assert await Action().action({'messages': []}) is None


def test_icon_is_an_svg_data_uri():
    assert Action.icon_url.startswith('data:image/svg+xml;base64,')
