"""
title: Gemini Manifold google_genai
id: gemini_manifold_google_genai
description: Manifold for Gemini Developer API + Vertex AI. Uses the newer google-genai SDK; broad feature support.
author: suurt8ll
author_url: https://github.com/suurt8ll
funding_url: https://github.com/suurt8ll/open_webui_functions
license: MIT
version: 2.1.0
requirements: google-genai==3.8.0
"""

from __future__ import annotations

import asyncio
import base64
import copy
import datetime as dt
import difflib
import fnmatch
import html
import importlib.metadata
import io
import json
import math
import mimetypes
import re
import sys
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator
from functools import cache
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    NamedTuple,
    cast,
    get_args,
    get_origin,
)
from urllib.parse import parse_qs, quote_plus, urlparse

import aiofiles
import pydantic_core
import xxhash
from aiocache import cached
from aiocache.backends.memory import SimpleMemoryCache
from aiocache.base import BaseCache
from aiocache.serializers import NullSerializer
from fastapi import FastAPI, Request
from fastapi.datastructures import State
from loguru import logger
from PIL import Image, ImageOps
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    create_model,
    field_validator,
)

# I change these only when I make a release to avoid PR merge conflicts.
# If you are making a PR then please do not change these values.
VERSION = '2.1.0'
# This is the recommended version for the companion filter.
# Older versions might still work, but backward compatibility is not guaranteed
# during the development of this personal use plugin.
RECOMMENDED_COMPANION_VERSION = '2.1.0'


# Keys `title`, `id` and `description` in the frontmatter above are used for my own development purposes.
# They don't have any effect on the plugin's functionality.


# This is a helper function that provides a manifold for Google's Gemini Studio API and Vertex AI.
# Be sure to check out my GitHub repository for more information!
# Contributions, questions and suggestions are very welcome.


def _unload_stale_modules() -> None:
    """
    Open WebUI pip installs frontmatter `requirements` into the already running server, which can replace
    packages on disk while their old versions are still in `sys.modules`. Importing `google.genai` would then
    mix modules from both versions and fail, e.g. with `cannot import name 'OP_BINARY' from 'websockets.frames'`
    (`google-genai` requires `websockets<18`, so pip may downgrade it) or with
    `module 'google.genai.types' has no attribute ...` (`google-genai` itself got upgraded).
    Dropping the stale modules makes the import load a consistent set of modules from disk.
    Code that already imported the old modules (e.g. uvicorn) keeps its own references to them.
    """
    unloaded = False
    # Distribution name, package name and the module whose `__version__` tells which version is loaded.
    for distribution, package, version_module in (
        ('websockets', 'websockets', 'websockets'),
        ('google-genai', 'google.genai', 'google.genai.version'),
    ):
        loaded = sys.modules.get(version_module)
        if loaded is None:
            continue
        try:
            installed_version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
        if getattr(loaded, '__version__', None) == installed_version:
            continue
        for name in [n for n in sys.modules if n == package or n.startswith(f'{package}.')]:
            del sys.modules[name]
        # `from google import genai` would otherwise still return the old module set on the parent package.
        parent_name, _, child = package.rpartition('.')
        parent = sys.modules.get(parent_name)
        if parent is not None and hasattr(parent, child):
            delattr(parent, child)
        unloaded = True
    if unloaded:
        importlib.invalidate_caches()


# Must run before the `google.*` and `open_webui.*` imports below: those modules
# (or their transitive dependencies) may be stale in `sys.modules` after Open
# WebUI pip-installs this plugin's frontmatter `requirements` into the running
# server. See `_unload_stale_modules` above.
_unload_stale_modules()

# These imports are intentionally below `_unload_stale_modules()` (E402 exempted
# inline): the `google.*` modules must only be imported after the stale-module
# purge, and the `open_webui.*` imports can transitively import `google.*`
# themselves (e.g. the storage provider imports `google.cloud.storage`).
from google import genai  # noqa: E402
from google.api_core import exceptions  # noqa: E402
from google.cloud import storage  # noqa: E402
from google.genai import errors as genai_errors  # noqa: E402
from google.genai import types  # noqa: E402

from open_webui.models.chats import Chats  # noqa: E402
from open_webui.models.files import FileForm, Files  # noqa: E402
from open_webui.models.functions import Functions  # noqa: E402
from open_webui.storage.provider import Storage  # noqa: E402
from open_webui.utils.misc import pop_system_message  # noqa: E402

# This block is skipped at runtime.
if TYPE_CHECKING:
    from plugins.filters.gemini_manifold_companion import EventEmitter

    # Imports custom type definitions (TypedDicts) for static analysis purposes (mypy/pylance).
    from utils.manifold_types import (
        AssistantMessage,
        Body,
        ChatMessageTD,
        ChatObjectDataTD,
        Content,
        Features,
        FileAttachmentTD,
        ImageContent,
        Message,
        Metadata,
        ModelData,
        Source,
        TextContent,
        UserData,
        UserMessage,
    )

# Setting auditable=False avoids duplicate output for log levels that would be printed out by the main log.
log = logger.bind(auditable=False)


def _log_and_toast(
    event_emitter: EventEmitter,
    msg: str,
    level: Literal['info', 'warning', 'error'] = 'warning',
) -> None:
    """Logs `msg` at the caller's stack location and mirrors it to the front-end as a toast."""
    log.opt(depth=1).log(level.upper(), msg)
    event_emitter.emit_toast(msg, level)


# A mapping of finish reason names (str) to human-readable descriptions.
# This allows handling of reasons that may not be defined in the current SDK version.
FINISH_REASON_DESCRIPTIONS: Final[dict[str, str]] = {
    'FINISH_REASON_UNSPECIFIED': 'The reason for finishing is not specified.',
    'STOP': 'Natural stopping point or stop sequence reached.',
    'MAX_TOKENS': 'The maximum number of tokens was reached.',
    'SAFETY': 'The response was blocked due to safety concerns.',
    'RECITATION': 'The response was blocked due to potential recitation of copyrighted material.',
    'LANGUAGE': 'The response was stopped because of an unsupported language.',
    'OTHER': 'The response was stopped for an unspecified reason.',
    'BLOCKLIST': 'The response was blocked due to a word on a blocklist.',
    'PROHIBITED_CONTENT': 'The response was blocked for containing prohibited content.',
    'SPII': 'The response was blocked for containing sensitive personally identifiable information.',
    'MALFORMED_FUNCTION_CALL': 'The model generated an invalid function call.',
    'IMAGE_SAFETY': 'Generated image was blocked due to safety concerns.',
    'UNEXPECTED_TOOL_CALL': 'The model generated an invalid tool call.',
    'IMAGE_PROHIBITED_CONTENT': 'Generated image was blocked for containing prohibited content.',
    'NO_IMAGE': 'The model was expected to generate an image, but it did not.',
    'IMAGE_OTHER': (
        'Image generation stopped for other reasons, possibly related to safety or quality. '
        'Try a different image or prompt.'
    ),
}

# Finish reasons that are considered normal and do not require user notification.
NORMAL_REASONS: Final[set[types.FinishReason]] = {
    types.FinishReason.STOP,
    types.FinishReason.MAX_TOKENS,
}

# These tags will be "disabled" in the response, meaning that they will not be parsed by the backend.
SPECIAL_TAGS_TO_DISABLE: Final[list[str]] = [
    'details',
    'think',
    'thinking',
    'reason',
    'reasoning',
    'thought',
    'Thought',
    '|begin_of_thought|',
    'code_interpreter',
    '|begin_of_solution|',
]
ZWS = '\u200b'


class GenaiApiError(Exception):
    """Custom exception for errors during Genai API interactions."""

    pass


class FilesAPIError(Exception):
    """Custom exception for errors during Files API operations."""

    pass


class UploadStatusManager:
    """
    Manages and centralizes status updates for concurrent file uploads.

    This manager is self-configuring. It discovers the number of files that
    require an actual upload at runtime, only showing a status message to the
    user when network activity is necessary.

    The communication protocol uses tuples sent via an asyncio.Queue:
    - ('REGISTER_UPLOAD',): Sent by a worker when it determines an upload is needed.
    - ('COMPLETE_UPLOAD',): Sent by a worker when its upload is finished.
    - ('FINALIZE',): Sent by the orchestrator when all workers are done.
    """

    def __init__(
        self,
        event_emitter: EventEmitter,
    ):
        self.event_emitter = event_emitter
        self.queue = asyncio.Queue()
        self.total_uploads_expected = 0
        self.uploads_completed = 0
        self.finalize_received = False
        self.is_active = False

    async def run(self) -> None:
        """
        Runs the manager loop, listening for updates and emitting status to the UI.
        This should be started as a background task using asyncio.create_task().
        """
        while not (self.finalize_received and self.total_uploads_expected == self.uploads_completed):
            msg = await self.queue.get()
            msg_type = msg[0]

            if msg_type == 'REGISTER_UPLOAD':
                self.is_active = True
                self.total_uploads_expected += 1
                await self._emit_progress_update()
            elif msg_type == 'COMPLETE_UPLOAD':
                self.uploads_completed += 1
                await self._emit_progress_update()
            elif msg_type == 'FINALIZE':
                self.finalize_received = True

            self.queue.task_done()

        log.debug('UploadStatusManager finished its run.')

    async def _emit_progress_update(self) -> None:
        """Emits the current progress to the front-end if uploads are active."""
        if not self.is_active:
            return

        is_done = self.total_uploads_expected > 0 and self.uploads_completed == self.total_uploads_expected

        if is_done:
            message = f'Upload complete. {self.uploads_completed} file(s) processed.'
        else:
            # Show "Uploading 1 of N..."
            message = f'Uploading file {self.uploads_completed + 1} of {self.total_uploads_expected}...'

        self.event_emitter.emit_status(message, done=is_done, indent_level=1)


class FilesAPIManager:
    """
    Manages uploading, caching, and retrieving files using the Google Gemini Files API.

    This class provides a stateless and efficient way to handle files by using a fast,
    non-cryptographic hash (xxHash) of the file's content as the primary identifier.
    This enables content-addressable storage, preventing duplicate uploads of the
    same file. It uses a multi-tiered approach:

    1. Hot Path (In-Memory Caches): For instantly retrieving file objects and hashes
       for recently used files.
    2. Warm Path (Stateless GET): For quickly recovering file state after a server
       restart by using a deterministic name (derived from the content hash) and a
       single `get` API call.
    3. Cold Path (Upload): As a last resort, for uploading new files or re-uploading
       expired ones.
    """

    def __init__(
        self,
        client: genai.Client,
        file_cache: SimpleMemoryCache,
        id_hash_cache: SimpleMemoryCache,
        event_emitter: EventEmitter,
    ):
        """
        Initializes the FilesAPIManager.

        Args:
            client: An initialized `google.genai.Client` instance.
            file_cache: An aiocache instance for mapping `content_hash -> types.File`.
                        Must be configured with `aiocache.serializers.NullSerializer`.
            id_hash_cache: An aiocache instance for mapping `owui_file_id -> content_hash`.
                           This is an optimization to avoid re-hashing known files.
            event_emitter: An abstract class for emitting events to the front-end.
        """
        self.client = client
        self.file_cache = file_cache
        self.id_hash_cache = id_hash_cache
        self.event_emitter = event_emitter
        # A dictionary to manage locks for concurrent uploads.
        # The key is a composite of api_key_hash and content_hash.
        self.upload_locks: dict[str, asyncio.Lock] = {}
        self.api_key_hash = self._get_api_key_hash()

    def _get_api_key_hash(self) -> str:
        """
        Returns a hash of the API key for use in cache keys.

        Returns 'no_key' if the client is not using an API key (e.g., Vertex AI with ADC).
        """
        # The genai.Client object doesn't expose the API key directly.
        # It's stored in the internal _api_client.
        api_key = getattr(self.client._api_client, 'api_key', None)
        if not api_key:
            # This could happen if using Vertex AI with Application Default Credentials
            return 'no_key'
        return xxhash.xxh64(api_key.encode('utf-8')).hexdigest()

    def _get_file_cache_key(self, content_hash: str) -> str:
        """Gets the namespaced key for the file cache."""
        return f'{self.api_key_hash}:{content_hash}'

    def _get_lock_key(self, content_hash: str) -> str:
        """Gets the namespaced key for upload locks."""
        # Although the deterministic_name is content-based, the file's ownership
        # is tied to the API key (project). Locking per API key + content hash
        # allows concurrent uploads of the same file for different users.
        return f'{self.api_key_hash}:{content_hash}'

    async def get_or_upload_file(
        self,
        file_bytes: bytes,
        mime_type: str,
        *,
        owui_file_id: str | None = None,
        status_queue: asyncio.Queue | None = None,
    ) -> types.File:
        """
        The main public method to get a file, using caching, recovery, or uploading.

        This method uses a fast content hash (xxHash) as the primary key for all
        caching and remote API interactions to ensure deduplication and performance.
        It is safe from race conditions during concurrent uploads.

        Args:
            file_bytes: The raw byte content of the file. Required.
            mime_type: The MIME type of the file (e.g., 'image/png'). Required.
            owui_file_id: The unique ID of the file from Open WebUI, if available.
                      RECOMMENDED_COMPANION_VERSION    Used for logging and as a key for the hash cache optimization.
            status_queue: An optional asyncio.Queue to report upload lifecycle events.

        Returns:
            An `ACTIVE` `google.genai.types.File` object.

        Raises:
            FilesAPIError: If the file fails to upload or process.
        """
        # Step 1: Get the fast content hash, using the ID cache as an optimization if possible.
        content_hash = await self._get_content_hash(file_bytes, owui_file_id)

        # Step 2: The Hot Path (Check Local File Cache)
        # A cache hit means the file is valid and we can return immediately.
        file_cache_key = self._get_file_cache_key(content_hash)
        cached_file: types.File | None = await self.file_cache.get(file_cache_key)
        if cached_file:
            log_id = f'OWUI ID: {owui_file_id}' if owui_file_id else 'anonymous file'
            log.debug(f'Cache HIT for file hash {content_hash} ({log_id}). Returning immediately.')
            return cached_file

        # On cache miss, acquire a lock specific to this file's content to prevent race conditions.
        # dict.setdefault is atomic, ensuring only one lock is created per hash.
        lock_key = self._get_lock_key(content_hash)
        lock = self.upload_locks.setdefault(lock_key, asyncio.Lock())
        if lock.locked():
            log.debug(
                f'Lock for key {lock_key} is held by another task. This call will now wait for the lock to be released.'
            )

        async with lock:
            # Step 2.5: Double-Checked Locking
            # After acquiring the lock, check the cache again. Another task might have
            # completed the upload while we were waiting for the lock.
            cached_file = await self.file_cache.get(file_cache_key)
            if cached_file:
                log.debug(f'Cache HIT for file hash {content_hash} after acquiring lock. Returning.')
                return cached_file

            # Step 3: The Warm/Cold Path (On Cache Miss)
            # The file ID (name after "files/") must be <= 40 chars.
            # "owui-" (5) + hash (16) + "-" (1) + hash (16) = 38 chars.
            deterministic_name = f'files/owui-{self.api_key_hash}-{content_hash}'
            log.debug(
                f'Cache MISS for hash {content_hash}. Attempting stateless recovery with GET: {deterministic_name}'
            )

            try:
                # Attempt to get the file (Warm Path)
                file = await self.client.aio.files.get(name=deterministic_name)
                if not file.name:
                    raise FilesAPIError(f'Stateless recovery for {deterministic_name} returned a file without a name.')

                log.debug(f'Stateless recovery successful for {deterministic_name}. File exists on server.')
                active_file = await self._poll_for_active_state(file.name, owui_file_id)

                ttl_seconds = self._calculate_ttl(active_file.expiration_time)
                await self.file_cache.set(file_cache_key, active_file, ttl=ttl_seconds)

                return active_file
            except genai_errors.ClientError as e:
                # NOTE: The Gemini Files API returns 403 Forbidden when trying to GET
                # a file that either does not exist or belongs to another project.
                # We treat 403 as the "not found" signal for our warm path and
                # include 404 for forward compatibility.
                if e.code == 403 or e.code == 404:
                    log.info(
                        f'File {deterministic_name} not found on server (received {e.code}). Proceeding to upload.'
                    )
                    # Proceed to upload (Cold Path)
                    return await self._upload_and_process_file(
                        content_hash,
                        file_bytes,
                        mime_type,
                        deterministic_name,
                        owui_file_id,
                        status_queue,
                    )
                else:
                    log.exception(
                        f'An unhandled client error (code: {e.code}) occurred during stateless '
                        f'recovery for {deterministic_name}.'
                    )
                    self.event_emitter.emit_toast(
                        f'API error for file: {e.code}. Please check permissions.',
                        'error',
                    )
                    raise FilesAPIError(f'Failed to check file status for {deterministic_name}: {e}') from e
            except Exception as e:
                log.exception(f'An unexpected error occurred during stateless recovery for {deterministic_name}.')
                self.event_emitter.emit_toast(
                    'Unexpected error retrieving a file. Please try again.',
                    'error',
                )
                raise FilesAPIError(f'Failed to check file status for {deterministic_name}: {e}') from e
            finally:
                # Clean up the lock from the dictionary once processing is complete
                # for this hash, preventing memory growth over time.
                # This is safe because any future request for this hash will hit the cache.
                if lock_key in self.upload_locks:
                    del self.upload_locks[lock_key]

    async def _get_content_hash(self, file_bytes: bytes, owui_file_id: str | None) -> str:
        """
        Retrieves the file's content hash, using a cache for known IDs or computing it.

        This acts as a memoization layer for the hashing process, avoiding
        re-computation for files with a known Open WebUI ID. For anonymous files
        (owui_file_id=None), it will always compute the hash.
        """
        if owui_file_id:
            # First, check the ID-to-Hash cache for known files.
            # This cache is NOT namespaced by API key, as the mapping from
            # an OWUI file ID to its content hash is constant.
            cached_hash: str | None = await self.id_hash_cache.get(owui_file_id)
            if cached_hash:
                log.trace(f'Hash cache HIT for OWUI ID {owui_file_id}.')
                return cached_hash

        # If not in cache or if file is anonymous, compute the fast hash.
        log.trace(f'Hash cache MISS for OWUI ID {owui_file_id if owui_file_id else "N/A"}. Computing hash.')
        content_hash = xxhash.xxh64(file_bytes).hexdigest()

        # If there was an ID, store the newly computed hash for next time.
        if owui_file_id:
            await self.id_hash_cache.set(owui_file_id, content_hash)

        return content_hash

    def _calculate_ttl(self, expiration_time: dt.datetime | None) -> float | None:
        """Calculates the TTL in seconds from an expiration datetime."""
        if not expiration_time:
            return None

        now_utc = dt.datetime.now(dt.UTC)
        if expiration_time <= now_utc:
            return 0

        return (expiration_time - now_utc).total_seconds()

    async def _upload_and_process_file(
        self,
        content_hash: str,
        file_bytes: bytes,
        mime_type: str,
        deterministic_name: str,
        owui_file_id: str | None,
        status_queue: asyncio.Queue | None = None,
    ) -> types.File:
        """Handles the full upload and post-upload processing workflow."""

        # Register with the manager that an actual upload is starting.
        if status_queue:
            await status_queue.put(('REGISTER_UPLOAD',))

        log.info(f'Starting upload for {deterministic_name}...')

        try:
            file_io = io.BytesIO(file_bytes)
            upload_config = types.UploadFileConfig(name=deterministic_name, mime_type=mime_type)
            uploaded_file = await self.client.aio.files.upload(file=file_io, config=upload_config)
            if not uploaded_file.name:
                raise FilesAPIError(f'File upload for {deterministic_name} did not return a file name.')

            log.debug(f'{uploaded_file.name} uploaded.')
            log.trace('Uploaded file details:', payload=uploaded_file)

            # Check if the file is already active. If so, we can skip polling.
            if uploaded_file.state == types.FileState.ACTIVE:
                log.debug(f'File {uploaded_file.name} is already ACTIVE. Skipping poll.')
                active_file = uploaded_file
            else:
                # If not active, proceed with the original polling logic.
                log.debug(f'{uploaded_file.name} uploaded with state {uploaded_file.state}. Polling for ACTIVE state.')
                active_file = await self._poll_for_active_state(uploaded_file.name, owui_file_id)
                log.debug(f'File {active_file.name} is now ACTIVE.')

            # Calculate TTL and set in the main file cache using the content hash as the key.
            ttl_seconds = self._calculate_ttl(active_file.expiration_time)
            file_cache_key = self._get_file_cache_key(content_hash)
            await self.file_cache.set(file_cache_key, active_file, ttl=ttl_seconds)
            log.debug(f'Cached new file object for hash {content_hash} with TTL: {ttl_seconds}s.')

            return active_file
        except Exception as e:
            log.exception(f'File upload or processing failed for {deterministic_name}.')
            self.event_emitter.emit_toast(
                'Upload failed for a file. Please check connection and try again.',
                'error',
            )
            raise FilesAPIError(f'Upload failed for {deterministic_name}: {e}') from e
        finally:
            # Report completion (success or failure) to the status manager.
            # This ensures the progress counter always advances.
            if status_queue:
                await status_queue.put(('COMPLETE_UPLOAD',))

    async def _poll_for_active_state(
        self,
        file_name: str,
        owui_file_id: str | None,
        timeout: int = 60,
        poll_interval: int = 1,
    ) -> types.File:
        """Polls the file's status until it is ACTIVE or fails."""
        end_time = time.monotonic() + timeout
        while time.monotonic() < end_time:
            try:
                file = await self.client.aio.files.get(name=file_name)
            except Exception as e:
                raise FilesAPIError(f'Polling failed: Could not get status for {file_name}. Reason: {e}') from e

            if file.state == types.FileState.ACTIVE:
                return file
            if file.state == types.FileState.FAILED:
                log_id = f"'{owui_file_id}'" if owui_file_id else 'an uploaded file'
                error_message = f'File processing failed on server for {file_name}.'
                toast_message = f'Google could not process {log_id}.'
                if file.error:
                    reason = f'Reason: {file.error.message} (Code: {file.error.code})'
                    error_message += f' {reason}'
                    toast_message += f' Reason: {file.error.message}'

                self.event_emitter.emit_toast(toast_message, 'error')
                raise FilesAPIError(error_message)

            state_name = file.state.name if file.state else 'UNKNOWN'
            log.trace(f'File {file_name} is still {state_name}. Waiting {poll_interval}s...')
            await asyncio.sleep(poll_interval)

        raise FilesAPIError(f'File {file_name} did not become ACTIVE within {timeout} seconds.')


# region Masked image editing


class MaskedEditError(Exception):
    """A masked edit the user asked for cannot be done. The message is meant for the user."""


class ImageInput(NamedTuple):
    """An image considered for a masked edit."""

    key: str  # OWUI file id, or a synthetic key for images that have none.
    name: str | None  # Original file name, used to recognize masks. None if unknown.
    label: str  # How to refer to the image in messages to the user.
    data: bytes
    mime_type: str


class MaskedEditPlan(NamedTuple):
    mask: ImageInput
    # None when only a mask was attached: the latest generated image is then edited.
    base: ImageInput | None
    # True if the user named the mask (by file name), False if it was recognized from its pixels.
    explicit: bool


class PreparedMaskedEdit(NamedTuple):
    base_data: bytes
    base_mime_type: str
    mask_data: bytes  # Always a PNG.
    original_size: tuple[int, int]  # EXIF-oriented size of the base image as attached.
    size: tuple[int, int]  # Size of the base and mask that are sent.

    def to_parts(self) -> list[types.Part]:
        return [
            types.Part(
                inline_data=types.Blob(data=self.base_data, mime_type=self.base_mime_type),
                image_metadata=types.ImageMetadata(reference_type=types.ImageReferenceType.BASE_IMAGE),
            ),
            types.Part(
                inline_data=types.Blob(data=self.mask_data, mime_type='image/png'),
                image_metadata=types.ImageMetadata(reference_type=types.ImageReferenceType.MASK),
            ),
        ]


class MaskedEditPreparer:
    """Finds and prepares hard mask-based edits (Nano Banana 3) from the images attached to a message.

    The API takes one image tagged `BASE_IMAGE` and one binary PNG tagged `MASK` of the same EXIF-oriented size:
    white mask pixels (> 127) may change, black pixels are kept. The base must be at least 512x512, fit the 2K
    patch budget and be at most 8:1. Masks people draw rarely meet all of that (soft brush edges, transparency,
    a different export size, JPEG), so they are normalized here instead of being rejected by the API.

    Pure Pillow code without OWUI or network access, so it can be unit tested and run in a worker thread.
    """

    # Matches `mask.png`, `photo_mask.png` and `Mask-2.png`, but not `masked.png` or `damask.png`.
    _MASK_NAME: Final = re.compile(r'(?<![a-z0-9])masks?(?![a-z0-9])')
    MASK_THRESHOLD: Final = 127
    MIN_SIDE: Final = 512
    # The docs only say "the 2K patch budget"; 2048x2048 is the square 2K size.
    MAX_PIXELS: Final = 2048 * 2048
    MAX_ASPECT_RATIO: Final = 8.0
    # A mask may be a different size than its base (it is scaled), but not a different shape.
    ASPECT_TOLERANCE: Final = 0.01
    # Recognizing a mask from its pixels: at most this share of pixels may be neither near-black nor near-white,
    # which leaves room for anti-aliased brush edges.
    MAX_GRAY_FRACTION: Final = 0.02
    _ORIENTATION_TAG: Final = 0x0112
    _TRANSPOSED_ORIENTATIONS: Final = frozenset({5, 6, 7, 8})  # EXIF orientations that swap width and height.
    _PASSTHROUGH_MIME_TYPES: Final = frozenset({'image/png', 'image/jpeg', 'image/webp'})
    _BINARY_LUT: Final = [0] * (MASK_THRESHOLD + 1) + [255] * (255 - MASK_THRESHOLD)

    @classmethod
    def is_mask_name(cls, name: str | None) -> bool:
        return bool(name) and bool(cls._MASK_NAME.search(name.rsplit('.', 1)[0].lower()))

    @classmethod
    def find_plan(cls, images: list[ImageInput]) -> MaskedEditPlan | None:
        """Picks the mask and the image it applies to, or returns None if `images` hold no mask.

        An image named like a mask is always used as one, and problems with it raise MaskedEditError. Otherwise
        an image only counts as a mask if it is black and white and exactly the size of another attached image.
        """
        named = [img for img in images if cls.is_mask_name(img.name)]
        if len(named) > 1:
            labels = ', '.join(img.label for img in named)
            raise MaskedEditError(
                f'Only one mask can be used per edit, but several attachments are named like one: {labels}.'
            )
        if named:
            mask = named[0]
            return MaskedEditPlan(mask=mask, base=cls._base_for_named_mask(mask, images), explicit=True)
        return cls._plan_from_pixels(images)

    @classmethod
    def _base_for_named_mask(cls, mask: ImageInput, images: list[ImageInput]) -> ImageInput | None:
        others = [img for img in images if img is not mask]
        if len(others) <= 1:
            # A single other image is the base even if its shape is off; `prepare` explains the mismatch.
            return others[0] if others else None
        mask_size = cls._oriented_size(mask)
        for img in others:
            try:
                if cls._same_shape(cls._oriented_size(img), mask_size):
                    return img
            except MaskedEditError:
                continue
        raise MaskedEditError(
            f'None of the attached images has the same shape as the mask {mask.label} '
            f'({mask_size[0]}x{mask_size[1]}), so it is unclear which one to edit.'
        )

    @classmethod
    def _plan_from_pixels(cls, images: list[ImageInput]) -> MaskedEditPlan | None:
        if len(images) < 2:
            return None
        binary: list[tuple[ImageInput, tuple[int, int]]] = []
        regular: list[tuple[ImageInput, tuple[int, int]]] = []
        for img in images:
            try:
                pil, _ = cls._read(img, 'image')
            except MaskedEditError:
                continue
            (binary if cls._looks_binary(pil) else regular).append((img, pil.size))
        if len(binary) != 1:
            return None
        mask, mask_size = binary[0]
        # Exact size, not just shape: masks drawn over a copy of the image keep its size, and requiring it makes
        # mistaking an unrelated black-and-white image (e.g. a scanned page) for a mask unlikely.
        base = next((img for img, size in regular if size == mask_size), None)
        return MaskedEditPlan(mask=mask, base=base, explicit=False) if base else None

    @classmethod
    def prepare(cls, base: ImageInput, mask: ImageInput) -> PreparedMaskedEdit:
        """Returns the base and a binary PNG mask of the same size, both within the API's input limits."""
        base_pil, transposed = cls._read(base, 'image to edit')
        mask_pil, _ = cls._read(mask, 'mask')
        size = base_pil.size
        width, height = size
        if max(size) / min(size) > cls.MAX_ASPECT_RATIO:
            raise MaskedEditError(
                f'{base.label} is {width}x{height}, but masked edits support aspect ratios up to 8:1.'
            )
        if not cls._same_shape(mask_pil.size, size):
            raise MaskedEditError(
                f'The mask {mask.label} is {mask_pil.width}x{mask_pil.height}, but {base.label} is {width}x{height}. '
                'Draw the mask over a copy of the image so that both have the same size.'
            )

        target = cls._target_size(size)
        mask_pil = cls._to_binary_mask(mask_pil, target)
        if mask_pil.getextrema()[1] == 0:
            raise MaskedEditError(
                f'The mask {mask.label} has no white area, so nothing would change. '
                'Paint the area to change white and keep the rest black.'
            )

        if target != size:
            base_pil = base_pil.resize(target, Image.Resampling.LANCZOS)
        if transposed or target != size or base.mime_type not in cls._PASSTHROUGH_MIME_TYPES:
            base_data, base_mime_type = cls._encode_base(base_pil, base.mime_type)
        else:
            base_data, base_mime_type = base.data, base.mime_type

        mask_buffer = io.BytesIO()
        mask_pil.save(mask_buffer, format='PNG')
        return PreparedMaskedEdit(base_data, base_mime_type, mask_buffer.getvalue(), size, target)

    @classmethod
    def _read(cls, img: ImageInput, role: str) -> tuple[Image.Image, bool]:
        """Decodes `img` with EXIF orientation applied. Returns the image and whether it was rotated or flipped."""
        try:
            with Image.open(io.BytesIO(img.data)) as pil:
                pil.load()
                orientation = pil.getexif().get(cls._ORIENTATION_TAG, 1)
                return ImageOps.exif_transpose(pil), orientation not in (1, None)
        except Exception as e:
            raise MaskedEditError(f'Could not read the {role} {img.label}: {e}') from e

    @classmethod
    def _oriented_size(cls, img: ImageInput) -> tuple[int, int]:
        """Reads the EXIF-oriented size from the image header without decoding the pixels."""
        try:
            with Image.open(io.BytesIO(img.data)) as pil:
                width, height = pil.size
                orientation = pil.getexif().get(cls._ORIENTATION_TAG, 1)
        except Exception as e:
            raise MaskedEditError(f'Could not read {img.label}: {e}') from e
        return (height, width) if orientation in cls._TRANSPOSED_ORIENTATIONS else (width, height)

    @classmethod
    def _same_shape(cls, a: tuple[int, int], b: tuple[int, int]) -> bool:
        return abs((a[0] * b[1]) / (a[1] * b[0]) - 1) <= cls.ASPECT_TOLERANCE

    @classmethod
    def _target_size(cls, size: tuple[int, int]) -> tuple[int, int]:
        """Scales `size`, keeping its shape, into the 512px minimum side and the 2K pixel budget."""
        width, height = size
        if width * height > cls.MAX_PIXELS:
            scale = math.sqrt(cls.MAX_PIXELS / (width * height))
            return max(1, math.floor(width * scale)), max(1, math.floor(height * scale))
        if min(size) < cls.MIN_SIDE:
            scale = cls.MIN_SIDE / min(size)
            return math.ceil(width * scale), math.ceil(height * scale)
        return size

    @staticmethod
    def _to_gray(pil: Image.Image) -> Image.Image:
        """Converts to grayscale; transparent pixels count as black, i.e. kept."""
        if pil.mode in ('RGBA', 'LA', 'PA') or (pil.mode == 'P' and 'transparency' in pil.info):
            rgba = pil.convert('RGBA')
            pil = Image.alpha_composite(Image.new('RGBA', rgba.size, (0, 0, 0, 255)), rgba)
        return pil.convert('L')

    @classmethod
    def _to_binary_mask(cls, pil: Image.Image, size: tuple[int, int]) -> Image.Image:
        gray = cls._to_gray(pil)
        if gray.size != size:
            gray = gray.resize(size, Image.Resampling.BILINEAR)
        return gray.point(cls._BINARY_LUT)

    @classmethod
    def _looks_binary(cls, pil: Image.Image) -> bool:
        histogram = cls._to_gray(pil).histogram()
        total = pil.width * pil.height
        black, white = sum(histogram[:16]), sum(histogram[240:])
        return black > 0 and white > 0 and total - black - white <= total * cls.MAX_GRAY_FRACTION

    @staticmethod
    def _encode_base(pil: Image.Image, mime_type: str) -> tuple[bytes, str]:
        """Re-encodes a rotated or resized base: photos stay JPEG, everything else becomes a lossless PNG."""
        buffer = io.BytesIO()
        if mime_type == 'image/jpeg':
            pil = pil if pil.mode in ('RGB', 'L') else pil.convert('RGB')
            pil.save(buffer, format='JPEG', quality=95)
            return buffer.getvalue(), 'image/jpeg'
        if pil.mode not in ('1', 'L', 'LA', 'I', 'I;16', 'P', 'RGB', 'RGBA'):
            pil = pil.convert('RGBA' if 'A' in pil.getbands() else 'RGB')
        pil.save(buffer, format='PNG')
        return buffer.getvalue(), 'image/png'


# endregion Masked image editing


# region Image tasks


class ImageTaskError(Exception):
    """A request for an image task (IMAGE_TASK) that cannot be sent. The message is shown to the user."""


# Direct upsampling takes 1 to 14 images and nothing else.
MAX_UPSCALE_IMAGES: Final = 14


def _is_raster_image_part(part: types.Part) -> bool:
    """Whether a part holds an image the model can take as input (SVG is an output format only)."""
    mime_type = (part.inline_data.mime_type if part.inline_data else None) or (
        part.file_data.mime_type if part.file_data else None
    )
    return bool(mime_type and mime_type.startswith('image/') and 'svg' not in mime_type)


def _latest_model_images(contents: list[types.Content]) -> list[types.Part]:
    """Returns the generated (non-thought) images of the latest model turn that has any, as plain new parts."""
    for content in reversed(contents):
        if content.role != 'model':
            continue
        images = [
            types.Part(inline_data=part.inline_data, file_data=part.file_data)
            for part in content.parts or []
            if not part.thought and _is_raster_image_part(part)
        ]
        if images:
            return images
    return []


def contents_for_image_task(image_task: str, contents: list[types.Content]) -> tuple[list[types.Content], str]:
    """Reshapes the conversation for an image task. Returns the contents to send and a status message.

    - `SVG_LAYERING` is single-turn only, so only the latest user message is sent.
    - `UPSCALE` takes image-only input (text is a 400). It upscales the images attached to the latest message, or
      else the images of the latest reply that has any; they are sent as a single image-only user turn.
    """
    if not contents or contents[-1].role != 'user':
        raise ImageTaskError('There is no user message to send.')
    latest = contents[-1]

    if image_task == 'SVG_LAYERING':
        if len(contents) > 1:
            log.info(f'Layered SVG generation is single-turn; not sending the {len(contents) - 1} earlier turns.')
        return [latest], 'Generating a layered SVG from your latest message only'

    images = [part for part in latest.parts or [] if _is_raster_image_part(part)]
    source = 'attached'
    if not images:
        images = _latest_model_images(contents[:-1])
        source = 'from an earlier reply'
    if not images:
        raise ImageTaskError(
            'Upscaling needs an image: attach one to your message, or send it after a reply with a generated image.'
        )
    if len(images) > MAX_UPSCALE_IMAGES:
        raise ImageTaskError(f'Upscaling takes at most {MAX_UPSCALE_IMAGES} images, but {len(images)} were found.')
    if any(part.text for part in latest.parts or []):
        log.info('Upscaling takes images only; the text of the message is not sent.')
    count = f'{len(images)} image' + ('s' if len(images) > 1 else '')
    return [types.Content(role='user', parts=images)], f'Upscaling {count} {source}'


# endregion Image tasks

# region Request size

# The Developer API takes at most 100 MB per request with inline data; larger requests must send files through the
# Files API (https://ai.google.dev/gemini-api/docs/file-input-methods). Inline bytes are sent base64-encoded, so they
# are counted that way. The target leaves room for the request config and JSON formatting.
INLINE_REQUEST_LIMIT_BYTES: Final = 100 * 1000 * 1000
INLINE_REQUEST_TARGET_BYTES: Final = 95 * 1000 * 1000


def _base64_len(n: int) -> int:
    return 4 * ((n + 2) // 3)


def estimate_request_size(contents: list[types.Content], system_prompt: str | None = None) -> int:
    """Estimates the size in bytes of a request carrying `contents`, with inline data counted as base64."""
    size = len((system_prompt or '').encode())
    for content in contents:
        for part in content.parts or []:
            if part.inline_data and part.inline_data.data:
                size += _base64_len(len(part.inline_data.data))
            size += len(part.model_dump_json(exclude={'inline_data'}, exclude_none=True))
    return size


def _offloadable_size(part: types.Part) -> int:
    """The size of the inline file in `part` if it can move to the Files API, else 0. Masked edit parts are left
    exactly as they were prepared, and SVG is left alone because it is not a documented input type."""
    blob = part.inline_data
    if not (blob and blob.data and blob.mime_type) or blob.mime_type == 'image/svg+xml' or part.image_metadata:
        return 0
    return len(blob.data)


def _format_mb(size: int) -> str:
    return f'{size / 1_000_000:.0f} MB'


# endregion Request size


# region Search suggestions
_SUGGESTIONS_LABEL: Final = 'Google Search suggestions:'
# The links ("chips") in Google's Search Suggestions HTML: <a class="chip" href="URL">query</a>.
_SUGGESTION_LINK: Final = re.compile(r'<a\b[^>]*?\bhref="([^"]*)"[^>]*>(.*?)</a>', re.DOTALL | re.IGNORECASE)


def _is_google_url(url: str) -> bool:
    parsed = urlparse(url)
    host = (parsed.hostname or '').lower()
    return parsed.scheme == 'https' and (host == 'google.com' or host.endswith('.google.com'))


def _markdown_link(text: str, url: str) -> str:
    text = re.sub(r'([\\\[\]])', r'\\\1', ' '.join(text.split()))
    url = url.replace(' ', '%20').replace('(', '%28').replace(')', '%29')
    return f'[{text}]({url})'


def search_suggestions_markdown(metadata: types.GroundingMetadata) -> str:
    """
    Returns Google's Search Suggestions for a grounded reply as one line of Markdown links, or '' if it has none.

    The Gemini API terms require showing the suggestions (`searchEntryPoint.renderedContent`) with a grounded reply,
    and that using one takes the user straight to its Google Search results page. Open WebUI cannot do both with
    Google's HTML: it only shows HTML in a sandboxed iframe (an embed, drawn above the reply), and a page opened
    from that sandbox stays sandboxed, which Google Search refuses to load. So each suggestion is shown as a plain
    link under the reply, with Google's own text and URL; only the styling is lost.
    """
    entry_point = metadata.search_entry_point
    if not (entry_point and entry_point.rendered_content):
        return ''
    links: list[tuple[str, str]] = []
    for href, inner in _SUGGESTION_LINK.findall(entry_point.rendered_content):
        text = html.unescape(re.sub(r'<[^>]+>', '', inner)).strip()
        url = html.unescape(href).strip()
        if text and _is_google_url(url):
            links.append((text, url))
    if not links:
        # The HTML has no links we recognize (Google may have changed it); link the search queries instead.
        log.warning('No links found in the Search Suggestions HTML; linking the search queries instead.')
        queries = (metadata.web_search_queries or []) + (metadata.image_search_queries or [])
        links = [(q, f'https://www.google.com/search?q={quote_plus(q)}') for q in queries if q.strip()]
    if not links:
        return ''
    return f'{_SUGGESTIONS_LABEL} ' + ' · '.join(_markdown_link(text, url) for text, url in links)


# endregion Search suggestions


class GeminiContentBuilder:
    """Builds a list of `google.genai.types.Content` objects from the OWUI's body payload."""

    def __init__(
        self,
        messages_body: list[Message],
        metadata_body: Metadata,
        user_data: UserData,
        event_emitter: EventEmitter,
        options: ResolvedOptions,
        files_api_manager: FilesAPIManager,
        masked_editing: bool = False,
    ):
        self.messages_body = messages_body
        self.upload_documents = (metadata_body.get('features', {}) or {}).get('upload_documents', False)
        # Identify if this is a background task (title/tags/etc) to optimize context.
        self.is_task = bool(metadata_body.get('task'))
        # Whether the model supports hard mask-based edits (see `MaskedEditPreparer`). Task models never edit.
        self.masked_editing = masked_editing and not self.is_task
        # A mask attached without the image it applies to; it is applied to the latest generated image.
        self._lone_mask: ImageInput | None = None
        self.event_emitter = event_emitter
        self.options = options
        self.files_api_manager = files_api_manager

        chat_id = metadata_body.get('chat_id')
        chat_id_str = chat_id if isinstance(chat_id, str) else ''
        self.is_temp_chat = not chat_id_str or 'local' in chat_id_str or 'temporary' in chat_id_str
        self.vertexai = self.files_api_manager.client.vertexai

        self.system_prompt, self.messages_body = self._extract_system_prompt(self.messages_body)
        self.metadata_body = metadata_body
        self.user_data = user_data
        self.messages_db = None

    async def build_contents(self) -> list[types.Content]:
        """
        The main public method to generate the contents list by processing all
        message turns concurrently and using a self-configuring status manager.
        """
        # Fetch chat history and cumulative usage from the DB (async APIs).
        self.messages_db = await self._fetch_and_validate_chat_history(self.metadata_body, self.user_data)
        log.trace('Database messages: ', payload=self.messages_db)
        # Retrieve cumulative usage from the DB history and inject it into metadata.
        # This will be picked up later when constructing the final usage payload.
        c_tokens, c_cost = self._retrieve_previous_usage_data()
        self.metadata_body['cumulative_tokens'] = c_tokens
        self.metadata_body['cumulative_cost'] = c_cost

        # 1. Set up and launch the status manager. It will activate itself if needed.
        status_manager = UploadStatusManager(self.event_emitter)
        manager_task = asyncio.create_task(status_manager.run())

        # 2. Create and run concurrent processing tasks for each message turn.
        tasks = [
            self._process_message_turn(i, message, status_manager.queue) for i, message in enumerate(self.messages_body)
        ]
        log.debug(f'Starting concurrent processing of {len(tasks)} message turns.')
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # 3. Signal to the manager that no more uploads will be registered.
        await status_manager.queue.put(('FINALIZE',))

        # 4. Wait for the manager to finish processing all reported uploads.
        await manager_task

        # 5. Filter and assemble the final contents list.
        contents: list[types.Content] = []
        for i, res in enumerate(results):
            if isinstance(res, types.Content):
                contents.append(res)
            elif isinstance(res, MaskedEditError):
                # Stop instead of dropping the message: an unmasked edit is not what the user asked for.
                raise res
            elif isinstance(res, Exception):
                log.error(
                    f'An error occurred while processing message {i} concurrently.',
                    payload=res,
                )

        if self._lone_mask:
            await self._apply_lone_mask(contents, self._lone_mask)
        return contents

    async def fit_request_size(self, contents: list[types.Content]) -> None:
        """
        Sends the largest inline files of `contents` through the Files API when the request would be too large to
        send inline (Developer API only). Generated images in the chat history are always sent inline, so a few
        high-resolution ones are enough to go over the limit.

        The bytes are uploaded unchanged and each part keeps its thought signature: only the way the file is sent
        changes. The API strictly validates signatures only on function calls.
        """
        size = estimate_request_size(contents, self.system_prompt)
        if size <= INLINE_REQUEST_TARGET_BYTES or self.vertexai:
            return

        if not self.options.USE_FILES_API or self.is_temp_chat:
            if size > INLINE_REQUEST_LIMIT_BYTES:
                reason = 'USE_FILES_API is off' if not self.options.USE_FILES_API else 'temporary chats do not use it'
                _log_and_toast(
                    self.event_emitter,
                    f'This request is about {_format_mb(size)}, over the 100 MB the Gemini API accepts without the '
                    f'Files API, and {reason}. The request will probably fail; start a new chat to drop the '
                    'earlier images.',
                    'warning',
                )
            return

        # Largest first, so that as few files as possible are uploaded.
        candidates = [
            (n, part) for content in contents for part in content.parts or [] if (n := _offloadable_size(part))
        ]
        chosen: list[types.Part] = []
        remaining = size
        for n, part in sorted(candidates, key=lambda candidate: candidate[0], reverse=True):
            if remaining <= INLINE_REQUEST_TARGET_BYTES:
                break
            chosen.append(part)
            remaining -= _base64_len(n)

        status_manager = UploadStatusManager(self.event_emitter)
        manager_task = asyncio.create_task(status_manager.run())
        results = await asyncio.gather(
            *(self._send_part_via_files_api(part, status_manager.queue) for part in chosen), return_exceptions=True
        )
        await status_manager.queue.put(('FINALIZE',))
        await manager_task

        moved = sum(1 for result in results if not isinstance(result, BaseException))
        new_size = estimate_request_size(contents, self.system_prompt)
        log.info(f'Request was {_format_mb(size)}; sent {moved} of {len(chosen)} file(s) via the Files API.')
        if moved:
            self.event_emitter.emit_status(
                f'Sent {moved} large file(s) from this chat through the Files API to keep the request under 100 MB.'
            )
        if new_size > INLINE_REQUEST_LIMIT_BYTES:
            _log_and_toast(
                self.event_emitter,
                f'This request is still about {_format_mb(new_size)} after moving files to the Files API, over the '
                '100 MB limit. It will probably fail; start a new chat to drop the earlier images.',
                'warning',
            )

    async def _send_part_via_files_api(self, part: types.Part, status_queue: asyncio.Queue) -> None:
        """Replaces the inline bytes of `part` with a Files API reference to the same bytes. Other fields, such as the
        thought signature, are kept."""
        blob = part.inline_data
        assert blob and blob.data and blob.mime_type
        gemini_file = await self.files_api_manager.get_or_upload_file(
            file_bytes=blob.data, mime_type=blob.mime_type, status_queue=status_queue
        )
        part.file_data = types.FileData(file_uri=gemini_file.uri, mime_type=gemini_file.mime_type or blob.mime_type)
        part.inline_data = None

    def _retrieve_previous_usage_data(self) -> tuple[int | None, float | None]:
        """
        Retrieves the cumulative token count and cost from the last assistant message in the database.

        Returns:
            - (0, 0.0) if it's the start of a conversation (no previous assistant message).
            - (tokens, cost) if the previous assistant message has valid cumulative data.
            - (None, None) if the chain is broken (previous message exists but lacks data)
              or if DB history is unavailable (e.g., temp chat).
        """
        if not self.messages_db:
            return None, None

        for msg in reversed(self.messages_db):
            if msg.get('role') == 'assistant':
                usage = msg.get('usage', {})
                # These keys must be populated by the plugin in previous turns
                c_tokens = usage.get('cumulative_token_count')
                c_cost = usage.get('cumulative_total_cost')

                if c_tokens is not None and c_cost is not None:
                    return c_tokens, c_cost
                else:
                    # Previous assistant message exists but lacks cumulative data.
                    # This indicates a broken chain (old message or different plugin).
                    return None, None

        # No assistant message found in history, implying this is the first turn.
        return 0, 0.0

    @staticmethod
    def _extract_system_prompt(
        messages: list[Message],
    ) -> tuple[str | None, list[Message]]:
        """Extracts the system prompt and returns it along with the modified message list."""
        system_message, remaining_messages = pop_system_message(messages)  # type: ignore
        system_prompt: str | None = (system_message or {}).get('content')
        return system_prompt, remaining_messages  # type: ignore

    async def _fetch_and_validate_chat_history(
        self, metadata_body: Metadata, user_data: UserData
    ) -> list[ChatMessageTD] | None:
        """
        Reconstructs the active chat branch from history. Removes the trailing
        assistant placeholder and strictly validates that the DB history length
        matches the request body.

        Every fallback to the active memory payload is logged and surfaced to the
        user via a toast with a reason-specific message.
        """
        if self.is_temp_chat:
            # Expected path, not a failure: temp chats have no DB history by design.
            _log_and_toast(
                self.event_emitter,
                'Temporary chat detected; skipping database history fetch and using the active memory payload.',
                'info',
            )
            return None

        chat_id = metadata_body.get('chat_id')
        if not chat_id:
            _log_and_toast(
                self.event_emitter,
                'No chat_id in metadata; cannot fetch database history. Using the active memory payload.',
                'warning',
            )
            return None

        chat = await Chats.get_chat_by_id_and_user_id(id=chat_id, user_id=user_data['id'])
        if not chat:
            _log_and_toast(
                self.event_emitter,
                f'Chat {chat_id} was not found in the database; using the active memory payload.',
            )
            return None

        chat_content: ChatObjectDataTD = chat.chat  # type: ignore
        history_data = chat_content.get('history', {})
        messages_dict = history_data.get('messages', {})
        current_id = history_data.get('currentId')

        if not messages_dict or not current_id:
            _log_and_toast(
                self.event_emitter,
                'Chat history is empty or lacks a currentId; using the active memory payload.',
                'warning',
            )
            return None

        # 1. Walk up the parentId chain to reconstruct the linear conversation branch.
        messages_db: list[ChatMessageTD] = []
        curr_id = current_id

        while curr_id and curr_id in messages_dict:
            msg = messages_dict[curr_id]
            messages_db.insert(0, msg)
            curr_id = msg.get('parentId')

        # 2. Handle the trailing assistant placeholder.
        # OWUI often inserts an empty assistant message entry for the turn currently
        # being processed. We remove it to align with the 'messages_body' which
        # only contains previous turns plus the current user message.
        if messages_db and messages_db[-1].get('role') == 'assistant':
            messages_db.pop()

        # 3. Strict validation.
        # If the reconstructed history (minus placeholder) doesn't exactly match the
        # length of the request body (minus system prompt), we bail out.
        # This prevents misaligned metadata mapping.
        if len(messages_db) != len(self.messages_body):
            _log_and_toast(
                self.event_emitter,
                f'Strict length mismatch: DB={len(messages_db)}, Body={len(self.messages_body)}. '
                'Using the active memory payload.',
                'warning',
            )
            return None

        return messages_db

    async def _process_message_turn(
        self, i: int, message: Message, status_queue: asyncio.Queue
    ) -> types.Content | None:
        """
        Processes a single message turn, handling user and assistant roles,
        and returns a complete `types.Content` object. Designed to be run concurrently.
        """
        role = message.get('role')
        parts: list[types.Part] = []

        if role == 'user':
            message = cast('UserMessage', message)
            # Logic for retrieving files is now handled inside _process_user_message
            # to allow for finer control over which file types are included based on task mode.
            parts = await self._process_user_message(i, message, status_queue)
            # Case 1: User content is completely empty (no text, no files).
            if not parts:
                _log_and_toast(
                    self.event_emitter,
                    f'Your message #{i + 1} was completely empty. The assistant will ask for clarification.',
                    'warning',
                )
                clarification_prompt = (
                    'The user sent an empty message. Please ask the user for '
                    'clarification on what they would like to ask or discuss.'
                )
                # This will become the only part for this user message.
                parts = await self._genai_parts_from_text(clarification_prompt, status_queue)
            else:
                # Case 2: User has sent content, check if it includes text.
                has_text_component = any(p.text for p in parts if p.text)
                if not has_text_component:
                    # The user sent content (e.g., files) but no accompanying text.
                    if self.vertexai:
                        # Vertex AI requires a text part in multi-modal messages.
                        _log_and_toast(
                            self.event_emitter,
                            f'For your message #{i + 1}, a default prompt was added as text is required '
                            'for requests with attachments when using Vertex AI.',
                            'warning',
                        )
                        default_prompt_text = (
                            'The user did not send any text message with the additional context. '
                            'Answer by summarizing the newly added context.'
                        )
                        default_text_parts = await self._genai_parts_from_text(default_prompt_text, status_queue)
                        parts.extend(default_text_parts)
                    else:
                        # Google Developer API allows no-text user content.
                        log.debug(
                            f'User message at index {i} lacks a text component for Google Developer API. '
                            'Proceeding with non-text parts only.'
                        )
        elif role == 'assistant':
            message = cast('AssistantMessage', message)
            # Google API's assistant role is "model"
            role = 'model'
            message_db = self.messages_db[i] if self.messages_db else None
            sources = message_db.get('sources') if message_db else None
            parts = await self._process_assistant_message(i, message, message_db, sources, status_queue)
        else:
            _log_and_toast(
                self.event_emitter,
                f'Message {i} has an invalid role: {role}. Skipping to the next message.',
                'warning',
            )
            return None

        # Only create a Content object if there are parts to include.
        if parts:
            return types.Content(parts=parts, role=role)
        return None

    async def _process_user_message(
        self,
        i: int,
        message: UserMessage,
        status_queue: asyncio.Queue,
    ) -> list[types.Part]:
        # Attachments are stored in the DB in normal chats. Temporary chats have no DB entry, so their images
        # only exist in the payload content.
        files: list[FileAttachmentTD] = (self.messages_db[i].get('files') or []) if self.messages_db else []
        content_list = self._get_user_content_list(i, message)

        # A masked edit sends its base image and mask as tagged parts in place of the plain attachments.
        user_parts, consumed_keys = await self._prepare_masked_edit(i, files, content_list)
        user_parts += await self._parts_from_db_files(i, files, consumed_keys, status_queue)
        if content_list is not None:
            include_payload_images = not files
            user_parts += await self._parts_from_user_content(
                content_list, include_payload_images, consumed_keys, status_queue
            )
        return user_parts

    def _get_user_content_list(self, i: int, message: UserMessage) -> list[Content] | None:
        user_content = message.get('content')
        if isinstance(user_content, str):
            return [{'type': 'text', 'text': user_content}]
        if isinstance(user_content, list):
            return user_content
        _log_and_toast(
            self.event_emitter,
            f'Message #{i + 1} has invalid content (not a string or list); skipping the malformed content.',
            'warning',
        )
        return None

    async def _parts_from_db_files(
        self,
        i: int,
        files: list[FileAttachmentTD],
        consumed_keys: set[str],
        status_queue: asyncio.Queue,
    ) -> list[types.Part]:
        upload_tasks = []
        for file in files:
            content_type = file.get('content_type', '')
            # MIME types for images always start with 'image/' (e.g., image/png, image/jpeg)
            is_image = content_type.startswith('image/')

            # Optimization: Task models (titles, tags, etc.) skip heavy documents
            # but keep images as they provide high context value for low token cost.
            should_include = is_image or (self.upload_documents and not self.is_task)

            if not should_include:
                log.debug(
                    f"Skipping {content_type} '{file.get('id')}' "
                    f'(is_task={self.is_task}, upload_documents={self.upload_documents})'
                )
                continue
            if file.get('id') in consumed_keys:
                continue  # Already sent as part of a masked edit, or a mask left out of history.

            # We always use the internal API endpoint to fetch file content from the DB.
            # Even for images, the 'url' field in the attachment object is often
            # just the UUID, which isn't fetchable on its own.
            if file_id := file.get('id'):
                uri = f'/api/v1/files/{file_id}/content'
                upload_tasks.append(self._genai_part_from_uri(uri, status_queue))
            else:
                _log_and_toast(
                    self.event_emitter,
                    f'Encountered a malformed file object in message #{i + 1} '
                    "without an ID; it will not be injected into the model's context.",
                    'warning',
                )

        if not upload_tasks:
            return []
        log.info(f'Processing {len(upload_tasks)} file(s) from database.')
        results = await asyncio.gather(*upload_tasks)
        return [part for part in results if part]

    async def _parts_from_user_content(
        self,
        content_list: list[Content],
        include_images: bool,
        consumed_keys: set[str],
        status_queue: asyncio.Queue,
    ) -> list[types.Part]:
        parts: list[types.Part] = []
        for idx, c in enumerate(content_list):
            c_type = c.get('type')
            if c_type == 'text':
                c = cast('TextContent', c)
                if c_text := c.get('text'):
                    parts.extend(await self._genai_parts_from_text(c_text, status_queue))

            # Temporary Chat Image Handling (normal chats send the same images as DB files).
            # FIXME: this puts images to the end of the message, see if it matters where they are.
            elif c_type == 'image_url' and include_images and self._payload_image_key(idx) not in consumed_keys:
                log.info('Processing image from payload (temporary chat mode).')
                c = cast('ImageContent', c)
                if uri := c.get('image_url', {}).get('url'):
                    if part := await self._genai_part_from_uri(uri, status_queue):
                        parts.append(part)
        return parts

    # region Masked editing

    @staticmethod
    def _payload_image_key(index: int) -> str:
        return f'payload-image-{index}'

    @staticmethod
    def _attachment_name(file: FileAttachmentTD) -> str | None:
        return file.get('name') or (file.get('file') or {}).get('filename')

    async def _prepare_masked_edit(
        self, i: int, files: list[FileAttachmentTD], content_list: list[Content] | None
    ) -> tuple[list[types.Part], set[str]]:
        """Returns the tagged parts of a masked edit and the keys of the attachments they replace.

        Only the latest message is edited. A mask in an earlier message only made sense for that edit; resent as
        a plain image it would read as a reference picture, so it is left out.
        """
        if not self.masked_editing:
            return [], set()
        if i != len(self.messages_body) - 1:
            return [], {
                file['id']
                for file in files
                if file.get('id') and MaskedEditPreparer.is_mask_name(self._attachment_name(file))
            }

        images = await self._collect_images(files, content_list)
        plan = await asyncio.to_thread(MaskedEditPreparer.find_plan, images) if images else None
        if plan is None:
            return [], set()
        if plan.base is None:
            self._lone_mask = plan.mask
            return [], {plan.mask.key}
        prepared = await self._prepare_masked_edit_plan(plan)
        if prepared is None:
            return [], set()
        return prepared.to_parts(), {plan.base.key, plan.mask.key}

    async def _collect_images(
        self, files: list[FileAttachmentTD], content_list: list[Content] | None
    ) -> list[ImageInput]:
        """Loads the images of a message, or returns [] early if they cannot contain a masked edit."""
        if files:
            image_files = [f for f in files if f.get('id') and (f.get('content_type') or '').startswith('image/')]
            named_mask = any(MaskedEditPreparer.is_mask_name(self._attachment_name(f)) for f in image_files)
            if len(image_files) < 2 and not named_mask:
                return []
            results = await asyncio.gather(*(self._get_file_data(f['id']) for f in image_files))
            images = []
            for n, (file, (data, mime_type)) in enumerate(zip(image_files, results), start=1):
                name = self._attachment_name(file)
                if data and mime_type:
                    label = f"'{name}'" if name else f'attached image {n}'
                    images.append(ImageInput(file['id'], name, label, data, mime_type))
            return images

        # Temporary chats: images are data URIs in the payload and have no file names.
        images = []
        for idx, c in enumerate(content_list or []):
            uri = cast('ImageContent', c).get('image_url', {}).get('url', '') if c.get('type') == 'image_url' else ''
            if decoded := self._decode_image_data_uri(uri):
                label = f'attached image {len(images) + 1}'
                images.append(ImageInput(self._payload_image_key(idx), None, label, *decoded))
        return images if len(images) >= 2 else []

    async def _prepare_masked_edit_plan(self, plan: MaskedEditPlan) -> PreparedMaskedEdit | None:
        """Prepares `plan`. A mask recognized only from its pixels that turns out unusable is sent as a plain image."""
        assert plan.base is not None
        try:
            prepared = await asyncio.to_thread(MaskedEditPreparer.prepare, plan.base, plan.mask)
        except MaskedEditError as e:
            if plan.explicit:
                raise
            log.info(f'{plan.mask.label} looks like a mask but cannot be used as one, sending it as is: {e}')
            return None

        if plan.explicit:
            msg = f'Masked edit: only the white area of the mask {plan.mask.label} can change in {plan.base.label}.'
        else:
            msg = (
                f'{plan.mask.label} is black and white and the size of {plan.base.label}, so it is used as an edit '
                'mask: only its white area can change.'
            )
        if prepared.size != prepared.original_size:
            (w, h), (new_w, new_h) = prepared.original_size, prepared.size
            msg += f" The image was resized from {w}x{h} to {new_w}x{new_h} to fit the model's input limits."
        _log_and_toast(self.event_emitter, msg, 'info')
        return prepared

    async def _apply_lone_mask(self, contents: list[types.Content], mask: ImageInput) -> None:
        """Applies a mask that was attached on its own to the latest generated image."""
        base = self._latest_generated_image(contents)
        if base is None:
            raise MaskedEditError(
                f'{mask.label} is named like an edit mask, but there is no image to apply it to. Attach the image '
                'to edit together with the mask, or rename the file if it is not a mask.'
            )
        if not contents or contents[-1].role != 'user':
            raise MaskedEditError(f'Could not add the mask {mask.label} to your message.')
        prepared = await self._prepare_masked_edit_plan(MaskedEditPlan(mask=mask, base=base, explicit=True))
        assert prepared is not None  # Explicit plans raise instead of returning None.
        contents[-1].parts = prepared.to_parts() + list(contents[-1].parts or [])

    @staticmethod
    def _latest_generated_image(contents: list[types.Content]) -> ImageInput | None:
        for content in reversed(contents):
            if content.role != 'model':
                continue
            for part in reversed(content.parts or []):
                blob = part.inline_data
                if blob and blob.data and (blob.mime_type or '').startswith('image/') and not part.thought:
                    return ImageInput(
                        'latest-generated-image', None, 'the latest generated image', blob.data, blob.mime_type
                    )
        return None

    @staticmethod
    def _decode_image_data_uri(uri: str) -> tuple[bytes, str] | None:
        """Returns the bytes and MIME type of a base64 `data:image/...` URI, or None for anything else."""
        if not (match := re.match(r'data:(image/\w+);base64,(.+)', uri)):
            return None
        return base64.b64decode(match.group(2)), match.group(1)

    # endregion Masked editing

    async def _rehydrate_assistant_parts(
        self,
        gemini_parts: list[dict[str, Any]],
        status_queue: asyncio.Queue,
    ) -> list[types.Part]:
        """
        Reconstructs `types.Part` objects from dictionaries, rehydrating file-based parts
        by fetching their content from the OWUI backend.
        """
        rehydrated_parts: list[types.Part] = []
        for part_dict in gemini_parts:
            part = types.Part.model_validate(part_dict)

            if part.file_data and (file_uri := part.file_data.file_uri):
                if not file_uri.startswith('/api/v1/files/'):
                    raise ValueError(
                        f'Unsupported file_uri in assistant history: {file_uri}. '
                        'Only local Open WebUI files are supported for reconstruction.'
                    )

                file_id = file_uri.split('/')[4]
                file_bytes, mime_type = await self._get_file_data(file_id)

                if not (file_bytes and mime_type):
                    raise ValueError(f"Could not retrieve content for file_id '{file_id}' from assistant history.")

                # Force raw bytes (inline_data) to preserve exact history context for the model.
                # This ensures we don't convert original inline images into Files API references,
                # unless the request gets too large to send inline (see `fit_request_size`).
                rehydrated_part = await self._create_genai_part_from_file_data(
                    file_bytes, mime_type, file_id, status_queue, force_raw=True
                )
                part.inline_data = rehydrated_part.inline_data
                part.file_data = rehydrated_part.file_data
                rehydrated_parts.append(part)
            else:
                rehydrated_parts.append(part)

        return rehydrated_parts

    def _pop_thoughts(self, content: str) -> tuple[str, list[str]]:
        """
        Identifies and removes thought blocks from the content.

        A thought is defined as text between <think> and </think>\n.
        This method handles multiple thought blocks if they are peppered
        throughout the message.

        :param content: The raw message content from the assistant.
        :return: A tuple containing (cleaned_content, list_of_extracted_thoughts).
        """
        # The pattern looks for the <​think> tag, captures everything inside (non-greedy),
        # and matches the <​/think> tag plus a potential trailing newline.
        # re.DOTALL allows the '.' character to match newlines within the capture group.
        thought_pattern = re.compile(r'<think>(.*?)</think>\n?', re.DOTALL)

        thoughts = thought_pattern.findall(content)
        # Replace all occurrences with an empty string to get the "clean" content.
        cleaned_content = thought_pattern.sub('', content)

        return cleaned_content, thoughts

    async def _process_assistant_message(
        self,
        i: int,
        message_body: AssistantMessage,
        message_db: ChatMessageTD | None,
        sources: list[Source] | None,
        status_queue: asyncio.Queue,
    ) -> list[types.Part]:
        """
        Processes an assistant message, prioritizing reconstruction from stored 'gemini_parts'
        if available and unmodified. Falls back to processing the text content if parts
        are missing or if the user has edited the message.
        """
        gemini_parts = message_db.get('gemini_parts') if message_db else None
        original_content = message_db.get('original_content') if message_db else None
        current_content = message_body.get('content', '')

        # 1. Pop thoughts out before any comparison or citation stripping.
        # We store 'thoughts' for future use (e.g., adding to a metadata field).
        current_content, thoughts = self._pop_thoughts(current_content)

        # 2. Strip citations as before.
        if sources:
            current_content = self._remove_citation_markers(current_content, sources)

        # --- PATH 1: Restore from stored parts (ideal case) ---
        if gemini_parts and original_content is not None:
            # Now current_content has no thoughts and no citations,
            # making it directly comparable to original_content.
            if current_content.strip() == original_content.strip():
                log.debug(f'Reconstructing assistant message at index {i} from stored parts.')
                try:
                    return await self._rehydrate_assistant_parts(gemini_parts, status_queue)
                except (pydantic_core.ValidationError, TypeError, ValueError) as exc:
                    _log_and_toast(
                        self.event_emitter,
                        f'Failed to reconstruct assistant message #{i + 1} from stored data: {exc}. '
                        'Falling back to plain text processing.',
                        'warning',
                    )
            else:
                # A meaningful edit was detected after accounting for whitespace.
                _log_and_toast(
                    self.event_emitter,
                    f'An edit was detected in assistant message #{i + 1}. '
                    'Using the edited text, which may affect model context for this turn.',
                    'warning',
                )

                diff = difflib.unified_diff(
                    original_content.strip().splitlines(keepends=True),
                    current_content.strip().splitlines(keepends=True),
                    fromfile='original_content_stripped',
                    tofile='current_content_stripped',
                )
                diff_str = ''.join(diff)
                log.warning(f'Edited content diff for assistant message {i}:\n{diff_str}')
        elif message_db:
            _log_and_toast(
                self.event_emitter,
                f'Assistant message #{i + 1} is missing stored high-fidelity data from the database. '
                'Falling back to plain text reconstruction, which may affect model context for this turn.',
                'warning',
            )

        # --- PATH 2: Fallback to processing text content ---
        # This path is used for non-Gemini messages, edited messages, or on reconstruction failure.
        log.debug(f'Processing assistant message {i} content as plain text.')
        return await self._genai_parts_from_text(current_content, status_queue)

    async def _genai_parts_from_text(self, text: str, status_queue: asyncio.Queue) -> list[types.Part]:
        if not text:
            return []

        text = self._enable_special_tags(text)
        parts: list[types.Part] = []
        last_pos = 0

        # Conditionally build a regex to find media links.
        # If YouTube parsing is disabled, the regex will only find markdown image links,
        # leaving YouTube URLs to be treated as plain text.
        markdown_part = r'!\[.*?\]\(([^)]+)\)'  # Group 1: Markdown URI
        # Group 2: YouTube URL
        youtube_part = r'(https?://(?:(?:www|music)\.)?youtube\.com/(?:watch\?v=|shorts/|live/)[^\s)]+'
        youtube_part += r'|https?://youtu\.be/[^\s)]+)'
        # (Original single regex split into two `+=` halves to fit the line limit; pattern is identical.)
        if self.options.PARSE_YOUTUBE_URLS:
            pattern = re.compile(f'{markdown_part}|{youtube_part}')
            process_youtube = True
        else:
            pattern = re.compile(markdown_part)
            process_youtube = False
            log.info('YouTube URL parsing is disabled. URLs will be treated as plain text.')

        for match in pattern.finditer(text):
            # Add the text segment that precedes the media link
            if text_segment := text[last_pos : match.start()].strip():
                parts.append(types.Part.from_text(text=text_segment))

            # The URI is in group 1 for markdown, or group 2 for YouTube.
            if process_youtube:
                uri = match.group(1) or match.group(2)
            else:
                uri = match.group(1)

            if not uri:
                _log_and_toast(
                    self.event_emitter,
                    f'Failed to extract URI from match: {match.group(0)}. Skipping.',
                    'warning',
                )
                continue

            # Delegate all URI processing to the unified helper
            if media_part := await self._genai_part_from_uri(uri, status_queue):
                parts.append(media_part)

            last_pos = match.end()

        # Add any remaining text after the last media link
        if remaining_text := text[last_pos:].strip():
            parts.append(types.Part.from_text(text=remaining_text))

        # If no media links were found, the whole text is a single part
        if not parts and text.strip():
            parts.append(types.Part.from_text(text=text.strip()))

        return parts

    async def _genai_part_from_uri(self, uri: str, status_queue: asyncio.Queue) -> types.Part | None:
        """
        Processes any resource URI and returns a genai.types.Part.
        This is the central dispatcher for all media processing, handling data URIs,
        local API file paths, and YouTube URLs.
        """
        if not uri:
            log.warning('Received an empty URI, skipping.')
            return None

        try:
            file_bytes: bytes | None = None
            mime_type: str | None = None
            owui_file_id: str | None = None

            # Step 1: Extract bytes and mime_type from the URI if applicable
            if uri.startswith('data:image'):
                if not (decoded := self._decode_image_data_uri(uri)):
                    raise ValueError('Invalid data URI for image.')
                file_bytes, mime_type = decoded
            elif uri.startswith('/api/v1/files/'):
                log.info(f'Processing local API file URI: {uri}')
                file_id = uri.split('/')[4]
                owui_file_id = file_id
                file_bytes, mime_type = await self._get_file_data(file_id)
            elif 'youtube.com/' in uri or 'youtu.be/' in uri:
                log.info(f'Found YouTube URL: {uri}')
                return self._genai_part_from_youtube_uri(uri)
            # TODO: Google Cloud Storage bucket support.
            # elif uri.startswith("gs://"): ...
            else:
                _log_and_toast(
                    self.event_emitter,
                    f"Unsupported URI: '{uri[:64]}...' Links must be to YouTube or a supported file type.",
                    'warning',
                )
                return None

            # Step 2: If we have bytes, create the Part using the modularized helper
            if file_bytes and mime_type:
                return await self._create_genai_part_from_file_data(
                    file_bytes=file_bytes,
                    mime_type=mime_type,
                    owui_file_id=owui_file_id,
                    status_queue=status_queue,
                )

            return None  # Return None if bytes/mime_type could not be determined

        except FilesAPIError as e:
            _log_and_toast(
                self.event_emitter,
                f"Files API failed for URI '{uri[:64]}[...]': {e}",
                'error',
            )
            return None
        except Exception as e:
            _log_and_toast(
                self.event_emitter,
                f'Error processing URI: {uri[:64]}[...]: {e}',
                'error',
            )
            return None

    async def _create_genai_part_from_file_data(
        self,
        file_bytes: bytes,
        mime_type: str,
        owui_file_id: str | None,
        status_queue: asyncio.Queue,
        force_raw: bool = False,
    ) -> types.Part:
        """
        Creates a `types.Part` from file bytes, deciding whether to use the
        Google Files API or send raw bytes based on configuration and context.
        """
        # TODO: The Files API is strict about MIME types (e.g., text/plain,
        # application/pdf). In the future, inspect the content of files
        # with unsupported text-like MIME types (e.g., 'application/json',
        # 'text/markdown'). If the content is detected as plaintext,
        # override the `mime_type` variable to 'text/plain' to allow the upload.

        # Determine whether to use the Files API based on the specified conditions.
        use_files_api = True
        reason = ''

        if force_raw:
            reason = 'raw bytes are forced (e.g. for assistant history reconstruction)'
            use_files_api = False
        elif not self.options.USE_FILES_API:
            reason = 'disabled by user setting (USE_FILES_API=False)'
            use_files_api = False
        elif self.vertexai:
            reason = 'the active client is configured for Vertex AI, which does not support the Files API'
            use_files_api = False
        elif self.is_temp_chat:
            reason = 'temporary chat mode is active'
            use_files_api = False

        if use_files_api:
            log.info('Using Google Files API for resource.')
            gemini_file = await self.files_api_manager.get_or_upload_file(
                file_bytes=file_bytes,
                mime_type=mime_type,
                owui_file_id=owui_file_id,
                status_queue=status_queue,
            )
            return types.Part(
                file_data=types.FileData(
                    file_uri=gemini_file.uri,
                    mime_type=gemini_file.mime_type,
                )
            )
        else:
            log.info(f'Sending raw bytes because {reason}.')
            return types.Part.from_bytes(data=file_bytes, mime_type=mime_type)

    def _genai_part_from_youtube_uri(self, uri: str) -> types.Part | None:
        """Creates a Gemini Part from a YouTube URL, with optional video metadata.

        Handles standard (`watch?v=`), short (`youtu.be/`), mobile (`shorts/`),
        and live (`live/`) URLs. Metadata is parsed for the Gemini Developer API
        but ignored for Vertex AI, which receives a simple URI Part.

        - **Start/End Time**: `?t=<value>` and `#end=<value>`. The value can be a
          flexible duration (e.g., "1m30s", "90") and will be converted to seconds.
        - **Frame Rate**: Can be specified in two ways (if both are present,
          `interval` takes precedence):
          - **Interval**: `#interval=<value>` (e.g., `#interval=10s`, `#interval=0.5s`).
            The value is a flexible duration converted to seconds, then to FPS (1/interval).
          - **FPS**: `#fps=<value>` (e.g., `#fps=2.5`).
          The final FPS value must be in the range (0, 24].

        Args:
            uri: The raw YouTube URL from the user.
            is_vertex_client: If True, creates a simple Part for Vertex AI.

        Returns:
            A `types.Part` object, or `None` if the URI is not a valid YouTube link.
        """
        # Convert YouTube Music URLs to standard YouTube URLs for consistent parsing.
        if 'music.youtube.com' in uri:
            uri = uri.replace('music.youtube.com', 'www.youtube.com')
            log.info(f'Converted YouTube Music URL to standard URL: {uri}')

        # Regex to capture the 11-character video ID from various YouTube URL formats.
        video_id_pattern = re.compile(
            r'(?:https?://)?(?:www\.)?(?:youtube\.com/(?:watch\?v=|shorts/|live/)|youtu.be/)([a-zA-Z0-9_-]{11})'
        )

        match = video_id_pattern.search(uri)
        if not match:
            log.warning(f'Could not extract a valid YouTube video ID from URI: {uri}')
            return None

        video_id = match.group(1)
        canonical_uri = f'https://www.youtube.com/watch?v={video_id}'

        # --- Branching logic for Vertex AI vs. Gemini Developer API ---
        if self.vertexai:
            return types.Part.from_uri(file_uri=canonical_uri, mime_type='video/mp4')
        else:
            parsed_uri = urlparse(uri)
            query_params = parse_qs(parsed_uri.query)
            fragment_params = parse_qs(parsed_uri.fragment)

            start_offset: str | None = None
            end_offset: str | None = None
            fps: float | None = None

            # Start time from query `t`. Convert flexible format to "Ns".
            if 't' in query_params:
                raw_start = query_params['t'][0]
                if (total_seconds := self._parse_duration_to_seconds(raw_start)) is not None:
                    start_offset = f'{total_seconds}s'

            # End time from fragment `end`. Convert flexible format to "Ns".
            if 'end' in fragment_params:
                raw_end = fragment_params['end'][0]
                if (total_seconds := self._parse_duration_to_seconds(raw_end)) is not None:
                    end_offset = f'{total_seconds}s'

            # Frame rate from fragment `interval` or `fps`. `interval` takes precedence.
            if 'interval' in fragment_params:
                raw_interval = fragment_params['interval'][0]
                if (
                    interval_seconds := self._parse_duration_to_seconds(raw_interval)
                ) is not None and interval_seconds > 0:
                    calculated_fps = 1.0 / interval_seconds
                    if 0.0 < calculated_fps <= 24.0:
                        fps = calculated_fps
                    else:
                        log.warning(
                            f"Interval '{raw_interval}' results in FPS '{calculated_fps}'"
                            ' which is outside the valid range (0.0, 24.0]. Ignoring.'
                        )

            # Fall back to `fps` param if not set by `interval`.
            if fps is None and 'fps' in fragment_params:
                try:
                    fps_val = float(fragment_params['fps'][0])
                    if 0.0 < fps_val <= 24.0:
                        fps = fps_val
                    else:
                        log.warning(f"FPS value '{fps_val}' is outside the valid range (0.0, 24.0]. Ignoring.")
                except (ValueError, IndexError):
                    log.warning(f'Invalid FPS value in fragment: {fragment_params.get("fps")}. Ignoring.')

            video_metadata: types.VideoMetadata | None = None
            if start_offset or end_offset or fps is not None:
                video_metadata = types.VideoMetadata(
                    start_offset=start_offset,
                    end_offset=end_offset,
                    fps=fps,
                )

            return types.Part(
                file_data=types.FileData(file_uri=canonical_uri),
                video_metadata=video_metadata,
            )

    def _parse_duration_to_seconds(self, duration_str: str) -> float | None:
        """Converts a human-readable duration string to total seconds.

        Supports formats like "1h30m15s", "90m", "3600s", or just "90".
        Also supports float values like "0.5s" or "90.5".
        Returns total seconds as a float, or None if the string is invalid.
        """
        # First, try to convert the whole string as a plain number (e.g., "90", "90.5").
        try:
            return float(duration_str)
        except ValueError:
            # If it fails, it might be a composite duration like "1m30s", so we parse it below.
            pass

        total_seconds = 0.0
        # Regex to find number-unit pairs (e.g., 1h, 30.5m, 15s). Supports floats.
        parts = re.findall(r'(\d+(?:\.\d+)?)\s*(h|m|s)?', duration_str, re.IGNORECASE)

        if not parts:
            # log.warning(f"Could not parse duration string: {duration_str}")
            return None

        for value, unit in parts:
            val = float(value)
            unit = (unit or 's').lower()  # Default to seconds if no unit
            if unit == 'h':
                total_seconds += val * 3600
            elif unit == 'm':
                total_seconds += val * 60
            elif unit == 's':
                total_seconds += val

        return total_seconds

    @staticmethod
    def _enable_special_tags(text: str) -> str:
        """
        Reverses the action of _disable_special_tags by removing the ZWS
        from special tags. This is used to clean up history messages before
        sending them to the model, so it can understand the context correctly.
        """
        if not text:
            return ''

        # The regex finds '<ZWS' followed by an optional '/' and then one of the special tags.
        # The inner parentheses group the tags, so the optional '/' applies to all of them.
        REVERSE_TAG_REGEX = re.compile(
            r'<' + ZWS + r'(/?' + '(' + '|'.join(re.escape(tag) for tag in SPECIAL_TAGS_TO_DISABLE) + ')' + r')'
        )
        # The substitution restores the original tag, e.g., '<ZWS/think' becomes '</think'.
        restored_text, count = REVERSE_TAG_REGEX.subn(r'<\1', text)
        if count > 0:
            log.debug(f'Re-enabled {count} special tag(s) for model context.')

        return restored_text

    @staticmethod
    async def _get_file_data(file_id: str) -> tuple[bytes | None, str | None]:
        """
        Asynchronously retrieves file metadata from the database and its content from disk.
        """
        # TODO: Emit toasts on unexpected conditions.
        if not file_id:
            log.warning('file_id is empty. Cannot continue.')
            return None, None

        # Await the async database call directly.
        try:
            file_model = await Files.get_file_by_id(file_id)
        except Exception as e:
            log.exception(f'An unexpected error occurred during database call for file_id {file_id}: {e}')
            return None, None

        if file_model is None:
            # The get_file_by_id method already handles and logs the specific exception,
            # so we just need to handle the None return value.
            log.warning(f"File {file_id} not found in the backend's database.")
            return None, None

        if not (file_path := file_model.path):
            log.warning(f'File {file_id} was found in the database but it lacks `path` field. Cannot Continue.')
            return None, None
        if file_model.meta is None:
            log.warning(f'File {file_path} was found in the database but it lacks `meta` field. Cannot continue.')
            return None, None
        if not (content_type := file_model.meta.get('content_type')):
            log.warning(
                f'File {file_path} was found in the database but it lacks `meta.content_type` field. Cannot continue.'
            )
            return None, None

        if file_path.startswith('gs://'):
            try:
                # Initialize the GCS client
                storage_client = storage.Client()

                # Parse the GCS path
                # The path should be in the format "gs://bucket-name/object-name"
                if len(file_path.split('/', 3)) < 4:
                    raise ValueError(
                        f"Invalid GCS path: '{file_path}'. Path must be in the format 'gs://bucket-name/object-name'."
                    )

                bucket_name, blob_name = file_path.removeprefix('gs://').split('/', 1)

                # Get the bucket and blob (file object)
                bucket = storage_client.bucket(bucket_name)
                blob = bucket.blob(blob_name)

                # Download the file's content as bytes
                print(f'Reading from GCS: {file_path}')
                return blob.download_as_bytes(), content_type
            except exceptions.NotFound:
                print(f'Error: GCS object not found at {file_path}')
                raise
            except Exception as e:
                print(f'An error occurred while reading from GCS: {e}')
                raise
        try:
            async with aiofiles.open(file_path, 'rb') as file:
                file_data = await file.read()
            return file_data, content_type
        except FileNotFoundError:
            log.exception(f'File {file_path} not found on disk.')
            return None, content_type
        except Exception:
            log.exception(f'Error processing file {file_path}')
            return None, content_type

    @staticmethod
    def _remove_citation_markers(text: str, sources: list[Source]) -> str:
        # FIXME: this should be moved to `Filter.inlet`
        # FIXME: `text` still contains ZWS here, they need to be removed.
        original_text = text
        processed: set[str] = set()
        for source in sources:
            supports = [metadata['supports'] for metadata in source.get('metadata', []) if 'supports' in metadata]
            supports = [item for sublist in supports for item in sublist]
            for support in supports:
                support = types.GroundingSupport(**support)
                indices = support.grounding_chunk_indices
                segment = support.segment
                if not (indices and segment):
                    continue
                segment_text = segment.text
                if not segment_text:
                    continue
                # Using a shortened version because user could edit the assistant message in the front-end.
                # If citation segment get's edited, then the markers would not be removed. Shortening reduces the
                # chances of this happening.
                segment_end = segment_text[-32:]
                if segment_end in processed:
                    continue
                processed.add(segment_end)
                citation_markers = ''.join(f'[{index + 1}]' for index in indices)
                # Find the position of the citation markers in the text
                pos = text.find(segment_text + citation_markers)
                if pos != -1:
                    # Remove the citation markers
                    text = text[: pos + len(segment_text)] + text[pos + len(segment_text) + len(citation_markers) :]
        trim = len(original_text) - len(text)
        log.debug(
            f'Citation removal finished. Returning text str that is {trim} character shorter than the original input.'
        )
        return text


# region Valves

# Thinking level names accepted in THINKING_CONFIG_RULES. Keep in sync with
# `types.ThinkingLevel` (minus THINKING_LEVEL_UNSPECIFIED). XHIGH needs google-genai>=3.3.0.
_THINKING_LEVELS: Final[tuple[str, ...]] = ('MINIMAL', 'LOW', 'MEDIUM', 'HIGH', 'XHIGH')

_VALVE_DESCRIPTIONS: Final[dict[str, str]] = {
    # Auth & API Keys
    'GEMINI_FREE_API_KEY': 'Free Gemini Developer API key.',
    'GEMINI_PAID_API_KEY': 'Paid Gemini Developer API key.',
    'USER_MUST_PROVIDE_AUTH_CONFIG': (
        'Require all users (including admins) to provide their own authentication credentials via `UserValves`.\n\n'
        'Setting this to `True` prevents non-whitelisted users from using Vertex AI.'
    ),
    'AUTH_WHITELIST': (
        'Comma-separated list of user email addresses allowed to bypass `USER_MUST_PROVIDE_AUTH_CONFIG`'
        ' and use default system credentials.'
    ),
    'GEMINI_API_BASE_URL': 'Custom base URL for calling the Gemini API.',
    # Vertex AI
    'USE_VERTEX_AI': (
        'Whether to use Google Cloud Vertex AI instead of the standard Gemini API.\n\n'
        '*Requires `VERTEX_PROJECT` to be set.*'
    ),
    'VERTEX_PROJECT': 'Google Cloud project ID to use with Vertex AI.',
    'VERTEX_LOCATION': 'Google Cloud region/location for Vertex AI (e.g., `global`, `us-central1`).',
    # Routing & Fallback
    'ENABLE_FREE_TIER_FALLBACK': (
        'Automatically switch to the Paid API if a Free API request fails due to quota limits (`429`)'
        ' or model overload (`503`).\n\n'
        '*Requires both Free and Paid API keys to be configured.*'
    ),
    'TASK_MODEL_ROUTING': (
        'Determines API routing strategy for task models (e.g. title generation):\n'
        '- `only_free`: Use only the Free API.\n'
        '- `free_fallback`: Try Free API first, fallback to Paid on failure.\n'
        '- `only_paid`: Bypass Free API and use Paid API directly (or Vertex AI if enabled).\n'
        '- `match_main`: Follow the same routing logic as the main chat generation.'
    ),
    # Filtering & Cache
    'MODEL_WHITELIST': (
        'Comma-separated list of allowed model names.\n\n'
        'Supports `fnmatch` wildcard patterns: `*`, `?`, `[seq]`, `[!seq]`.'
    ),
    'MODEL_BLACKLIST': (
        'Comma-separated list of blacklisted model names.\n\n'
        'Supports `fnmatch` wildcard patterns: `*`, `?`, `[seq]`, `[!seq]`.'
    ),
    'CACHE_MODELS': (
        'Whether to cache available models on startup and refresh only when whitelist or blacklist rules change.'
    ),
    # Features & Execution Parameters
    'THINKING_CONFIG_RULES': (
        'Thinking parameter configuration. Can be an `int` (budget), a level `str`'
        ' (`MINIMAL`, `LOW`, `MEDIUM`, `HIGH`, `XHIGH`), `None`,'
        ' or a JSON string mapping model name regex patterns to budget (`int`) or level (`str`).\n\n'
        'When using a JSON string mapping, **key order matters:** the first matching regex pattern is used,'
        ' so place more specific patterns before broader catch-all patterns.\n\n'
        'For details on backend defaults and model support, see [Google Cloud Thinking Docs]'
        '(https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/thinking#budget).'
    ),
    'SHOW_THINKING_SUMMARY': 'Whether to display the thinking process summary in responses (Gemini 2.5 and 3 models).',
    'USE_FILES_API': (
        'Whether to use the Google Files API for uploading files (enables caching and performance benefits).\n\n'
        'If disabled, raw file bytes are sent directly in request payloads.'
    ),
    'PARSE_YOUTUBE_URLS': (
        'Whether to parse YouTube video URLs from user messages and provide content as context.\n\n'
        'If disabled, YouTube links are treated as plain text.'
    ),
    'USE_ENTERPRISE_SEARCH': (
        'Enable Enterprise Search tool allowing models to fetch and ground content from specified web URLs.'
    ),
    'MAPS_GROUNDING_COORDINATES': (
        'Latitude and longitude coordinates for location-aware Google Maps grounding.\n\n'
        'Expected format: `latitude,longitude` (e.g., `40.7128,-74.0060`).'
    ),
    'IMAGE_RESOLUTION': (
        'Output resolution for generated images.\n\n'
        "If set to `None`, Google's backend uses its default value (typically `1K`).\n\n"
        '`8K` is only supported by Nano Banana 3. Resolutions above `1K` force a non-streaming request.'
    ),
    'IMAGE_BACKGROUND': (
        'Background transparency for generated images, on models that support it (e.g. Nano Banana 3):\n'
        '- `AUTO`: the model picks a transparent or opaque background from the prompt and input images.\n'
        '- `TRANSPARENT`: always return a transparent RGBA PNG.\n'
        '- `OPAQUE`: always return an opaque image.\n\n'
        "If set to `None`, the field is not sent and Google's backend uses `AUTO`."
        ' Ignored for models that do not declare `image_generation.background` in the model config.'
    ),
    'IMAGE_TASK': (
        'Special image task, on models that support it (e.g. Nano Banana 3):\n'
        '- `UPSCALE`: upscale the images attached to the latest message (or, if none are attached, the images'
        ' generated in the previous reply) to `IMAGE_RESOLUTION` (`2K`, `4K` or `8K`; `2K` if unset)'
        ' without changing their content. The message text is not sent.\n'
        '- `SVG_LAYERING`: generate a layered, editable SVG plus a PNG preview. Only the latest message is sent.\n\n'
        'Tools such as Google Search are turned off for these tasks. Meant to be set as a custom parameter'
        ' on a workspace model (e.g. an "Upscaler" model built on Nano Banana 3).'
    ),
    'IMAGE_SEARCH_GROUNDING': (
        'When Google Search grounding is on, also let image models that support it search for images'
        ' (Nano Banana 3, Nano Banana 2.1, Gemini 3.1 Flash Image) and use them as visual context.\n\n'
        'Each search query is billed. Image search cannot be used to search for people.'
    ),
    'IMAGE_ASPECT_RATIO': (
        'Aspect ratio for image generation.\n\n'
        "If set to `None`, Google's backend uses its default value (matching aspect ratio for image editing,"
        ' or `1:1` otherwise).'
    ),
}


def _format_valve_desc(text: str, default: Any = None, is_user: bool = False) -> str:
    """Formats Markdown descriptions for Valves and UserValves fields."""
    text = text.strip()
    sep = '\n\n---\n\n'
    if is_user:
        return f"{text}\n\n*If not set, the admin's setting is used.*{sep}"
    formatted_default = f'`{default}`' if default is not None else '`None`'
    return f'{text}\n\n**Default:** {formatted_default}{sep}'


def _admin_field(name: str, default: Any = None, admin_section_start: bool = False) -> Any:
    """Helper to construct a Pydantic Field with default value and formatted admin description."""
    raw_desc = _VALVE_DESCRIPTIONS.get(name, '')
    desc = _format_valve_desc(raw_desc, default=default)
    if admin_section_start:
        desc = f'{desc}### Admin-Only Options'
    return Field(default=default, description=desc)


class _SharedValves(BaseModel):
    """Base model holding user-configurable options and shared field validators."""

    GEMINI_FREE_API_KEY: str | None = _admin_field('GEMINI_FREE_API_KEY')
    GEMINI_PAID_API_KEY: str | None = _admin_field('GEMINI_PAID_API_KEY')
    GEMINI_API_BASE_URL: str | None = _admin_field('GEMINI_API_BASE_URL')
    USE_VERTEX_AI: bool = _admin_field('USE_VERTEX_AI', False)
    VERTEX_PROJECT: str | None = _admin_field('VERTEX_PROJECT')
    VERTEX_LOCATION: str = _admin_field('VERTEX_LOCATION', 'global')
    ENABLE_FREE_TIER_FALLBACK: bool = _admin_field('ENABLE_FREE_TIER_FALLBACK', False)
    TASK_MODEL_ROUTING: Literal[
        'only_free',
        'free_fallback',
        'only_paid',
        'match_main',
    ] = _admin_field('TASK_MODEL_ROUTING', 'match_main')
    THINKING_CONFIG_RULES: StrictInt | StrictStr | None = _admin_field('THINKING_CONFIG_RULES', '{"$a": 0}')
    SHOW_THINKING_SUMMARY: bool = _admin_field('SHOW_THINKING_SUMMARY', True)
    USE_FILES_API: bool = _admin_field('USE_FILES_API', True)
    PARSE_YOUTUBE_URLS: bool = _admin_field('PARSE_YOUTUBE_URLS', True)
    MAPS_GROUNDING_COORDINATES: str | None = _admin_field('MAPS_GROUNDING_COORDINATES')
    IMAGE_RESOLUTION: Literal['512PX', '1K', '2K', '4K', '8K'] | None = _admin_field('IMAGE_RESOLUTION')
    IMAGE_BACKGROUND: Literal['AUTO', 'TRANSPARENT', 'OPAQUE'] | None = _admin_field('IMAGE_BACKGROUND')
    IMAGE_TASK: Literal['UPSCALE', 'SVG_LAYERING'] | None = _admin_field('IMAGE_TASK')
    IMAGE_SEARCH_GROUNDING: bool = _admin_field('IMAGE_SEARCH_GROUNDING', False)
    IMAGE_ASPECT_RATIO: (
        Literal[
            '1:1',
            '1:4',
            '1:8',
            '2:3',
            '3:2',
            '3:4',
            '4:1',
            '4:3',
            '4:5',
            '5:4',
            '8:1',
            '9:16',
            '16:9',
            '21:9',
        ]
        | None
    ) = _admin_field('IMAGE_ASPECT_RATIO', admin_section_start=True)

    @field_validator('THINKING_CONFIG_RULES', mode='after')
    @classmethod
    def validate_thinking_config_rules(cls, v: StrictInt | StrictStr | None) -> StrictInt | StrictStr | None:
        """Validates THINKING_CONFIG_RULES as an int (>= -1), level str, JSON str dict, or None."""
        if v is None:
            return v

        if isinstance(v, bool):
            raise ValueError('Thinking budget must be an integer, not a boolean.')

        if isinstance(v, int):
            if v < -1:
                raise ValueError('Thinking budget integer must be -1 or greater.')
            return v

        if isinstance(v, str):
            s = v.strip()
            if not s:
                return v

            if s.upper() in _THINKING_LEVELS:
                return v

            try:
                data = json.loads(s)
            except json.JSONDecodeError:
                data = None

            if isinstance(data, dict):
                try:
                    for key, val in data.items():
                        re.compile(key)
                        if isinstance(val, bool):
                            raise ValueError(f"Value for pattern '{key}' must be an int or str, got bool.")
                        if isinstance(val, int):
                            if val < -1:
                                raise ValueError(f"Budget for pattern '{key}' must be -1 or greater.")
                        elif isinstance(val, str):
                            val_str = val.strip()
                            if val_str.upper() not in _THINKING_LEVELS:
                                try:
                                    num = int(val_str)
                                except ValueError:
                                    raise ValueError(
                                        f"Value for pattern '{key}' must be an int (>= -1), "
                                        f'numeric string (>= -1), or level string '
                                        f'({"/".join(_THINKING_LEVELS)}). Got: {val!r}'
                                    ) from None
                                if num < -1:
                                    raise ValueError(f"Budget for pattern '{key}' must be -1 or greater.")
                        else:
                            raise ValueError(
                                f"Value for pattern '{key}' must be an int or str, got {type(val).__name__}."
                            )
                except re.error as e:
                    raise ValueError(f'Invalid regex pattern in THINKING_CONFIG_RULES JSON dict: {e}') from e
                return v

            # If JSON parsing produced a non-dict or failed, treat as a numeric string.
            try:
                val_int = int(s)
            except ValueError:
                raise ValueError(
                    f'THINKING_CONFIG_RULES must be an int (>= -1), level str ({", ".join(_THINKING_LEVELS)}), '
                    f'a valid JSON object mapping regex patterns to int/str, or None. Got: {v!r}'
                ) from None
            if val_int < -1:
                raise ValueError('Thinking budget integer must be -1 or greater.')
            return v

        raise ValueError(
            f'Invalid type for THINKING_CONFIG_RULES: {type(v).__name__}. Expected int (>= -1), str, or None.'
        )

    @field_validator('IMAGE_BACKGROUND', 'IMAGE_TASK', mode='before')
    @classmethod
    def normalize_image_enum(cls, v: Any) -> Any:
        """Accepts `transparent`/`Transparent` etc. (chat params are typed by hand) by upper-casing strings."""
        return v.strip().upper() if isinstance(v, str) else v

    @field_validator('MAPS_GROUNDING_COORDINATES', mode='after')
    @classmethod
    def validate_coordinates_format(cls, v: str | None):
        """Reusable validator for 'latitude,longitude' format."""
        if v is not None and v != '':
            try:
                parts = v.split(',')
                if len(parts) != 2:
                    raise ValueError('Must contain exactly two parts separated by a comma.')

                lat_str, lon_str = parts
                lat = float(lat_str.strip())
                lon = float(lon_str.strip())

                if not (-90 <= lat <= 90):
                    raise ValueError('Latitude must be between -90 and 90.')
                if not (-180 <= lon <= 180):
                    raise ValueError('Longitude must be between -180 and 180.')
            except (ValueError, TypeError) as e:
                raise ValueError(
                    f"Invalid format for MAPS_GROUNDING_COORDINATES: '{v}'. "
                    f"Expected 'latitude,longitude' (e.g., '40.7128,-74.0060'). Original error: {e}"
                )
        return v


def _generate_user_valves(shared_cls: type[BaseModel]) -> type[BaseModel]:
    """Generates Pipe.UserValves model from _SharedValves with Optional fields and user descriptions."""
    fields: dict[str, Any] = {}
    for name, field_info in shared_cls.model_fields.items():
        raw_desc = _VALVE_DESCRIPTIONS.get(name, '')
        user_desc = _format_valve_desc(raw_desc, is_user=True)

        ann = field_info.annotation
        if get_origin(ann) is Literal:
            args = get_args(ann)
            user_ann = (
                Literal[(*args, '')] | None if '' not in args else ann | None  # type: ignore[operator]
            )
        elif ann is not None:
            user_ann = ann | None
        else:
            user_ann = Any

        fields[name] = (user_ann, Field(default=None, description=user_desc))

    return create_model('UserValves', __base__=shared_cls, **fields)  # type: ignore[call-overload]


# endregion Valves


class Pipe:
    class Valves(_SharedValves):
        USER_MUST_PROVIDE_AUTH_CONFIG: bool = _admin_field('USER_MUST_PROVIDE_AUTH_CONFIG', False)
        AUTH_WHITELIST: str | None = _admin_field('AUTH_WHITELIST')
        MODEL_WHITELIST: str = _admin_field('MODEL_WHITELIST', '*')
        MODEL_BLACKLIST: str | None = _admin_field('MODEL_BLACKLIST')
        CACHE_MODELS: bool = _admin_field('CACHE_MODELS', True)
        USE_ENTERPRISE_SEARCH: bool = _admin_field('USE_ENTERPRISE_SEARCH', False)

    UserValves = _generate_user_valves(_SharedValves)

    def __init__(self):
        self.valves = self.Valves()
        self.file_content_cache = SimpleMemoryCache(serializer=NullSerializer())
        self.file_id_to_hash_cache = SimpleMemoryCache(serializer=NullSerializer())
        log.success('Function has been initialized.')

    async def pipes(self) -> list[ModelData]:
        """Register all available Google models."""
        log.debug('pipes method has been called.')

        # Clear cache if caching is disabled
        if not self.valves.CACHE_MODELS:
            log.debug('CACHE_MODELS is False, clearing model cache.')
            cache_instance = getattr(self._get_genai_models, 'cache')
            await cast(BaseCache, cache_instance).clear()

        log.info('Fetching and filtering models from Google API.')
        # Get and filter models (potentially cached based on API key, base URL, white- and blacklist)
        try:
            client_args = self._prepare_client_args(self.valves)
            client_args += [self.valves.MODEL_WHITELIST, self.valves.MODEL_BLACKLIST]
            filtered_models = await self._get_genai_models(*client_args)
        except GenaiApiError:
            error_msg = 'Error getting the models from Google API, check the logs.'
            return [self._return_error_model(error_msg, exception=True)]

        log.info(f'Returning {len(filtered_models)} models to Open WebUI.')
        log.debug('Model list:', payload=[model['id'] for model in filtered_models])
        log.trace(
            'List of dicts that Pipe.pipes() will return:',
            payload=filtered_models,
            _log_truncation_enabled=False,
        )
        log.debug('pipes method has finished.')

        return filtered_models

    async def pipe(
        self,
        body: Body,
        __user__: UserData,
        __request__: Request,
        __metadata__: Metadata,
    ) -> AsyncGenerator[dict | str, None] | dict:

        # FIXME: emit closing status message if error happens
        log.debug(f'pipe method has been called. Gemini Manifold google_genai version is {VERSION}')
        log.trace('__metadata__:', payload=__metadata__)
        features = __metadata__.get('features', {}) or cast('Features', {})

        self._check_companion_filter_version(features)

        app_state: State = __request__.app.state
        model_config: dict[str, Any] = await self._wait_for_state_value(
            app_state,
            key='gemini_model_config',
            description='Gemini model configuration',
        )
        model_id = self._get_model_name(body)
        __metadata__['canonical_model_id'] = model_id

        options = _resolve_options(
            self.valves,
            __user__.get('valves'),
            __user__.get('email'),
            body,
            __metadata__,
        )

        if task_type := __metadata__.get('task'):
            log.info(f'{task_type=}, disabling event emissions, YouTube URL parsing and document processing.')
            # We disable YouTube parsing for task models to minimize latency and token costs,
            # as simple tasks like title or tag generation do not require video context.
            options.PARSE_YOUTUBE_URLS = False
            # TODO: disable tools. for now I assume that model will know to not use them even if enabled,
            # but if that's not the case then this needs to be addressed.
            # TODO: use the structured outputs feature to ensure a valid json at all times?

        execution_order = await self._determine_execution_order(
            options,
            __metadata__,
            model_config,
            features,
        )

        chat_id = __metadata__.get('chat_id')
        message_id = __metadata__.get('message_id')
        log.debug(f'Chat ID: {chat_id}, Message ID: {message_id}')

        event_emitter = await self._get_event_emitter(
            app_state=app_state,
            chat_id=chat_id,
            message_id=message_id,
            is_task=bool(__metadata__.get('task')),
        )

        for attempt_idx, tier in enumerate(execution_order):
            is_last_attempt = attempt_idx == len(execution_order) - 1

            # Create a "Tier-Specific" options object for this attempt.
            # We copy to ensure we don't pollute the original options or metadata.
            current_options = copy.copy(options)

            if tier == 'free':
                current_options.GEMINI_PAID_API_KEY = None
                current_options.USE_VERTEX_AI = False
                __metadata__['is_paid_api'] = False
            elif tier == 'paid':
                current_options.GEMINI_FREE_API_KEY = None
                current_options.USE_VERTEX_AI = False
                __metadata__['is_paid_api'] = True
            elif tier == 'vertex':
                current_options.USE_VERTEX_AI = True
                __metadata__['is_paid_api'] = True

            try:
                log.info(f'Starting generation attempt on tier: {tier}')

                # Execute the attempt. This encapsulates client creation,
                # file uploads (scoped to key), and the API call.
                return await self._execute_generation_attempt(
                    tier=tier,
                    options=current_options,
                    body=body,
                    __user__=__user__,
                    __metadata__=__metadata__,
                    __request__=__request__,
                    event_emitter=event_emitter,
                    model_config=model_config,
                )

            except Exception as e:
                error_str = str(e).upper()

                # We catch Quota (429), Permission (403), and Overload/Unavailable (503) errors.
                # 503 is crucial for Free Tier which has strict load balancing.
                is_fallback_eligible = (
                    '429' in error_str
                    or '403' in error_str
                    or '503' in error_str
                    or 'UNAVAILABLE' in error_str
                    or (isinstance(e, genai_errors.ClientError) and e.code in [429, 403])
                    or (isinstance(e, genai_errors.ServerError) and e.code in [503])
                )

                should_retry = not is_last_attempt and tier == 'free' and is_fallback_eligible

                if should_retry:
                    reason = 'quota exceeded' if '429' in error_str else 'model overloaded'
                    log.warning(f'Free Tier {reason} (Error: {e}). Switching to Paid API...')
                    event_emitter.emit_status(f'Free Tier {reason}, switching to Paid API...', done=False)
                    continue

                # If we can't retry, re-raise the error to stop execution
                log.error(f'Error during request execution (Tier: {tier}): {e}')
                raise e

        raise ValueError('Exhausted execution options without result.')

    # region 1. Helper methods inside the Pipe class

    # region 1.1 Client initialization
    @staticmethod
    @cache
    def _get_or_create_genai_client(
        free_api_key: str | None = None,
        paid_api_key: str | None = None,
        base_url: str | None = None,
        use_vertex_ai: bool | None = None,
        vertex_project: str | None = None,
        vertex_location: str | None = None,
    ) -> genai.Client:
        """
        Creates a genai.Client instance or retrieves it from cache.
        Raises GenaiApiError on failure.
        """

        # Prioritize the free key, then fall back to the paid key.
        api_key = free_api_key or paid_api_key

        if not vertex_project and not api_key:
            # FIXME: More detailed reason in the exception (tell user to set the API key).
            msg = 'Neither VERTEX_PROJECT nor a Gemini API key (free or paid) is set.'
            raise GenaiApiError(msg)

        if use_vertex_ai and vertex_project:
            kwargs = {
                'vertexai': True,
                'project': vertex_project,
                'location': vertex_location,
            }
            api = 'Vertex AI'
        else:  # Covers (use_vertex_ai and not vertex_project) OR (not use_vertex_ai)
            if use_vertex_ai and not vertex_project:
                log.warning('Vertex AI is enabled but no project is set. Using Gemini Developer API.')
            # This also implicitly covers the case where api_key might be None,
            # which is handled by the initial check or the SDK.
            kwargs = {
                'api_key': api_key,
                # google-genai>=3.0.0 defaults the Developer API to `v1`. Pin `v1beta` so the pipe keeps the
                # endpoints it was built against; e.g. the `gemini-*-latest` model aliases only exist on `v1beta`.
                'http_options': types.HttpOptions(base_url=base_url, api_version='v1beta'),
            }
            api = 'Gemini Developer API'

        try:
            client = genai.Client(**kwargs)
            log.success(f'{api} Genai client successfully initialized.')
            return client
        except Exception as e:
            raise GenaiApiError(f'{api} Genai client initialization failed: {e}') from e

    def _get_user_client(self, options: ResolvedOptions, user_email: str) -> genai.Client:
        user_whitelist = options.AUTH_WHITELIST.split(',') if options.AUTH_WHITELIST else []
        log.debug(
            f'User whitelist: {user_whitelist}, user email: {user_email}, '
            f'USER_MUST_PROVIDE_AUTH_CONFIG: {options.USER_MUST_PROVIDE_AUTH_CONFIG}'
        )
        if options.USER_MUST_PROVIDE_AUTH_CONFIG and user_email not in user_whitelist:
            if not options.GEMINI_FREE_API_KEY and not options.GEMINI_PAID_API_KEY:
                error_msg = (
                    'User must provide their own authentication configuration. '
                    'Please set GEMINI_FREE_API_KEY or GEMINI_PAID_API_KEY in UserValves,'
                    ' model parameters or chat parameters.'
                )
                raise ValueError(error_msg)
        try:
            client_args = self._prepare_client_args(options)
            client = self._get_or_create_genai_client(*client_args)
        except GenaiApiError as e:
            error_msg = f'Failed to initialize genai client for user {user_email}: {e}'
            # FIXME: include correct traceback.
            raise ValueError(error_msg) from e
        return client

    @staticmethod
    def _prepare_client_args(
        source_valves: Pipe.Valves | _SharedValves,
    ) -> list[str | bool | None]:
        """Prepares arguments for _get_or_create_genai_client from source_valves."""
        ATTRS = [
            'GEMINI_FREE_API_KEY',
            'GEMINI_PAID_API_KEY',
            'GEMINI_API_BASE_URL',
            'USE_VERTEX_AI',
            'VERTEX_PROJECT',
            'VERTEX_LOCATION',
        ]
        return [getattr(source_valves, attr, None) for attr in ATTRS]

    # endregion 1.1 Client initialization

    # region 1.2 Model retrival from Google API

    @cached()  # aiocache.cached for async method
    async def _get_genai_models(
        self,
        free_api_key: str | None = None,
        paid_api_key: str | None = None,
        base_url: str | None = None,
        use_vertex_ai: bool | None = None,
        vertex_project: str | None = None,
        vertex_location: str | None = None,
        whitelist_str: str = '*',
        blacklist_str: str | None = None,
    ) -> list[ModelData]:
        """
        Gets valid Google models from API(s) and filters them.
        If use_vertex_ai, vertex_project, and api_key are all provided,
        models are fetched from both Vertex AI and Gemini Developer API and merged.
        """
        all_raw_models: list[types.Model] = []

        # Condition for fetching from both sources
        fetch_both = bool(use_vertex_ai and vertex_project and (free_api_key or paid_api_key))

        if fetch_both:
            log.info('Attempting to fetch models from both Gemini Developer API and Vertex AI.')
            gemini_models_list: list[types.Model] = []
            vertex_models_list: list[types.Model] = []

            # TODO: perf, consider parallelizing these two fetches
            # 1. Fetch from Gemini Developer API
            try:
                gemini_client = self._get_or_create_genai_client(
                    free_api_key=free_api_key,
                    paid_api_key=paid_api_key,
                    base_url=base_url,
                    use_vertex_ai=False,  # Explicitly target Gemini API
                    vertex_project=None,
                    vertex_location=None,
                )
                gemini_models_list = await self._fetch_models_from_client_internal(
                    gemini_client, 'Gemini Developer API'
                )
            except GenaiApiError as e:
                log.warning(f'Failed to initialize or retrieve models from Gemini Developer API: {e}')
            except Exception as e:
                log.warning(
                    f'An unexpected error occurred with Gemini Developer API models: {e}',
                    exc_info=True,
                )

            # 2. Fetch from Vertex AI
            try:
                vertex_client = self._get_or_create_genai_client(
                    use_vertex_ai=True,  # Explicitly target Vertex AI
                    vertex_project=vertex_project,
                    vertex_location=vertex_location,
                    base_url=base_url,  # Pass base_url for potential Vertex custom endpoints
                )
                vertex_models_list = await self._fetch_models_from_client_internal(vertex_client, 'Vertex AI')
            except GenaiApiError as e:
                log.warning(f'Failemodel_configd to initialize or retrieve models from Vertex AI: {e}')
            except Exception as e:
                log.warning(
                    f'An unexpected error occurred with Vertex AI models: {e}',
                    exc_info=True,
                )

            # 3. Combine and de-duplicate
            # Prioritize models from Gemini Developer API in case of ID collision
            combined_models_dict: dict[str, types.Model] = {}

            for model in gemini_models_list:
                if model.name:
                    model_id = self._strip_api_prefix(model.name)
                    if model_id and model_id not in combined_models_dict:
                        combined_models_dict[model_id] = model
                else:
                    log.trace(f'Gemini model without a name encountered: {model.display_name or "N/A"}')

            for model in vertex_models_list:
                if model.name:
                    model_id = self._strip_api_prefix(model.name)
                    if model_id:
                        if model_id not in combined_models_dict:
                            combined_models_dict[model_id] = model
                        else:
                            log.info(
                                f"Duplicate model ID '{model_id}' from Vertex AI already sourced from"
                                ' Gemini API. Keeping Gemini API version.'
                            )
                else:
                    log.trace(f'Vertex AI model without a name encountered: {model.display_name or "N/A"}')

            all_raw_models = list(combined_models_dict.values())

            log.info(
                f'Fetched {len(gemini_models_list)} models from Gemini API, '
                f'{len(vertex_models_list)} from Vertex AI. '
                f'Combined to {len(all_raw_models)} unique models.'
            )

            if not all_raw_models and (gemini_models_list or vertex_models_list):
                log.warning(
                    'Models were fetched but resulted in an empty list after de-duplication,'
                    ' possibly due to missing names or empty/duplicate IDs.'
                )

            if not all_raw_models and not gemini_models_list and not vertex_models_list:
                raise GenaiApiError(
                    'Failed to retrieve models: Both Gemini Developer API and Vertex AI attempts yielded no models.'
                )

        else:  # Single source logic
            # Determine if we are effectively using Vertex AI or Gemini API
            # This depends on user's config (use_vertex_ai) and availability of project/key
            client_target_is_vertex = bool(use_vertex_ai and vertex_project)
            client_source_name = 'Vertex AI' if client_target_is_vertex else 'Gemini Developer API'
            log.info(f'Attempting to fetch models from a single source: {client_source_name}.')

            try:
                client = self._get_or_create_genai_client(
                    free_api_key=free_api_key,
                    paid_api_key=paid_api_key,
                    base_url=base_url,
                    use_vertex_ai=client_target_is_vertex,  # Pass the determined target
                    vertex_project=vertex_project if client_target_is_vertex else None,
                    vertex_location=(vertex_location if client_target_is_vertex else None),
                )
                all_raw_models = await self._fetch_models_from_client_internal(client, client_source_name)

                if not all_raw_models:
                    raise GenaiApiError(
                        f'No models retrieved from {client_source_name}. This could be due to an'
                        ' API error, network issue, or no models being available.'
                    )

            except GenaiApiError as e:
                raise GenaiApiError(f'Failed to get models from {client_source_name}: {e}') from e
            except Exception as e:
                log.error(
                    f'An unexpected error occurred while configuring client or fetching models'
                    f' from {client_source_name}: {e}',
                    exc_info=True,
                )
                raise GenaiApiError(
                    f'An unexpected error occurred while retrieving models from {client_source_name}: {e}'
                ) from e

        # --- Common processing for all_raw_models ---

        if not all_raw_models:
            log.warning('No models available after attempting all configured sources.')
            return []

        log.info(f'Processing {len(all_raw_models)} unique raw models.')

        generative_models: list[types.Model] = []
        for model in all_raw_models:
            if model.name is None:
                log.trace(f'Skipping model with no name during generative filter: {model.display_name or "N/A"}')
                continue
            actions = model.supported_actions
            if actions is None or 'generateContent' in actions:  # Includes models if actions is None (e.g., Vertex)
                generative_models.append(model)
            else:
                log.trace(
                    f"Model '{model.name}' (ID: {self._strip_api_prefix(model.name)}) skipped,"
                    f' not generative (actions: {actions}).'
                )

        if not generative_models:
            log.warning('No generative models found after filtering all retrieved models.')
            return []

        def match_patterns(name_to_check: str, list_of_patterns_str: str | None) -> bool:
            if not list_of_patterns_str:
                return False
            patterns = [
                pat for pat in list_of_patterns_str.replace(' ', '').split(',') if pat
            ]  # Ensure pat is not empty
            return any(fnmatch.fnmatch(name_to_check, pat) for pat in patterns)

        filtered_models_data: list[ModelData] = []
        for model in generative_models:
            # model.name is guaranteed non-None by generative_models filter logic
            assert model.name is not None
            stripped_name = self._strip_api_prefix(model.name)

            if not stripped_name:
                log.warning(
                    f"Model '{model.name}' (display: {model.display_name}) resulted in an empty ID"
                    ' after stripping. Skipping.'
                )
                continue

            passes_whitelist = not whitelist_str or match_patterns(stripped_name, whitelist_str)
            passes_blacklist = not blacklist_str or not match_patterns(stripped_name, blacklist_str)

            if passes_whitelist and passes_blacklist:
                filtered_models_data.append(
                    {
                        'id': stripped_name,
                        'name': model.display_name or stripped_name,
                        'description': model.description,
                    }
                )
            else:
                log.trace(
                    f"Model ID '{stripped_name}' filtered out by whitelist/blacklist. "
                    f'Whitelist match: {passes_whitelist}, Blacklist pass: {passes_blacklist}'
                )

        log.info(
            f'Filtered {len(generative_models)} generative models down to {len(filtered_models_data)}'
            ' models based on white/blacklists.'
        )
        return filtered_models_data

    # TODO: Use cache for this method too?
    async def _fetch_models_from_client_internal(self, client: genai.Client, source_name: str) -> list[types.Model]:
        """Helper to fetch models from a given client and handle common exceptions."""
        try:
            google_models_pager = await client.aio.models.list(
                config={'query_base': True}  # Fetch base models by default
            )
            models = [model async for model in google_models_pager]
            log.info(f'Retrieved {len(models)} models from {source_name}.')
            log.trace(f'All models returned by {source_name}:', payload=models)  # Can be verbose
            return models
        except Exception as e:
            log.error(f'Retrieving models from {source_name} failed: {e}')
            # Return empty list; caller decides if this is fatal for the whole operation.
            return []

    @staticmethod
    def _return_error_model(error_msg: str, warning: bool = False, exception: bool = True) -> ModelData:
        """Returns a placeholder model for communicating error inside the pipes method to the front-end."""
        if warning:
            log.opt(depth=1, exception=False).warning(error_msg)
        else:
            log.opt(depth=1, exception=exception).error(error_msg)
        return {
            'id': 'error',
            'name': '[gemini_manifold] ' + error_msg,
            'description': error_msg,
        }

    @staticmethod
    def _strip_api_prefix(model_name: str) -> str:
        """
        Extract the model identifier by removing API resource prefixes.
        e.g., "models/gemini-3.8-flash" -> "gemini-3.8-flash"
        e.g., "publishers/google/models/gemini-3.1-pro-preview" -> "gemini-3.1-pro-preview"
        Does NOT handle the manifold pipe prefix (e.g. "gemini_manifold_google_genai.").
        """
        # Remove everything up to the last '/'
        return model_name.split('/')[-1]

    @staticmethod
    def _get_model_name(body: Body) -> str:
        """
        Extracts the canonical model name from the request body.

        Handles standard model names and custom workspace models by prioritizing
        the base_model_id found in metadata.

        Args:
            body: The request body dictionary.

        Returns:
            The canonical model name (prefix removed).
        """
        # 1. Get the initially requested model name from the top level
        effective_model_name: str = body.get('model', '')
        initial_model_name = effective_model_name
        base_model_name = None

        # 2. Check for a base model ID in the metadata for custom models
        if metadata := body.get('metadata'):
            # Safely navigate the nested structure: metadata -> model -> info -> base_model_id
            base_model_name = metadata.get('model', {}).get('info', {}).get('base_model_id', None)
            # If a base model ID is found, it overrides the initially requested name
            if base_model_name:
                effective_model_name = base_model_name

        # 3. Create the canonical model name by removing the manifold prefix
        canonical_model_name = effective_model_name.replace('gemini_manifold_google_genai.', '')

        # 4. Log the relevant names for debugging purposes
        log.debug(
            f"Model Name Extraction: initial='{initial_model_name}', "
            f"base='{base_model_name}', effective='{effective_model_name}', "
            f"canonical='{canonical_model_name}'"
        )

        # 5. Return only the canonical name
        return canonical_model_name

    @staticmethod
    def _is_image_model(model_id: str, config: dict) -> bool:
        """Check if the model is an image generation model using provided config."""
        if model_id in config:
            return config[model_id].get('capabilities', {}).get('image_generation', False)

        return False

    @staticmethod
    def _needs_non_streaming_call(
        is_image_model: bool, image_resolution: str | None, image_task: str | None = None
    ) -> bool:
        """Whether a request must use the non-streaming SDK call because it asks for a high-resolution image.

        Image tasks always do: upscaling outputs at least 2K, and layered SVG output is one large part.

        google-genai<3.8 read streamed SSE lines with a 4 MiB line limit, so a high-resolution image
        (one base64 line) raised aiohttp's "chunk too big" error. 3.8 splits lines itself without a limit,
        but streaming gains nothing for images (they arrive in one chunk), so they keep the non-streaming call.
        Only image models are affected: IMAGE_RESOLUTION is a global option and must not turn off
        streaming for text models.
        """
        return bool(image_task) or (is_image_model and image_resolution in ('2K', '4K', '8K'))

    @staticmethod
    def _parse_gemini_version(model_id: str) -> float:
        """Extracts the Gemini model version number from model ID.

        If not a Gemini model or version is missing, logs a warning and returns 3.0.
        """
        model_id_lower = model_id.lower()
        if 'gemini' in model_id_lower:
            match = re.search(r'gemini-(\d+(?:\.\d+)?)', model_id_lower)
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    pass

        log.warning(
            f"Model '{model_id}' is either not a Gemini model or missing a standard version number. "
            'Treating as Gemini 3+ model.'
        )
        return 3.0

    # endregion 1.2 Model retrival from Google API

    # region 1.3 GenerateContentConfig assembly

    @classmethod
    def _resolve_thinking_config(cls, rules_val: int | str | None, model_id: str) -> tuple[int | None, str | None]:
        """Evaluates THINKING_CONFIG_RULES (int, level str, or JSON regex dict) against model_id
        to determine default budget/level."""
        if rules_val is None:
            return None, None

        if isinstance(rules_val, int):
            return rules_val, None

        if isinstance(rules_val, str):
            s = rules_val.strip()
            if not s:
                return None, None

            if s.upper() in _THINKING_LEVELS:
                level = s.upper()
                model_version = cls._parse_gemini_version(model_id)
                if model_version < 3.0:
                    log.warning(
                        f"Model '{model_id}' (version {model_version}) is older than Gemini 3"
                        ' and does not support thinking_level. '
                        f"Specified level '{level}'. Falling back to API default."
                    )
                    return None, None
                return None, level

            try:
                budget = int(s)
                return budget, None
            except ValueError:
                pass

            try:
                rules = json.loads(s)
                if not isinstance(rules, dict):
                    return None, None
            except Exception as e:
                log.warning(f'Failed to parse THINKING_CONFIG_RULES JSON: {e}')
                return None, None

            matching_hits: list[tuple[str, int | str]] = []
            for pattern, val in rules.items():
                try:
                    if re.search(pattern, model_id):
                        matching_hits.append((pattern, val))
                except re.error as e:
                    log.warning(f"Invalid regex pattern '{pattern}' in THINKING_CONFIG_RULES: {e}")

            if not matching_hits:
                return None, None

            model_version = cls._parse_gemini_version(model_id)
            is_under_v3 = model_version < 3.0

            level_hits: list[str] = []
            budget_hits: list[int] = []

            for _, val in matching_hits:
                if isinstance(val, int):
                    budget_hits.append(val)
                elif isinstance(val, str):
                    v_str = val.strip()
                    if v_str.upper() in _THINKING_LEVELS:
                        level_hits.append(v_str.upper())
                    else:
                        try:
                            budget_hits.append(int(v_str))
                        except ValueError:
                            pass

            if is_under_v3:
                if budget_hits:
                    return budget_hits[0], None
                elif level_hits:
                    log.warning(
                        f"Model '{model_id}' (version {model_version}) is older than Gemini 3"
                        ' and does not support thinking_level. '
                        f"Regex hit specified level '{level_hits[0]}',"
                        ' but no budget rule hit. Falling back to API default.'
                    )
                    return None, None
            else:
                if level_hits:
                    return None, level_hits[0]
                elif budget_hits:
                    return budget_hits[0], None

        return None, None

    @staticmethod
    def _get_image_generation_config(model_id: str, config: dict) -> dict[str, Any]:
        """Returns the model's `image_generation` block from the model config, or an empty dict."""
        image_cfg = (config.get(model_id) or {}).get('image_generation') or {}
        return image_cfg if isinstance(image_cfg, dict) else {}

    @staticmethod
    def _check_thinking_level(
        model_id: str, config: dict, level: str | None, event_emitter: EventEmitter
    ) -> str | None:
        """Drops a thinking level the model does not support, so the API uses the model's default level.

        Models can list the levels they support in `thinking_levels` (e.g. Nano Banana 3 takes MINIMAL, MEDIUM and
        HIGH); models without the list get any level.
        """
        allowed = (config.get(model_id) or {}).get('thinking_levels')
        if level is None or not isinstance(allowed, list) or level in allowed:
            return level
        _log_and_toast(
            event_emitter,
            f"Thinking level '{level}' is not supported by '{model_id}' (supported: {', '.join(allowed)}). "
            "Using the model's default level.",
        )
        return None

    @staticmethod
    def _resolve_image_task(
        model_id: str, image_cfg: dict[str, Any], image_task: str | None, event_emitter: EventEmitter
    ) -> str | None:
        """Returns IMAGE_TASK if the model declares it in `image_generation.tasks`, else None."""
        if not image_task:
            return None
        if not image_cfg:
            log.debug(f"Model '{model_id}' is not an image model; ignoring IMAGE_TASK={image_task}.")
            return None
        tasks = image_cfg.get('tasks')
        if not isinstance(tasks, list) or image_task not in tasks:
            _log_and_toast(
                event_emitter, f"Model '{model_id}' does not support IMAGE_TASK {image_task}; generating normally."
            )
            return None
        return image_task

    @staticmethod
    def _build_upscale_image_config(options: ResolvedOptions, event_emitter: EventEmitter) -> types.ImageConfig:
        """ImageConfig for direct upsampling: the task and the target size only.

        Upsampling keeps each input's aspect ratio (sending one is a 400) and supports 2K, 4K and 8K, defaulting to 2K.
        The background is left to the API default (AUTO), which decides from the input's alpha channel.
        """
        image_config_kwargs: dict[str, Any] = {'task': 'UPSCALE'}
        resolution = options.IMAGE_RESOLUTION
        if resolution in ('2K', '4K', '8K'):
            image_config_kwargs['image_size'] = resolution
        elif resolution:
            _log_and_toast(
                event_emitter,
                f'Upscaling supports 2K, 4K and 8K; ignoring IMAGE_RESOLUTION {resolution} and upscaling to 2K.',
                'info',
            )
        if options.IMAGE_ASPECT_RATIO:
            log.info(
                f"Upscaling keeps each image's aspect ratio; ignoring IMAGE_ASPECT_RATIO {options.IMAGE_ASPECT_RATIO}."
            )
        return types.ImageConfig(**image_config_kwargs)

    @staticmethod
    def _build_task_image_config(
        model_id: str,
        image_cfg: dict[str, Any],
        options: ResolvedOptions,
        event_emitter: EventEmitter,
        image_task: str | None,
    ) -> types.ImageConfig | None:
        """Builds the ImageConfig for an image model, with `task` set when an IMAGE_TASK is requested."""
        if image_task == 'UPSCALE':
            return Pipe._build_upscale_image_config(options, event_emitter)
        image_config = Pipe._build_image_config(model_id, image_cfg, options, event_emitter)
        if image_task:
            image_config = (image_config or types.ImageConfig()).model_copy(update={'task': image_task})
        return image_config

    @staticmethod
    def _finish_image_task_config(
        gen_content_conf: types.GenerateContentConfig, image_task: str, features: dict, event_emitter: EventEmitter
    ) -> types.GenerateContentConfig:
        """Final config changes for an image task: tools are not supported, and upscaling returns images only."""
        if features.get('google_search_tool') or features.get('google_code_execution'):
            _log_and_toast(event_emitter, f'Tools are not supported with IMAGE_TASK {image_task}; turned off.')
        if image_task == 'UPSCALE':
            gen_content_conf.response_modalities = ['IMAGE']
        return gen_content_conf

    @classmethod
    def _build_google_search(
        cls, model_id: str, config: dict, options: ResolvedOptions, is_vertex_ai: bool = False
    ) -> types.GoogleSearch:
        """Google Search tool, with image search added when IMAGE_SEARCH_GROUNDING is on and the model supports it.

        Image search is only sent on the Gemini Developer API, the API it is documented for.
        """
        if not options.IMAGE_SEARCH_GROUNDING:
            return types.GoogleSearch()
        if is_vertex_ai:
            log.info('IMAGE_SEARCH_GROUNDING is only used with the Gemini Developer API; using web search only.')
            return types.GoogleSearch()
        if cls._get_image_generation_config(model_id, config).get('image_search') is not True:
            log.info(f"Model '{model_id}' does not declare `image_generation.image_search`; using web search only.")
            return types.GoogleSearch()
        log.info('Google Search grounding uses web search and image search.')
        return types.GoogleSearch(
            search_types=types.SearchTypes(web_search=types.WebSearch(), image_search=types.ImageSearch())
        )

    @staticmethod
    def _build_image_config(
        model_id: str,
        image_cfg: dict[str, Any],
        options: ResolvedOptions,
        event_emitter: EventEmitter,
    ) -> types.ImageConfig | None:
        """Builds the ImageConfig for an image model from the options and its `image_generation` config block."""
        supported_resolutions = image_cfg.get('resolutions', []) or []
        supported_aspect_ratios = image_cfg.get('aspect_ratios', []) or []

        if not isinstance(supported_resolutions, list):
            supported_resolutions = []
        if not isinstance(supported_aspect_ratios, list):
            supported_aspect_ratios = []

        image_config_kwargs: dict[str, Any] = {}

        # Missing/empty resolutions means the model doesn't support `image_size`.
        if supported_resolutions and options.IMAGE_RESOLUTION:
            if options.IMAGE_RESOLUTION not in supported_resolutions:
                warn_msg = (
                    f"Option IMAGE_RESOLUTION '{options.IMAGE_RESOLUTION}' is not listed in "
                    f"supported resolutions for '{model_id}': {supported_resolutions}. "
                    'Using it anyway; the API will likely reject it.'
                )
                _log_and_toast(event_emitter, warn_msg, level='warning')
            else:
                log.debug(f'Setting image resolution to {options.IMAGE_RESOLUTION}')

            image_config_kwargs['image_size'] = options.IMAGE_RESOLUTION
        else:
            log.debug(
                f"Model '{model_id}' does not declare supported image resolutions; skipping ImageConfig.image_size."
            )

        if not supported_aspect_ratios:
            warn_msg = (
                f"Model '{model_id}' is an image model but "
                '`image_generation.aspect_ratios` is missing or empty. '
                'This config entry looks malformed; using the option value anyway.'
            )
            _log_and_toast(event_emitter, warn_msg, level='warning')
        elif options.IMAGE_ASPECT_RATIO and options.IMAGE_ASPECT_RATIO not in supported_aspect_ratios:
            warn_msg = (
                f"Option IMAGE_ASPECT_RATIO '{options.IMAGE_ASPECT_RATIO}' is not listed in "
                f"supported aspect ratios for '{model_id}': {supported_aspect_ratios}. "
                'Using it anyway; the API will likely reject it.'
            )
            _log_and_toast(event_emitter, warn_msg, level='warning')
        elif options.IMAGE_ASPECT_RATIO:
            log.debug(f'Setting image aspect ratio to {options.IMAGE_ASPECT_RATIO}')

        if options.IMAGE_ASPECT_RATIO:
            image_config_kwargs['aspect_ratio'] = options.IMAGE_ASPECT_RATIO

        if background := Pipe._resolve_image_background(model_id, image_cfg, options.IMAGE_BACKGROUND):
            image_config_kwargs['background'] = background

        return types.ImageConfig(**image_config_kwargs) if image_config_kwargs else None

    @staticmethod
    def _resolve_image_background(model_id: str, image_cfg: dict[str, Any], background: str | None) -> str | None:
        """Returns IMAGE_BACKGROUND if the model supports it, else None.

        Background transparency is only sent to models that declare `image_generation.background`, because
        IMAGE_BACKGROUND is a global option and older image models would reject the field.
        """
        if not background:
            return None
        if image_cfg.get('background') is not True:
            log.info(
                f"Model '{model_id}' does not declare `image_generation.background`; "
                f'ignoring IMAGE_BACKGROUND={background}.'
            )
            return None
        log.debug(f'Setting image background to {background}')
        return background

    async def _build_gen_content_config(
        self,
        body: Body,
        __metadata__: Metadata,
        options: ResolvedOptions,
        config: dict,
        event_emitter: EventEmitter,
        image_task: str | None = None,
    ) -> types.GenerateContentConfig:
        """Assembles the GenerateContentConfig for a Gemini API request using ResolvedOptions.

        `image_task` is an IMAGE_TASK the model supports (see `_resolve_image_task`), or None.
        """
        features = __metadata__.get('features', {}) or {}
        is_vertex_ai = __metadata__.get('is_vertex_ai', False)

        log.debug(
            'Features extracted from metadata (UI toggles and config):',
            payload=features,
        )

        safety_settings: list[types.SafetySetting] | None = __metadata__.get('safety_settings')

        thinking_conf = None
        # We are ensured to have a valid model ID at this point.
        model_id: str = __metadata__.get('canonical_model_id', '')
        is_thinking_model = False
        if model_id in config:
            is_thinking_model = config[model_id].get('capabilities', {}).get('thinking', False)

        log.debug(f"Model '{model_id}' is classified as a reasoning model: {bool(is_thinking_model)}. ")
        if is_thinking_model and image_task == 'UPSCALE':
            log.info('Thinking has no effect on upscaling; not sending a thinking config.')
            is_thinking_model = False

        if is_thinking_model:
            # Resolved THINKING_CONFIG_RULES from options hierarchy
            # (Valves -> User Valves -> Model Params -> Chat Params)
            chosen_budget, chosen_level = self._resolve_thinking_config(options.THINKING_CONFIG_RULES, model_id)
            log.info(f"Resolved thinking config for model '{model_id}': budget={chosen_budget}, level={chosen_level}")

            # Toggle filter override (gemini_reasoning_toggle in UI)
            is_avail, is_on = await self._get_toggleable_feature_status('gemini_reasoning_toggle', __metadata__)
            if is_avail and not is_on:
                is_25_flash_or_lite = bool(re.search(r'gemini-2\.5-(?:flash|flash-lite)', model_id, re.IGNORECASE))
                if is_25_flash_or_lite:
                    log.info(
                        f"Model '{model_id}' is Gemini 2.5 Flash/Flash-Lite and reasoning toggle is OFF in UI. "
                        'Overwriting `thinking_budget` to 0 to disable reasoning.'
                    )
                    chosen_budget = 0
                    chosen_level = None
                else:
                    log.info(
                        f"Reasoning toggle is OFF in UI, but model '{model_id}' does not support disabling thinking. "
                        'Ignoring toggle setting.'
                    )

            model_version = self._parse_gemini_version(model_id)
            if model_version < 3.0 and chosen_level is not None:
                log.warning(
                    f"Model '{model_id}' (version {model_version}) does not support `thinking_level`. "
                    f"Clearing requested thinking level '{chosen_level}'."
                )
                chosen_level = None
            chosen_level = self._check_thinking_level(model_id, config, chosen_level, event_emitter)

            thinking_kwargs: dict[str, Any] = {'include_thoughts': options.SHOW_THINKING_SUMMARY}

            if chosen_level is not None:
                if hasattr(types, 'ThinkingLevel') and hasattr(types.ThinkingLevel, chosen_level):
                    thinking_kwargs['thinking_level'] = types.ThinkingLevel[chosen_level]
                else:
                    thinking_kwargs['thinking_level'] = chosen_level
            elif chosen_budget is not None:
                thinking_kwargs['thinking_budget'] = chosen_budget

            thinking_conf = types.ThinkingConfig(**thinking_kwargs)
            log.info('Final thinking config payload:', payload=thinking_conf)

        is_image_model = self._is_image_model(model_id, config)

        # Nano Banana image models don't support `max_output_tokens`: it doesn't cap image tokens and
        # setting it can make requests incomplete or fail, so it is never sent to image models.
        max_output_tokens = body.get('max_tokens')
        if is_image_model and max_output_tokens is not None:
            log.info(f"Model '{model_id}' is an image model; not sending max_output_tokens={max_output_tokens}.")
            max_output_tokens = None

        # TODO: Take defaults from the general front-end config.
        # system_instruction is intentionally left unset here. It will be set by the caller.
        gen_content_conf = types.GenerateContentConfig(
            temperature=body.get('temperature'),
            top_p=body.get('top_p'),
            top_k=body.get('top_k'),
            max_output_tokens=max_output_tokens,
            stop_sequences=body.get('stop'),
            safety_settings=safety_settings,
            thinking_config=thinking_conf,
        )
        gen_content_conf.response_modalities = ['TEXT']

        # Optimization: Task models (titles, tags, search queries) do not require tools.
        # Disabling them here prevents unnecessary tool-use overhead and reduces latency.
        if __metadata__.get('task'):
            log.debug('Task model detected. Skipping tool configuration.')
            return gen_content_conf

        if is_image_model:
            gen_content_conf.response_modalities.append('IMAGE')

            gen_content_conf.image_config = self._build_task_image_config(
                model_id, self._get_image_generation_config(model_id, config), options, event_emitter, image_task
            )

        if image_task:
            return self._finish_image_task_config(gen_content_conf, image_task, features, event_emitter)

        gen_content_conf.tools = []

        if features.get('google_search_tool'):
            if options.USE_ENTERPRISE_SEARCH and is_vertex_ai:
                log.info('Using grounding with Enterprise Web Search as a Tool.')
                gen_content_conf.tools.append(types.Tool(enterprise_web_search=types.EnterpriseWebSearch()))
            else:
                log.info('Using grounding with Google Search as a Tool.')
                gen_content_conf.tools.append(
                    types.Tool(google_search=self._build_google_search(model_id, config, options, is_vertex_ai))
                )

        # NB: It is not possible to use both Search and Code execution at the same time,
        # however, it can be changed later, so let's just handle it as a common error
        if features.get('google_code_execution'):
            log.info('Using code execution on Google side.')
            gen_content_conf.tools.append(types.Tool(code_execution=types.ToolCodeExecution()))

        # Determine if URL context tool should be enabled.
        is_avail, is_on = await self._get_toggleable_feature_status('gemini_url_context_toggle', __metadata__)
        enable_url_context = False
        if is_avail:
            # If the toggle filter is configured, it overrides the valve setting.
            enable_url_context = is_on

        if enable_url_context:
            # Check capability from config
            is_compatible = False
            if model_id in config:
                is_compatible = config[model_id].get('capabilities', {}).get('url_context', False)

            if is_compatible:
                if is_vertex_ai and (len(gen_content_conf.tools) > 0):
                    log.warning('URL context tool is enabled, but Vertex AI is used with other tools. Skipping.')
                else:
                    log.info(f'Model {model_id} is compatible with URL context tool. Enabling.')
                    gen_content_conf.tools.append(types.Tool(url_context=types.UrlContext()))
            else:
                log.warning(
                    f'URL context tool is enabled, but model {model_id} does not support it'
                    ' (see capabilities.url_context in gemini_models.yaml). Skipping.'
                )

        # Determine if Google Maps grounding should be enabled.
        is_avail, is_on = await self._get_toggleable_feature_status('gemini_maps_grounding_toggle', __metadata__)
        if is_avail and is_on:
            log.info('Enabling Google Maps grounding tool.')
            gen_content_conf.tools.append(types.Tool(google_maps=types.GoogleMaps()))

            if options.MAPS_GROUNDING_COORDINATES:
                try:
                    lat_str, lon_str = options.MAPS_GROUNDING_COORDINATES.split(',')
                    latitude = float(lat_str.strip())
                    longitude = float(lon_str.strip())

                    log.info(f'Using coordinates for Maps grounding: lat={latitude}, lon={longitude}')

                    lat_lng = types.LatLng(latitude=latitude, longitude=longitude)

                    # Ensure tool_config and retrieval_config exist before assigning lat_lng.
                    if not gen_content_conf.tool_config:
                        gen_content_conf.tool_config = types.ToolConfig()
                    if not gen_content_conf.tool_config.retrieval_config:
                        gen_content_conf.tool_config.retrieval_config = types.RetrievalConfig()

                    gen_content_conf.tool_config.retrieval_config.lat_lng = lat_lng

                except (ValueError, TypeError) as e:
                    # This should not happen due to the Pydantic validator, but it's good practice to be safe.
                    log.error(
                        'Failed to parse MAPS_GROUNDING_COORDINATES: '
                        f"'{options.MAPS_GROUNDING_COORDINATES}'. Error: {e}"
                    )

        return gen_content_conf

    # endregion 1.3 GenerateContentConfig assembly

    # region 1.4 Model response processing

    async def _aggregate_to_dict(
        self,
        generator: AsyncGenerator[dict | str, None],
    ) -> dict:
        """
        Consumes the unified response generator and aggregates the chunks into a
        single OpenAI Chat Completion dictionary. This keeps our processing pipeline
        unified while properly satisfying OWUI's non-streaming request expectations.
        """
        content = ''
        reasoning_content = ''
        usage = None

        async for chunk in generator:
            if isinstance(chunk, str):
                # Skip string yields (like "data: [DONE]") used for streaming protocol
                continue

            if 'choices' in chunk and chunk['choices']:
                delta = chunk['choices'][0].get('delta', {})
                if 'content' in delta and delta['content']:
                    content += delta['content']
                if 'reasoning_content' in delta and delta['reasoning_content']:
                    reasoning_content += delta['reasoning_content']

            if 'usage' in chunk:
                usage = chunk['usage']

        # Only add the reasoning key if there was actually reasoning content
        message: dict[str, str] = {
            'role': 'assistant',
            'content': content,
        }
        if reasoning_content:
            message['reasoning_content'] = reasoning_content

        return {
            'choices': [
                {
                    'message': message,
                }
            ],
            'usage': usage or {},
        }

    async def _execute_generation_attempt(
        self,
        tier: str,
        options: ResolvedOptions,
        body: Body,
        __user__: UserData,
        __metadata__: Metadata,
        __request__: Request,
        event_emitter: EventEmitter,
        model_config: dict,
    ) -> AsyncGenerator[dict | str, None] | dict:
        """
        Executes a single generation attempt with a specific tier configuration.
        Constructs a fresh client and file manager to ensure assets are
        scoped to the correct API key/project.
        """

        # 1. Client Creation
        client = self._get_user_client(options, __user__['email'])
        __metadata__['is_vertex_ai'] = client.vertexai
        api_name = 'Vertex AI Gemini API' if client.vertexai else 'Gemini Developer API'

        # 2. Files API Manager (Scoped to the current client)
        files_api_manager = FilesAPIManager(
            client=client,
            file_cache=self.file_content_cache,
            id_hash_cache=self.file_id_to_hash_cache,
            event_emitter=event_emitter,
        )

        model_id = __metadata__.get('canonical_model_id', '')
        image_cfg = self._get_image_generation_config(model_id, model_config)
        image_task = (
            None
            if __metadata__.get('task')
            else self._resolve_image_task(model_id, image_cfg, options.IMAGE_TASK, event_emitter)
        )

        # 3. Content Builder (Re-uploads files if client changed)
        builder = GeminiContentBuilder(
            messages_body=body.get('messages'),
            metadata_body=__metadata__,
            user_data=__user__,
            event_emitter=event_emitter,
            options=options,
            files_api_manager=files_api_manager,
            masked_editing=image_task is None and image_cfg.get('masked_editing') is True,
        )

        event_emitter.emit_status('Preparing request...')
        contents = await builder.build_contents()
        if image_task:
            contents, task_status = contents_for_image_task(image_task, contents)
            event_emitter.emit_status(f'{task_status}...')
        await builder.fit_request_size(contents)

        # 4. Configuration Building
        gen_content_conf = await self._build_gen_content_config(
            body, __metadata__, options, model_config, event_emitter, image_task
        )
        gen_content_conf.system_instruction = builder.system_prompt

        # Check for image/system prompt compatibility
        is_image_model = self._is_image_model(model_id, model_config)
        if (is_image_model or 'gemma' in model_id) and gen_content_conf.system_instruction:
            gen_content_conf.system_instruction = None
            log.warning(f"Model '{model_id}' does not support system prompts. Removing.")

        gen_content_args = {
            'model': model_id,
            'contents': contents,
            'config': gen_content_conf,
        }
        log.debug(f'Passing args to {api_name} (Tier: {tier}):', payload=gen_content_args)

        # 5. Stream Setup
        # 'is_streaming_request' tracks what Open WebUI expects to receive.
        # 'use_streaming_api' tracks how we actually call the Google SDK.
        is_streaming_request = body.get('stream', True)
        use_streaming_api = is_streaming_request

        # High-resolution images and image tasks use a non-streaming SDK call; the result is still yielded as a
        # stream to OWUI.
        if use_streaming_api and self._needs_non_streaming_call(is_image_model, options.IMAGE_RESOLUTION, image_task):
            log.info(
                f'Forcing non-streaming SDK call (IMAGE_TASK {image_task}, resolution {options.IMAGE_RESOLUTION}): '
                'image responses arrive in one chunk.'
            )
            use_streaming_api = False

        request_type_str = 'streaming' if use_streaming_api else 'non-streaming'
        request_type_msg = f'Sending {request_type_str} request to {api_name}...'
        log.info(request_type_msg)
        event_emitter.emit_status(request_type_msg)

        # 6. Execution & Peek Logic
        api_request_start_time = time.monotonic()
        if use_streaming_api:
            stream = await client.aio.models.generate_content_stream(**gen_content_args)  # type: ignore
        else:
            # When we use the non-streaming SDK call, we wrap the single response
            # in an iterator so that our unified processor can still treat it like a stream.
            response = await client.aio.models.generate_content(**gen_content_args)

            async def one_shot_iter():
                yield response

            stream = one_shot_iter()

        iterator = stream.__aiter__()

        try:
            first_chunk = await iterator.__anext__()
            first_token_time = time.monotonic()
        except StopAsyncIteration:
            raise ValueError('API returned an empty response stream.')

        # Success: Reconstruct the stream including the peeked chunk
        async def reconstructed_stream():
            yield first_chunk
            async for chunk in iterator:
                yield chunk

        log.info(f'Request successful ({tier}). Passing stream to unified processor.')

        processor = self._unified_response_processor(
            reconstructed_stream(),
            __request__.app,
            event_emitter,
            __metadata__,
            api_request_start_time=api_request_start_time,
            first_token_time=first_token_time,
        )

        # If OWUI requested a stream, we return the AsyncGenerator.
        # If OWUI requested a single object, we aggregate the chunks back into a dict.
        if is_streaming_request:
            return processor
        else:
            return await self._aggregate_to_dict(processor)

    def _check_free_tier_eligibility(
        self,
        model_id: str,
        model_config: dict,
        features: Features,
    ) -> bool:
        """
        Determines if the request is eligible for the Free Tier based on model config
        and requested features (e.g., grounding).
        """
        # 1. Check if model is configured as having a free tier in YAML
        if model_id not in model_config:
            return False

        pricing = model_config[model_id].get('pricing', {})
        if not pricing.get('free_tier', False):
            return False

        # 2. Check for feature exclusions (e.g. Google Search is often Paid only)
        excluded_features = pricing.get('excluded_features', [])

        # Check Search
        is_search_requested = features.get('google_search_tool')
        if is_search_requested and 'search_grounding' in excluded_features:
            log.info(f'Free Tier ineligible: Search requested but excluded for {model_id}.')
            return False

        # Check Maps
        # Note: We check the raw feature toggle presence here, assuming the toggle logic put it in features
        if features.get('gemini_maps_grounding_toggle') and 'grounding_google_maps' in excluded_features:
            log.info(f'Free Tier ineligible: Maps requested but excluded for {model_id}.')
            return False

        return True

    async def _unified_response_processor(
        self,
        response_stream: AsyncIterator[types.GenerateContentResponse],
        app: FastAPI,
        event_emitter: EventEmitter,
        __metadata__: Metadata,
        api_request_start_time: float | None = None,
        first_token_time: float | None = None,
    ) -> AsyncGenerator[dict | str, None]:
        """
        Processes an async iterator of GenerateContentResponse objects, yielding
        structured dictionary chunks for the Open WebUI frontend.

        This single method handles both streaming and non-streaming (via an adapter)
        responses, eliminating code duplication. It processes all parts within each
        response chunk, counts tag substitutions for a final toast notification,
        and handles post-processing in a finally block.
        """
        final_response_chunk: types.GenerateContentResponse | None = None
        error_occurred = False
        total_substitutions = 0
        first_chunk_received = False
        chunk_counter = 0
        in_think = False
        last_title: str | None = None
        response_parts: list[types.Part] = []
        content_parts_text: list[str] = []

        try:
            async for chunk in response_stream:
                candidate = self._get_first_candidate(chunk.candidates)
                content = candidate.content if candidate else None
                log.trace(
                    f"Processing response chunk #{chunk_counter}, first candidate's content:",
                    payload=content,
                )
                chunk_counter += 1
                final_response_chunk = chunk  # Keep the latest chunk for metadata

                if not first_chunk_received:
                    # This is the first (and possibly only) chunk.
                    event_emitter.emit_status('Response received', done=True)
                    first_chunk_received = True

                if not (parts := chunk.parts):
                    log.warning('Chunk has no parts, skipping.')
                    continue

                response_parts.extend(parts)

                # This inner loop makes the method robust. It handles a single chunk
                # with many parts (non-streaming) or many chunks with one part (streaming).
                for part in parts:
                    # Handle thought titles and transitions between reasoning and normal content.
                    if part.thought:
                        if not in_think:
                            # TODO: emit an status indicating that reasoning has started.
                            # include budget or level if set.
                            in_think = True

                        # Attempt to extract a title from any text within a thought part.
                        # TODO: refactor it to a helper method?
                        if isinstance(part.text, str):
                            try:
                                title: str | None = None
                                # Prefer markdown-style "### Heading" titles.
                                for m in re.finditer(r'(^|\n)###\s+(.+?)(?=\n|$)', part.text or ''):
                                    title = m.group(2).strip()
                                # Fall back to bold "**Title**" lines if no heading was found.
                                if not title:
                                    for m in re.finditer(
                                        r'(^|\n)\s*\*\*(.+?)\*\*\s*(?=\n|$)',
                                        part.text or '',
                                    ):
                                        title = (m.group(2) or '').strip()
                                if title:
                                    # Trim common surrounding quotes.
                                    title = title.strip('"“”‘’').strip()
                                if title and title != last_title:
                                    last_title = title
                                    event_emitter.emit_status(
                                        title,
                                        done=False,
                                        hidden=False,
                                        is_thought=True,
                                        indent_level=1,
                                    )
                            except Exception:
                                # Thought titles are a best-effort feature; failures should not break the stream.
                                pass
                    elif in_think:
                        # Terminate the 'in_think' state only when a non-thought part with actual content arrives.
                        # This prevents empty text parts from prematurely ending the thought block in the UI.
                        has_content = (
                            (isinstance(part.text, str) and part.text)
                            or part.inline_data
                            or part.executable_code
                            or part.code_execution_result
                        )
                        if has_content:
                            in_think = False
                            # Clear the last thought title when normal content begins.
                            event_emitter.emit_status(
                                'Thinking finished',
                                done=True,
                                is_thought=False,
                            )

                    payload, count = await self._process_part(
                        part,
                        app,
                        __metadata__,
                    )

                    if payload:
                        # Collect the original content text before it's sent to the frontend.
                        # We only care about the "content" key for the final message.
                        if 'content' in payload and payload['content']:
                            content_parts_text.append(payload['content'])

                        if count > 0:
                            total_substitutions += count
                            log.debug(f'Disabled {count} special tag(s) in a part.')

                        structured_chunk = {'choices': [{'delta': payload}]}
                        yield structured_chunk

            # Google's Search Suggestions end a grounded reply. As the reply's last text they are part of
            # `original_content` (so they are not taken for a user's edit), but not of the parts sent back to the model.
            if suggestions := self._search_suggestions_text(final_response_chunk, __metadata__):
                content_parts_text.append(suggestions)
                yield {'choices': [{'delta': {'content': suggestions}}]}

        except Exception as e:
            error_occurred = True
            error_msg = f'Response processing ended with error: {e}'
            log.exception(error_msg)
            event_emitter.emit_error(error_msg)

        finally:
            # The async for loop has completed, meaning we have received all data
            # from the API. Now, we perform final internal processing.

            if total_substitutions > 0 and not error_occurred:
                plural_s = 's' if total_substitutions > 1 else ''
                toast_msg = (
                    f'For clarity, {total_substitutions} special tag{plural_s} '
                    'were disabled in the response by injecting a zero-width space (ZWS).'
                )
                event_emitter.emit_toast(toast_msg, 'info')

            # Calculate usage data using the last received chunk.
            # If the chunk contains usage metadata, we yield it so the backend persists it to DB.
            if final_response_chunk and (
                usage_data := self._get_usage_data(
                    final_response_chunk,
                    app.state,
                    __metadata__,
                    event_emitter.start_time,
                    api_request_start_time,
                    first_token_time,
                )
            ):
                # Yielding this dictionary allows the OWUI proxy to catch and save usage.
                yield {'usage': usage_data}

            if not error_occurred:
                log.info('Response processing finished successfully!')

                # We manually upsert custom metadata to the database because Open WebUI
                # does not have a native way to persist non-standard message keys
                # through the standard pipe return/yield stream.
                chat_id = __metadata__.get('chat_id')
                message_id = __metadata__.get('message_id')
                is_task = __metadata__.get('task')

                if chat_id and message_id and not is_task:
                    db_payload = {}

                    if response_parts:
                        db_payload['gemini_parts'] = [
                            part.model_dump(mode='json', exclude_none=True) for part in response_parts
                        ]

                    if content_parts_text:
                        db_payload['original_content'] = ''.join(content_parts_text)

                    if db_payload:
                        try:
                            # We call the backend model directly. This updates the JSON blob
                            # in the 'chat' table, which the frontend uses as the source of truth.
                            await Chats.upsert_message_to_chat_by_id_and_message_id(
                                id=chat_id,
                                message_id=message_id,
                                message=db_payload,
                            )
                            log.debug(f'Successfully persisted Gemini metadata to message {message_id}')
                        except Exception as e:
                            log.error(f'Failed to persist Gemini metadata to DB: {e}')

            try:
                await self._do_post_processing(
                    final_response_chunk,
                    event_emitter,
                    app.state,
                    __metadata__,
                    stream_error_happened=error_occurred,
                )
            except Exception as e:
                error_msg = f'Post-processing failed with error:\n\n{e}'
                event_emitter.emit_toast(error_msg, 'error')
                log.exception(error_msg)

            log.debug('Unified response processor has finished.')

    async def _process_part(
        self,
        part: types.Part,
        app: FastAPI,  # We need the app to generate URLs for model returned images.
        __metadata__: Metadata,
    ) -> tuple[dict | None, int]:
        """
        Processes a single `types.Part` object and returns a payload dictionary
        for the Open WebUI stream, along with a count of tag substitutions.
        The payload key is 'reasoning_content' for thought parts and 'content' for others.
        """
        # Determine the payload key based on whether the part is a thought.
        key = 'reasoning_content' if part.thought else 'content'
        payload_content: str | None = None
        count: int = 0

        match part:
            case types.Part(text=str(text)):
                # It's regular content or a thought with text.
                sanitized_text, count = self._disable_special_tags(text)
                payload_content = sanitized_text
            case types.Part(inline_data=data) if data:
                # An image part, which can be part of a thought or regular content.
                # Image parts don't need tag disabling.
                processed_text, image_url = await self._process_image_part(data, __metadata__, app)
                payload_content = processed_text

                # Transform inline_data into file_data to avoid storing raw bytes in the database.
                # This mutates the part object which is held by reference in `response_parts`.
                if image_url and data.mime_type:
                    part.inline_data = None
                    part.file_data = types.FileData(file_uri=image_url, mime_type=data.mime_type)
            case types.Part(executable_code=code) if code:
                # Code blocks are already formatted and safe.
                if processed_text := self._process_executable_code_part(code):
                    payload_content = processed_text
            case types.Part(code_execution_result=result) if result:
                # Code results are also safe.
                if processed_text := self._process_code_execution_result_part(result):
                    payload_content = processed_text

        if payload_content is not None:
            return {key: payload_content}, count

        return None, 0

    @staticmethod
    def _disable_special_tags(text: str) -> tuple[str, int]:
        """
        Finds special tags in a text chunk and inserts a Zero-Width Space (ZWS)
        to prevent them from being parsed by the Open WebUI backend's legacy system.
        This is a safeguard against accidental tag generation by the model.
        """
        if not text:
            return '', 0

        # The regex finds '<' followed by an optional '/' and then one of the special tags.
        # The inner parentheses group the tags, so the optional '/' applies to all of them.
        TAG_REGEX = re.compile(r'<(/?' + '(' + '|'.join(re.escape(tag) for tag in SPECIAL_TAGS_TO_DISABLE) + ')' + r')')
        # The substitution injects a ZWS, e.g., '</think>' becomes '<ZWS/think'.
        modified_text, num_substitutions = TAG_REGEX.subn(rf'<{ZWS}\1', text)
        return modified_text, num_substitutions

    async def _process_image_part(
        self,
        inline_data: types.Blob,
        __metadata__: Metadata,
        app: FastAPI,
    ) -> tuple[str, str | None]:
        """
        Handles image data by saving it to the Open WebUI backend and returning a markdown link
        and the URL.
        """
        mime_type = inline_data.mime_type
        image_data = inline_data.data
        image_url = None

        if mime_type and image_data:
            image_url = await self._upload_image(
                image_data,
                mime_type,
                __metadata__,
                app,
            )
        else:
            log.warning('Image part has no mime_type or data, cannot upload image. Returning a placeholder message.')

        if not image_url:
            markdown_text = '*An error occurred while trying to store this model generated image.*'
        elif 'svg' in (mime_type or ''):
            # Layered SVG output comes with a PNG preview that is shown inline, so the SVG is offered as a download.
            markdown_text = f'\n\n[Download the layered SVG]({image_url})\n\n'
        else:
            markdown_text = f'![Generated Image]({image_url})'
        return markdown_text, image_url

    async def _upload_image(
        self,
        image_data: bytes,
        mime_type: str,
        __metadata__: Metadata,
        app: FastAPI,
    ) -> str | None:
        """
        Helper method that uploads a generated image to the configured Open WebUI storage provider.
        Returns the url to the uploaded image.
        """
        image_format = mimetypes.guess_extension(mime_type) or '.png'
        id = str(uuid.uuid4())
        name = f'generated-image{image_format}'

        # The final filename includes the unique ID to prevent collisions.
        imagename = f'{id}_{name}'
        image = io.BytesIO(image_data)

        # Create a clean, precise metadata object linking to the generation context.
        image_metadata = {
            'model': __metadata__.get('canonical_model_id'),
            'chat_id': __metadata__.get('chat_id'),
            'message_id': __metadata__.get('message_id'),
        }

        log.info('Uploading the model-generated image to the Open WebUI backend.')

        try:
            contents, image_path = await asyncio.to_thread(Storage.upload_file, image, imagename, tags={})
        except Exception:
            log.exception('Error occurred during upload to the storage provider.')
            return None

        log.debug('Adding the image file to the Open WebUI files database.')
        file_item = await Files.insert_new_file(
            __metadata__.get('user_id'),
            FileForm(
                id=id,
                filename=name,
                path=image_path,
                meta={
                    'name': name,
                    'content_type': mime_type,
                    'size': len(contents),
                    'data': image_metadata,
                },
            ),
        )
        if not file_item:
            log.warning('Image upload to Open WebUI database likely failed.')
            return None

        image_url: str = app.url_path_for('get_file_content_by_id', id=file_item.id)
        log.success('Image upload finished!')
        return image_url

    def _process_executable_code_part(self, executable_code_part: types.ExecutableCode | None) -> str | None:
        """
        Processes an executable code part and returns the formatted string representation.
        """

        if not executable_code_part:
            return None

        lang_name = 'python'  # Default language
        if executable_code_part_lang_enum := executable_code_part.language:
            if lang_name := executable_code_part_lang_enum.name:
                lang_name = executable_code_part_lang_enum.name.lower()
            else:
                log.warning(
                    f'Could not extract language name from {executable_code_part_lang_enum}. Default to python.'
                )
        else:
            log.warning('Language Enum is None, defaulting to python.')

        if executable_code_part_code := executable_code_part.code:
            return f'```{lang_name}\n{executable_code_part_code.rstrip()}\n```\n\n'
        return ''

    def _process_code_execution_result_part(
        self, code_execution_result_part: types.CodeExecutionResult | None
    ) -> str | None:
        """
        Processes a code execution result part and returns the formatted string representation.
        """

        if not code_execution_result_part:
            return None

        if code_execution_result_part_output := code_execution_result_part.output:
            return f'**Output:**\n\n```\n{code_execution_result_part_output.rstrip()}\n```\n\n'
        else:
            return None

    # endregion 1.4 Model response processing

    # region 1.5 Post-processing
    async def _do_post_processing(
        self,
        model_response: types.GenerateContentResponse | None,
        event_emitter: EventEmitter,
        app_state: State,
        __metadata__: Metadata,
        *,
        stream_error_happened: bool = False,
    ):
        """Handles grounding and sources after the main response/stream is done."""
        log.info('Post-processing the model response.')

        if stream_error_happened:
            log.warning('Response processing failed due to stream error.')
            event_emitter.emit_status('Response failed [Stream Error]', done=True)
            return

        if not model_response:
            log.warning('Response processing skipped: Model response was empty.')
            event_emitter.emit_status('Response failed [Empty Response]', done=True)
            return

        if not (candidate := self._get_first_candidate(model_response.candidates)):
            log.warning('Response processing skipped: No candidates found.')
            event_emitter.emit_status('Response failed [No Candidates]', done=True)
            return

        # --- Construct detailed finish reason message ---
        reason_name = getattr(candidate.finish_reason, 'name', 'UNSPECIFIED')
        reason_description = FINISH_REASON_DESCRIPTIONS.get(reason_name)
        finish_message = candidate.finish_message.strip() if candidate.finish_message else None

        details_parts = [part for part in (reason_description, finish_message) if part]
        details_str = f': {" ".join(details_parts)}' if details_parts else ''
        full_finish_details = f'[{reason_name}]{details_str}'

        # --- Determine final status and emit toast for errors ---
        is_normal_finish = candidate.finish_reason in NORMAL_REASONS

        if is_normal_finish:
            log.debug(f'Response finished normally. {full_finish_details}')
            status_prefix = 'Response finished'
        else:
            log.error(f'Response finished with an error. {full_finish_details}')
            status_prefix = 'Response failed'
            event_emitter.emit_toast(
                f'An error occurred. {full_finish_details}',
                'error',
            )

        # For the most common success case (STOP), we don't need to show the reason.
        final_reason_str = '' if reason_name == 'STOP' else f' [{reason_name}]'
        event_emitter.emit_status(
            f'{status_prefix}{final_reason_str}',
            done=True,
            is_successful_finish=is_normal_finish,
        )

        # TODO: Emit a toast message if url context retrieval was not successful.

        storage_payload: dict[str, Any] = {}

        if candidate and (grounding_metadata_obj := candidate.grounding_metadata):
            storage_payload['grounding'] = grounding_metadata_obj

        self._store_data_in_state(app_state, __metadata__, storage_payload)

    @staticmethod
    def _calculate_cost(token_count: int, pricing_tiers: list[dict]) -> float:
        """
        Calculates cost based on tiered pricing structure (in USD)
        """
        if not pricing_tiers or token_count <= 0:
            return 0.0

        total_cost = 0.0
        remaining_tokens = token_count

        for tier in pricing_tiers:
            price_per_million = tier.get('price_per_million', 0.0)
            tier_limit = tier.get('up_to_tokens')  # None means unlimited

            if tier_limit is None:
                # Last tier with no limit - use all remaining tokens
                tokens_in_tier = remaining_tokens
            else:
                # Limited tier - use up to the tier limit
                tokens_in_tier = min(remaining_tokens, tier_limit)

            tier_cost = (tokens_in_tier / 1_000_000) * price_per_million
            total_cost += tier_cost
            remaining_tokens -= tokens_in_tier

            if remaining_tokens <= 0:
                break

        return total_cost

    def _get_usage_data(
        self,
        response: types.GenerateContentResponse,
        app_state: State,
        metadata: Metadata,
        start_time: float,
        api_request_start_time: float | None = None,
        first_token_time: float | None = None,
    ) -> dict[str, Any] | None:
        """
        Extracts usage data from a GenerateContentResponse object.
        Calculates and includes cost based on pricing from YAML configuration.
        Adds cumulative tokens and cost if previous history data is available.
        Returns None if usage metadata is not present.
        """
        if not response.usage_metadata:
            log.warning('Usage metadata is missing from the response. Cannot determine usage.')
            return None

        # Dump the raw token usage details, excluding any fields that are None.
        token_details = response.usage_metadata.model_dump(exclude_none=True)

        is_paid_api = metadata.get('is_paid_api', True)
        model_id = metadata.get('canonical_model_id', '')

        cost_details: dict[str, float] = {
            'input_cost': 0.0,
            'cache_cost': 0.0,
            'output_cost': 0.0,
            'image_output_cost': 0.0,
            'total_cost': 0.0,
        }

        if not is_paid_api:
            log.debug('Using free API, costs are not applicable and will be reported as 0.')
        else:
            # For paid APIs, attempt to calculate cost.
            try:
                model_config = app_state._state.get('gemini_model_config', {})
                if model_id in model_config:
                    pricing = model_config[model_id].get('pricing', {})

                    if pricing:
                        total_cost = input_cost = cache_cost = output_cost = image_output_cost = 0.0

                        # Calculate input cost (non-cached tokens)
                        prompt_tokens = token_details.get('prompt_token_count', 0)
                        cached_tokens = token_details.get('cached_content_token_count', 0)
                        non_cached_input_tokens = prompt_tokens - cached_tokens

                        if non_cached_input_tokens > 0 and 'input' in pricing:
                            input_cost = self._calculate_cost(non_cached_input_tokens, pricing['input'])
                            total_cost += input_cost

                        # Calculate cached input cost (if applicable)
                        if cached_tokens > 0 and 'caching' in pricing:
                            cache_cost = self._calculate_cost(cached_tokens, pricing['caching'])
                            total_cost += cache_cost

                        # Calculate output cost (image + text separately)
                        completion_tokens = token_details.get('candidates_token_count', 0)
                        if completion_tokens > 0:
                            # If there is an image generated, it would be in candidates_tokens_details
                            candidates_details = token_details.get('candidates_tokens_details', [])
                            image_tokens = 0
                            for detail in candidates_details or []:
                                if detail.get('modality') == 'IMAGE':
                                    image_tokens += detail.get('token_count', 0)
                            text_tokens = completion_tokens - image_tokens

                            # Calculate text output cost
                            if text_tokens > 0 and 'output' in pricing:
                                output_cost += self._calculate_cost(text_tokens, pricing['output'])

                            # Calculate image output cost
                            if image_tokens > 0 and 'image_output' in pricing:
                                image_output_cost += self._calculate_cost(image_tokens, pricing['image_output'])
                            elif image_tokens > 0 and 'output' in pricing:
                                image_output_cost += self._calculate_cost(image_tokens, pricing['output'])

                            total_cost += output_cost + image_output_cost

                        cost_details = {
                            'input_cost': round(input_cost, 6),
                            'cache_cost': round(cache_cost, 6),
                            'output_cost': round(output_cost, 6),
                            'image_output_cost': round(image_output_cost, 6),
                            'total_cost': round(total_cost, 6),
                        }
                        log.debug(
                            f'Calculated cost for model {model_id}:',
                            payload=cost_details,
                        )
                    else:
                        log.debug(f'No pricing data found for model {model_id}. Cost details will be empty.')
                else:
                    log.debug(f'Model {model_id} not found in config. Cost details will be empty.')
            except Exception as e:
                log.warning(f'Failed to calculate cost: {e}. Cost details will be empty.')

        input_tokens = token_details.get('prompt_token_count', 0) + token_details.get('tool_use_prompt_token_count', 0)
        output_tokens = token_details.get('candidates_token_count', 0) + token_details.get('thoughts_token_count', 0)

        usage_payload = {
            'token_details': token_details,
            'cost_details': cost_details,
        }

        # --- Calculate and append cumulative usage ---
        prev_tokens = metadata.get('cumulative_tokens')
        prev_cost = metadata.get('cumulative_cost')

        # Only add cumulative data if the chain is unbroken (previous data exists)
        if prev_tokens is not None and prev_cost is not None:
            current_tokens = token_details.get('total_token_count', 0)
            current_cost = cost_details.get('total_cost', 0.0)

            usage_payload['cumulative_token_count'] = prev_tokens + current_tokens
            usage_payload['cumulative_total_cost'] = round(prev_cost + current_cost, 6)

        now = time.monotonic()
        if api_request_start_time is not None and first_token_time is not None:
            usage_payload['time_to_first_token'] = round(first_token_time - api_request_start_time, 2)

        if api_request_start_time is not None:
            usage_payload['generation_time'] = round(now - api_request_start_time, 2)

        usage_payload['completion_time'] = round(now - start_time, 2)

        # Top-level token counts required by Open WebUI's admin dashboard
        usage_payload['input_tokens'] = input_tokens
        usage_payload['output_tokens'] = output_tokens

        return usage_payload

    # endregion 1.5 Post-processing

    # region 1.6 __request__.app.state

    @staticmethod
    def _store_data_in_state(
        app_state: State,
        __metadata__: Metadata,
        data: dict[str, Any],
    ):
        """
        Stores multiple values in the app state, namespaced by chat and message ID.
        Exits early if this is a task model (e.g. title generation) to prevent
        state bloat and interference with the main chat's filter logic.
        """
        # TODO: code a separate dataclass that handles all stuff that I need to store in app state
        if __metadata__.get('task'):
            return

        chat_id = __metadata__.get('chat_id')
        message_id = __metadata__.get('message_id')

        if not chat_id or not message_id:
            log.warning('Skipping state storage: chat_id or message_id missing from metadata.')
            return

        for key_suffix, value in data.items():
            key = f'{key_suffix}_{chat_id}_{message_id}'
            log.debug(f"Storing data in app state with key '{key}'.")
            # Using shared `request.app.state` to pass data to Filter.outlet.
            # This is necessary because Pipe.pipe and Filter.outlet operate on different requests.
            app_state._state[key] = value

    @staticmethod
    def _get_and_clear_data_from_state(
        app_state: State,
        chat_id: str,
        message_id: str,
        key_suffix: str,
        clear_after_read: bool,
    ) -> Any | None:
        """Retrieves data from the app state using a namespaced key.

        Deletes the value only when clear_after_read is True.
        """
        key = f'{key_suffix}_{chat_id}_{message_id}'
        value = getattr(app_state, key, None)
        if value is None:
            return None

        if clear_after_read:
            log.debug(f"Retrieved and cleared data from app state for key '{key}'.")
            try:
                delattr(app_state, key)
            except AttributeError:
                # This case is unlikely but handles a race condition where the attribute might already be gone.
                log.warning(f"State key '{key}' was already gone before deletion attempt.")
        else:
            log.debug(f"Retrieved data from app state for key '{key}' without clearing it.")
        return value

    async def _wait_for_state_value(
        self,
        app_state: State,
        key: str,
        timeout: float = 10.0,
        poll_interval: float = 0.1,
        description: str = 'state value',
    ) -> Any:
        """Polls app state until the requested key is populated or timeout expires."""
        if value := app_state._state.get(key):
            return value

        log.warning(
            f"'{key}' not found in state ({description}). Waiting up to {timeout}s for companion filter inlet..."
        )
        start_time = time.monotonic()

        while time.monotonic() - start_time < timeout:
            await asyncio.sleep(poll_interval)
            if value := app_state._state.get(key):
                log.debug(f"'{key}' became available after {time.monotonic() - start_time:.2f}s.")
                return value

        raise ValueError(
            f"FATAL: '{key}' ({description}) not found in app state after {timeout}s timeout. "
            'Please ensure the Gemini Manifold Companion filter is installed and enabled.'
        )

    async def _get_event_emitter(
        self,
        app_state: State,
        chat_id: str | None,
        message_id: str | None,
        is_task: bool,
    ) -> EventEmitter:
        """Resolves the appropriate event emitter from app state for tasks or regular generation."""
        if is_task:
            return await self._wait_for_state_value(
                app_state,
                key='gemini_dummy_event_emitter',
                description='dummy event emitter for task model',
            )

        event_emitter = (
            self._get_and_clear_data_from_state(
                app_state,
                chat_id,
                message_id,
                key_suffix='gemini_event_emitter',
                clear_after_read=False,
            )
            if chat_id and message_id
            else None
        )
        if event_emitter is not None:
            return event_emitter

        log.warning(
            "No event emitter found in state for this request. Companion filter's inlet did not run? "
            'Falling back to dummy event emitter.'
        )
        if dummy_emitter := app_state._state.get('gemini_dummy_event_emitter'):
            return dummy_emitter

        raise ValueError('Neither request event emitter nor dummy event emitter is available in app state.')

    # endregion 1.6 __request__.app.state

    # region 1.7 Utility helpers

    async def _determine_execution_order(
        self,
        options: ResolvedOptions,
        __metadata__: Metadata,
        model_config: dict[str, Any],
        features: Features,
    ) -> list[str]:
        """
        Calculates the sequence of execution tiers (free, paid, vertex).
        Returns an empty list if no valid routing configuration is found.
        """
        model_id = __metadata__.get('canonical_model_id', '')
        has_free_key = bool(options.GEMINI_FREE_API_KEY)
        has_paid_key = bool(options.GEMINI_PAID_API_KEY)

        # Retrieve Toggle Statuses
        vertex_available, vertex_toggled_on = await self._get_toggleable_feature_status(
            'gemini_vertex_ai_toggle', __metadata__
        )
        # Vertex is only viable if toggled on AND we have a project ID
        can_use_vertex = vertex_available and vertex_toggled_on and bool(options.VERTEX_PROJECT)

        (
            paid_toggle_available,
            paid_toggled_on,
        ) = await self._get_toggleable_feature_status('gemini_paid_api', __metadata__)

        task_type = __metadata__.get('task')
        routing_strategy = options.TASK_MODEL_ROUTING if task_type else 'match_main'

        is_free_eligible = self._check_free_tier_eligibility(model_id, model_config, features)

        execution_order: list[str] = []

        match routing_strategy:
            case 'only_free':
                log.debug('Task model routing override: only_free')
                if has_free_key:
                    if not is_free_eligible:
                        log.warning(
                            f"Task model '{model_id}' forced to 'only_free' but is ineligible. "
                            'Expect an upstream API error.'
                        )
                    execution_order = ['free']
                else:
                    log.error("Routing strategy 'only_free' requested, but no Free API Key is configured.")

            case 'free_fallback':
                log.debug('Task model routing override: free_fallback')
                # 1. Attempt Free if keys exist and model is eligible
                if has_free_key and is_free_eligible:
                    execution_order.append('free')

                # 2. Add Paid fallbacks
                if can_use_vertex:
                    execution_order.append('vertex')
                elif has_paid_key:
                    execution_order.append('paid')

                if not execution_order:
                    log.warning("Strategy 'free_fallback' could not find any viable tiers (check keys/eligibility).")

            case 'only_paid':
                log.debug('Task model routing override: only_paid')
                if can_use_vertex:
                    execution_order = ['vertex']
                elif has_paid_key:
                    execution_order = ['paid']
                else:
                    log.error(
                        "Routing strategy 'only_paid' requested, but neither Vertex AI nor Paid API is configured."
                    )

            case _:
                # Default Routing Logic ("match_main")
                if can_use_vertex:
                    execution_order = ['vertex']
                elif paid_toggle_available and paid_toggled_on:
                    if has_paid_key:
                        execution_order = ['paid']
                    else:
                        log.error('Paid API toggle is ON, but GEMINI_PAID_API_KEY is missing.')
                else:
                    # Logic for standard/un-toggled flow
                    if has_free_key:
                        if is_free_eligible:
                            execution_order = ['free']
                            if options.ENABLE_FREE_TIER_FALLBACK:
                                if can_use_vertex:
                                    execution_order.append('vertex')
                                elif has_paid_key:
                                    execution_order.append('paid')
                        else:
                            # FIXME: Does it make sense if paid tier fallback is explicitly blocked?
                            # If model isn't free-eligible, jump straight to paid tiers.
                            # If no paid tier exists, we try free anyway to let the API return the specific error.
                            if can_use_vertex:
                                execution_order = ['vertex']
                            elif has_paid_key:
                                execution_order = ['paid']
                            else:
                                log.warning(f"Model '{model_id}' is ineligible for free tier and no paid keys found.")
                    elif can_use_vertex:
                        execution_order = ['vertex']
                    elif has_paid_key:
                        execution_order = ['paid']

        log.debug(f'Routing strategy for {model_id} ({routing_strategy}): {execution_order}')
        return execution_order

    @staticmethod
    async def _get_toggleable_feature_status(
        filter_id: str,
        __metadata__: Metadata,
    ) -> tuple[bool, bool]:
        """
        Checks the complete status of a toggleable filter (function).

        This function performs a series of checks to determine if a feature
        is available for use and if the user has activated it.

        1. Checks if the filter is installed.
        2. Checks if the filter's master toggle is active in the Functions dashboard.
        3. Checks if the filter is enabled for the current model (or is global).
        4. Checks if the user has toggled the feature ON for the current request.

        Args:
            filter_id: The ID of the filter to check.
            __metadata__: The metadata object for the current request.

        Returns:
            A tuple (is_available: bool, is_toggled_on: bool).
            - is_available: True if the filter is installed, active, and configured for the model.
            - is_toggled_on: True if the user has the toggle ON in the UI for this request.
        """
        # 1. Check if the filter is installed
        f = await Functions.get_function_by_id(filter_id)
        if not f:
            log.warning(
                f"The '{filter_id}' filter is not installed. Install it to use the corresponding front-end toggle."
            )
            return (False, False)

        # 2. Check if the master toggle is active
        if not f.is_active:
            log.warning(
                f"The '{filter_id}' filter is installed but is currently disabled in the "
                'Functions dashboard (master toggle is off). Enable it to make it available.'
            )
            return (False, False)

        # 3. Check if the filter is enabled for the model or is global
        model_info = __metadata__.get('model', {}).get('info', {})
        model_filter_ids = model_info.get('meta', {}).get('filterIds', [])
        is_enabled_for_model = filter_id in model_filter_ids or f.is_global

        log.debug(
            f"Checking model enablement for '{filter_id}': in_model_filters={filter_id in model_filter_ids}, "
            f'is_global={f.is_global} -> is_enabled={is_enabled_for_model}'
        )

        if not is_enabled_for_model:
            # This is a configuration issue, not a user-facing warning. Debug is appropriate.
            model_id = __metadata__.get('model', {}).get('id', 'Unknown')
            log.debug(f"Filter '{filter_id}' is not enabled for model '{model_id}' and is not global.")
            return (False, False)

        # 4. Check if the user has toggled the feature ON for this request
        user_toggled_ids = __metadata__.get('filter_ids', [])
        is_toggled_on = filter_id in user_toggled_ids

        if is_toggled_on:
            log.info(f"Feature '{filter_id}' is available and enabled by the front-end toggle for this request.")
        else:
            log.debug(f"Feature '{filter_id}' is available but not enabled by the front-end toggle for this request.")

        return (True, is_toggled_on)

    def _search_suggestions_text(self, response: types.GenerateContentResponse | None, __metadata__: Metadata) -> str:
        """The text that puts Google's Search Suggestions under a grounded reply, or '' if there is nothing to add."""
        if not response or __metadata__.get('task'):
            return ''
        candidate = self._get_first_candidate(response.candidates)
        metadata = candidate.grounding_metadata if candidate else None
        line = search_suggestions_markdown(metadata) if metadata else ''
        return f'\n\n---\n{line}' if line else ''

    def _get_first_candidate(self, candidates: list[types.Candidate] | None) -> types.Candidate | None:
        """Selects the first candidate, logging a warning if multiple exist."""
        if not candidates:
            # Logging warnings is handled downstream.
            return None
        if len(candidates) > 1:
            log.warning('Multiple candidates found, defaulting to first candidate.')
        return candidates[0]

    def _check_companion_filter_version(self, features: Features | dict) -> None:
        """
        Checks for the presence and version compatibility of the Gemini Manifold Companion filter.
        Logs warnings if the filter is missing or outdated.
        """
        companion_version = features.get('gemini_manifold_companion_version')

        if companion_version is None:
            log.warning(
                'Gemini Manifold Companion filter not detected. '
                'Since v2.0.0, this pipe requires the companion filter to be installed and active. '
                'Please install the companion filter or ensure it is active '
                'for this model (or activate it globally).'
            )
        else:
            # Comparing tuples of integers is a robust way to handle versions like '1.10.0' vs '1.2.0'.
            try:
                companion_v_tuple = tuple(map(int, companion_version.split('.')))
                recommended_v_tuple = tuple(map(int, RECOMMENDED_COMPANION_VERSION.split('.')))

                if companion_v_tuple < recommended_v_tuple:
                    log.warning(
                        f'The installed Gemini Manifold Companion filter version ({companion_version}) is older than '
                        f'the recommended version ({RECOMMENDED_COMPANION_VERSION}). '
                        'Some features may not work as expected. Please update the filter.'
                    )
                else:
                    log.debug(f'Gemini Manifold Companion filter detected with version: {companion_version}')
            except (ValueError, TypeError):
                # This handles cases where the version string is malformed (e.g., '1.a.0').
                log.error(f"Could not parse companion version string: '{companion_version}'. Version check skipped.")

    # endregion 1.7 Utility helpers

    # endregion 1. Helper methods inside the Pipe class


# region Option resolution

OPTION_SYNONYMS: Final[dict[str, str]] = {
    'reasoning_effort': 'THINKING_CONFIG_RULES',
    'thinking_budget': 'THINKING_CONFIG_RULES',
    'thinking_level': 'THINKING_CONFIG_RULES',
}

# Dynamic sets distinguishing overridable vs admin-only valve options
USER_OVERRIDABLE_VALVE_FIELDS: Final[set[str]] = set(_SharedValves.model_fields.keys())
ADMIN_ONLY_VALVE_FIELDS: Final[set[str]] = set(Pipe.Valves.model_fields.keys()) - USER_OVERRIDABLE_VALVE_FIELDS

# Pre-computed case-insensitive lookup dictionaries
_VALVE_FIELD_LOOKUP: Final[dict[str, str]] = {
    field_name.lower(): field_name for field_name in Pipe.Valves.model_fields.keys()
}

_SYNONYM_LOOKUP: Final[dict[str, str]] = {
    synonym.lower(): canonical_target for synonym, canonical_target in OPTION_SYNONYMS.items()
}


def canonicalize_option_key(key: str) -> str:
    """
    Normalizes an option key using case-insensitive lookup against synonyms
    and known valve fields. Returns the canonical key name or the stripped key if custom.
    """
    key_clean = key.strip()
    key_lower = key_clean.lower()

    if canonical := _SYNONYM_LOOKUP.get(key_lower):
        return canonical

    if canonical := _VALVE_FIELD_LOOKUP.get(key_lower):
        return canonical

    return key_clean


class ResolvedOptions(Pipe.Valves):
    """
    Consolidated configuration combining Admin Valves, User Valves,
    Model Advanced Params, and Chat Advanced Params according to priority.

    Allows extra dynamic options defined at model or chat levels.
    """

    model_config = ConfigDict(extra='allow')

    def get_custom_params(self) -> dict[str, Any]:
        """Returns extra parameters not defined in Pipe.Valves."""
        valve_fields = set(Pipe.Valves.model_fields.keys())
        return {k: v for k, v in self.model_dump().items() if k not in valve_fields}


def _resolve_options(
    admin_valves: Pipe.Valves,
    user_valves: _SharedValves | None,
    user_email: str,
    body: Body,
    metadata: Metadata,
) -> ResolvedOptions:
    """
    Open WebUI (v0.12+) has already merged all parameter sources into `body`
    by the time the pipe runs (global defaults < model page params < chat params,
    with body-level keys winning over model-side writes), so anything unknown in
    `body` is simply adopted as an option.

    Admin-only options cannot be overridden by user-level sources.
    Option keys and synonyms are normalized case-insensitively.
    """
    # Priority 1: Base options from Admin Valves
    merged_data = admin_valves.model_dump()

    # Priority 2: User Valves (user-overridable fields only)
    if user_valves is not None:
        for field_name in USER_OVERRIDABLE_VALVE_FIELDS:
            user_val = getattr(user_valves, field_name, None)
            if user_val is not None and user_val != '':
                merged_data[field_name] = user_val

    # Enforce admin authentication security rules
    user_whitelist = admin_valves.AUTH_WHITELIST.split(',') if admin_valves.AUTH_WHITELIST else []
    if admin_valves.USER_MUST_PROVIDE_AUTH_CONFIG and user_email not in user_whitelist:
        log.info(
            f"User '{user_email}' is required to provide their own authentication credentials"
            ' due to USER_MUST_PROVIDE_AUTH_CONFIG=True.'
        )
        merged_data['GEMINI_FREE_API_KEY'] = getattr(user_valves, 'GEMINI_FREE_API_KEY', None) if user_valves else None
        merged_data['GEMINI_PAID_API_KEY'] = getattr(user_valves, 'GEMINI_PAID_API_KEY', None) if user_valves else None
        merged_data['VERTEX_PROJECT'] = None
        merged_data['USE_VERTEX_AI'] = False

    # Priority 3: Anything that the backend merged into the body is treated as
    # an option override. Since Open WebUI v0.12 the backend itself resolves
    # the priority between admin defaults, model page params and chat params
    # before the pipe runs, so no per-source distinction is needed here.
    known_body_keys = {
        'stream',
        'model',
        'messages',
        'files',
        'options',
        'stream_options',
        'features',
        'metadata',
        'params',
        'tool_ids',
        'tools',
        'tool_choice',
        'variables',
        'skill_ids',
        'terminal_id',
        'chat_id',
    }
    body_options = {k: v for k, v in body.items() if k not in known_body_keys}
    if isinstance(body.get('options'), dict):
        for opt_k, opt_v in body['options'].items():  # type: ignore[reportTypedDictNotRequiredAccess]
            if opt_k not in body_options:
                body_options[opt_k] = opt_v

    for raw_key, val in body_options.items():
        if val is None or val == '':
            continue
        canonical_key = canonicalize_option_key(raw_key)
        if canonical_key in ADMIN_ONLY_VALVE_FIELDS:
            log.warning(
                f"Body parameter '{raw_key}' attempts to override admin-only valve"
                f" '{canonical_key}'. Ignoring override."
            )
            continue
        merged_data[canonical_key] = val

    return ResolvedOptions(**merged_data)


# endregion Option resolution
