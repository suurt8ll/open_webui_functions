"""
title: Mask Painter
id: gemini_mask_painter
description: Paint over an image in the chat to mark what may change, then send it as a masked edit to Nano Banana 3.
author: suurt8ll
author_url: https://github.com/suurt8ll
funding_url: https://github.com/suurt8ll/open_webui_functions
license: MIT
version: 1.0.0
"""

# The painter attaches the image and a black-and-white `mask.png` to the message box. The Gemini Manifold pipe
# (`gemini_manifold.py`) recognizes the pair by the mask's file name and sends a hard masked edit; see its docs.
# Everything else happens in the browser: the action only finds the chat's images and opens the painter.

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from typing import Any, Final

# Images in replies, as the pipe writes them: ![Generated Image](/api/v1/files/<id>/content). Only links to Open
# WebUI's own file API are used: the painter loads them with the user's token, which must not go to other sites.
_IMAGE_LINK: Final = re.compile(r'!\[[^\]]*\]\((/api/v1/files/[A-Za-z0-9_-]+/content)\)')
MAX_IMAGES: Final = 12


def _message_text(message: dict[str, Any]) -> str:
    content = message.get('content')
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(
            item.get('text') or '' for item in content if isinstance(item, dict) and item.get('type') == 'text'
        )
    return ''


def find_chat_images(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """
    Returns the images that can be painted on: those of the reply whose button was clicked (the last message)
    first, then those of earlier messages from the newest to the oldest, without duplicates.
    """
    images: list[dict[str, str]] = []
    seen: set[str] = set()
    for age, message in enumerate(reversed(messages)):
        urls = [url for url in _IMAGE_LINK.findall(_message_text(message)) if url not in seen]
        for n, url in enumerate(urls, start=1):
            seen.add(url)
            where = 'This reply' if age == 0 else 'An earlier message'
            images.append({'url': url, 'label': f'{where}, image {n}' if len(urls) > 1 else where})
            if len(images) == MAX_IMAGES:
                return images
    return images


def painter_script(images: list[dict[str, str]]) -> str:
    """The JavaScript that opens the painter. `json.dumps` escapes non-ASCII, so the config is a safe JS literal."""
    return PAINTER_JS.replace('__CONFIG__', json.dumps({'images': images}))


class Action:
    # The button icon. Open WebUI reads it from here when the frontmatter has no `icon_url`.
    icon_url: Final = (
        'data:image/svg+xml;base64,'
        'PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ry'
        'b2tlPSJibGFjayIgc3Ryb2tlLXdpZHRoPSIxLjgiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3Vu'
        'ZCI+PHJlY3QgeD0iMyIgeT0iMyIgd2lkdGg9IjE4IiBoZWlnaHQ9IjE4IiByeD0iMiIgc3Ryb2tlLWRhc2hhcnJheT0iMi41IDIu'
        'NSIvPjxwYXRoIGQ9Ik0xOCA2IDExLjUgMTIuNSIvPjxwYXRoIGQ9Ik0xMS41IDEyLjVjLTEuNy0uOC00IC4zLTQgMi41IDAgMS4y'
        'LS43IDItMS41IDIuNSAyLjguOCA2LjUuMyA2LjUtMi44IDAtLjktLjQtMS43LTEtMi4yeiIgZmlsbD0iYmxhY2siLz48L3N2Zz4='
    )

    async def action(
        self,
        body: dict[str, Any],
        __event_call__: Callable[[dict[str, Any]], Awaitable[Any]] | None = None,
    ) -> None:
        if __event_call__ is None:
            return
        images = find_chat_images(body.get('messages') or [])
        # The script opens the painter and returns at once; the painter attaches the files itself.
        await __event_call__({'type': 'execute', 'data': {'code': painter_script(images)}})


# Runs in the Open WebUI page (the `execute` event), inside an async function. The painter lives in a shadow root so
# that Open WebUI's styles and the painter's styles don't mix.
PAINTER_JS: Final = r"""
const CONFIG = __CONFIG__;
const HOST_ID = 'gemini-mask-painter';
document.getElementById(HOST_ID)?.remove();

const host = document.createElement('div');
host.id = HOST_ID;
host.style.cssText = 'position: fixed; inset: 0; z-index: 2147483000;';
const root = host.attachShadow({ mode: 'open' });
root.innerHTML = `
<style>
  * { box-sizing: border-box; }
  .backdrop {
    position: fixed; inset: 0; display: flex; flex-direction: column; outline: none;
    background: #141416; color: #eee;
    font: 14px/1.4 system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
  }
  .bar, .foot { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 10px 14px; }
  .bar { border-bottom: 1px solid #333; }
  .foot { border-top: 1px solid #333; align-items: stretch; }
  .title { font-weight: 600; margin-right: auto; }
  button {
    font: inherit; color: #eee; background: #2a2a2f; border: 1px solid #45454c; border-radius: 8px;
    padding: 6px 12px; cursor: pointer;
  }
  button:hover:not(:disabled) { background: #37373d; }
  button:disabled { opacity: 0.4; cursor: default; }
  button[aria-pressed='true'] { background: #eee; color: #111; border-color: #eee; }
  button.primary { background: #fff; color: #111; border-color: #fff; font-weight: 600; }
  label { display: flex; align-items: center; gap: 6px; color: #bbb; }
  .thumbs { display: flex; gap: 8px; padding: 8px 14px; overflow-x: auto; border-bottom: 1px solid #333; }
  .thumbs button { flex: none; width: 56px; height: 56px; padding: 0; overflow: hidden; border-width: 2px; }
  .thumbs button[aria-pressed='true'] { border-color: #fff; background: #2a2a2f; }
  .thumbs img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .stage { flex: 1; min-height: 0; position: relative; display: flex; align-items: center; justify-content: center; }
  .canvas-wrap { position: relative; }
  canvas { display: block; }
  canvas.mask { position: absolute; inset: 0; opacity: 0.55; touch-action: none; cursor: none; }
  .cursor {
    position: absolute; display: none; pointer-events: none; border-radius: 50%; transform: translate(-50%, -50%);
    border: 1.5px solid #fff; box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.8);
  }
  .message { max-width: 460px; padding: 0 16px; text-align: center; color: #ccc; }
  textarea {
    flex: 1; min-width: 200px; height: 44px; resize: vertical; font: inherit; color: #eee; background: #1c1c20;
    border: 1px solid #45454c; border-radius: 8px; padding: 8px 10px;
  }
  .hint { padding: 0 14px 10px; font-size: 12px; color: #9a9aa2; }
  .status { padding: 0 14px 8px; font-size: 13px; color: #ff8a80; }
  [hidden] { display: none !important; }
</style>
<div class="backdrop" tabindex="-1" role="dialog" aria-modal="true" aria-label="Paint an edit mask">
  <div class="bar">
    <span class="title">Paint the area to change</span>
    <button data-tool="brush" title="Brush (B)">Brush</button>
    <button data-tool="eraser" title="Eraser (E)">Eraser</button>
    <label>Size <input class="size" type="range" min="4" max="240" value="48"></label>
    <button class="undo" title="Undo (Ctrl+Z)">Undo</button>
    <button class="invert" title="Swap the painted and unpainted areas">Invert</button>
    <button class="clear">Clear</button>
    <button class="open" title="Paint over an image from your computer">Open image…</button>
    <input class="file" type="file" accept="image/png,image/jpeg,image/webp" hidden>
    <button class="cancel" title="Close without attaching anything (Esc)">Cancel</button>
  </div>
  <div class="thumbs" hidden></div>
  <div class="stage">
    <div class="canvas-wrap" hidden>
      <canvas class="image"></canvas>
      <canvas class="mask"></canvas>
      <div class="cursor"></div>
    </div>
    <div class="message"></div>
  </div>
  <div class="status" role="status" hidden></div>
  <div class="foot">
    <textarea class="prompt" placeholder="Describe the change (optional, goes into the message box)"></textarea>
    <button class="attach primary">Attach to message</button>
  </div>
  <div class="hint">
    Only the painted area can change; the rest of the image is kept. The image and a black-and-white mask.png
    are attached to your message. Send it to a model that supports masked edits, such as Nano Banana 3.
  </div>
</div>`;
document.body.appendChild(host);

const $ = (selector) => root.querySelector(selector);
const backdrop = $('.backdrop');
const stage = $('.stage');
const wrap = $('.canvas-wrap');
const imageCanvas = $('canvas.image');
const maskCanvas = $('canvas.mask');
const maskCtx = maskCanvas.getContext('2d', { willReadFrequently: true });
const cursor = $('.cursor');
const message = $('.message');
const status = $('.status');
const thumbs = $('.thumbs');
const sizeInput = $('.size');
const promptBox = $('.prompt');
const attachButton = $('.attach');
const fileInput = $('.file');

// The overlay shows the painted area in color; the exported mask is white where the image may change.
const DISPLAY = { mark: '#ff4081', erase: '#000', eraseMode: 'destination-out', invertMode: 'xor', transparent: true };
const EXPORT = { mark: '#fff', erase: '#000', eraseMode: 'source-over', invertMode: 'difference', transparent: false };
const EXTENSIONS = { 'image/png': 'png', 'image/jpeg': 'jpg', 'image/webp': 'webp' };

// `ops` is the painting history in image pixels, replayed to redraw, undo and export at any size.
const state = { tool: 'brush', ops: [], stroke: null, bitmap: null, blob: null, scale: 1, busy: false, loadId: 0 };

function setMessage(text) {
  message.textContent = text;
  message.hidden = !text;
}

function setStatus(text) {
  status.textContent = text;
  status.hidden = !text;
}

function drawOp(ctx, op, k, style) {
  const { width, height } = ctx.canvas;
  ctx.save();
  if (op.type === 'clear') {
    if (style.transparent) {
      ctx.clearRect(0, 0, width, height);
    } else {
      ctx.fillStyle = style.erase;
      ctx.fillRect(0, 0, width, height);
    }
  } else if (op.type === 'invert') {
    ctx.globalCompositeOperation = style.invertMode;
    ctx.fillStyle = style.mark;
    ctx.fillRect(0, 0, width, height);
  } else {
    const erasing = op.type === 'eraser';
    ctx.globalCompositeOperation = erasing ? style.eraseMode : 'source-over';
    ctx.fillStyle = ctx.strokeStyle = erasing ? style.erase : style.mark;
    ctx.lineWidth = op.radius * 2 * k;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    const [first, ...rest] = op.points;
    ctx.beginPath();
    if (rest.length === 0) {
      ctx.arc(first[0] * k, first[1] * k, op.radius * k, 0, 2 * Math.PI);
      ctx.fill();
    } else {
      ctx.moveTo(first[0] * k, first[1] * k);
      for (const [x, y] of rest) ctx.lineTo(x * k, y * k);
      ctx.stroke();
    }
  }
  ctx.restore();
}

function displayScale() {
  return maskCanvas.width / state.bitmap.width;
}

function redrawMask() {
  maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
  if (!state.bitmap) return;
  const k = displayScale();
  for (const op of state.ops) drawOp(maskCtx, op, k, DISPLAY);
  if (state.stroke) drawOp(maskCtx, state.stroke, k, DISPLAY);
}

function hasMask() {
  if (!state.bitmap || !maskCanvas.width) return false;
  const { data } = maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
  for (let i = 3; i < data.length; i += 4) if (data[i] > 127) return true;
  return false;
}

function updateButtons() {
  const loaded = Boolean(state.bitmap);
  $('.undo').disabled = state.ops.length === 0;
  $('.invert').disabled = !loaded;
  $('.clear').disabled = !loaded || state.ops.length === 0;
  attachButton.disabled = state.busy || !hasMask();
  for (const button of root.querySelectorAll('[data-tool]')) {
    button.setAttribute('aria-pressed', String(button.dataset.tool === state.tool));
  }
}

function addOp(op) {
  state.ops.push(op);
  redrawMask();
  updateButtons();
}

function undo() {
  if (!state.ops.length) return;
  state.ops.pop();
  redrawMask();
  updateButtons();
}

function layout() {
  if (!state.bitmap) return;
  const { width, height } = state.bitmap;
  const box = stage.getBoundingClientRect();
  state.scale = Math.max(0.01, Math.min((box.width - 32) / width, (box.height - 32) / height));
  const cssWidth = Math.max(1, Math.round(width * state.scale));
  const cssHeight = Math.max(1, Math.round(height * state.scale));
  const ratio = window.devicePixelRatio || 1;
  wrap.style.width = `${cssWidth}px`;
  wrap.style.height = `${cssHeight}px`;
  for (const canvas of [imageCanvas, maskCanvas]) {
    canvas.style.width = `${cssWidth}px`;
    canvas.style.height = `${cssHeight}px`;
    canvas.width = Math.round(cssWidth * ratio);
    canvas.height = Math.round(cssHeight * ratio);
  }
  const imageCtx = imageCanvas.getContext('2d');
  imageCtx.imageSmoothingQuality = 'high';
  imageCtx.drawImage(state.bitmap, 0, 0, imageCanvas.width, imageCanvas.height);
  redrawMask();
}

const resizeObserver = new ResizeObserver(() => layout());
resizeObserver.observe(stage);

// Painting. The brush size is in screen pixels, so it looks the same whatever the image's resolution.
function toImagePoint(event) {
  const box = maskCanvas.getBoundingClientRect();
  return [(event.clientX - box.left) / state.scale, (event.clientY - box.top) / state.scale];
}

function moveCursor(event) {
  const box = maskCanvas.getBoundingClientRect();
  const size = `${sizeInput.value}px`;
  Object.assign(cursor.style, {
    display: 'block',
    width: size,
    height: size,
    left: `${event.clientX - box.left}px`,
    top: `${event.clientY - box.top}px`,
  });
}

maskCanvas.addEventListener('pointerdown', (event) => {
  if (!state.bitmap || event.button !== 0) return;
  event.preventDefault();
  maskCanvas.setPointerCapture(event.pointerId);
  const radius = Number(sizeInput.value) / 2 / state.scale;
  state.stroke = { type: state.tool, radius, points: [toImagePoint(event)] };
  drawOp(maskCtx, state.stroke, displayScale(), DISPLAY);
  moveCursor(event);
});

maskCanvas.addEventListener('pointermove', (event) => {
  moveCursor(event);
  const stroke = state.stroke;
  if (!stroke) return;
  const coalesced = event.getCoalescedEvents ? event.getCoalescedEvents() : [];
  for (const e of coalesced.length ? coalesced : [event]) {
    const point = toImagePoint(e);
    const last = stroke.points[stroke.points.length - 1];
    stroke.points.push(point);
    drawOp(maskCtx, { ...stroke, points: [last, point] }, displayScale(), DISPLAY);
  }
});

function endStroke() {
  if (!state.stroke) return;
  state.ops.push(state.stroke);
  state.stroke = null;
  updateButtons();
}

maskCanvas.addEventListener('pointerup', endStroke);
maskCanvas.addEventListener('pointercancel', endStroke);
maskCanvas.addEventListener('pointerleave', () => {
  cursor.style.display = 'none';
});

// Loading images.
async function fetchImage(url) {
  const headers = localStorage.token ? { Authorization: `Bearer ${localStorage.token}` } : {};
  const response = await fetch(url, { headers, credentials: 'same-origin' });
  if (!response.ok) throw new Error(`Could not load the image (HTTP ${response.status}).`);
  return response.blob();
}

async function showImage(loadBlob) {
  if (state.ops.length && !window.confirm('Discard the mask you painted?')) return false;
  const loadId = ++state.loadId;
  Object.assign(state, { ops: [], stroke: null });
  state.bitmap?.close();
  state.bitmap = state.blob = null;
  wrap.hidden = true;
  setStatus('');
  setMessage('Loading the image…');
  updateButtons();
  try {
    const blob = await loadBlob();
    let bitmap;
    try {
      bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
    } catch {
      throw new Error('The browser cannot open this image.');
    }
    if (loadId !== state.loadId) {
      bitmap.close();
      return false;
    }
    Object.assign(state, { bitmap, blob });
    setMessage('');
    wrap.hidden = false;
    layout();
    updateButtons();
    return true;
  } catch (error) {
    if (loadId === state.loadId) setMessage(error.message);
    return false;
  }
}

function markThumb(index) {
  thumbs.querySelectorAll('button').forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
}

async function selectImage(index) {
  if (await showImage(() => fetchImage(CONFIG.images[index].url))) markThumb(index);
}

CONFIG.images.forEach((image, index) => {
  const button = document.createElement('button');
  button.title = image.label;
  button.setAttribute('aria-label', image.label);
  const img = document.createElement('img');
  img.src = image.url;
  img.alt = '';
  button.append(img);
  button.addEventListener('click', () => selectImage(index));
  thumbs.append(button);
});
thumbs.hidden = CONFIG.images.length < 2;

$('.open').addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', async () => {
  const file = fileInput.files && fileInput.files[0];
  fileInput.value = '';
  if (file && (await showImage(async () => file))) markThumb(-1);
});

// Attaching. Open WebUI uploads the files as if the user had picked them; the pipe then finds the mask by its name.
async function sniffType(blob) {
  const b = new Uint8Array(await blob.slice(0, 12).arrayBuffer());
  const ascii = (from, to) => String.fromCharCode(...b.slice(from, to));
  if (b[0] === 0x89 && ascii(1, 4) === 'PNG') return 'image/png';
  if (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return 'image/jpeg';
  if (ascii(0, 4) === 'RIFF' && ascii(8, 12) === 'WEBP') return 'image/webp';
  return null;
}

async function canvasFile(canvas, name) {
  return new File([await canvas.convertToBlob({ type: 'image/png' })], name, { type: 'image/png' });
}

async function imageFile() {
  // The original bytes are sent unchanged, so the edit starts from exactly the image that was painted on.
  const type = await sniffType(state.blob);
  if (type) return new File([state.blob], `image.${EXTENSIONS[type]}`, { type });
  // Other formats the browser can open (GIF, BMP, ...) are sent as PNG.
  const canvas = new OffscreenCanvas(state.bitmap.width, state.bitmap.height);
  canvas.getContext('2d').drawImage(state.bitmap, 0, 0);
  return canvasFile(canvas, 'image.png');
}

async function maskFile() {
  // Same size as the image, so the pipe also recognizes it in temporary chats, where files have no names.
  const { width, height } = state.bitmap;
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = EXPORT.erase;
  ctx.fillRect(0, 0, width, height);
  for (const op of state.ops) drawOp(ctx, op, 1, EXPORT);
  return canvasFile(canvas, 'mask.png');
}

function findChatFileInput() {
  for (let el = document.getElementById('chat-input'); el && el !== document.body; el = el.parentElement) {
    const input = el.querySelector('input[type="file"][multiple]');
    if (input) return input;
  }
  return null;
}

async function attach() {
  if (state.busy || !state.bitmap) return;
  state.busy = true;
  attachButton.textContent = 'Attaching…';
  setStatus('');
  updateButtons();
  try {
    const input = findChatFileInput();
    if (!input) throw new Error('Could not find the message box of this chat.');
    const transfer = new DataTransfer();
    transfer.items.add(await imageFile());
    transfer.items.add(await maskFile());
    input.files = transfer.files;
    input.dispatchEvent(new Event('change', { bubbles: true }));
    const text = promptBox.value.trim();
    if (text) window.postMessage({ type: 'input:prompt', text }, window.location.origin);
    close();
  } catch (error) {
    setStatus(error.message || String(error));
  } finally {
    state.busy = false;
    attachButton.textContent = 'Attach to message';
    if (host.isConnected) updateButtons();
  }
}

function close() {
  resizeObserver.disconnect();
  state.bitmap?.close();
  host.remove();
  document.getElementById('chat-input')?.focus();
}

function cancel() {
  if (!state.ops.length || window.confirm('Close without attaching the mask?')) close();
}

// Controls.
for (const button of root.querySelectorAll('[data-tool]')) {
  button.addEventListener('click', () => {
    state.tool = button.dataset.tool;
    updateButtons();
  });
}
$('.undo').addEventListener('click', undo);
$('.invert').addEventListener('click', () => addOp({ type: 'invert' }));
$('.clear').addEventListener('click', () => addOp({ type: 'clear' }));
$('.cancel').addEventListener('click', close);
attachButton.addEventListener('click', attach);

function resize(factor) {
  const value = Math.round(Number(sizeInput.value) * factor);
  sizeInput.value = String(Math.min(Number(sizeInput.max), Math.max(Number(sizeInput.min), value)));
}

// Keys stay inside the painter, so Open WebUI's shortcuts don't fire while painting or typing here.
backdrop.addEventListener('keydown', (event) => {
  event.stopPropagation();
  if (event.key === 'Escape') {
    event.preventDefault();
    cancel();
    return;
  }
  if (event.target === promptBox) return;
  const key = event.key.toLowerCase();
  if ((event.ctrlKey || event.metaKey) && key === 'z') {
    event.preventDefault();
    undo();
  } else if (key === 'b' || key === 'e') {
    state.tool = key === 'b' ? 'brush' : 'eraser';
    updateButtons();
  } else if (key === '[' || key === ']') {
    resize(key === '[' ? 1 / 1.25 : 1.25);
  }
});

updateButtons();
backdrop.focus();
if (CONFIG.images.length) {
  selectImage(0);
} else {
  setMessage('There is no generated image in this chat. Use “Open image…” to paint over an image from your computer.');
}
return 'opened';
"""
