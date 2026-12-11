# `gemini_manifold.py` - Detailed Documentation

This document provides a comprehensive overview of the `gemini_manifold.py` Open WebUI plugin.

## Description

This is a manifold pipe function that adds support for Google's Gemini Studio API and Vertex AI into Open WebUI using `google-genai` SDK.

## Features

Here's a breakdown of implemented and planned features for the Gemini Manifold plugin:

**Implemented Features:**

-   [x] Display thinking summary
-   [x] Thinking budget
-   [x] Reasoning toggle (Reason filter function required, see [it's doc](../filters/gemini_reasoning_toggle.md))
-   [x] Native image generation and editing (image output), including transparent backgrounds, hard mask-based edits, upscaling and layered SVG output on Nano Banana 3, and image search grounding (see [Image generation and editing](#image-generation-and-editing))
-   [x] Document understanding (PDF and plaintext files). (Gemini Manifold Companion >= 1.4.0 filter required, see [it's doc](../filters/gemini_manifold_companion.md))
-   [x] Image input
-   [x] YouTube video input (automatically detects youtube.com and youtu.be URLs in messages)
-   [x] Video input support (other than YouTube URLs)
-   [x] Audio input support
-   [x] Google Files API
-   [x] Grounding with Google Search (Gemini Manifold Companion >= 1.2.0 required), with Google's search suggestions under the reply (see [Search suggestions](#search-suggestions))
-   [x] Grounding with Google Maps (Gemini Manifold Companion >= 1.7.0 required). If you want to toggle this just like reasoning then install [Google Maps Grounding](../../../plugins/filters/gemini_map_grounding_toggle.py) filter function.
-   [x] Display citations in the front-end. (Gemini Manifold Companion >= 1.5.0 required)
-   [x] Permissive safety settings (Gemini Manifold Companion >= 1.3.0 required)
-   [x] Each user can decide to use their own API key.
-   [x] Token usage data
-   [x] Code execution tool. (Gemini Manifold Companion >= 1.1.0 required)
-   [x] URL context tool (Gemini Manifold Companion >= 1.5.0 required if you want to see citations in the front-end). If you want to toggle this then install [URL Context](../../../plugins/filters/gemini_url_context_toggle.py) filter function.
-   [x] Streaming and non-streaming responses.

**Planned Features:**

-   [ ] Native tool calling
-   [ ] Ability to easily switch between paid and free API

## Installation

To install this plugin, navigate to the [Open WebUI Community page for Gemini Manifold](https://openwebui.com/f/suurt8ll/gemini_manifold_google_genai) and click the white "Get" button.

## Configuration

After installation, click the gear icon next to the `gemini_manifold_google_genai` function within Open WebUI. At a minimum, you must enter your Google Gemini API key. Other configurable options are also available on that settings page.

## Usage

If the whitelist and blacklist are configured to allow models, those models will appear in the Open WebUI model selection list. If valid credentials for both Gemini Developer API and Vertex AI are provided then the models get fetched from both sources and merged together. To use a Gemini model, simply select it from the list and begin your chat.

## Image generation and editing

Image models (Nano Banana 3, Nano Banana 2.1, ...) are configured through the `image_generation` section of their entry in the model config YAML (`gemini_models.yaml`). The plugin only sends options that a model declares there.

### Options

These can be set by the admin, overridden in user valves, or set per chat as custom parameters (e.g. `image_background: transparent`):

-   `IMAGE_RESOLUTION`: `512PX`, `1K`, `2K`, `4K` or `8K` (`8K` is Nano Banana 3 only). Images above `1K` are requested without streaming, because large images used to break the SDK's streaming parser.
-   `IMAGE_ASPECT_RATIO`: one of the model's `aspect_ratios`.
-   `IMAGE_BACKGROUND`: `AUTO`, `TRANSPARENT` or `OPAQUE`. Only sent to models with `background: true` (Nano Banana 3). `TRANSPARENT` asks for an RGBA image.
-   `IMAGE_TASK`: `UPSCALE` or `SVG_LAYERING`, see [Upscaling and layered SVG](#upscaling-and-layered-svg-nano-banana-3). Only used by models that list the task under `tasks`.
-   `IMAGE_SEARCH_GROUNDING`: `true` lets the model search for images as well as web pages when the Google Search toggle is on. Only used on the Gemini Developer API, by models with `image_search: true` (Nano Banana 3, Nano Banana 2.1, Gemini 3.1 Flash Image). Off by default: each search query is billed, and image search cannot look up people.

Image models do not accept a maximum output length, so the chat's `max_tokens` is not sent to them.

Image models that list `thinking_levels` only get those levels: Nano Banana 3 and 2.1 take `MINIMAL`, `MEDIUM` (default) and `HIGH`; Gemini 3.1 Flash Image and Flash Lite Image take `MINIMAL` (default) and `HIGH`. Another level from `THINKING_CONFIG_RULES` is not sent (a toast says so), and the model uses its default. To set a level for image models only, add a rule for them, e.g. `{"nano-banana": "HIGH", ".*": "LOW"}`.

### Upscaling and layered SVG (Nano Banana 3)

These are special requests selected with `IMAGE_TASK`. The easiest way to use them is a workspace model per task: create a model based on Nano Banana 3 (e.g. "Nano Banana Upscaler") and add the custom parameter `IMAGE_TASK` = `UPSCALE` (or `SVG_LAYERING`) under its advanced parameters. Switch to that model in a chat when you need it.

**`UPSCALE`** upscales images without changing their content and keeps their aspect ratio.

-   It upscales the images attached to your message (1 to 14). With no attachment, it upscales the images of the latest reply that has any, e.g. the image Nano Banana just generated.
-   Only the images are sent: the API rejects text, so the message text is ignored, and so is the rest of the conversation.
-   The target size is `IMAGE_RESOLUTION`: `2K`, `4K` or `8K` (another value, or none, gives `2K`). `8K` needs an input of at least `2K`, so upscale a `1K` image to `2K` first. `IMAGE_ASPECT_RATIO` and `IMAGE_BACKGROUND` are not sent.

**`SVG_LAYERING`** generates an editable layered SVG (with `<text>` elements and `<g>` groups) and a PNG preview. The preview is shown in the chat and the SVG is offered as a download link. Layered SVG generation is single-turn, so only your latest message is sent, not the rest of the conversation.

Neither task supports tools, so Google Search and code execution are turned off for them (a toast says so). Both are requested without streaming and can take several minutes, especially at `4K` and `8K`.

### Image search

With `IMAGE_SEARCH_GROUNDING` on and the Google Search toggle enabled, supported models can use images from Google Search as visual context. The companion filter lists the sources under the reply as links to the page that contains each image (not the image file itself), as Google's display requirements ask, and adds the image search queries to the search status.

### Masked edits (Nano Banana 3)

A hard mask-based edit changes only the white part of a black-and-white mask and keeps every black pixel as it was. It is enabled for models with `masked_editing: true`.

The easiest way to make the mask is the [Mask Painter](../actions/gemini_mask_painter.md) action: click its button under a reply, paint over the area to change, and it attaches the image and the mask for you. To make the mask yourself:

1.  Make a mask the same size and shape as the image you want to edit: paint the area to change white and leave the rest black (or transparent).
2.  Attach the image and the mask to your message, and name the mask file with the word `mask`, e.g. `mask.png` or `photo_mask.png`.
3.  Describe the change in the message, e.g. "Replace the mug in the masked area with a ceramic teapot."

To edit the image the model just generated without the painter, download it, draw a mask over it and attach only the mask: it is applied to the latest generated image in the chat.

The plugin turns the mask into what the API expects: a binary PNG of exactly the image's size (soft brush edges are rounded to black or white, and a mask exported at another resolution is scaled). It also applies the image's EXIF rotation, and scales the image and mask to fit the API's input limits (at least 512 px on the short side and about 2048x2048 pixels in total). A toast confirms the masked edit and any resizing.

If a file named like a mask cannot be used (no white area, a different shape than the image, an image wider than 8:1, several masks), the request stops with an error instead of making an unmasked edit. Rename the file if it is not meant as a mask.

Without a `mask` file name, for example in temporary chats where files have no names, an attachment is used as a mask only if it is black and white and exactly the same size in pixels as another attached image.

Only the latest message is sent as a masked edit. Masks attached to earlier messages are left out of the conversation history.

### Long chats with large images

Generated images in the chat history are sent back inline, as the API returned them. The Gemini Developer API accepts at most 100 MB of inline data per request, which a few 4K or 8K images can exceed. When a request would go over that (counted with the base64 encoding the files travel in, with 5 MB kept free for the rest of the request), the plugin uploads the largest files to the Google Files API and sends references to them instead, until the request fits. The image bytes and thought signatures are sent unchanged; only how the file is sent changes. Uploads are reused for 48 hours, so later messages in the chat don't upload them again.

This needs the Files API: it is not used when `USE_FILES_API` is off or in temporary chats, and the plugin then warns that the request will probably fail. Edit masks and their base image, and SVG files, always stay inline. Vertex AI requests are not checked.

### Limitations

-   On the Gemini Developer API the plugin cannot choose the output format (the API rejects `output_mime_type`). With the format unset, the API returns transparent images as PNG and opaque images as JPEG, so `IMAGE_BACKGROUND: TRANSPARENT` gives RGBA PNGs. The plugin stores whatever format the API returns.
-   With Search grounding, the reply ends with Google's search suggestions (see [Search suggestions](#search-suggestions)).
-   The model config is fetched from `MODEL_CONFIG_PATH` (the companion filter's setting). Models only get the options above if that YAML has their `image_generation` entries.

## Search suggestions

The [Gemini API terms](https://ai.google.dev/gemini-api/terms#grounding-with-google-search) require that a reply grounded with Google Search is shown with the Search Suggestions the API returns, and that using a suggestion takes the user straight to its Google Search results page.

The plugin adds them as the last line of the reply, under a horizontal rule:

> Google Search suggestions: [euro 2024 final](https://www.google.com/search?q=euro+2024+final) · [euro 2024 top scorer](https://www.google.com/search?q=euro+2024+top+scorer)

Each link has the text and the URL Google returned. The line is not sent back to the model in later turns, and the plugin does not track clicks.

Google returns the suggestions as styled HTML (`searchEntryPoint.renderedContent`), and the plugin shows plain links instead. Open WebUI can only show HTML from a plugin in a sandboxed iframe (an embed), which it draws above the reply. A page opened from that sandbox stays sandboxed, and Google Search refuses to load there (the browser shows "www.google.com is blocked"). Links in the reply text open normally. If Open WebUI adds `allow-popups-to-escape-sandbox` to its embeds, the HTML could be shown as it is.

-   The line is part of the reply, so Open WebUI saves it with the chat, and it is included when the reply is copied or read aloud. The terms allow keeping the text of grounded replies in a user's chat history, but do not mention keeping Search Suggestions. Decide whether this storage fits your deployment.
-   If the suggestions HTML has no links the plugin recognizes, it links the search queries instead.
-   Titles, tags and other Open WebUI tasks do not get the line.

## Troubleshooting

If you encounter issues, check the Open WebUI logs for error messages. The logs contain detailed information that should help pinpoint the problem. If you need further assistance, please open a new issue in this repository.

## Contributing

See `CONTRIBUTING.md`. For this plugin, I've also included several ideas in `TODO` comments within the code. These comments can serve as a starting point for contributions, but feel free to propose completely new features as well!

## License

MIT License. See the `LICENSE` file for details.