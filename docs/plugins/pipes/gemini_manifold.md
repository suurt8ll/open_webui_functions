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
-   [x] Native image generation and editing (image output), including transparent backgrounds and hard mask-based edits on Nano Banana 3 (see [Image generation and editing](#image-generation-and-editing))
-   [x] Document understanding (PDF and plaintext files). (Gemini Manifold Companion >= 1.4.0 filter required, see [it's doc](../filters/gemini_manifold_companion.md))
-   [x] Image input
-   [x] YouTube video input (automatically detects youtube.com and youtu.be URLs in messages)
-   [x] Video input support (other than YouTube URLs)
-   [x] Audio input support
-   [x] Google Files API
-   [x] Grounding with Google Search (Gemini Manifold Companion >= 1.2.0 required)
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

Image models do not accept a maximum output length, so the chat's `max_tokens` is not sent to them.

### Masked edits (Nano Banana 3)

A hard mask-based edit changes only the white part of a black-and-white mask and keeps every black pixel as it was. It is enabled for models with `masked_editing: true`.

1.  Make a mask the same size and shape as the image you want to edit: paint the area to change white and leave the rest black (or transparent).
2.  Attach the image and the mask to your message, and name the mask file with the word `mask`, e.g. `mask.png` or `photo_mask.png`.
3.  Describe the change in the message, e.g. "Replace the mug in the masked area with a ceramic teapot."

To edit the image the model just generated, download it, draw a mask over it and attach only the mask: it is applied to the latest generated image in the chat.

The plugin turns the mask into what the API expects: a binary PNG of exactly the image's size (soft brush edges are rounded to black or white, and a mask exported at another resolution is scaled). It also applies the image's EXIF rotation, and scales the image and mask to fit the API's input limits (at least 512 px on the short side and about 2048x2048 pixels in total). A toast confirms the masked edit and any resizing.

If a file named like a mask cannot be used (no white area, a different shape than the image, an image wider than 8:1, several masks), the request stops with an error instead of making an unmasked edit. Rename the file if it is not meant as a mask.

Without a `mask` file name, for example in temporary chats where files have no names, an attachment is used as a mask only if it is black and white and exactly the same size in pixels as another attached image.

Only the latest message is sent as a masked edit. Masks attached to earlier messages are left out of the conversation history.

### Limitations

-   On the Gemini Developer API the plugin cannot choose the output format (the API rejects `output_mime_type`), so opaque images come back as JPEG. Per Google's docs, transparent images default to PNG, so `IMAGE_BACKGROUND: TRANSPARENT` should still produce RGBA PNGs; the plugin stores whatever format the API returns.
-   The model config is fetched from `MODEL_CONFIG_PATH` (the companion filter's setting). Models only get the options above if that YAML has their `image_generation` entries.

## Troubleshooting

If you encounter issues, check the Open WebUI logs for error messages. The logs contain detailed information that should help pinpoint the problem. If you need further assistance, please open a new issue in this repository.

## Contributing

See `CONTRIBUTING.md`. For this plugin, I've also included several ideas in `TODO` comments within the code. These comments can serve as a starting point for contributions, but feel free to propose completely new features as well!

## License

MIT License. See the `LICENSE` file for details.