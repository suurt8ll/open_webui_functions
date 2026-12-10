# `gemini_mask_painter.py` - Detailed Documentation

An Open WebUI Action that lets you paint an edit mask over an image in the browser, so you don't have to make a mask file in another program. It is the front end for the [Gemini Manifold](../pipes/gemini_manifold.md#masked-edits-nano-banana-3) pipe's masked edits (Nano Banana 3): only the area you paint can change, and the rest of the image is kept.

## Installation

1.  Install the [Gemini Manifold](../pipes/gemini_manifold.md) pipe; it makes the masked edit.
2.  In **Admin Panel** -> **Functions** -> **New Function**, paste the contents of `plugins/actions/gemini_mask_painter.py`. Make sure the function's `id` is `gemini_mask_painter`.
3.  Enable the function, then either make it global (the function's menu -> **Global**) to show the button under every reply, or add it only to the models that support masked edits (**Workspace** -> **Models** -> edit the model -> **Actions**).

## Usage

1.  Under a reply that contains a generated image, click the **Mask Painter** button. The painter opens over the chat with that reply's image. If the chat has more images, they are shown as thumbnails to choose from.
2.  Paint over the area that may change. The painted area is shown with a pink tint.
3.  Optionally type the change you want, e.g. "Replace the mug with a ceramic teapot".
4.  Click **Attach to message**. The painter closes and attaches two files to the message box: the image, unchanged, and `mask.png`, a black-and-white mask of the same size (white = may change). The text you typed is put in the message box.
5.  Send the message to a model that supports masked edits, such as Nano Banana 3. The pipe confirms the masked edit with a toast.

To paint over a picture from your computer instead, click **Open image…** (PNG, JPEG or WebP). This also works in a chat that has no generated image yet; the button still has to be clicked under a reply.

### Controls

| Control | Shortcut | What it does |
| --- | --- | --- |
| Brush | `B` | Paints the area that may change. |
| Eraser | `E` | Removes paint. |
| Size | `[` / `]` | Brush size, from 4 to 240 screen pixels. |
| Undo | `Ctrl+Z` / `Cmd+Z` | Undoes the last stroke, invert or clear. |
| Invert | | Swaps the painted and unpainted areas: paint what must stay, then invert. |
| Clear | | Removes all paint. |
| Open image… | | Paints over an image from your computer. |
| Cancel | `Esc` | Closes the painter without attaching anything (asks first if you have painted). |

**Attach to message** stays disabled until something is painted. Switching to another image asks before discarding the paint.

## How it works

The Python side only reads the chat's messages, finds the images in them (links to Open WebUI's own file API, `/api/v1/files/<id>/content`, as the Gemini Manifold pipe writes them) and sends an `execute` event with the painter's JavaScript. Everything else happens in the browser:

-   The painter loads the images with your Open WebUI session; it never loads images from other sites.
-   The mask is drawn at the image's own resolution (with its EXIF rotation applied), whatever the size on screen.
-   The files are attached through the message box's normal file picker, so Open WebUI uploads them exactly as if you had picked them yourself.

The pipe recognizes the mask by its file name. In temporary chats, where files have no names, it recognizes the mask because it is black and white and exactly the image's size.

## Limitations

-   Only images in assistant replies are offered. Images you uploaded yourself are not part of what Open WebUI passes to actions; use **Open image…** for them.
-   There is no zoom or pan; for fine detail, use a bigger window.
-   The painter is always dark, whatever Open WebUI's theme.
-   If image compression is on in Open WebUI (user settings or the admin's image compression size), Open WebUI shrinks both files before uploading them. The mask still lines up, but the model edits the smaller image.
-   Attaching depends on the markup of Open WebUI's message box. It was tested with Open WebUI 0.12.2 and 0.14.0; if a later version changes it, the painter shows an error instead of attaching.

## Troubleshooting

-   **"Selected model(s) do not support image inputs" or "Model(s) do not support file upload":** Open WebUI rejected the files for the selected model. Turn on the model's **Vision** and **File Upload** capabilities (**Workspace** -> **Models** -> edit the model).
-   **The model makes an ordinary edit instead of a masked edit:** the model doesn't have `masked_editing: true` in the pipe's model list, or the request didn't go through the Gemini Manifold pipe.
-   **An image doesn't load in the painter:** it may have been deleted from Open WebUI; open a copy with **Open image…**.

## License

MIT, like the rest of this repository.
