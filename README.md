# Image-to-Video API

FastAPI service that accepts one input image, generates a Gemini storyboard when available, submits the result to `fal-ai/kling-video/o1/image-to-video`, and returns a request id you can poll until the video is ready.

The project is configured for the existing virtual environment at `/Users/inovaqo/Documents/image_video/venv`, which is Python `3.12.12`.

## Run

```bash
cd /Users/inovaqo/Documents/image_video
./venv/bin/uvicorn app.main:app --reload
```

## API

`POST /api/v1/videos/generate`

- Accepts a single image as `multipart/form-data`.
- If `GEMINI_API_KEY` is configured, the backend first generates Gemini start and end frames with `gemini-3.1-flash-image-preview`.
- The backend sends those storyboard frames to Kling O1 using first-frame and last-frame conditioning for tighter furniture and room-layout consistency.
- Uses `system_prompt.txt` or `system_prompt_exact.txt` automatically depending on `generation_mode`.
- By default submits the fal job and returns immediately.
- Set `wait_for_result=true` if you want the request to block until the video is ready or the wait timeout expires.

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/videos/generate \
  -F "image=@/Users/inovaqo/Documents/image_video/input_image_examples/1.png" \
  -F "duration=5" \
  -F "cfg_scale=0.5" \
  -F "wait_for_result=false"
```

Check status:

```bash
curl http://127.0.0.1:8000/api/v1/videos/<request_id>
```

When the job is complete the API downloads the video to `generated_videos/` and exposes it from `/generated_videos/<file>`.
