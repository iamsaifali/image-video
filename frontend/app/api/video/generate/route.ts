import { buildBackendUrl, relayBackendError, relayBackendJson } from "@/lib/backend";

export const runtime = "nodejs";

export async function POST(request: Request) {
  try {
    const incomingForm = await request.formData();
    const image = incomingForm.get("image");

    if (!(image instanceof File)) {
      return Response.json({ detail: "Image upload is required." }, { status: 422 });
    }

    const backendForm = new FormData();
    backendForm.set("image", image, image.name);

    for (const fieldName of [
      "generation_mode",
      "duration",
      "cfg_scale",
      "wait_for_result",
      "wait_timeout_seconds",
      "download_result",
      "negative_prompt",
    ]) {
      const value = incomingForm.get(fieldName);
      if (typeof value === "string" && value.trim()) {
        backendForm.set(fieldName, value);
      }
    }

    if (!backendForm.has("wait_for_result")) {
      backendForm.set("wait_for_result", "false");
    }

    if (!backendForm.has("download_result")) {
      backendForm.set("download_result", "true");
    }

    const response = await fetch(buildBackendUrl("/api/v1/videos/generate"), {
      body: backendForm,
      cache: "no-store",
      method: "POST",
    });

    return relayBackendJson(response);
  } catch (error) {
    return relayBackendError(error);
  }
}
