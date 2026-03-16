import { NextResponse } from "next/server";

import type { VideoJobResponse } from "@/lib/video";

const DEFAULT_BACKEND_API_BASE_URL = "http://127.0.0.1:8000";

export function getBackendApiBaseUrl() {
  return (process.env.BACKEND_API_BASE_URL || DEFAULT_BACKEND_API_BASE_URL).replace(/\/$/, "");
}

export function buildBackendUrl(pathname: string, searchParams?: URLSearchParams) {
  const url = new URL(pathname, `${getBackendApiBaseUrl()}/`);
  if (searchParams) {
    url.search = searchParams.toString();
  }
  return url;
}

export function noStoreJson(payload: unknown, status = 200) {
  return NextResponse.json(payload, {
    headers: {
      "Cache-Control": "no-store",
    },
    status,
  });
}

export async function relayBackendJson(response: Response) {
  const payload = await readPayload(response);
  const normalizedPayload = response.ok ? decorateVideoJobResponse(payload) : payload;
  return noStoreJson(normalizedPayload, response.status);
}

export async function relayBackendError(error: unknown) {
  return noStoreJson(
    {
      detail: error instanceof Error ? error.message : "The backend API could not be reached.",
    },
    502,
  );
}

export async function readPayload(response: Response): Promise<unknown> {
  const contentType = response.headers.get("content-type") || "";

  if (contentType.includes("application/json")) {
    return response.json();
  }

  const text = await response.text();
  return {
    detail: text || response.statusText || "Unexpected backend response.",
  };
}

export function copyMediaHeaders(upstream: Response) {
  const headers = new Headers({
    "Cache-Control": "no-store",
  });

  for (const headerName of [
    "accept-ranges",
    "content-disposition",
    "content-length",
    "content-range",
    "content-type",
    "etag",
    "last-modified",
  ]) {
    const value = upstream.headers.get(headerName);
    if (value) {
      headers.set(headerName, value);
    }
  }

  return headers;
}

function decorateVideoJobResponse(payload: unknown) {
  if (!payload || typeof payload !== "object" || !("request_id" in payload)) {
    return payload;
  }

  const job = payload as VideoJobResponse;

  return {
    ...job,
    playback_url: `/api/video/file/${job.request_id}`,
  };
}
