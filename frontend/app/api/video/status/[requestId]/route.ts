import type { NextRequest } from "next/server";

import { buildBackendUrl, relayBackendError, relayBackendJson } from "@/lib/backend";

export const runtime = "nodejs";

type RouteContext = {
  params: Promise<{
    requestId: string;
  }>;
};

export async function GET(request: NextRequest, context: RouteContext) {
  try {
    const { requestId } = await context.params;
    const searchParams = new URLSearchParams(request.nextUrl.searchParams);

    if (!searchParams.has("download_result")) {
      searchParams.set("download_result", "true");
    }

    const response = await fetch(buildBackendUrl(`/api/v1/videos/${requestId}`, searchParams), {
      cache: "no-store",
      method: "GET",
    });

    return relayBackendJson(response);
  } catch (error) {
    return relayBackendError(error);
  }
}

export async function DELETE(_: NextRequest, context: RouteContext) {
  try {
    const { requestId } = await context.params;
    const response = await fetch(buildBackendUrl(`/api/v1/videos/${requestId}`), {
      cache: "no-store",
      method: "DELETE",
    });

    return relayBackendJson(response);
  } catch (error) {
    return relayBackendError(error);
  }
}
