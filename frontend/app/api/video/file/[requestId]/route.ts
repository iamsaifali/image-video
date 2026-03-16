import type { NextRequest } from "next/server";
import { NextResponse } from "next/server";

import {
  buildBackendUrl,
  copyMediaHeaders,
  relayBackendError,
  relayBackendJson,
} from "@/lib/backend";

export const runtime = "nodejs";

type RouteContext = {
  params: Promise<{
    requestId: string;
  }>;
};

export async function GET(request: NextRequest, context: RouteContext) {
  try {
    const { requestId } = await context.params;
    const headers = new Headers();
    const range = request.headers.get("range");

    if (range) {
      headers.set("range", range);
    }

    const upstream = await fetch(buildBackendUrl(`/api/v1/videos/${requestId}/file`), {
      cache: "no-store",
      headers,
      method: "GET",
    });

    if (!upstream.ok) {
      return relayBackendJson(upstream);
    }

    return new NextResponse(upstream.body, {
      headers: copyMediaHeaders(upstream),
      status: upstream.status,
    });
  } catch (error) {
    return relayBackendError(error);
  }
}
