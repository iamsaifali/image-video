export type VideoJobStatus =
  | "submitted"
  | "in_queue"
  | "in_progress"
  | "completed"
  | "failed"
  | "cancelled";

export type GenerationMode = "cinematic_walkthrough";
export type VideoModel = "kling_o1" | "veo_3_1";

export type VideoJobLog = Record<string, unknown>;

export interface VideoJobResponse {
  request_id: string;
  status: VideoJobStatus;
  generation_mode: GenerationMode;
  video_model: VideoModel;
  model_id: string;
  duration: number;
  cfg_scale: number | null;
  queue_position: number | null;
  image_preprocessing_model: string | null;
  source_image_url: string | null;
  preprocessed_image_url: string | null;
  end_frame_image_url: string | null;
  remote_video_url: string | null;
  local_video_path: string | null;
  local_video_url: string | null;
  playback_url?: string | null;
  logs: VideoJobLog[];
  metrics: Record<string, number | string | boolean | null>;
  error: string | null;
  created_at: string;
  updated_at: string;
}

export function getBrowserApiBaseUrl() {
  return (
    process.env.NEXT_PUBLIC_BACKEND_API_BASE_URL?.replace(/\/$/, "") ||
    "http://127.0.0.1:8000"
  );
}

export function formatGenerationMode(mode: GenerationMode) {
  void mode;
  return "room walkthrough showcase";
}

export function formatVideoModel(model: VideoModel) {
  if (model === "veo_3_1") {
    return "Veo 3.1";
  }
  return "Kling O1";
}

export function isTerminalStatus(status: VideoJobStatus) {
  return status === "completed" || status === "failed" || status === "cancelled";
}

export function formatJobStatus(status: VideoJobStatus) {
  return status.replaceAll("_", " ");
}

export function formatFileSize(bytes: number) {
  if (bytes < 1024) {
    return `${bytes} B`;
  }

  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }

  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function computeGenerationProgress(
  job: VideoJobResponse | null,
  uploadProgress: number,
  isUploading: boolean,
) {
  if (isUploading && !job) {
    return Math.max(12, Math.min(uploadProgress * 0.26, 26));
  }

  if (!job) {
    return 0;
  }

  switch (job.status) {
    case "submitted":
      return 32;
    case "in_queue":
      return job.queue_position !== null ? Math.max(38, 56 - Math.min(job.queue_position, 10) * 1.5) : 46;
    case "in_progress":
      return 78;
    case "completed":
      return 100;
    case "failed":
    case "cancelled":
      return 78;
    default:
      return 0;
  }
}

export function getPlayableVideoUrl(job: VideoJobResponse | null) {
  if (!job) {
    return null;
  }

  if (job.playback_url) {
    return job.playback_url;
  }

  if (job.local_video_url) {
    return job.local_video_url;
  }

  if (job.status === "completed") {
    return `${getBrowserApiBaseUrl()}/api/v1/videos/${job.request_id}/file`;
  }

  return job.remote_video_url ?? null;
}

export function extractLogMessage(log: VideoJobLog) {
  const directCandidates = [
    log.message,
    log.msg,
    log.event_message,
    log.status,
    log.event,
  ];

  for (const candidate of directCandidates) {
    if (typeof candidate === "string" && candidate.trim()) {
      return candidate;
    }
  }

  return JSON.stringify(log);
}
