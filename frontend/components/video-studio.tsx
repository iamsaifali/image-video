"use client";

import Image from "next/image";
import { type ReactNode, startTransition, useDeferredValue, useEffect, useEffectEvent, useRef, useState } from "react";

import {
  type GenerationMode,
  type VideoModel,
  type VideoJobResponse,
  type VideoJobStatus,
  computeGenerationProgress,
  extractLogMessage,
  formatFileSize,
  formatJobStatus,
  formatVideoModel,
  getBrowserApiBaseUrl,
  getPlayableVideoUrl,
  isTerminalStatus,
} from "@/lib/video";

const ACCEPTED_IMAGE_TYPES = "image/png,image/jpeg,image/webp,image/gif";
const DEFAULT_CFG_SCALE = 0.8;
const MODEL_DURATION_OPTIONS: Record<VideoModel, Array<4 | 5 | 6 | 8 | 10>> = {
  kling_o1: [5, 10],
  veo_3_1: [4, 6, 8],
};
const MODEL_DEFAULT_DURATION: Record<VideoModel, 4 | 5 | 6 | 8 | 10> = {
  kling_o1: 5,
  veo_3_1: 8,
};

export function VideoStudio() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [job, setJob] = useState<VideoJobResponse | null>(null);
  const [videoModel, setVideoModel] = useState<VideoModel>("kling_o1");
  const generationMode: GenerationMode = "cinematic_walkthrough";
  const [duration, setDuration] = useState<4 | 5 | 6 | 8 | 10>(MODEL_DEFAULT_DURATION.kling_o1);
  const [cfgScale, setCfgScale] = useState(DEFAULT_CFG_SCALE);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [isUploading, setIsUploading] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const deferredJob = useDeferredValue(job);
  const supportsCfgScale = videoModel === "kling_o1";
  const durationOptions = MODEL_DURATION_OPTIONS[videoModel];

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return;
    }

    const nextPreviewUrl = URL.createObjectURL(selectedFile);
    setPreviewUrl(nextPreviewUrl);

    return () => {
      URL.revokeObjectURL(nextPreviewUrl);
    };
  }, [selectedFile]);

  const pollJob = useEffectEvent(async (requestId: string) => {
    try {
      const nextJob = await fetchJobStatus(requestId);
      startTransition(() => {
        setJob(nextJob);
      });
      if (nextJob.error) {
        setErrorMessage(nextJob.error);
      }
    } catch (error) {
      setErrorMessage(toErrorMessage(error, "Unable to refresh generation status."));
    }
  });

  useEffect(() => {
    if (!job?.request_id || isTerminalStatus(job.status)) {
      return;
    }

    void pollJob(job.request_id);

    const intervalId = window.setInterval(() => {
      void pollJob(job.request_id);
    }, 2500);

    return () => {
      window.clearInterval(intervalId);
    };
  }, [job?.request_id, job?.status]);

  const handleFileSelection = (file: File | null) => {
    setSelectedFile(file);
    setErrorMessage(null);
    setUploadProgress(0);
    setJob(null);
  };

  const handleSubmit = async () => {
    if (!selectedFile) {
      setErrorMessage("Choose one image before starting the generation.");
      return;
    }

    const formData = new FormData();
    formData.append("image", selectedFile, selectedFile.name);
    formData.append("video_model", videoModel);
    formData.append("generation_mode", generationMode);
    formData.append("duration", String(duration));
    if (supportsCfgScale) {
      formData.append("cfg_scale", cfgScale.toFixed(1));
    }
    formData.append("wait_for_result", "false");
    formData.append("download_result", "true");

    setErrorMessage(null);
    setIsUploading(true);
    setUploadProgress(0);
    setJob(null);

    try {
      const nextJob = await submitGeneration(formData, (progress) => {
        setUploadProgress(progress);
      });
      startTransition(() => {
        setJob(nextJob);
      });
      setUploadProgress(100);
    } catch (error) {
      setErrorMessage(toErrorMessage(error, "Generation request failed."));
    } finally {
      setIsUploading(false);
    }
  };

  const handleCancel = async () => {
    if (!job?.request_id || isTerminalStatus(job.status)) {
      return;
    }

    setIsCancelling(true);
    setErrorMessage(null);

    try {
      const nextJob = await cancelGeneration(job.request_id);
      startTransition(() => {
        setJob(nextJob);
      });
    } catch (error) {
      setErrorMessage(toErrorMessage(error, "Unable to cancel the current request."));
    } finally {
      setIsCancelling(false);
    }
  };

  const resetWorkspace = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setJob(null);
    setUploadProgress(0);
    setErrorMessage(null);
    setIsUploading(false);
    setIsCancelling(false);
  };

  const playableVideoUrl = getPlayableVideoUrl(deferredJob);
  const generationProgress = computeGenerationProgress(job, uploadProgress, isUploading);
  const requestActive = job ? !isTerminalStatus(job.status) : false;
  const sourceImageUrl = deferredJob?.source_image_url ?? previewUrl;
  const geminiImageUrl = deferredJob?.preprocessed_image_url ?? null;
  const geminiEndFrameUrl = deferredJob?.end_frame_image_url ?? null;

  return (
    <main className="px-4 py-6 sm:px-6 lg:px-10">
      <div className="mx-auto flex min-h-[calc(100vh-3rem)] w-full max-w-7xl flex-col gap-6">
        <section className="animate-fade-up overflow-hidden rounded-[32px] border border-[var(--panel-border)] bg-[linear-gradient(135deg,rgba(17,24,39,0.92),rgba(16,24,40,0.78))] p-6 shadow-[var(--shadow)] backdrop-blur-xl sm:p-8">
          <div className="flex flex-col gap-8 xl:flex-row xl:items-end xl:justify-between">
            <div className="max-w-3xl">
              <span className="inline-flex items-center rounded-full border border-white/15 bg-white/8 px-3 py-1 font-mono text-[11px] uppercase tracking-[0.24em] text-[var(--accent-soft)]">
                Professional room motion pipeline
              </span>
              <h1 className="mt-5 text-4xl font-semibold tracking-[-0.045em] text-white sm:text-5xl">
                Review the original image, Gemini start and end frames, and the final video in one workspace.
              </h1>
              <p className="mt-4 max-w-2xl text-base leading-7 text-slate-300 sm:text-lg">
                Upload a room image, let Gemini build a controlled start and end storyboard when available,
                then generate with Kling O1 or Veo 3.1 and review every stage side by side.
              </p>
            </div>

            <div className="grid gap-3 sm:grid-cols-3">
              <HeroMetric label="Input" value="Original room frame" />
              <HeroMetric
                label="Storyboard"
                value={deferredJob?.image_preprocessing_model ?? "Gemini start/end frames"}
              />
              <HeroMetric label="Output" value={job ? formatVideoModel(job.video_model) : formatVideoModel(videoModel)} />
            </div>
          </div>
        </section>

        <section className="grid gap-6 xl:grid-cols-[380px_minmax(0,1fr)]">
          <div className="animate-fade-up space-y-6" style={{ animationDelay: "80ms" }}>
            <article className="rounded-[30px] border border-[var(--panel-border)] bg-[var(--panel)] p-5 shadow-[var(--shadow)] backdrop-blur-xl sm:p-6">
              <div className="flex items-start justify-between gap-4">
                <div>
                  <p className="font-mono text-[11px] uppercase tracking-[0.24em] text-[var(--muted)]">
                    Input
                  </p>
                  <h2 className="mt-2 text-2xl font-semibold tracking-[-0.03em] text-[var(--foreground)]">
                    Upload source image
                  </h2>
                </div>
                <button
                  className="rounded-full border border-[var(--panel-border)] bg-[var(--surface-soft)] px-4 py-2 text-sm font-medium text-[var(--foreground)] hover:-translate-y-0.5 hover:border-[var(--accent)] hover:bg-[var(--surface-hover)]"
                  onClick={resetWorkspace}
                  type="button"
                >
                  Reset
                </button>
              </div>

              <div
                className={`mt-5 rounded-[24px] border border-dashed p-4 ${
                  isDragging
                    ? "border-[var(--accent)] bg-[var(--accent-soft)]/18"
                    : "border-[var(--panel-border)] bg-[var(--panel-strong)]"
                }`}
                onDragEnter={(event) => {
                  event.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={(event) => {
                  event.preventDefault();
                  if (event.currentTarget.contains(event.relatedTarget as Node | null)) {
                    return;
                  }
                  setIsDragging(false);
                }}
                onDragOver={(event) => {
                  event.preventDefault();
                  setIsDragging(true);
                }}
                onDrop={(event) => {
                  event.preventDefault();
                  setIsDragging(false);
                  handleFileSelection(event.dataTransfer.files?.[0] ?? null);
                }}
              >
                <input
                  accept={ACCEPTED_IMAGE_TYPES}
                  className="hidden"
                  onChange={(event) => {
                    handleFileSelection(event.target.files?.[0] ?? null);
                  }}
                  onClick={(event) => {
                    event.currentTarget.value = "";
                  }}
                  ref={fileInputRef}
                  type="file"
                />

                {previewUrl ? (
                  <div className="space-y-4">
                    <div className="overflow-hidden rounded-[22px] border border-white/10 bg-slate-950">
                      <Image
                        alt={selectedFile?.name ?? "Selected room preview"}
                        className="aspect-[4/3] h-full w-full object-cover"
                        height={1200}
                        src={previewUrl}
                        unoptimized
                        width={1600}
                      />
                    </div>
                    <div className="rounded-[22px] border border-[var(--panel-border)] bg-[var(--panel-strong)] p-4">
                      <p className="font-mono text-[11px] uppercase tracking-[0.24em] text-[var(--muted)]">
                        Selected asset
                      </p>
                      <h3 className="mt-2 text-lg font-semibold text-[var(--foreground)]">
                        {selectedFile?.name}
                      </h3>
                      <p className="mt-2 text-sm text-[var(--muted)]">
                        {selectedFile ? formatFileSize(selectedFile.size) : "No file selected"}
                      </p>
                      <div className="mt-5 flex flex-wrap gap-3">
                        <button
                          className="rounded-full bg-[var(--button-primary)] px-5 py-3 text-sm font-semibold text-[var(--button-primary-text)] hover:-translate-y-0.5 hover:bg-[var(--button-primary-hover)]"
                          onClick={() => fileInputRef.current?.click()}
                          type="button"
                        >
                          Replace image
                        </button>
                        <button
                          className="rounded-full border border-[var(--panel-border)] bg-[var(--surface-soft)] px-5 py-3 text-sm font-semibold text-[var(--foreground)] hover:-translate-y-0.5 hover:border-[var(--accent)] hover:bg-[var(--surface-hover)]"
                          disabled={isUploading}
                          onClick={handleSubmit}
                          type="button"
                        >
                          {isUploading ? "Uploading..." : "Generate video"}
                        </button>
                      </div>
                    </div>
                  </div>
                ) : (
                  <button
                    className="flex min-h-[320px] w-full flex-col items-center justify-center rounded-[22px] border border-white/8 bg-[linear-gradient(180deg,rgba(255,255,255,0.05),rgba(255,255,255,0.02))] px-6 text-center hover:-translate-y-0.5 hover:border-[var(--accent)]"
                    onClick={() => fileInputRef.current?.click()}
                    type="button"
                  >
                    <span className="rounded-full border border-[var(--panel-border)] bg-[var(--accent-soft)]/14 px-4 py-1.5 font-mono text-[11px] uppercase tracking-[0.24em] text-[var(--accent)]">
                      Drag and drop
                    </span>
                    <h3 className="mt-5 text-2xl font-semibold tracking-[-0.03em] text-[var(--foreground)]">
                      Drop your room image here
                    </h3>
                    <p className="mt-3 max-w-md text-sm leading-6 text-[var(--muted)]">
                      Use one clean room still. The studio will keep your original frame visible throughout the
                      full generation flow.
                    </p>
                    <span className="mt-5 rounded-full bg-[var(--button-primary)] px-5 py-3 text-sm font-semibold text-[var(--button-primary-text)]">
                      Choose image
                    </span>
                  </button>
                )}
              </div>
            </article>

            <article className="rounded-[30px] border border-[var(--panel-border)] bg-[var(--panel)] p-5 shadow-[var(--shadow)] backdrop-blur-xl sm:p-6">
              <div className="max-w-xl">
                <p className="font-mono text-[11px] uppercase tracking-[0.24em] text-[var(--muted)]">
                  Generation settings
                </p>
                <h2 className="mt-2 text-2xl font-semibold tracking-[-0.03em] text-[var(--foreground)]">
                  Model and motion controls
                </h2>
                <p className="mt-2 text-sm leading-6 text-[var(--muted)]">
                  Select the video model first, then tune the room-showcase behavior while keeping the layout grounded in the original image.
                </p>
              </div>

              <div className="mt-6 grid gap-4">
                <ModeCard
                  active={videoModel === "kling_o1"}
                  eyebrow="Provider"
                  title="Kling O1"
                  description="Best when you need 5s or 10s clips and strong first-to-last frame interpolation."
                  onClick={() => {
                    setVideoModel("kling_o1");
                    setDuration(MODEL_DEFAULT_DURATION.kling_o1);
                    setCfgScale(DEFAULT_CFG_SCALE);
                  }}
                />
                <ModeCard
                  active={videoModel === "veo_3_1"}
                  eyebrow="Provider"
                  title="Veo 3.1"
                  description="Uses Veo 3.1 first/last-frame generation with 4s, 6s, or 8s durations and motion-first prompting."
                  onClick={() => {
                    setVideoModel("veo_3_1");
                    setDuration(MODEL_DEFAULT_DURATION.veo_3_1);
                  }}
                />
              </div>

              <div className="mt-6 rounded-[22px] border border-[var(--panel-border)] bg-[var(--panel-strong)] p-4">
                <p className="font-mono text-[11px] uppercase tracking-[0.24em] text-[var(--muted)]">
                  Storyboard behavior
                </p>
                <h3 className="mt-2 text-lg font-semibold text-[var(--foreground)]">
                  Room walkthrough showcase
                </h3>
                <p className="mt-2 text-sm leading-6 text-[var(--muted)]">
                  Gemini generates a reverse-angle opening frame and a destination frame that lands near the uploaded view, then the selected video model follows that camera path.
                </p>
              </div>

              <div className="mt-5 grid gap-4 sm:grid-cols-2">
                <div className="rounded-[22px] border border-[var(--panel-border)] bg-[var(--panel-strong)] p-4">
                  <p className="text-sm font-medium text-[var(--foreground)]">Duration</p>
                  <div className="mt-4 inline-flex rounded-full border border-[var(--panel-border)] bg-[var(--surface-soft)] p-1">
                    {durationOptions.map((value) => (
                      <button
                        key={value}
                        className={`rounded-full px-4 py-2 text-sm font-semibold ${
                          duration === value
                            ? "bg-[var(--button-primary)] text-[var(--button-primary-text)]"
                            : "text-[var(--muted)] hover:text-[var(--foreground)]"
                        }`}
                        onClick={() => setDuration(value)}
                        type="button"
                      >
                        {value}s
                      </button>
                    ))}
                  </div>
                  <p className="mt-3 text-xs leading-5 text-[var(--muted)]">
                    {videoModel === "veo_3_1"
                      ? "Veo 3.1 supports 4s, 6s, and 8s on this endpoint."
                      : "Shorter Kling clips reduce drift and keep the room geometry more reliable."}
                  </p>
                </div>

                <div className="rounded-[22px] border border-[var(--panel-border)] bg-[var(--panel-strong)] p-4">
                  {supportsCfgScale ? (
                    <>
                      <div className="flex items-center justify-between gap-3">
                        <p className="text-sm font-medium text-[var(--foreground)]">Guidance scale</p>
                        <span className="font-mono text-sm text-[var(--muted)]">{cfgScale.toFixed(1)}</span>
                      </div>
                      <input
                        className="mt-4 w-full accent-[var(--accent)]"
                        max="1.0"
                        min="0.1"
                        onChange={(event) => {
                          setCfgScale(Number(event.currentTarget.value));
                        }}
                        step="0.1"
                        type="range"
                        value={cfgScale}
                      />
                      <p className="mt-3 text-xs leading-5 text-[var(--muted)]">
                        Higher guidance strengthens the walkthrough camera language on Kling.
                      </p>
                    </>
                  ) : (
                    <>
                      <p className="text-sm font-medium text-[var(--foreground)]">Model behavior</p>
                      <p className="mt-4 text-sm leading-6 text-[var(--muted)]">
                        Veo 3.1 does not expose a `cfg_scale` control on this fal endpoint. The result is guided
                        through the anchored first and last frames plus a motion-focused prompt.
                      </p>
                    </>
                  )}
                </div>
              </div>
            </article>

            <article className="rounded-[30px] border border-[var(--panel-border)] bg-[var(--panel)] p-5 shadow-[var(--shadow)] backdrop-blur-xl sm:p-6">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <p className="font-mono text-[11px] uppercase tracking-[0.24em] text-[var(--muted)]">
                    Request
                  </p>
                  <h2 className="mt-2 text-2xl font-semibold tracking-[-0.03em] text-[var(--foreground)]">
                    Generation status
                  </h2>
                </div>
                <StatusBadge status={job?.status ?? "submitted"} inactive={!job} />
              </div>

              <div className="mt-5 rounded-[24px] border border-[var(--panel-border)] bg-[var(--panel-strong)] p-4">
                <div className="flex items-center justify-between gap-4">
                  <p className="text-sm font-medium text-[var(--foreground)]">
                    {job ? formatJobStatus(job.status) : "Awaiting image"}
                  </p>
                  <span className="font-mono text-sm text-[var(--muted)]">{Math.round(generationProgress)}%</span>
                </div>
                <div className="mt-4 h-2.5 overflow-hidden rounded-full bg-black/8">
                  <div
                    className={`h-full rounded-full bg-[linear-gradient(90deg,var(--accent-2),var(--accent))] ${
                      requestActive || isUploading ? "animate-pulse-track" : ""
                    }`}
                    style={{ width: `${generationProgress}%` }}
                  />
                </div>
                <div className="mt-4 grid gap-3 text-xs text-[var(--muted)] sm:grid-cols-4">
                  <StageLabel active={isUploading || uploadProgress > 0} label="Upload" />
                  <StageLabel active={Boolean(job)} label="Storyboard" />
                  <StageLabel
                    active={job?.status === "in_queue" || job?.status === "in_progress" || job?.status === "completed"}
                    label={job ? formatVideoModel(job.video_model) : formatVideoModel(videoModel)}
                  />
                  <StageLabel active={job?.status === "completed"} label="Preview" />
                </div>
              </div>

              <div className="mt-5 grid gap-4 sm:grid-cols-2">
                <InfoCard label="Request ID" mono value={job?.request_id ?? "Not submitted yet"} />
                <InfoCard
                  label="Queue"
                  value={
                    job?.queue_position !== null && job?.queue_position !== undefined
                      ? `#${job.queue_position + 1}`
                      : job
                        ? "Active"
                        : "Idle"
                  }
                />
                <InfoCard
                  label="Video model"
                  value={job ? formatVideoModel(job.video_model) : formatVideoModel(videoModel)}
                />
                <InfoCard label="Duration" value={job ? `${job.duration}s` : `${duration}s`} />
              </div>

              <div className="mt-5 flex flex-wrap gap-3">
                <button
                  className="rounded-full bg-[var(--button-primary)] px-5 py-3 text-sm font-semibold text-[var(--button-primary-text)] hover:-translate-y-0.5 hover:bg-[var(--button-primary-hover)] disabled:cursor-not-allowed disabled:opacity-60"
                  disabled={!selectedFile || isUploading}
                  onClick={handleSubmit}
                  type="button"
                >
                  {isUploading ? "Uploading image..." : "Generate video"}
                </button>
                <button
                  className="rounded-full border border-[var(--panel-border)] bg-[var(--surface-soft)] px-5 py-3 text-sm font-semibold text-[var(--foreground)] hover:-translate-y-0.5 hover:border-[var(--accent)] hover:bg-[var(--surface-hover)] disabled:cursor-not-allowed disabled:opacity-50"
                  disabled={!requestActive || isCancelling}
                  onClick={handleCancel}
                  type="button"
                >
                  {isCancelling ? "Cancelling..." : "Cancel request"}
                </button>
              </div>

              {errorMessage ? (
                <div className="mt-5 rounded-[20px] border border-rose-400/35 bg-rose-500/8 px-4 py-3 text-sm text-rose-200">
                  {errorMessage}
                </div>
              ) : null}
            </article>
          </div>

          <div className="animate-fade-up space-y-6" style={{ animationDelay: "140ms" }}>
            <article className="rounded-[30px] border border-[var(--panel-border)] bg-[var(--panel)] p-5 shadow-[var(--shadow)] backdrop-blur-xl sm:p-6">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <p className="font-mono text-[11px] uppercase tracking-[0.24em] text-[var(--muted)]">
                    Visual review
                  </p>
                  <h2 className="mt-2 text-2xl font-semibold tracking-[-0.03em] text-[var(--foreground)]">
                    Compare the full generation pipeline
                  </h2>
                  <p className="mt-2 max-w-2xl text-sm leading-6 text-[var(--muted)]">
                    Keep the original upload visible, inspect the Gemini start and end frames, and review
                    the final generated video without leaving the page.
                  </p>
                </div>
                {playableVideoUrl ? (
                  <a
                    className="rounded-full border border-[var(--panel-border)] bg-[var(--surface-soft)] px-4 py-2 text-sm font-semibold text-[var(--foreground)] hover:-translate-y-0.5 hover:border-[var(--accent)] hover:bg-[var(--surface-hover)]"
                    href={playableVideoUrl}
                    rel="noreferrer"
                    target="_blank"
                  >
                    Open video file
                  </a>
                ) : null}
              </div>

              <div className="mt-6 grid gap-4 xl:grid-cols-4">
                <MediaPanel
                  badge="Step 1"
                  title="Original input"
                  subtitle={selectedFile ? `${selectedFile.name} · ${formatFileSize(selectedFile.size)}` : "Uploaded room still"}
                >
                  <ImageFrame
                    alt={selectedFile?.name ?? "Original input image"}
                    emptyLabel="Original image"
                    emptyMessage="Upload a room image to keep the original frame visible here."
                    src={sourceImageUrl}
                  />
                </MediaPanel>

                <MediaPanel
                  badge="Step 2"
                  title="Gemini start frame"
                  subtitle={deferredJob?.image_preprocessing_model ?? "Will appear when Gemini preprocessing is active"}
                >
                  <ImageFrame
                    alt="Gemini generated start frame"
                    emptyLabel="Gemini start"
                    emptyMessage="The backend will place the Gemini-generated start frame here once preprocessing completes."
                    src={geminiImageUrl}
                  />
                </MediaPanel>

                <MediaPanel
                  badge="Step 3"
                  title="End frame anchor"
                  subtitle={
                    deferredJob?.video_model === "veo_3_1"
                      ? "Last-frame anchor for the Veo 3.1 transition"
                      : "Target frame used for the video transition"
                  }
                >
                  <ImageFrame
                    alt="Generated motion end frame"
                    emptyLabel="Motion end"
                    emptyMessage="The backend will place the generated end frame here once preprocessing completes."
                    src={geminiEndFrameUrl}
                  />
                </MediaPanel>

                <MediaPanel
                  badge="Step 4"
                  title="Generated video"
                  subtitle={playableVideoUrl ? "Ready for playback" : "Video preview"}
                >
                  {playableVideoUrl ? (
                    <div className="space-y-4">
                      <video
                        className="aspect-[4/3] w-full rounded-[18px] border border-white/10 bg-black object-cover"
                        controls
                        playsInline
                        preload="metadata"
                        src={playableVideoUrl}
                      />
                      <p className="text-sm leading-6 text-slate-300">
                        Review the final output directly in the workspace. The backend download is used when
                        available for more reliable playback.
                      </p>
                    </div>
                  ) : (
                    <EmptyState
                      label="Video output"
                      message="Submit a request to start the job. The final video preview will appear here as soon as the backend has it ready."
                    />
                  )}
                </MediaPanel>
              </div>
            </article>

            <article className="rounded-[30px] border border-[var(--panel-border)] bg-[var(--panel)] p-5 shadow-[var(--shadow)] backdrop-blur-xl sm:p-6">
              <div className="grid gap-4 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,0.95fr)]">
                <div className="rounded-[24px] border border-[var(--panel-border)] bg-[var(--panel-strong)] p-4">
                  <div className="flex items-center justify-between gap-3">
                    <h3 className="text-sm font-semibold uppercase tracking-[0.18em] text-[var(--muted)]">
                      Activity
                    </h3>
                    <span className="font-mono text-xs text-[var(--muted)]">
                      {deferredJob?.logs.length ?? 0} entries
                    </span>
                  </div>
                  <div className="mt-4 space-y-3">
                    {deferredJob?.logs.length ? (
                      deferredJob.logs.slice(-5).map((log, index) => (
                        <div
                          key={`${extractLogMessage(log)}-${index}`}
                          className="rounded-2xl border border-[var(--panel-border)] bg-[var(--surface-soft)] px-4 py-3 text-sm text-[var(--foreground)]"
                        >
                          {extractLogMessage(log)}
                        </div>
                      ))
                    ) : (
                      <div className="rounded-2xl border border-dashed border-[var(--panel-border)] px-4 py-6 text-sm text-[var(--muted)]">
                        Queue and processing updates will appear here once the request starts moving.
                      </div>
                    )}
                  </div>
                </div>

                <div className="rounded-[24px] border border-[var(--panel-border)] bg-[var(--panel-strong)] p-4">
                  <h3 className="text-sm font-semibold uppercase tracking-[0.18em] text-[var(--muted)]">
                    Delivery details
                  </h3>
                  <div className="mt-4 grid gap-3">
                    <MetricRow label="Status" value={job ? formatJobStatus(job.status) : "Idle"} />
                    <MetricRow
                      label="Gemini start"
                      value={deferredJob?.preprocessed_image_url ? "Ready" : "Pending"}
                    />
                    <MetricRow
                      label="Motion end"
                      value={deferredJob?.end_frame_image_url ? "Ready" : "Pending"}
                    />
                    <MetricRow
                      label="Video model"
                      value={job ? formatVideoModel(job.video_model) : formatVideoModel(videoModel)}
                    />
                    <MetricRow
                      label="Remote output"
                      value={deferredJob?.remote_video_url ? "Available" : "Pending"}
                    />
                    <MetricRow
                      label="Local preview"
                      value={deferredJob?.playback_url || deferredJob?.local_video_url ? "Ready" : "Pending"}
                    />
                    <MetricRow
                      label="Inference time"
                      value={
                        typeof deferredJob?.metrics?.inference_time === "number"
                          ? `${deferredJob.metrics.inference_time.toFixed(2)}s`
                          : "Unavailable"
                      }
                    />
                    <MetricRow
                      label="Updated"
                      value={job ? formatTimestamp(job.updated_at) : "Waiting"}
                    />
                  </div>
                </div>
              </div>
            </article>
          </div>
        </section>
      </div>
    </main>
  );
}

function HeroMetric({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-[22px] border border-white/10 bg-[var(--surface-soft)] px-4 py-4">
      <p className="font-mono text-[11px] uppercase tracking-[0.24em] text-slate-300">{label}</p>
      <p className="mt-2 text-sm font-semibold text-white">{value}</p>
    </div>
  );
}

function ModeCard({
  active,
  eyebrow,
  title,
  description,
  onClick,
}: {
  active: boolean;
  eyebrow: string;
  title: string;
  description: string;
  onClick: () => void;
}) {
  return (
    <button
      className={`rounded-[24px] border p-4 text-left ${
        active
          ? "border-[var(--accent)] bg-[linear-gradient(180deg,rgba(40,118,255,0.14),rgba(75,154,255,0.08))]"
          : "border-[var(--panel-border)] bg-[var(--panel-strong)] hover:border-[var(--accent)]/60"
      }`}
      onClick={onClick}
      type="button"
    >
      <p className="font-mono text-[11px] uppercase tracking-[0.24em] text-[var(--muted)]">{eyebrow}</p>
      <h3 className="mt-2 text-lg font-semibold text-[var(--foreground)]">{title}</h3>
      <p className="mt-2 text-sm leading-6 text-[var(--muted)]">{description}</p>
    </button>
  );
}

function MediaPanel({
  badge,
  title,
  subtitle,
  children,
}: {
  badge: string;
  title: string;
  subtitle: string;
  children: ReactNode;
}) {
  return (
    <div className="rounded-[24px] border border-white/8 bg-[linear-gradient(180deg,rgba(15,23,42,0.95),rgba(16,24,40,0.85))] p-4 text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.04)]">
      <div className="mb-4 flex items-start justify-between gap-3">
        <div>
          <span className="rounded-full border border-white/10 bg-[var(--surface-soft)] px-3 py-1 font-mono text-[11px] uppercase tracking-[0.24em] text-slate-300">
            {badge}
          </span>
          <h3 className="mt-3 text-xl font-semibold tracking-[-0.03em] text-white">{title}</h3>
          <p className="mt-2 text-sm leading-6 text-slate-300">{subtitle}</p>
        </div>
      </div>
      {children}
    </div>
  );
}

function ImageFrame({
  src,
  alt,
  emptyLabel,
  emptyMessage,
}: {
  src: string | null;
  alt: string;
  emptyLabel: string;
  emptyMessage: string;
}) {
  if (!src) {
    return <EmptyState label={emptyLabel} message={emptyMessage} />;
  }

  return (
    <div className="space-y-4">
      <div className="overflow-hidden rounded-[18px] border border-white/10 bg-slate-950">
        <Image alt={alt} className="aspect-[4/3] h-full w-full object-cover" height={1200} src={src} unoptimized width={1600} />
      </div>
      <p className="text-sm leading-6 text-slate-300">
        Review this image against the final video to confirm structure, furniture placement, and overall room
        identity stay aligned.
      </p>
    </div>
  );
}

function EmptyState({ label, message }: { label: string; message: string }) {
  return (
    <div className="flex min-h-[360px] flex-col items-center justify-center rounded-[18px] border border-dashed border-white/10 bg-[var(--surface-soft)] px-6 text-center">
      <span className="rounded-full border border-white/10 px-3 py-1 font-mono text-[11px] uppercase tracking-[0.24em] text-slate-300">
        {label}
      </span>
      <p className="mt-4 max-w-sm text-sm leading-6 text-slate-300">{message}</p>
    </div>
  );
}

function MetricRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between gap-3 rounded-2xl border border-[var(--panel-border)] bg-[var(--surface-soft)] px-4 py-3 text-sm">
      <span className="text-[var(--muted)]">{label}</span>
      <span className="font-semibold text-[var(--foreground)]">{value}</span>
    </div>
  );
}

function InfoCard({
  label,
  value,
  mono = false,
}: {
  label: string;
  value: string;
  mono?: boolean;
}) {
  return (
    <div className="rounded-[20px] border border-[var(--panel-border)] bg-[var(--surface-soft)] px-4 py-4">
      <p className="font-mono text-[11px] uppercase tracking-[0.24em] text-[var(--muted)]">{label}</p>
      <p
        className={`mt-2 truncate text-sm font-semibold text-[var(--foreground)] ${
          mono ? "font-mono text-[13px]" : ""
        }`}
        title={value}
      >
        {value}
      </p>
    </div>
  );
}

function StageLabel({ label, active }: { label: string; active: boolean }) {
  return (
    <div
      className={`rounded-full border px-3 py-2 text-center font-medium ${
        active
          ? "border-[var(--accent)] bg-[var(--accent-soft)]/14 text-[var(--accent)]"
          : "border-[var(--panel-border)] bg-[var(--surface-soft)] text-[var(--muted)]"
      }`}
    >
      {label}
    </div>
  );
}

function StatusBadge({
  status,
  inactive,
}: {
  status: VideoJobStatus;
  inactive?: boolean;
}) {
  const classes = inactive
    ? "border-[var(--panel-border)] bg-[var(--surface-soft)] text-[var(--muted)]"
    : {
        submitted: "border-slate-500/35 bg-slate-500/10 text-slate-200",
        in_queue: "border-amber-400/40 bg-amber-400/12 text-amber-200",
        in_progress: "border-sky-400/40 bg-sky-400/12 text-sky-200",
        completed: "border-emerald-400/40 bg-emerald-400/12 text-emerald-200",
        failed: "border-rose-400/40 bg-rose-400/12 text-rose-200",
        cancelled: "border-slate-500/35 bg-slate-500/10 text-slate-200",
      }[status];

  return (
    <span
      className={`inline-flex items-center rounded-full border px-4 py-2 font-mono text-[11px] uppercase tracking-[0.22em] ${classes}`}
    >
      {inactive ? "Idle" : formatJobStatus(status)}
    </span>
  );
}

function formatTimestamp(value: string) {
  return new Intl.DateTimeFormat(undefined, {
    hour: "numeric",
    minute: "2-digit",
    month: "short",
    day: "numeric",
  }).format(new Date(value));
}

async function submitGeneration(
  formData: FormData,
  onProgress: (progress: number) => void,
) {
  return new Promise<VideoJobResponse>((resolve, reject) => {
    const xhr = new XMLHttpRequest();

    xhr.open("POST", `${getBrowserApiBaseUrl()}/api/v1/videos/generate`);
    xhr.responseType = "json";

    xhr.upload.onprogress = (event) => {
      if (!event.lengthComputable) {
        return;
      }
      onProgress(Math.round((event.loaded / event.total) * 100));
    };

    xhr.onerror = () => {
      reject(new Error("Network error while sending the image to the frontend API."));
    };

    xhr.onload = () => {
      const payload = xhr.response ?? safeJsonParse(xhr.responseText);
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(payload as VideoJobResponse);
        return;
      }

      reject(new Error(getApiErrorMessage(payload, "Generation request failed.")));
    };

    xhr.send(formData);
  });
}

async function fetchJobStatus(requestId: string) {
  const response = await fetch(`${getBrowserApiBaseUrl()}/api/v1/videos/${requestId}?download_result=true`, {
    cache: "no-store",
  });
  const payload = await response.json().catch(() => null);

  if (!response.ok) {
    throw new Error(getApiErrorMessage(payload, "Unable to refresh the job."));
  }

  return payload as VideoJobResponse;
}

async function cancelGeneration(requestId: string) {
  const response = await fetch(`${getBrowserApiBaseUrl()}/api/v1/videos/${requestId}`, {
    cache: "no-store",
    method: "DELETE",
  });
  const payload = await response.json().catch(() => null);

  if (!response.ok) {
    throw new Error(getApiErrorMessage(payload, "Unable to cancel the job."));
  }

  return payload as VideoJobResponse;
}

function getApiErrorMessage(payload: unknown, fallback: string) {
  if (payload && typeof payload === "object") {
    const detail = "detail" in payload ? payload.detail : undefined;
    if (typeof detail === "string" && detail.trim()) {
      return detail;
    }
    if (Array.isArray(detail) && detail.length > 0) {
      return detail
        .map((item) => {
          if (!item || typeof item !== "object") {
            return null;
          }
          const location = Array.isArray(item.loc) ? item.loc.join(".") : "request";
          const message = typeof item.msg === "string" ? item.msg : "Invalid value.";
          return `${location}: ${message}`;
        })
        .filter(Boolean)
        .join(" | ");
    }
  }

  return fallback;
}

function safeJsonParse(value: string) {
  try {
    return JSON.parse(value);
  } catch {
    return null;
  }
}

function toErrorMessage(error: unknown, fallback: string) {
  if (error instanceof Error && error.message) {
    return error.message;
  }

  return fallback;
}
