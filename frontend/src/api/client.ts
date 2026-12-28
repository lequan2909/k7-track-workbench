import type {
  AppConfig,
  BankEmotion,
  CatalogMeta,
  CharactersResponse,
  ConfigResponse,
  EngineKey,
  JobCreateRequest,
  JobState,
  LanguagesResponse,
  LibraryItem,
  LocalGpuStatus,
  MediaType,
  ProbeResponse,
  RemoteTtsStatus,
  SeriesCast,
  SeriesCastListItem,
  SeriesCharacter,
  Story,
  StoryBrief,
  StoryCharacter,
  StoryLine,
  StoryListItem,
  StoryOptionsResponse,
  StorySettings,
  StreamCandidate,
  SubtitleCandidate,
  SubtitlePreviewResponse,
  SyncPreviewResponse,
  VoiceBankItem,
  VoiceDesignJobResponse,
  VoiceDesignSpec,
  VoiceOption,
  VoiceProfile,
} from "../types/api";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const isFormData = init?.body instanceof FormData;
  const headers: HeadersInit = isFormData
    ? { ...(init?.headers ?? {}) }
    : { "Content-Type": "application/json", ...(init?.headers ?? {}) };

  const res = await fetch(path, { ...init, headers });
  const text = await res.text();
  let data: Record<string, unknown> | null = null;
  if (text) {
    try {
      data = JSON.parse(text) as Record<string, unknown>;
    } catch {
      data = null;
    }
  }
  if (!res.ok) {
    const detail =
      (data && typeof data.detail === "string" && data.detail) ||
      (data && typeof data.message === "string" && data.message) ||
      text ||
      `HTTP ${res.status}`;
    throw new ApiError(res.status, detail);
  }
  return (data ?? ({} as unknown)) as T;
}

export const api = {
  // Config
  getConfig: () => request<ConfigResponse>("/api/config"),
  getLanguages: () => request<LanguagesResponse>("/api/languages"),
  updateConfig: (
    payload: Partial<AppConfig> & { clear_secrets?: string[] }
  ) =>
    request<ConfigResponse>("/api/config", {
      method: "PUT",
      body: JSON.stringify(payload),
    }),

  // Colab Auth & Local PC GPU Worker
  getColabAuth: () => request<{ ok: boolean }>("/api/colab/auth"),
  getLocalGpuStatus: (url?: string) =>
    request<LocalGpuStatus>(
      url
        ? `/api/local-gpu/status?url=${encodeURIComponent(url)}`
        : "/api/local-gpu/status"
    ),
  getRemoteTtsStatus: (url?: string) =>
    request<RemoteTtsStatus>(
      url
        ? `/api/remote-tts/status?url=${encodeURIComponent(url)}`
        : "/api/remote-tts/status"
    ),
  generateTtsStudioAudio: async (payload: {
    text: string;
    voice_id: string;
    speed?: number;
    format?: "mp3" | "wav";
    temperature?: number;
  }): Promise<Blob> => {
    const res = await fetch("/api/tts-studio/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const text = await res.text();
      let detail = text || `HTTP ${res.status}`;
      try {
        const parsed = JSON.parse(text) as Record<string, unknown>;
        if (typeof parsed.detail === "string") detail = parsed.detail;
      } catch {
        // ignore JSON parse errors
      }
      throw new ApiError(res.status, detail);
    }
    return res.blob();
  },
  startColabLogin: () =>
    request<{ url: string }>("/api/colab/login", { method: "POST" }),
  finishColabLogin: (code: string) =>
    request<{ ok: boolean }>("/api/colab/login/code", {
      method: "POST",
      body: JSON.stringify({ code }),
    }),

  // Catalog, Meta, Streams, Probe, Subtitles
  getCatalog: (mediaType: MediaType, search = "", catalogId = "") => {
    const q = new URLSearchParams({ media_type: mediaType });
    if (search) q.set("search", search);
    if (catalogId) q.set("catalog_id", catalogId);
    return request<{ catalog_id?: string; metas: CatalogMeta[] }>(
      `/api/catalog?${q.toString()}`
    );
  },
  getMeta: (mediaType: MediaType, itemId: string) =>
    request<{ meta: CatalogMeta }>(
      `/api/meta/${encodeURIComponent(mediaType)}/${encodeURIComponent(itemId)}`
    ),
  getStreams: (mediaType: MediaType, itemId: string, imdbId = "") => {
    const q = imdbId ? `?imdb_id=${encodeURIComponent(imdbId)}` : "";
    return request<{ streams: StreamCandidate[] }>(
      `/api/streams/${encodeURIComponent(mediaType)}/${encodeURIComponent(itemId)}${q}`
    );
  },
  probeMedia: (url: string) =>
    request<ProbeResponse>("/api/probe", {
      method: "POST",
      body: JSON.stringify({ url }),
    }),
  getSubtitles: (
    mediaType: MediaType,
    itemId: string,
    params: {
      imdb_id?: string;
      video_hash?: string;
      video_size?: number;
      filename?: string;
      target_lang?: string;
    } = {}
  ) => {
    const q = new URLSearchParams();
    if (params.imdb_id) q.set("imdb_id", params.imdb_id);
    if (params.video_hash) q.set("video_hash", params.video_hash);
    if (params.video_size) q.set("video_size", String(params.video_size));
    if (params.filename) q.set("filename", params.filename);
    if (params.target_lang) q.set("target_lang", params.target_lang);
    const qs = q.toString();
    return request<{ subtitles: SubtitleCandidate[] }>(
      `/api/subtitles/${encodeURIComponent(mediaType)}/${encodeURIComponent(itemId)}${qs ? `?${qs}` : ""}`
    );
  },
  previewSubtitle: (url: string) =>
    request<SubtitlePreviewResponse>("/api/subtitles/preview", {
      method: "POST",
      body: JSON.stringify({ url }),
    }),
  syncPreviewSubtitle: (payload: {
    video_url: string;
    video_filename?: string;
    subtitle_url?: string;
    subtitle_srt_text?: string;
    subtitle_candidates?: SubtitleCandidate[];
  }) =>
    request<SyncPreviewResponse>("/api/subtitles/sync-preview", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  // Jobs & Series Batch
  listJobs: (full = false) =>
    request<{ jobs: JobState[] }>(`/api/jobs${full ? "?full=true" : ""}`),
  getJob: (jobId: string) =>
    request<{ job: JobState }>(`/api/jobs/${encodeURIComponent(jobId)}`),
  startJob: (req: JobCreateRequest) =>
    request<{ job: JobState }>("/api/jobs", {
      method: "POST",
      body: JSON.stringify(req),
    }),
  startSeriesBatch: (template: JobCreateRequest, episodeIds: string[]) =>
    request<{ batch_id: string; jobs: JobState[] }>("/api/series-batch", {
      method: "POST",
      body: JSON.stringify({ template, episode_ids: episodeIds }),
    }),
  cancelBatch: (batchId: string) =>
    request<{ cancelled: number }>(
      `/api/series-batch/${encodeURIComponent(batchId)}/cancel`,
      { method: "POST" }
    ),
  cancelJob: (jobId: string) =>
    request<{ job: JobState }>(
      `/api/jobs/${encodeURIComponent(jobId)}/cancel`,
      { method: "POST" }
    ),
  clearFinishedJobs: () =>
    request<{ removed: number }>("/api/jobs", { method: "DELETE" }),
  deleteJob: (jobId: string) =>
    request<{ ok: boolean }>(`/api/jobs/${encodeURIComponent(jobId)}`, {
      method: "DELETE",
    }),
  retryJob: (jobId: string) =>
    request<{ job: JobState }>(
      `/api/jobs/${encodeURIComponent(jobId)}/retry`,
      { method: "POST" }
    ),
  resumeJob: (jobId: string) =>
    request<{ job: JobState }>(
      `/api/jobs/${encodeURIComponent(jobId)}/resume`,
      { method: "POST" }
    ),
  deleteJobCheckpoint: (jobId: string) =>
    request<{ ok: boolean; freed_bytes: number }>(
      `/api/jobs/${encodeURIComponent(jobId)}/checkpoint`,
      { method: "DELETE" }
    ),
  cleanupAllCheckpoints: () =>
    request<{ ok: boolean; removed: number; freed_bytes: number }>(
      "/api/checkpoints",
      { method: "DELETE" }
    ),
  getJobCast: (jobId: string) =>
    request<Record<string, unknown>>(
      `/api/jobs/${encodeURIComponent(jobId)}/cast`
    ),

  // Library
  listLibrary: () => request<{ items: LibraryItem[] }>("/api/library"),
  remuxLibraryItem: (
    itemId: string,
    payload: {
      video_url: string;
      base_audio_index?: number | null;
      title?: string | null;
    }
  ) =>
    request<{ item: LibraryItem }>(
      `/api/library/${encodeURIComponent(itemId)}/remux`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),
  deleteLibraryItem: (itemId: string) =>
    request<{ ok: boolean }>(`/api/library/${encodeURIComponent(itemId)}`, {
      method: "DELETE",
    }),

  // Characters & Series Cast
  extractCharacters: (req: JobCreateRequest) =>
    request<CharactersResponse>("/api/characters", {
      method: "POST",
      body: JSON.stringify(req),
    }),
  guessSpeakers: (req: JobCreateRequest) =>
    request<{
      guesses: Record<string, { speaker: string; confidence: number }>;
      confident_threshold: number;
    }>("/api/characters/guess", {
      method: "POST",
      body: JSON.stringify(req),
    }),
  listSeriesCast: (engine: EngineKey = "v9") =>
    request<{ series: SeriesCastListItem[]; voices: VoiceOption[] }>(
      `/api/series-cast?engine=${engine}`
    ),
  getSeriesCast: (seriesId: string, engine: EngineKey = "v9") =>
    request<{ cast: SeriesCast }>(
      `/api/series-cast/${encodeURIComponent(seriesId)}?engine=${engine}`
    ),
  saveSeriesCast: (
    seriesId: string,
    payload: { title: string; characters: Partial<SeriesCharacter>[] },
    engine: EngineKey = "v9"
  ) =>
    request<{ cast: SeriesCast }>(
      `/api/series-cast/${encodeURIComponent(seriesId)}?engine=${engine}`,
      {
        method: "PUT",
        body: JSON.stringify(payload),
      }
    ),
  deleteSeriesCast: (seriesId: string, engine: EngineKey = "v9") =>
    request<{ ok: boolean }>(
      `/api/series-cast/${encodeURIComponent(seriesId)}?engine=${engine}`,
      { method: "DELETE" }
    ),
  deleteSeriesCharacter: (
    seriesId: string,
    name: string,
    engine: EngineKey = "v9"
  ) =>
    request<{ cast: SeriesCast }>(
      `/api/series-cast/${encodeURIComponent(seriesId)}/characters/${encodeURIComponent(name)}?engine=${engine}`,
      { method: "DELETE" }
    ),

  // Voices & Voice Bank & Custom Voices & Voice Design
  getNarratorVoices: () =>
    request<Record<string, VoiceOption[]>>("/api/narrator-voices"),
  getVoiceBank: () => request<{ voices: VoiceBankItem[] }>("/api/voice-bank"),
  voiceBankClipUrl: (
    voiceId: string,
    emotion: BankEmotion = "normal",
    engine: EngineKey = "v9"
  ) =>
    `/api/voice-bank/${encodeURIComponent(voiceId)}/${encodeURIComponent(emotion)}?engine=${engine}`,
  cloneCustomVoice: (form: FormData) =>
    request<{ voice: VoiceBankItem }>("/api/custom-voices/clone", {
      method: "POST",
      body: form,
    }),
  uploadCustomVoiceClip: (
    voiceId: string,
    emotion: BankEmotion,
    form: FormData
  ) =>
    request<{ voice: VoiceBankItem; emotion: string }>(
      `/api/custom-voices/${encodeURIComponent(voiceId)}/clips/${encodeURIComponent(emotion)}`,
      { method: "POST", body: form }
    ),
  patchCustomVoice: (
    voiceId: string,
    payload: {
      name?: string;
      gender?: "male" | "female";
      age_group?: "child" | "teen" | "adult" | "elder";
      description?: string;
      emotion?: BankEmotion;
      ref_text?: string;
    }
  ) =>
    request<{ voice: VoiceBankItem }>(
      `/api/custom-voices/${encodeURIComponent(voiceId)}`,
      { method: "PATCH", body: JSON.stringify(payload) }
    ),
  deleteCustomVoice: (voiceId: string) =>
    request<{ ok: boolean }>(
      `/api/custom-voices/${encodeURIComponent(voiceId)}`,
      { method: "DELETE" }
    ),
  polishVoiceDesign: (description: string, count = 1) =>
    request<{ voices: VoiceDesignSpec[] }>("/api/voice-design/polish", {
      method: "POST",
      body: JSON.stringify({ description, count }),
    }),
  startVoiceDesignJob: (
    voices: VoiceDesignSpec[],
    candidates = 2,
    text = ""
  ) =>
    request<{ job: JobState }>("/api/voice-design/jobs", {
      method: "POST",
      body: JSON.stringify({ voices, candidates, text }),
    }),
  getVoiceDesignJob: (jobId: string) =>
    request<VoiceDesignJobResponse>(
      `/api/voice-design/jobs/${encodeURIComponent(jobId)}`
    ),
  keepVoiceDesignCandidate: (
    jobId: string,
    voice: number,
    candidate: number,
    name = ""
  ) =>
    request<{ voice: VoiceBankItem }>(
      `/api/voice-design/jobs/${encodeURIComponent(jobId)}/keep`,
      {
        method: "POST",
        body: JSON.stringify({ voice, candidate, name }),
      }
    ),
  discardVoiceDesignJob: (jobId: string) =>
    request<{ ok: boolean }>(
      `/api/voice-design/jobs/${encodeURIComponent(jobId)}`,
      { method: "DELETE" }
    ),

  // Legacy local voices (/api/voices)
  listVoices: () => request<{ voices: VoiceProfile[] }>("/api/voices"),
  seedDefaultVoices: () =>
    request<{ voices: VoiceProfile[] }>("/api/voices/seed-defaults", {
      method: "POST",
    }),
  cloneLegacyVoice: (form: FormData) =>
    request<{ voice: VoiceProfile }>("/api/voices/clone", {
      method: "POST",
      body: form,
    }),
  designLegacyVoice: (name: string, instruct: string) =>
    request<{ voice: VoiceProfile }>("/api/voices/design", {
      method: "POST",
      body: JSON.stringify({ name, instruct }),
    }),
  deleteLegacyVoice: (voiceId: string) =>
    request<{ ok: boolean }>(`/api/voices/${encodeURIComponent(voiceId)}`, {
      method: "DELETE",
    }),

  // Story Studio
  getStoryOptions: () => request<StoryOptionsResponse>("/api/story-options"),
  getStoryScripting: () =>
    request<{ active: boolean; done: number; total: number; message: string }>(
      "/api/story-scripting"
    ),
  listStories: () => request<{ stories: StoryListItem[] }>("/api/stories"),
  getStory: (storyId: string) =>
    request<{
      story: Story;
      clips: Record<string, boolean>;
      scripting?: { done: number; total: number; message: string };
    }>(`/api/stories/${encodeURIComponent(storyId)}`),
  createStory: (payload: {
    title: string;
    mode: "quick" | "tagged" | "llm" | "podcast";
    text: string;
    settings?: Partial<StorySettings>;
    podcast_minutes?: number;
  }) =>
    request<{ story: Story; job: JobState | null; notes: string[] }>(
      "/api/stories",
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),
  updateStory: (
    storyId: string,
    payload: {
      title: string;
      chapters: string[];
      characters: StoryCharacter[];
      lines: StoryLine[];
      settings: StorySettings;
    }
  ) =>
    request<{ story: Story; clips: Record<string, boolean> }>(
      `/api/stories/${encodeURIComponent(storyId)}`,
      {
        method: "PUT",
        body: JSON.stringify(payload),
      }
    ),
  deleteStory: (storyId: string) =>
    request<{ ok: boolean }>(`/api/stories/${encodeURIComponent(storyId)}`, {
      method: "DELETE",
    }),
  extractStoryFile: (form: FormData) =>
    request<{ text: string; chapters: string[] }>("/api/stories/extract", {
      method: "POST",
      body: form,
    }),
  generateStoryWithAi: (brief: StoryBrief) =>
    request<{ title: string; summary: string; text: string }>(
      "/api/stories/generate",
      {
        method: "POST",
        body: JSON.stringify(brief),
      }
    ),
  rescriptStory: (
    storyId: string,
    mode: "quick" | "tagged" | "llm" | "podcast",
    podcastMinutes = 5
  ) =>
    request<{ story: Story; job: JobState | null; notes: string[] }>(
      `/api/stories/${encodeURIComponent(storyId)}/script`,
      {
        method: "POST",
        body: JSON.stringify({ mode, podcast_minutes: podcastMinutes }),
      }
    ),
  rereadStoryLines: (storyId: string, lineIds: number[]) =>
    request<{ clips: Record<string, boolean> }>(
      `/api/stories/${encodeURIComponent(storyId)}/reread`,
      {
        method: "POST",
        body: JSON.stringify({ line_ids: lineIds }),
      }
    ),
  suggestStoryVoices: (storyId: string) =>
    request<{ story: Story }>(
      `/api/stories/${encodeURIComponent(storyId)}/suggest-voices`,
      { method: "POST" }
    ),
  uploadStoryCover: (storyId: string, form: FormData) =>
    request<{ ok: boolean }>(
      `/api/stories/${encodeURIComponent(storyId)}/cover`,
      { method: "POST", body: form }
    ),
  uploadStoryBgm: (storyId: string, form: FormData) =>
    request<{ ok: boolean }>(
      `/api/stories/${encodeURIComponent(storyId)}/bgm`,
      { method: "POST", body: form }
    ),
  deleteStoryBgm: (storyId: string) =>
    request<{ ok: boolean }>(
      `/api/stories/${encodeURIComponent(storyId)}/bgm`,
      { method: "DELETE" }
    ),
  renderStory: (storyId: string, force = false) =>
    request<{ job: JobState }>(
      `/api/stories/${encodeURIComponent(storyId)}/render`,
      {
        method: "POST",
        body: JSON.stringify({ force }),
      }
    ),
};
