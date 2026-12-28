export type MediaType = "movie" | "series";
export type NarrationMode = "dual" | "single" | "cast" | "clone_cast";
export type WorkerVersion =
  | "v8_vieneu"
  | "v8_dynamic"
  | "v9_omnivoice"
  | "v10_qwen3"
  | "v11_voxcpm2";
export type AudioOutputFormat = "eac3_51" | "aac_20";
export type EngineKey = "v8" | "v9";
export type BankEmotion = "normal" | "angry" | "happy" | "sad";
export type AgeGroup = "child" | "teen" | "adult" | "elder";
export type Gender = "male" | "female";

export type GpuBackend = "auto" | "colab" | "local_pc";

export interface RemoteTtsStatus {
  online: boolean;
  configured: boolean;
  url?: string;
  engine?: string;
  sample_rate?: number;
  backend?: string;
  device?: string;
  supports_emotions?: boolean;
  supports_cloning?: boolean;
  error?: string;
}

export interface LocalGpuStatus {
  online: boolean;
  configured: boolean;
  hostname?: string;
  os?: string;
  gpu_available?: boolean;
  gpu_name?: string;
  vram_total_mb?: number;
  vram_used_mb?: number;
  vram_free_mb?: number;
  gpu_util_pct?: number;
  busy?: boolean;
  busy_task?: string;
  error?: string;
}

export interface AppConfig {
  aiometadata_url: string;
  aiostreams_url: string;
  submaker_url: string;
  gemini_api_key: string;
  gemini_model: string;
  llm_api_base_url: string;
  llm_api_key: string;
  llm_model: string;
  whisper_model: string;
  library_dir: string;
  voices_dir: string;
  tmp_dir: string;
  colab_full_limit_gb: number;
  colab_gpu: string;
  colab_auth: "oauth2" | "adc";
  host: string;
  port: number;
  lan_base_url: string;
  hf_token: string;
  r2_bucket: string;
  r2_endpoint: string;
  r2_access_key_id: string;
  r2_secret_access_key: string;
  r2_public_url: string;
  r2_max_size_gb: number;
  addon_trigger_enabled: boolean;
  addon_narration_mode: NarrationMode;
  addon_clone_min_lines?: number;
  addon_clone_max_actors?: number;
  addon_clone_temperature?: number;
  addon_narrator_male: string;
  addon_narrator_female: string;
  addon_narrator_single: string;
  addon_audio_output_format: AudioOutputFormat;
  addon_ducking_volume: number;
  addon_resolution: "2160p" | "1080p" | "720p";
  addon_max_size_gb: number;
  addon_gpu_backend?: GpuBackend;
  addon_target_lang?: string;
  qwen3_model_size?: "auto" | "0.6b" | "1.7b";
  local_gpu_worker_url?: string;
  remote_tts_url?: string;
  remote_tts_cf_client_id?: string;
  remote_tts_cf_client_secret?: string;
  remote_tts_api_key?: string;
  default_gpu_backend?: GpuBackend;
  adaptive_dub_loudness?: boolean;
}

export interface SecretsSet {
  gemini_api_key: boolean;
  llm_api_key: boolean;
  hf_token: boolean;
  r2_access_key_id: boolean;
  r2_secret_access_key: boolean;
  aiostreams_url: boolean;
  submaker_url: boolean;
  remote_tts_cf_client_id: boolean;
  remote_tts_cf_client_secret: boolean;
  remote_tts_api_key: boolean;
}

export interface ConfigResponse {
  config: AppConfig;
  secrets_set: SecretsSet;
  addon_manifest_url: string;
}

export interface CatalogMeta {
  id: string;
  type: MediaType;
  name: string;
  poster?: string;
  year?: string | number;
  releaseInfo?: string;
  imdb_id?: string;
  description?: string;
  videos?: SeriesEpisode[];
}

export interface SeriesEpisode {
  id: string;
  title?: string;
  name?: string;
  season?: number;
  episode?: number;
  released?: string;
  overview?: string;
}

export interface StreamCandidate {
  title: string;
  name: string;
  url: string;
  filename: string;
  size_bytes: number;
  video_hash: string;
}

export interface AudioTrackInfo {
  audio_index: number;
  stream_index: number;
  codec: string;
  channels: number;
  channel_layout: string;
  language: string;
  title: string;
  is_default: boolean;
  is_commentary: boolean;
  recommended: boolean;
}

export interface EmbeddedSubTrack {
  sub_index: number;
  stream_index: number;
  codec: string;
  language: string;
  title: string;
  is_text: boolean;
  is_pgs: boolean;
  is_sdh: boolean;
}

export interface ProbeResponse {
  duration_sec: number;
  tracks: AudioTrackInfo[];
  subtitle_tracks: EmbeddedSubTrack[];
}

export interface SubtitleCandidate {
  id: string;
  lang: string;
  url: string;
  label: string;
}

export interface SubtitleCue {
  index: number;
  start_ms: number;
  end_ms: number;
  text: string;
  character?: string;
  speaker_id?: string;
  emotion?: string;
}

export interface SubtitlePreviewResponse {
  total_cues: number;
  preview: SubtitleCue[];
  raw_srt: string;
}

export interface SyncReport {
  success: boolean;
  offset_seconds: number | null;
  framerate_scale: number | null;
  method: string;
  chosen_label: string;
  error: string;
}

export interface SyncPreviewResponse {
  report: SyncReport;
  total_cues: number;
  head: SubtitleCue[];
  middle: SubtitleCue[];
  tail: SubtitleCue[];
}

export interface JobCreateRequest {
  stremio_type: MediaType;
  stremio_id: string;
  imdb_id?: string;
  alt_ids?: string[];
  title: string;
  poster?: string;
  video_url: string;
  video_size_bytes?: number;
  video_filename?: string;
  video_hash?: string;
  base_audio_index?: number | null;
  embedded_sub_index?: number | null;
  subtitle_mode?: "auto" | "manual";
  subtitle_candidates?: SubtitleCandidate[];
  subtitle_url?: string;
  subtitle_srt_text?: string;
  subtitle_lang?: string;
  target_lang?: string;
  needs_translate?: boolean;
  run_ffsubsync?: boolean;
  use_vocal_sep?: boolean;
  voice_id?: string;
  voice_instruct?: string;
  multi_voice_mode?: "single" | "presets";
  ducking_volume?: number;
  speaker_map?: Record<string, string>;
  sdh_subtitle_url?: string;
  sdh_speaker_overrides?: Record<number, string>;
  force_pipeline?: "auto" | "colab_full" | "local_mux";
  gpu_backend?: GpuBackend;
  worker_version?: WorkerVersion;
  audio_output_format?: AudioOutputFormat;
  narration_mode?: NarrationMode;
  clone_min_lines?: number;
  clone_max_actors?: number;
  clone_temperature?: number;
  narrator_male?: string;
  narrator_female?: string;
  narrator_single?: string;
  save_cast_to_series?: boolean;
}

export type JobStatus =
  | "queued"
  | "preparing_sub"
  | "running_colab"
  | "downloading"
  | "mixing"
  | "exporting"
  | "muxing"
  | "completed"
  | "failed";

export interface JobState {
  id: string;
  title: string;
  stremio_type: MediaType;
  stremio_id: string;
  status: JobStatus;
  progress: number;
  pipeline: string;
  colab_session: string;
  error: string;
  library_item_id: string;
  source: "web" | "nuvio";
  kind: "dub" | "story" | "design" | "script";
  story_id: string;
  batch_id: string;
  logs: string[];
  log_count?: number;
  notes?: string[];
  checkpoint?: {
    has_checkpoint: boolean;
    size_bytes: number;
    stages: string[];
  };
  request_payload?: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
}

export interface LibraryItem {
  id: string;
  stremio_type: MediaType;
  stremio_id: string;
  imdb_id: string;
  alt_ids: string[];
  title: string;
  poster: string;
  filename: string;
  file_path: string;
  size_bytes: number;
  duration_sec: number;
  pipeline_used: "colab_full" | "local_mux";
  mix_mode: string;
  voice_name: string;
  dub_audio_path: string;
  audio_output_format: string;
  target_lang?: string;
  kind: "dub" | "story";
  created_at: string;
}

export interface VoiceOption {
  id: string;
  name: string;
  gender?: Gender | string;
  timbre?: string;
  recommended?: boolean;
  custom?: boolean;
  region?: string;
  style?: string;
  summary?: string;
  is_native?: boolean;
}

export interface LanguageOption {
  code: string;
  iso3: string;
  label: string;
  english_name: string;
  default_engine: WorkerVersion | string;
  default_male: string;
  default_female: string;
}

export interface LanguagesResponse {
  languages: LanguageOption[];
  qwen3_voices: VoiceOption[];
}

export interface VoiceBankItem extends VoiceOption {
  gender: Gender;
  age_group?: AgeGroup;
  kind?: "clone" | "design";
  instruct?: string;
  description?: string;
  clips: Partial<Record<BankEmotion, string>>;
}

export interface VoiceProfile {
  id: string;
  name: string;
  mode: "clone" | "design";
  file_path: string;
  ref_text: string;
  instruct: string;
}

export interface VoiceDesignSpec {
  name: string;
  gender: "male" | "female";
  age: "child" | "teenager" | "young adult" | "middle-aged" | "elderly";
  pitch: "very low pitch" | "low pitch" | "moderate pitch" | "high pitch" | "very high pitch";
  whisper: boolean;
}

export interface VoiceDesignCandidate {
  index: number;
  url: string;
  kept: string;
}

export interface VoiceDesignVoiceResult {
  index: number;
  name: string;
  instruct: string;
  candidates: VoiceDesignCandidate[];
}

export interface VoiceDesignJobResponse {
  job_id: string;
  status: JobStatus;
  progress: number;
  error: string;
  text: string;
  voices: VoiceDesignVoiceResult[];
}

export interface CharacterStat {
  name: string;
  gender: string;
  lines: number;
  voice: string;
  remembered?: boolean;
  sample_lines?: string[];
}

export interface CharactersResponse {
  characters: CharacterStat[];
  total_lines: number;
  named_lines: number;
  unnamed_lines: number;
  named_cues: number;
  sdh_url: string;
  sdh_label: string;
  probed: { label: string; tags: number }[];
  engine: EngineKey;
  voices: VoiceOption[];
  unnamed_samples?: { index: number; text: string }[];
}

export interface SeriesCharacter {
  name: string;
  aliases: string[];
  gender: Gender;
  age_group: AgeGroup;
  voice_id: string;
  locked: boolean;
  lines_total: number;
  episodes: string[];
  updated_at?: string;
}

export interface SeriesCast {
  series_id: string;
  title: string;
  characters: SeriesCharacter[];
  updated_at?: string;
}

export interface SeriesCastListItem {
  series_id: string;
  title: string;
  count: number;
  updated_at: string;
}

export interface StoryCharacter {
  name: string;
  gender: Gender;
  age_group: AgeGroup;
  description: string;
  voice_id: string;
}

export interface StoryLine {
  id: number;
  chapter: number;
  speaker: string;
  text: string;
  speak_text: string;
  emotion: string;
  emotion_intensity: number;
  delivery: string;
  pace: string;
  pause_after_ms: number;
  nonverbal_cue: string | null;
}

export interface StorySettings {
  tts_engine: "vieneu_48k" | "omnivoice_v9";
  narrator_voice: string;
  emotion_mode: "off" | "light" | "full";
  speed: number;
  line_pause_ms: number;
  paragraph_pause_ms: number;
  chapter_pause_ms: number;
  pronunciations: Record<string, string>;
  bgm_volume: number;
  export_formats: Array<"mp3" | "m4b" | "flac">;
  publish_to_library: boolean;
}

export interface Story {
  id: string;
  title: string;
  kind: "story" | "podcast" | "quick";
  summary: string;
  chapters: string[];
  source_text: string;
  characters: StoryCharacter[];
  lines: StoryLine[];
  settings: StorySettings;
  has_cover: boolean;
  has_bgm: boolean;
  outputs: Record<string, string>;
  duration_sec: number;
  library_item_id: string;
  last_job_id: string;
  created_at: string;
  updated_at: string;
}

export interface StoryListItem {
  id: string;
  title: string;
  kind: "story" | "podcast" | "quick";
  chapters_count?: number;
  lines_count?: number;
  duration_sec: number;
  has_cover: boolean;
  outputs: Record<string, string>;
  updated_at: string;
}

export interface StoryOptionsResponse {
  emotions: { id: string; label: string }[];
  deliveries: string[];
  paces: string[];
  voices: VoiceOption[];
  v8_voices: VoiceOption[];
  narrator: string;
}

export interface StoryBrief {
  premise: string;
  genre: string;
  audience: "thiếu nhi" | "thiếu niên" | "người lớn";
  minutes: number;
  num_characters: number;
  style: string;
  moral: string;
  chapters: number;
}

export type ActiveTab =
  | "dubbing"
  | "jobs"
  | "library"
  | "casting"
  | "stories"
  | "tts-studio"
  | "voices"
  | "nuvio"
  | "settings";
