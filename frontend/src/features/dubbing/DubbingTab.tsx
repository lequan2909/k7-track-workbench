import React, { useEffect, useState } from "react";
import {
  CheckSquare,
  Clapperboard,
  Eye,
  Film,
  Layers,
  Loader2,
  Play,
  Radio,
  Search,
  Sparkles,
  Subtitles,
  Users,
} from "lucide-react";
import { api } from "../../api/client";
import { useToast } from "../../components/Toast";
import type {
  AudioOutputFormat,
  CatalogMeta,
  GpuBackend,
  JobCreateRequest,
  LanguageOption,
  MediaType,
  NarrationMode,
  ProbeResponse,
  SeriesEpisode,
  StreamCandidate,
  SubtitleCandidate,
  SubtitlePreviewResponse,
  SyncPreviewResponse,
  VoiceOption,
  WorkerVersion,
} from "../../types/api";
import { formatBytes, formatDuration, formatMs } from "../../utils/format";

interface DubbingTabProps {
  externalSpeakerMap: Record<string, string>;
  externalSdhUrl: string;
  externalSdhOverrides: Record<number, string>;
  onOpenCasting: (draft: JobCreateRequest) => void;
  onJobStarted: () => void;
}

const FALLBACK_LANGUAGES: LanguageOption[] = [
  {
    code: "vi",
    iso3: "vie",
    label: "Tiếng Việt",
    english_name: "Vietnamese",
    default_engine: "v8_vieneu",
    default_male: "Hải Đăng",
    default_female: "Trúc Ly",
  },
];

export const DubbingTab: React.FC<DubbingTabProps> = ({
  externalSpeakerMap,
  externalSdhUrl,
  externalSdhOverrides,
  onOpenCasting,
  onJobStarted,
}) => {
  const { notify } = useToast();

  // Catalog & Meta
  const [mediaType, setMediaType] = useState<MediaType>("movie");
  const [searchQuery, setSearchQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [catalog, setCatalog] = useState<CatalogMeta[]>([]);
  const [selectedMeta, setSelectedMeta] = useState<CatalogMeta | null>(null);
  const [episodes, setEpisodes] = useState<SeriesEpisode[]>([]);
  const [selectedEpisode, setSelectedEpisode] = useState<SeriesEpisode | null>(
    null
  );
  const [batchEpisodes, setBatchEpisodes] = useState<Set<string>>(new Set());

  // Streams & Probe
  const [streams, setStreams] = useState<StreamCandidate[]>([]);
  const [loadingStreams, setLoadingStreams] = useState(false);
  const [selectedStream, setSelectedStream] = useState<StreamCandidate | null>(
    null
  );
  const [manualVideoUrl, setManualVideoUrl] = useState("");
  const [probe, setProbe] = useState<ProbeResponse | null>(null);
  const [probing, setProbing] = useState(false);
  const [baseAudioIndex, setBaseAudioIndex] = useState<number | null>(null);
  const [embeddedSubIndex, setEmbeddedSubIndex] = useState<number | null>(null);

  // Subtitles
  const [subtitles, setSubtitles] = useState<SubtitleCandidate[]>([]);
  const [loadingSubs, setLoadingSubs] = useState(false);
  const [subtitleMode, setSubtitleMode] = useState<"auto" | "manual">("auto");
  const [selectedSubUrl, setSelectedSubUrl] = useState("");
  const [manualSrtText, setManualSrtText] = useState("");
  const [needsTranslate, setNeedsTranslate] = useState(false);
  const [runFfsubsync, setRunFfsubsync] = useState(true);
  const [subPreview, setSubPreview] = useState<SubtitlePreviewResponse | null>(
    null
  );
  const [syncPreview, setSyncPreview] = useState<SyncPreviewResponse | null>(
    null
  );
  const [syncingPreview, setSyncingPreview] = useState(false);

  // Voice & Engine settings
  const [targetLang, setTargetLang] = useState<string>("vi");
  const [languages, setLanguages] =
    useState<LanguageOption[]>(FALLBACK_LANGUAGES);
  const [qwen3Voices, setQwen3Voices] = useState<VoiceOption[]>([]);
  const [workerVersion, setWorkerVersion] =
    useState<WorkerVersion>("v8_vieneu");
  const [gpuBackend, setGpuBackend] = useState<GpuBackend>("auto");
  const [narrationMode, setNarrationMode] = useState<NarrationMode>("cast");
  const [cloneMinLines, setCloneMinLines] = useState<number>(12);
  const [cloneMaxActors, setCloneMaxActors] = useState<number>(6);
  const [cloneTemperature, setCloneTemperature] = useState<number>(0.7);
  const [narratorMale, setNarratorMale] = useState("enceladus");
  const [narratorFemale, setNarratorFemale] = useState("ly");
  const [narratorSingle, setNarratorSingle] = useState("ly");
  const [audioFormat, setAudioFormat] = useState<AudioOutputFormat>("eac3_51");
  const [duckingVolume, setDuckingVolume] = useState(0.4);
  const [forcePipeline, setForcePipeline] = useState<
    "auto" | "colab_full" | "local_mux"
  >("auto");
  const [saveCastToSeries, setSaveCastToSeries] = useState(true);
  const [voicesByGender, setVoicesByGender] = useState<
    Record<string, VoiceOption[]>
  >({});
  const [v8Voices, setV8Voices] = useState<VoiceOption[]>([]);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    api
      .getNarratorVoices()
      .then((nv) => setVoicesByGender(nv))
      .catch(() => {});
    api
      .getStoryOptions()
      .then((so) => setV8Voices(so.v8_voices))
      .catch(() => {});
    api
      .getLanguages()
      .then((res) => {
        if (res.languages?.length) {
          setLanguages(res.languages);
        }
        if (res.qwen3_voices) {
          setQwen3Voices(res.qwen3_voices);
        }
      })
      .catch(() => {});
  }, []);

  const handleSearch = async (e?: React.FormEvent) => {
    e?.preventDefault();
    setSearching(true);
    try {
      const res = await api.getCatalog(mediaType, searchQuery.trim());
      setCatalog(res.metas);
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Lỗi tìm kiếm catalog.",
        "error"
      );
    } finally {
      setSearching(false);
    }
  };

  const selectCatalogItem = async (item: CatalogMeta) => {
    setSelectedMeta(item);
    setSelectedEpisode(null);
    setBatchEpisodes(new Set());
    setStreams([]);
    setSelectedStream(null);
    setProbe(null);
    setSubtitles([]);
    setSubPreview(null);
    setSyncPreview(null);

    if (item.type === "series") {
      try {
        const res = await api.getMeta("series", item.id);
        const fullMeta = res.meta;
        setSelectedMeta(fullMeta);
        const vids = fullMeta.videos || [];
        setEpisodes(vids);
        if (vids.length > 0) {
          selectEpisode(fullMeta, vids[0]);
        }
      } catch (err) {
        notify(
          err instanceof Error ? err.message : "Không tải được danh sách tập.",
          "error"
        );
      }
    } else {
      setEpisodes([]);
      loadStreamsAndSubs("movie", item.id, item.imdb_id || item.id);
    }
  };

  const selectEpisode = (meta: CatalogMeta, ep: SeriesEpisode) => {
    setSelectedEpisode(ep);
    loadStreamsAndSubs("series", ep.id, meta.imdb_id || meta.id);
  };

  const loadStreamsAndSubs = async (
    type: MediaType,
    itemId: string,
    imdbId: string
  ) => {
    setLoadingStreams(true);
    setLoadingSubs(true);
    setStreams([]);
    setSelectedStream(null);
    setProbe(null);
    try {
      const sRes = await api.getStreams(type, itemId, imdbId);
      setStreams(sRes.streams);
      if (sRes.streams.length > 0) {
        const first = sRes.streams[0];
        setSelectedStream(first);
        setManualVideoUrl(first.url);
        loadSubsForStream(type, itemId, imdbId, first, targetLang);
      } else {
        const subRes = await api.getSubtitles(type, itemId, {
          imdb_id: imdbId,
          target_lang: targetLang,
        });
        setSubtitles(subRes.subtitles);
      }
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Lỗi lấy luồng stream.",
        "error"
      );
    } finally {
      setLoadingStreams(false);
      setLoadingSubs(false);
    }
  };

  const loadSubsForStream = async (
    type: MediaType,
    itemId: string,
    imdbId: string,
    stream: StreamCandidate,
    langOverride?: string
  ) => {
    setLoadingSubs(true);
    try {
      const res = await api.getSubtitles(type, itemId, {
        imdb_id: imdbId,
        video_hash: stream.video_hash,
        video_size: stream.size_bytes,
        filename: stream.filename,
        target_lang: langOverride ?? targetLang,
      });
      setSubtitles(res.subtitles);
      if (res.subtitles.length > 0) {
        setSelectedSubUrl(res.subtitles[0].url);
      }
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Lỗi tải danh sách phụ đề.",
        "error"
      );
    } finally {
      setLoadingSubs(false);
    }
  };

  const handleTargetLangChange = async (nextLang: string) => {
    setTargetLang(nextLang);
    const langObj = languages.find((l) => l.code === nextLang);

    if (nextLang === "vi") {
      const nextEngine: WorkerVersion =
        workerVersion === "v10_qwen3" ? "v8_vieneu" : workerVersion;
      if (workerVersion === "v10_qwen3") {
        setWorkerVersion("v8_vieneu");
      }
      const viMales =
        nextEngine === "v9_omnivoice"
          ? voicesByGender.male || []
          : v8Voices.filter((v) => v.gender === "male");
      const viFemales =
        nextEngine === "v9_omnivoice"
          ? voicesByGender.female || []
          : v8Voices.filter((v) => v.gender === "female");
      const viAll = [...viMales, ...viFemales];

      if (viMales.length > 0 && !viMales.some((v) => v.id === narratorMale)) {
        const match = viMales.find(
          (v) =>
            v.id === langObj?.default_male || v.name === langObj?.default_male
        );
        setNarratorMale(match?.id || viMales[0].id);
      }
      if (
        viFemales.length > 0 &&
        !viFemales.some((v) => v.id === narratorFemale)
      ) {
        const match = viFemales.find(
          (v) =>
            v.id === langObj?.default_female ||
            v.name === langObj?.default_female
        );
        setNarratorFemale(match?.id || viFemales[0].id);
      }
      if (viAll.length > 0 && !viAll.some((v) => v.id === narratorSingle)) {
        const match = viFemales.find(
          (v) =>
            v.id === langObj?.default_female ||
            v.name === langObj?.default_female
        );
        setNarratorSingle(match?.id || viFemales[0]?.id || viAll[0].id);
      }
    } else {
      setWorkerVersion("v10_qwen3");
      if (narrationMode === "clone_cast") {
        setNarrationMode("cast");
      }
      const qMales = qwen3Voices.filter((v) => v.gender === "male");
      const qFemales = qwen3Voices.filter((v) => v.gender === "female");
      const defMale = langObj?.default_male || qMales[0]?.id || "Ryan";
      const defFemale = langObj?.default_female || qFemales[0]?.id || "Serena";
      setNarratorMale(defMale);
      setNarratorFemale(defFemale);
      setNarratorSingle(defFemale);
    }

    if (selectedMeta) {
      const itemId =
        mediaType === "series" && selectedEpisode
          ? selectedEpisode.id
          : selectedMeta.id;
      const imdbId = selectedMeta.imdb_id || selectedMeta.id;
      if (selectedStream) {
        loadSubsForStream(mediaType, itemId, imdbId, selectedStream, nextLang);
      } else {
        setLoadingSubs(true);
        try {
          const subRes = await api.getSubtitles(mediaType, itemId, {
            imdb_id: imdbId,
            target_lang: nextLang,
          });
          setSubtitles(subRes.subtitles);
          if (subRes.subtitles.length > 0) {
            setSelectedSubUrl(subRes.subtitles[0].url);
          }
        } catch (err) {
          notify(
            err instanceof Error ? err.message : "Lỗi tải danh sách phụ đề.",
            "error"
          );
        } finally {
          setLoadingSubs(false);
        }
      }
    }
  };

  const handleProbe = async (url: string) => {
    if (!url.trim()) return;
    setProbing(true);
    try {
      const res = await api.probeMedia(url.trim());
      setProbe(res);
      const rec = res.tracks.find((t) => t.recommended) || res.tracks[0];
      setBaseAudioIndex(rec ? rec.audio_index : null);
      const subRec = res.subtitle_tracks.find(
        (s) => s.is_text && (s.language === "eng" || s.language === "en")
      );
      setEmbeddedSubIndex(subRec ? subRec.sub_index : null);
      notify(
        `Đã soi luồng: ${res.tracks.length} track audio, ${res.subtitle_tracks.length} phụ đề nhúng.`,
        "success"
      );
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi ffprobe.", "error");
    } finally {
      setProbing(false);
    }
  };

  const handlePreviewSub = async (url: string) => {
    try {
      const res = await api.previewSubtitle(url);
      setSubPreview(res);
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Không xem trước được phụ đề.",
        "error"
      );
    }
  };

  const handleSyncPreview = async () => {
    const vUrl = selectedStream?.url || manualVideoUrl.trim();
    if (!vUrl) {
      notify("Cần chọn nguồn video trước khi kiểm tra đồng bộ.", "error");
      return;
    }
    setSyncingPreview(true);
    try {
      const res = await api.syncPreviewSubtitle({
        video_url: vUrl,
        video_filename: selectedStream?.filename || "",
        subtitle_url: subtitleMode === "manual" ? selectedSubUrl : "",
        subtitle_srt_text: subtitleMode === "manual" ? manualSrtText : "",
        subtitle_candidates: subtitles,
      });
      setSyncPreview(res);
      notify(
        res.report.success
          ? `Đồng bộ thành công (${res.report.method}).`
          : `Đồng bộ thất bại: ${res.report.error}`,
        res.report.success ? "success" : "error"
      );
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Lỗi kiểm tra đồng bộ.",
        "error"
      );
    } finally {
      setSyncingPreview(false);
    }
  };

  const buildJobPayload = (): JobCreateRequest => {
    const stremioId =
      mediaType === "series" && selectedEpisode
        ? selectedEpisode.id
        : selectedMeta?.id || "tt0000000";
    const epTag =
      mediaType === "series" && selectedEpisode
        ? ` S${selectedEpisode.season ?? 1}E${selectedEpisode.episode ?? 1}`
        : "";
    const title = `${selectedMeta?.name || "Phim mới"}${epTag}`;
    const vUrl = selectedStream?.url || manualVideoUrl.trim();

    return {
      stremio_type: mediaType,
      stremio_id: stremioId,
      imdb_id: selectedMeta?.imdb_id || selectedMeta?.id || "",
      title,
      poster: selectedMeta?.poster || "",
      video_url: vUrl,
      video_size_bytes: selectedStream?.size_bytes || 0,
      video_filename: selectedStream?.filename || "",
      video_hash: selectedStream?.video_hash || "",
      base_audio_index: baseAudioIndex,
      embedded_sub_index: embeddedSubIndex,
      subtitle_mode: subtitleMode,
      subtitle_candidates: subtitles,
      subtitle_url: subtitleMode === "manual" ? selectedSubUrl : "",
      subtitle_srt_text: subtitleMode === "manual" ? manualSrtText : "",
      target_lang: targetLang,
      needs_translate: needsTranslate,
      run_ffsubsync: runFfsubsync,
      ducking_volume: duckingVolume,
      force_pipeline: forcePipeline,
      gpu_backend: gpuBackend,
      worker_version: workerVersion,
      audio_output_format: audioFormat,
      narration_mode: narrationMode,
      clone_min_lines: cloneMinLines,
      clone_max_actors: cloneMaxActors,
      clone_temperature: cloneTemperature,
      narrator_male: narratorMale,
      narrator_female: narratorFemale,
      narrator_single: narratorSingle,
      speaker_map: externalSpeakerMap,
      sdh_subtitle_url: externalSdhUrl,
      sdh_speaker_overrides: externalSdhOverrides,
      save_cast_to_series: saveCastToSeries,
    };
  };

  const handleStartJob = async () => {
    const payload = buildJobPayload();
    if (!payload.video_url) {
      notify("Vui lòng chọn hoặc nhập URL video nguồn.", "error");
      return;
    }
    setSubmitting(true);
    try {
      await api.startJob(payload);
      notify(`Đã khởi tạo job thuyết minh "${payload.title}"!`, "success");
      onJobStarted();
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi tạo job.", "error");
    } finally {
      setSubmitting(false);
    }
  };

  const handleStartBatch = async () => {
    if (batchEpisodes.size === 0) {
      notify("Hãy chọn ít nhất 1 tập để chạy hàng loạt.", "error");
      return;
    }
    const payload = buildJobPayload();
    setSubmitting(true);
    try {
      const res = await api.startSeriesBatch(
        payload,
        Array.from(batchEpisodes)
      );
      notify(
        `Đã khởi tạo loạt ${res.jobs.length} tập phim!`,
        "success"
      );
      onJobStarted();
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Lỗi tạo loạt tập.",
        "error"
      );
    } finally {
      setSubmitting(false);
    }
  };

  const currentLang =
    languages.find((l) => l.code === targetLang) || FALLBACK_LANGUAGES[0];
  const isMultilang = targetLang !== "vi";

  const maleVoices =
    isMultilang || workerVersion === "v10_qwen3"
      ? qwen3Voices.filter((v) => v.gender === "male")
      : workerVersion === "v9_omnivoice"
        ? voicesByGender.male || []
        : v8Voices.filter((v) => v.gender === "male");
  const femaleVoices =
    isMultilang || workerVersion === "v10_qwen3"
      ? qwen3Voices.filter((v) => v.gender === "female")
      : workerVersion === "v9_omnivoice"
        ? voicesByGender.female || []
        : v8Voices.filter((v) => v.gender === "female");
  const allEngineVoices =
    isMultilang || workerVersion === "v10_qwen3"
      ? qwen3Voices
      : [...maleVoices, ...femaleVoices];

  return (
    <div className="mx-auto max-w-7xl space-y-6">
      <div>
        <h1 className="flex items-center gap-2 text-xl font-bold text-white">
          <Clapperboard className="h-5 w-5 text-indigo-400" />
          Làm phim & Tạo Thuyết Minh
        </h1>
        <p className="mt-1 text-sm text-slate-400">
          Tìm phim từ Stremio, chọn luồng TorBox, kiểm tra đồng bộ phụ đề và
          tổng hợp thuyết minh chuẩn phòng thu.
        </p>
      </div>

      {/* Step 1: Search Catalog */}
      <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <form onSubmit={handleSearch} className="flex flex-wrap gap-2">
          <select
            value={mediaType}
            onChange={(e) => setMediaType(e.target.value as MediaType)}
            className="rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
          >
            <option value="movie">Phim lẻ (Movie)</option>
            <option value="series">Phim bộ (Series)</option>
          </select>
          <div className="relative min-w-[220px] flex-1">
            <Search className="absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-500" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Tìm tên phim hoặc bỏ trống để xem danh mục nổi bật..."
              className="w-full rounded-xl border border-slate-800 bg-slate-950 py-2 pr-3 pl-9 text-sm text-white placeholder:text-slate-500"
            />
          </div>
          <button
            type="submit"
            disabled={searching}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            {searching ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Search className="h-4 w-4" />
            )}
            Tìm kiếm
          </button>
        </form>

        {catalog.length > 0 && (
          <div className="grid max-h-72 grid-cols-2 gap-3 overflow-y-auto pr-1 sm:grid-cols-4 md:grid-cols-6">
            {catalog.map((item) => {
              const active = selectedMeta?.id === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => selectCatalogItem(item)}
                  className={`group flex flex-col overflow-hidden rounded-xl border text-left transition-all ${
                    active
                      ? "border-indigo-500 bg-indigo-500/15 ring-2 ring-indigo-500/40"
                      : "border-slate-800 bg-slate-950/70 hover:border-slate-700"
                  }`}
                >
                  <div className="aspect-[2/3] w-full bg-slate-900">
                    {item.poster ? (
                      <img
                        src={item.poster}
                        alt={item.name}
                        className="h-full w-full object-cover"
                      />
                    ) : (
                      <div className="flex h-full items-center justify-center text-slate-700">
                        <Film className="h-6 w-6" />
                      </div>
                    )}
                  </div>
                  <div className="p-2">
                    <div className="line-clamp-2 text-xs font-semibold text-white">
                      {item.name}
                    </div>
                    <div className="mt-0.5 text-[10px] text-slate-400">
                      {item.year || item.releaseInfo || item.id}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        )}

        {/* Series Episodes */}
        {episodes.length > 0 && selectedMeta && (
          <div className="space-y-2 border-t border-slate-800 pt-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-300">
                Chọn tập ({episodes.length} tập) - Tích ô vuông để chạy loạt
                tập
              </span>
              {batchEpisodes.size > 0 && (
                <button
                  type="button"
                  onClick={() => setBatchEpisodes(new Set())}
                  className="text-xs text-slate-400 hover:text-white"
                >
                  Bỏ chọn ({batchEpisodes.size})
                </button>
              )}
            </div>
            <div className="grid max-h-48 gap-2 overflow-y-auto pr-1 sm:grid-cols-2 lg:grid-cols-3">
              {episodes.map((ep) => {
                const isSelected = selectedEpisode?.id === ep.id;
                const isBatched = batchEpisodes.has(ep.id);
                return (
                  <div
                    key={ep.id}
                    className={`flex items-center gap-2 rounded-xl border px-3 py-2 text-xs ${
                      isSelected
                        ? "border-indigo-500/50 bg-indigo-500/15 text-white"
                        : "border-slate-800 bg-slate-950/60 text-slate-300"
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={isBatched}
                      onChange={(e) => {
                        setBatchEpisodes((prev) => {
                          const next = new Set(prev);
                          if (e.target.checked) next.add(ep.id);
                          else next.delete(ep.id);
                          return next;
                        });
                      }}
                      className="rounded accent-indigo-500"
                    />
                    <button
                      type="button"
                      onClick={() => selectEpisode(selectedMeta, ep)}
                      className="min-w-0 flex-1 truncate text-left"
                    >
                      <span className="font-semibold text-indigo-300">
                        S{ep.season ?? 1}E{ep.episode ?? 1}
                      </span>{" "}
                      {ep.title || ep.name || ""}
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </section>

      {/* Step 2: Streams & Probe */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
              <Radio className="h-4 w-4 text-indigo-400" />
              2. Nguồn Video (TorBox / URL)
            </h2>
            {loadingStreams && (
              <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
            )}
          </div>

          {streams.length > 0 && (
            <div className="max-h-52 space-y-2 overflow-y-auto pr-1">
              {streams.map((st, idx) => {
                const active = selectedStream?.url === st.url;
                return (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => {
                      setSelectedStream(st);
                      setManualVideoUrl(st.url);
                      if (selectedMeta) {
                        loadSubsForStream(
                          mediaType,
                          selectedEpisode?.id || selectedMeta.id,
                          selectedMeta.imdb_id || selectedMeta.id,
                          st
                        );
                      }
                    }}
                    className={`w-full rounded-xl border p-3 text-left text-xs transition-colors ${
                      active
                        ? "border-indigo-500/50 bg-indigo-500/15 text-white"
                        : "border-slate-800 bg-slate-950/60 text-slate-300 hover:bg-slate-800"
                    }`}
                  >
                    <div className="font-semibold">{st.name || st.title}</div>
                    <div className="mt-1 truncate text-[11px] text-slate-400">
                      {st.filename || st.title}{" "}
                      {st.size_bytes > 0 && `• ${formatBytes(st.size_bytes)}`}
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          <div className="flex gap-2">
            <input
              type="url"
              value={manualVideoUrl}
              onChange={(e) => setManualVideoUrl(e.target.value)}
              placeholder="Hoặc dán trực tiếp link video MKV/MP4..."
              className="min-w-0 flex-1 rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-white"
            />
            <button
              type="button"
              disabled={probing || !manualVideoUrl.trim()}
              onClick={() => handleProbe(manualVideoUrl)}
              className="rounded-xl border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
            >
              {probing ? "Đang soi..." : "Soi Track"}
            </button>
          </div>

          {probe && (
            <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs">
              <div className="text-slate-400">
                Thời lượng:{" "}
                <strong className="text-white">
                  {formatDuration(probe.duration_sec)}
                </strong>
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-[11px] text-slate-400">
                    Track Âm thanh gốc
                  </label>
                  <select
                    value={baseAudioIndex ?? ""}
                    onChange={(e) =>
                      setBaseAudioIndex(
                        e.target.value === "" ? null : Number(e.target.value)
                      )
                    }
                    className="w-full rounded-lg border border-slate-800 bg-slate-900 px-2 py-1.5 text-xs text-white"
                  >
                    <option value="">Tự động</option>
                    {probe.tracks.map((t) => (
                      <option key={t.audio_index} value={t.audio_index}>
                        #{t.audio_index} {t.language} ({t.channels}ch {t.codec})
                        {t.recommended ? " ★" : ""}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-[11px] text-slate-400">
                    Phụ đề nhúng (làm mốc Sync)
                  </label>
                  <select
                    value={embeddedSubIndex ?? ""}
                    onChange={(e) =>
                      setEmbeddedSubIndex(
                        e.target.value === "" ? null : Number(e.target.value)
                      )
                    }
                    className="w-full rounded-lg border border-slate-800 bg-slate-900 px-2 py-1.5 text-xs text-white"
                  >
                    <option value="">Không dùng / Tự động</option>
                    {probe.subtitle_tracks.map((s) => (
                      <option key={s.sub_index} value={s.sub_index}>
                        #{s.sub_index} {s.language} ({s.codec})
                        {s.is_sdh ? " SDH" : ""}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Step 3: Subtitles & Sync */}
        <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
              <Subtitles className="h-4 w-4 text-indigo-400" />
              3. Phụ đề & Đồng bộ
            </h2>
            {loadingSubs && (
              <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
            )}
          </div>

          <div className="flex gap-2 text-xs">
            <button
              type="button"
              onClick={() => setSubtitleMode("auto")}
              className={`rounded-xl px-3 py-1.5 font-medium ${
                subtitleMode === "auto"
                  ? "bg-indigo-600 text-white"
                  : "bg-slate-950 text-slate-400"
              }`}
            >
              Tự động chọn tốt nhất ({subtitles.length})
            </button>
            <button
              type="button"
              onClick={() => setSubtitleMode("manual")}
              className={`rounded-xl px-3 py-1.5 font-medium ${
                subtitleMode === "manual"
                  ? "bg-indigo-600 text-white"
                  : "bg-slate-950 text-slate-400"
              }`}
            >
              Chọn thủ công / Dán SRT
            </button>
          </div>

          {subtitleMode === "manual" && (
            <div className="space-y-2.5">
              {subtitles.length > 0 && (
                <div className="flex gap-2">
                  <select
                    value={selectedSubUrl}
                    onChange={(e) => setSelectedSubUrl(e.target.value)}
                    className="min-w-0 flex-1 rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-white"
                  >
                    {subtitles.map((s) => (
                      <option key={s.id + s.url} value={s.url}>
                        [{s.lang}] {s.label || s.id}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    onClick={() =>
                      selectedSubUrl && handlePreviewSub(selectedSubUrl)
                    }
                    className="inline-flex items-center gap-1 rounded-xl border border-slate-700 bg-slate-800 px-3 py-2 text-xs text-slate-200 hover:bg-slate-700"
                  >
                    <Eye className="h-3.5 w-3.5" />
                    Xem
                  </button>
                </div>
              )}
              <textarea
                rows={3}
                value={manualSrtText}
                onChange={(e) => setManualSrtText(e.target.value)}
                placeholder="Hoặc dán nội dung .SRT vào đây..."
                className="w-full rounded-xl border border-slate-800 bg-slate-950 p-2.5 font-mono text-xs text-white"
              />
            </div>
          )}

          <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={runFfsubsync}
                onChange={(e) => setRunFfsubsync(e.target.checked)}
                className="rounded accent-indigo-500"
              />
              Căn khớp thời gian (Whisper + ffsubsync)
            </label>
            <label className="flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={needsTranslate}
                onChange={(e) => setNeedsTranslate(e.target.checked)}
                className="rounded accent-indigo-500"
              />
              {targetLang === "vi"
                ? "Dịch sang tiếng Việt (Gemini)"
                : `Dịch sang ${currentLang.label} (Gemini)`}
            </label>
            <button
              type="button"
              disabled={syncingPreview}
              onClick={handleSyncPreview}
              className="ml-auto inline-flex items-center gap-1.5 rounded-xl border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 font-medium text-indigo-200 hover:bg-indigo-500/25 disabled:opacity-50"
            >
              {syncingPreview ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" />
              )}
              Sync Preview
            </button>
          </div>

          {subPreview && (
            <div className="max-h-36 overflow-y-auto rounded-xl border border-slate-800 bg-slate-950 p-3 text-xs text-slate-300">
              <div className="mb-1 font-semibold text-white">
                Xem trước ({subPreview.total_cues} câu):
              </div>
              {subPreview.preview.map((c) => (
                <div key={c.index} className="truncate">
                  <span className="font-mono text-slate-500">
                    {formatMs(c.start_ms)}
                  </span>{" "}
                  {c.text}
                </div>
              ))}
            </div>
          )}

          {syncPreview && (
            <div className="rounded-xl border border-slate-800 bg-slate-950 p-3 text-xs">
              <div className="mb-1 font-semibold text-emerald-300">
                Kết quả Sync ({syncPreview.total_cues} câu •{" "}
                {syncPreview.report.method})
              </div>
              <div className="space-y-1 text-slate-300">
                {syncPreview.head.slice(0, 3).map((c) => (
                  <div key={`h-${c.index}`} className="truncate">
                    <span className="font-mono text-slate-500">
                      [{formatMs(c.start_ms)}]
                    </span>{" "}
                    {c.text}
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      </div>

      {/* Step 4: Dubbing Settings & Launch */}
      <section className="space-y-5 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
            <Layers className="h-4 w-4 text-indigo-400" />
            4. Chế độ đọc, Giọng & Xuất bản
          </h2>
          {(narrationMode === "cast" || narrationMode === "clone_cast") && (
            <button
              type="button"
              onClick={() => onOpenCasting(buildJobPayload())}
              className="inline-flex items-center gap-1.5 rounded-xl border border-amber-500/40 bg-amber-500/15 px-3 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-500/25"
            >
              <Users className="h-3.5 w-3.5" />
              Mở Phân vai thủ công ({Object.keys(externalSpeakerMap).length}{" "}
              vai đã gán)
            </button>
          )}
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Ngôn ngữ thuyết minh
            </label>
            <select
              value={targetLang}
              onChange={(e) => handleTargetLangChange(e.target.value)}
              className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
            >
              {languages.map((lang) => (
                <option key={lang.code} value={lang.code}>
                  {lang.code === "vi"
                    ? lang.label.includes("Mặc định")
                      ? lang.label
                      : `${lang.label} (Mặc định)`
                    : `${lang.label} (${lang.code.toUpperCase()})`}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Engine TTS
            </label>
            <select
              value={workerVersion}
              onChange={(e) =>
                setWorkerVersion(e.target.value as WorkerVersion)
              }
              className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
            >
              <option value="v8_vieneu" disabled={isMultilang}>
                VieNeu-TTS 48kHz (v8 Mặc định)
                {isMultilang ? " (Chỉ Tiếng Việt)" : ""}
              </option>
              <option value="v8_dynamic" disabled={isMultilang}>
                VieNeu Dynamic (12 diễn viên)
                {isMultilang ? " (Chỉ Tiếng Việt)" : ""}
              </option>
              <option value="v9_omnivoice" disabled={isMultilang}>
                OmniVoice 24kHz (v9)
                {isMultilang ? " (Chỉ Tiếng Việt)" : ""}
              </option>
              <option value="v10_qwen3" disabled={!isMultilang}>
                Qwen3-TTS 24kHz (v10 Đa ngôn ngữ)
                {!isMultilang ? " (Ngoài Tiếng Việt)" : ""}
              </option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Nguồn GPU xử lý
            </label>
            <select
              value={gpuBackend}
              onChange={(e) => setGpuBackend(e.target.value as GpuBackend)}
              className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
            >
              <option value="auto">Tự động (Ưu tiên PC, tắt thì Colab)</option>
              <option value="local_pc">PC Local (GTX 1080)</option>
              <option value="colab">Google Colab</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Chế độ đọc
            </label>
            <select
              value={narrationMode}
              onChange={(e) =>
                setNarrationMode(e.target.value as NarrationMode)
              }
              className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
            >
              <option value="dual">2 giọng (Nam / Nữ)</option>
              <option value="single">1 giọng toàn phim</option>
              <option value="cast">Lồng tiếng đa vai (SDH + Bible)</option>
              <option value="clone_cast" disabled={isMultilang}>
                Clone giọng chính (Whisper v3 + Pyannote)
                {isMultilang ? " (Chỉ Tiếng Việt)" : ""}
              </option>
            </select>
          </div>

          {narrationMode === "clone_cast" && (
            <>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Ngưỡng clone giọng chính
                </label>
                <select
                  value={cloneMinLines}
                  onChange={(e) => setCloneMinLines(Number(e.target.value))}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                >
                  <option value={8}>Từ 8 câu trở lên (nhiều vai)</option>
                  <option value={12}>Từ 12 câu trở lên (Mặc định)</option>
                  <option value={15}>Từ 15 câu trở lên (vai thật chính)</option>
                  <option value={20}>Từ 20 câu trở lên (rất ít vai)</option>
                </select>
                <p className="mt-1 text-[11px] text-slate-400">
                  Vai ít thoại hơn tự động giữ giọng preset sẵn của VieNeu.
                </p>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Số vai clone tối đa / tập
                </label>
                <select
                  value={cloneMaxActors}
                  onChange={(e) => setCloneMaxActors(Number(e.target.value))}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                >
                  <option value={3}>Tối đa 3 vai chính</option>
                  <option value={6}>Tối đa 6 vai (Mặc định)</option>
                  <option value={8}>Tối đa 8 vai</option>
                  <option value={10}>Tối đa 10 vai</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Độ ổn định phát âm clone
                </label>
                <select
                  value={cloneTemperature}
                  onChange={(e) => setCloneTemperature(Number(e.target.value))}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                >
                  <option value={0.65}>0.65 (Rõ chữ nhất)</option>
                  <option value={0.7}>0.70 (Cân bằng - Mặc định)</option>
                  <option value={0.78}>0.78 (Biểu cảm hơn)</option>
                </select>
              </div>
            </>
          )}

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Định dạng âm thanh
            </label>
            <select
              value={audioFormat}
              onChange={(e) =>
                setAudioFormat(e.target.value as AudioOutputFormat)
              }
              className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
            >
              <option value="eac3_51">Dolby 5.1 (Center Ducking)</option>
              <option value="aac_20">Stereo 2.0 (AAC)</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Pipeline xử lý
            </label>
            <select
              value={forcePipeline}
              onChange={(e) =>
                setForcePipeline(
                  e.target.value as "auto" | "colab_full" | "local_mux"
                )
              }
              className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
            >
              <option value="auto">Tự động (Tối ưu)</option>
              <option value="local_mux">Local Mux (Kéo FLAC về ghép)</option>
              <option value="colab_full">Colab Full</option>
            </select>
          </div>
        </div>

        {isMultilang && (
          <p className="text-xs text-slate-400">
            Qwen3-TTS hỗ trợ 10 ngôn ngữ chuẩn, tự động giữ 5.1 Center Ducking
            và gắn metadata {currentLang.iso3}.
          </p>
        )}

        <div className="grid gap-4 sm:grid-cols-3">
          {narrationMode === "dual" && (
            <>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Giọng Nam
                </label>
                <select
                  value={narratorMale}
                  onChange={(e) => setNarratorMale(e.target.value)}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                >
                  {maleVoices.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name} ({v.id})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Giọng Nữ
                </label>
                <select
                  value={narratorFemale}
                  onChange={(e) => setNarratorFemale(e.target.value)}
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                >
                  {femaleVoices.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name} ({v.id})
                    </option>
                  ))}
                </select>
              </div>
            </>
          )}

          {narrationMode === "single" && (
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Giọng đọc chính
              </label>
              <select
                value={narratorSingle}
                onChange={(e) => setNarratorSingle(e.target.value)}
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              >
                {allEngineVoices.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.name} ({v.id})
                  </option>
                ))}
              </select>
            </div>
          )}

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Âm lượng nền khi đọc ({Math.round(duckingVolume * 100)}%)
            </label>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={duckingVolume}
              onChange={(e) => setDuckingVolume(Number(e.target.value))}
              className="mt-2 w-full accent-indigo-500"
            />
          </div>

          {(narrationMode === "cast" || narrationMode === "clone_cast") && (
            <label className="flex cursor-pointer items-center gap-2 self-end pb-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={saveCastToSeries}
                onChange={(e) => setSaveCastToSeries(e.target.checked)}
                className="rounded accent-indigo-500"
              />
              Lưu phân vai vào bộ nhớ Series
            </label>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-end gap-3 border-t border-slate-800 pt-4">
          {batchEpisodes.size > 0 && (
            <button
              type="button"
              disabled={submitting}
              onClick={handleStartBatch}
              className="inline-flex items-center gap-2 rounded-xl border border-violet-500/40 bg-violet-600/20 px-5 py-2.5 text-sm font-semibold text-violet-200 hover:bg-violet-600/30 disabled:opacity-50"
            >
              <CheckSquare className="h-4 w-4" />
              Chạy loạt {batchEpisodes.size} tập đã chọn
            </button>
          )}
          <button
            type="button"
            disabled={submitting}
            onClick={handleStartJob}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-6 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-500/20 hover:bg-indigo-500 disabled:opacity-50"
          >
            {submitting ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4" />
            )}
            Bắt đầu Tạo Thuyết Minh
          </button>
        </div>
      </section>
    </div>
  );
};
