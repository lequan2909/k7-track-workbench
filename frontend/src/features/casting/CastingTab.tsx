import React, { useEffect, useState } from "react";
import {
  Lock,
  Play,
  Plus,
  RefreshCw,
  Save,
  Search,
  Sparkles,
  Trash2,
  Unlock,
  Users,
} from "lucide-react";
import { api } from "../../api/client";
import type { GlobalAudioTrack } from "../../components/AudioPlayerBar";
import { useToast } from "../../components/Toast";
import type {
  AgeGroup,
  CharactersResponse,
  EngineKey,
  Gender,
  JobCreateRequest,
  SeriesCast,
  SeriesCastListItem,
  SeriesCharacter,
  VoiceOption,
} from "../../types/api";

interface CastingTabProps {
  draftRequest: JobCreateRequest | null;
  onApplySpeakerMap: (
    speakerMap: Record<string, string>,
    sdhUrl: string,
    overrides: Record<number, string>
  ) => void;
  onPlayAudio: (track: GlobalAudioTrack) => void;
}

export const CastingTab: React.FC<CastingTabProps> = ({
  draftRequest,
  onApplySpeakerMap,
  onPlayAudio,
}) => {
  const { notify } = useToast();
  const [subMode, setSubMode] = useState<"series" | "sdh">(
    draftRequest ? "sdh" : "series"
  );
  const [engine, setEngine] = useState<EngineKey>("v8");

  // Series cast state
  const [seriesList, setSeriesList] = useState<SeriesCastListItem[]>([]);
  const [voices, setVoices] = useState<VoiceOption[]>([]);
  const [selectedSeriesId, setSelectedSeriesId] = useState<string>("");
  const [currentCast, setCurrentCast] = useState<SeriesCast | null>(null);
  const [newSeriesId, setNewSeriesId] = useState("");
  const [newSeriesTitle, setNewSeriesTitle] = useState("");
  const [loadingSeries, setLoadingSeries] = useState(false);
  const [savingSeries, setSavingSeries] = useState(false);

  // SDH extractor state
  const [sdhTitle, setSdhTitle] = useState(draftRequest?.title || "");
  const [sdhStremioId, setSdhStremioId] = useState(
    draftRequest?.stremio_id || ""
  );
  const [sdhUrl, setSdhUrl] = useState(draftRequest?.sdh_subtitle_url || "");
  const [sdhResult, setSdhResult] = useState<CharactersResponse | null>(null);
  const [speakerMap, setSpeakerMap] = useState<Record<string, string>>(
    draftRequest?.speaker_map || {}
  );
  const [sdhOverrides, setSdhOverrides] = useState<Record<number, string>>(
    draftRequest?.sdh_speaker_overrides || {}
  );
  const [charFilter, setCharFilter] = useState("");
  const [minLines, setMinLines] = useState(1);
  const [extracting, setExtracting] = useState(false);
  const [guessing, setGuessing] = useState(false);

  useEffect(() => {
    if (draftRequest) {
      setSdhTitle(draftRequest.title);
      setSdhStremioId(draftRequest.stremio_id);
      setSdhUrl(draftRequest.sdh_subtitle_url || "");
      setSpeakerMap(draftRequest.speaker_map || {});
      setSdhOverrides(draftRequest.sdh_speaker_overrides || {});
      setEngine(
        draftRequest.worker_version === "v9_omnivoice" ? "v9" : "v8"
      );
    }
  }, [draftRequest]);

  const loadSeriesList = async (eng: EngineKey = engine) => {
    setLoadingSeries(true);
    try {
      const res = await api.listSeriesCast(eng);
      setSeriesList(res.series);
      setVoices(res.voices);
      if (res.series.length > 0 && !selectedSeriesId) {
        selectSeries(res.series[0].series_id, eng);
      }
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Không tải được bộ nhớ giọng.",
        "error"
      );
    } finally {
      setLoadingSeries(false);
    }
  };

  useEffect(() => {
    loadSeriesList(engine);
  }, [engine]);

  const selectSeries = async (seriesId: string, eng: EngineKey = engine) => {
    setSelectedSeriesId(seriesId);
    try {
      const res = await api.getSeriesCast(seriesId, eng);
      setCurrentCast(res.cast);
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Không tải được chi tiết phim.",
        "error"
      );
    }
  };

  const handleSaveSeriesCast = async () => {
    if (!currentCast) return;
    setSavingSeries(true);
    try {
      const res = await api.saveSeriesCast(
        currentCast.series_id,
        {
          title: currentCast.title,
          characters: currentCast.characters,
        },
        engine
      );
      setCurrentCast(res.cast);
      notify("Đã lưu bộ nhớ giọng cho bộ phim!", "success");
      await loadSeriesList(engine);
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Lỗi lưu bộ nhớ giọng.",
        "error"
      );
    } finally {
      setSavingSeries(false);
    }
  };

  const handleCreateSeries = async (e: React.FormEvent) => {
    e.preventDefault();
    const sid = newSeriesId.trim();
    if (!/^tt\d{5,10}$/.test(sid)) {
      notify("Mã IMDb phải có dạng tt + 5-10 chữ số (vd: tt0417299).", "error");
      return;
    }
    setCurrentCast({
      series_id: sid,
      title: newSeriesTitle.trim() || sid,
      characters: [],
    });
    setSelectedSeriesId(sid);
    setNewSeriesId("");
    setNewSeriesTitle("");
  };

  const handleDeleteSeries = async (seriesId: string) => {
    if (!window.confirm(`Xóa toàn bộ bộ nhớ giọng của ${seriesId}?`)) return;
    try {
      await api.deleteSeriesCast(seriesId, engine);
      notify("Đã xóa bộ nhớ phim.", "success");
      setCurrentCast(null);
      setSelectedSeriesId("");
      await loadSeriesList(engine);
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi xóa bộ nhớ.", "error");
    }
  };

  const updateChar = (idx: number, patch: Partial<SeriesCharacter>) => {
    if (!currentCast) return;
    const next = [...currentCast.characters];
    next[idx] = { ...next[idx], ...patch };
    setCurrentCast({ ...currentCast, characters: next });
  };

  const addChar = () => {
    if (!currentCast) return;
    const defaultVoice = voices[0]?.id || (engine === "v8" ? "Hải Đăng" : "enceladus");
    setCurrentCast({
      ...currentCast,
      characters: [
        ...currentCast.characters,
        {
          name: "Nhân vật mới",
          aliases: [],
          gender: "male",
          age_group: "adult",
          voice_id: defaultVoice,
          locked: true,
          lines_total: 0,
          episodes: [],
        },
      ],
    });
  };

  const handleExtractSdh = async () => {
    const req: JobCreateRequest = draftRequest
      ? {
          ...draftRequest,
          title: sdhTitle || draftRequest.title,
          stremio_id: sdhStremioId || draftRequest.stremio_id,
          sdh_subtitle_url: sdhUrl,
          worker_version: engine === "v9" ? "v9_omnivoice" : "v8_vieneu",
        }
      : {
          stremio_type: "series",
          stremio_id: sdhStremioId.trim() || "tt0000000",
          title: sdhTitle.trim() || "Phim",
          video_url: "",
          sdh_subtitle_url: sdhUrl.trim(),
          worker_version: engine === "v9" ? "v9_omnivoice" : "v8_vieneu",
        };
    setExtracting(true);
    try {
      const res = await api.extractCharacters(req);
      setSdhResult(res);
      const nextMap: Record<string, string> = { ...speakerMap };
      for (const ch of res.characters) {
        if (!nextMap[ch.name] && ch.voice) {
          nextMap[ch.name] = ch.voice;
        }
      }
      setSpeakerMap(nextMap);
      if (res.sdh_url && !sdhUrl) setSdhUrl(res.sdh_url);
      notify(
        `Đã lọc ${res.characters.length} nhân vật từ ${res.sdh_label}.`,
        "success"
      );
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Không lọc được nhân vật SDH.",
        "error"
      );
    } finally {
      setExtracting(false);
    }
  };

  const handleGuessSpeakers = async () => {
    if (!sdhUrl.trim()) {
      notify("Cần có URL bản SDH trước khi đoán người nói.", "error");
      return;
    }
    setGuessing(true);
    try {
      const req: JobCreateRequest = {
        ...(draftRequest || {
          stremio_type: "series",
          stremio_id: sdhStremioId || "tt0000000",
          title: sdhTitle || "Phim",
          video_url: "",
        }),
        sdh_subtitle_url: sdhUrl.trim(),
      };
      const res = await api.guessSpeakers(req);
      const nextOverrides: Record<number, string> = { ...sdhOverrides };
      let applied = 0;
      for (const [idxStr, g] of Object.entries(res.guesses)) {
        if (g.confidence >= res.confident_threshold && g.speaker) {
          nextOverrides[Number(idxStr)] = g.speaker;
          applied += 1;
        }
      }
      setSdhOverrides(nextOverrides);
      notify(`Gemini đã đoán được ${applied} câu thoại ẩn danh.`, "success");
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi đoán người nói.", "error");
    } finally {
      setGuessing(false);
    }
  };

  const filteredSdhChars = (sdhResult?.characters || []).filter((c) => {
    if (c.lines < minLines) return false;
    if (
      charFilter.trim() &&
      !c.name.toLowerCase().includes(charFilter.trim().toLowerCase())
    )
      return false;
    return true;
  });

  const sdhVoiceOptions = sdhResult?.voices?.length ? sdhResult.voices : voices;

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-bold text-white">
            <Users className="h-5 w-5 text-indigo-400" />
            Phân vai thủ công & Bộ nhớ Series
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Lọc nhân vật từ phụ đề SDH, gán giọng cố định và quản lý bộ nhớ
            giọng xuyên suốt các tập phim.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <div className="flex rounded-xl border border-slate-800 bg-slate-900 p-1 text-xs">
            <button
              type="button"
              onClick={() => setEngine("v8")}
              className={`rounded-lg px-3 py-1.5 font-semibold ${
                engine === "v8"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              Engine v8
            </button>
            <button
              type="button"
              onClick={() => setEngine("v9")}
              className={`rounded-lg px-3 py-1.5 font-semibold ${
                engine === "v9"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              Engine v9
            </button>
          </div>
        </div>
      </div>

      <div className="flex gap-2 border-b border-slate-800 pb-3">
        <button
          type="button"
          onClick={() => setSubMode("series")}
          className={`rounded-xl px-4 py-2 text-sm font-medium ${
            subMode === "series"
              ? "bg-indigo-600 text-white"
              : "bg-slate-900 text-slate-300 hover:bg-slate-800"
          }`}
        >
          Bộ nhớ giọng theo Series ({seriesList.length})
        </button>
        <button
          type="button"
          onClick={() => setSubMode("sdh")}
          className={`rounded-xl px-4 py-2 text-sm font-medium ${
            subMode === "sdh"
              ? "bg-indigo-600 text-white"
              : "bg-slate-900 text-slate-300 hover:bg-slate-800"
          }`}
        >
          Lọc nhân vật SDH cho phim hiện tại
        </button>
      </div>

      {subMode === "series" ? (
        <div className="grid gap-6 lg:grid-cols-3">
          {/* Left: Series List */}
          <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-white">
                Danh sách Series
              </h2>
              <button
                type="button"
                onClick={() => loadSeriesList(engine)}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${loadingSeries ? "animate-spin" : ""}`}
                />
              </button>
            </div>

            <form onSubmit={handleCreateSeries} className="space-y-2">
              <input
                type="text"
                value={newSeriesId}
                onChange={(e) => setNewSeriesId(e.target.value)}
                placeholder="Mã IMDb mới (vd: tt0417299)"
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-1.5 text-xs text-white"
              />
              <div className="flex gap-2">
                <input
                  type="text"
                  value={newSeriesTitle}
                  onChange={(e) => setNewSeriesTitle(e.target.value)}
                  placeholder="Tên phim"
                  className="flex-1 rounded-xl border border-slate-800 bg-slate-950 px-3 py-1.5 text-xs text-white"
                />
                <button
                  type="submit"
                  className="rounded-xl bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
                >
                  <Plus className="h-3.5 w-3.5" />
                </button>
              </div>
            </form>

            <div className="max-h-[420px] space-y-1.5 overflow-y-auto">
              {seriesList.length === 0 ? (
                <div className="py-8 text-center text-xs text-slate-500">
                  Chưa có bộ nhớ giọng nào cho engine {engine}.
                </div>
              ) : (
                seriesList.map((s) => (
                  <div
                    key={s.series_id}
                    className={`flex items-center justify-between rounded-xl border px-3 py-2.5 text-xs transition-colors ${
                      selectedSeriesId === s.series_id
                        ? "border-indigo-500/40 bg-indigo-500/15 text-white"
                        : "border-slate-800/80 bg-slate-950/60 text-slate-300 hover:bg-slate-800"
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => selectSeries(s.series_id, engine)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <div className="truncate font-semibold">
                        {s.title || s.series_id}
                      </div>
                      <div className="mt-0.5 text-[11px] text-slate-400">
                        {s.series_id} • {s.count} nhân vật
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDeleteSeries(s.series_id)}
                      className="ml-2 rounded p-1 text-slate-500 hover:bg-rose-500/15 hover:text-rose-300"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>

          {/* Right: Characters Editor */}
          <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5 lg:col-span-2">
            {!currentCast ? (
              <div className="py-20 text-center text-sm text-slate-500">
                Chọn một bộ phim bên trái hoặc tạo mã IMDb mới để chỉnh sửa
                giọng nhân vật.
              </div>
            ) : (
              <>
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="text-base font-bold text-white">
                      {currentCast.title || currentCast.series_id}
                    </div>
                    <div className="font-mono text-xs text-slate-400">
                      {currentCast.series_id} ({engine})
                    </div>
                  </div>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={addChar}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
                    >
                      <Plus className="h-3.5 w-3.5" />
                      Thêm nhân vật
                    </button>
                    <button
                      type="button"
                      disabled={savingSeries}
                      onClick={handleSaveSeriesCast}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
                    >
                      <Save className="h-3.5 w-3.5" />
                      {savingSeries ? "Đang lưu..." : "Lưu bộ nhớ"}
                    </button>
                  </div>
                </div>

                <div className="space-y-2.5">
                  {currentCast.characters.map((ch, idx) => (
                    <div
                      key={idx}
                      className="grid gap-2.5 rounded-xl border border-slate-800 bg-slate-950/70 p-3 sm:grid-cols-12 sm:items-center"
                    >
                      <div className="sm:col-span-3">
                        <input
                          type="text"
                          value={ch.name}
                          onChange={(e) =>
                            updateChar(idx, { name: e.target.value })
                          }
                          className="w-full rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-white"
                        />
                        {ch.lines_total > 0 && (
                          <div className="mt-0.5 text-[10px] text-slate-500">
                            {ch.lines_total} câu • {ch.episodes.join(", ")}
                          </div>
                        )}
                      </div>

                      <div className="sm:col-span-2">
                        <select
                          value={ch.gender}
                          onChange={(e) =>
                            updateChar(idx, {
                              gender: e.target.value as Gender,
                            })
                          }
                          className="w-full rounded-lg border border-slate-800 bg-slate-900 px-2 py-1.5 text-xs text-white"
                        >
                          <option value="male">Nam</option>
                          <option value="female">Nữ</option>
                        </select>
                      </div>

                      <div className="sm:col-span-2">
                        <select
                          value={ch.age_group}
                          onChange={(e) =>
                            updateChar(idx, {
                              age_group: e.target.value as AgeGroup,
                            })
                          }
                          className="w-full rounded-lg border border-slate-800 bg-slate-900 px-2 py-1.5 text-xs text-white"
                        >
                          <option value="child">Trẻ em</option>
                          <option value="teen">Thiếu niên</option>
                          <option value="adult">Trưởng thành</option>
                          <option value="elder">Cao tuổi</option>
                        </select>
                      </div>

                      <div className="flex items-center gap-1.5 sm:col-span-4">
                        <select
                          value={ch.voice_id}
                          onChange={(e) =>
                            updateChar(idx, {
                              voice_id: e.target.value,
                              locked: true,
                            })
                          }
                          className="min-w-0 flex-1 rounded-lg border border-slate-800 bg-slate-900 px-2 py-1.5 text-xs text-white"
                        >
                          {voices.map((v) => (
                            <option key={v.id} value={v.id}>
                              {v.name} ({v.gender === "female" ? "Nữ" : "Nam"})
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          onClick={() =>
                            onPlayAudio({
                              url: api.voiceBankClipUrl(
                                ch.voice_id,
                                "normal",
                                engine
                              ),
                              title: ch.voice_id,
                              subtitle: ch.name,
                            })
                          }
                          className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-indigo-400 hover:bg-slate-800"
                          title="Nghe thử giọng"
                        >
                          <Play className="h-3.5 w-3.5" />
                        </button>
                      </div>

                      <div className="flex items-center justify-end gap-1 sm:col-span-1">
                        <button
                          type="button"
                          onClick={() =>
                            updateChar(idx, { locked: !ch.locked })
                          }
                          className={`rounded-lg p-1.5 ${
                            ch.locked
                              ? "text-amber-400 hover:bg-amber-500/15"
                              : "text-slate-500 hover:bg-slate-800"
                          }`}
                          title={
                            ch.locked
                              ? "Đã khóa (AI không tự đổi)"
                              : "Chưa khóa"
                          }
                        >
                          {ch.locked ? (
                            <Lock className="h-3.5 w-3.5" />
                          ) : (
                            <Unlock className="h-3.5 w-3.5" />
                          )}
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            setCurrentCast({
                              ...currentCast,
                              characters: currentCast.characters.filter(
                                (_, i) => i !== idx
                              ),
                            })
                          }
                          className="rounded-lg p-1.5 text-slate-500 hover:bg-rose-500/15 hover:text-rose-300"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        </div>
      ) : (
        <div className="space-y-5 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="grid gap-3 sm:grid-cols-3">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Tên phim / tập
              </label>
              <input
                type="text"
                value={sdhTitle}
                onChange={(e) => setSdhTitle(e.target.value)}
                placeholder="Avatar: The Last Airbender"
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Stremio ID (tt...:s:e)
              </label>
              <input
                type="text"
                value={sdhStremioId}
                onChange={(e) => setSdhStremioId(e.target.value)}
                placeholder="tt0417299:1:1"
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                URL phụ đề SDH (bỏ trống để tự tìm)
              </label>
              <input
                type="text"
                value={sdhUrl}
                onChange={(e) => setSdhUrl(e.target.value)}
                placeholder="https://..."
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={extracting}
              onClick={handleExtractSdh}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              <Search className="h-3.5 w-3.5" />
              {extracting ? "Đang quét SDH..." : "Quét & Lọc nhân vật SDH"}
            </button>
            {sdhResult && (
              <>
                <button
                  type="button"
                  disabled={guessing}
                  onClick={handleGuessSpeakers}
                  className="inline-flex items-center gap-2 rounded-xl border border-violet-500/40 bg-violet-500/15 px-4 py-2 text-xs font-semibold text-violet-200 hover:bg-violet-500/25 disabled:opacity-50"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  {guessing
                    ? "Gemini đang đoán..."
                    : `Gemini đoán câu ẩn danh (${sdhResult.unnamed_lines})`}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onApplySpeakerMap(speakerMap, sdhUrl, sdhOverrides);
                    notify("Đã áp dụng bảng phân vai sang tab Làm phim.", "success");
                  }}
                  className="ml-auto inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
                >
                  Áp dụng vào Làm phim
                </button>
              </>
            )}
          </div>

          {sdhResult && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-950/60 px-4 py-2.5 text-xs text-slate-300">
                <span>
                  Nguồn SDH: <strong className="text-white">{sdhResult.sdh_label}</strong> •{" "}
                  {sdhResult.total_lines} câu ({sdhResult.named_lines} có tên,{" "}
                  {sdhResult.unnamed_lines} ẩn danh)
                </span>
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    value={charFilter}
                    onChange={(e) => setCharFilter(e.target.value)}
                    placeholder="Lọc tên nhân vật..."
                    className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1 text-xs text-white"
                  />
                  <label className="flex items-center gap-1">
                    Tối thiểu:
                    <input
                      type="number"
                      min={1}
                      value={minLines}
                      onChange={(e) =>
                        setMinLines(Math.max(1, Number(e.target.value)))
                      }
                      className="w-14 rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 text-xs text-white"
                    />
                    câu
                  </label>
                </div>
              </div>

              <div className="grid gap-2.5 sm:grid-cols-2">
                {filteredSdhChars.map((ch) => (
                  <div
                    key={ch.name}
                    className="flex items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 p-3"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5">
                        <span className="truncate text-sm font-semibold text-white">
                          {ch.name}
                        </span>
                        {ch.remembered && (
                          <span className="rounded-full bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">
                            Đã nhớ
                          </span>
                        )}
                      </div>
                      <div className="text-xs text-slate-400">
                        {ch.lines} câu • {ch.gender || "chưa rõ"}
                      </div>
                    </div>

                    <div className="flex items-center gap-1.5">
                      <select
                        value={speakerMap[ch.name] ?? ch.voice ?? ""}
                        onChange={(e) =>
                          setSpeakerMap((prev) => ({
                            ...prev,
                            [ch.name]: e.target.value,
                          }))
                        }
                        className="w-40 rounded-lg border border-slate-800 bg-slate-900 px-2 py-1.5 text-xs text-white"
                      >
                        <option value="">Tự động (AI)</option>
                        {sdhVoiceOptions.map((v) => (
                          <option key={v.id} value={v.id}>
                            {v.name} ({v.gender === "female" ? "Nữ" : "Nam"})
                          </option>
                        ))}
                      </select>
                      {(speakerMap[ch.name] || ch.voice) && (
                        <button
                          type="button"
                          onClick={() =>
                            onPlayAudio({
                              url: api.voiceBankClipUrl(
                                speakerMap[ch.name] || ch.voice,
                                "normal",
                                engine
                              ),
                              title: speakerMap[ch.name] || ch.voice,
                              subtitle: ch.name,
                            })
                          }
                          className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-indigo-400 hover:bg-slate-800"
                        >
                          <Play className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
