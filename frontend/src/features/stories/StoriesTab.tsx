import React, { useEffect, useMemo, useState } from "react";
import {
  BookOpen,
  Download,
  FileUp,
  Image as ImageIcon,
  Loader2,
  Music,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Save,
  Sparkles,
  Trash2,
  Wand2,
} from "lucide-react";
import { api } from "../../api/client";
import type { GlobalAudioTrack } from "../../components/AudioPlayerBar";
import { useToast } from "../../components/Toast";
import type {
  Story,
  StoryBrief,
  StoryListItem,
  StoryOptionsResponse,
} from "../../types/api";
import { formatDuration } from "../../utils/format";

interface StoriesTabProps {
  onPlayAudio: (track: GlobalAudioTrack) => void;
  onJobStarted: () => void;
}

export const StoriesTab: React.FC<StoriesTabProps> = ({
  onPlayAudio,
  onJobStarted,
}) => {
  const { notify } = useToast();
  const [stories, setStories] = useState<StoryListItem[]>([]);
  const [options, setOptions] = useState<StoryOptionsResponse | null>(null);
  const [selectedId, setSelectedId] = useState<string>("");
  const [story, setStory] = useState<Story | null>(null);
  const [clips, setClips] = useState<Record<string, boolean>>({});
  const [scripting, setScripting] = useState<{
    done: number;
    total: number;
    message: string;
  } | null>(null);

  const [chapterFilter, setChapterFilter] = useState<number | "all">("all");
  const [subPanel, setSubPanel] = useState<
    "lines" | "characters" | "settings"
  >("lines");
  const [saving, setSaving] = useState(false);
  const [rendering, setRendering] = useState(false);

  // Create story modal
  const [showCreate, setShowCreate] = useState(false);
  const [newTitle, setNewTitle] = useState("");
  const [newMode, setNewMode] = useState<"quick" | "tagged" | "llm" | "podcast">(
    "quick"
  );
  const [newMinutes, setNewMinutes] = useState(5);
  const [newText, setNewText] = useState("");
  const [creating, setCreating] = useState(false);

  // AI Generate Story modal
  const [showAiGen, setShowAiGen] = useState(false);
  const [brief, setBrief] = useState<StoryBrief>({
    premise: "",
    genre: "Phiêu lưu",
    audience: "người lớn",
    minutes: 5,
    num_characters: 3,
    style: "Giàu hình ảnh, lôi cuốn",
    moral: "",
    chapters: 1,
  });
  const [generating, setGenerating] = useState(false);

  const loadList = async () => {
    try {
      const [listRes, optRes] = await Promise.all([
        api.listStories(),
        options ? Promise.resolve(options) : api.getStoryOptions(),
      ]);
      setStories(listRes.stories);
      setOptions(optRes);
      if (listRes.stories.length > 0 && !selectedId) {
        loadStory(listRes.stories[0].id);
      }
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Không tải được danh sách truyện.",
        "error"
      );
    }
  };

  const loadStory = async (id: string) => {
    setSelectedId(id);
    try {
      const res = await api.getStory(id);
      setStory(res.story);
      setClips(res.clips);
      setScripting(res.scripting ?? null);
      setChapterFilter("all");
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Không tải được truyện.",
        "error"
      );
    }
  };

  useEffect(() => {
    loadList();
  }, []);

  // Poll while LLM scripting is active
  useEffect(() => {
    if (!scripting || !selectedId) return;
    const timer = setInterval(() => {
      loadStory(selectedId).catch(() => {});
    }, 2500);
    return () => clearInterval(timer);
  }, [scripting, selectedId]);

  const handleExtractFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await api.extractStoryFile(fd);
      setNewText(res.text);
      if (!newTitle.trim()) {
        setNewTitle(file.name.replace(/\.[^.]+$/, ""));
      }
      notify("Đã trích xuất nội dung từ file.", "success");
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi đọc file.", "error");
    }
  };

  const handleAiGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!brief.premise.trim()) return;
    setGenerating(true);
    try {
      const res = await api.generateStoryWithAi(brief);
      setNewTitle(res.title);
      setNewText(res.text);
      setShowAiGen(false);
      setShowCreate(true);
      notify("AI đã sáng tác xong kịch bản truyện!", "success");
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Lỗi sáng tác truyện.",
        "error"
      );
    } finally {
      setGenerating(false);
    }
  };

  const handleCreateStory = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newText.trim()) return;
    setCreating(true);
    try {
      const res = await api.createStory({
        title: newTitle.trim() || "Truyện mới",
        mode: newMode,
        text: newText,
        podcast_minutes: newMinutes,
      });
      setShowCreate(false);
      setNewTitle("");
      setNewText("");
      await loadList();
      await loadStory(res.story.id);
      if (res.job) onJobStarted();
      notify("Đã tạo truyện mới!", "success");
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi tạo truyện.", "error");
    } finally {
      setCreating(false);
    }
  };

  const handleSave = async () => {
    if (!story) return;
    setSaving(true);
    try {
      const res = await api.updateStory(story.id, {
        title: story.title,
        chapters: story.chapters,
        characters: story.characters,
        lines: story.lines,
        settings: story.settings,
      });
      setStory(res.story);
      setClips(res.clips);
      notify("Đã lưu kịch bản truyện.", "success");
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi lưu truyện.", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleRender = async (force = false) => {
    if (!story) return;
    setRendering(true);
    try {
      await api.renderStory(story.id, force);
      onJobStarted();
      notify("Đã gửi job tổng hợp Audio lên Colab GPU!", "success");
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Lỗi bắt đầu render truyện.",
        "error"
      );
    } finally {
      setRendering(false);
    }
  };

  const handleRereadLine = async (lineId: number) => {
    if (!story) return;
    try {
      const res = await api.rereadStoryLines(story.id, [lineId]);
      setClips(res.clips);
      notify("Đã xóa clip cũ, bấm Tạo Audio để đọc lại câu này.", "info");
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi đánh dấu đọc lại.", "error");
    }
  };

  const handleDeleteStory = async (id: string, title: string) => {
    if (!window.confirm(`Xóa truyện "${title}"?`)) return;
    try {
      await api.deleteStory(id);
      notify("Đã xóa truyện.", "success");
      if (selectedId === id) {
        setSelectedId("");
        setStory(null);
      }
      await loadList();
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi xóa truyện.", "error");
    }
  };

  const activeVoices = useMemo(() => {
    if (!options || !story) return [];
    return story.settings.tts_engine === "vieneu_48k"
      ? options.v8_voices
      : options.voices;
  }, [options, story]);

  const visibleLines = useMemo(() => {
    if (!story) return [];
    if (chapterFilter === "all") return story.lines;
    return story.lines.filter((l) => l.chapter === chapterFilter);
  }, [story, chapterFilter]);

  return (
    <div className="mx-auto max-w-7xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-bold text-white">
            <BookOpen className="h-5 w-5 text-indigo-400" />
            Phòng thu truyện nói & Podcast
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Chuyển thể truyện chữ thành sách nói đa giọng, chỉnh sửa cảm xúc
            từng câu thoại và xuất MP3/M4B/FLAC.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setShowAiGen(true)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-violet-500/40 bg-violet-500/15 px-3.5 py-2 text-xs font-semibold text-violet-200 hover:bg-violet-500/25"
          >
            <Wand2 className="h-3.5 w-3.5" />
            AI Sáng tác
          </button>
          <button
            type="button"
            onClick={() => setShowCreate(true)}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
          >
            <Plus className="h-3.5 w-3.5" />
            Tạo truyện mới
          </button>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left: Story List */}
        <div className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 lg:col-span-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold tracking-wider text-slate-400 uppercase">
              Thư viện truyện ({stories.length})
            </span>
            <button
              type="button"
              onClick={loadList}
              className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>
          <div className="max-h-[600px] space-y-2 overflow-y-auto">
            {stories.length === 0 ? (
              <div className="py-10 text-center text-xs text-slate-500">
                Chưa có truyện nào.
              </div>
            ) : (
              stories.map((st) => (
                <div
                  key={st.id}
                  className={`flex items-center justify-between rounded-xl border px-3 py-2.5 text-xs transition-colors ${
                    selectedId === st.id
                      ? "border-indigo-500/40 bg-indigo-500/15 text-white"
                      : "border-slate-800 bg-slate-950/60 text-slate-300 hover:bg-slate-800"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => loadStory(st.id)}
                    className="min-w-0 flex-1 text-left"
                  >
                    <div className="truncate font-semibold">{st.title}</div>
                    <div className="mt-0.5 text-[11px] text-slate-400">
                      {st.kind} •{" "}
                      {st.duration_sec > 0
                        ? formatDuration(st.duration_sec)
                        : `${st.lines_count ?? 0} câu`}
                    </div>
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDeleteStory(st.id, st.title)}
                    className="ml-2 rounded p-1 text-slate-500 hover:bg-rose-500/15 hover:text-rose-300"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Right: Story Editor */}
        <div className="space-y-4 lg:col-span-9">
          {!story ? (
            <div className="rounded-2xl border border-dashed border-slate-800 bg-slate-900/30 py-24 text-center text-sm text-slate-500">
              Chọn một truyện bên trái hoặc bấm "Tạo truyện mới" để bắt đầu.
            </div>
          ) : (
            <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              {/* Header */}
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800 pb-4">
                <div className="min-w-0 flex-1">
                  <input
                    type="text"
                    value={story.title}
                    onChange={(e) =>
                      setStory({ ...story, title: e.target.value })
                    }
                    className="w-full bg-transparent text-lg font-bold text-white outline-none focus:underline"
                  />
                  <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-400">
                    <span>{story.lines.length} câu thoại</span>
                    <span>•</span>
                    <span>{story.characters.length} nhân vật</span>
                    {story.duration_sec > 0 && (
                      <>
                        <span>•</span>
                        <span>{formatDuration(story.duration_sec)}</span>
                      </>
                    )}
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <label className="inline-flex cursor-pointer items-center gap-1 rounded-xl border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-700">
                    <ImageIcon className="h-3.5 w-3.5" />
                    Ảnh bìa
                    <input
                      type="file"
                      accept=".jpg,.jpeg,.png,.webp"
                      className="hidden"
                      onChange={async (e) => {
                        const f = e.target.files?.[0];
                        if (!f) return;
                        const fd = new FormData();
                        fd.append("file", f);
                        try {
                          await api.uploadStoryCover(story.id, fd);
                          notify("Đã cập nhật ảnh bìa.", "success");
                          loadStory(story.id);
                        } catch (err) {
                          notify(
                            err instanceof Error ? err.message : "Lỗi ảnh bìa.",
                            "error"
                          );
                        }
                      }}
                    />
                  </label>

                  <label className="inline-flex cursor-pointer items-center gap-1 rounded-xl border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-700">
                    <Music className="h-3.5 w-3.5" />
                    {story.has_bgm ? "Đổi nhạc nền" : "Nhạc nền"}
                    <input
                      type="file"
                      accept=".mp3,.wav,.flac,.m4a,.ogg"
                      className="hidden"
                      onChange={async (e) => {
                        const f = e.target.files?.[0];
                        if (!f) return;
                        const fd = new FormData();
                        fd.append("file", f);
                        try {
                          await api.uploadStoryBgm(story.id, fd);
                          notify("Đã tải nhạc nền.", "success");
                          loadStory(story.id);
                        } catch (err) {
                          notify(
                            err instanceof Error ? err.message : "Lỗi nhạc nền.",
                            "error"
                          );
                        }
                      }}
                    />
                  </label>

                  <button
                    type="button"
                    disabled={saving}
                    onClick={handleSave}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-500/40 bg-indigo-500/15 px-3.5 py-1.5 text-xs font-semibold text-indigo-200 hover:bg-indigo-500/25 disabled:opacity-50"
                  >
                    <Save className="h-3.5 w-3.5" />
                    {saving ? "Đang lưu..." : "Lưu kịch bản"}
                  </button>

                  <button
                    type="button"
                    disabled={rendering}
                    onClick={() => handleRender(false)}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                  >
                    {rendering ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Sparkles className="h-3.5 w-3.5" />
                    )}
                    Tạo Audio
                  </button>
                </div>
              </div>

              {scripting && (
                <div className="flex items-center gap-3 rounded-xl border border-violet-500/30 bg-violet-950/30 px-4 py-2.5 text-xs text-violet-200">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>
                    Gemini đang phân vai ({scripting.done}/{scripting.total}):{" "}
                    {scripting.message}
                  </span>
                </div>
              )}

              {/* Outputs bar */}
              {Object.keys(story.outputs).length > 0 && (
                <div className="flex flex-wrap items-center gap-2 rounded-xl border border-emerald-500/25 bg-emerald-950/20 px-3.5 py-2.5 text-xs">
                  <span className="font-semibold text-emerald-300">
                    Thành phẩm:
                  </span>
                  {Object.entries(story.outputs).map(([fmt]) => {
                    if (fmt === "mkv") return null;
                    const url = `/api/stories/${encodeURIComponent(story.id)}/files/${encodeURIComponent(fmt)}`;
                    return (
                      <div key={fmt} className="flex items-center gap-1">
                        {fmt !== "srt" && (
                          <button
                            type="button"
                            onClick={() =>
                              onPlayAudio({
                                url,
                                title: `${story.title} (${fmt.toUpperCase()})`,
                                subtitle: "Phòng thu truyện",
                              })
                            }
                            className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-2.5 py-1 font-semibold text-white hover:bg-emerald-500"
                          >
                            <Play className="h-3 w-3" />
                            Nghe {fmt.toUpperCase()}
                          </button>
                        )}
                        <a
                          href={url}
                          download
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2 py-1 text-slate-200 hover:bg-slate-700"
                        >
                          <Download className="h-3 w-3" />
                          {fmt.toUpperCase()}
                        </a>
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Sub-panel tabs */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex gap-1.5">
                  {(
                    [
                      ["lines", `Kịch bản (${story.lines.length})`],
                      ["characters", `Nhân vật (${story.characters.length})`],
                      ["settings", "Cài đặt đọc & Xuất"],
                    ] as const
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setSubPanel(id)}
                      className={`rounded-xl px-3 py-1.5 text-xs font-medium ${
                        subPanel === id
                          ? "bg-indigo-600 text-white"
                          : "bg-slate-950 text-slate-400 hover:text-white"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                {subPanel === "lines" && story.chapters.length > 1 && (
                  <select
                    value={chapterFilter}
                    onChange={(e) =>
                      setChapterFilter(
                        e.target.value === "all" ? "all" : Number(e.target.value)
                      )
                    }
                    className="rounded-xl border border-slate-800 bg-slate-950 px-3 py-1.5 text-xs text-white"
                  >
                    <option value="all">Tất cả chương</option>
                    {story.chapters.map((ch, idx) => (
                      <option key={idx} value={idx}>
                        {ch}
                      </option>
                    ))}
                  </select>
                )}
              </div>

              {/* Lines panel */}
              {subPanel === "lines" && (
                <div className="max-h-[520px] space-y-2.5 overflow-y-auto pr-1">
                  {visibleLines.map((line) => {
                    const hasClip = !!clips[String(line.id)];
                    return (
                      <div
                        key={line.id}
                        className="rounded-xl border border-slate-800 bg-slate-950/70 p-3"
                      >
                        <div className="mb-2 flex flex-wrap items-center gap-2">
                          <span className="font-mono text-[11px] text-slate-500">
                            #{line.id}
                          </span>
                          <select
                            value={line.speaker}
                            onChange={(e) =>
                              setStory({
                                ...story,
                                lines: story.lines.map((l) =>
                                  l.id === line.id
                                    ? { ...l, speaker: e.target.value }
                                    : l
                                ),
                              })
                            }
                            className="rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 text-xs font-medium text-indigo-300"
                          >
                            <option value={options?.narrator || "Người dẫn truyện"}>
                              {options?.narrator || "Người dẫn truyện"}
                            </option>
                            {story.characters.map((c) => (
                              <option key={c.name} value={c.name}>
                                {c.name}
                              </option>
                            ))}
                          </select>

                          <select
                            value={line.emotion}
                            onChange={(e) =>
                              setStory({
                                ...story,
                                lines: story.lines.map((l) =>
                                  l.id === line.id
                                    ? { ...l, emotion: e.target.value }
                                    : l
                                ),
                              })
                            }
                            className="rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 text-xs text-slate-200"
                          >
                            {(options?.emotions || []).map((em) => (
                              <option key={em.id} value={em.id}>
                                {em.label}
                              </option>
                            ))}
                          </select>

                          <select
                            value={line.pace}
                            onChange={(e) =>
                              setStory({
                                ...story,
                                lines: story.lines.map((l) =>
                                  l.id === line.id
                                    ? { ...l, pace: e.target.value }
                                    : l
                                ),
                              })
                            }
                            className="rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 text-xs text-slate-200"
                          >
                            {(options?.paces || ["normal"]).map((p) => (
                              <option key={p} value={p}>
                                {p}
                              </option>
                            ))}
                          </select>

                          <div className="ml-auto flex items-center gap-1.5">
                            {hasClip && (
                              <button
                                type="button"
                                onClick={() =>
                                  onPlayAudio({
                                    url: `/api/stories/${encodeURIComponent(story.id)}/lines/${line.id}/audio?t=${Date.now()}`,
                                    title: `${story.title} - Câu #${line.id}`,
                                    subtitle: line.speaker,
                                  })
                                }
                                className="inline-flex items-center gap-1 rounded-lg bg-indigo-600/20 px-2 py-1 text-[11px] font-medium text-indigo-300 hover:bg-indigo-600/30"
                              >
                                <Play className="h-3 w-3" />
                                Nghe
                              </button>
                            )}
                            {hasClip && (
                              <button
                                type="button"
                                onClick={() => handleRereadLine(line.id)}
                                className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-900 px-2 py-1 text-[11px] text-slate-400 hover:text-amber-300"
                                title="Đọc lại câu này"
                              >
                                <RotateCcw className="h-3 w-3" />
                              </button>
                            )}
                          </div>
                        </div>

                        <textarea
                          rows={2}
                          value={line.text}
                          onChange={(e) =>
                            setStory({
                              ...story,
                              lines: story.lines.map((l) =>
                                l.id === line.id
                                  ? { ...l, text: e.target.value }
                                  : l
                              ),
                            })
                          }
                          className="w-full rounded-lg border border-slate-800/80 bg-slate-900/80 px-2.5 py-1.5 text-sm text-white"
                        />
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Characters panel */}
              {subPanel === "characters" && (
                <div className="space-y-3">
                  <div className="flex justify-end">
                    <button
                      type="button"
                      onClick={async () => {
                        const res = await api.suggestStoryVoices(story.id);
                        setStory(res.story);
                        notify("Đã gợi ý giọng cho các nhân vật.", "success");
                      }}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
                    >
                      <Sparkles className="h-3.5 w-3.5 text-indigo-400" />
                      Gợi ý giọng tự động
                    </button>
                  </div>
                  {story.characters.map((ch, idx) => (
                    <div
                      key={idx}
                      className="grid gap-2 rounded-xl border border-slate-800 bg-slate-950/70 p-3 sm:grid-cols-4"
                    >
                      <input
                        type="text"
                        value={ch.name}
                        onChange={(e) => {
                          const next = [...story.characters];
                          next[idx] = { ...ch, name: e.target.value };
                          setStory({ ...story, characters: next });
                        }}
                        className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs font-semibold text-white"
                      />
                      <select
                        value={ch.gender}
                        onChange={(e) => {
                          const next = [...story.characters];
                          next[idx] = {
                            ...ch,
                            gender: e.target.value as "male" | "female",
                          };
                          setStory({ ...story, characters: next });
                        }}
                        className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
                      >
                        <option value="male">Nam</option>
                        <option value="female">Nữ</option>
                      </select>
                      <select
                        value={ch.voice_id}
                        onChange={(e) => {
                          const next = [...story.characters];
                          next[idx] = { ...ch, voice_id: e.target.value };
                          setStory({ ...story, characters: next });
                        }}
                        className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-white sm:col-span-2"
                      >
                        <option value="">Tự chọn khi đọc</option>
                        {activeVoices.map((v) => (
                          <option key={v.id} value={v.id}>
                            {v.name} ({v.gender === "female" ? "Nữ" : "Nam"})
                          </option>
                        ))}
                      </select>
                    </div>
                  ))}
                </div>
              )}

              {/* Settings panel */}
              {subPanel === "settings" && (
                <div className="grid gap-4 sm:grid-cols-2">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-300">
                      Engine TTS
                    </label>
                    <select
                      value={story.settings.tts_engine}
                      onChange={(e) =>
                        setStory({
                          ...story,
                          settings: {
                            ...story.settings,
                            tts_engine: e.target.value as
                              | "vieneu_48k"
                              | "omnivoice_v9",
                          },
                        })
                      }
                      className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                    >
                      <option value="vieneu_48k">VieNeu-TTS 48kHz (v8)</option>
                      <option value="omnivoice_v9">OmniVoice (v9)</option>
                    </select>
                  </div>

                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-300">
                      Giọng người dẫn truyện
                    </label>
                    <select
                      value={story.settings.narrator_voice}
                      onChange={(e) =>
                        setStory({
                          ...story,
                          settings: {
                            ...story.settings,
                            narrator_voice: e.target.value,
                          },
                        })
                      }
                      className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                    >
                      {activeVoices.map((v) => (
                        <option key={v.id} value={v.id}>
                          {v.name} ({v.gender === "female" ? "Nữ" : "Nam"})
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-300">
                      Tốc độ đọc ({story.settings.speed}x)
                    </label>
                    <input
                      type="range"
                      min={0.8}
                      max={1.3}
                      step={0.05}
                      value={story.settings.speed}
                      onChange={(e) =>
                        setStory({
                          ...story,
                          settings: {
                            ...story.settings,
                            speed: Number(e.target.value),
                          },
                        })
                      }
                      className="w-full accent-indigo-500"
                    />
                  </div>

                  <div>
                    <label className="mb-1 block text-xs font-medium text-slate-300">
                      Âm lượng nhạc nền ({Math.round(story.settings.bgm_volume * 100)}%)
                    </label>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={story.settings.bgm_volume}
                      onChange={(e) =>
                        setStory({
                          ...story,
                          settings: {
                            ...story.settings,
                            bgm_volume: Number(e.target.value),
                          },
                        })
                      }
                      className="w-full accent-indigo-500"
                    />
                  </div>

                  <div className="sm:col-span-2">
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">
                      Định dạng xuất file
                    </label>
                    <div className="flex flex-wrap gap-3">
                      {(["mp3", "m4b", "flac"] as const).map((fmt) => {
                        const checked =
                          story.settings.export_formats.includes(fmt);
                        return (
                          <label
                            key={fmt}
                            className="flex cursor-pointer items-center gap-2 rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-white"
                          >
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={(e) => {
                                const next = e.target.checked
                                  ? [...story.settings.export_formats, fmt]
                                  : story.settings.export_formats.filter(
                                      (f) => f !== fmt
                                    );
                                setStory({
                                  ...story,
                                  settings: {
                                    ...story.settings,
                                    export_formats: next.length
                                      ? next
                                      : ["mp3"],
                                  },
                                });
                              }}
                              className="rounded accent-indigo-500"
                            />
                            {fmt.toUpperCase()}
                          </label>
                        );
                      })}
                      <label className="flex cursor-pointer items-center gap-2 rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-xs text-white">
                        <input
                          type="checkbox"
                          checked={story.settings.publish_to_library}
                          onChange={(e) =>
                            setStory({
                              ...story,
                              settings: {
                                ...story.settings,
                                publish_to_library: e.target.checked,
                              },
                            })
                          }
                          className="rounded accent-indigo-500"
                        />
                        Xuất bản vào Kho phim
                      </label>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Create Story Modal */}
      {showCreate && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs">
          <form
            onSubmit={handleCreateStory}
            className="w-full max-w-2xl space-y-4 rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-base font-bold text-white">
                Tạo truyện / Podcast mới
              </h3>
              <button
                type="button"
                onClick={() => setShowCreate(false)}
                className="text-xs text-slate-400 hover:text-white"
              >
                Đóng
              </button>
            </div>

            <div className="grid gap-3 sm:grid-cols-3">
              <div className="sm:col-span-2">
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Tiêu đề truyện
                </label>
                <input
                  type="text"
                  value={newTitle}
                  onChange={(e) => setNewTitle(e.target.value)}
                  placeholder="Nhập tiêu đề..."
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Chế độ xử lý
                </label>
                <select
                  value={newMode}
                  onChange={(e) =>
                    setNewMode(
                      e.target.value as "quick" | "tagged" | "llm" | "podcast"
                    )
                  }
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                >
                  <option value="quick">Đọc nhanh (Quick)</option>
                  <option value="tagged">Gắn thẻ [Tên]: ...</option>
                  <option value="llm">AI Phân vai (LLM)</option>
                  <option value="podcast">AI Podcast đối thoại</option>
                </select>
              </div>
            </div>

            {newMode === "podcast" && (
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Thời lượng Podcast mục tiêu (phút)
                </label>
                <input
                  type="number"
                  min={1}
                  max={60}
                  value={newMinutes}
                  onChange={(e) => setNewMinutes(Number(e.target.value))}
                  className="w-32 rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
            )}

            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <label className="text-xs font-medium text-slate-300">
                  Nội dung văn bản
                </label>
                <label className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-700">
                  <FileUp className="h-3.5 w-3.5" />
                  Tải TXT / DOCX / EPUB / PDF
                  <input
                    type="file"
                    accept=".txt,.docx,.epub,.pdf,.md"
                    className="hidden"
                    onChange={handleExtractFile}
                  />
                </label>
              </div>
              <textarea
                rows={9}
                required
                value={newText}
                onChange={(e) => setNewText(e.target.value)}
                placeholder="Dán nội dung truyện tại đây..."
                className="w-full rounded-xl border border-slate-800 bg-slate-950 p-3 text-sm text-white"
              />
            </div>

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowCreate(false)}
                className="rounded-xl border border-slate-700 px-4 py-2 text-xs text-slate-300 hover:bg-slate-800"
              >
                Hủy
              </button>
              <button
                type="submit"
                disabled={creating || !newText.trim()}
                className="rounded-xl bg-indigo-600 px-5 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                {creating ? "Đang tạo..." : "Tạo truyện"}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* AI Story Generator Modal */}
      {showAiGen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-xs">
          <form
            onSubmit={handleAiGenerate}
            className="w-full max-w-xl space-y-4 rounded-2xl border border-slate-800 bg-slate-900 p-6 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-base font-bold text-white">
                AI Sáng tác truyện tự động
              </h3>
              <button
                type="button"
                onClick={() => setShowAiGen(false)}
                className="text-xs text-slate-400 hover:text-white"
              >
                Đóng
              </button>
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">
                Ý tưởng / Cốt truyện chính
              </label>
              <textarea
                rows={3}
                required
                value={brief.premise}
                onChange={(e) =>
                  setBrief({ ...brief, premise: e.target.value })
                }
                placeholder="VD: Một cậu bé phát hiện chiếc đồng hồ có thể tua ngược 10 giây..."
                className="w-full rounded-xl border border-slate-800 bg-slate-950 p-3 text-sm text-white"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Thể loại
                </label>
                <input
                  type="text"
                  value={brief.genre}
                  onChange={(e) =>
                    setBrief({ ...brief, genre: e.target.value })
                  }
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Đối tượng
                </label>
                <select
                  value={brief.audience}
                  onChange={(e) =>
                    setBrief({
                      ...brief,
                      audience: e.target.value as StoryBrief["audience"],
                    })
                  }
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                >
                  <option value="thiếu nhi">Thiếu nhi</option>
                  <option value="thiếu niên">Thiếu niên</option>
                  <option value="người lớn">Người lớn</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Thời lượng (phút)
                </label>
                <input
                  type="number"
                  min={1}
                  max={60}
                  value={brief.minutes}
                  onChange={(e) =>
                    setBrief({ ...brief, minutes: Number(e.target.value) })
                  }
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Số nhân vật
                </label>
                <input
                  type="number"
                  min={1}
                  max={12}
                  value={brief.num_characters}
                  onChange={(e) =>
                    setBrief({
                      ...brief,
                      num_characters: Number(e.target.value),
                    })
                  }
                  className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                />
              </div>
            </div>

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowAiGen(false)}
                className="rounded-xl border border-slate-700 px-4 py-2 text-xs text-slate-300 hover:bg-slate-800"
              >
                Hủy
              </button>
              <button
                type="submit"
                disabled={generating || !brief.premise.trim()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-violet-600 px-5 py-2 text-xs font-semibold text-white hover:bg-violet-500 disabled:opacity-50"
              >
                {generating ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Wand2 className="h-3.5 w-3.5" />
                )}
                {generating ? "Đang sáng tác..." : "Sáng tác ngay"}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};
