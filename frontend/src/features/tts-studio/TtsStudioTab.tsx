import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  ClipboardPaste,
  Copy,
  Download,
  Eraser,
  Loader2,
  Mic2,
  Play,
  RefreshCw,
  Search,
  Sparkles,
  Square,
  Trash2,
  Volume2,
  Wand2,
} from "lucide-react";
import { api } from "../../api/client";
import { useToast } from "../../components/Toast";
import type { RemoteTtsStatus } from "../../types/api";

interface StudioVoice {
  id: string;
  name: string;
  gender: "male" | "female";
  region: string;
  style: string;
}

interface GeneratedItem {
  id: string;
  text: string;
  voiceId: string;
  speed: number;
  format: "mp3" | "wav";
  url: string;
  createdAt: string;
}

const STUDIO_VOICES: StudioVoice[] = [
  { id: "Hải Đăng", name: "Hải Đăng", gender: "male", region: "miền Bắc", style: "Tự nhiên" },
  { id: "Adam bựa", name: "Adam bựa", gender: "male", region: "miền Bắc", style: "Tự nhiên · Hài" },
  { id: "Trúc Ly", name: "Trúc Ly", gender: "female", region: "miền Bắc", style: "Tự nhiên" },
  { id: "Thiện Minh", name: "Thiện Minh", gender: "male", region: "miền Bắc", style: "Kể chuyện" },
  { id: "Xuân Vĩnh", name: "Xuân Vĩnh", gender: "male", region: "miền Bắc", style: "Điềm tĩnh" },
  { id: "Phạm Tuyên", name: "Phạm Tuyên", gender: "male", region: "miền Bắc", style: "Trầm ấm" },
  { id: "Quốc Tuấn", name: "Quốc Tuấn", gender: "male", region: "miền Bắc", style: "Trẻ trung" },
  { id: "Đoan Trang", name: "Đoan Trang", gender: "female", region: "miền Bắc", style: "Sắc sảo" },
  { id: "Ngọc Huyền", name: "Ngọc Huyền", gender: "female", region: "miền Bắc", style: "Nhẹ nhàng" },
  { id: "Ngọc Linh", name: "Ngọc Linh", gender: "female", region: "miền Bắc", style: "Truyền cảm" },
  { id: "Quỳnh Anh", name: "Quỳnh Anh", gender: "female", region: "miền Bắc", style: "Sâu lắng" },
  { id: "Thiền Tâm Đức", name: "Thiền Tâm Đức", gender: "male", region: "miền Bắc", style: "Trầm chậm" },
  { id: "Thanh Bình", name: "Thanh Bình", gender: "male", region: "miền Bắc", style: "Kể chuyện" },
  { id: "Minh Đức", name: "Minh Đức", gender: "male", region: "miền Bắc", style: "Tin tức" },
  { id: "Mai Anh", name: "Mai Anh", gender: "female", region: "miền Bắc", style: "Tin tức" },
  { id: "Thái Sơn", name: "Thái Sơn", gender: "male", region: "miền Nam", style: "Uy quyền" },
  { id: "Đức Trí", name: "Đức Trí", gender: "male", region: "miền Nam", style: "Kịch tính" },
  { id: "Adam", name: "Adam", gender: "male", region: "miền Nam", style: "Thoải mái" },
  { id: "Minh Triết", name: "Minh Triết", gender: "male", region: "miền Nam", style: "Phát thanh" },
  { id: "Thùy Dung", name: "Thùy Dung", gender: "female", region: "miền Nam", style: "Tin tức" },
  { id: "Thục Đoan", name: "Thục Đoan", gender: "female", region: "miền Nam", style: "Chín chắn" },
  { id: "Mỹ Duyên", name: "Mỹ Duyên", gender: "female", region: "miền Nam", style: "Ngọt ngào" },
  { id: "Kim Thanh", name: "Kim Thanh", gender: "female", region: "miền Nam", style: "Trầm dày" },
  { id: "Quang Sơn", name: "Quang Sơn", gender: "male", region: "miền Trung", style: "Tự nhiên" },
  { id: "Ngọc Trân", name: "Ngọc Trân", gender: "female", region: "miền Trung", style: "Dịu dàng" },
];

const QUICK_TEMPLATES: { label: string; text: string }[] = [
  {
    label: "Giới thiệu",
    text: "Xin chào các bạn! Chào mừng đến với Phòng thu giọng đọc Nuvio Dub 48 kHz. Hệ thống hỗ trợ 25 giọng tiếng Việt chuẩn phòng thu với ngữ điệu tự nhiên và biểu cảm sống động.",
  },
  {
    label: "Cảm xúc",
    text: "[thở dài] Đêm đã khuya rồi mà mưa vẫn rơi không ngớt... [cười] Nhưng không sao, chỉ cần còn có bạn đồng hành thì đoạn đường nào cũng trở nên ấm áp.",
  },
  {
    label: "Thuyết minh",
    text: "Hai trăm năm trước, để tìm kiếm chí bảo trong truyền thuyết, vô số tu sĩ đã cáo biệt sư môn, tiến vào vùng đất Yêu Linh đầy rẫy hiểm nguy.",
  },
  {
    label: "Kể chuyện",
    text: "Ngày xửa ngày xưa, ở một ngôi làng nhỏ ven rừng sương mù, có một chú mèo đen sở hữu đôi mắt sáng như sao đêm.",
  },
  {
    label: "Quảng cáo",
    text: "Trải nghiệm âm thanh vòm chuẩn rạp ngay tại phòng khách nhà bạn! Thuyết minh đa giọng đọc siêu mượt, hoàn toàn tự động chỉ với một cú bấm.",
  },
];

const EMOTION_CHIPS: { label: string; tag: string; tone: string }[] = [
  { label: "Cười", tag: "[cười]", tone: "border-amber-500/40 bg-amber-500/15 text-amber-300 hover:bg-amber-500/25" },
  { label: "Hắng giọng", tag: "[hắng giọng]", tone: "border-indigo-500/40 bg-indigo-500/15 text-indigo-300 hover:bg-indigo-500/25" },
  { label: "Thở dài", tag: "[thở dài]", tone: "border-sky-500/40 bg-sky-500/15 text-sky-300 hover:bg-sky-500/25" },
  { label: "Khoảng nghỉ", tag: " ... ", tone: "border-slate-600 bg-slate-800/80 text-slate-200 hover:bg-slate-700" },
];

function initials(name: string): string {
  const parts = name.trim().split(/\s+/);
  if (parts.length >= 2) return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
  return name.slice(0, 2).toUpperCase();
}

export const TtsStudioTab: React.FC = () => {
  const { notify } = useToast();
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const [text, setText] = useState(QUICK_TEMPLATES[0].text);
  const [selectedVoice, setSelectedVoice] = useState("Hải Đăng");
  const [genderFilter, setGenderFilter] = useState<"all" | "male" | "female">("all");
  const [search, setSearch] = useState("");
  const [speed, setSpeed] = useState(1.0);
  const [format, setFormat] = useState<"mp3" | "wav">("mp3");
  const [temperature, setTemperature] = useState(0.8);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const [status, setStatus] = useState<RemoteTtsStatus | null>(null);
  const [checking, setChecking] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [previewingId, setPreviewingId] = useState<string | null>(null);
  const [currentTrack, setCurrentTrack] = useState<GeneratedItem | null>(null);
  const [history, setHistory] = useState<GeneratedItem[]>([]);

  const checkStatus = async () => {
    setChecking(true);
    try {
      const st = await api.getRemoteTtsStatus();
      setStatus(st);
    } catch {
      setStatus({ online: false, configured: false, error: "Không thể kết nối Remote TTS API." });
    } finally {
      setChecking(false);
    }
  };

  useEffect(() => {
    checkStatus().catch(() => {});
  }, []);

  const stats = useMemo(() => {
    const clean = text.trim();
    const chars = clean.length;
    const words = clean ? clean.split(/\s+/).length : 0;
    const sentences = clean ? clean.split(/[.!?…]+/).filter((s) => s.trim()).length : 0;
    const estSec = Math.max(0, Math.round((words / 2.8) / Math.max(0.5, speed)));
    return { chars, words, sentences, estSec };
  }, [text, speed]);

  const filteredVoices = useMemo(() => {
    const q = search.trim().toLowerCase();
    return STUDIO_VOICES.filter((v) => {
      if (genderFilter !== "all" && v.gender !== genderFilter) return false;
      if (q && !v.name.toLowerCase().includes(q) && !v.region.toLowerCase().includes(q) && !v.style.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [genderFilter, search]);

  const insertTagAtCursor = (tag: string) => {
    const el = textareaRef.current;
    if (!el) {
      setText((prev) => `${prev}${prev.endsWith(" ") ? "" : " "}${tag} `);
      return;
    }
    const start = el.selectionStart ?? text.length;
    const end = el.selectionEnd ?? text.length;
    const next = `${text.slice(0, start)}${tag} ${text.slice(end)}`;
    setText(next);
    requestAnimationFrame(() => {
      el.focus();
      const pos = start + tag.length + 1;
      el.setSelectionRange(pos, pos);
    });
  };

  const handleCleanText = () => {
    const cleaned = text
      .replace(/[ \t]+/g, " ")
      .replace(/\n{3,}/g, "\n\n")
      .replace(/[~～]+/g, "")
      .trim();
    setText(cleaned);
    notify("Đã làm sạch khoảng trắng và ký tự thừa.", "info");
  };

  const handlePaste = async () => {
    try {
      const clip = await navigator.clipboard.readText();
      if (clip) setText(clip);
    } catch {
      notify("Trình duyệt không cho phép đọc clipboard tự động, hãy dán bằng Ctrl+V.", "info");
    }
  };

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      notify("Đã sao chép văn bản.", "success");
    } catch {
      notify("Không thể sao chép.", "error");
    }
  };

  const handlePreviewVoice = (voiceId: string) => {
    const previewUrl = `/api/voice-bank/${encodeURIComponent(voiceId)}/normal?engine=v8`;
    setPreviewingId(voiceId);
    const audio = new Audio(previewUrl);
    audio.onended = () => setPreviewingId(null);
    audio.onerror = () => {
      setPreviewingId(null);
      notify(`Chưa có mẫu nghe thử cục bộ cho ${voiceId}.`, "info");
    };
    audio.play().catch(() => setPreviewingId(null));
  };

  const handleGenerate = async () => {
    if (!text.trim()) {
      notify("Vui lòng nhập nội dung văn bản cần đọc.", "error");
      return;
    }
    setGenerating(true);
    try {
      const blob = await api.generateTtsStudioAudio({
        text: text.trim(),
        voice_id: selectedVoice,
        speed,
        format,
        temperature,
      });
      const url = URL.createObjectURL(blob);
      const item: GeneratedItem = {
        id: `${Date.now()}`,
        text: text.trim(),
        voiceId: selectedVoice,
        speed,
        format,
        url,
        createdAt: new Date().toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
      };
      setCurrentTrack(item);
      setHistory((prev) => [item, ...prev].slice(0, 12));
      notify(`Đã tạo giọng đọc (${selectedVoice} · ${format.toUpperCase()})!`, "success");
      requestAnimationFrame(() => {
        audioRef.current?.play().catch(() => {});
      });
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi tạo giọng đọc qua Remote TTS API.", "error");
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="mx-auto max-w-6xl space-y-5">
      {/* Top Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-bold text-white">
            <Mic2 className="h-5 w-5 text-emerald-400" />
            Đọc văn bản (TTS Studio 48 kHz)
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Tạo giọng đọc tiếng Việt 48 kHz trực tiếp qua API{" "}
            <span className="font-mono text-slate-300">voice.selfh.vip</span> (tự động retry khi gián đoạn).
          </p>
        </div>

        <button
          type="button"
          onClick={checkStatus}
          disabled={checking}
          className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-xs font-medium transition ${
            status?.online
              ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
              : "border-rose-500/40 bg-rose-500/15 text-rose-300"
          }`}
        >
          <span className={`h-2 w-2 rounded-full ${status?.online ? "bg-emerald-400" : "bg-rose-400"}`} />
          {status?.online
            ? `${status.engine || "VieNeu-TTS-v3-Turbo"} · ${((status.sample_rate || 48000) / 1000).toFixed(0)} kHz`
            : status?.configured === false
              ? "Chưa cấu hình Remote TTS API"
              : "API tạm ngoại tuyến (tự thử lại khi tạo)"}
          <RefreshCw className={`h-3 w-3 ${checking ? "animate-spin" : ""}`} />
        </button>
      </div>

      {/* Main 2-column layout (CIT Voice Studio style) */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left: Text Editor + Player */}
        <div className="space-y-4 lg:col-span-8">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-xl">
            {/* Toolbar */}
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
              <div className="flex flex-wrap items-center gap-1.5 text-xs">
                <button
                  type="button"
                  onClick={handleCleanText}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1.5 text-slate-200 hover:bg-slate-700"
                >
                  <Eraser className="h-3.5 w-3.5" />
                  Làm sạch
                </button>
                <button
                  type="button"
                  onClick={handlePaste}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1.5 text-slate-200 hover:bg-slate-700"
                >
                  <ClipboardPaste className="h-3.5 w-3.5" />
                  Dán
                </button>
                <button
                  type="button"
                  onClick={handleCopy}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1.5 text-slate-200 hover:bg-slate-700"
                >
                  <Copy className="h-3.5 w-3.5" />
                  Chép
                </button>
                <button
                  type="button"
                  onClick={() => setText("")}
                  className="inline-flex items-center gap-1 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-rose-300 hover:bg-rose-500/20"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Xóa
                </button>
              </div>
              <div className="text-xs text-slate-400">
                {stats.chars} ký tự · {stats.words} từ · {stats.sentences} câu · ~{stats.estSec} giây
              </div>
            </div>

            {/* Emotion Chips */}
            <div className="mb-3 flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-400">
                <Sparkles className="h-3.5 w-3.5 text-amber-400" />
                Cảm xúc:
              </span>
              {EMOTION_CHIPS.map((chip) => (
                <button
                  key={chip.label}
                  type="button"
                  onClick={() => insertTagAtCursor(chip.tag)}
                  className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition ${chip.tone}`}
                >
                  {chip.label}
                </button>
              ))}
            </div>

            {/* Textarea */}
            <textarea
              ref={textareaRef}
              rows={8}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Nhập hoặc dán văn bản tiếng Việt muốn đọc thành tiếng..."
              className="w-full resize-y rounded-xl border border-slate-800 bg-slate-950/90 p-3.5 text-sm leading-relaxed text-slate-100 placeholder-slate-500 focus:border-emerald-500/60 focus:outline-none"
            />

            {/* Quick Templates */}
            <div className="mt-3 flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 text-xs text-slate-400">
                <Wand2 className="h-3.5 w-3.5 text-emerald-400" />
                Mẫu nhanh:
              </span>
              {QUICK_TEMPLATES.map((tpl) => (
                <button
                  key={tpl.label}
                  type="button"
                  onClick={() => setText(tpl.text)}
                  className="rounded-full border border-slate-700/80 bg-slate-800/60 px-3 py-1 text-xs text-slate-300 hover:border-emerald-500/40 hover:text-emerald-300"
                >
                  {tpl.label}
                </button>
              ))}
            </div>
          </div>

          {/* Audio Player Card */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <div className="flex h-10 w-10 items-center justify-center rounded-full bg-emerald-500/20 text-emerald-300">
                  <Volume2 className="h-5 w-5" />
                </div>
                <div>
                  <div className="text-sm font-semibold text-white">
                    {currentTrack
                      ? `Sẵn sàng (${currentTrack.voiceId}) · ${currentTrack.speed.toFixed(2)}x · ${currentTrack.format.toUpperCase()}`
                      : `Chưa có bản đọc (${selectedVoice} · ${speed.toFixed(2)}x · ${format.toUpperCase()})`}
                  </div>
                  <div className="text-xs text-slate-400">
                    {currentTrack ? `Tạo lúc ${currentTrack.createdAt}` : "Bấm 'Tạo giọng đọc' ở cột phải để tổng hợp"}
                  </div>
                </div>
              </div>

              {currentTrack && (
                <a
                  href={currentTrack.url}
                  download={`nuvio_tts_${currentTrack.voiceId.replace(/\s+/g, "_")}.${currentTrack.format}`}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-3 py-2 text-xs font-medium text-emerald-300 hover:bg-emerald-500/25"
                >
                  <Download className="h-3.5 w-3.5" />
                  Xuất file {currentTrack.format.toUpperCase()}
                </a>
              )}
            </div>

            {currentTrack && (
              <audio
                ref={audioRef}
                controls
                src={currentTrack.url}
                className="mt-3 w-full accent-emerald-500"
              />
            )}
          </div>

          {/* Session History */}
          {history.length > 0 && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4">
              <div className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
                Bản đã tạo trong phiên ({history.length})
              </div>
              <div className="space-y-2">
                {history.map((item) => (
                  <div
                    key={item.id}
                    className="flex items-center justify-between gap-3 rounded-xl border border-slate-800/80 bg-slate-950/60 px-3 py-2 text-xs"
                  >
                    <button
                      type="button"
                      onClick={() => setCurrentTrack(item)}
                      className="flex min-w-0 flex-1 items-center gap-2 text-left hover:text-emerald-300"
                    >
                      <Play className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                      <span className="shrink-0 font-medium text-emerald-300">{item.voiceId}</span>
                      <span className="truncate text-slate-300">{item.text}</span>
                    </button>
                    <div className="flex shrink-0 items-center gap-2 text-slate-400">
                      <span>{item.speed.toFixed(2)}x</span>
                      <a
                        href={item.url}
                        download={`tts_${item.id}.${item.format}`}
                        className="rounded-lg border border-slate-700 px-2 py-1 text-slate-300 hover:bg-slate-800"
                      >
                        {item.format.toUpperCase()}
                      </a>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Right: Voice Picker + Speed + Generate */}
        <div className="space-y-4 lg:col-span-4">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 shadow-xl">
            <div className="mb-3 flex items-center justify-between">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-300">
                Giọng đọc
              </span>
              <span className="text-xs text-slate-400">{STUDIO_VOICES.length} giọng · 48 kHz</span>
            </div>

            {/* Gender Tabs */}
            <div className="mb-3 grid grid-cols-3 gap-1 rounded-xl bg-slate-950 p-1 text-xs font-medium">
              {(
                [
                  ["all", "Tất cả"],
                  ["male", "Nam"],
                  ["female", "Nữ"],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setGenderFilter(key)}
                  className={`rounded-lg py-1.5 transition ${
                    genderFilter === key
                      ? "bg-emerald-500 text-slate-950 font-semibold"
                      : "text-slate-400 hover:text-white"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            {/* Search */}
            <div className="relative mb-3">
              <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-500" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Tìm giọng..."
                className="w-full rounded-xl border border-slate-800 bg-slate-950 py-2 pl-8 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-emerald-500/50 focus:outline-none"
              />
            </div>

            {/* Voice List */}
            <div className="max-h-72 space-y-1.5 overflow-y-auto pr-1">
              {filteredVoices.map((v) => {
                const active = selectedVoice === v.id;
                return (
                  <div
                    key={v.id}
                    onClick={() => setSelectedVoice(v.id)}
                    className={`flex cursor-pointer items-center justify-between gap-2 rounded-xl border px-2.5 py-2 transition ${
                      active
                        ? "border-emerald-500/60 bg-emerald-500/10"
                        : "border-slate-800/80 bg-slate-950/50 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex min-w-0 items-center gap-2.5">
                      <div
                        className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-xs font-bold ${
                          v.gender === "female"
                            ? "bg-pink-500/20 text-pink-300"
                            : "bg-emerald-500/20 text-emerald-300"
                        }`}
                      >
                        {initials(v.name)}
                      </div>
                      <div className="min-w-0">
                        <div className="truncate text-xs font-semibold text-white">{v.name}</div>
                        <div className="truncate text-[11px] text-slate-400">
                          {v.gender === "female" ? "Nữ" : "Nam"}, {v.region} · {v.style}
                        </div>
                      </div>
                    </div>
                    <div className="flex shrink-0 items-center gap-1">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          handlePreviewVoice(v.id);
                        }}
                        title="Nghe thử giọng"
                        className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-emerald-300"
                      >
                        {previewingId === v.id ? (
                          <Square className="h-3.5 w-3.5 text-emerald-400" />
                        ) : (
                          <Play className="h-3.5 w-3.5" />
                        )}
                      </button>
                      {active && <Check className="h-4 w-4 text-emerald-400" />}
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Speed Control */}
            <div className="mt-4 space-y-2 border-t border-slate-800 pt-3">
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-300">Tốc độ · {speed.toFixed(2)}x</span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => setSpeed((s) => Math.max(0.7, +(s - 0.05).toFixed(2)))}
                    className="rounded-md border border-slate-700 px-2 py-0.5 text-slate-300 hover:bg-slate-800"
                  >
                    -
                  </button>
                  <button
                    type="button"
                    onClick={() => setSpeed(1.0)}
                    className="rounded-md border border-slate-700 px-2 py-0.5 text-slate-300 hover:bg-slate-800"
                  >
                    Chuẩn
                  </button>
                  <button
                    type="button"
                    onClick={() => setSpeed((s) => Math.min(1.5, +(s + 0.05).toFixed(2)))}
                    className="rounded-md border border-slate-700 px-2 py-0.5 text-slate-300 hover:bg-slate-800"
                  >
                    +
                  </button>
                </div>
              </div>
              <input
                type="range"
                min={0.7}
                max={1.5}
                step={0.05}
                value={speed}
                onChange={(e) => setSpeed(parseFloat(e.target.value))}
                className="w-full accent-emerald-500"
              />
            </div>

            {/* Advanced Options */}
            <div className="mt-3">
              <button
                type="button"
                onClick={() => setShowAdvanced((v) => !v)}
                className="text-xs text-slate-400 hover:text-slate-200"
              >
                {showAdvanced ? "▾ Ẩn tùy chọn nâng cao" : "▸ Tùy chọn nâng cao (MP3/WAV, độ biểu cảm)"}
              </button>
              {showAdvanced && (
                <div className="mt-2 space-y-2.5 rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-slate-400">Định dạng xuất</span>
                    <div className="flex gap-1">
                      {(["mp3", "wav"] as const).map((f) => (
                        <button
                          key={f}
                          type="button"
                          onClick={() => setFormat(f)}
                          className={`rounded-lg px-2.5 py-1 font-medium uppercase ${
                            format === f
                              ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                              : "border border-slate-800 text-slate-400"
                          }`}
                        >
                          {f}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div>
                    <div className="mb-1 flex justify-between text-slate-400">
                      <span>Biểu cảm (temperature)</span>
                      <span>{temperature.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.3}
                      max={1.2}
                      step={0.05}
                      value={temperature}
                      onChange={(e) => setTemperature(parseFloat(e.target.value))}
                      className="w-full accent-emerald-500"
                    />
                  </div>
                </div>
              )}
            </div>

            {/* Generate CTA */}
            <button
              type="button"
              disabled={generating || !text.trim()}
              onClick={handleGenerate}
              className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-400 px-4 py-3 text-sm font-bold text-slate-950 shadow-lg shadow-emerald-500/20 transition hover:bg-emerald-300 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {generating ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Đang tạo giọng đọc...
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" />
                  Tạo giọng đọc
                </>
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
