import React, { useEffect, useState } from "react";
import { Check, Copy, RefreshCw, Save, Tv } from "lucide-react";
import { api } from "../../api/client";
import { useToast } from "../../components/Toast";
import type {
  AppConfig,
  AudioOutputFormat,
  GpuBackend,
  LanguageOption,
  NarrationMode,
  VoiceOption,
} from "../../types/api";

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

export const NuvioTab: React.FC = () => {
  const { notify } = useToast();
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [copied, setCopied] = useState(false);
  const [manifestUrl, setManifestUrl] = useState("");
  const [cfg, setCfg] = useState<AppConfig | null>(null);
  const [voicesByGender, setVoicesByGender] = useState<
    Record<string, VoiceOption[]>
  >({});
  const [languages, setLanguages] =
    useState<LanguageOption[]>(FALLBACK_LANGUAGES);
  const [qwen3Voices, setQwen3Voices] = useState<VoiceOption[]>([]);

  const load = async () => {
    setLoading(true);
    try {
      const [confRes, nvRes, langRes] = await Promise.all([
        api.getConfig(),
        api.getNarratorVoices(),
        api.getLanguages().catch(() => null),
      ]);
      setCfg(confRes.config);
      setManifestUrl(confRes.addon_manifest_url);
      setVoicesByGender(nvRes);
      if (langRes?.languages?.length) {
        setLanguages(langRes.languages);
      }
      if (langRes?.qwen3_voices) {
        setQwen3Voices(langRes.qwen3_voices);
      }
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Không tải được cấu hình Nuvio TV.",
        "error"
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!cfg) return;
    setSaving(true);
    try {
      const res = await api.updateConfig({
        addon_trigger_enabled: cfg.addon_trigger_enabled,
        addon_narration_mode: cfg.addon_narration_mode,
        addon_clone_min_lines: cfg.addon_clone_min_lines ?? 12,
        addon_clone_max_actors: cfg.addon_clone_max_actors ?? 6,
        addon_clone_temperature: cfg.addon_clone_temperature ?? 0.7,
        addon_narrator_male: cfg.addon_narrator_male,
        addon_narrator_female: cfg.addon_narrator_female,
        addon_narrator_single: cfg.addon_narrator_single,
        addon_audio_output_format: cfg.addon_audio_output_format,
        addon_ducking_volume: cfg.addon_ducking_volume,
        addon_resolution: cfg.addon_resolution,
        addon_max_size_gb: cfg.addon_max_size_gb,
        addon_gpu_backend: cfg.addon_gpu_backend,
        addon_target_lang: cfg.addon_target_lang || "vi",
      });
      setCfg(res.config);
      setManifestUrl(res.addon_manifest_url);
      notify("Đã lưu cấu hình mặc định cho Nuvio TV.", "success");
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Lỗi lưu cấu hình.",
        "error"
      );
    } finally {
      setSaving(false);
    }
  };

  const copyManifest = async () => {
    if (!manifestUrl) return;
    try {
      await navigator.clipboard.writeText(manifestUrl);
      setCopied(true);
      notify("Đã sao chép URL Addon cho Nuvio TV.", "success");
      setTimeout(() => setCopied(false), 2000);
    } catch {
      notify("Không thể sao chép tự động, hãy chọn và copy thủ công.", "info");
    }
  };

  if (loading || !cfg) {
    return (
      <div className="flex items-center justify-center py-20 text-sm text-slate-400">
        Đang tải cấu hình Nuvio TV...
      </div>
    );
  }

  const targetLang = cfg.addon_target_lang || "vi";
  const isMultilang = targetLang !== "vi";
  const maleVoices = isMultilang
    ? qwen3Voices.filter((v) => v.gender === "male")
    : (voicesByGender.male ?? []);
  const femaleVoices = isMultilang
    ? qwen3Voices.filter((v) => v.gender === "female")
    : (voicesByGender.female ?? []);
  const allVoices = isMultilang ? qwen3Voices : [...maleVoices, ...femaleVoices];

  const handleAddonLangChange = (nextLang: string) => {
    const langObj = languages.find((l) => l.code === nextLang);
    if (nextLang !== "vi") {
      const qMales = qwen3Voices.filter((v) => v.gender === "male");
      const qFemales = qwen3Voices.filter((v) => v.gender === "female");
      const defMale = langObj?.default_male || qMales[0]?.id || "Ryan";
      const defFemale = langObj?.default_female || qFemales[0]?.id || "Serena";
      setCfg({
        ...cfg,
        addon_target_lang: nextLang,
        addon_narration_mode:
          cfg.addon_narration_mode === "clone_cast"
            ? "cast"
            : cfg.addon_narration_mode,
        addon_narrator_male: defMale,
        addon_narrator_female: defFemale,
        addon_narrator_single: defFemale,
      });
    } else {
      const viMales = voicesByGender.male ?? [];
      const viFemales = voicesByGender.female ?? [];
      const viAll = [...viMales, ...viFemales];
      const nextMale = viMales.some((v) => v.id === cfg.addon_narrator_male)
        ? cfg.addon_narrator_male
        : viMales[0]?.id || cfg.addon_narrator_male;
      const nextFemale = viFemales.some(
        (v) => v.id === cfg.addon_narrator_female
      )
        ? cfg.addon_narrator_female
        : viFemales[0]?.id || cfg.addon_narrator_female;
      const nextSingle = viAll.some((v) => v.id === cfg.addon_narrator_single)
        ? cfg.addon_narrator_single
        : viFemales[0]?.id || viAll[0]?.id || cfg.addon_narrator_single;
      setCfg({
        ...cfg,
        addon_target_lang: "vi",
        addon_narrator_male: nextMale,
        addon_narrator_female: nextFemale,
        addon_narrator_single: nextSingle,
      });
    }
  };

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-bold text-white">
            <Tv className="h-5 w-5 text-indigo-400" />
            Cấu hình Nuvio TV Addon
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Thiết lập thông số mặc định khi bấm tạo thuyết minh trực tiếp từ ứng
            dụng Nuvio trên TV.
          </p>
        </div>
        <button
          type="button"
          onClick={load}
          className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Làm mới
        </button>
      </div>

      <div className="rounded-2xl border border-indigo-500/30 bg-indigo-950/20 p-4">
        <div className="text-xs font-semibold tracking-wider text-indigo-300 uppercase">
          URL Addon cài trên Nuvio / Stremio
        </div>
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <input
            type="text"
            readOnly
            value={manifestUrl}
            className="min-w-0 flex-1 rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-200"
          />
          <button
            type="button"
            onClick={copyManifest}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
          >
            {copied ? (
              <Check className="h-3.5 w-3.5" />
            ) : (
              <Copy className="h-3.5 w-3.5" />
            )}
            {copied ? "Đã copy" : "Copy URL"}
          </button>
        </div>
      </div>

      <form
        onSubmit={handleSave}
        className="space-y-5 rounded-2xl border border-slate-800 bg-slate-900/60 p-5"
      >
        <label className="flex cursor-pointer items-center justify-between rounded-xl border border-slate-800 bg-slate-950/60 p-4">
          <div>
            <div className="text-sm font-semibold text-white">
              Kích hoạt nút Tạo thuyết minh trên Nuvio TV
            </div>
            <div className="text-xs text-slate-400">
              Hiển thị luồng kích hoạt tự động trong danh sách stream của TV.
            </div>
          </div>
          <input
            type="checkbox"
            checked={cfg.addon_trigger_enabled}
            onChange={(e) =>
              setCfg({ ...cfg, addon_trigger_enabled: e.target.checked })
            }
            className="h-5 w-5 rounded accent-indigo-500"
          />
        </label>

        <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/60 p-4">
          <label className="flex cursor-pointer items-center justify-between gap-3">
            <div>
              <div className="text-sm font-semibold text-white">
                Tự động Clone giọng chính từ phim (Whisper v3 + Pyannote)
              </div>
              <div className="text-xs text-slate-400">
                Nhân bản giọng các nhân vật nói nhiều; vai ít thoại tự giữ giọng
                preset sẵn của VieNeu (chỉ Tiếng Việt).
              </div>
            </div>
            <input
              type="checkbox"
              disabled={(cfg.addon_target_lang || "vi") !== "vi"}
              checked={cfg.addon_narration_mode === "clone_cast"}
              onChange={(e) =>
                setCfg({
                  ...cfg,
                  addon_narration_mode: e.target.checked ? "clone_cast" : "cast",
                })
              }
              className="h-5 w-5 rounded accent-indigo-500 disabled:opacity-40"
            />
          </label>

          {cfg.addon_narration_mode === "clone_cast" && (
            <div className="grid gap-3 border-t border-slate-800/80 pt-3 sm:grid-cols-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Ngưỡng câu tối thiểu
                </label>
                <select
                  value={cfg.addon_clone_min_lines ?? 12}
                  onChange={(e) =>
                    setCfg({
                      ...cfg,
                      addon_clone_min_lines: Number(e.target.value),
                    })
                  }
                  className="w-full rounded-xl border border-slate-800 bg-slate-900 px-3 py-2 text-xs text-white"
                >
                  <option value={8}>Từ 8 câu trở lên</option>
                  <option value={12}>Từ 12 câu (Mặc định)</option>
                  <option value={15}>Từ 15 câu trở lên</option>
                  <option value={20}>Từ 20 câu trở lên</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-300">
                  Số vai clone tối đa / tập
                </label>
                <select
                  value={cfg.addon_clone_max_actors ?? 6}
                  onChange={(e) =>
                    setCfg({
                      ...cfg,
                      addon_clone_max_actors: Number(e.target.value),
                    })
                  }
                  className="w-full rounded-xl border border-slate-800 bg-slate-900 px-3 py-2 text-xs text-white"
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
                  value={cfg.addon_clone_temperature ?? 0.7}
                  onChange={(e) =>
                    setCfg({
                      ...cfg,
                      addon_clone_temperature: Number(e.target.value),
                    })
                  }
                  className="w-full rounded-xl border border-slate-800 bg-slate-900 px-3 py-2 text-xs text-white"
                >
                  <option value={0.65}>0.65 (Rõ chữ nhất)</option>
                  <option value={0.7}>0.70 (Cân bằng - Mặc định)</option>
                  <option value={0.78}>0.78 (Biểu cảm hơn)</option>
                </select>
              </div>
            </div>
          )}
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Ngôn ngữ thuyết minh mặc định
            </label>
            <select
              value={targetLang}
              onChange={(e) => handleAddonLangChange(e.target.value)}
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
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Nguồn GPU xử lý khi bấm trên TV
            </label>
            <select
              value={cfg.addon_gpu_backend || "auto"}
              onChange={(e) =>
                setCfg({
                  ...cfg,
                  addon_gpu_backend: e.target.value as GpuBackend,
                })
              }
              className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
            >
              <option value="auto">
                Tự động (Ưu tiên PC Local, tắt thì Colab)
              </option>
              <option value="local_pc">Chỉ chạy PC Local (GTX 1080)</option>
              <option value="colab">Chỉ chạy Google Colab</option>
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Chế độ đọc mặc định
            </label>
            <select
              value={cfg.addon_narration_mode}
              onChange={(e) =>
                setCfg({
                  ...cfg,
                  addon_narration_mode: e.target.value as NarrationMode,
                })
              }
              className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
            >
              <option value="dual">2 giọng (Nam / Nữ theo vai)</option>
              <option value="single">1 giọng đọc toàn phim</option>
              <option value="cast">Lồng tiếng đa vai (Character Bible)</option>
              <option value="clone_cast" disabled={(cfg.addon_target_lang || "vi") !== "vi"}>
                Clone giọng chính (Whisper v3 + Pyannote)
                {(cfg.addon_target_lang || "vi") !== "vi" ? " (Chỉ Tiếng Việt)" : ""}
              </option>
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Định dạng âm thanh xuất ra
            </label>
            <select
              value={cfg.addon_audio_output_format}
              onChange={(e) =>
                setCfg({
                  ...cfg,
                  addon_audio_output_format: e.target
                    .value as AudioOutputFormat,
                })
              }
              className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
            >
              <option value="eac3_51">
                Dolby Digital Plus 5.1 (E-AC-3 Center Ducking)
              </option>
              <option value="aac_20">Stereo 2.0 (AAC tương thích rộng)</option>
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Giọng Nam (chế độ 2 giọng)
            </label>
            <select
              value={cfg.addon_narrator_male}
              onChange={(e) =>
                setCfg({ ...cfg, addon_narrator_male: e.target.value })
              }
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
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Giọng Nữ (chế độ 2 giọng)
            </label>
            <select
              value={cfg.addon_narrator_female}
              onChange={(e) =>
                setCfg({ ...cfg, addon_narrator_female: e.target.value })
              }
              className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
            >
              {femaleVoices.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.name} ({v.id})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Giọng đơn (chế độ 1 giọng)
            </label>
            <select
              value={cfg.addon_narrator_single}
              onChange={(e) =>
                setCfg({ ...cfg, addon_narrator_single: e.target.value })
              }
              className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
            >
              {allVoices.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.name} ({v.id})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Độ phân giải ưu tiên chọn nguồn
            </label>
            <select
              value={cfg.addon_resolution}
              onChange={(e) =>
                setCfg({
                  ...cfg,
                  addon_resolution: e.target.value as "2160p" | "1080p" | "720p",
                })
              }
              className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
            >
              <option value="2160p">4K (2160p)</option>
              <option value="1080p">Full HD (1080p)</option>
              <option value="720p">HD (720p)</option>
            </select>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Âm lượng nền khi đọc ({Math.round(cfg.addon_ducking_volume * 100)}
              %)
            </label>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={cfg.addon_ducking_volume}
              onChange={(e) =>
                setCfg({
                  ...cfg,
                  addon_ducking_volume: Number(e.target.value),
                })
              }
              className="mt-2 w-full accent-indigo-500"
            />
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Dung lượng nguồn tối đa (GB)
            </label>
            <input
              type="number"
              min={1}
              max={100}
              step={0.5}
              value={cfg.addon_max_size_gb}
              onChange={(e) =>
                setCfg({
                  ...cfg,
                  addon_max_size_gb: Number(e.target.value),
                })
              }
              className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
            />
          </div>
        </div>

        <div className="flex justify-end pt-2">
          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            <Save className="h-4 w-4" />
            {saving ? "Đang lưu..." : "Lưu cấu hình Nuvio TV"}
          </button>
        </div>
      </form>
    </div>
  );
};
