import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  Cloud,
  ExternalLink,
  FolderOpen,
  KeyRound,
  Link2,
  RefreshCw,
  Save,
  Settings,
  Trash2,
} from "lucide-react";
import { api } from "../../api/client";
import { useToast } from "../../components/Toast";
import type {
  AppConfig,
  GpuBackend,
  LocalGpuStatus,
  RemoteTtsStatus,
  SecretsSet,
} from "../../types/api";

interface SettingsTabProps {
  onColabAuthChange?: (ok: boolean) => void;
}

const SECRET_LABELS: Record<keyof SecretsSet, string> = {
  aiostreams_url: "AIOStreams / TorBox URL",
  submaker_url: "SubMaker URL",
  gemini_api_key: "Gemini API Key",
  llm_api_key: "LLM API Key (OpenAI-compatible)",
  hf_token: "HuggingFace Token",
  r2_access_key_id: "Cloudflare R2 Access Key ID",
  r2_secret_access_key: "Cloudflare R2 Secret Access Key",
  remote_tts_cf_client_id: "Remote TTS CF-Access-Client-Id",
  remote_tts_cf_client_secret: "Remote TTS CF-Access-Client-Secret",
  remote_tts_api_key: "Remote TTS X-API-Key",
};

export const SettingsTab: React.FC<SettingsTabProps> = ({
  onColabAuthChange,
}) => {
  const { notify } = useToast();
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [cfg, setCfg] = useState<AppConfig | null>(null);
  const [secretsSet, setSecretsSet] = useState<SecretsSet | null>(null);
  const [clearSecrets, setClearSecrets] = useState<Set<keyof SecretsSet>>(
    new Set()
  );

  // Colab auth
  const [colabOk, setColabOk] = useState<boolean | null>(null);
  const [colabLoginUrl, setColabLoginUrl] = useState("");
  const [colabCode, setColabCode] = useState("");
  const [colabBusy, setColabBusy] = useState(false);

  // Local PC GPU Worker
  const [pcStatus, setPcStatus] = useState<LocalGpuStatus | null>(null);
  const [checkingPc, setCheckingPc] = useState(false);

  // Remote TTS API
  const [remoteTtsStatus, setRemoteTtsStatus] = useState<RemoteTtsStatus | null>(
    null
  );
  const [checkingRemoteTts, setCheckingRemoteTts] = useState(false);

  const checkRemoteTts = async (overrideUrl?: string) => {
    setCheckingRemoteTts(true);
    try {
      const st = await api.getRemoteTtsStatus(
        overrideUrl ?? cfg?.remote_tts_url
      );
      setRemoteTtsStatus(st);
    } catch (err) {
      setRemoteTtsStatus({
        online: false,
        configured: true,
        error: err instanceof Error ? err.message : "Lỗi kết nối",
      });
    } finally {
      setCheckingRemoteTts(false);
    }
  };

  const checkPcWorker = async (overrideUrl?: string) => {
    setCheckingPc(true);
    try {
      const st = await api.getLocalGpuStatus(overrideUrl ?? cfg?.local_gpu_worker_url);
      setPcStatus(st);
    } catch (err) {
      setPcStatus({
        online: false,
        configured: true,
        error: err instanceof Error ? err.message : "Lỗi kết nối",
      });
    } finally {
      setCheckingPc(false);
    }
  };

  const load = async () => {
    setLoading(true);
    try {
      const [confRes, authRes] = await Promise.all([
        api.getConfig(),
        api.getColabAuth(),
      ]);
      setCfg(confRes.config);
      setSecretsSet(confRes.secrets_set);
      setClearSecrets(new Set());
      setColabOk(authRes.ok);
      onColabAuthChange?.(authRes.ok);
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Không tải được cài đặt.",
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
        ...cfg,
        clear_secrets: Array.from(clearSecrets),
      });
      setCfg(res.config);
      setSecretsSet(res.secrets_set);
      setClearSecrets(new Set());
      notify("Đã lưu cài đặt hệ thống.", "success");
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Lỗi lưu cài đặt.",
        "error"
      );
    } finally {
      setSaving(false);
    }
  };

  const handleStartColabLogin = async () => {
    setColabBusy(true);
    try {
      const res = await api.startColabLogin();
      setColabLoginUrl(res.url);
      notify("Đã tạo link đăng nhập Google Colab.", "info");
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Lỗi bắt đầu đăng nhập Colab.",
        "error"
      );
    } finally {
      setColabBusy(false);
    }
  };

  const handleFinishColabLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!colabCode.trim()) return;
    setColabBusy(true);
    try {
      await api.finishColabLogin(colabCode.trim());
      setColabOk(true);
      onColabAuthChange?.(true);
      setColabLoginUrl("");
      setColabCode("");
      notify("Đăng nhập Google Colab thành công!", "success");
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Mã xác thực không hợp lệ.",
        "error"
      );
    } finally {
      setColabBusy(false);
    }
  };

  if (loading || !cfg || !secretsSet) {
    return (
      <div className="flex items-center justify-center py-20 text-sm text-slate-400">
        Đang tải cài đặt hệ thống...
      </div>
    );
  }

  const toggleClearSecret = (key: keyof SecretsSet) => {
    setClearSecrets((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  const renderSecretInput = (
    key: keyof SecretsSet,
    placeholder = "Để trống để giữ giá trị hiện tại"
  ) => {
    const isSet = secretsSet[key];
    const markedClear = clearSecrets.has(key);
    return (
      <div>
        <div className="mb-1.5 flex items-center justify-between gap-2">
          <label className="text-xs font-medium text-slate-300">
            {SECRET_LABELS[key]}
          </label>
          <div className="flex items-center gap-2">
            {isSet && !markedClear && (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                <CheckCircle2 className="h-3 w-3" />
                Đã lưu
              </span>
            )}
            {isSet && (
              <button
                type="button"
                onClick={() => toggleClearSecret(key)}
                className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] ${
                  markedClear
                    ? "bg-rose-500/20 text-rose-300"
                    : "text-slate-400 hover:bg-slate-800 hover:text-rose-300"
                }`}
              >
                <Trash2 className="h-3 w-3" />
                {markedClear ? "Sẽ xóa khi lưu" : "Xóa"}
              </button>
            )}
          </div>
        </div>
        <input
          type="password"
          value={cfg[key] ?? ""}
          disabled={markedClear}
          placeholder={
            markedClear
              ? "Sẽ bị xóa khi bấm Lưu"
              : isSet
                ? placeholder
                : "Chưa cấu hình..."
          }
          onChange={(e) => setCfg({ ...cfg, [key]: e.target.value })}
          className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white placeholder:text-slate-600 disabled:opacity-50"
        />
      </div>
    );
  };

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-bold text-white">
            <Settings className="h-5 w-5 text-indigo-400" />
            Cài đặt hệ thống
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Quản lý kết nối Addon, API Keys, Google Colab GPU, thư mục lưu trữ
            và Cloudflare R2.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <a
            href="/legacy"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800 hover:text-white"
          >
            <ExternalLink className="h-3.5 w-3.5" />
            Mở giao diện cũ (/legacy)
          </a>
          <button
            type="button"
            onClick={load}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Làm mới
          </button>
        </div>
      </div>

      {/* Colab Auth Card */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-amber-500/15 text-amber-400">
              <Cloud className="h-5 w-5" />
            </div>
            <div>
              <div className="text-sm font-semibold text-white">
                Kết nối Google Colab GPU
              </div>
              <div className="text-xs text-slate-400">
                Trạng thái:{" "}
                {colabOk ? (
                  <span className="font-medium text-emerald-400">
                    Đã xác thực OAuth2
                  </span>
                ) : (
                  <span className="font-medium text-amber-400">
                    Chưa đăng nhập
                  </span>
                )}
              </div>
            </div>
          </div>
          <button
            type="button"
            disabled={colabBusy}
            onClick={handleStartColabLogin}
            className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-3.5 py-2 text-xs font-semibold text-amber-300 hover:bg-amber-500/20 disabled:opacity-50"
          >
            {colabOk ? "Đăng nhập lại tài khoản khác" : "Đăng nhập Google Colab"}
          </button>
        </div>

        {colabLoginUrl && (
          <form
            onSubmit={handleFinishColabLogin}
            className="mt-4 space-y-3 rounded-xl border border-slate-800 bg-slate-950 p-4"
          >
            <div className="text-xs text-slate-300">
              1. Mở liên kết sau để đăng nhập Google và lấy mã xác thực:
            </div>
            <a
              href={colabLoginUrl}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 text-xs font-medium break-all text-indigo-400 hover:underline"
            >
              <ExternalLink className="h-3.5 w-3.5 shrink-0" />
              {colabLoginUrl}
            </a>
            <div className="text-xs text-slate-300">
              2. Dán mã xác thực vào ô bên dưới:
            </div>
            <div className="flex gap-2">
              <input
                type="text"
                value={colabCode}
                onChange={(e) => setColabCode(e.target.value)}
                placeholder="Nhập mã xác thực..."
                className="flex-1 rounded-xl border border-slate-800 bg-slate-900 px-3 py-2 text-sm text-white"
              />
              <button
                type="submit"
                disabled={colabBusy || !colabCode.trim()}
                className="rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                Xác nhận
              </button>
            </div>
          </form>
        )}
      </div>

      <form onSubmit={handleSave} className="space-y-6">
        {/* Stremio & Subtitles */}
        <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
            <Link2 className="h-4 w-4 text-indigo-400" />
            Nguồn Phim & Phụ Đề (Stremio Addons)
          </h2>
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="sm:col-span-2">
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                AIOMetadata URL (Catalog & Metadata)
              </label>
              <input
                type="text"
                value={cfg.aiometadata_url}
                onChange={(e) =>
                  setCfg({ ...cfg, aiometadata_url: e.target.value })
                }
                placeholder="https://.../manifest.json"
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            {renderSecretInput("aiostreams_url")}
            {renderSecretInput("submaker_url")}
          </div>
        </section>

        {/* AI & Voice Keys */}
        <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
            <KeyRound className="h-4 w-4 text-indigo-400" />
            AI Director, Dịch Phụ Đề & HuggingFace
          </h2>
          <div className="grid gap-4 sm:grid-cols-2">
            {renderSecretInput("gemini_api_key")}
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Gemini Model (Dịch phụ đề)
              </label>
              <input
                type="text"
                value={cfg.gemini_model}
                onChange={(e) =>
                  setCfg({ ...cfg, gemini_model: e.target.value })
                }
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                LLM API Base URL (Voice Director & Truyện)
              </label>
              <input
                type="text"
                value={cfg.llm_api_base_url}
                onChange={(e) =>
                  setCfg({ ...cfg, llm_api_base_url: e.target.value })
                }
                placeholder="https://..."
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            {renderSecretInput("llm_api_key")}
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                LLM Model (Director / Phân vai)
              </label>
              <input
                type="text"
                value={cfg.llm_model}
                onChange={(e) => setCfg({ ...cfg, llm_model: e.target.value })}
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            {renderSecretInput("hf_token")}
          </div>
        </section>

        {/* Colab & Directories */}
        <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
            <FolderOpen className="h-4 w-4 text-indigo-400" />
            Colab GPU, Thư Mục & Mạng LAN
          </h2>
          <div className="grid gap-4 sm:grid-cols-3">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Loại GPU Colab
              </label>
              <select
                value={cfg.colab_gpu}
                onChange={(e) => setCfg({ ...cfg, colab_gpu: e.target.value })}
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              >
                <option value="T4">NVIDIA T4</option>
                <option value="L4">NVIDIA L4</option>
                <option value="A100">NVIDIA A100</option>
              </select>
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Nguồn GPU mặc định
              </label>
              <select
                value={cfg.default_gpu_backend || "auto"}
                onChange={(e) =>
                  setCfg({
                    ...cfg,
                    default_gpu_backend: e.target.value as GpuBackend,
                  })
                }
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              >
                <option value="auto">
                  Tự động (Ưu tiên PC Local, tắt thì Colab)
                </option>
                <option value="local_pc">PC Local (GTX 1080)</option>
                <option value="colab">Google Colab</option>
              </select>
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Model đa ngôn ngữ (Qwen3-TTS)
              </label>
              <select
                value={cfg.qwen3_model_size || "auto"}
                onChange={(e) =>
                  setCfg({
                    ...cfg,
                    qwen3_model_size: e.target.value as
                      | "auto"
                      | "0.6b"
                      | "1.7b",
                  })
                }
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              >
                <option value="auto">
                  Tự động (0.6B trên PC 8GB / Colab T4)
                </option>
                <option value="0.6b">
                  Qwen3-TTS 0.6B (Nhanh, ~4 GB VRAM)
                </option>
                <option value="1.7b">
                  Qwen3-TTS 1.7B (Chất lượng cao, ~9 GB VRAM - Colab)
                </option>
              </select>
            </div>
            <div className="sm:col-span-2">
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Local PC GPU Worker URL (VD: http://192.168.1.x:8790)
              </label>
              <div className="flex flex-wrap gap-2">
                <input
                  type="text"
                  value={cfg.local_gpu_worker_url || ""}
                  onChange={(e) =>
                    setCfg({ ...cfg, local_gpu_worker_url: e.target.value })
                  }
                  placeholder="http://192.168.1.50:8790"
                  className="min-w-[220px] flex-1 rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                />
                <button
                  type="button"
                  disabled={checkingPc}
                  onClick={() => checkPcWorker(cfg.local_gpu_worker_url || "")}
                  className="rounded-xl border border-indigo-500/40 bg-indigo-500/15 px-3 py-2 text-xs font-medium text-indigo-200 hover:bg-indigo-500/25 disabled:opacity-50"
                >
                  {checkingPc ? "Đang kiểm tra..." : "Kiểm tra kết nối PC"}
                </button>
              </div>
              {pcStatus && (
                <p
                  className={`mt-1.5 text-xs ${
                    pcStatus.online ? "text-emerald-400" : "text-amber-400"
                  }`}
                >
                  {pcStatus.online
                    ? `Online (${pcStatus.hostname || "PC"}): ${pcStatus.gpu_name || "NVIDIA GPU"} | VRAM trống: ${pcStatus.vram_free_mb ?? "?"}/${pcStatus.vram_total_mb ?? "?"} MB (${pcStatus.busy ? `Đang chạy ${pcStatus.busy_task}` : "Idle - 0 MB VRAM"})`
                    : `Offline: ${pcStatus.error || "Không kết nối được tới PC Worker"}`}
                </p>
              )}
            </div>
            <div className="sm:col-span-3 space-y-3 rounded-xl border border-slate-800/90 bg-slate-950/60 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-semibold text-indigo-300">
                  Remote TTS API 24/7 (VieNeu-TTS 48 kHz qua HTTP)
                </span>
                <button
                  type="button"
                  disabled={checkingRemoteTts}
                  onClick={() => checkRemoteTts(cfg.remote_tts_url || "")}
                  className="rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-50"
                >
                  {checkingRemoteTts
                    ? "Đang kiểm tra..."
                    : "Kiểm tra kết nối API"}
                </button>
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="sm:col-span-2">
                  <label className="mb-1.5 block text-xs font-medium text-slate-300">
                    Remote TTS API URL (VD: https://voice.selfh.vip)
                  </label>
                  <input
                    type="text"
                    value={cfg.remote_tts_url || ""}
                    onChange={(e) =>
                      setCfg({ ...cfg, remote_tts_url: e.target.value })
                    }
                    placeholder="https://voice.selfh.vip"
                    className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
                  />
                </div>
                {renderSecretInput("remote_tts_cf_client_id")}
                {renderSecretInput("remote_tts_cf_client_secret")}
                <div className="sm:col-span-2">
                  {renderSecretInput("remote_tts_api_key")}
                </div>
              </div>
              {remoteTtsStatus && (
                <p
                  className={`text-xs ${
                    remoteTtsStatus.online
                      ? "text-emerald-400"
                      : "text-amber-400"
                  }`}
                >
                  {remoteTtsStatus.online
                    ? `Online: ${remoteTtsStatus.engine || "VieNeu-TTS"} (${remoteTtsStatus.sample_rate || 48000} Hz · ${remoteTtsStatus.device || "cpu"})`
                    : `Offline: ${remoteTtsStatus.error || "Không kết nối được tới Remote TTS API"}`}
                </p>
              )}
            </div>
            <div className="sm:col-span-3">
              <label className="flex cursor-pointer items-center justify-between rounded-xl border border-slate-800/90 bg-slate-950/60 px-4 py-3">
                <div>
                  <div className="text-xs font-semibold text-white">
                    Cân bằng âm lượng thuyết minh theo thoại gốc (Adaptive Loudness)
                  </div>
                  <div className="mt-0.5 text-[11px] text-slate-400">
                    Tự động dịu xuống khi nhân vật thì thầm/yên tĩnh (-3.5 đến -4.2 dB) và nổi rõ hơn khi hét/hành động (+2.5 đến +3.0 dB), hỗ trợ cả 5.1 và Stereo 2.0.
                  </div>
                </div>
                <input
                  type="checkbox"
                  checked={cfg.adaptive_dub_loudness ?? true}
                  onChange={(e) =>
                    setCfg({ ...cfg, adaptive_dub_loudness: e.target.checked })
                  }
                  className="h-4 w-4 rounded accent-indigo-500"
                />
              </label>
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Phương thức Colab Auth
              </label>
              <select
                value={cfg.colab_auth}
                onChange={(e) =>
                  setCfg({
                    ...cfg,
                    colab_auth: e.target.value as "oauth2" | "adc",
                  })
                }
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              >
                <option value="oauth2">OAuth2 (Colab CLI)</option>
                <option value="adc">ADC</option>
              </select>
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Giới hạn Colab Full (GB)
              </label>
              <input
                type="number"
                step="0.5"
                value={cfg.colab_full_limit_gb}
                onChange={(e) =>
                  setCfg({
                    ...cfg,
                    colab_full_limit_gb: Number(e.target.value),
                  })
                }
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Thư mục Kho phim
              </label>
              <input
                type="text"
                value={cfg.library_dir}
                onChange={(e) =>
                  setCfg({ ...cfg, library_dir: e.target.value })
                }
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Thư mục Giọng mẫu
              </label>
              <input
                type="text"
                value={cfg.voices_dir}
                onChange={(e) => setCfg({ ...cfg, voices_dir: e.target.value })}
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Thư mục Tạm (tmp)
              </label>
              <input
                type="text"
                value={cfg.tmp_dir}
                onChange={(e) => setCfg({ ...cfg, tmp_dir: e.target.value })}
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>

            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                LAN Base URL (tuỳ chọn)
              </label>
              <input
                type="text"
                value={cfg.lan_base_url}
                onChange={(e) =>
                  setCfg({ ...cfg, lan_base_url: e.target.value })
                }
                placeholder="http://192.168.1.x:8787"
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Host
              </label>
              <input
                type="text"
                value={cfg.host}
                onChange={(e) => setCfg({ ...cfg, host: e.target.value })}
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                Port
              </label>
              <input
                type="number"
                value={cfg.port}
                onChange={(e) =>
                  setCfg({ ...cfg, port: Number(e.target.value) })
                }
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
          </div>
        </section>

        {/* R2 Storage */}
        <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
          <h2 className="text-sm font-semibold text-white">
            Cloudflare R2 (Tùy chọn chia sẻ từ xa)
          </h2>
          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                R2 Bucket
              </label>
              <input
                type="text"
                value={cfg.r2_bucket}
                onChange={(e) => setCfg({ ...cfg, r2_bucket: e.target.value })}
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                R2 Endpoint
              </label>
              <input
                type="text"
                value={cfg.r2_endpoint}
                onChange={(e) =>
                  setCfg({ ...cfg, r2_endpoint: e.target.value })
                }
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                R2 Public URL
              </label>
              <input
                type="text"
                value={cfg.r2_public_url}
                onChange={(e) =>
                  setCfg({ ...cfg, r2_public_url: e.target.value })
                }
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="mb-1.5 block text-xs font-medium text-slate-300">
                R2 Max Size (GB)
              </label>
              <input
                type="number"
                step="0.5"
                value={cfg.r2_max_size_gb}
                onChange={(e) =>
                  setCfg({ ...cfg, r2_max_size_gb: Number(e.target.value) })
                }
                className="w-full rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 text-sm text-white"
              />
            </div>
            {renderSecretInput("r2_access_key_id")}
            {renderSecretInput("r2_secret_access_key")}
          </div>
        </section>

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            <Save className="h-4 w-4" />
            {saving ? "Đang lưu..." : "Lưu tất cả cài đặt"}
          </button>
        </div>
      </form>
    </div>
  );
};
