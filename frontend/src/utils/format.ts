export function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let val = bytes;
  let idx = 0;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  return `${val.toFixed(idx >= 2 ? 2 : 0)} ${units[idx]}`;
}

export function formatDuration(sec: number): string {
  if (!sec || sec <= 0) return "00:00";
  const s = Math.floor(sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(rem)}` : `${pad(m)}:${pad(rem)}`;
}

export function formatMs(ms: number): string {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  const millis = Math.floor((ms % 1000) / 10);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${String(millis).padStart(2, "0")}`;
}

export function formatRelativeTime(iso: string): string {
  if (!iso) return "";
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return iso;
  const diff = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diff < 60) return `${diff} giây trước`;
  if (diff < 3600) return `${Math.floor(diff / 60)} phút trước`;
  if (diff < 86400) return `${Math.floor(diff / 3600)} giờ trước`;
  return new Date(ts).toLocaleDateString("vi-VN");
}

export type VoiceRegion = "north" | "south" | "standard" | "dynamic";

const NORTH_IDS = new Set([
  "anh khôi",
  "hải đăng",
  "minh quân",
  "mạnh dũng",
  "mai anh",
  "trúc ly",
  "thùy dung",
]);

const SOUTH_IDS = new Set([
  "thái sơn",
  "đức trí",
  "mỹ duyên",
  "ngọc huyền",
]);

const DYNAMIC_IDS = new Set([
  "fenrir",
  "charon",
  "autonoe",
  "callirrhoe",
  "orus",
  "kore",
  "enceladus",
  "algieba",
  "aoede",
  "leda",
  "ly",
  "umbriel",
]);

export function getV8VoiceRegion(voiceId: string): VoiceRegion {
  const key = voiceId.trim().toLowerCase();
  if (NORTH_IDS.has(key)) return "north";
  if (SOUTH_IDS.has(key)) return "south";
  if (DYNAMIC_IDS.has(key)) return "dynamic";
  return "standard";
}

export function getRegionLabel(region: VoiceRegion): string {
  switch (region) {
    case "north":
      return "Miền Bắc";
    case "south":
      return "Miền Nam";
    case "dynamic":
      return "Dynamic";
    default:
      return "Chuẩn";
  }
}

export const JOB_STATUS_LABELS: Record<string, string> = {
  queued: "Đang chờ",
  preparing_sub: "Chuẩn bị phụ đề",
  running_colab: "Đang chạy Colab GPU",
  downloading: "Đang tải từ Colab",
  mixing: "Đang hòa âm",
  exporting: "Đang xuất file",
  muxing: "Đang đóng gói MKV",
  completed: "Hoàn thành",
  failed: "Thất bại",
};

export function formatEpisodeTag(stremioId?: string | null): string {
  if (!stremioId) return "";
  const parts = stremioId.split(":");
  if (parts.length < 3) return "";
  const season = Number(parts[1]);
  const episode = Number(parts[2]);
  if (!Number.isFinite(season) || !Number.isFinite(episode)) return "";
  return `S${String(season).padStart(2, "0")}E${String(episode).padStart(2, "0")}`;
}
