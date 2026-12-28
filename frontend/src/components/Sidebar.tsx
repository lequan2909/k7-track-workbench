import React from "react";
import {
  Activity,
  BookOpen,
  Clapperboard,
  Film,
  Mic,
  Mic2,
  Settings,
  Tv,
  Users,
  X,
} from "lucide-react";
import type { ActiveTab } from "../types/api";

interface SidebarProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  activeJobsCount: number;
  libraryCount: number;
  colabAuthed: boolean | null;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

interface NavItem {
  id: ActiveTab;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  badge?: number;
  badgeActive?: boolean;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeTab,
  onSelectTab,
  activeJobsCount,
  libraryCount,
  colabAuthed,
  mobileOpen,
  onCloseMobile,
}) => {
  const groups: { title: string; items: NavItem[] }[] = [
    {
      title: "Sản xuất",
      items: [
        { id: "dubbing", label: "Làm phim", icon: Clapperboard },
        {
          id: "jobs",
          label: "Tiến trình Colab",
          icon: Activity,
          badge: activeJobsCount > 0 ? activeJobsCount : undefined,
          badgeActive: activeJobsCount > 0,
        },
        {
          id: "library",
          label: "Kho phim",
          icon: Film,
          badge: libraryCount > 0 ? libraryCount : undefined,
        },
      ],
    },
    {
      title: "Chỉnh sửa & Đọc truyện",
      items: [
        { id: "casting", label: "Phân vai thủ công", icon: Users },
        { id: "stories", label: "Phòng thu truyện", icon: BookOpen },
        { id: "tts-studio", label: "Đọc văn bản", icon: Mic2 },
      ],
    },
    {
      title: "Giọng & Cấu hình",
      items: [
        { id: "voices", label: "Giọng mẫu", icon: Mic },
        { id: "nuvio", label: "Nuvio TV", icon: Tv },
        { id: "settings", label: "Cài đặt hệ thống", icon: Settings },
      ],
    },
  ];

  const content = (
    <div className="flex h-full w-64 flex-col border-r border-slate-800/80 bg-slate-950/95">
      <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-4">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow-lg shadow-indigo-500/20">
            <Clapperboard className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-white">
              Nuvio Dub Studio
            </div>
            <div className="text-[11px] text-slate-400">
              Thuyết minh Tiếng Việt
            </div>
          </div>
        </div>
        <button
          type="button"
          onClick={onCloseMobile}
          className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white md:hidden"
          aria-label="Đóng menu"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav className="flex-1 space-y-5 overflow-y-auto px-3 py-4">
        {groups.map((group) => (
          <div key={group.title}>
            <div className="mb-1.5 px-2.5 text-[11px] font-semibold tracking-wider text-slate-500 uppercase">
              {group.title}
            </div>
            <div className="space-y-1">
              {group.items.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      onSelectTab(item.id);
                      onCloseMobile();
                    }}
                    className={`flex w-full items-center justify-between rounded-xl px-3 py-2.5 text-left text-sm font-medium transition-colors ${
                      active
                        ? "bg-indigo-500/15 text-indigo-300 ring-1 ring-indigo-500/30"
                        : "text-slate-300 hover:bg-slate-900 hover:text-white"
                    }`}
                  >
                    <span className="flex items-center gap-2.5">
                      <Icon
                        className={`h-4 w-4 ${
                          active ? "text-indigo-400" : "text-slate-400"
                        }`}
                      />
                      {item.label}
                    </span>
                    {item.badge !== undefined && (
                      <span
                        className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                          item.badgeActive
                            ? "animate-pulse bg-emerald-500/20 text-emerald-300"
                            : "bg-slate-800 text-slate-300"
                        }`}
                      >
                        {item.badge}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      <div className="border-t border-slate-800/80 p-3">
        <div className="flex items-center justify-between rounded-xl bg-slate-900/80 px-3 py-2 text-xs">
          <span className="text-slate-400">Colab GPU</span>
          {colabAuthed === null ? (
            <span className="text-slate-500">Đang kiểm tra...</span>
          ) : colabAuthed ? (
            <span className="flex items-center gap-1.5 font-medium text-emerald-400">
              <span className="h-2 w-2 rounded-full bg-emerald-400" />
              Đã kết nối
            </span>
          ) : (
            <button
              type="button"
              onClick={() => {
                onSelectTab("settings");
                onCloseMobile();
              }}
              className="flex items-center gap-1.5 font-medium text-amber-400 hover:underline"
            >
              <span className="h-2 w-2 rounded-full bg-amber-400" />
              Chưa đăng nhập
            </button>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden shrink-0 md:block">{content}</aside>
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex md:hidden">
          <div
            className="fixed inset-0 bg-black/60 backdrop-blur-xs"
            onClick={onCloseMobile}
          />
          <div className="relative z-10 h-full">{content}</div>
        </div>
      )}
    </>
  );
};
