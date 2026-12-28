import React, { useCallback, useEffect, useState } from "react";
import { Menu } from "lucide-react";
import { api } from "./api/client";
import {
  AudioPlayerBar,
  type GlobalAudioTrack,
} from "./components/AudioPlayerBar";
import { Sidebar } from "./components/Sidebar";
import { ToastProvider } from "./components/Toast";
import { CastingTab } from "./features/casting/CastingTab";
import { DubbingTab } from "./features/dubbing/DubbingTab";
import { JobsTab } from "./features/jobs/JobsTab";
import { LibraryTab } from "./features/library/LibraryTab";
import { NuvioTab } from "./features/nuvio/NuvioTab";
import { SettingsTab } from "./features/settings/SettingsTab";
import { StoriesTab } from "./features/stories/StoriesTab";
import { TtsStudioTab } from "./features/tts-studio/TtsStudioTab";
import { VoicesTab } from "./features/voices/VoicesTab";
import type {
  ActiveTab,
  JobCreateRequest,
  JobState,
  LibraryItem,
} from "./types/api";

const TAB_TITLES: Record<ActiveTab, string> = {
  dubbing: "Làm phim (Tạo thuyết minh)",
  jobs: "Tiến trình Colab GPU",
  library: "Kho phim",
  casting: "Phân vai thủ công",
  stories: "Phòng thu truyện",
  "tts-studio": "Đọc văn bản (TTS Studio)",
  voices: "Giọng mẫu",
  nuvio: "Nuvio TV",
  settings: "Cài đặt hệ thống",
};

const StudioApp: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ActiveTab>("dubbing");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [audioTrack, setAudioTrack] = useState<GlobalAudioTrack | null>(null);

  const [jobs, setJobs] = useState<JobState[]>([]);
  const [library, setLibrary] = useState<LibraryItem[]>([]);
  const [colabAuthed, setColabAuthed] = useState<boolean | null>(null);

  // Shared state between DubbingTab and CastingTab
  const [castingDraft, setCastingDraft] = useState<JobCreateRequest | null>(
    null
  );
  const [speakerMap, setSpeakerMap] = useState<Record<string, string>>({});
  const [sdhUrl, setSdhUrl] = useState("");
  const [sdhOverrides, setSdhOverrides] = useState<Record<number, string>>({});

  const refreshJobs = useCallback(async (full = false) => {
    const res = await api.listJobs(full);
    setJobs(res.jobs);
  }, []);

  const refreshLibrary = useCallback(async () => {
    const res = await api.listLibrary();
    setLibrary(res.items);
  }, []);

  useEffect(() => {
    refreshJobs().catch(() => {});
    refreshLibrary().catch(() => {});
    api
      .getColabAuth()
      .then((res) => setColabAuthed(res.ok))
      .catch(() => setColabAuthed(false));
  }, [refreshJobs, refreshLibrary]);

  const activeJobsCount = jobs.filter(
    (j) => j.status !== "completed" && j.status !== "failed"
  ).length;

  // Background poll when there are active jobs even if user is on another tab
  useEffect(() => {
    if (activeJobsCount === 0 || activeTab === "jobs") return;
    const timer = setInterval(() => {
      refreshJobs().catch(() => {});
      refreshLibrary().catch(() => {});
    }, 5000);
    return () => clearInterval(timer);
  }, [activeJobsCount, activeTab, refreshJobs, refreshLibrary]);

  return (
    <div className="flex h-screen overflow-hidden bg-slate-950 text-slate-100">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        activeJobsCount={activeJobsCount}
        libraryCount={library.length}
        colabAuthed={colabAuthed}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Header */}
        <header className="flex h-14 shrink-0 items-center justify-between border-b border-slate-800/80 bg-slate-950/90 px-4 backdrop-blur-md md:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white md:hidden"
              aria-label="Mở menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <span className="text-sm font-semibold text-slate-200">
              {TAB_TITLES[activeTab]}
            </span>
          </div>

          <div className="flex items-center gap-2.5 text-xs">
            {activeJobsCount > 0 && (
              <button
                type="button"
                onClick={() => setActiveTab("jobs")}
                className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/15 px-3 py-1 font-medium text-emerald-300 hover:bg-emerald-500/25"
              >
                <span className="h-2 w-2 animate-ping rounded-full bg-emerald-400" />
                {activeJobsCount} job đang chạy
              </button>
            )}
          </div>
        </header>

        {/* Main Content */}
        <main
          className={`flex-1 overflow-y-auto p-4 md:p-6 ${
            audioTrack ? "pb-24" : ""
          }`}
        >
          {activeTab === "dubbing" && (
            <DubbingTab
              externalSpeakerMap={speakerMap}
              externalSdhUrl={sdhUrl}
              externalSdhOverrides={sdhOverrides}
              onOpenCasting={(draft) => {
                setCastingDraft(draft);
                setActiveTab("casting");
              }}
              onJobStarted={() => {
                refreshJobs().catch(() => {});
                setActiveTab("jobs");
              }}
            />
          )}

          {activeTab === "jobs" && (
            <JobsTab
              jobs={jobs}
              onRefresh={refreshJobs}
              onGoToLibrary={() => {
                refreshLibrary().catch(() => {});
                setActiveTab("library");
              }}
            />
          )}

          {activeTab === "library" && (
            <LibraryTab
              items={library}
              onRefresh={refreshLibrary}
              onPlayAudio={setAudioTrack}
            />
          )}

          {activeTab === "casting" && (
            <CastingTab
              draftRequest={castingDraft}
              onApplySpeakerMap={(map, url, overrides) => {
                setSpeakerMap(map);
                setSdhUrl(url);
                setSdhOverrides(overrides);
                setActiveTab("dubbing");
              }}
              onPlayAudio={setAudioTrack}
            />
          )}

          {activeTab === "stories" && (
            <StoriesTab
              onPlayAudio={setAudioTrack}
              onJobStarted={() => {
                refreshJobs().catch(() => {});
              }}
            />
          )}

          {activeTab === "tts-studio" && <TtsStudioTab />}

          {activeTab === "voices" && <VoicesTab onPlayAudio={setAudioTrack} />}

          {activeTab === "nuvio" && <NuvioTab />}

          {activeTab === "settings" && (
            <SettingsTab onColabAuthChange={setColabAuthed} />
          )}
        </main>
      </div>

      <AudioPlayerBar
        track={audioTrack}
        onClose={() => setAudioTrack(null)}
      />
    </div>
  );
};

export const App: React.FC = () => (
  <ToastProvider>
    <StudioApp />
  </ToastProvider>
);

export default App;
