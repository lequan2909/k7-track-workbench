import React, { useEffect, useState } from "react";
import {
  Activity,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Film,
  HardDrive,
  Loader2,
  Play,
  RefreshCw,
  StopCircle,
  Terminal,
  Trash2,
  Users,
  XCircle,
} from "lucide-react";
import { api } from "../../api/client";
import { useToast } from "../../components/Toast";
import type { JobState } from "../../types/api";
import {
  formatEpisodeTag,
  formatRelativeTime,
  JOB_STATUS_LABELS,
} from "../../utils/format";

interface JobsTabProps {
  jobs: JobState[];
  onRefresh: (full?: boolean) => Promise<void>;
  onGoToLibrary: () => void;
}

export const JobsTab: React.FC<JobsTabProps> = ({
  jobs,
  onRefresh,
  onGoToLibrary,
}) => {
  const { notify } = useToast();
  const [expandedLogs, setExpandedLogs] = useState<Record<string, boolean>>({});
  const [fullLogs, setFullLogs] = useState(false);
  const [castReport, setCastReport] = useState<{
    jobId: string;
    data: Record<string, unknown>;
  } | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  useEffect(() => {
    const hasActive = jobs.some(
      (j) => j.status !== "completed" && j.status !== "failed"
    );
    const interval = setInterval(
      () => {
        onRefresh(fullLogs).catch(() => {});
      },
      hasActive ? 2500 : 8000
    );
    return () => clearInterval(interval);
  }, [jobs, fullLogs, onRefresh]);

  const handleCancelJob = async (jobId: string) => {
    setBusyId(jobId);
    try {
      await api.cancelJob(jobId);
      notify("Đã gửi lệnh hủy job.", "info");
      await onRefresh(fullLogs);
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi hủy job.", "error");
    } finally {
      setBusyId(null);
    }
  };

  const handleCancelBatch = async (batchId: string) => {
    setBusyId(batchId);
    try {
      const res = await api.cancelBatch(batchId);
      notify(`Đã hủy ${res.cancelled} tập trong loạt.`, "info");
      await onRefresh(fullLogs);
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Lỗi hủy loạt tập.",
        "error"
      );
    } finally {
      setBusyId(null);
    }
  };

  const handleClearFinished = async () => {
    try {
      const res = await api.clearFinishedJobs();
      notify(`Đã dọn ${res.removed} job đã kết thúc.`, "success");
      await onRefresh(fullLogs);
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi dọn job.", "error");
    }
  };

  const handleDeleteJob = async (jobId: string) => {
    setBusyId(jobId);
    try {
      await api.deleteJob(jobId);
      notify("Đã xóa job.", "success");
      await onRefresh(fullLogs);
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi xóa job.", "error");
    } finally {
      setBusyId(null);
    }
  };

  const formatTempSize = (bytes: number) => {
    if (bytes >= 1024 ** 3 * 0.1) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
    return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  };

  const handleRetryJob = async (jobId: string) => {
    setBusyId(jobId);
    try {
      await api.retryJob(jobId);
      notify("Đã tạo lại job mới để chạy lại từ đầu.", "success");
      await onRefresh(fullLogs);
    } catch (err) {
      notify(err instanceof Error ? err.message : "Không thể chạy lại job này.", "error");
    } finally {
      setBusyId(null);
    }
  };

  const handleResumeJob = async (jobId: string) => {
    setBusyId(jobId);
    try {
      await api.resumeJob(jobId);
      notify("Đang tiếp tục từ checkpoint đã lưu (bỏ qua các bước đã xong).", "success");
      await onRefresh(fullLogs);
    } catch (err) {
      notify(err instanceof Error ? err.message : "Không thể tiếp tục job này.", "error");
    } finally {
      setBusyId(null);
    }
  };

  const handleDeleteCheckpoint = async (jobId: string) => {
    setBusyId(jobId);
    try {
      const res = await api.deleteJobCheckpoint(jobId);
      notify(
        res.freed_bytes > 0
          ? `Đã xóa bộ nhớ tạm (${formatTempSize(res.freed_bytes)}).`
          : "Không có bộ nhớ tạm để xóa.",
        "success"
      );
      await onRefresh(fullLogs);
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi xóa bộ nhớ tạm.", "error");
    } finally {
      setBusyId(null);
    }
  };

  const handleCleanupAllCheckpoints = async () => {
    try {
      const res = await api.cleanupAllCheckpoints();
      notify(
        res.removed > 0
          ? `Đã dọn ${res.removed} thư mục tạm (${formatTempSize(res.freed_bytes)}).`
          : "Không còn bộ nhớ tạm nào.",
        "success"
      );
      await onRefresh(fullLogs);
    } catch (err) {
      notify(err instanceof Error ? err.message : "Lỗi dọn bộ nhớ tạm.", "error");
    }
  };

  const handleViewCast = async (jobId: string) => {
    try {
      const data = await api.getJobCast(jobId);
      setCastReport({ jobId, data });
    } catch (err) {
      notify(
        err instanceof Error ? err.message : "Không có báo cáo phân vai.",
        "info"
      );
    }
  };

  const activeJobs = jobs.filter(
    (j) => j.status !== "completed" && j.status !== "failed"
  );
  const completedJobs = jobs.filter((j) => j.status === "completed");
  const failedJobs = jobs.filter((j) => j.status === "failed");
  const totalCheckpointBytes = failedJobs.reduce(
    (sum, j) => sum + (j.checkpoint?.has_checkpoint ? j.checkpoint.size_bytes : 0),
    0
  );

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-bold text-white">
            <Activity className="h-5 w-5 text-indigo-400" />
            Tiến trình Colab & Xử lý
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Theo dõi thời gian thực các tác vụ thuyết minh phim, đọc truyện và
            thiết kế giọng.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900 px-3 py-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={fullLogs}
              onChange={(e) => {
                setFullLogs(e.target.checked);
                onRefresh(e.target.checked).catch(() => {});
              }}
              className="rounded accent-indigo-500"
            />
            Hiện toàn bộ log
          </label>
          <button
            type="button"
            onClick={() => onRefresh(fullLogs)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Làm mới
          </button>
          {totalCheckpointBytes > 0 && (
            <button
              type="button"
              onClick={handleCleanupAllCheckpoints}
              className="inline-flex items-center gap-1.5 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs font-medium text-amber-300 hover:bg-amber-500/20"
            >
              <HardDrive className="h-3.5 w-3.5" />
              Dọn tạm ({formatTempSize(totalCheckpointBytes)})
            </button>
          )}
          {(completedJobs.length > 0 || failedJobs.length > 0) && (
            <button
              type="button"
              onClick={handleClearFinished}
              className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs font-medium text-rose-300 hover:bg-rose-500/20"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Dọn job đã xong
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="text-xs text-slate-400">Đang chạy</div>
          <div className="mt-1 text-2xl font-bold text-indigo-400">
            {activeJobs.length}
          </div>
        </div>
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="text-xs text-slate-400">Hoàn thành</div>
          <div className="mt-1 text-2xl font-bold text-emerald-400">
            {completedJobs.length}
          </div>
        </div>
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
          <div className="text-xs text-slate-400">Thất bại</div>
          <div className="mt-1 text-2xl font-bold text-rose-400">
            {failedJobs.length}
          </div>
        </div>
      </div>

      {jobs.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-slate-800 bg-slate-900/30 py-16 text-center text-sm text-slate-500">
          Chưa có tiến trình nào. Hãy tạo thuyết minh ở tab Làm phim hoặc đọc
          truyện ở Phòng thu truyện.
        </div>
      ) : (
        <div className="space-y-3">
          {jobs.map((job) => {
            const isActive =
              job.status !== "completed" && job.status !== "failed";
            const isExpanded = !!expandedLogs[job.id];
            const statusText = JOB_STATUS_LABELS[job.status] || job.status;
            const epTag = formatEpisodeTag(job.stremio_id);

            return (
              <div
                key={job.id}
                className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 transition-colors"
              >
                <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      {job.status === "completed" ? (
                        <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
                      ) : job.status === "failed" ? (
                        <XCircle className="h-4 w-4 shrink-0 text-rose-400" />
                      ) : (
                        <Loader2 className="h-4 w-4 shrink-0 animate-spin text-indigo-400" />
                      )}
                      <span className="break-words font-semibold text-white sm:truncate">
                        {job.title}
                      </span>
                      {epTag && !job.title.toUpperCase().includes(epTag) && (
                        <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-emerald-300">
                          {epTag}
                        </span>
                      )}
                      <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-slate-300">
                        {job.kind === "dub"
                          ? "Phim"
                          : job.kind === "story"
                            ? "Truyện"
                            : job.kind === "design"
                              ? "Tạo giọng"
                              : "Kịch bản"}
                      </span>
                      {job.colab_session && (
                        <span className="rounded-full bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] text-amber-300">
                          {job.colab_session}
                        </span>
                      )}
                      {job.source === "nuvio" && (
                        <span className="rounded-full bg-violet-500/15 px-2 py-0.5 text-[11px] text-violet-300">
                          Nuvio TV
                        </span>
                      )}
                    </div>

                    <div className="mt-1.5 flex flex-wrap items-center gap-3 text-xs text-slate-400">
                      <span>{statusText}</span>
                      <span>•</span>
                      <span>{job.progress}%</span>
                      <span>•</span>
                      <span>{formatRelativeTime(job.updated_at)}</span>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    {job.kind === "dub" && (
                      <button
                        type="button"
                        onClick={() => handleViewCast(job.id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
                      >
                        <Users className="h-3.5 w-3.5" />
                        Phân vai
                      </button>
                    )}
                    {job.library_item_id && (
                      <button
                        type="button"
                        onClick={onGoToLibrary}
                        className="inline-flex items-center gap-1 rounded-lg bg-emerald-600/20 px-2.5 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-600/30"
                      >
                        <Film className="h-3.5 w-3.5" />
                        Mở Kho phim
                      </button>
                    )}
                    {isActive && (
                      <button
                        type="button"
                        disabled={busyId === job.id}
                        onClick={() => handleCancelJob(job.id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 disabled:opacity-50"
                      >
                        <StopCircle className="h-3.5 w-3.5" />
                        Hủy
                      </button>
                    )}
                    {isActive && job.batch_id && (
                      <button
                        type="button"
                        disabled={busyId === job.batch_id}
                        onClick={() => handleCancelBatch(job.batch_id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1.5 text-xs font-medium text-amber-300 hover:bg-amber-500/20"
                      >
                        Hủy cả loạt
                      </button>
                    )}
                    {!isActive &&
                      job.status === "failed" &&
                      job.checkpoint?.has_checkpoint &&
                      Boolean(job.request_payload) && (
                        <button
                          type="button"
                          disabled={busyId === job.id}
                          onClick={() => handleResumeJob(job.id)}
                          title={`Kế thừa: ${job.checkpoint.stages.join(", ")}`}
                          className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-50"
                        >
                          <Play className="h-3.5 w-3.5" />
                          Tiếp tục
                        </button>
                      )}
                    {!isActive &&
                      job.status === "failed" &&
                      job.checkpoint?.has_checkpoint && (
                        <button
                          type="button"
                          disabled={busyId === job.id}
                          onClick={() => handleDeleteCheckpoint(job.id)}
                          title={`Đang giữ tạm ${formatTempSize(job.checkpoint.size_bytes)} (${job.checkpoint.stages.join(", ")})`}
                          className="inline-flex items-center gap-1 rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1.5 text-xs font-medium text-amber-300 hover:bg-amber-500/20 disabled:opacity-50"
                        >
                          <HardDrive className="h-3.5 w-3.5" />
                          Xóa tạm ({formatTempSize(job.checkpoint.size_bytes)})
                        </button>
                      )}
                    {!isActive && job.status === "failed" && Boolean(job.request_payload) && (
                      <button
                        type="button"
                        disabled={busyId === job.id}
                        onClick={() => handleRetryJob(job.id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-1.5 text-xs font-medium text-indigo-300 hover:bg-indigo-500/20 disabled:opacity-50"
                      >
                        <RefreshCw className="h-3.5 w-3.5" />
                        Làm lại
                      </button>
                    )}
                    {!isActive && (
                      <button
                        type="button"
                        disabled={busyId === job.id}
                        onClick={() => handleDeleteJob(job.id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 disabled:opacity-50"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                        Xóa
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() =>
                        setExpandedLogs((prev) => ({
                          ...prev,
                          [job.id]: !prev[job.id],
                        }))
                      }
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
                    >
                      <Terminal className="h-3.5 w-3.5" />
                      Logs ({job.log_count ?? job.logs.length})
                      {isExpanded ? (
                        <ChevronUp className="h-3.5 w-3.5" />
                      ) : (
                        <ChevronDown className="h-3.5 w-3.5" />
                      )}
                    </button>
                  </div>
                </div>

                {/* Progress bar */}
                <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full transition-all duration-500 ${
                      job.status === "failed"
                        ? "bg-rose-500"
                        : job.status === "completed"
                          ? "bg-emerald-500"
                          : "bg-indigo-500"
                    }`}
                    style={{ width: `${Math.max(2, job.progress)}%` }}
                  />
                </div>

                {job.error && (
                  <div className="mt-2.5 rounded-xl border border-rose-500/30 bg-rose-950/40 px-3 py-2 text-xs text-rose-200">
                    {job.error}
                  </div>
                )}

                {isExpanded && (
                  <div className="mt-3 max-h-64 overflow-y-auto rounded-xl border border-slate-800 bg-slate-950 p-3 font-mono text-[11px] leading-relaxed text-slate-300">
                    {job.logs.length === 0 ? (
                      <div className="text-slate-500">Chưa có log.</div>
                    ) : (
                      job.logs.map((line, idx) => (
                        <div key={idx} className="whitespace-pre-wrap">
                          {line}
                        </div>
                      ))
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {castReport && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs">
          <div className="max-h-[80vh] w-full max-w-2xl overflow-hidden rounded-2xl border border-slate-800 bg-slate-900 shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
              <h3 className="text-sm font-semibold text-white">
                Báo cáo phân vai Job {castReport.jobId}
              </h3>
              <button
                type="button"
                onClick={() => setCastReport(null)}
                className="rounded-lg px-2 py-1 text-xs text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                Đóng
              </button>
            </div>
            <pre className="max-h-[65vh] overflow-auto p-5 font-mono text-xs text-slate-300">
              {JSON.stringify(castReport.data, null, 2)}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
};
