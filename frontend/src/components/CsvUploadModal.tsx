"use client";

import { useEffect, useRef, useState } from "react";
import { FileUp, X, AlertCircle, CheckCircle2 } from "lucide-react";
import type { RunSummary, UploadRunParams } from "@/lib/api";

interface CsvUploadModalProps {
  isOpen: boolean;
  onClose: () => void;
  onUpload: (params: UploadRunParams) => Promise<RunSummary>;
}

function parseColumnRoles(rawText: string): Record<string, string> | undefined {
  const trimmed = rawText.trim();
  if (!trimmed) return undefined;
  if (trimmed.startsWith("{")) {
    const parsed = JSON.parse(trimmed) as Record<string, unknown>;
    const result: Record<string, string> = {};
    for (const [key, val] of Object.entries(parsed)) {
      result[key] = String(val);
    }
    return result;
  }
  const result: Record<string, string> = {};
  for (const part of trimmed.split(",")) {
    const eqIdx = part.indexOf("=");
    if (eqIdx === -1) {
      throw new Error(
        `Invalid role mapping "${part.trim()}". Use "Column=actuator" or valid JSON.`,
      );
    }
    const col = part.slice(0, eqIdx).trim();
    const role = part.slice(eqIdx + 1).trim().toLowerCase();
    if (!col || !role) {
      throw new Error(`Invalid role mapping "${part.trim()}".`);
    }
    result[col] = role;
  }
  return result;
}

export function CsvUploadModal({
  isOpen,
  onClose,
  onUpload,
}: CsvUploadModalProps) {
  const [file, setFile] = useState<File | null>(null);
  const [scenarioName, setScenarioName] = useState("custom_telemetry");
  const [targetVar, setTargetVar] = useState("Failure_Risk");
  const [timestampCol, setTimestampCol] = useState("timestamp");
  const [rolesInput, setRolesInput] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!isOpen) return;
    closeButtonRef.current?.focus();
    const handleKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const handleSubmit = async (ev: React.FormEvent) => {
    ev.preventDefault();
    setErrorMsg(null);
    if (!file) {
      setErrorMsg("Please select a .csv or .json telemetry file.");
      return;
    }

    let columnRoles: Record<string, string> | undefined;
    try {
      columnRoles = parseColumnRoles(rolesInput);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Invalid column roles format.");
      return;
    }

    setSubmitting(true);
    try {
      await onUpload({
        file,
        scenario_name: scenarioName.trim() || "custom_upload",
        target_var: targetVar.trim() || "Failure_Risk",
        timestamp_col: timestampCol.trim() || "timestamp",
        column_roles: columnRoles,
      });
      setFile(null);
      setRolesInput("");
      onClose();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="upload-modal-title"
    >
      <div className="w-full max-w-lg rounded-xl bg-[#19191B] border border-[#EDEDED]/[0.08] shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-6 py-4 border-b border-[#EDEDED]/[0.08]">
          <div className="flex items-center gap-3">
            <FileUp className="h-4 w-4 text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />
            <h2 id="upload-modal-title" className="text-[15px] font-medium text-[#EDEDED]">
              Upload CSV or JSON telemetry
            </h2>
          </div>
          <button
            ref={closeButtonRef}
            type="button"
            onClick={onClose}
            aria-label="Close upload modal"
            className="rounded-lg p-1.5 text-[#85858B] hover:text-[#EDEDED] hover:bg-[#232325] transition-colors duration-150 cursor-pointer"
          >
            <X className="h-4 w-4" strokeWidth={1.5} aria-hidden="true" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-6 space-y-4">
          <div>
            <label
              htmlFor="telemetry-file-input"
              className="block text-xs font-medium text-[#A1A1A6] mb-1.5"
            >
              Telemetry File (.csv or .json)
            </label>
            <input
              id="telemetry-file-input"
              type="file"
              accept=".csv,.json,text/csv,application/json"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="block w-full text-xs text-[#A1A1A6] file:mr-3 file:rounded-lg file:border file:border-[#EDEDED]/[0.08] file:bg-[#232325] file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-[#EDEDED] hover:file:border-[#EDEDED]/20 bg-[#111113] border border-[#EDEDED]/[0.08] rounded-lg p-2 cursor-pointer"
            />
            {file && (
              <p className="mt-1.5 flex items-center gap-1.5 text-xs text-[#4CC38A]">
                <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                <span>
                  {file.name} ({(file.size / 1024).toFixed(1)} KB)
                </span>
              </p>
            )}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div>
              <label
                htmlFor="upload-scenario-name"
                className="block text-xs font-medium text-[#A1A1A6] mb-1"
              >
                Scenario Name
              </label>
              <input
                id="upload-scenario-name"
                type="text"
                value={scenarioName}
                onChange={(e) => setScenarioName(e.target.value)}
                className="w-full rounded-lg bg-[#111113] border border-[#EDEDED]/[0.08] px-3 py-2 text-xs text-[#EDEDED] focus:outline-none focus:border-[#38BDF8]"
                placeholder="custom_telemetry"
              />
            </div>
            <div>
              <label
                htmlFor="upload-target-var"
                className="block text-xs font-medium text-[#A1A1A6] mb-1"
              >
                Target Variable
              </label>
              <input
                id="upload-target-var"
                type="text"
                value={targetVar}
                onChange={(e) => setTargetVar(e.target.value)}
                className="w-full rounded-lg bg-[#111113] border border-[#EDEDED]/[0.08] px-3 py-2 text-xs text-[#EDEDED] focus:outline-none focus:border-[#38BDF8]"
                placeholder="Failure_Risk"
              />
            </div>
            <div>
              <label
                htmlFor="upload-timestamp-col"
                className="block text-xs font-medium text-[#A1A1A6] mb-1"
              >
                Timestamp Column
              </label>
              <input
                id="upload-timestamp-col"
                type="text"
                value={timestampCol}
                onChange={(e) => setTimestampCol(e.target.value)}
                className="w-full rounded-lg bg-[#111113] border border-[#EDEDED]/[0.08] px-3 py-2 text-xs text-[#EDEDED] focus:outline-none focus:border-[#38BDF8]"
                placeholder="timestamp"
              />
            </div>
          </div>

          <div>
            <label
              htmlFor="upload-column-roles"
              className="block text-xs font-medium text-[#A1A1A6] mb-1"
            >
              Column Roles (optional: <code className="text-[#38BDF8]">Col=actuator, Sym=symptom</code> or JSON)
            </label>
            <input
              id="upload-column-roles"
              type="text"
              value={rolesInput}
              onChange={(e) => setRolesInput(e.target.value)}
              className="w-full rounded-lg bg-[#111113] border border-[#EDEDED]/[0.08] px-3 py-2 text-xs font-mono text-[#EDEDED] focus:outline-none focus:border-[#38BDF8]"
              placeholder='Pump_Speed=actuator, Vibration_Alarm=symptom'
            />
          </div>

          {errorMsg && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded-lg bg-[#E5484D]/10 border border-[#E5484D]/30 px-3 py-2.5 text-xs text-[#EDEDED]"
            >
              <AlertCircle className="h-4 w-4 text-[#E5484D] shrink-0 mt-0.5" aria-hidden="true" />
              <span>{errorMsg}</span>
            </div>
          )}

          <div className="flex items-center justify-end gap-2.5 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg bg-[#232325] border border-[#EDEDED]/[0.08] hover:border-[#EDEDED]/20 px-4 py-2 text-xs font-medium text-[#A1A1A6] hover:text-[#EDEDED] transition-colors cursor-pointer"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="rounded-lg bg-[#EDEDED] hover:bg-white disabled:opacity-50 px-4 py-2 text-xs font-medium text-[#141415] transition-colors cursor-pointer"
            >
              {submitting ? "Ingesting & Discovering..." : "Ingest & Discover DAG"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
