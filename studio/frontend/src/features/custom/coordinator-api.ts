// SPDX-License-Identifier: AGPL-3.0-only
// CUSTOM: studio-custom Coordinator mode, talks to /api/custom (studio/backend/custom/routes.py).
// eslint-disable-next-line no-restricted-imports -- the feature index pulls in lazily-split chunks (build fails)
import { authFetch } from "@/features/auth/api";

export type SubtaskStatus = "queued" | "running" | "done" | "failed" | "cancelled" | "timeout";

export interface SubtaskLink {
  id: string;
  parent_thread_id: string;
  child_thread_id: string | null;
  title: string;
  status: SubtaskStatus;
  error: string | null;
  /** JSON list of tool names in call order, e.g. '["web_search","python"]'. */
  tools_used: string | null;
  created_at: number;
  finished_at: number | null;
}

export interface CoordinatorState {
  coordinators: string[];
  subtasks: SubtaskLink[];
  armed: boolean;
}

async function ok<T>(response: Response): Promise<T> {
  if (!response.ok) throw new Error(`studio-custom: HTTP ${response.status}`);
  return (await response.json()) as T;
}

export async function fetchCoordinatorState(): Promise<CoordinatorState | null> {
  const response = await authFetch("/api/custom/coordinator/state");
  // An official (non-custom) Studio build has no /api/custom: show nothing.
  if (response.status === 404) return null;
  return ok<CoordinatorState>(response);
}

const json = (body: unknown): RequestInit => ({
  method: "PUT",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export async function putCoordinator(threadId: string, enabled: boolean): Promise<boolean> {
  const response = await authFetch(
    `/api/custom/coordinator/${encodeURIComponent(threadId)}`,
    json({ enabled }),
  );
  return (await ok<{ enabled: boolean }>(response)).enabled;
}

export async function putCoordinatorArmed(enabled: boolean): Promise<boolean> {
  const response = await authFetch("/api/custom/coordinator-arm", json({ enabled }));
  return (await ok<{ armed: boolean }>(response)).armed;
}

export async function postCancelSubtask(id: string): Promise<boolean> {
  const response = await authFetch(
    `/api/custom/subtasks/${encodeURIComponent(id)}/cancel`,
    { method: "POST" },
  );
  return (await ok<{ cancelled: boolean }>(response)).cancelled;
}
