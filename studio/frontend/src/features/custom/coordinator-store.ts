// SPDX-License-Identifier: AGPL-3.0-only
// CUSTOM: studio-custom Coordinator mode: which chats are coordinators and their sub-task chats.
import { create } from "zustand";

import {
  fetchCoordinatorState,
  postCancelSubtask,
  putArmedRedTeam,
  putCoordinator,
  putCoordinatorArmed,
  putRedTeam,
  type SubtaskLink,
} from "./coordinator-api";

const FAST_MS = 2_000; // while a sub-task runs, or just after a switch
const SLOW_MS = 15_000;
const BOOST_MS = 20_000;

export const isActiveStatus = (status: SubtaskLink["status"]) =>
  status === "queued" || status === "running";

/** Still working: running, or done but its red-team review is still going. */
export const isBusyLink = (link: SubtaskLink) =>
  isActiveStatus(link.status) || link.review_status === "reviewing";

interface CoordinatorStore {
  available: boolean;
  armed: boolean;
  armedRedTeam: boolean;
  coordinators: ReadonlySet<string>;
  /** Coordinator trees with the red-teamer switched off (on by default). */
  redTeamOff: ReadonlySet<string>;
  /** Oldest first, per coordinator chat. */
  byParent: Readonly<Record<string, SubtaskLink[]>>;
  /** child chat id -> its coordinator chat id */
  parentOf: Readonly<Record<string, string>>;
  /** Coordinator trees folded in the sidebar (kept in this browser). */
  collapsed: ReadonlySet<string>;
  toggleCollapsed: (threadId: string) => void;
  refresh: () => Promise<void>;
  setEnabled: (threadId: string | null, enabled: boolean) => Promise<void>;
  setRedTeam: (threadId: string | null, enabled: boolean) => Promise<void>;
  cancel: (subtaskId: string) => Promise<void>;
  /** Poll quickly for a while, e.g. after the first message of an armed new chat. */
  boost: () => void;
}

const COLLAPSED_KEY = "studio-custom:collapsed-coordinators";

function loadCollapsed(): Set<string> {
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(COLLAPSED_KEY) : null;
    const ids: unknown = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(ids) ? ids.filter((id): id is string => typeof id === "string") : []);
  } catch {
    return new Set();
  }
}

function saveCollapsed(ids: ReadonlySet<string>) {
  try {
    localStorage.setItem(COLLAPSED_KEY, JSON.stringify([...ids].slice(-500)));
  } catch {
    // storage full or blocked: folding still works for this session
  }
}

let boostUntil = 0;
let timer: ReturnType<typeof setTimeout> | null = null;
let polling = false;

export const useCoordinatorStore = create<CoordinatorStore>((set, get) => ({
  available: false,
  armed: false,
  armedRedTeam: true,
  coordinators: new Set(),
  redTeamOff: new Set(),
  byParent: {},
  parentOf: {},
  collapsed: loadCollapsed(),
  toggleCollapsed(threadId) {
    const next = new Set(get().collapsed);
    if (next.has(threadId)) next.delete(threadId);
    else next.add(threadId);
    set({ collapsed: next });
    saveCollapsed(next);
  },
  async refresh() {
    let state;
    try {
      state = await fetchCoordinatorState();
    } catch {
      return; // keep the last good view; the next poll retries
    }
    if (state === null) {
      set({ available: false });
      return;
    }
    const byParent: Record<string, SubtaskLink[]> = {};
    const parentOf: Record<string, string> = {};
    for (const link of [...state.subtasks].reverse()) {
      (byParent[link.parent_thread_id] ??= []).push(link);
      if (link.child_thread_id) parentOf[link.child_thread_id] = link.parent_thread_id;
    }
    set({
      available: true,
      armed: state.armed,
      armedRedTeam: state.armed_red_team ?? true,
      coordinators: new Set(state.coordinators),
      redTeamOff: new Set(state.red_team_off ?? []),
      byParent,
      parentOf,
    });
  },
  async setEnabled(threadId, enabled) {
    if (threadId) {
      const next = new Set(get().coordinators);
      if (enabled) next.add(threadId);
      else next.delete(threadId);
      set({ coordinators: next });
      await putCoordinator(threadId, enabled).catch(() => undefined);
    } else {
      set({ armed: enabled });
      await putCoordinatorArmed(enabled).catch(() => undefined);
    }
    await get().refresh();
  },
  async setRedTeam(threadId, enabled) {
    if (threadId) {
      const next = new Set(get().redTeamOff);
      if (enabled) next.delete(threadId);
      else next.add(threadId);
      set({ redTeamOff: next });
      await putRedTeam(threadId, enabled).catch(() => undefined);
    } else {
      set({ armedRedTeam: enabled });
      await putArmedRedTeam(enabled).catch(() => undefined);
    }
    await get().refresh();
  },
  async cancel(subtaskId) {
    await postCancelSubtask(subtaskId).catch(() => undefined);
    get().boost();
  },
  boost() {
    boostUntil = Date.now() + BOOST_MS;
    schedule(0);
  },
}));

function anyActive(): boolean {
  const { byParent } = useCoordinatorStore.getState();
  return Object.values(byParent).some((links) => links.some(isBusyLink));
}

function schedule(delay: number) {
  if (timer !== null) clearTimeout(timer);
  timer = setTimeout(tick, delay);
}

async function tick() {
  timer = null;
  if (typeof document === "undefined" || document.visibilityState !== "hidden") {
    await useCoordinatorStore.getState().refresh();
  }
  const fast = anyActive() || Date.now() < boostUntil;
  schedule(fast ? FAST_MS : SLOW_MS);
}

/** Starts the shared poll once; every user of the store calls this. */
export function ensureCoordinatorPolling() {
  if (polling) return;
  polling = true;
  schedule(0);
  if (typeof document !== "undefined") {
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible") schedule(0);
    });
  }
}
