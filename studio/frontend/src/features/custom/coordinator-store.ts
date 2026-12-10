// SPDX-License-Identifier: AGPL-3.0-only
// CUSTOM: studio-custom Coordinator mode: which chats are coordinators and their sub-task chats.
import { create } from "zustand";

import {
  fetchCoordinatorState,
  postCancelSubtask,
  putCoordinator,
  putCoordinatorArmed,
  type SubtaskLink,
} from "./coordinator-api";

const FAST_MS = 2_000; // while a sub-task runs, or just after a switch
const SLOW_MS = 15_000;
const BOOST_MS = 20_000;

export const isActiveStatus = (status: SubtaskLink["status"]) =>
  status === "queued" || status === "running";

interface CoordinatorStore {
  available: boolean;
  armed: boolean;
  coordinators: ReadonlySet<string>;
  /** Oldest first, per coordinator chat. */
  byParent: Readonly<Record<string, SubtaskLink[]>>;
  /** child chat id -> its coordinator chat id */
  parentOf: Readonly<Record<string, string>>;
  refresh: () => Promise<void>;
  setEnabled: (threadId: string | null, enabled: boolean) => Promise<void>;
  cancel: (subtaskId: string) => Promise<void>;
  /** Poll quickly for a while, e.g. after the first message of an armed new chat. */
  boost: () => void;
}

let boostUntil = 0;
let timer: ReturnType<typeof setTimeout> | null = null;
let polling = false;

export const useCoordinatorStore = create<CoordinatorStore>((set, get) => ({
  available: false,
  armed: false,
  coordinators: new Set(),
  byParent: {},
  parentOf: {},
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
      coordinators: new Set(state.coordinators),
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
  return Object.values(byParent).some((links) => links.some((l) => isActiveStatus(l.status)));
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
