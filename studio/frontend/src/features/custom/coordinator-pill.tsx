// SPDX-License-Identifier: AGPL-3.0-only
// CUSTOM: studio-custom Coordinator mode: the composer pill that switches it on for this chat.
import { HierarchySquare02Icon, ShieldCheckIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, type ReactNode } from "react";

// eslint-disable-next-line no-restricted-imports -- the feature index pulls in lazily-split chunks (build fails)
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";

import { ensureCoordinatorPolling, useCoordinatorStore } from "./coordinator-store";

/**
 * Off by default. On: this chat only plans, starts sub-task chats (nested under it in the sidebar),
 * reads their results and reports. In a new chat with no id yet, the switch is "armed" and the
 * chat's first message claims it on the server.
 */
export function CoordinatorPill({ glyph }: { glyph: (icon: ReactNode) => ReactNode }) {
  const threadId = useChatRuntimeStore((s) => s.activeThreadId);
  const available = useCoordinatorStore((s) => s.available);
  const on = useCoordinatorStore((s) =>
    threadId ? s.coordinators.has(threadId) : s.armed,
  );
  const previous = useRef<string | null>(threadId);

  useEffect(() => {
    ensureCoordinatorPolling();
  }, []);

  useEffect(() => {
    const store = useCoordinatorStore.getState();
    // A new chat just got its id: the server may be claiming the armed switch right now.
    if (previous.current === null && threadId !== null && store.armed) store.boost();
    else void store.refresh();
    previous.current = threadId;
  }, [threadId]);

  if (!available) return null;
  return (
    <button
      type="button"
      onClick={() => void useCoordinatorStore.getState().setEnabled(threadId, !on)}
      className="composer-pill-btn"
      data-pill-label="Coordinator"
      data-active={on ? "true" : "false"}
      aria-pressed={on}
      aria-label={on ? "Turn off Coordinator mode" : "Turn on Coordinator mode"}
      title={
        on
          ? "Coordinator mode is on: this chat plans and hands the work to sub-task chats."
          : "Coordinator mode: this chat plans and hands the work to sub-task chats, one at a time."
      }
    >
      {glyph(
        <HugeiconsIcon
          icon={HierarchySquare02Icon}
          className="size-[calc(15px*var(--ui-space-scale,1))]"
          strokeWidth={2}
        />,
      )}
      <span>Coordinator</span>
    </button>
  );
}

/**
 * Shown only while Coordinator is on (or armed) for this chat. On by default: a hidden red-teamer
 * checks every sub-task result and the coordinator's draft answer in this tree.
 */
export function RedTeamPill({ glyph }: { glyph: (icon: ReactNode) => ReactNode }) {
  const threadId = useChatRuntimeStore((s) => s.activeThreadId);
  const available = useCoordinatorStore((s) => s.available);
  const coordinatorOn = useCoordinatorStore((s) =>
    threadId ? s.coordinators.has(threadId) : s.armed,
  );
  const on = useCoordinatorStore((s) =>
    threadId ? !s.redTeamOff.has(threadId) : s.armedRedTeam,
  );
  if (!available || !coordinatorOn) return null;
  return (
    <button
      type="button"
      onClick={() => void useCoordinatorStore.getState().setRedTeam(threadId, !on)}
      className="composer-pill-btn"
      data-pill-label="Red team"
      data-active={on ? "true" : "false"}
      aria-pressed={on}
      aria-label={on ? "Turn off the red-teamer" : "Turn on the red-teamer"}
      title={
        on
          ? "Red team is on: a hidden reviewer checks every sub-task result and the final answer in this tree."
          : "Red team is off for this tree."
      }
    >
      {glyph(
        <HugeiconsIcon
          icon={ShieldCheckIcon}
          className="size-[calc(15px*var(--ui-space-scale,1))]"
          strokeWidth={2}
        />,
      )}
      <span>Red team</span>
    </button>
  );
}
