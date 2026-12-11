// SPDX-License-Identifier: AGPL-3.0-only
// CUSTOM: studio-custom Coordinator mode: sub-task chats nested under their coordinator chat.
import {
  ArrowDown01Icon,
  ArrowRight01Icon,
  Cancel01Icon,
  ShieldAlertIcon,
  ShieldCheckIcon,
  ShieldEllipsisIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useState, type ReactElement } from "react";

import { SidebarMenuButton, SidebarMenuItem } from "@/components/ui/sidebar";
// eslint-disable-next-line no-restricted-imports -- the feature index pulls in lazily-split chunks (build fails)
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
// eslint-disable-next-line no-restricted-imports -- the feature index pulls in lazily-split chunks (build fails)
import type { SidebarItem } from "@/features/chat/hooks/use-chat-sidebar-items";
import { cn } from "@/lib/utils";

import type { SubtaskLink } from "./coordinator-api";
import { ensureCoordinatorPolling, isActiveStatus, isBusyLink, useCoordinatorStore } from "./coordinator-store";

const SHOW_FIRST = 6;

const REVIEW_MARK: Record<string, { icon: typeof ShieldCheckIcon; className: string; text: string }> = {
  reviewing: { icon: ShieldEllipsisIcon, className: "text-nav-fg-muted animate-pulse", text: "reviewing" },
  passed: { icon: ShieldCheckIcon, className: "text-emerald-500", text: "passed" },
  flagged: { icon: ShieldAlertIcon, className: "text-amber-500", text: "flagged issues" },
  error: { icon: ShieldAlertIcon, className: "text-nav-fg-muted", text: "review could not run" },
};

const STATUS_TEXT: Record<SubtaskLink["status"], string> = {
  queued: "Waiting",
  running: "Running",
  done: "Done",
  failed: "Failed",
  cancelled: "Stopped",
  timeout: "Timed out",
};

const STATUS_DOT: Record<SubtaskLink["status"], string> = {
  queued: "bg-amber-400",
  running: "bg-amber-400 animate-pulse",
  done: "bg-emerald-500",
  failed: "bg-red-500",
  cancelled: "bg-zinc-400",
  timeout: "bg-red-500",
};

export type Open = (item: SidebarItem) => void;

function toolsSummary(toolsUsed: string | null): string {
  if (!toolsUsed) return "";
  let names: unknown;
  try {
    names = JSON.parse(toolsUsed);
  } catch {
    return "";
  }
  if (!Array.isArray(names)) return "";
  const counts = new Map<string, number>();
  for (const name of names) if (typeof name === "string") counts.set(name, (counts.get(name) ?? 0) + 1);
  return [...counts].map(([name, n]) => (n > 1 ? `${name} ×${n}` : name)).join(", ");
}

export function CoordinatorRowGroup({
  item,
  variant,
  open,
  children,
}: {
  item: SidebarItem;
  variant: "project" | "recent";
  open: Open;
  children: ReactElement;
}) {
  const hidden = useCoordinatorStore((s) => item.type === "single" && item.id in s.parentOf);
  const links = useCoordinatorStore((s) => s.byParent[item.id]);
  const isCoordinator = useCoordinatorStore((s) => s.coordinators.has(item.id));
  const collapsed = useCoordinatorStore((s) => s.collapsed.has(item.id));
  const [showAll, setShowAll] = useState(false);

  useEffect(() => {
    ensureCoordinatorPolling();
  }, []);

  if (hidden) return null;
  const visibleLinks = (links ?? []).filter((l) => l.child_thread_id);
  if (visibleLinks.length === 0) return children;
  const shown = showAll ? visibleLinks : visibleLinks.slice(-SHOW_FIRST);
  const more = visibleLinks.length - shown.length;
  const busy = visibleLinks.filter(isBusyLink).length;
  const flagged = visibleLinks.filter((l) => l.review_status === "flagged").length;
  const count = `${visibleLinks.length} sub-task${visibleLinks.length === 1 ? "" : "s"}`;
  const summary = [count, busy ? `${busy} running` : null, flagged ? `${flagged} flagged` : null]
    .filter(Boolean)
    .join(" · ");
  const fold = (
    <SidebarMenuItem>
      <button
        type="button"
        data-testid="custom-tree-toggle"
        aria-expanded={!collapsed}
        title={collapsed ? "Show this coordinator's sub-tasks" : "Hide this coordinator's sub-tasks"}
        className={cn(
          "flex h-[calc(22px*var(--ui-space-scale,1))] w-full cursor-pointer items-center gap-1 rounded-full text-left text-ui-12 text-nav-fg-muted hover:text-nav-fg",
          variant === "project" ? "pl-[calc(46px*var(--ui-space-scale,1))]" : "pl-5",
        )}
        onClick={() => useCoordinatorStore.getState().toggleCollapsed(item.id)}
      >
        <HugeiconsIcon icon={collapsed ? ArrowRight01Icon : ArrowDown01Icon} className="size-3.5 shrink-0" strokeWidth={2} />
        <span className="truncate">{summary}</span>
        {busy ? <span aria-hidden className="ml-1 size-1.5 shrink-0 animate-pulse rounded-full bg-amber-400" /> : null}
      </button>
    </SidebarMenuItem>
  );
  if (collapsed) {
    return (
      <>
        {children}
        {fold}
      </>
    );
  }
  return (
    <>
      {children}
      {fold}
      {more > 0 ? (
        <SidebarMenuItem>
          <button
            type="button"
            className={cn(
              "h-[calc(24px*var(--ui-space-scale,1))] w-full cursor-pointer text-left text-ui-13 text-nav-fg-muted hover:underline",
              variant === "project" ? "pl-[calc(56px*var(--ui-space-scale,1))]" : "pl-8",
            )}
            onClick={() => setShowAll(true)}
          >
            Show {more} earlier sub-task{more === 1 ? "" : "s"}
          </button>
        </SidebarMenuItem>
      ) : null}
      {shown.map((link) => (
        <SubtaskRow
          key={link.id}
          link={link}
          parent={item}
          variant={variant}
          open={open}
          coordinatorOn={isCoordinator}
        />
      ))}
    </>
  );
}

function SubtaskRow({
  link,
  parent,
  variant,
  open,
  coordinatorOn,
}: {
  link: SubtaskLink;
  parent: SidebarItem;
  variant: "project" | "recent";
  open: Open;
  coordinatorOn: boolean;
}) {
  const childId = link.child_thread_id as string;
  const isActive = useChatRuntimeStore((s) => s.activeThreadId === childId);
  const active = isActiveStatus(link.status);
  const title = link.title.replace(/^↳\s*/, "");
  const label = `${title} (${STATUS_TEXT[link.status]})`;
  const tools = toolsSummary(link.tools_used);
  const review = REVIEW_MARK[link.review_status ?? ""];
  const tooltip = [
    label,
    link.error,
    tools ? `Tools: ${tools}` : null,
    link.corrects_id ? "Correction of an earlier sub-task" : null,
    review
      ? `Red team: ${review.text}${
          link.review_status === "passed" && link.review_text ? " (minor notes)" : ""
        }${link.review_text && (link.review_status === "flagged" || link.review_status === "passed") ? `\n${link.review_text}` : ""}`
      : null,
  ]
    .filter(Boolean)
    .join("\n");
  return (
    <SidebarMenuItem className="group/subtask-item relative">
      <SidebarMenuButton
        data-testid="custom-subtask-row"
        data-thread-id={childId}
        data-status={link.status}
        isActive={isActive}
        title={tooltip}
        aria-label={label}
        className={cn(
          "sidebar-nav-btn h-[calc(26px*var(--ui-space-scale,1))] cursor-pointer rounded-full py-0 pr-9 text-ui-13 leading-ui-18 tracking-nav",
          variant === "project" ? "pl-[calc(52px*var(--ui-space-scale,1))]" : "pl-7",
          !coordinatorOn && "opacity-80",
        )}
        onClick={() =>
          open({
            type: "single",
            id: childId,
            title: `↳ ${title}`,
            createdAt: link.created_at,
            updatedAt: link.finished_at ?? link.created_at,
            projectId: parent.projectId ?? null,
          })
        }
      >
        <span aria-hidden className="shrink-0 text-nav-fg-muted">↳</span>
        <span className="truncate">{title}</span>
        {review ? (
          <HugeiconsIcon
            icon={review.icon}
            aria-hidden
            strokeWidth={2}
            className={cn("ml-auto size-3.5 shrink-0", review.className)}
          />
        ) : null}
      </SidebarMenuButton>
      <span
        aria-hidden
        className={cn(
          "pointer-events-none absolute right-4 top-1/2 size-2 -translate-y-1/2 rounded-full",
          STATUS_DOT[link.status],
          active && "group-hover/subtask-item:opacity-0",
        )}
      />
      {active ? (
        <button
          type="button"
          aria-label={`Stop sub-task ${title}`}
          title="Stop this sub-task"
          className="absolute right-2.5 top-1/2 flex size-5 -translate-y-1/2 cursor-pointer items-center justify-center rounded-full opacity-0 hover:bg-nav-hover focus-visible:opacity-100 group-hover/subtask-item:opacity-100 [@media(pointer:coarse)]:opacity-100"
          onClick={(event) => {
            event.stopPropagation();
            void useCoordinatorStore.getState().cancel(link.id);
          }}
        >
          <HugeiconsIcon icon={Cancel01Icon} className="size-3.5" strokeWidth={2} />
        </button>
      ) : null}
    </SidebarMenuItem>
  );
}
