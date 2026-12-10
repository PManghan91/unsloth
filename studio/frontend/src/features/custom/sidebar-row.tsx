// SPDX-License-Identifier: AGPL-3.0-only
// CUSTOM: studio-custom Coordinator mode: the one function the sidebar's hook line calls.
import type { ReactElement } from "react";

// eslint-disable-next-line no-restricted-imports -- the feature index pulls in lazily-split chunks (build fails)
import type { SidebarItem } from "@/features/chat/hooks/use-chat-sidebar-items";

import { CoordinatorRowGroup, type Open } from "./sidebar-subtasks";

/**
 * Wraps one chat row of the sidebar (hook line in components/app-sidebar.tsx):
 *  - a sub-task chat is hidden at the top level (it shows under its coordinator instead);
 *  - a coordinator chat gets its sub-task chats listed under it, with status and a stop button.
 */
export function customSidebarRow(
  item: SidebarItem,
  variant: "project" | "recent",
  open: Open,
  row: ReactElement,
): ReactElement {
  return (
    <CoordinatorRowGroup key={item.id} item={item} variant={variant} open={open}>
      {row}
    </CoordinatorRowGroup>
  );
}

