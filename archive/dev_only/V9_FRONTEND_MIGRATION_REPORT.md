# PolicyGPT V9 Frontend Integration Report

Verification date: 2026-05-13

## Scope

This pass treated `PolicyGPT-version9` as the frontend layout donor and kept the current PolicyGPT V8 backend/runtime as the operational core.

The specific goal of this correction pass was to stop mounting V9 surfaces inside leftover V8 composition wrappers and to make the active visible workspace follow one donor-driven layout hierarchy.

## Root Cause Confirmed

The previous migration was visually unstable because the current workspace still had multiple active layout systems at the same time.

Confirmed conflicts:

- V9 chat/header/sidebar surfaces were still being rendered inside a diverged V8 composition tree
- `EmployeeChat.jsx` used a custom `assistantWorkspace*` split system instead of the donor chat split
- `WorkspaceSidebar.jsx` had diverged into a floating overlay history drawer instead of the donor inline history panel
- `theme.css` still gave `workspaceContentChat` extra desktop padding, which wrapped the chat shell in a second spacing container
- the current theme also contained later workspace overrides that were designed around the diverged shell, not the clean donor composition

Visible symptoms explained by those conflicts:

- overlapping panels
- duplicated spacing
- floating source panel behavior
- collapsed content widths
- nested scroll confusion
- broken responsive split behavior

## Donor Layout Hierarchy Used

The active frontend hierarchy was corrected back toward the donor structure:

- `WorkspaceShell`
- `WorkspaceSidebar`
- `Header`
- `workspaceContentChat`
- donor-style `TopBar`
- donor-style chat row
- donor-style inline source viewer column

The frontend no longer uses the previous floating sidebar history overlay or the custom assistant split wrapper as the primary chat composition.

## Full Layout Findings

Compared layout/composition across:

- `policy-ui/src/app/AppRoutes.jsx`
- `policy-ui/src/layout/WorkspaceShell.jsx`
- `policy-ui/src/layout/WorkspaceSidebar.jsx`
- `policy-ui/src/layout/Header.jsx`
- `policy-ui/src/pages/EmployeeDashboard.jsx`
- `policy-ui/src/pages/HRWorkspace.jsx`
- `policy-ui/src/pages/AdminDashboard.jsx`
- `policy-ui/src/pages/EmployeeChat.jsx`
- `policy-ui/src/styles/theme.css`

Primary conclusions:

- `WorkspaceShell.jsx` was already close enough to donor structure to preserve, with V8 loading guards and diagnostics left intact
- `Header.jsx` could stay on the donor-style surface without touching V8 auth/session logic
- `WorkspaceSidebar.jsx` had to be replaced compositionally because the overlay history drawer was not donor behavior
- `EmployeeChat.jsx` had to be replaced compositionally because the custom `assistantWorkspace*` shell was the main source of split-layout drift
- `workspaceContentChat` had to be restored to donor desktop spacing behavior so the shell itself becomes the only chat wrapper

## Reused V9 Frontend Surfaces

Direct donor reuse or donor-structure restoration:

- `policy-ui/src/components/rag/TopBar.jsx`
- donor sidebar hierarchy restored in:
  - `policy-ui/src/layout/WorkspaceSidebar.jsx`
- donor header layout restored in:
  - `policy-ui/src/layout/Header.jsx`
- donor chat split structure restored in:
  - `policy-ui/src/pages/EmployeeChat.jsx`
- donor evaluation route restored:
  - `/evaluation-dashboard`
- donor voice assistant account links restored in:
  - `policy-ui/src/pages/EmployeeDashboard.jsx`
  - `policy-ui/src/pages/HRWorkspace.jsx`
  - `policy-ui/src/pages/AdminDashboard.jsx`

## Adapted Files

Frontend files updated for the corrected donor-first composition:

- `policy-ui/src/layout/WorkspaceSidebar.jsx`
  - replaced floating history overlay behavior with the donor inline history panel
  - kept current V8-safe history/session props and account link support
- `policy-ui/src/pages/EmployeeChat.jsx`
  - replaced the custom assistant split hierarchy with a donor-style full-height chat row
  - kept V8-safe message rendering, guarded scroll following, regenerate support, retry/degraded handling, uploads, and mode switching
- `policy-ui/src/chat/DocumentViewerPane.jsx`
  - added a donor-style inline source viewer column backed by the current safe PDF viewer
- `policy-ui/src/styles/theme.css`
  - restored donor desktop `workspaceContentChat` behavior
  - removed the extra chat wrapper padding from the active desktop shell

Previously adapted frontend files retained from the earlier pass:

- `policy-ui/src/app/AppRoutes.jsx`
- `policy-ui/src/layout/Header.jsx`
- `policy-ui/src/pages/EmployeeDashboard.jsx`
- `policy-ui/src/pages/HRWorkspace.jsx`
- `policy-ui/src/pages/AdminDashboard.jsx`
- `policy-ui/src/services/analyticsService.js`
- `policy-ui/src/services/hrService.js`
- `policy-ui/src/services/evaluateService.js`

## Preserved V8 Source Of Truth

The following remained operational source of truth and were not replaced by donor internals:

- V8 backend runtime
- V8 auth/session model
- V8 RAG/Qdrant flow
- V8 document/indexing APIs
- V8 chat APIs and server history APIs
- V8 guarded async refresh logic in `useAssistantWorkspace`
- V8 request mutation hook `useRequestInbox`
- V8 route diagnostics / loading guards / error boundaries

Key preserved files:

- `policy-ui/src/hooks/useAssistantWorkspace.js`
- `policy-ui/src/hooks/useRequestInbox.js`
- `policy-ui/src/services/chatService.js`
- `policy-ui/src/services/policyService.js`
- `policy-ui/src/services/documentService.js`
- `policy-ui/src/services/authService.js`
- `policy-ui/src/app/RouteDiagnostics.jsx`
- `policy-ui/src/app/LoadingScreen.jsx`
- `policy-ui/src/app/ErrorBoundary.jsx`

## Layout Conflicts Removed

Removed or deactivated from the active visible hierarchy:

- floating sidebar history drawer composition
- custom `assistantWorkspaceShell` chat composition as the primary chat layout
- extra desktop `workspaceContentChat` wrapper padding
- duplicate donor-inside-V8 chat panel nesting

Still intentionally preserved behind the layout layer where needed:

- guarded refresh suppression while generating
- degraded/retry UX
- safe message/session hydration
- document refresh guards
- route-level diagnostics
- admin error boundaries

## API Mappings

Frontend remains bound to the current V8 API surface:

- Auth
  - `POST /auth/login`
  - `POST /auth/register`
  - `GET /auth/me`
- Chat
  - `POST /ask`
  - `POST /sources`
  - `GET /chat-history`
  - `POST /chat-history/rename`
  - `POST /chat-history/delete`
- Documents
  - `GET /documents`
  - `GET /documents/company`
  - `GET /documents/personal`
  - `POST /upload`
  - `POST /documents/delete`
  - `POST /documents/reindex`
  - `POST /documents/update`
- HR Requests
  - `GET /hr/requests`
  - `POST /hr/requests`
  - `POST /hr/reply`
  - `POST /hr/requests/status`
- Analytics
  - `GET /analytics/admin`
  - `GET /analytics/hr`
- Evaluation
  - `POST /evaluate`

## Database Mappings

Preserved document flow:

- `policy_documents`
- existing indexing / upload / reindex flow

Preserved chat flow:

- `chat_history`

Important blocker:

- the current backend HR implementation still persists request threads through backend `/hr/*` endpoints backed by `chat_history`
- the frontend no longer uses localStorage to fake HR persistence
- full compliance with `hr_requests` and `hr_replies` tables cannot be completed in a frontend-only pass because those backend tables/models/routes do not exist in the current V8 backend

## Validation

Completed:

- `npm test -- --watchAll=false`
  - passed: `2/2`
- `npm run build`
  - passed
  - CRA still reported the pre-existing non-blocking evaluation warning set during build output

Not fully completed in this pass:

- browser-driven verification for every route/button
- manual resize verification in a live browser viewport
- full click-through of:
  - `/admin/chat`
  - `/hr/chat`
  - `/employee/chat`
  - `/admin/requests`
  - `/hr/requests`
  - `/employee/requests`
  - analytics pages
  - sidebar collapse
  - history restore
  - source panel open/close

## Remaining Technical Debt

- HR request storage is still backend-limited by the current V8 implementation using `chat_history`
- the evaluation dashboard remains donor-derived and still shows non-blocking CRA warning noise during build output
- full browser verification is still recommended to confirm there are no remaining visual regressions on:
  - sidebar collapse/expand
  - source preview open/close on small screens
  - chat history restore after route changes
  - request reply/status flows under the donor shell

## Rollback Instructions

If you need to undo only this corrected layout integration pass:

1. Revert:
   - `policy-ui/src/layout/WorkspaceSidebar.jsx`
   - `policy-ui/src/pages/EmployeeChat.jsx`
   - `policy-ui/src/styles/theme.css`
2. Remove donor-layout viewer addition if desired:
   - `policy-ui/src/chat/DocumentViewerPane.jsx`
3. If you want to roll back the earlier donor restoration pass as well, also revert:
   - `policy-ui/src/app/AppRoutes.jsx`
   - `policy-ui/src/layout/Header.jsx`
   - `policy-ui/src/pages/EmployeeDashboard.jsx`
   - `policy-ui/src/pages/HRWorkspace.jsx`
   - `policy-ui/src/pages/AdminDashboard.jsx`
   - `policy-ui/src/services/analyticsService.js`
   - `policy-ui/src/services/hrService.js`
   - `policy-ui/src/services/evaluateService.js`
