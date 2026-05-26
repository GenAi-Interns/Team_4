import {
  DEFAULT_WORKSPACE_SCOPE,
  getChatStorageKey,
  loadScopedChatState,
} from "./chatService";

describe("chatService scoped state migration", () => {
  const user = { employee_id: "emp-42" };

  beforeEach(() => {
    window.localStorage.clear();
    jest.restoreAllMocks();
  });

  it("migrates legacy flat chat history into the company scope", () => {
    window.localStorage.setItem(
      getChatStorageKey(user),
      JSON.stringify({
        title: "Legacy chat",
        messages: [
          {
            id: "legacy-user",
            role: "user",
            content: "What does the leave policy say?",
            timestamp: "2026-05-12T10:00:00.000Z",
          },
          {
            id: "legacy-assistant",
            role: "assistant",
            content: "Here is the leave summary.",
            timestamp: "2026-05-12T10:00:01.000Z",
          },
        ],
      })
    );

    const state = loadScopedChatState(user);
    const companySession = state.scopes?.[DEFAULT_WORKSPACE_SCOPE]?.sessions?.[0];

    expect(state.activeScope).toBe(DEFAULT_WORKSPACE_SCOPE);
    expect(companySession?.messages).toHaveLength(2);
    expect(companySession?.messages?.[0]?.content).toBe(
      "What does the leave policy say?"
    );
    expect(state.scopes?.personal?.sessions?.length).toBeGreaterThan(0);
    expect(state.scopes?.hybrid?.sessions?.length).toBeGreaterThan(0);
  });

  it("recovers from malformed workspace storage without clearing unrelated keys", () => {
    const workspaceKey = getChatStorageKey(user);
    const authKey = "policygpt-auth";
    const warnSpy = jest.spyOn(console, "warn").mockImplementation(() => {});

    window.localStorage.setItem(workspaceKey, "{broken-json");
    window.localStorage.setItem(authKey, "keep-me");

    const state = loadScopedChatState(user);

    expect(state.scopes?.[DEFAULT_WORKSPACE_SCOPE]?.sessions?.length).toBeGreaterThan(0);
    expect(window.localStorage.getItem(workspaceKey)).toBeNull();
    expect(window.localStorage.getItem(authKey)).toBe("keep-me");
    expect(warnSpy).toHaveBeenCalled();
  });
});
