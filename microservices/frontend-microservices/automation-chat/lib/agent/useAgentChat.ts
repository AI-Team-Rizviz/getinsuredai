"use client";
import type { PlatformReply } from "../voice/protocol";

import { useCallback, useEffect, useRef, useState } from "react";
import { useNotify } from "@/components/NotificationContext";
import { DEFAULT_LOCALE, LOCALE_COOKIE } from "@/lib/i18n/config";
import type { AgentMessage, AgentStreamEvent, OrganizationEmployee, PendingInterrupt, ProcessStep, QuickAction } from "./types";

function newId(): string {
  return typeof crypto !== "undefined" && crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2);
}

function authHeaders(): Record<string, string> {
  if (typeof window === "undefined") return {};
  const token = localStorage.getItem("jwt_token");
  const tenantId = localStorage.getItem("tenant_id");
  const headers: Record<string, string> = {};
  if (token) headers["Authorization"] = `Bearer ${token}`;
  if (tenantId) headers["X-Tenant-Id"] = tenantId;
  return headers;
}

function currentRole(): string {
  return typeof window !== "undefined" ? localStorage.getItem("user_role") || "Agent" : "Agent";
}

/** The UI language (shared cookie, see lib/i18n/config.ts): the agent replies in it. */
function currentLocale(): string {
  if (typeof document === "undefined") return DEFAULT_LOCALE;
  const match = document.cookie.match(new RegExp(`(?:^|; )${LOCALE_COOKIE}=([^;]*)`));
  return match ? match[1] : DEFAULT_LOCALE;
}

interface UseAgentChatOptions {
  storageKey: string;
  welcomeMessage?: AgentMessage;
  // Fired when a tool asks the browser to open a page (and optionally pop a
  // specific record). Navigation is a component concern — the hook only
  // relays. `embed` distinguishes the one case (a journey mid pre-underwriting)
  // that should open in the chat's inline case view instead of a new tab.
  onNavigate?: (route: string, entityId: string, highlight: boolean, embed?: boolean) => void;
  // A tool created a customer with a Draft proposal and wants the proposal steps
  // run in the chat. Fired once the reply has finished streaming, so the steps
  // land after the assistant's own message rather than racing it.
  // A family's proposal is found by `family.familyGroupId`; `family.caseNumbers` are its member cases.
  onProposalJourney?: (customerId: string, name: string, family?: FamilyJourney) => void;
  // A tool created a corporate with its policy, classes and employees (demo data). Fired once the reply has finished
  // streaming, so the summary and its "Continue" button land after the assistant's own sentence.
  onOrganizationEnrolled?: (org: EnrolledOrganization) => void;
  // Fired when a regenerate rewinds the conversation, with the id of the last message that was kept — its buttons must
  // be usable again, and anything the page tracked about the steps that were dropped is stale.
  onRewound?: (lastKeptMessageId: string | undefined) => void;
}

/** A family proposal: its shared quote is found by `familyGroupId`; `cases` are the members' underwriting cases. */
export interface FamilyJourney {
  familyGroupId: string;
  caseNumbers: string[];
  /** Set when members were enrolled from the form: which policy, and whether each member has their own (life bundle). */
  familyPolicyId?: string;
  isLifeBundle?: boolean;
  cases: { case_id: string; case_number: string; name: string; relationship: string }[];
}

/** A corporate the chat has just created and enrolled (demo data), ready for the group scheme to carry on. */
export interface EnrolledOrganization {
  organization_id: string; master_policy_id?: string; name: string; employee_count: number;
  plan_label?: string; class_count?: number; demo?: boolean; employees?: OrganizationEmployee[];
}

export function useAgentChat({ storageKey, welcomeMessage, onNavigate, onProposalJourney, onOrganizationEnrolled, onRewound }: UseAgentChatOptions) {
  const { notify } = useNotify();
  const threadStorageKey = `${storageKey}_thread_id`;
  const onNavigateRef = useRef(onNavigate);
  onNavigateRef.current = onNavigate;
  const onProposalJourneyRef = useRef(onProposalJourney);
  onProposalJourneyRef.current = onProposalJourney;
  const onOrganizationEnrolledRef = useRef(onOrganizationEnrolled);
  onOrganizationEnrolledRef.current = onOrganizationEnrolled;
  const pendingOrganizationRef = useRef<EnrolledOrganization | null>(null);
  const onRewoundRef = useRef(onRewound);
  onRewoundRef.current = onRewound;
  const pendingProposalJourneyRef = useRef<{ customerId: string; name: string; family?: FamilyJourney } | null>(null);

  const [messages, setMessages] = useState<AgentMessage[]>(() => {
    if (typeof window === "undefined") return welcomeMessage ? [welcomeMessage] : [];
    try {
      const saved = localStorage.getItem(storageKey);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      }
    } catch {
      // ignore
    }
    return welcomeMessage ? [welcomeMessage] : [];
  });
  const [isLoading, setIsLoading] = useState(false);
  const [pendingInterrupt, setPendingInterrupt] = useState<PendingInterrupt | null>(null);
  // Live process-graph of the current turn. Cleared when a new turn starts,
  // kept on screen after "done" so the user can review what just ran.
  const [steps, setSteps] = useState<ProcessStep[]>([]);
  // Backend-driven recommendations for THIS turn ("View Lead", "Create
  // Proposal", …) — each tool result carries a quick_actions set; the freshest
  // one becomes the chips under the input. Survives page reloads so the
  // suggestions don't vanish mid-journey.
  const [turnActions, setTurnActions] = useState<QuickAction[]>(() => {
    if (typeof window === "undefined") return [];
    try {
      return JSON.parse(localStorage.getItem(`${storageKey}_actions`) || "[]");
    } catch {
      return [];
    }
  });
  const threadIdRef = useRef<string>("");
  const pendingAssessmentRef = useRef<any>(null);
  const pendingQuickActionsRef = useRef<QuickAction[] | null>(null);
  const pendingFamilyMembersRef = useRef<any>(null);
  // The user message whose turn is currently streaming — stamped on every reply the agent writes in it.
  const turnUserIdRef = useRef<string | null>(null);

  useEffect(() => {
    if (typeof window === "undefined") return;
    // Avoid synchronously writing the entire transcript on every token.
    const timer = window.setTimeout(() => {
      localStorage.setItem(storageKey, JSON.stringify(messages));
    }, isLoading ? 200 : 0);
    return () => window.clearTimeout(timer);
  }, [messages, storageKey, isLoading]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    localStorage.setItem(`${storageKey}_actions`, JSON.stringify(turnActions));
  }, [turnActions, storageKey]);

  // Chunks share a message ID and append to one bubble. The final snapshot
  // reconciles its text, including retries and non-streaming fallbacks.
  const handleEvent = useCallback(
    (evt: AgentStreamEvent) => {
      switch (evt.type) {
        case "token": {
          if (evt.content) {
            const assessment = pendingAssessmentRef.current;
            const quickActions = pendingQuickActionsRef.current;
            const familyMembers = pendingFamilyMembersRef.current;
            const turnUserId = turnUserIdRef.current;
            setMessages((prev) => {
              const messageId = evt.message_id ? `agent:${evt.message_id}` : undefined;
              const existing = messageId ? prev.findIndex((m) => m.id === messageId) : -1;
              if (existing >= 0) {
                const copy = [...prev];
                copy[existing] = { ...copy[existing], text: evt.delta ? copy[existing].text + evt.content : evt.content };
                return copy;
              }
              const last = prev[prev.length - 1];
              if (!messageId && last && last.role === "assistant" && last.text === evt.content) {
                return prev;
              }
              const copy = [...prev];
              // Move the assessment (only) from any previous message in this turn to
              // the final token bubble. quickActions are deliberately NOT migrated
              // off older messages any more — a confirm/clarify interrupt's own
              // buttons (Yes/Cancel, Individual/Corporate/Family, …) must stay on
              // that message exactly as answered, not vanish because a later,
              // unrelated quick_actions event arrived for the next step.
              if (assessment) {
                for (let i = copy.length - 1; i >= 0; i--) {
                  if (copy[i].role === "user") break;
                  if (copy[i].role === "assistant" && copy[i].assessment) {
                    copy[i] = { ...copy[i] };
                    delete copy[i].assessment;
                  }
                }
              }
              if (familyMembers) {
                for (let i = copy.length - 1; i >= 0; i--) {
                  if (copy[i].role === "user") break;
                  if (copy[i].role === "assistant" && copy[i].familyMembers) {
                    copy[i] = { ...copy[i] };
                    delete copy[i].familyMembers;
                  }
                }
              }
              copy.push({
                id: messageId || newId(),
                role: "assistant",
                text: evt.content,
                turnUserId: turnUserId || undefined,
                assessment: assessment || undefined,
                quickActions: quickActions || undefined,
                familyMembers: familyMembers || undefined,
              });
              return copy;
            });
            pendingAssessmentRef.current = null;
            pendingQuickActionsRef.current = null;
            pendingFamilyMembersRef.current = null;
          }
          break;
        }

        case "message_discard":
          setMessages((prev) => prev.filter((m) => m.id !== `agent:${evt.message_id}`));
          break;

        case "interrupt": {
          const toolCall = evt.tool_call;
          if (evt.kind === "client_execute") {
            setPendingInterrupt({ kind: "client_execute", toolCall });
            break;
          }
          const kind = evt.kind;
          const question = evt.question || (kind === "confirm" ? "Proceed?" : "Could you clarify?");
          const quickActions: QuickAction[] | undefined =
            evt.custom_actions ||
            (kind === "confirm"
              ? (evt.options || ["Yes", "Cancel"]).map((label) => ({ label, actionType: "confirm", payload: label }))
              : kind === "clarify" && evt.options
              ? evt.options.map((label) => ({ label, actionType: "submit", payload: label }))
              : undefined);
          setPendingInterrupt(
            kind === "confirm"
              ? { kind: "confirm", canRevise: evt.can_revise, question, options: evt.options, toolCall }
              : { kind: "clarify", canRevise: evt.can_revise, question, options: evt.options, toolCall }
          );
          setMessages((prev) => {
            const last = prev[prev.length - 1];
            if (last && last.role === "assistant" && last.text === question) {
              const copy = [...prev];
              copy[copy.length - 1] = { ...last, quickActions: quickActions || last.quickActions };
              return copy;
            }
            return [...prev, { id: newId(), role: "assistant", text: question, quickActions }];
          });
          break;
        }

        case "action_completed": {
          const actionResult = {
            toolName: evt.tool_name,
            entityType: evt.entity_type,
            entityId: evt.entity_id,
            route: evt.route,
            label: evt.label,
          };
          setMessages((prev) => {
            const copy = [...prev];
            for (let i = copy.length - 1; i >= 0; i--) {
              if (copy[i].role === "assistant") {
                copy[i] = { ...copy[i], actionResult };
                break;
              }
            }
            return copy;
          });
          notify(`✅ ${evt.label}`, true, evt.route);
          break;
        }

        case "quick_actions":
          // Buffered here so the token handler above attaches these to the
          // NEW bubble it's about to create for this turn's reply.
          pendingQuickActionsRef.current = evt.actions;
          setMessages((prev) => {
            const last = prev[prev.length - 1];
            // Backfill onto the current bubble only if it has no actions of
            // its own yet — never overwrite an interrupt's already-answered
            // Yes/Cancel (or similar) with this turn's next-step suggestions.
            if (last && last.role === "assistant" && !last.quickActions) {
              const copy = [...prev];
              copy[copy.length - 1] = { ...last, quickActions: evt.actions };
              return copy;
            }
            return prev;
          });
          // Also set turnActions for the floating panel (filter out upload actions
          // since they are already attached to the specific message bubble)
          setTurnActions(evt.actions ? evt.actions.filter((a: any) => a.actionType !== "upload") : []);
          break;

        case "step":
          // Upsert by id: a step arrives "active" first, then settles to
          // "done"/"error". A settle for an id we never saw (e.g. after an
          // interrupt/resume where the "active" fired in the previous stream)
          // is inserted directly in its settled state.
          const updateSteps = (prevSteps: ProcessStep[]) => {
            const idx = prevSteps.findIndex((s) => s.id === evt.id);
            if (idx === -1) return [...prevSteps, { id: evt.id, label: evt.label, status: evt.status }];
            const copy = [...prevSteps];
            copy[idx] = { ...copy[idx], status: evt.status, label: evt.label };
            return copy;
          };
          setSteps((prev) => updateSteps(prev));
          setMessages((prev) => {
            const copy = [...prev];
            for (let i = copy.length - 1; i >= 0; i--) {
              if (copy[i].role === "assistant") {
                copy[i] = { ...copy[i], steps: updateSteps(copy[i].steps || []) };
                break;
              }
            }
            return copy;
          });
          break;

        case "navigate":
          onNavigateRef.current?.(evt.route, evt.entity_id, evt.highlight, evt.embed);
          break;

        case "proposal_journey":
          pendingProposalJourneyRef.current = {
            customerId: evt.customer_id, name: evt.name,
            family: evt.family_group_id ? { familyGroupId: evt.family_group_id, familyPolicyId: evt.family_policy_id, caseNumbers: evt.case_numbers ?? [], cases: evt.cases ?? [] } : undefined,
          };
          break;

        case "organization_enrolled": {
          const { type: _t, ...org } = evt;
          pendingOrganizationRef.current = org;
          break;
        }

        case "assessment":
          pendingAssessmentRef.current = evt.assessment;
          // Also attach to the current message just in case no token event follows
          setMessages((prev) => {
            const copy = [...prev];
            for (let i = copy.length - 1; i >= 0; i--) {
              if (copy[i].role === "assistant") {
                copy[i] = { ...copy[i], assessment: evt.assessment };
                break;
              }
            }
            return copy;
          });
          break;

        case "family_members":
          pendingFamilyMembersRef.current = evt.family_members;
          setMessages((prev) => {
            const copy = [...prev];
            for (let i = copy.length - 1; i >= 0; i--) {
              if (copy[i].role === "assistant") {
                copy[i] = { ...copy[i], familyMembers: evt.family_members };
                break;
              }
            }
            return copy;
          });
          break;

        case "done": {
          const pending = pendingProposalJourneyRef.current;
          if (pending) {
            pendingProposalJourneyRef.current = null;
            onProposalJourneyRef.current?.(pending.customerId, pending.name, pending.family);
          }
          const enrolled = pendingOrganizationRef.current;
          if (enrolled) {
            pendingOrganizationRef.current = null;
            onOrganizationEnrolledRef.current?.(enrolled);
          }
          break;
        }

        case "error":
          setMessages((prev) => [...prev, { id: newId(), role: "assistant", text: `⚠️ ${evt.message}` }]);
          break;
      }
    },
    [notify]
  );

  const consumeStream = useCallback(
    async (res: Response, resumeProbe?: AbortSignal): Promise<PlatformReply> => {
      const reply: PlatformReply = {message: ""};
      if (!res.ok || !res.body) {
        const body = await res.json().catch(() => null);
        const message = typeof body?.detail === "string"
          ? body.detail
          : "Error connecting to the server. Please try again.";
        if (!resumeProbe) {
          setMessages((prev) => [...prev, { id: newId(), role: "assistant", text: `⚠️ ${message}` }]);
          setIsLoading(false);
        }
        return {message, error: "connection_failed"};
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      const visibleReplies = new Map<string | undefined, string>();
      let hasActions = false;
      let buffer = "";

      const consumeEvent = (frame: string) => {
        const data = frame.split(/\r?\n/)
          .filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5).trimStart()).join("\n");
        if (!data) return;
        let event: AgentStreamEvent;
        try {
          event = JSON.parse(data);
        } catch {
          return;
        }
        // The mount-time check can finish after the user starts a new turn.
        if (resumeProbe && (resumeProbe.aborted || turnUserIdRef.current || event.type !== "interrupt")) return;
        handleEvent(event);
        if (event.type === "token" && event.content) {
          const prefix = event.delta ? visibleReplies.get(event.message_id) ?? "" : "";
          visibleReplies.set(event.message_id, prefix + event.content);
        } else if (event.type === "message_discard") {
          visibleReplies.delete(event.message_id);
        } else if (event.type === "quick_actions") {
          hasActions = event.actions.length > 0;
        } else if (event.type === "interrupt") {
          reply.pending = event.kind;
          reply.options = event.options;
          reply.message = event.question || (event.kind === "client_execute" ? "Please finish the form or upload shown in the chat." : "Please answer the question shown in the chat.");
        } else if (event.type === "error") {
          reply.message = event.message;
          reply.error = event.message;
        }
      };
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const parts = buffer.split(/\r?\n\r?\n/);
          buffer = parts.pop() ?? "";
          parts.forEach(consumeEvent);
        }
        consumeEvent(buffer + decoder.decode());
        if (!reply.error && !reply.pending) {
          reply.message = Array.from(visibleReplies.values()).filter((value) => value.trim()).join("\n\n");
          if (!resumeProbe && !reply.message) {
            reply.message = hasActions ? "Choose an action below to continue." : "I didn’t receive a reply. Please try again.";
            if (!hasActions) reply.error = "empty_reply";
            handleEvent({ type: "token", content: reply.message });
          }
        }
      } finally {
        reader.releaseLock();
        if (!resumeProbe) setIsLoading(false);
      }
      return reply.message ? reply : {...reply, message: "The result is shown in your chat."};
    },
    [handleEvent]
  );

  // Mount-time check: if this thread is paused at an interrupt (e.g. the user
  // reloaded the page mid-question), redisplay it instead of losing it.
  useEffect(() => {
    if (typeof window === "undefined") return;
    let tid = localStorage.getItem(threadStorageKey);
    if (!tid) {
      tid = newId();
      localStorage.setItem(threadStorageKey, tid);
    }
    threadIdRef.current = tid;

    const probe = new AbortController();
    fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ thread_id: tid, role: currentRole(), locale: currentLocale() }),
      signal: probe.signal,
    })
      .then((res) => consumeStream(res, probe.signal))
      .catch(() => {});
    return () => probe.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const send = useCallback(
    async (text: string, attachments?: { name: string, url: string }[], source?: "voice") => {
      if ((!text.trim() && (!attachments || attachments.length === 0)) || isLoading) return;
      setPendingInterrupt(null);
      setSteps([]);
      setTurnActions([]);
      
      let msgText = text.trim();
      const userId = newId();
      turnUserIdRef.current = userId;
      setMessages((prev) => [...prev, { id: userId, role: "user", text: msgText, attachments }]);
      setIsLoading(true);
      try {
        const payload: any = { thread_id: threadIdRef.current, message: text.trim(), role: currentRole(), locale: currentLocale() };
        if (attachments && attachments.length > 0) {
            payload.attachments = attachments;
        }
        const res = await fetch(source === "voice" ? "/api/voice/stream" : "/api/chat/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json", ...authHeaders() },
          body: JSON.stringify(payload),
        });
        return await consumeStream(res);
      } catch {
        setMessages((prev) => [...prev, { id: newId(), role: "assistant", text: "⚠️ Error connecting to the server. Please try again." }]);
        setIsLoading(false);
        return {message: "The platform connection failed. Please retry.", error: "connection_failed"} as PlatformReply;
      }
    },
    [isLoading, consumeStream]
  );

  const resolveInterrupt = useCallback(
    async (resumeValue: any, source?: "voice", typedText?: string) => {
      if (!pendingInterrupt) return;
      setPendingInterrupt(null);
      // An answer typed into the input box (rather than a button click) is something the user said: show it, or the
      // agent's reply to it appears with nothing before it.
      if (typedText) setMessages((prev) => [...prev, { id: newId(), role: "user", text: typedText }]);
      // A resume continues the same turn, so the process graph keeps growing
      // rather than restarting — but the "Waiting for you" node is now
      // answered, so settle it instead of leaving it pulsing forever.
      setSteps((prev) => prev.map((s) => (s.id.startsWith("wait:") && s.status === "active" ? { ...s, status: "done" } : s)));
      // Clear stale turnActions from a prior step, same as send() does — a
      // message with no quickActions of its own falls back to turnActions
      // for its buttons, and a leftover set from a previous turn must not
      // bleed onto an unrelated reply.
      setTurnActions([]);
      setIsLoading(true);
      try {
        const res = await fetch(source === "voice" ? "/api/voice/resume" : "/api/chat/resume", {
          method: "POST",
          headers: { "Content-Type": "application/json", ...authHeaders() },
          body: JSON.stringify({ thread_id: threadIdRef.current, resume_value: resumeValue }),
        });
        return await consumeStream(res);
      } catch {
        setMessages((prev) => [...prev, { id: newId(), role: "assistant", text: "⚠️ Error connecting to the server. Please try again." }]);
        setIsLoading(false);
        return {message: "The platform connection failed. Please retry.", error: "connection_failed"} as PlatformReply;
      }
    },
    [pendingInterrupt, consumeStream]
  );

    const loadChat = useCallback((loadedMessages: AgentMessage[], loadedActions: QuickAction[]) => {
    setMessages(loadedMessages);
    setTurnActions(loadedActions);
    setPendingInterrupt(null);
    setSteps([]);
  }, []);

  // For scenarios the client already knows the outcome of deterministically
  // (e.g. all pre-underwriting gates just cleared, observed directly via the
  // embedded case view) — appends a real assistant message with real
  // quick_actions straight into the conversation, no LLM round-trip. Asking
  // the model to "present exactly these two buttons" is unreliable: it can
  // narrate them as plain text instead of actually calling the tool that
  // would produce clickable ones.
  const addAssistantMessage = useCallback((text: string, quickActions?: QuickAction[], extras?: Partial<AgentMessage>) => {
    setMessages((prev) => [...prev, { id: newId(), role: "assistant", text, quickActions, clientSide: true, ...extras }]);
    if (quickActions?.length) {
      setTurnActions(quickActions.filter((a) => a.actionType !== "upload"));
    }
  }, []);

  // Replace parts of an existing message in place (a live card refreshing itself) without adding a new one.
  const patchMessage = useCallback((id: string, patch: Partial<AgentMessage>) => {
    setMessages((prev) => prev.map((m) => (m.id === id ? { ...m, ...patch } : m)));
  }, []);

  // GPT-style "regenerate from here": everything after this point is dropped and the flow carries on from it.
  //  - A reply the agent wrote: the conversation is rewound to the message that asked for it and that message is asked
  //    again (the agent's own memory of the thread is rewound too — see /chat/stream `regenerate`).
  //  - A step the browser produced (proposal steps, the underwriting checklist, results summaries): there is nothing to
  //    re-ask, so it steps back to the message before it, whose buttons come alive again.
  // Records already created or approved by earlier steps are not undone.
  const regenerate = useCallback(
    async (messageId: string) => {
      if (isLoading) return;
      const idx = messages.findIndex((m) => m.id === messageId);
      if (idx < 0 || messages[idx].role !== "assistant") return;
      setPendingInterrupt(null);
      setSteps([]);

      // Only a reply the agent itself wrote can be re-asked, and only back to the message that started its turn.
      // Everything else — browser steps, and chats saved before replies were stamped — steps back one message instead,
      // so a stray click can never wipe a conversation.
      const turnStart = messages[idx].turnUserId ? messages.findIndex((m) => m.id === messages[idx].turnUserId) : -1;
      if (messages[idx].clientSide || turnStart < 0) {
        const kept = messages.slice(0, idx);
        const last = kept[kept.length - 1];
        // Un-pick the button that led here, so the choices on that message can be made again.
        const restored = last ? kept.slice(0, -1).concat({ ...last, selections: undefined }) : kept;
        setMessages(restored);
        setTurnActions(last?.quickActions ? last.quickActions.filter((a) => a.actionType !== "upload") : []);
        onRewoundRef.current?.(last?.id);
        return;
      }

      const u = turnStart;
      const asked = messages[u];
      const occurrence = messages.slice(0, u).filter((m) => m.role === "user" && m.text === asked.text).length;
      turnUserIdRef.current = asked.id;
      onRewoundRef.current?.(asked.id);
      setMessages(messages.slice(0, u + 1));
      setTurnActions([]);
      setIsLoading(true);
      try {
        const payload: any = { thread_id: threadIdRef.current, message: asked.text, role: currentRole(), locale: currentLocale(), regenerate: true, occurrence };
        if (asked.attachments?.length) payload.attachments = asked.attachments;
        const res = await fetch("/api/chat/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json", ...authHeaders() },
          body: JSON.stringify(payload),
        });
        await consumeStream(res);
      } catch {
        setMessages((prev) => [...prev, { id: newId(), role: "assistant", text: "⚠️ Error connecting to the server. Please try again." }]);
        setIsLoading(false);
      }
    },
    [isLoading, messages, consumeStream]
  );

  const recordSelection = useCallback((messageId: string, actionIdx: number, label: string) => {
    setMessages((prev) =>
      prev.map((m) => (m.id === messageId ? { ...m, selections: { ...m.selections, [actionIdx]: label } } : m))
    );
  }, []);

  const clearChat = useCallback(() => {
    const tid = newId();
    localStorage.setItem(threadStorageKey, tid);
    threadIdRef.current = tid;
    setMessages(welcomeMessage ? [welcomeMessage] : []);
    setPendingInterrupt(null);
    setSteps([]);
    setTurnActions([]);
    localStorage.removeItem(storageKey);
    localStorage.removeItem(`${storageKey}_actions`);
  }, [storageKey, threadStorageKey, welcomeMessage]);

  return { messages, send, resolveInterrupt, isLoading, pendingInterrupt, clearChat, loadChat, steps, turnActions, addAssistantMessage, patchMessage, recordSelection, regenerate };
}
