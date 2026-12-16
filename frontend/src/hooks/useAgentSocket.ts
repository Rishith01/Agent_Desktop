import { useCallback, useEffect, useMemo, useReducer, useRef } from "react";
import { socketUrl } from "../lib/config";
import type { ClientMessage, Mode, ServerMessage } from "../lib/protocol";
import { initialState, reducer, type AgentState } from "../lib/store";

export interface SocketLike {
  readyState: number;
  onopen: ((ev: any) => void) | null;
  onclose: ((ev: any) => void) | null;
  onerror: ((ev: any) => void) | null;
  onmessage: ((ev: { data: any }) => void) | null;
  send(data: string): void;
  close(): void;
}

export type SocketFactory = (url: string) => SocketLike;

export interface AgentControls {
  send: (message: ClientMessage) => boolean;
  sendMessage: (text: string) => boolean;
  approve: (callId: string, approved: boolean) => boolean;
  steer: (streamId: string, cutOffset: number, text: string) => boolean;
  setMode: (mode: Mode) => boolean;
  setModel: (route: string | null, pro?: boolean) => boolean;
  setVoice: (enabled: boolean) => boolean;
  record: (action: "start" | "stop" | "cancel") => boolean;
  halt: () => boolean;
  resume: () => boolean;
  forgetRun: (runId: string) => void;
  clearView: () => void;
}

export interface UseAgentSocketOptions {
  url?: string;
  factory?: SocketFactory;
  minDelayMs?: number;
  maxDelayMs?: number;
}

const OPEN = 1;
const defaultFactory: SocketFactory = (url) => new WebSocket(url) as unknown as SocketLike;

export function useAgentSocket(options: UseAgentSocketOptions = {}): [AgentState, AgentControls] {
  const { url = socketUrl(), factory = defaultFactory, minDelayMs = 500, maxDelayMs = 5000 } = options;
  const [state, dispatch] = useReducer(reducer, initialState);
  const socket = useRef<SocketLike | null>(null);

  useEffect(() => {
    let disposed = false;
    let delay = minDelayMs;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const connect = () => {
      if (disposed) return;
      dispatch({ type: "connection", connection: "connecting" });
      let ws: SocketLike;
      try {
        ws = factory(url);
      } catch {
        schedule();
        return;
      }
      socket.current = ws;
      ws.onopen = () => {
        delay = minDelayMs;
        dispatch({ type: "connection", connection: "open" });
      };
      ws.onmessage = (ev) => {
        let message: ServerMessage;
        try {
          message = JSON.parse(String(ev.data));
        } catch {
          return;
        }
        dispatch({ type: "server", message });
      };
      ws.onerror = () => undefined;
      ws.onclose = () => {
        if (socket.current === ws) socket.current = null;
        if (disposed) return;
        dispatch({ type: "connection", connection: "closed" });
        schedule();
      };
    };

    const schedule = () => {
      if (disposed) return;
      timer = setTimeout(connect, delay);
      delay = Math.min(delay * 2, maxDelayMs);
    };

    connect();
    return () => {
      disposed = true;
      clearTimeout(timer);
      const ws = socket.current;
      socket.current = null;
      ws?.close();
    };
  }, [url, factory, minDelayMs, maxDelayMs]);

  const send = useCallback((message: ClientMessage) => {
    const ws = socket.current;
    if (!ws || ws.readyState !== OPEN) return false;
    ws.send(JSON.stringify(message));
    return true;
  }, []);

  const controls = useMemo<AgentControls>(
    () => ({
      send,
      sendMessage: (text) => send({ type: "message", text }),
      approve: (callId, approved) => send({ type: "approval", call_id: callId, approved }),
      steer: (streamId, cutOffset, text) => send({ type: "steer", stream_id: streamId, cut_offset: cutOffset, text }),
      setMode: (mode) => send({ type: "mode", mode }),
      setModel: (route, pro) => send(pro === undefined ? { type: "model", route } : { type: "model", route, pro }),
      setVoice: (enabled) => send({ type: "voice", enabled }),
      record: (action) => send({ type: "record", action }),
      halt: () => send({ type: "halt" }),
      resume: () => send({ type: "resume" }),
      forgetRun: (runId) => dispatch({ type: "forget_run", runId }),
      clearView: () => dispatch({ type: "clear" }),
    }),
    [send],
  );

  return [state, controls];
}
