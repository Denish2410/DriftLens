// Minimal typed fetch wrapper with bearer auth and one transparent token refresh.

import type { TokenPair } from "../types/api";

export const API_URL: string =
  (import.meta.env.VITE_API_URL as string | undefined) ?? "http://localhost:8000/api/v1";

const REFRESH_KEY = "driftlens.refresh";
let accessToken: string | null = null;
let onLogout: (() => void) | null = null;

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
    public details: Record<string, unknown> = {},
  ) {
    super(message);
  }
}

export function setTokens(tokens: TokenPair | null): void {
  accessToken = tokens?.access_token ?? null;
  try {
    if (tokens) sessionStorage.setItem(REFRESH_KEY, tokens.refresh_token);
    else sessionStorage.removeItem(REFRESH_KEY);
  } catch {
    /* storage unavailable: session lasts until reload */
  }
}

export function hasSession(): boolean {
  try {
    return accessToken !== null || sessionStorage.getItem(REFRESH_KEY) !== null;
  } catch {
    return accessToken !== null;
  }
}

export function setLogoutHandler(fn: () => void): void {
  onLogout = fn;
}

function readRefreshToken(): string | null {
  try {
    return sessionStorage.getItem(REFRESH_KEY);
  } catch {
    return null;
  }
}

async function refresh(): Promise<boolean> {
  const token = readRefreshToken();
  if (!token) return false;
  const res = await fetch(`${API_URL}/auth/refresh`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ refresh_token: token }),
  });
  if (!res.ok) return false;
  setTokens((await res.json()) as TokenPair);
  return true;
}

export interface RequestOptions {
  method?: string;
  body?: unknown;
  form?: FormData;
  raw?: boolean;
}

export async function request<T>(path: string, opts: RequestOptions = {}, retry = true): Promise<T> {
  if (!accessToken && retry && hasSession()) await refresh();
  const headers: Record<string, string> = {};
  if (accessToken) headers.Authorization = `Bearer ${accessToken}`;
  let body: BodyInit | undefined;
  if (opts.form) body = opts.form;
  else if (opts.body !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(opts.body);
  }
  const res = await fetch(`${API_URL}${path}`, { method: opts.method ?? "GET", headers, body });
  if (res.status === 401 && retry && !path.startsWith("/auth/login")) {
    if (await refresh()) return request<T>(path, opts, false);
    setTokens(null);
    onLogout?.();
  }
  if (!res.ok) {
    let payload: { error?: { code?: string; message?: string; details?: Record<string, unknown> } } = {};
    try {
      payload = await res.json();
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(
      res.status,
      payload.error?.code ?? "http_error",
      payload.error?.message ?? `Request failed (${res.status})`,
      payload.error?.details ?? {},
    );
  }
  if (res.status === 204) return undefined as T;
  if (opts.raw) return (await res.text()) as T;
  return (await res.json()) as T;
}

export const api = {
  get: <T>(path: string) => request<T>(path),
  post: <T>(path: string, body?: unknown) => request<T>(path, { method: "POST", body }),
  patch: <T>(path: string, body: unknown) => request<T>(path, { method: "PATCH", body }),
  del: (path: string) => request<void>(path, { method: "DELETE" }),
  upload: <T>(path: string, form: FormData) => request<T>(path, { method: "POST", form }),
  text: (path: string) => request<string>(path, { raw: true }),
};

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) {
    const errors = err.details.errors as { loc: string[]; msg: string }[] | undefined;
    if (errors?.length) return errors.map((e) => `${e.loc.slice(1).join(".")}: ${e.msg}`).join("; ");
    return err.message;
  }
  return err instanceof Error ? err.message : "Unexpected error";
}
