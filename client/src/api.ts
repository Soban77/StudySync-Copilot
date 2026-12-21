const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:4000";

type UnauthorizedHandler = (message: string) => void;
let unauthorizedHandler: UnauthorizedHandler | null = null;

export class ApiError extends Error {
  constructor(message: string, public readonly status: number, public readonly payload?: unknown) {
    super(message);
    this.name = "ApiError";
  }
}

export function setUnauthorizedHandler(handler: UnauthorizedHandler): () => void {
  unauthorizedHandler = handler;
  return () => {
    if (unauthorizedHandler === handler) unauthorizedHandler = null;
  };
}

export function getToken(): string | null {
  return localStorage.getItem("study-token");
}

export async function apiRequest(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  const requiresAuth = !path.startsWith("/api/auth/");
  const token = getToken();
  if (requiresAuth && token) headers.set("Authorization", `Bearer ${token}`);
  else headers.delete("Authorization");
  const response = await fetch(`${API_URL}${path}`, { ...init, headers });
  if (response.status === 401 && requiresAuth && getToken() === token) {
    let message = "Authentication required.";
    try {
      const body = await response.clone().json() as { error?: string };
      message = body.error ?? message;
    } catch {
      // Use a safe auth message if the server response is not JSON.
    }
    unauthorizedHandler?.(message);
    throw new ApiError("", response.status);
  }
  return response;
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("Content-Type", "application/json");
  const response = await apiRequest(path, { ...init, headers });
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    let payload: unknown;
    try {
      payload = await response.json();
      const body = payload as { error?: string };
      message = body.error ?? message;
    } catch {
      // Keep the status-based message for non-JSON error responses.
    }
    throw new ApiError(message, response.status, payload);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export function getRoomRecap(roomId: string) {
  return api<import("./types").RoomRecap>(`/api/rooms/${encodeURIComponent(roomId)}/recap`);
}

export function catchMeUp(roomId: string) {
  return api<import("./types").CatchUpRecap>(`/api/rooms/${encodeURIComponent(roomId)}/recap/catch-me-up`, {
    method: "POST",
    body: JSON.stringify({}),
  });
}

export async function uploadRoomDocument(roomId: string, file: File, allowDuplicate = false) {
  const form = new FormData();
  form.append("file", file);
  form.append("allowDuplicate", String(allowDuplicate));
  return apiRequest(`/api/rooms/${encodeURIComponent(roomId)}/documents`, { method: "POST", body: form });
}

export { API_URL };
