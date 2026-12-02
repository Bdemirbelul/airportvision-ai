export function apiBase(): string {
  const configured = import.meta.env.VITE_API_BASE_URL?.trim();
  return configured ? configured.replace(/\/$/, "") : "";
}

export function apiUrl(path: string): string {
  return `${apiBase()}${path}`;
}
