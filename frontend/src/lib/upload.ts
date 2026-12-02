export const DEFAULT_MAX_UPLOAD_BYTES = 209_715_200;

export function validateMp4(
  file: { name: string; type: string; size: number },
  maxBytes: number,
): string | null {
  if (!file.name.toLowerCase().endsWith(".mp4")) {
    return "Only MP4 files are accepted.";
  }
  const type = file.type.toLowerCase().split(";")[0]?.trim() ?? "";
  if (type && type !== "video/mp4" && type !== "application/octet-stream" && type !== "application/mp4") {
    return "The file content type is not video/mp4.";
  }
  if (file.size <= 0) {
    return "The file is empty.";
  }
  if (file.size > maxBytes) {
    return `File exceeds the ${Math.floor(maxBytes / (1024 * 1024))} MB limit.`;
  }
  return null;
}

export function errorDetail(payload: unknown, fallback: string): string {
  if (!payload || typeof payload !== "object") return fallback;
  const detail = (payload as { detail?: unknown }).detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (item && typeof item === "object" && "msg" in item) return String(item.msg);
        return String(item);
      })
      .join("; ");
  }
  return fallback;
}
