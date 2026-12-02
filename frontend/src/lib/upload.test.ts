import { describe, expect, it } from "vitest";
import { validateMp4 } from "./upload.ts";

const limit = 200 * 1024 * 1024;

describe("validateMp4", () => {
  it("accepts an mp4 within the size limit", () => {
    expect(validateMp4({ name: "ramp.mp4", type: "video/mp4", size: 1024 }, limit)).toBeNull();
    expect(validateMp4({ name: "RAMP.MP4", type: "application/octet-stream", size: 10 }, limit)).toBeNull();
    expect(validateMp4({ name: "ramp.mp4", type: "", size: 10 }, limit)).toBeNull();
  });

  it("rejects the wrong extension, type, empty files, and oversized files", () => {
    expect(validateMp4({ name: "notes.txt", type: "video/mp4", size: 10 }, limit)).toMatch(/MP4/);
    expect(validateMp4({ name: "clip.mp4", type: "image/jpeg", size: 10 }, limit)).toMatch(/content type/i);
    expect(validateMp4({ name: "clip.mp4", type: "video/mp4", size: 0 }, limit)).toMatch(/empty/i);
    expect(validateMp4({ name: "clip.mp4", type: "video/mp4", size: limit + 1 }, limit)).toMatch(/exceeds/i);
  });
});
