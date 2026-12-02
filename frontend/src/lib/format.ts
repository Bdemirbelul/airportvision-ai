import type { Activity } from "../types/scenario.ts";

export const ACTIVITY_LABEL: Record<Activity, string> = {
  parked: "Parked",
  taxiing: "Taxiing",
  taking_off: "Taking off",
  landing: "Landing",
  unknown: "Unknown",
};

export const ACTIVITY_COLOR: Record<Activity, string> = {
  parked: "#3dd68c",
  taxiing: "#f5b942",
  taking_off: "#ff5d73",
  landing: "#5ce1ff",
  unknown: "#93a4c0",
};

export function formatClock(seconds: number): string {
  const safe = Number.isFinite(seconds) ? Math.max(0, seconds) : 0;
  const minutes = Math.floor(safe / 60);
  const remain = safe - minutes * 60;
  const whole = Math.floor(remain);
  const tenth = Math.min(9, Math.floor((remain - whole) * 10));
  return `${String(minutes).padStart(2, "0")}:${String(whole).padStart(2, "0")}.${tenth}`;
}

export function formatSpeed(knots: number): string {
  return `${Math.round(knots)} kt`;
}
