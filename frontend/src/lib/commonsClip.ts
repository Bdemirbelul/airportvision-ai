/** Verified from the Wikimedia Commons imageinfo API on 2026-11-20. The license is not taken from the file title. */

export const COMMONS_MIG = {
  datasetId: "commons-mig29k",
  datasetName: "Commons carrier landing candidate",
  videoId: "mig29k-vikrant-r11",
  sessionId: "commons-128490711",
  uploadId: "31130fff-9bf7-4cfd-93b4-22b57b714ce2",
  analysisId: "d7296e71-372f-4271-8c63-fe25e380f9b3",
  sourceUrl: "https://commons.wikimedia.org/wiki/File:Maiden_landing_of_MiG-29K_onboard_Vikrant_(R11).webm",
  provenance:
    "Commons page 128490711. Credit on that page: Indian Navy, https://twitter.com/indiannavy/status/1622892120980787200. Local upload is the stored remux and was not fetched again.",
  license:
    "GODL-India, Government Open Data License - India. Commons UsageTerms retrieved 2026-11-20. https://data.gov.in/sites/default/files/Gazette_Notification_OGDL.pdf",
  recordingConditions: "Commons metadata date 2023-02-07. Camera motion was not established from that metadata.",
  durationSec: 10.077,
  frameRate: 29.97,
} as const;

export function registrationPending(provenance: string, license: string): string | null {
  const missing = [provenance.trim().length < 2 ? "provenance" : null, license.trim().length < 2 ? "license" : null].filter(Boolean);
  if (missing.length === 0) return null;
  return `Registration pending. Missing ${missing.join(" and ")}. Neither field is taken from the file name.`;
}
