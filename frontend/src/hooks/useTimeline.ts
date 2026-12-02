import { useCallback, useEffect, useRef, useState, type RefObject } from "react";

export interface VideoBindings {
  onPlay: () => void;
  onPause: () => void;
  onSeeked: () => void;
  onLoadedMetadata: () => void;
  onEnded: () => void;
}

export function useTimeline(durationSec: number, videoRef: RefObject<HTMLVideoElement | null>, coupled = true) {
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState<1 | 2 | 4>(1);
  const [videoDuration, setVideoDuration] = useState<number | null>(null);
  const timeRef = useRef(0);
  const playingRef = useRef(false);
  const rateRef = useRef<1 | 2 | 4>(1);
  const seekingVideo = useRef(false);
  const coupledRef = useRef(coupled);

  useEffect(() => {
    coupledRef.current = coupled;
  }, [coupled]);

  useEffect(() => {
    timeRef.current = time;
  }, [time]);
  useEffect(() => {
    playingRef.current = playing;
  }, [playing]);
  useEffect(() => {
    rateRef.current = rate;
  }, [rate]);

  const syncVideo = useCallback(
    (next: number) => {
      const video = videoRef.current;
      if (!coupledRef.current || !video?.src || !Number.isFinite(video.duration) || video.duration <= 0) return;
      if (next <= video.duration) {
        if (Math.abs(video.currentTime - next) > 0.05) {
          seekingVideo.current = true;
          video.currentTime = next;
        }
        return;
      }
      if (video.currentTime < video.duration - 0.05) {
        seekingVideo.current = true;
        video.currentTime = Math.max(0, video.duration - 0.001);
      }
    },
    [videoRef],
  );

  const seek = useCallback(
    (next: number) => {
      const clamped = Math.min(durationSec, Math.max(0, next));
      timeRef.current = clamped;
      setTime(clamped);
      syncVideo(clamped);
      const video = videoRef.current;
      if (playingRef.current && video?.src && clamped < video.duration - 0.05 && video.paused) {
        video.playbackRate = rateRef.current;
        void video.play().catch(() => undefined);
      }
    },
    [durationSec, syncVideo, videoRef],
  );

  const pause = useCallback(() => {
    playingRef.current = false;
    setPlaying(false);
    videoRef.current?.pause();
  }, [videoRef]);

  const play = useCallback(async () => {
    const video = videoRef.current;
    if (!coupledRef.current) {
      if (!video?.src) return;
      if (video.paused) {
        video.playbackRate = rateRef.current;
        await video.play().catch(() => undefined);
      } else {
        video.pause();
      }
      return;
    }
    const canDrive = Boolean(
      coupledRef.current &&
      video?.src && Number.isFinite(video.duration) && timeRef.current < video.duration - 0.05,
    );
    if (canDrive && video) {
      video.playbackRate = rateRef.current;
      if (Math.abs(video.currentTime - timeRef.current) > 0.08) {
        seekingVideo.current = true;
        video.currentTime = timeRef.current;
      }
      try {
        await video.play();
      } catch {
        // The scenario clock still advances if the browser blocks playback.
      }
    }
    playingRef.current = true;
    setPlaying(true);
  }, [videoRef]);

  useEffect(() => {
    if (!playing) return;
    let frame = 0;
    let last = performance.now();
    const loop = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      const video = videoRef.current;
      const videoDriving = Boolean(
        coupledRef.current &&
        video && video.src && !video.paused && !video.ended && timeRef.current < video.duration - 0.001,
      );
      if (videoDriving && video) {
        const next = Math.min(video.currentTime, durationSec);
        timeRef.current = next;
        setTime(next);
      } else {
        let next = timeRef.current + dt * rateRef.current;
        if (next >= durationSec) next = 0;
        timeRef.current = next;
        setTime(next);
      }
      frame = requestAnimationFrame(loop);
    };
    frame = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(frame);
  }, [durationSec, playing, videoRef]);

  useEffect(() => {
    const video = videoRef.current;
    if (video) video.playbackRate = rate;
  }, [rate, videoRef]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target;
      if (
        target instanceof HTMLButtonElement ||
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement
      ) {
        return;
      }
      if (event.code !== "Space") return;
      event.preventDefault();
      if (playingRef.current) pause();
      else void play();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [pause, play]);

  const videoBindings: VideoBindings = {
    onPlay: () => {
      if (!coupledRef.current) return;
      playingRef.current = true;
      setPlaying(true);
    },
    onPause: () => {
      if (!coupledRef.current) return;
      const video = videoRef.current;
      if (!video) return;
      const atEnd = video.ended || (Number.isFinite(video.duration) && video.currentTime >= video.duration - 0.08);
      if (atEnd) return;
      if (timeRef.current <= video.duration + 0.05) {
        playingRef.current = false;
        setPlaying(false);
      }
    },
    onSeeked: () => {
      if (!coupledRef.current) {
        seekingVideo.current = false;
        return;
      }
      const video = videoRef.current;
      if (!video) return;
      if (seekingVideo.current) {
        seekingVideo.current = false;
        return;
      }
      const next = Math.min(Math.max(video.currentTime, 0), durationSec);
      timeRef.current = next;
      setTime(next);
    },
    onLoadedMetadata: () => {
      const video = videoRef.current;
      const duration = video?.duration;
      if (!video || typeof duration !== "number" || !Number.isFinite(duration)) {
        setVideoDuration(null);
        return;
      }
      setVideoDuration(duration);
      if (!coupledRef.current) return;
      syncVideo(timeRef.current);
      if (playingRef.current && timeRef.current < duration - 0.05) {
        video.playbackRate = rateRef.current;
        void video.play().catch(() => undefined);
      }
    },
    onEnded: () => undefined,
  };

  return { time, playing, rate, setRate, videoDuration, play, pause, seek, videoBindings };
}
