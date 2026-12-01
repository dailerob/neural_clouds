// Renders the cloud fly-around movie frame by frame in the viewer and uploads PNGs to movie/frame_server.py.
// Paste into the viewer page served by frame_server.py, then: renderMovie({ run: "clouds3", spp: 64 }).
// Options: start/end or frames: [...] (a subset), dist, camEl, camAz0, sunAz0, camRev, sunRev, clouds.
// Progress: window.movie. Encode afterwards with movie/encode.py (Blender).
window.renderMovie = async function (o) {
  const V = window.cloudViewer, $ = (id) => document.getElementById(id);
  const FPS = 30, PER = 5, W = 1920, H = 1080;
  const CLOUDS = o.clouds || ["cumulus_1_size_3", "cumulus_2_size_3", "cumulus_5_size_2"];
  const CAM_REV = o.camRev || 10, SUN_REV = o.sunRev || 4;   // seconds per revolution, opposite directions
  const CAM_AZ0 = o.camAz0 ?? 0, SUN_AZ0 = o.sunAz0 ?? 212, SUN_EL = 18, DENS_LOG2 = 4;   // density x16
  const total = FPS * PER * CLOUDS.length, end = Math.min(o.end ?? total, total);
  const M = (window.movie = { done: 0, total: end - (o.start || 0), err: null, t0: performance.now(), stop: false });
  const range = (id, v) => { const e = $(id); e.value = v; e.dispatchEvent(new Event("input")); };
  const ch = new MessageChannel(), yieldNow = () => new Promise((r) => { ch.port1.onmessage = () => r(); ch.port2.postMessage(0); });   // not throttled in hidden pages, unlike setTimeout
  try {
    await V.setMethod("dark");
    $("t-orbit").click(); $("showOutline").checked = false;      // no brush cursor or lobe outline
    range("expo", 0.6); range("res", 1);
    const idx = await (await fetch("volumes/index.json")).json();
    let cur = -1, ty = 300;
    const frames = o.frames || Array.from({ length: end - (o.start || 0) }, (_, i) => (o.start || 0) + i);
    M.total = frames.length;
    for (const f of frames) {
      if (M.stop) break;
      const t = f / FPS, ci = Math.floor(t / PER), tl = t - ci * PER;
      if (ci !== cur) {
        await V.loadVolume(CLOUDS[ci]);
        range("densSl", DENS_LOG2); V.bake();                // re-bake at x16 now (the slider's own bake waits for a frame)
        const e = idx.find((v) => v.name === CLOUDS[ci]);
        ty = 10 + 0.5 * e.size_m[1];                           // look at the middle of the cloud
        cur = ci;
      }
      $("skyOn").checked = tl < PER / 2;                       // second half of each cloud: sun only
      const camAz = (((CAM_AZ0 + 360 * t / CAM_REV) % 360) + 360) % 360;
      const sunAz = (((SUN_AZ0 - 360 * t / SUN_REV) % 360) + 360) % 360;
      V.setView({ cam: { target: [0, ty, 0], dist: o.dist || 1650, elev: o.camEl ?? 4, az: camAz, fov: 42 }, sun: [SUN_EL, sunAz], size: [W, H] });
      while (V.status().nAcc < o.spp) { V.pump(Math.min(8, o.spp - V.status().nAcc)); await yieldNow(); }
      const img = V.capture();
      const cv = new OffscreenCanvas(W, H); cv.getContext("2d").putImageData(img, 0, 0);
      const blob = await cv.convertToBlob({ type: "image/png" });
      const r = await fetch(`/frames/${o.run}/f${String(f).padStart(4, "0")}.png`, { method: "PUT", body: blob });
      if (!r.ok) throw new Error("upload " + r.status);
      M.done++; M.last = f;
    }
  } catch (e) { M.err = String(e); }
  M.secs = (performance.now() - M.t0) / 1000;
  return M;
};
