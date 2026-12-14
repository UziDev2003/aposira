import { addToWall, cameraIds, wallSize } from './cameraWall';
import { memo, useEffect, useRef, useState, type FormEvent, type MouseEvent } from 'react';
import { BellRing, Camera, CircleAlert, Flame, Square, Video } from 'lucide-react';
import './vision.css';
import { MotionExamples } from './MotionExamples';
import { PreviewBuffer } from './previewBuffer';

type Run = { id: string; camera_id: string; status: string; frame: number; total: number; analysis_fps?: number | null; analyzed_frames?: number | null; error: string };
type VisionEvent = {
  alert_id: string; alert_type: string; severity: string; message: string; timestamp: number;
  metadata?: { frame_number?: number }; acknowledged_at?: number | null;
  evidence?: { evidence_type?: string; bag_gap_recovered?: boolean; contact_observations?: number;
    item_class?: string; observed_frames?: number; entry_observations?: number };
};
type Feed = {
  run: Run; events: VisionEvent[]; after: number; more: boolean; preview_frame: number | null;
  preview_size?: { width: number; height: number } | null;
  diagnostics: { stage: string; frame: number; message: string }[];
};
type Connection = { root: string; key: string; maxUpload: number; previewStream: boolean; heatmap: boolean };
type Heatmap = { columns: number; rows: number; values: number[][]; footfall: number; coverage: number };
type Zone = { zone_id: string; camera_id: string | null; name: string; zone_type: string;
  polygon: number[][]; capacity: number | null; dwell_threshold: number; enabled: boolean };
type ZoneDraft = { existing?: Zone; name: string; type: string; points: string; snapshot: string };

function polygonPoints(value: string) {
  const points = value.trim().split(/\s+/).filter(Boolean);
  if (points.some(point => !/^\d+,\d+$/.test(point))) return [];
  return points.map(point => point.split(',').map(Number));
}

async function visionRequest(connection: Connection, scope: Record<string, string>, path: string, options: RequestInit = {}) {
  const headers = new Headers(options.headers);
  for (const [name, value] of Object.entries(scope)) headers.set(name, value);
  if (connection.key) headers.set('X-API-Key', connection.key);
  if (typeof options.body === 'string') headers.set('Content-Type', 'application/json');
  let response: Response;
  // Live streams use a resettable idle watchdog instead of a total lifetime.
  const timeout = path.endsWith('/preview/stream') ? undefined :
    AbortSignal.timeout(path.endsWith('/preview') ? 3000 : path === '/runs/upload' ? 180_000 : 12_000);
  try {
    response = await fetch(`${connection.root}/api/v1${path}`, {
      ...options, headers, cache: 'no-store', redirect: 'error',
      signal: options.signal && timeout ? AbortSignal.any([options.signal, timeout]) : options.signal || timeout,
    });
  } catch {
    throw new Error('Could not reach Vision. Check the Pod, HTTP proxy URL and CORS settings.');
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const message = body?.error?.message ?? body?.detail;
    if (response.status === 401 || response.status === 403) throw new Error('Check the Vision API key and organization.');
    throw new Error(typeof message === 'string' ? message : `Vision returned HTTP ${response.status}`);
  }
  return response;
}

async function readPreviewFrames(body: ReadableStream<Uint8Array>, show: (frame: Blob) => void) {
  const reader = body.getReader();
  let pending = new Uint8Array();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) return;
      const bytes = new Uint8Array(pending.length + value.length);
      bytes.set(pending);
      bytes.set(value, pending.length);
      const view = new DataView(bytes.buffer);
      let offset = 0;
      while (offset + 4 <= bytes.length) {
        const length = view.getUint32(offset);
        if (!length || length > 2_000_000) throw new Error('Invalid Vision preview frame');
        if (offset + 4 + length > bytes.length) break;
        show(new Blob([bytes.slice(offset + 4, offset + 4 + length)], { type: 'image/jpeg' }));
        offset += 4 + length;
      }
      pending = bytes.slice(offset);
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

const HeatmapOverlay = memo(function HeatmapOverlay({ heatmap, width, height }: {
  heatmap: Heatmap; width: number; height: number;
}) {
  const cellWidth = width / heatmap.columns;
  const cellHeight = height / heatmap.rows;
  return <svg className="vision-heatmap-layer" viewBox={`0 0 ${width} ${height}`}
    role="img" aria-label="Relative density of tracked person positions">
    {heatmap.values.map((row, y) => row.map((value, x) => value > 0 && <rect key={`${x}-${y}`}
      x={x * cellWidth} y={y * cellHeight} width={cellWidth} height={cellHeight}
      fill={`hsl(${160 - 146 * value} 86% 53%)`} fillOpacity={0.2 + 0.6 * value}/>))}
  </svg>;
});


function useMonitor(connection: Connection | null, organization: string, branch: string, runId: string,
  announceInitial: boolean, acknowledged: Set<string>, receive: (events: VisionEvent[], announce: boolean) => void) {
  const [feed, setFeed] = useState<Feed | null>(null);
  const [pollError, setPollError] = useState('');
  const [frameImage, setPreview] = useState<{ runId: string; url: string; image: Blob }>();
  const onEvents = useRef(receive);
  onEvents.current = receive;
  useEffect(() => {
    setFeed(null); setPollError(''); setPreview(undefined);
    if (!connection || !runId) return;
    const controller = new AbortController();
    const headers = { 'X-Organization-Id': organization, 'X-Branch-Id': branch };
    const path = `/runs/${encodeURIComponent(runId)}`;
    let cursor = 0;
    let frame = 0;
    let objectUrl = '';
    let previewPending = false;
    let streamStarted = false;
    let streamEnded = false;
    let finished = false;
    let streamFrameAt = 0;
    let announce = announceInitial;
    let timer: ReturnType<typeof setTimeout>;
    let reconnect: ReturnType<typeof setTimeout>;
    function showPreview(image: Blob) {
      if (controller.signal.aborted) return;
      const oldUrl = objectUrl;
      objectUrl = URL.createObjectURL(image);
      setPreview({ runId, url: objectUrl, image });
      if (oldUrl) URL.revokeObjectURL(oldUrl);
    }
    async function streamPreview() {
      if (finished || controller.signal.aborted) return;
      const idle = new AbortController();
      let watchdog = setTimeout(() => idle.abort(), 12000);
      const buffer = new PreviewBuffer(showPreview);
      let received = false;
      try {
        const response = await visionRequest(connection!, headers, `${path}/preview/stream`, {
          signal: AbortSignal.any([controller.signal, idle.signal]),
        });
        if (response.body) await readPreviewFrames(response.body, image => {
          received = true;
          clearTimeout(watchdog);
          watchdog = setTimeout(() => idle.abort(), 3000);
          streamFrameAt = Date.now();
          buffer.push(image);
        });
        streamEnded = received;
      } catch { /* Continue with snapshots while the live connection is retried. */ }
      finally {
        clearTimeout(watchdog);
        buffer.close();
      }
      // On a clean EOF the worker normally finished. Let the next status
      // response confirm that before opening another stream of the last JPEG.
      if (!controller.signal.aborted && !finished && !streamEnded) {
        reconnect = setTimeout(streamPreview, received ? 0 : 500);
      }
    }
    async function updatePreview(previewFrame: number) {
      previewPending = true;
      const started = Date.now();
      try {
        const jpeg = await visionRequest(connection!, headers, `${path}/preview`, { signal: controller.signal });
        const image = await jpeg.blob();
        if (streamFrameAt <= started) showPreview(image);
        frame = previewFrame;
      } catch { /* Retry the image on the next poll without delaying alerts. */ }
      finally { previewPending = false; }
    }
    async function poll() {
      let delay = 250;
      try {
        const response = await visionRequest(connection!, headers, `${path}/live?after=${cursor}`, { signal: controller.signal });
        const next: Feed = await response.json();
        if (controller.signal.aborted) return;
        setFeed(next);
        setPollError('');
        cursor = next.after;
        const received = next.events.map(event => acknowledged.has(event.alert_id) ? { ...event, acknowledged_at: Date.now() / 1000 } : event);
        if (received.length) {
          const newest = [...received].reverse();
          onEvents.current(newest, announce);
        }
        announce = true;
        finished = next.run.status !== 'running';
        if ((!streamStarted || (streamEnded && Date.now() - streamFrameAt > 500)) &&
            !finished && connection!.previewStream) {
          streamStarted = true;
          streamEnded = false;
          void streamPreview();
        }
        if (!previewPending && next.preview_frame && next.preview_frame !== frame &&
            Date.now() - streamFrameAt > 2000) void updatePreview(next.preview_frame);
        if (next.more) delay = 0;
        else if (next.run.status !== 'running') return;
      } catch (problem) {
        if (controller.signal.aborted) return;
        setPollError(`${(problem as Error).message} Reconnecting to the same run…`);
        delay = 2500;
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, delay);
    }
    setPreview(undefined);
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
      clearTimeout(reconnect);
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [connection, organization, branch, runId]);


  const displayed = frameImage?.runId === runId ? frameImage : undefined;
  return { feed: feed?.run.id === runId ? feed : null, preview: displayed?.url ?? '', image: displayed?.image, pollError };
}

type Monitor = ReturnType<typeof useMonitor>;
type TileProps = {run: Run; selected: boolean; open: () => void; hide: () => void; stop: () => void};
function Tile({run, selected, open, hide, stop, monitor, message}: TileProps & {monitor: Monitor; message?: string}) {
  const current = monitor.feed?.run ?? run;
  return <article className="card vision-tile" data-selected={selected}>
    <div className="vision-panel-header"><strong>{run.camera_id}</strong>
      <span className="badge">{current.status} · {monitor.feed?.preview_frame ?? current.frame}</span></div>
    <button className="wall-frame" type="button" onClick={open} aria-label={'Inspect ' + run.camera_id}>
      {monitor.preview ? <img src={monitor.preview} alt={run.camera_id + ' live preview'}/> : 'Waiting for preview'}
    </button>
    {current.analysis_fps != null && <p className="helper" title="Average frames analyzed per second. Video playback runs independently.">
      Detector · {current.analysis_fps.toFixed(1)} fps · {current.analyzed_frames ?? 0} frames analyzed
    </p>}
    {(monitor.pollError || current.error) && <p className="vision-error">{monitor.pollError || current.error}</p>}
    {message && <p role="alert" className="wall-alert">{message}</p>}
    <div className="vision-panel-header">
      <button className="text-btn" onClick={open} disabled={selected}>{selected ? 'Selected' : 'Inspect'}</button>
      {current.status === 'running' && <button className="text-btn" onClick={stop}>Stop</button>}
      <button className="text-btn" onClick={hide}>Hide</button>
    </div>
  </article>;
}

function OtherCamera(props: TileProps & {connection: Connection; organization: string; branch: string;
  acknowledged: Set<string>; alert: (message: string) => void}) {
  const [review, setReview] = useState<VisionEvent>();
  const monitor = useMonitor(props.connection, props.organization, props.branch, props.run.id, true,
    props.acknowledged, events => {
      const event = events.find(e => !e.acknowledged_at && ['possible_concealment', 'possible_unpaid_exit'].includes(e.alert_type));
      if (event) {
        setReview(event);
        props.alert(props.run.camera_id + ' · ' + event.message);
      }
    });
  return <Tile {...props} monitor={monitor} message={review?.message}/>;
}

export function LiveVision({ organization, branch, notify }: {
  organization: string; branch: string; notify: (message: string) => void;
}) {
  const [url, setUrl] = useState(() => localStorage.getItem('aposira.vision.url') ?? import.meta.env.VITE_VISION_ORIGIN ?? '');
  const [key, setKey] = useState('');
  const [connection, setConnection] = useState<Connection | null>(null);
  const [mode, setMode] = useState<'upload' | 'rtsp'>('upload');
  const [camera, setCamera] = useState('main-camera');
  const [rtsp, setRtsp] = useState('');
  const [files, setFiles] = useState<File[]>([]);
  const [wall, setWall] = useState<string[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [runId, setRunId] = useState('');
  const [events, setEvents] = useState<VisionEvent[]>([]);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [heatmap, setHeatmap] = useState<Heatmap | null>(null);
  const [heatmapStatus, setHeatmapStatus] = useState('');
  const [zones, setZones] = useState<Zone[]>([]);
  const [draft, setDraft] = useState<ZoneDraft | null>(null);
  const [sound, setSound] = useState(false);
  const audio = useRef<AudioContext | null>(null);
  const soundEnabled = useRef(false);
  const notifyRef = useRef(notify);
  notifyRef.current = notify;
  const [urgent, setUrgent] = useState<VisionEvent | null>(null);
  const announceInitial = useRef(false);
  const acknowledgeLocally = useRef(new Set<string>());
  const scope = { 'X-Organization-Id': organization, 'X-Branch-Id': branch };
  const payloadScope = { organization_id: organization, branch_id: branch };

  function selectRun(id: string, announce = false) {
    announceInitial.current = announce;
    setEvents([]);
    setUrgent(null);
    setDraft(null);
    setShowHeatmap(false);
    setHeatmap(null);
    setRunId(id);
  }

  const monitor = useMonitor(connection, organization, branch, runId, announceInitial.current,
    acknowledgeLocally.current, (newest, announce) => {
          setEvents(previous => [...newest, ...previous].slice(0, 200));
          const review = newest.find(event => !event.acknowledged_at && event.evidence?.evidence_type === 'item_bag_crossing')
            ?? newest.find(event => !event.acknowledged_at && event.evidence?.evidence_type === 'item_occlusion_at_rim')
            ?? newest.find(event => !event.acknowledged_at && event.evidence?.evidence_type === 'package_at_rim')
            ?? newest.find(event => !event.acknowledged_at &&
              ['possible_concealment', 'possible_unpaid_exit'].includes(event.alert_type));
          if (review) {
            setUrgent(review);
            if (announce) {
              notifyRef.current(`Vision review: ${review.alert_type.replaceAll('_', ' ')}`);
              const context = audio.current;
              if (context && soundEnabled.current && context.state === 'running') {
                const tone = context.createOscillator();
                const gain = context.createGain();
                tone.frequency.value = 740;
                gain.gain.value = 0.12;
                tone.connect(gain).connect(context.destination);
                tone.start();
                tone.stop(context.currentTime + 0.22);
              }
            }
          }
    });
  const {feed, preview, pollError} = monitor;
  const runStatus = feed?.run.status;
  useEffect(() => {
    if (!showHeatmap || !connection?.heatmap || !runId) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    setHeatmapStatus('Loading traffic heatmap…');
    async function pollHeatmap() {
      try {
        const response = await visionRequest(connection!, {
          'X-Organization-Id': organization, 'X-Branch-Id': branch,
        }, `/runs/${encodeURIComponent(runId)}/heatmap`, { signal: controller.signal });
        const { heatmap: result }: { heatmap: Heatmap | null } = await response.json();
        if (controller.signal.aborted) return;
        setHeatmap(result);
        setHeatmapStatus(result ? '' : runStatus === 'running'
          ? 'Waiting for traffic data from this run.' : 'This run has no saved heatmap.');
      } catch (problem) {
        if (!controller.signal.aborted) setHeatmapStatus((problem as Error).message);
      }
      if (!controller.signal.aborted && (!runStatus || runStatus === 'running')) {
        timer = setTimeout(pollHeatmap, 2000);
      }
    }
    void pollHeatmap();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [showHeatmap, connection, organization, branch, runId, runStatus]);

  useEffect(() => () => { void audio.current?.close(); }, []);

  const zoneCamera = feed?.run.camera_id;
  const snapshot = draft?.snapshot;
  useEffect(() => () => { if (snapshot) URL.revokeObjectURL(snapshot); }, [snapshot]);

  useEffect(() => {
    if (!connection || !zoneCamera) return;
    const controller = new AbortController();
    setZones([]);
    async function load() {
      try {
        const response = await visionRequest(connection!, {
          'X-Organization-Id': organization, 'X-Branch-Id': branch,
        }, `/zones?camera_id=${encodeURIComponent(zoneCamera!)}`, { signal: controller.signal });
        const result = await response.json();
        if (!controller.signal.aborted) setZones(result.data);
      } catch (problem) {
        if (!controller.signal.aborted) setError((problem as Error).message);
      }
    }
    void load();
    return () => controller.abort();
  }, [connection, organization, branch, zoneCamera]);

  async function connect(event: FormEvent) {
    event.preventDefault();
    setBusy('connect');
    setError('');
    try {
      const target = new URL(url.trim());
      const localhost = ['localhost', '127.0.0.1', '[::1]'].includes(target.hostname);
      if ((target.protocol !== 'https:' && !(localhost && target.protocol === 'http:')) || target.username || target.password || target.search || target.hash) {
        throw new Error('Enter an HTTPS Vision API base URL without credentials or query parameters.');
      }
      const next = { root: target.href.replace(/\/+$/, '').replace(/\/api\/v1$/, ''), key: key.trim(), maxUpload: 0,
        previewStream: false, heatmap: false };
      const response = await visionRequest(next, scope, '/runs/live/capabilities');
      const capabilities = await response.json();
      if (capabilities.live_version !== 1) throw new Error('Start the updated Vision API on the Pod and use its HTTP API port.');
      next.maxUpload = capabilities.max_upload_bytes;
      next.previewStream = capabilities.preview_stream === true;
      next.heatmap = capabilities.heatmap === true;
      const responseRuns = await visionRequest(next, scope, '/runs?limit=20');
      const recent: Run[] = (await responseRuns.json()).data;
      localStorage.setItem('aposira.vision.url', next.root);
      setConnection(next);
      setRuns(recent);
      setWall(recent.filter(run => run.status === "running").slice(0, wallSize).map(run => run.id));
      selectRun(recent.find(run => run.status === 'running')?.id ?? recent[0]?.id ?? '');
    } catch (problem) { setError((problem as Error).message); }
    finally { setBusy(''); }
  }

  async function start(event: FormEvent) {
    event.preventDefault();
    if (!connection) return;
    setBusy('start');
    setError('');
    try {
      const target = connection;
      const names = cameraIds(camera, mode === 'upload' ? files.length : 1);
      if (mode === 'upload' && files.some(f => !f.size || f.size > target.maxUpload))
        throw new Error('Each file must be nonempty and within the upload limit.');
      const keep = wall.filter(id => !runs.some(r => r.id === id && names.includes(r.camera_id)));
      if (keep.length + names.length > wallSize) throw new Error('Hide a camera to make room on the four-camera wall.');
      const jobs = await Promise.allSettled(names.map(async (cameraId, index): Promise<Run> => {
        let response: Response;
        if (mode === 'upload') {
          const file = files[index];
          const form = new FormData();
          form.append('camera_id', cameraId);
          form.append('file', file);
          response = await visionRequest(target, scope, '/runs/upload', { method: 'POST', body: form });
        } else {
          const source = new URL(rtsp.trim());
          if (!['rtsp:', 'rtsps:'].includes(source.protocol) || !source.hostname) throw new Error('Enter a reachable rtsp:// or rtsps:// camera URL.');
          const exists = await visionRequest(target, scope, '/cameras');
          const cameras: { camera_id: string }[] = (await exists.json()).data;
          if (!cameras.some(item => item.camera_id === cameraId)) {
            await visionRequest(target, scope, '/cameras', { method: 'POST', body: JSON.stringify({
              ...payloadScope, camera_id: cameraId, name: cameraId, source_type: 'rtsp',
            }) });
          }
          response = await visionRequest(target, scope, '/runs', { method: 'POST', body: JSON.stringify({
            ...payloadScope, camera_id: cameraId, source_type: 'rtsp', source_url: source.href,
          }) });
        }
        const result = await response.json();
        return { id: result.run_id, camera_id: cameraId, status: 'running', frame: 0, total: 0, error: '' };
      }));
      const added = jobs.flatMap(job => job.status === 'fulfilled' ? [job.value] : []);
      if (added.length) {
        setRuns(previous => [...added, ...previous]);
        const updated = wall.filter(id => !runs.some(r => r.id === id && added.some(a => a.camera_id === r.camera_id)));
        setWall(addToWall(updated, added.map(r => r.id)));
        selectRun(added[0].id, true);
      }
      setError(jobs.map((job, i) => job.status === 'rejected' ? names[i] + ' — ' + job.reason.message : '').filter(Boolean).join(' · '));
    } catch (problem) { setError((problem as Error).message); }
    finally { setBusy(''); }
  }

  async function stop(id = runId) {
    if (!connection) return;
    setBusy('stop');
    setError('');
    try { await visionRequest(connection, scope, `/runs/${encodeURIComponent(id)}/stop`, { method: 'POST' }); }
    catch (problem) { setError((problem as Error).message); }
    finally { setBusy(''); }
  }

  function drawZone(zone?: Zone) {
    if (!connection || !runId || !feed?.preview_size || !monitor.image) return;
    // A completed run can outlive the API preview cache. Give the editor its
    // own URL so the next camera frame cannot revoke the image being edited.
    const snapshotUrl = URL.createObjectURL(monitor.image);
    setError('');
    setShowHeatmap(false);
    setDraft({ existing: zone?.camera_id ? zone : undefined, name: zone?.name ?? '', type: zone?.zone_type ?? 'shelf',
      points: zone?.polygon.map(point => point.map(Math.round).join(',')).join(' ') ?? '', snapshot: snapshotUrl });
  }

  function addZonePoint(event: MouseEvent<SVGSVGElement>) {
    if (!draft || !feed?.preview_size) return;
    const svg = event.currentTarget;
    const matrix = svg.getScreenCTM();
    if (!matrix) return;
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    const { width, height } = feed.preview_size;
    if (point.x < 0 || point.x > width || point.y < 0 || point.y > height) return;
    const points = polygonPoints(draft.points);
    if (points.length >= 100) return;
    points.push([Math.round(point.x), Math.round(point.y)]);
    setDraft({ ...draft, points: points.map(coords => coords.join(',')).join(' ') });
  }

  async function saveZone(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!connection || !draft || !zoneCamera || !feed?.preview_size) return;
    const { width, height } = feed.preview_size;
    const polygon = polygonPoints(draft.points);
    const name = draft.name.trim();
    if (!name || polygon.length < 3 || polygon.some(([x, y]) => x > width || y > height)) {
      setError('Enter a zone name and draw at least three points inside the frame.');
      return;
    }
    setBusy('zone');
    setError('');
    try {
      const response = await visionRequest(connection, scope, '/zones', { method: 'POST', body: JSON.stringify({
        ...payloadScope, camera_id: zoneCamera, zone_id: draft.existing?.zone_id ?? crypto.randomUUID(),
        name, zone_type: draft.type, polygon, capacity: draft.existing?.capacity,
        dwell_threshold: draft.existing?.dwell_threshold, enabled: draft.existing?.enabled,
      }) });
      const saved: Zone = await response.json();
      setZones(previous => [...previous.filter(zone => zone.camera_id === zoneCamera && zone.zone_id !== saved.zone_id), saved]);
      setDraft(null);
      notifyRef.current('Zone saved for this camera. It applies to the next run.');
    } catch (problem) { setError((problem as Error).message); }
    finally { setBusy(''); }
  }

  async function acknowledge(event: VisionEvent) {
    if (!connection) return;
    try {
      await visionRequest(connection, scope, `/events/${encodeURIComponent(event.alert_id)}/acknowledge`, { method: 'POST' });
      acknowledgeLocally.current.add(event.alert_id);
      setEvents(previous => previous.map(item => item.alert_id === event.alert_id ? { ...item, acknowledged_at: Date.now() / 1000 } : item));
      setUrgent(previous => previous?.alert_id === event.alert_id ? null : previous);
    } catch (problem) { setError((problem as Error).message); }
  }

  async function toggleSound() {
    try {
      if (!sound) {
        audio.current ??= new AudioContext();
        await audio.current.resume();
      }
      soundEnabled.current = !sound;
      setSound(!sound);
    } catch { setError('Audio is unavailable in this browser. Visual alerts are still active.'); }
  }

  const active = feed?.run.status === 'running' || (!!runId && !feed);
  const visibleHeatmap = showHeatmap && !draft ? heatmap : null;
  const previewSize = feed?.preview_size;
  return <div className="vision-workspace">
    {error && <p className="vision-error" role="alert">{error}</p>}
    {urgent && <div className="vision-alert" role="alert"><BellRing size={22}/><div><strong>{feed?.run.camera_id} · Review requested</strong><p>{urgent.message}</p></div><button className="button" onClick={() => void acknowledge(urgent)}>Acknowledge</button></div>}
    <section className="card vision-config">
      <h2><Camera size={19}/> Vision API connection</h2>
      <form className="vision-form" onSubmit={connect}>
        <label className="field"><span>Vision API URL</span><input type="url" required value={url} placeholder="https://your-pod-8000.proxy.runpod.net" onChange={event => setUrl(event.target.value)}/></label>
        <label className="field"><span>Vision API key</span><input type="password" value={key} autoComplete="off" onChange={event => setKey(event.target.value)}/></label>
        <button className="button primary" disabled={!!busy}>{busy === 'connect' ? 'Connecting…' : 'Connect'}</button>
      </form>
      <p className="helper">{connection ? `Connected for ${organization} / ${branch}` : `Workspace scope ${organization} / ${branch}`}</p>
      {connection && <>
        <form className="vision-form" onSubmit={start}>
          <label className="field"><span>Source type</span><select value={mode} onChange={event => setMode(event.target.value === 'rtsp' ? 'rtsp' : 'upload')}><option value="upload">Uploaded video</option><option value="rtsp">RTSP camera</option></select></label>
          <label className="field"><span>Camera ID</span><input required maxLength={128} value={camera} onChange={event => setCamera(event.target.value)}/></label>
          {mode === 'upload' ? <label className="field"><span>Video files · up to 4, 50 MiB each</span><input required multiple type="file" accept=".mp4,.mov,.avi,.mkv,.webm" onChange={event => setFiles(Array.from(event.target.files ?? []))}/></label> :
            <label className="field"><span>RTSP URL</span><input required type="password" autoComplete="off" value={rtsp} placeholder="rtsp://camera:554/stream" onChange={event => setRtsp(event.target.value)}/></label>}
          <button className="button primary" disabled={!!busy}><Video size={16}/>{busy === 'start' ? 'Starting…' : 'Start monitoring'}</button>
        </form>
        {mode === 'upload' && files.length > 1 && <p className="helper">{files.map((file,i) =>
          (camera.trim() + (i ? '-' + (i+1) : '')) + ' → ' + file.name).join(' · ')}</p>}
        <p className="helper">Use a distinct camera ID for each feed. Draw a shelf zone for each camera before testing transfers. Reuse its ID to keep the zone.</p>
        {runs.length > 0 && <label className="field vision-runs"><span>Recent runs</span><select value={runId} onChange={event => selectRun(event.target.value)}><option value="">Select a run</option>{runs.map(run => <option key={run.id} value={run.id}>{run.camera_id} · {run.id.slice(0, 8)}</option>)}</select></label>}
        {runId && !wall.includes(runId) && <button className="text-btn" disabled={wall.length >= wallSize || !!busy}
          onClick={() => setWall(addToWall(wall, [runId]))}>Show selected run on wall</button>}
      </>}
    </section>
    {connection && wall.length > 0 && <section aria-label="Camera wall">
      <div className="vision-panel-header"><strong>Camera wall · {wall.length} / {wallSize}</strong>
      <span className="helper">Inspect a feed below. Hiding keeps it running.</span></div>
      <div className="camera-wall">{wall.map(id => {
        const run = runs.find(r => r.id === id);
        if (!run) return null;
        const props = {run, selected: id === runId, open: () => { if (id !== runId) selectRun(id); }, stop: () => void stop(id),
          hide: () => { if (!busy) setWall(current => current.filter(x => x !== id)); }};
        return props.selected ? <Tile key={id} {...props} monitor={monitor} message={urgent?.message}/>
          : <OtherCamera key={id} {...props} connection={connection} organization={organization}
            branch={branch} acknowledged={acknowledgeLocally.current} alert={notify}/>;
      })}</div>
    </section>}
    <MotionExamples/>
    <div className="vision-columns">
      <section className="card vision-panel">
        <div className="vision-panel-header"><h2>Live preview</h2><div className="vision-actions">
          {preview && feed?.preview_size && !draft && <button className="button" disabled={!!busy} onClick={() => void drawZone()}>Draw a zone</button>}
          {connection?.heatmap && runId && !draft && <button className="button" aria-pressed={showHeatmap}
            onClick={() => setShowHeatmap(previous => !previous)}><Flame size={15}/> Heatmap</button>}
          {active && <button className="button" disabled={!!busy} onClick={() => void stop()}><Square size={14}/> Stop run</button>}
        </div></div>
        <div className="vision-preview">{preview ? <>
          <img alt={draft ? 'Paused camera frame for drawing a zone' : 'Latest annotated frame from the selected Vision run'} src={draft?.snapshot || preview}/>
          {feed?.preview_size && <svg className={draft ? 'vision-zone-layer drawing' : 'vision-zone-layer'}
            viewBox={`0 0 ${feed.preview_size.width} ${feed.preview_size.height}`}
            aria-label="Camera zone overlay" onClick={addZonePoint}>
            {zones.filter(zone => zone.enabled).map(zone => <polygon key={zone.zone_id}
              points={zone.polygon.map(point => point.join(',')).join(' ')} className="vision-zone-existing" />)}
            {draft && <><polygon className="vision-zone-draft" points={draft.points}/>
              {polygonPoints(draft.points).map(([x, y], index) => <circle key={index} cx={x} cy={y} r={Math.max(2, feed.preview_size!.width / 140)} />)}
            </>}
          </svg>}
        </> : !visibleHeatmap && <p>{active ? 'Waiting for the first processed frame…' : feed ? 'A preview is unavailable for this run.' : 'Start or select a run to see its preview.'}</p>}
          {visibleHeatmap && <HeatmapOverlay heatmap={visibleHeatmap}
            width={previewSize?.width ?? 16} height={previewSize?.height ?? 9}/>}
        </div>
        {showHeatmap && heatmapStatus && <p className="helper" role="status">{heatmapStatus}</p>}
        {visibleHeatmap && <div className="vision-heatmap-caption">
          <span className="vision-heatmap-key"><span>Lower</span><span aria-hidden="true"/><span>Higher</span></span>
          <span>{visibleHeatmap.footfall} unique tracks · {Math.round(visibleHeatmap.coverage * 100)}% grid coverage</span>
        </div>}
        {draft && <form className="vision-zone-editor" onSubmit={saveZone}>
          <p className="helper">Click the corners of the zone on the paused frame. Use the coordinates field to enter or adjust points by keyboard.</p>
          <div className="vision-form">
            <label className="field"><span>Zone name</span><input required maxLength={255} value={draft.name} onChange={event => setDraft({ ...draft, name: event.target.value })}/></label>
            <label className="field"><span>Zone type</span><select value={draft.type} onChange={event => setDraft({ ...draft, type: event.target.value })}><option value="shelf">Shelf</option><option value="checkout">Checkout</option><option value="entrance">Entrance or exit</option><option value="restricted">Restricted</option><option value="general">General</option><option value="custom">Custom</option></select></label>
            <label className="field"><span>Polygon points</span><input required value={draft.points} onChange={event => setDraft({ ...draft, points: event.target.value })} placeholder="100,300 550,300 550,650"/></label>
          </div>
          <div className="vision-actions">
            <button className="button primary" disabled={!!busy}>{busy === 'zone' ? 'Saving…' : 'Save zone'}</button>
            <button className="button" type="button" disabled={!!busy || !draft.points} onClick={() => setDraft({ ...draft, points: polygonPoints(draft.points).slice(0, -1).map(point => point.join(',')).join(' ') })}>Undo point</button>
            <button className="button" type="button" disabled={!!busy} onClick={() => setDraft(null)}>Cancel</button>
          </div>
        </form>}
        {!draft && !!zones.length && <div className="vision-zone-list" aria-label="Zones for this camera">
          {zones.map(zone => <button key={zone.zone_id} className="button" disabled={!preview || !!busy || !feed?.preview_size}
            onClick={() => void drawZone(zone)}>{zone.name} · {zone.zone_type}{!zone.camera_id ? ' · branch default' : ''}</button>)}
        </div>}
        {feed && <p className="vision-progress"><strong>{feed.run.status}</strong> · {feed.run.total > 0
          ? `Source frame ${feed.run.frame} of ${feed.run.total} · live sampling` : `${feed.run.frame} frames analysed`}</p>}
        {pollError && <p className="vision-error" role="status">{pollError}</p>}
        {feed?.run.error && <p className="vision-error" role="alert">{feed.run.error}</p>}
      </section>
      <section className="card vision-panel">
        <div className="vision-panel-header"><h2>Live alerts</h2><button className="button" aria-pressed={sound} onClick={() => void toggleSound()}><BellRing size={15}/>{sound ? 'Mute alerts' : 'Enable sound'}</button></div>
        <p className="helper">Review possible concealment and unpaid exit against the video.</p>
        <div className="vision-events">{events.length ? events.map(event => <article key={event.alert_id}>
          <div className="vision-event-head"><strong>{event.alert_type.replaceAll('_', ' ')}</strong><time>{new Date(event.timestamp * 1000).toLocaleTimeString()}</time></div>
          <p>{event.message}</p>
          {event.evidence?.evidence_type === 'shelf_to_body_motion' && <p className="helper">
            {event.evidence.bag_gap_recovered ? 'Bag seen before and after a gap' : 'Hand movement'} · {event.evidence.contact_observations} wrist observations. Item unverified.
          </p>}
          {event.evidence?.evidence_type === 'item_occlusion_at_rim' && <p className="helper">
            {event.evidence.item_class} · {event.evidence.observed_frames} observations near the rim. Check for occlusion by the hand or another object.
          </p>}
          {event.evidence?.evidence_type === 'package_at_rim' && <p className="helper">
            Color patch · {event.evidence.observed_frames} observations · {event.evidence.entry_observations} near the rim. Item identity and entry unverified.
          </p>}
          {event.evidence?.evidence_type === 'visible_item_trajectory' && <p className="helper">Item tracked until obscured. Bag entry unverified.</p>}
          {event.evidence?.evidence_type === 'item_bag_crossing' && <p className="helper">
            Tracked {event.evidence.item_class} · {event.evidence.observed_frames} observations · {event.evidence.entry_observations} inside the bag outline. Hand withdrew without the visible item. Review footage.
          </p>}
          <small>{event.severity}{event.metadata?.frame_number ? ` · frame ${event.metadata.frame_number}` : ''}</small>
          {event.acknowledged_at ? <span className="badge green">Acknowledged</span> : <button className="text-btn" onClick={() => void acknowledge(event)}>Acknowledge</button>}
        </article>) : <p className="vision-empty">Alerts appear here as the detector raises them.</p>}</div>
      </section>
    </div>
    {!!feed?.diagnostics.length && <section className="card vision-panel"><h2 className="vision-diagnostic-title"><CircleAlert size={18}/> Run diagnostics</h2><ul className="vision-diag">{feed.diagnostics.map((item, index) => <li key={`${item.stage}-${item.frame}-${index}`}><strong>{item.stage.replaceAll('_', ' ')}</strong> · frame {item.frame} · {item.message}</li>)}</ul></section>}
  </div>;
}
