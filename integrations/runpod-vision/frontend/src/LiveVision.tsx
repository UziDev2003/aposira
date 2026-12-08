import { useEffect, useRef, useState, type FormEvent } from 'react';
import { BellRing, Camera, CircleAlert, Square, Video } from 'lucide-react';
import './vision.css';

type Run = { id: string; camera_id: string; status: string; frame: number; total: number; error: string };
type VisionEvent = {
  alert_id: string; alert_type: string; severity: string; message: string; timestamp: number;
  metadata?: { frame_number?: number }; acknowledged_at?: number | null;
};
type Feed = {
  run: Run; events: VisionEvent[]; after: number; more: boolean; preview_frame: number | null;
  diagnostics: { stage: string; frame: number; message: string }[];
};
type Connection = { root: string; key: string; maxUpload: number; previewStream: boolean };

async function visionRequest(connection: Connection, scope: Record<string, string>, path: string, options: RequestInit = {}) {
  const headers = new Headers(options.headers);
  for (const [name, value] of Object.entries(scope)) headers.set(name, value);
  if (connection.key) headers.set('X-API-Key', connection.key);
  if (typeof options.body === 'string') headers.set('Content-Type', 'application/json');
  let response: Response;
  const timeout = AbortSignal.timeout(path.endsWith('/preview/stream') ? 36_000 :
    path.endsWith('/preview') ? 3000 : path === '/runs/upload' ? 180_000 : 12_000);
  try {
    response = await fetch(`${connection.root}/api/v1${path}`, {
      ...options, headers, cache: 'no-store', redirect: 'error',
      signal: options.signal ? AbortSignal.any([options.signal, timeout]) : timeout,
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
      let latest: Uint8Array<ArrayBuffer> | undefined;
      while (offset + 4 <= bytes.length) {
        const length = view.getUint32(offset);
        if (!length || length > 2_000_000) throw new Error('Invalid Vision preview frame');
        if (offset + 4 + length > bytes.length) break;
        latest = bytes.slice(offset + 4, offset + 4 + length);
        offset += 4 + length;
      }
      pending = bytes.slice(offset);
      if (latest) show(new Blob([latest], { type: 'image/jpeg' }));
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

export function LiveVision({ organization, branch, notify }: {
  organization: string; branch: string; notify: (message: string) => void;
}) {
  const [url, setUrl] = useState(() => localStorage.getItem('aposira.vision.url') ?? '');
  const [key, setKey] = useState('');
  const [connection, setConnection] = useState<Connection | null>(null);
  const [mode, setMode] = useState<'upload' | 'rtsp'>('upload');
  const [camera, setCamera] = useState('main-camera');
  const [rtsp, setRtsp] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [runs, setRuns] = useState<Run[]>([]);
  const [runId, setRunId] = useState('');
  const [feed, setFeed] = useState<Feed | null>(null);
  const [events, setEvents] = useState<VisionEvent[]>([]);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [pollError, setPollError] = useState('');
  const [preview, setPreview] = useState('');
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
    setFeed(null);
    setUrgent(null);
    setPollError('');
    setRunId(id);
  }

  useEffect(() => {
    if (!connection || !runId) return;
    const controller = new AbortController();
    const headers = { 'X-Organization-Id': organization, 'X-Branch-Id': branch };
    const path = `/runs/${encodeURIComponent(runId)}`;
    let cursor = 0;
    let frame = 0;
    let objectUrl = '';
    let previewPending = false;
    let streamStarted = false;
    let finished = false;
    let streamFrameAt = 0;
    let announce = announceInitial.current;
    let timer: ReturnType<typeof setTimeout>;
    let reconnect: ReturnType<typeof setTimeout>;
    function showPreview(image: Blob) {
      if (controller.signal.aborted) return;
      const oldUrl = objectUrl;
      objectUrl = URL.createObjectURL(image);
      setPreview(objectUrl);
      if (oldUrl) URL.revokeObjectURL(oldUrl);
    }
    async function streamPreview() {
      try {
        const response = await visionRequest(connection!, headers, `${path}/preview/stream`, { signal: controller.signal });
        if (response.body) await readPreviewFrames(response.body, image => {
          streamFrameAt = Date.now();
          showPreview(image);
        });
      } catch { /* Continue with snapshots while the live connection is retried. */ }
      if (!controller.signal.aborted && !finished) reconnect = setTimeout(streamPreview, 350);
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
      let delay = 900;
      try {
        const response = await visionRequest(connection!, headers, `${path}/live?after=${cursor}`, { signal: controller.signal });
        const next: Feed = await response.json();
        if (controller.signal.aborted) return;
        setFeed(next);
        setPollError('');
        cursor = next.after;
        const received = next.events.map(event => acknowledgeLocally.current.has(event.alert_id) ? { ...event, acknowledged_at: Date.now() / 1000 } : event);
        if (received.length) {
          const newest = [...received].reverse();
          setEvents(previous => [...newest, ...previous].slice(0, 200));
          const review = newest.find(event => !event.acknowledged_at &&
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
        }
        announce = true;
        finished = next.run.status !== 'running';
        if (!streamStarted && !finished && connection!.previewStream) {
          streamStarted = true;
          void streamPreview();
        }
        if (!previewPending && next.preview_frame && next.preview_frame !== frame &&
            (finished || Date.now() - streamFrameAt > 2000)) void updatePreview(next.preview_frame);
        if (next.more) delay = 0;
        else if (next.run.status !== 'running') return;
      } catch (problem) {
        if (controller.signal.aborted) return;
        setPollError(`${(problem as Error).message} Reconnecting to the same run…`);
        delay = 2500;
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, delay);
    }
    setPreview('');
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
      clearTimeout(reconnect);
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [connection, organization, branch, runId]);

  useEffect(() => () => { void audio.current?.close(); }, []);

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
      const next = { root: target.href.replace(/\/+$/, '').replace(/\/api\/v1$/, ''), key: key.trim(), maxUpload: 0, previewStream: false };
      const response = await visionRequest(next, scope, '/runs/live/capabilities');
      const capabilities = await response.json();
      if (capabilities.live_version !== 1) throw new Error('Start the updated Vision API on the Pod and use its HTTP API port.');
      next.maxUpload = capabilities.max_upload_bytes;
      next.previewStream = capabilities.preview_stream === true;
      const responseRuns = await visionRequest(next, scope, '/runs?limit=20');
      const recent: Run[] = (await responseRuns.json()).data;
      localStorage.setItem('aposira.vision.url', next.root);
      setConnection(next);
      setRuns(recent);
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
      let response: Response;
      const cameraId = camera.trim();
      if (!cameraId) throw new Error('Enter a camera ID.');
      if (mode === 'upload') {
        if (!file?.size || file.size > connection.maxUpload) throw new Error('Choose a nonempty video up to 50 MiB.');
        const form = new FormData();
        form.append('camera_id', cameraId);
        form.append('file', file);
        response = await visionRequest(connection, scope, '/runs/upload', { method: 'POST', body: form });
      } else {
        const source = new URL(rtsp.trim());
        if (!['rtsp:', 'rtsps:'].includes(source.protocol) || !source.hostname) throw new Error('Enter a reachable rtsp:// or rtsps:// camera URL.');
        const exists = await visionRequest(connection, scope, '/cameras');
        const cameras: { camera_id: string }[] = (await exists.json()).data;
        if (!cameras.some(item => item.camera_id === cameraId)) {
          await visionRequest(connection, scope, '/cameras', { method: 'POST', body: JSON.stringify({
            ...payloadScope, camera_id: cameraId, name: cameraId, source_type: 'rtsp',
          }) });
        }
        response = await visionRequest(connection, scope, '/runs', { method: 'POST', body: JSON.stringify({
          ...payloadScope, camera_id: cameraId, source_type: 'rtsp', source_url: source.href,
        }) });
      }
      const result = await response.json();
      setRuns(previous => [{ id: result.run_id, camera_id: cameraId, status: 'running', frame: 0, total: 0, error: '' }, ...previous]);
      selectRun(result.run_id, true);
    } catch (problem) { setError((problem as Error).message); }
    finally { setBusy(''); }
  }

  async function stop() {
    if (!connection) return;
    setBusy('stop');
    setError('');
    try { await visionRequest(connection, scope, `/runs/${encodeURIComponent(runId)}/stop`, { method: 'POST' }); }
    catch (problem) { setError((problem as Error).message); }
    finally { setBusy(''); }
  }

  async function saveZone(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!connection) return;
    const form = new FormData(event.currentTarget);
    const name = String(form.get('name') ?? '').trim();
    const zoneType = String(form.get('type'));
    const points = String(form.get('points') ?? '').trim().split(/\s+/);
    const polygon = points.map(point => point.split(',').map(Number));
    if (!name || points.length < 3 || points.some(point => !/^\d+,\d+$/.test(point))) {
      setError('Enter a zone name and at least three x,y points separated by spaces.');
      return;
    }
    setBusy('zone');
    setError('');
    try {
      await visionRequest(connection, scope, '/zones', { method: 'POST', body: JSON.stringify({
        ...payloadScope, zone_id: name, name, zone_type: zoneType, polygon,
      }) });
      notifyRef.current('Zone saved. It applies to the next run.');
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
  return <div className="vision-workspace">
    {error && <p className="vision-error" role="alert">{error}</p>}
    {urgent && <div className="vision-alert" role="alert"><BellRing size={22}/><div><strong>Review requested</strong><p>{urgent.message}</p></div><button className="button" onClick={() => void acknowledge(urgent)}>Acknowledge</button></div>}
    <section className="card vision-config">
      <h2><Camera size={19}/> RunPod connection</h2>
      <form className="vision-form" onSubmit={connect}>
        <label className="field"><span>Vision API URL</span><input type="url" required value={url} placeholder="https://your-pod-8000.proxy.runpod.net" onChange={event => setUrl(event.target.value)}/></label>
        <label className="field"><span>Vision API key</span><input type="password" value={key} autoComplete="off" onChange={event => setKey(event.target.value)}/></label>
        <button className="button primary" disabled={!!busy}>{busy === 'connect' ? 'Connecting…' : 'Connect'}</button>
      </form>
      <p className="helper">{connection ? `Connected for ${organization} / ${branch}` : `Workspace scope ${organization} / ${branch}`}</p>
      {connection && <>
        <details className="vision-zones">
          <summary>Configure detection zones</summary>
          <p className="helper">Use pixel coordinates from the original frame, starting at the top left. Cover the shelf where items are visible and the area where shoppers stand. Zones apply to this branch on the next run.</p>
          <form className="vision-form" onSubmit={saveZone}>
            <label className="field"><span>Zone name</span><input name="name" required maxLength={128} placeholder="Aisle 1 shelf"/></label>
            <label className="field"><span>Zone type</span><select name="type"><option value="shelf">Shelf</option><option value="checkout">Checkout</option><option value="entrance">Entrance or exit</option></select></label>
            <label className="field"><span>Polygon points</span><input name="points" required placeholder="100,300 550,300 550,650 100,650"/></label>
            <button className="button" disabled={!!busy}>{busy === 'zone' ? 'Saving…' : 'Save zone'}</button>
          </form>
        </details>
        <form className="vision-form" onSubmit={start}>
          <label className="field"><span>Source type</span><select value={mode} onChange={event => setMode(event.target.value === 'rtsp' ? 'rtsp' : 'upload')}><option value="upload">Uploaded video</option><option value="rtsp">RTSP camera</option></select></label>
          <label className="field"><span>Camera ID</span><input required maxLength={128} value={camera} onChange={event => setCamera(event.target.value)}/></label>
          {mode === 'upload' ? <label className="field"><span>Video file (50 MiB max)</span><input required type="file" accept=".mp4,.mov,.avi,.mkv,.webm" onChange={event => setFile(event.target.files?.[0] ?? null)}/></label> :
            <label className="field"><span>RTSP URL</span><input required type="password" autoComplete="off" value={rtsp} placeholder="rtsp://camera:554/stream" onChange={event => setRtsp(event.target.value)}/></label>}
          <button className="button primary" disabled={!!busy || active}><Video size={16}/>{busy === 'start' ? 'Starting…' : 'Start monitoring'}</button>
        </form>
        {runs.length > 0 && <label className="field vision-runs"><span>Recent runs</span><select value={runId} onChange={event => selectRun(event.target.value)}><option value="">Select a run</option>{runs.map(run => <option key={run.id} value={run.id}>{run.camera_id} · {run.id.slice(0, 8)}</option>)}</select></label>}
      </>}
    </section>
    <div className="vision-columns">
      <section className="card vision-panel">
        <div className="vision-panel-header"><h2>Live preview</h2>{active && <button className="button" disabled={!!busy} onClick={() => void stop()}><Square size={14}/> Stop run</button>}</div>
        <div className="vision-preview">{preview ? <img alt="Latest annotated frame from the selected Vision run" src={preview}/> : <p>{active ? 'Waiting for the first processed frame…' : feed ? 'A preview is unavailable for this run.' : 'Start or select a run to see its preview.'}</p>}</div>
        {feed && <p className="vision-progress"><strong>{feed.run.status}</strong> · {feed.run.frame} {feed.run.total > 0 ? `of ${feed.run.total} ` : ''}frames processed</p>}
        {pollError && <p className="vision-error" role="status">{pollError}</p>}
        {feed?.run.error && <p className="vision-error" role="alert">{feed.run.error}</p>}
      </section>
      <section className="card vision-panel">
        <div className="vision-panel-header"><h2>Live alerts</h2><button className="button" aria-pressed={sound} onClick={() => void toggleSound()}><BellRing size={15}/>{sound ? 'Mute alerts' : 'Enable sound'}</button></div>
        <p className="helper">Review possible concealment and unpaid exit against the video.</p>
        <div className="vision-events">{events.length ? events.map(event => <article key={event.alert_id}>
          <div className="vision-event-head"><strong>{event.alert_type.replaceAll('_', ' ')}</strong><time>{new Date(event.timestamp * 1000).toLocaleTimeString()}</time></div>
          <p>{event.message}</p>
          <small>{event.severity}{event.metadata?.frame_number ? ` · frame ${event.metadata.frame_number}` : ''}</small>
          {event.acknowledged_at ? <span className="badge green">Acknowledged</span> : <button className="text-btn" onClick={() => void acknowledge(event)}>Acknowledge</button>}
        </article>) : <p className="vision-empty">Alerts appear here as the detector raises them.</p>}</div>
      </section>
    </div>
    {!!feed?.diagnostics.length && <section className="card vision-panel"><h2 className="vision-diagnostic-title"><CircleAlert size={18}/> Run diagnostics</h2><ul className="vision-diag">{feed.diagnostics.map((item, index) => <li key={`${item.stage}-${item.frame}-${index}`}><strong>{item.stage.replaceAll('_', ' ')}</strong> · frame {item.frame} · {item.message}</li>)}</ul></section>}
  </div>;
}
