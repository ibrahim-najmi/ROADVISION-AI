import {useEffect, useRef, useState} from 'react';
import {Activity, ArrowDownToLine, CarFront, CircleAlert, Clock3, FileVideo, History,
  LayoutGrid, PersonStanding, Play, ShieldAlert, Upload, Video} from 'lucide-react';
import Configuration, {defaults} from './Configuration.jsx';

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api';
const activeStatuses = ['queued', 'processing', 'cancelling'];
const vehicles = [['car', 'Cars'], ['truck', 'Trucks'], ['motorcycle', 'Motorcycles'], ['bus', 'Buses'], ['bicycle', 'Bicycles']];
const titles = {
  PERSISTENT_PROXIMITY_REVIEW: 'Road users too close',
  DIRECTION_REVIEW: 'Possible unusual direction',
  POTENTIAL_RED_LIGHT_REVIEW: 'Possible red-light crossing',
};
const number = value => value == null ? '—' : Number(value).toLocaleString();
const statusLabel = status => ({queued:'Waiting to start', processing:'Analyzing video', cancelling:'Stopping analysis',
  cancelled:'Analysis cancelled', completed:'Analysis complete', failed:'Analysis failed'})[status] || 'Ready for a video';
const seconds = value => value == null ? '—' : `${Number(value).toFixed(2)} sec`;

async function request(path, options) {
  let response;
  try { response = await fetch(API + path, options); }
  catch { throw new Error('Could not connect to RoadVision. Check that the backend is running.'); }
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail;
    if (Array.isArray(detail)) {
      throw new Error(detail.map(item => `${item.loc?.join(' / ') || 'Settings'} — ${item.msg}`).join(' · '));
    }
    throw new Error(detail || 'The request could not be completed.');
  }
  if (!data) throw new Error('The backend returned an unreadable response.');
  return data;
}

function Stat({icon: Icon, label, value, help, tone}) {
  return <div className="stat" title={help}>
    <div className="stat-label"><span className={`stat-icon ${tone}`}><Icon size={18}/></span>{label}</div>
    <strong>{value}</strong>
  </div>;
}

function MetricRows({items}) {
  return <dl className="metric-rows">{items.map(([label, value, help]) =>
    <div key={label} title={help}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>;
}

function Breakdown({counts}) {
  const max = Math.max(1, ...Object.values(counts || {}));
  return <section className="panel">
    <h2>Vehicle breakdown</h2>
    <ul className="breakdown">{vehicles.map(([key, label]) => {
      const count = counts?.[key] ?? 0;
      return <li key={key}>
        <span>{label}</span>
        <div className="bar-track" aria-hidden="true"><div style={{width: `${100 * count / max}%`}}/></div>
        <strong>{number(count)}</strong>
      </li>;
    })}</ul>
  </section>;
}

function Safety({job, metrics}) {
  const [page, setPage] = useState(null);
  const [offset, setOffset] = useState(0);
  const complete = job?.status === 'completed';
  const jobId = job?.id;
  useEffect(() => {
    if (!complete) return;
    let current = true;
    request(`/jobs/${jobId}/events?offset=${offset}&warnings_only=true`)
      .then(data => { if (current) setPage({...data, offset}); })
      .catch(error => { if (current) setPage({error: error.message, offset}); });
    return () => { current = false; };
  }, [complete, jobId, offset]);

  const visible = page?.offset === offset ? page : null;
  return <section className="panel safety-panel">
    <h2><ShieldAlert size={19}/> Safety alerts</h2>
    {!complete && <p className="muted">{metrics.safety_warnings > 0
      ? `${metrics.safety_warnings} potential alerts so far. Details appear when analysis finishes.`
      : 'Potential alerts appear here after analysis.'}</p>}
    {complete && !visible && <p className="muted" role="status">Loading alerts…</p>}
    {visible?.error && <p className="muted" role="alert">{visible.error}</p>}
    {visible?.events?.length === 0 && <p className="muted">
      {job.settings?.safety?.enabled === false ? 'Safety alerts were turned off for this video.' : 'No safety warnings were detected.'}
    </p>}
    {visible?.events?.map((event, i) => <article className="warning" key={`${event.frame}-${i}`}>
      <div>
        <strong>{event.title || titles[event.event_type] || 'Safety alert'}</strong>
        <time>{event.timestamp !== '' && event.timestamp != null ? seconds(event.timestamp) : `Frame ${event.frame}`}</time>
        <p>{event.event_type === 'PERSISTENT_PROXIMITY_REVIEW'
          ? 'A person and vehicle stayed close together in the video. Review the footage to check what happened.'
          : event.details}</p>
      </div>
      {event.evidence_path && <a className="button secondary small" target="_blank" rel="noreferrer"
        href={`${API}/jobs/${jobId}/evidence/${encodeURIComponent(event.evidence_path)}`}>View image</a>}
    </article>)}
    {(offset > 0 || visible?.has_more) && <div className="report-links">
      <button type="button" className="button secondary small" disabled={!offset} onClick={() => setOffset(offset - 30)}>Previous</button>
      <button type="button" className="button secondary small" disabled={!visible?.has_more} onClick={() => setOffset(offset + 30)}>Next</button>
    </div>}
  </section>;
}

function VideoPanel({job, metrics, cancel, error}) {
  const [playbackError, setPlaybackError] = useState(false);
  const active = activeStatuses.includes(job?.status);
  const completed = job?.status === 'completed';
  const route = `${API}/jobs/${job?.id}`;
  const reports = [
    ['traffic_summary', 'Traffic Summary CSV'],
    ...(job?.settings || metrics.report_format === 2 ? [['vehicle_details', 'Vehicle Details CSV']] : []),
    ['safety_alerts', 'Safety Alerts CSV'],
    ['video', 'Analyzed MP4'],
  ];
  return <div className="panel video-panel">
    <div className="video-heading">
      <div><h2>{active ? 'Live results' : 'Video analysis'}</h2>{job?.filename && <p className="muted">{job.filename}</p>}</div>
      <span className={`status ${job?.status || ''}`} role="status">{statusLabel(job?.status)}</span>
    </div>
    <div className="video-surface">
      {active && job.frame > 0 && <img src={`${route}/stream`} alt="Live annotated video"/>}
      {active && !job.frame && <div className="video-empty"><Video size={30}/>
        <span>{job.status === 'queued' ? 'Waiting for an analysis slot.' : 'Preparing the video preview…'}</span></div>}
      {completed && !playbackError && <video controls playsInline preload="metadata"
        poster={metrics.last_valid_frame ? `${route}/preview` : undefined}
        src={`${route}/playback`} onError={() => setPlaybackError(true)} aria-label="Analyzed video"/>}
      {(!job || (!active && !completed) || (completed && playbackError)) && <div className="video-empty">
        <Video size={30}/><span>{playbackError ? 'Preview unavailable. Download the analyzed video below.' : 'Your analyzed video will appear here.'}</span>
      </div>}
    </div>
    {active && <div className="processing">
      <label>Progress{job.progress == null ? '' : ` · ${job.progress}%`}
        <progress max="100" value={job.progress ?? undefined}/></label>
      <button type="button" className="button secondary small" disabled={job.status === 'cancelling'} onClick={cancel}>Cancel</button>
    </div>}
    {completed && <div className="report-links">
      {reports.map(([kind, label]) => <a key={kind} className="button secondary small"
        href={`${route}/report/${kind}`}><ArrowDownToLine size={14}/>{label}</a>)}
    </div>}
    {(error || job?.error) && <p className="error" role="alert"><CircleAlert size={17}/>{error || job.error}</p>}
  </div>;
}

export default function App() {
  const [online, setOnline] = useState(false);
  const [history, setHistory] = useState([]);
  const [file, setFile] = useState(null);
  const [job, setJob] = useState(null);
  const [config, setConfig] = useState(defaults);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState('');
  const [jobError, setJobError] = useState('');
  const [dragging, setDragging] = useState(false);
  const selection = useRef(0);
  const input = useRef();
  const active = activeStatuses.includes(job?.status);
  const jobId = job?.id;

  async function refresh() {
    const [api, jobs] = await Promise.allSettled([request('/health'), request('/jobs')]);
    setOnline(api.status === 'fulfilled' && api.value.status === 'ok');
    if (jobs.status === 'fulfilled') setHistory(jobs.value);
  }

  useEffect(() => { refresh(); }, []);
  useEffect(() => {
    if (!active || !jobId) return;
    let current = true;
    let timer;
    async function poll() {
      try {
        const result = await request(`/jobs/${jobId}`);
        if (!current) return;
        setJobError('');
        setJob(old => {
          if (old?.id !== jobId || !activeStatuses.includes(old.status)) return old;
          if (old.status === 'cancelling' && ['queued', 'processing'].includes(result.status)) return old;
          return result;
        });
        if (!activeStatuses.includes(result.status)) { refresh(); return; }
      } catch (error) { if (current) setJobError(error.message); }
      if (current) timer = setTimeout(poll, 1100);
    }
    timer = setTimeout(poll, 500);
    return () => { current = false; clearTimeout(timer); };
  }, [active, jobId]);

  function choose(video) {
    if (!video || uploading) return;
    if (!/\.(mp4|avi|mov|mkv)$/i.test(video.name)) {
      setUploadError('Choose an MP4, AVI, MOV, or MKV file.'); return;
    }
    if (!video.size || video.size > 500 * 1024 * 1024) {
      setUploadError('Choose a nonempty video under 500 MB.'); return;
    }
    setFile(video);
    setUploadError('');
  }

  async function start(event) {
    event.preventDefault();
    if (!file || uploading) return;
    const revision = ++selection.current;
    setUploadError('');
    setUploading(true);
    const data = new FormData();
    data.append('video', file);
    data.append('settings', JSON.stringify({
      ...config,
      lines: config.lines.map((line, i) => ({...line,
        name: line.name.trim() || `Counting line ${i + 1}`,
        negative_to_positive_name: line.negative_to_positive_name.trim() || 'Direction 1',
        positive_to_negative_name: line.positive_to_negative_name.trim() || 'Direction 2',
      })),
    }));
    try {
      const next = await request('/jobs', {method: 'POST', body: data});
      if (revision === selection.current) { setJob(next); setJobError(''); }
      setFile(null);
      refresh();
    } catch (error) { setUploadError(error.message); }
    finally { setUploading(false); }
  }

  async function open(id) {
    const revision = ++selection.current;
    try {
      const next = await request(`/jobs/${id}`);
      if (revision === selection.current) { setJob(next); setJobError(''); }
    } catch (error) { if (revision === selection.current) setJobError(error.message); }
  }

  async function cancel() {
    try {
      const next = await request(`/jobs/${jobId}/cancel`, {method:'POST'});
      setJob(old => old?.id !== jobId || !activeStatuses.includes(old.status) ? old
        : next.status === 'cancelling' ? {...old, status: next.status} : next);
      if (!activeStatuses.includes(next.status)) refresh();
    } catch (error) { setJobError(error.message); }
  }

  const metrics = job?.metrics || job?.summary || {};
  return <div className="layout">
    <aside className="sidebar">
      <a href="#overview" className="brand"><span><Activity size={23}/></span>ROADVISION <b>AI</b></a>
      <nav aria-label="Main navigation">
        <a href="#overview"><LayoutGrid size={18}/> Overview</a>
        <a href="#video-analysis"><Video size={18}/> Video Analysis</a>
        <a href="#history"><History size={18}/> History</a>
      </nav>
    </aside>
    <main>
      <header className="heading" id="overview">
        <div><h1>Traffic overview</h1><p>Count road users and review traffic footage.</p></div>
        <button type="button" className={`connection ${online ? 'online' : ''}`} onClick={refresh}
          title="Check the backend connection"><span/>{online ? 'Connected' : 'Backend offline · Retry'}</button>
      </header>
      <div className="stats">
        <Stat icon={CarFront} label="Total vehicles detected" value={number(metrics.unique_vehicles)} tone="teal"
          help="Confirmed vehicle tracks. Occlusion or tracking errors can cause missed or repeated counts."/>
        <Stat icon={PersonStanding} label="Pedestrians detected" value={number(metrics.unique_pedestrians)} tone="blue"
          help="Confirmed pedestrian tracks. Tracking errors can affect this estimate."/>
        <Stat icon={Activity} label="Traffic level" value={metrics.overall_density || '—'} tone="green"
          help="Low, Medium, or High based on the average number of visible vehicles."/>
        <Stat icon={ShieldAlert} label="Safety alerts" value={number(metrics.safety_warnings)} tone="amber"
          help="Potential safety concerns for manual review."/>
      </div>
      <section id="video-analysis" className="analysis-layout">
        <form className="panel upload-panel" onSubmit={start}>
          <h2>Upload a video</h2>
          <p className="muted">MP4, AVI, MOV, or MKV · Up to 500 MB</p>
          <input ref={input} type="file" accept=".mp4,.avi,.mov,.mkv" hidden onChange={event => {
            choose(event.target.files[0]); event.target.value = '';
          }}/>
          <button type="button" className={`upload-target ${dragging ? 'dragging' : ''}`} disabled={uploading}
            onClick={() => input.current.click()} onDragOver={event => { event.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)} onDrop={event => {
              event.preventDefault(); setDragging(false); choose(event.dataTransfer.files[0]);
            }}>
            {file ? <FileVideo size={24}/> : <Upload size={24}/>}
            <strong>{file?.name || 'Drop a video here'}</strong>
            <span>{file ? 'Click to choose a different file' : 'or click to browse'}</span>
          </button>
          <button type="submit" className="button primary" disabled={!file || !online || uploading}>
            <Play size={16}/>{uploading ? 'Uploading…' : 'Start analysis'}
          </button>
          {uploadError && <p className="error" role="alert"><CircleAlert size={17}/>{uploadError}</p>}
          <Configuration file={file} config={config} onChange={setConfig}/>
        </form>
        <VideoPanel key={jobId || 'empty'} job={job} metrics={metrics} cancel={cancel} error={jobError}/>
      </section>
      <div className="results-grid">
        <Breakdown counts={metrics.unique_vehicle_classes}/>
        <section className="panel">
          <h2>Traffic information</h2>
          <MetricRows items={[
            ['Vehicles passing counting line', number(metrics.unique_crossing_vehicles ?? metrics.total_line_crossings),
              'Each confirmed vehicle is counted once in this total, even if it crosses several lines.'],
            ['Average visible vehicles', number(metrics.average_vehicles_per_frame)],
            ['Maximum vehicles at once', number(metrics.maximum_vehicles_per_frame)],
            ['Overall traffic level', metrics.overall_density || '—'],
            ['Video duration', seconds(metrics.video_duration)],
          ]}/>
        </section>
      </div>
      <Safety key={jobId || 'no-job'} job={job} metrics={metrics}/>
      <details className="panel technical">
        <summary>Technical Details</summary>
        <MetricRows items={[
          ['AI model', metrics.model || '—'], ['Tracking algorithm', metrics.tracker || '—'],
          ['Device', metrics.device?.startsWith('cuda') ? 'GPU' : metrics.device?.toUpperCase() || '—'],
          ['Processing FPS', number(metrics.processing_fps)], ['Frames processed', number(job?.frame)],
          ['Valid frames', number(metrics.valid_frames)], ['Invalid frames', number(metrics.invalid_frames)],
          ['Processing duration', seconds(metrics.processing_seconds)],
        ]}/>
      </details>
      <section className="panel history-panel" id="history">
        <div className="section-heading"><h2><Clock3 size={18}/> History</h2>
          <button type="button" className="button secondary small" onClick={refresh}>Refresh</button></div>
        {!history.length && <p className="muted">Analyzed videos will appear here.</p>}
        {history.map(item => <div className="history-row" key={item.id}>
          <div><strong>{item.filename}</strong>
            <span>{statusLabel(item.status)} · {new Date(item.created_at).toLocaleString()}</span></div>
          <a href="#video-analysis" className="button secondary small" onClick={() => open(item.id)}>View</a>
        </div>)}
      </section>
    </main>
  </div>;
}
