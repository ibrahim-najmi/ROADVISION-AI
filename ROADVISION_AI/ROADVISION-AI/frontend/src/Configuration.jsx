import {useEffect, useState} from 'react';
import {Plus, Trash2} from 'lucide-react';

const mainLine = {
  id: 'default', name: 'Main counting line', start: [0, .7], end: [1, .7],
  negative_to_positive_name: 'Downward', positive_to_negative_name: 'Upward',
};

export const defaults = {
  model: 'yolo11n', lines: [mainLine],
  show_tracking_ids: true, show_monitoring_zone: false, safety: {enabled: true},
};

function pointString([x, y]) {
  return `${x * 1000},${y * 1000}`;
}

function directionNames(start, end) {
  const dx = end[0] - start[0];
  const dy = end[1] - start[1];
  if (Math.abs(dx) >= Math.abs(dy)) return dx >= 0 ? ['Downward', 'Upward'] : ['Upward', 'Downward'];
  return dy >= 0 ? ['Leftward', 'Rightward'] : ['Rightward', 'Leftward'];
}

export default function Configuration({file, config, onChange}) {
  const [url, setUrl] = useState('');
  const [preview, setPreview] = useState('loading');
  const [drawing, setDrawing] = useState(false);
  const [start, setStart] = useState(null);

  useEffect(() => {
    setDrawing(false);
    setStart(null);
    setPreview('loading');
    if (!file) { setUrl(''); return; }
    const next = URL.createObjectURL(file);
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [file]);

  const set = (key, value) => onChange({...config, [key]: value});
  const changeLine = (id, changes) => set('lines', config.lines.map(line => line.id === id ? {...line, ...changes} : line));
  const addLine = (from, to) => {
    if (config.lines.length >= 20) return;
    const [positive, negative] = directionNames(from, to);
    set('lines', [...config.lines, {
      id: `line-${crypto.randomUUID().slice(0, 12)}`, name: `Counting line ${config.lines.length + 1}`,
      start: from, end: to, negative_to_positive_name: positive, positive_to_negative_name: negative,
    }]);
  };
  const place = event => {
    const rect = event.currentTarget.getBoundingClientRect();
    const normalize = value => Math.max(0, Math.min(1, Math.round(value * 1000) / 1000));
    const point = [normalize((event.clientX - rect.left) / rect.width), normalize((event.clientY - rect.top) / rect.height)];
    if (!start) { setStart(point); return; }
    if (point[0] === start[0] && point[1] === start[1]) return;
    addLine(start, point);
    setDrawing(false);
    setStart(null);
  };
  const first = config.lines[0];
  const offset = Math.round(first.start[1] * 100);

  return <details className="settings">
    <summary>Settings</summary>
    <div className="settings-body">
      <label className="field">AI model
        <select value={config.model} onChange={e => set('model', e.target.value)}>
          <option value="yolo11n">Fast</option>
          <option value="yolo11s">Balanced</option>
        </select>
      </label>
      <label className="field">Counting line position <span className="line-offset">{offset}% from top</span>
        <input type="range" min="5" max="95" value={offset} onChange={e => {
          const y = Number(e.target.value) / 100;
          changeLine(first.id, {start: [0, y], end: [1, y]});
        }}/>
      </label>
      <div className="toggles">
        <label><input type="checkbox" checked={config.show_tracking_ids}
          onChange={e => set('show_tracking_ids', e.target.checked)}/> Show tracking numbers</label>
        <label><input type="checkbox" checked={config.safety.enabled}
          onChange={e => set('safety', {enabled: e.target.checked})}/> Show safety alerts</label>
        {config.safety.enabled && <label><input type="checkbox" checked={config.show_monitoring_zone}
          onChange={e => set('show_monitoring_zone', e.target.checked)}/> Show monitoring zone on video</label>}
      </div>
      {url && preview !== 'error' && <div className="line-preview">
        <video src={url} muted playsInline preload="metadata" controls
          onLoadedMetadata={() => setPreview('ready')} onError={() => setPreview('error')}/>
        {preview === 'ready' && <svg viewBox="0 0 1000 1000" preserveAspectRatio="none"
          aria-label="Counting line preview" className={drawing ? 'drawing' : ''}
          onPointerDown={drawing ? place : undefined}>
          {config.lines.map(line => <polyline key={line.id} points={`${pointString(line.start)} ${pointString(line.end)}`}/>)}
          {start && <circle cx={start[0] * 1000} cy={start[1] * 1000} r="9"/>}
        </svg>}
      </div>}
      {preview === 'error' && <p className="muted">Video preview is unavailable in this browser. You can still analyze the file or add a vertical line.</p>}
      <div className="line-actions">
        {preview === 'ready' && <button type="button" className="button secondary small" disabled={!drawing && config.lines.length >= 20}
          onClick={() => { setDrawing(!drawing); setStart(null); }}>
          {drawing ? 'Cancel drawing' : <><Plus size={15}/> Draw another line</>}
        </button>}
        {!drawing && <button type="button" className="button secondary small" disabled={config.lines.length >= 20}
          onClick={() => addLine([.5, .05], [.5, .95])}><Plus size={15}/> Add vertical line</button>}
      </div>
      {drawing && <p className="muted" role="status">{start ? 'Select the end of the line.' : 'Select the start of the line.'}</p>}
      <details className="line-names">
        <summary>Line and direction names</summary>
        {config.lines.map((line, index) => <div key={line.id} className="line-fields">
          <label className="field">Line name<input value={line.name} maxLength={50}
            onChange={e => changeLine(line.id, {name: e.target.value})}/></label>
          {['negative_to_positive_name', 'positive_to_negative_name'].map((key, i) =>
            <label key={key} className="field">Direction {i + 1}
              <input value={line[key]} maxLength={50} onChange={e => changeLine(line.id, {[key]: e.target.value})}/>
            </label>)}
          {index > 0 && <button type="button" className="button secondary small remove-line"
            aria-label={`Remove ${line.name}`} onClick={() => set('lines', config.lines.filter(item => item.id !== line.id))}>
            <Trash2 size={15}/> Remove line
          </button>}
        </div>)}
      </details>
    </div>
  </details>;
}
