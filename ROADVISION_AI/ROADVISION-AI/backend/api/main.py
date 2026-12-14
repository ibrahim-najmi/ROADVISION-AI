from __future__ import annotations
import csv, json, logging, shutil, sqlite3, threading, uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from ultralytics import YOLO
from backend.ai.traffic_analytics import TrafficAnalytics
from backend.ai.safety_analyzer import SafetyAnalyzer

BASE = Path(__file__).resolve().parents[2]
DATA = BASE / "dashboard_data"
UPLOADS = DATA / "uploads"
OUTPUTS = DATA / "outputs"
for folder in (UPLOADS, OUTPUTS): folder.mkdir(parents=True, exist_ok=True)
DB = DATA / "roadvision.sqlite3"
MODEL_PATH = BASE / "yolo11n.pt"
ALLOWED = {".mp4", ".avi", ".mov", ".mkv"}
MAX_BYTES = 500 * 1024 * 1024
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("roadvision")
app = FastAPI(title="RoadVision AI API", version="1.0.0", description="Video analytics and live computer-vision processing")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
JOBS: dict[str, dict[str, Any]] = {}
LOCK = threading.RLock()
MODEL_LOCK = threading.Lock()


def db_init():
    with sqlite3.connect(DB) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, filename TEXT, status TEXT, created_at TEXT, completed_at TEXT, summary_json TEXT, error TEXT)""")

def db_save(job):
    with sqlite3.connect(DB) as con:
        con.execute("INSERT OR REPLACE INTO jobs VALUES (?,?,?,?,?,?,?)", (job['id'],job['filename'],job['status'],job['created_at'],job.get('completed_at'),json.dumps(job.get('summary',{})),job.get('error')))

db_init()


def public_job(j):
    with LOCK:
        return {k:j.get(k) for k in ('id','filename','status','progress','frame','total_frames','fps','metrics','summary','error','created_at','completed_at')}

def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def process_job(job_id: str, source: Path):
    with LOCK: job=JOBS[job_id]; job['status']='processing'
    db_save(job)
    cap=None; writer=None
    try:
        cap=cv2.VideoCapture(str(source))
        if not cap.isOpened(): raise RuntimeError('The uploaded video could not be opened. Try a standard MP4 (H.264) file.')
        fps=cap.get(cv2.CAP_PROP_FPS) or 25.0
        width,height=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if width<2 or height<2: raise RuntimeError('The video has invalid dimensions.')
        line_ratio=0.70; line_y=int(height*line_ratio); zone=(0.25,0.35,0.75,0.95)
        traffic=TrafficAnalytics(line_y); safety=SafetyAnalyzer(zone=zone, proximity_pixels=70, proximity_min_frames=5)
        out=OUTPUTS/f'{job_id}_annotated.mp4'
        writer=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
        if not writer.isOpened(): raise RuntimeError('Could not create the annotated output video.')
        model=YOLO(str(MODEL_PATH) if MODEL_PATH.exists() else 'yolo11n.pt')
        frame_no=0; class_counts={}; last_jpeg=None
        while True:
            ok,frame=cap.read()
            if not ok: break
            frame_no+=1
            # Ultralytics tracking is protected in case multiple jobs are submitted.
            with MODEL_LOCK:
                result=model.track(source=frame,persist=True,tracker='bytetrack.yaml',conf=0.35,classes=[0,1,2,3,5,7],verbose=False)[0]
            _, object_count, density=traffic.update_frame(frame_no,result.boxes,result.names)
            safety_now=safety.update(frame_no,result.boxes,result.names,width,height)
            if result.boxes is not None and len(result.boxes):
                for cid in result.boxes.cls.int().cpu().tolist():
                    name=result.names[int(cid)]; class_counts[name]=class_counts.get(name,0)+1
            annotated=result.plot()
            cv2.line(annotated,(0,line_y),(width-1,line_y),(0,255,255),2)
            l,t,r,b=zone; cv2.rectangle(annotated,(int(l*width),int(t*height)),(int(r*width),int(b*height)),(0,165,255),2)
            cv2.putText(annotated,f'Objects: {object_count} | Density: {density} | Vehicle crossings: {len(traffic.events)}',(12,28),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),2,cv2.LINE_AA)
            writer.write(annotated)
            encoded_ok, encoded=cv2.imencode('.jpg',annotated,[int(cv2.IMWRITE_JPEG_QUALITY),82])
            if encoded_ok: last_jpeg=encoded.tobytes()
            summary=traffic.summary()
            with LOCK:
                job['frame']=frame_no; job['total_frames']=total; job['progress']=round(frame_no/total*100,1) if total else None
                job['metrics']={**summary,'objects_current_frame':object_count,'current_density':density,'safety_events':len(safety.events),'safety_events_current_frame':len(safety_now),'detected_class_instances':class_counts.copy(),'pedestrians_seen_instances':class_counts.get('person',0)}
                if last_jpeg: job['latest_frame']=last_jpeg
                job['summary']=summary
        cap.release(); cap=None; writer.release(); writer=None
        summary=traffic.summary()
        write_csv(OUTPUTS/f'{job_id}_traffic_events.csv',traffic.events,['frame','track_id','class','direction','center_x','center_y'])
        write_csv(OUTPUTS/f'{job_id}_safety_events.csv',safety.events,['frame','event_type','track_id_or_pair','class','severity','confidence','details'])
        with (OUTPUTS/f'{job_id}_traffic_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f); w.writerow(['metric','value'])
            for k,v in summary.items():
                if isinstance(v,dict):
                    for sk,sv in v.items(): w.writerow([f'{k}_{sk}',sv])
                else: w.writerow([k,v])
        with LOCK:
            job['status']='completed'; job['progress']=100; job['summary']=summary
            job['metrics']={**job.get('metrics',{}),'safety_events':len(safety.events),'detected_class_instances':class_counts,'pedestrians_seen_instances':class_counts.get('person',0)}
            job['completed_at']=datetime.now(timezone.utc).isoformat(); job['output_video']=str(out)
        db_save(public_job(JOBS[job_id]) | {'summary':summary})
        log.info('Job %s completed: %s',job_id,summary)
    except Exception as exc:
        log.exception('Job %s failed',job_id)
        with LOCK: job['status']='failed'; job['error']=str(exc); job['completed_at']=datetime.now(timezone.utc).isoformat()
        db_save(public_job(job))
    finally:
        if cap: cap.release()
        if writer: writer.release()
        try: source.unlink(missing_ok=True)
        except OSError: pass

@app.get('/api/health')
def health(): return {'status':'ok','model_file_present':MODEL_PATH.exists(),'max_upload_mb':MAX_BYTES//(1024*1024)}

@app.post('/api/jobs')
async def create_job(video: UploadFile = File(...)):
    suffix=Path(video.filename or '').suffix.lower()
    if suffix not in ALLOWED: raise HTTPException(400,'Unsupported video format. Upload MP4, AVI, MOV or MKV.')
    job_id=uuid.uuid4().hex[:12]; dest=UPLOADS/f'{job_id}{suffix}'; size=0
    try:
        with dest.open('wb') as f:
            while chunk:=await video.read(1024*1024):
                size+=len(chunk)
                if size>MAX_BYTES: raise HTTPException(413,'Video exceeds the 500 MB upload limit.')
                f.write(chunk)
    except Exception:
        dest.unlink(missing_ok=True); raise
    if size==0: dest.unlink(missing_ok=True); raise HTTPException(400,'The uploaded file is empty.')
    job={'id':job_id,'filename':Path(video.filename).name,'status':'queued','progress':0,'frame':0,'total_frames':None,'fps':None,'metrics':{},'summary':{},'error':None,'created_at':datetime.now(timezone.utc).isoformat(),'latest_frame':None}
    with LOCK: JOBS[job_id]=job
    db_save(job)
    threading.Thread(target=process_job,args=(job_id,dest),daemon=True,name=f'roadvision-{job_id}').start()
    return public_job(job)

@app.get('/api/jobs')
def list_jobs():
    with sqlite3.connect(DB) as con:
        con.row_factory=sqlite3.Row; rows=con.execute('SELECT * FROM jobs ORDER BY created_at DESC LIMIT 30').fetchall()
    return [{'id':r['id'],'filename':r['filename'],'status':r['status'],'created_at':r['created_at'],'completed_at':r['completed_at'],'summary':json.loads(r['summary_json'] or '{}'),'error':r['error']} for r in rows]

@app.get('/api/jobs/{job_id}')
def get_job(job_id: str):
    with LOCK:
        job=JOBS.get(job_id)
        if job: return public_job(job)
    with sqlite3.connect(DB) as con:
        con.row_factory=sqlite3.Row; r=con.execute('SELECT * FROM jobs WHERE id=?',(job_id,)).fetchone()
    if not r: raise HTTPException(404,'Processing job not found.')
    return {'id':r['id'],'filename':r['filename'],'status':r['status'],'created_at':r['created_at'],'completed_at':r['completed_at'],'summary':json.loads(r['summary_json'] or '{}'),'error':r['error']}

@app.get('/api/jobs/{job_id}/stream')
def stream_job(job_id: str):
    with LOCK:
        if job_id not in JOBS: raise HTTPException(404,'Live stream is available only while this server session is running.')
    def frames():
        last=None
        while True:
            with LOCK:
                j=JOBS.get(job_id); frame=j.get('latest_frame') if j else None; status=j.get('status') if j else 'failed'
            if frame and frame is not last:
                last=frame
                yield b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(frame)).encode()+b'\r\n\r\n'+frame+b'\r\n'
            if status in ('completed','failed'): break
            threading.Event().wait(.04)
    return StreamingResponse(frames(),media_type='multipart/x-mixed-replace; boundary=frame',headers={'Cache-Control':'no-cache, no-store','X-Accel-Buffering':'no'})

@app.get('/api/jobs/{job_id}/report/{kind}')
def download_report(job_id: str, kind: str):
    if kind not in {'traffic_events','traffic_summary','safety_events','video'}: raise HTTPException(400,'Unknown report type.')
    with LOCK: job=JOBS.get(job_id)
    if job and job.get('status')!='completed': raise HTTPException(409,'Reports become available when processing is complete.')
    with sqlite3.connect(DB) as con:
        exists=con.execute('SELECT 1 FROM jobs WHERE id=?',(job_id,)).fetchone()
    if not exists: raise HTTPException(404,'Processing job not found.')
    suffix='mp4' if kind=='video' else 'csv'; path=OUTPUTS/f'{job_id}_annotated.mp4' if kind=='video' else OUTPUTS/f'{job_id}_{kind}.csv'
    if not path.exists(): raise HTTPException(404,'Requested report is not available.')
    return FileResponse(path,filename=f'roadvision_{kind}_{job_id}.{suffix}')
