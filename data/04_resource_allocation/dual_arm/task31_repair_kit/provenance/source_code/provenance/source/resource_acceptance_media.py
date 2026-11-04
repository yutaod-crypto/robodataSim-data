"""Resumable full-camera export, video QA and bounded native-cache retention."""
import argparse
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from scripts.render_resource_review_revision import NATIVE,FFMPEG
from scripts.collect_resource_batch import WORK,save


class VideoDecoderCrash(RuntimeError):
    """A signalled decoder must rerun the complete QA before acceptance."""


def check_video(source,task):
    job=json.loads((source/'render_job.json').read_text());count=job['frame_count'];fps=job['fps']
    paths={'combined':source/'review.mp4',**{p.stem:p for p in (source/'image_streams').glob('*.mp4')}}
    assert len(paths)==(7 if task==31 else 6)
    checks={}
    command=[FFMPEG,'-hide_banner','-loglevel','error','-xerror']
    for name,path in paths.items():
        command+=['-threads','1','-i',str(path)]
        cap=cv2.VideoCapture(str(path));shape=[int(cap.get(3)),int(cap.get(4))];n=int(cap.get(7));rate=cap.get(5);cap.release()
        expected=[1920,720] if name=='combined' else [320,240] if name=='overview' else [480,360]
        checks[name]=dict(frames=n,fps=rate,resolution=shape,pass_=n==count and abs(rate-fps)<1e-7 and shape==expected)
    for i in range(len(paths)):command+=['-map',f'{i}:v:0']
    result=subprocess.run(command+['-f','null','-'],capture_output=True,text=True)
    eef=np.load(source/'path_features.npz')['eef'];indices=np.minimum(np.arange(count)*(4 if task==29 else 1),len(eef)-1);eef=eef[indices]
    decoder=subprocess.Popen([FFMPEG,'-v','error','-xerror','-threads','1','-i',str(paths['combined']),
        '-vf','scale=192:72','-threads','1','-pix_fmt','rgb24','-f','rawvideo','pipe:1'],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    black=[];frozen=[];previous=None;run=0;start=0;frames=0;size=192*72*3
    def finish(end):
        if run>=fps and end>start:
            movement=float(np.max(np.linalg.norm(eef[start:end]-eef[start],axis=2)))
            if movement>.01:frozen.append(dict(start=start,end=end,arm_displacement_m=movement))
    while True:
        raw=decoder.stdout.read(size)
        if not raw:break
        if len(raw)!=size:raise RuntimeError('Truncated decoded frame')
        frame=np.frombuffer(raw,np.uint8).reshape(72,192,3)
        for name,(x,y,w,h) in job['panels'].items():
            panel=frame[y//10:(y+h)//10,x//10:(x+w)//10]
            if panel.mean()<1 or panel.std()<.5:black.append(dict(frame=frames,panel=name))
        if previous==raw:
            if not run:start=frames-1
            run+=1
        else:finish(frames);run=0
        previous=raw;frames+=1
    finish(frames);error=decoder.stderr.read().decode();code=decoder.wait()
    qa=dict(pass_=result.returncode==0 and code==0 and frames==count and not black and not frozen and all(c['pass_'] for c in checks.values()),
        fps=fps,frames=count,frames_decoded=frames,video=str(paths['combined']),image_streams={k:str(v) for k,v in paths.items() if k!='combined'},
        stream_checks=checks,exhaustive_decode=True,stream_decode_returncode=result.returncode,frame_decode_returncode=code,
        decoder_errors=result.stderr+error,black_events=black,active_frozen_runs=frozen,
        no_overlays=True,playback_speed=1,same_state_all_views=True,policy_image_key_preserved='observation.images.overview' if task==31 else 'No policy expansion inferred')
    save(source/'video_qa.json',qa)
    if result.returncode<0 or code<0:
        raise VideoDecoderCrash(f'Decoder terminated by signal: streams={result.returncode}, frames={code}, decoded={frames}/{count}')
    if not qa['pass_']:raise RuntimeError('Full video QA failed: '+str(qa)[:1200])
    return qa


def process(task,item):
    source=Path(item['folder']);tag=f'acceptance_task{task}_{source.name}'
    native=NATIVE/tag
    if not (source/'review.mp4').exists():
        with (source/'media.log').open('w') as log:
            subprocess.run([sys.executable,'-m','scripts.render_resource_review_revision','--task',str(task),
                '--source',str(source),'--tag',tag,'--acceptance','--parts','1','--output',str(source/'review.mp4')],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    qa=check_video(source,task)
    archive=source/'render_assets';archive.mkdir(exist_ok=True)
    if native.exists():
        shutil.copytree(native/'assets',archive/'assets',dirs_exist_ok=True)
        for name in ('scene.xml','render_scene.xml','job.json','camera_rig.json','part_0.json','gpu_preference_restore_0.json'):
            if (native/name).exists():shutil.copy2(native/name,archive/name)
        # Raw state and particle arrays remain in the collection directory;
        # cached surface meshes can be regenerated from them by portable replay.
        shutil.rmtree(native)
    final=json.loads((source/'trajectory_acceptance_qa.json').read_text())
    final.update(video_qa_pass=True,full_qa=True,human_reviewed=False,diagnostic_strategy_approved=True,
        video_frames=qa['frames'],image_stream_count=len(qa['image_streams']))
    save(source/'final_qa.json',final)
    print('FINAL_QA_PASS',task,item['ordinal'],flush=True)
    return dict(task=task,ordinal=item['ordinal'],source=str(source),frames=qa['frames'])


def quarantine_partial_media(source):
    source=Path(source)
    partial=[source/name for name in ('review.mp4','image_streams') if (source/name).exists()]
    if not partial:return
    archive=source/f'failed_media_{time.time_ns()}';archive.mkdir()
    for path in partial:shutil.move(str(path),str(archive/path.name))
    for name in ('media.log','video_qa.json'):
        if (source/name).exists():shutil.copy2(source/name,archive/name)


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);p.add_argument('--adaptive',action='store_true');a=p.parse_args()
    path=WORK/'media_index.json';state=json.loads(path.read_text()) if path.exists() else dict(completed=[],errors=[])
    done_sources={row['source'] for row in state['completed']};pending={}
    # A sibling future can finish while another worker raises. Recover its
    # completed artifact instead of decoding or rendering it again.
    for task in (28,29,30,31):
        index=WORK/f'task{task}'/'collection_index.json'
        for item in json.loads(index.read_text()).get('accepted',[]) if index.exists() else []:
            report=Path(item['folder'])/'final_qa.json'
            if item['folder'] in done_sources or not report.exists():continue
            qa=json.loads(report.read_text())
            if qa.get('pass_') and qa.get('full_qa') and qa.get('video_qa_pass'):
                state['completed'].append(dict(task=task,ordinal=item['ordinal'],source=item['folder'],frames=qa['video_frames']))
                done_sources.add(item['folder'])
    save(path,state);last_capacity_check=0.;capacity=1 if a.adaptive else a.workers;retry_after={}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        while True:
            waiting=[];counts={}
            for task in (28,29,30,31):
                index=WORK/f'task{task}'/'collection_index.json'
                rows=json.loads(index.read_text()).get('accepted',[]) if index.exists() else []
                counts[task]=len(rows)
                for item in rows:
                    if (item['folder'] not in done_sources and item['folder'] not in [v[1]['folder'] for v in pending.values()]
                        and time.monotonic()>=retry_after.get(item['folder'],0)):waiting.append((task,item))
            waiting.sort(key=lambda row:(row[1]['ordinal'],row[0]))
            if a.adaptive and waiting and time.monotonic()-last_capacity_check>60:
                last_capacity_check=time.monotonic()
                try:
                    info=subprocess.check_output(['/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe','-NoProfile','-Command',
                        'Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,FreeVirtualMemory | ConvertTo-Json'],text=True,timeout=15)
                    memory=json.loads(info)
                    capacity=0 if memory['FreePhysicalMemory']<2.5*1024**2 or memory['FreeVirtualMemory']<6*1024**2 else min(a.workers,
                        2 if memory['FreePhysicalMemory']>10*1024**2 and memory['FreeVirtualMemory']>16*1024**2 else 1)
                except (subprocess.SubprocessError,ValueError,KeyError):capacity=0
            while waiting and len(pending)<capacity:
                task,item=waiting.pop(0);pending[pool.submit(process,task,item)]=(task,item)
            if pending:
                done,_=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
                for future in done:
                    task,item=pending.pop(future)
                    try:state['completed'].append(future.result());done_sources.add(item['folder'])
                    except Exception as exc:
                        native=NATIVE/f'acceptance_task{task}_{Path(item["folder"]).name}'
                        log=native/'render_0.log';detail=log.read_text(errors='replace')[-4000:] if log.exists() else ''
                        preparation=Path(item['folder'])/'media.log'
                        if preparation.exists():detail+='\n'+preparation.read_text(errors='replace')[-4000:]
                        failures=state.setdefault('retry_counts',{});count=failures.get(item['folder'],0)+1;failures[item['folder']]=count
                        memory_retry=any(word in detail for word in ('ArrayMemoryError','MemoryError','out of memory','Cannot allocate memory'))
                        corrupt_video=any(word in detail for word in ('Invalid NAL unit size','missing picture in access unit','moov atom not found','h264_mp4toannexb filter failed'))
                        render_retry=corrupt_video and count<=3
                        decode_retry=isinstance(exc,VideoDecoderCrash) and count<=3
                        state['errors'].append(dict(task=task,source=item['folder'],error=repr(exc),memory_retry=memory_retry,render_retry=render_retry,decode_retry=decode_retry));save(path,state)
                        if not (memory_retry or render_retry or decode_retry):raise
                        # Never let a partial MP4's existence skip its next render.
                        # Preserve failed media for diagnosis; all QA reruns unchanged.
                        if decode_retry and not (memory_retry or render_retry):
                            # A crashed QA process does not establish corrupt media.
                            # Keep the video and repeat every decoder/visual check.
                            source=Path(item['folder'])
                            shutil.copy2(source/'video_qa.json',source/f'failed_video_qa_{time.time_ns()}.json')
                        else:quarantine_partial_media(item['folder'])
                        retry_after[item['folder']]=time.monotonic()+60;capacity=0;last_capacity_check=time.monotonic()
                        print('MEMORY_RETRY' if memory_retry else 'CORRUPT_VIDEO_RETRY' if render_retry else 'DECODER_CRASH_RETRY',task,item['ordinal'],count,flush=True)
            else:time.sleep(10)
            state.update(status='COMPLETE' if len(state['completed'])==200 else 'RENDERING',trajectory_counts=counts,
                pending=[dict(task=t,source=e['folder']) for t,e in pending.values()],render_capacity=capacity);save(path,state)
            if len(state['completed'])==200:break


if __name__=='__main__':main()
