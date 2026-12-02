"""Grounding service protocol: proposals are evidence, never navigation decisions."""
import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import threading
import uuid
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests


class Grounder:
    backend='unknown'
    def __init__(self,url=None,transport=None):
        self.url=url.rstrip('/') if url else None
        self.transport=transport

    def available(self):
        if self.transport:return True
        if not self.url:return False
        try:
            response=requests.get(self.url+'/health',timeout=3)
            state=response.json()
            return response.ok and not state.get('error') and state.get('backend',self.backend)==self.backend
        except (requests.RequestException,ValueError):return False

    def candidates(self,view,query,output):
        output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
        payload=dict(backend=self.backend,request_id=output.stem,
            views=[dict(view_id=view['view_id'],role='search',image_path=view['image_path'],scale=5)],
            concepts=[dict(concept_id='query',text=query,role='target')],max_candidates_per_view=24)
        signature=hashlib.sha256(json.dumps(dict(payload=payload,url=self.url,
            image_sha256=hashlib.sha256(Path(view['image_path']).read_bytes()).hexdigest()),
            sort_keys=True).encode()).hexdigest()
        if output.exists():
            saved=json.loads(output.read_text(encoding='utf-8'))
            if saved.get('signature')!=signature:
                raise ValueError('Tool replay input changed; use a new experiment')
            return saved
        result=dict(status='unavailable',backend=self.backend,input=payload,candidates=[],
                    error='Service is not configured; this is not evidence of target absence')
        if self.url or self.transport:
            try:
                if self.transport:raw=self.transport(payload)
                else:
                    response=requests.post(self.url+'/v1/candidates',json=payload,timeout=180)
                    response.raise_for_status();raw=response.json()
                if raw.get('error'):raise ValueError('Service returned an error')
                size=view.get('image_size',[768,768])
                extent=raw.get('coordinate_extent',[size[0]-1,size[1]-1])
                if len(extent)!=2 or any(not math.isfinite(x) or x<=0 for x in extent):raise ValueError('Invalid coordinate extent')
                candidates=[]
                for i,c in enumerate(raw.get('candidates',[])):
                    if c.get('view_id',view['view_id'])!=view['view_id']:raise ValueError('Response references another view')
                    b=c['bbox_2d']
                    if len(b)!=4 or any(not math.isfinite(x) for x in b):raise ValueError('Invalid bbox')
                    box=[b[j]/extent[j%2]*1000 for j in range(4)]
                    if not(0<=box[0]<box[2]<=1000 and 0<=box[1]<box[3]<=1000):raise ValueError('Out-of-image detector box')
                    score=c.get('score')
                    if score is not None and (not math.isfinite(score) or not 0<=score<=1):raise ValueError('Invalid score')
                    mask_path=c.get('mask_path')
                    if mask_path:
                        dest=output.with_name(output.stem+'-mask-'+str(i)+'.png')
                        shutil.copyfile(mask_path,dest);mask_path=str(dest.resolve())
                    candidates.append(dict(candidate_id=c.get('candidate_id',str(i)),view_id=view['view_id'],
                        bbox=box,score=score,mask_path=mask_path,label=c.get('label',query)))
                result=dict(status='ok',backend=self.backend,input=payload,candidates=candidates,raw=raw)
            except (requests.RequestException,ValueError,KeyError,TypeError,OSError) as exc:
                result=dict(status='error',backend=self.backend,input=payload,candidates=[],error=type(exc).__name__,
                            note='Tool errors are not evidence of absence')
        result['signature']=signature
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return result


def observation_query(target, mode='full'):
    """Optional category-only proposal query; selection still uses the full instruction."""
    if mode == 'full':
        return target
    if mode != 'category':
        raise ValueError('Unknown observation query mode')
    match = re.search(r'\b(parking lot|parking area|warehouse|building|house|car|van|bus|field|court|tree|roof|road|bridge|pond|lake|pool)\b', target, re.I)
    return match.group().lower() if match else target

class GroundingDINO(Grounder):
    backend='dino'


class SAM3(Grounder):
    backend="sam3"


class LocateAnything(Grounder):
    backend='locate_anything'


def serve_sam3(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--threshold', type=float, default=.08)
    parser.add_argument('--output', default='out/sam3_service_cache')
    args = parser.parse_args(argv)
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    import numpy as np
    import torch
    from PIL import Image
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model = build_sam3_image_model(checkpoint_path=str(checkpoint), load_from_HF=False,
        device=args.device, eval_mode=True, compile=False)
    processor = Sam3Processor(model, device=args.device, confidence_threshold=args.threshold)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200, dict(backend='sam3', checkpoint=str(checkpoint), ready=True,
                device=args.device, threshold=args.threshold))

        def do_POST(self):
            try:
                if self.path != '/v1/candidates':
                    raise ValueError('Unknown route')
                size = int(self.headers.get('Content-Length', 0))
                if not 0 < size < 2_000_000:
                    raise ValueError('Invalid request size')
                data = json.loads(self.rfile.read(size))
                if data['backend'] != 'sam3' or len(data['views']) != 1:
                    raise ValueError('Expected one SAM3 view')
                view = data['views'][0]
                image = Image.open(view['image_path']).convert('RGB')
                proposals = []
                precision = torch.autocast('cuda', dtype=torch.bfloat16) if args.device.startswith('cuda') else nullcontext()
                with lock, torch.inference_mode(), precision:
                    state = processor.set_image(image)
                    for concept in data['concepts']:
                        state = processor.set_text_prompt(prompt=concept['text'], state=state)
                        masks, scores = state.get('masks'), state.get('scores')
                        if masks is None or scores is None:
                            continue
                        for mask, score in zip(masks.detach().cpu().numpy(), scores.detach().float().cpu().numpy()):
                            binary = np.squeeze(mask) > 0
                            if binary.shape != (image.height, image.width):
                                raise ValueError('SAM3 mask size differs from source view')
                            ys, xs = np.where(binary)
                            if len(xs) < 4:
                                continue
                            proposals.append(dict(mask=binary, score=float(np.asarray(score).item()),
                                bbox=[int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)],
                                label=concept['text']))
                kept = []
                for item in sorted(proposals, key=lambda r:-r['score']):
                    # Match the previous SAM3 exact-mask duplicate suppression.
                    if any((np.logical_and(item['mask'], other['mask']).sum() /
                            np.logical_or(item['mask'], other['mask']).sum()) >= .65 for other in kept):
                        continue
                    kept.append(item)
                    if len(kept) >= min(24, max(1, int(data.get('max_candidates_per_view', 24)))):
                        break
                directory = output / uuid.uuid4().hex
                directory.mkdir()
                candidates = []
                for i, item in enumerate(kept):
                    mask_path = directory / f'{i}.png'
                    Image.fromarray(item['mask'].astype('uint8')*255).save(mask_path)
                    candidates.append(dict(candidate_id=f'sam3-{i}', view_id=view['view_id'],
                        bbox_2d=item['bbox'], score=item['score'], mask_path=str(mask_path), label=item['label']))
                self.reply(200, dict(backend='sam3', coordinate_extent=list(image.size), candidates=candidates))
            except Exception as exc:
                self.reply(500, dict(error=type(exc).__name__+': '+str(exc)[:300]))

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'SAM3 ready on 127.0.0.1:{args.port}', flush=True)
    server.serve_forever()


def serve_dino(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--model-dir',required=True)
    p.add_argument('--port',type=int,default=8766);p.add_argument('--device',default='cuda')
    p.add_argument('--threshold',type=float,default=.2);a=p.parse_args(argv)
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    processor=AutoProcessor.from_pretrained(a.model_dir,local_files_only=True)
    model=AutoModelForZeroShotObjectDetection.from_pretrained(a.model_dir,local_files_only=True).to(a.device).eval()
    model.config.disable_custom_kernels=True
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,status,data):
            body=json.dumps(data).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)
        def do_GET(self):
            self.reply(200,dict(backend='dino',model=str(Path(a.model_dir).resolve()),device=a.device,ready=True))
        def do_POST(self):
            try:
                if self.path!='/v1/candidates':raise ValueError('Unknown route')
                size=int(self.headers.get('Content-Length',0))
                if not 0<size<2_000_000:raise ValueError('Invalid request size')
                data=json.loads(self.rfile.read(size))
                if data['backend']!='dino' or len(data['views'])!=1:raise ValueError('Expected one DINO view')
                view=data['views'][0]
                image=Image.open(view['image_path']).convert('RGB')
                text=' '.join(c['text'].strip().rstrip('.')+'.' for c in data['concepts'])
                with lock,torch.inference_mode():
                    inputs=processor(images=image,text=text,return_tensors='pt').to(a.device)
                    outputs=model(**inputs)
                    found=processor.post_process_grounded_object_detection(outputs,inputs.input_ids,
                        threshold=a.threshold,text_threshold=.2,target_sizes=[image.size[::-1]])[0]
                proposals=[]
                labels=found.get('text_labels',found.get('labels',[]))
                for box,score,label in zip(found['boxes'].cpu().tolist(),found['scores'].cpu().tolist(),labels):
                    box=[max(0.,min(float(v),image.size[j%2])) for j,v in enumerate(box)]
                    if box[2]<=box[0] or box[3]<=box[1]:continue
                    proposals.append(dict(candidate_id='dino-'+str(len(proposals)),view_id=view['view_id'],bbox_2d=box,score=score,label=str(label)))
                proposals=sorted(proposals,key=lambda r:-r['score'])[:data.get('max_candidates_per_view',24)]
                self.reply(200,dict(backend='dino',coordinate_extent=list(image.size),candidates=proposals))
            except Exception as exc:self.reply(500,dict(error=type(exc).__name__+': '+str(exc)[:300]))
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    print('DINO ready on 127.0.0.1:'+str(a.port),flush=True)
    server.serve_forever()


def boxes_from_answer(answer):
    """Preserve native normalized coordinates; malformed output is an error."""
    remainder=re.sub(r'<ref>.*?</ref>','',answer,flags=re.S).replace('<|im_end|>','').strip().lower()
    if remainder in ('none','none.','<none>','<box>none</box>'):
        return []
    boxes=[]
    for match in re.finditer(r'<box><(\d+)><(\d+)><(\d+)><(\d+)></box>',answer):
        b=list(map(int,match.groups()))
        if not (0<=b[0]<b[2]<=1000 and 0<=b[1]<b[3]<=1000):
            raise ValueError('LocateAnything returned invalid box coordinates')
        boxes.append(b)
    if answer.count('<box>')!=len(boxes):
        raise ValueError('Malformed box output')
    remainder=re.sub(r'<ref>.*?</ref>','',answer,flags=re.S).replace('<|im_end|>','').strip().lower()
    if not boxes and remainder not in ('none','none.','<none>'):
        raise ValueError('Unrecognized grounding response; not an empty detection')
    return boxes

def serve_locate_anything(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--model-dir',required=True)
    p.add_argument('--port',type=int,default=8767);p.add_argument('--device',default='cuda')
    a=p.parse_args(argv);path=Path(a.model_dir).resolve()
    sys.path.insert(0,str(path))
    from locateanything_worker import LocateAnythingWorker
    from PIL import Image
    worker=LocateAnythingWorker(str(path),device=a.device)
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def reply(self,status,data):
            body=json.dumps(data).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)
        def do_GET(self):
            self.reply(200,dict(backend='locate_anything',model=str(path),device=a.device,ready=True))
        def do_POST(self):
            response=None
            try:
                if self.path!='/v1/candidates':raise ValueError('Unknown route')
                size=int(self.headers.get('Content-Length',0))
                if not 0<size<2_000_000:raise ValueError('Invalid request size')
                data=json.loads(self.rfile.read(size))
                if data['backend']!='locate_anything' or len(data['views'])!=1:raise ValueError('Expected one view')
                view=data['views'][0]
                image=Image.open(view['image_path']).convert('RGB')
                query=' '.join(c['text'] for c in data['concepts'])
                with lock:
                    response=worker.ground_multi(image,query,generation_mode='slow',
                        max_new_tokens=512,temperature=0.,verbose=False)
                boxes=boxes_from_answer(response['answer'])
                proposals=[dict(candidate_id='locate-'+str(i),view_id=view['view_id'],bbox_2d=b,
                    score=None,label=query) for i,b in enumerate(boxes[:data.get('max_candidates_per_view',24)])]
                self.reply(200,dict(backend='locate_anything',coordinate_extent=[1000,1000],
                    candidates=proposals,answer=response['answer']))
            except Exception as exc:self.reply(500,dict(error=type(exc).__name__+': '+str(exc)[:300],
                answer=response.get('answer') if isinstance(response,dict) else None))
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    print('LocateAnything ready on 127.0.0.1:'+str(a.port),flush=True)
    server.serve_forever()

def main(argv=None):
    import sys

    args = sys.argv[1:] if argv is None else argv
    services = {"sam3": serve_sam3, "dino": serve_dino, "locate_anything": serve_locate_anything}
    parser = argparse.ArgumentParser(prog="python -m navcore.grounding")
    parser.add_argument("backend", choices=services)
    backend = parser.parse_args(args[:1]).backend
    services[backend](args[1:])


if __name__ == "__main__":
    main()
