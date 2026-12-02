"""Independently initialize and execute all four policies with one live POST per model answer."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import getpass
import hashlib
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import shutil
import time
from unittest.mock import patch
from urllib.parse import urlsplit
import uuid

from experiments import history_ablation as ab


ROOT = ab.REPO/'out'/'fresh_flash_four'
ARMS = ('off','transition_retrieval','transition_retrieval+branch_correction',
        'transition_retrieval+branch_correction+course_frontier')
DS = ('AVDN','SatNav')
SOURCES = ROOT/'source'


def episode_directory(ds, ident, arm):
    names = ('00_off','01_retrieval','02_correction','03_frontier')
    return ROOT/names[ARMS.index(arm)]/ds/ident


def content_hash(data):
    return hashlib.sha256(data).hexdigest()


def json_hash(obj):
    from navcore.io import digest
    return digest(obj)


def write(path, obj):
    from navcore.io import save_json
    save_json(path,obj)


def append(path, obj):
    with path.open('a',encoding='utf8') as output:
        output.write(json.dumps(obj,ensure_ascii=True)+'\n')


def records(path):
    return [json.loads(line) for line in path.read_text('utf8').splitlines()] if path.is_file() else []


def prepare():
    from experiments import history_cohort as cohort
    from experiments.history_factorial import immutable
    import AVDN.adapter as avdn
    from SatNav.adapter import public_input

    reference = ab.read(ab.REPO/'out/course_std/protocol.json')
    ids = reference['ids']
    assert list(ids)==list(DS) and [len(ids[ds]) for ds in DS]==[432,100]
    original = ab.REPO/'out/course_dev/pilot32/source'/ARMS[-1]
    if not SOURCES.exists():
        shutil.copytree(original,SOURCES,ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('history_cohort.py','fresh_history_study.py'):
        target = SOURCES/'experiments'/name
        if not target.exists():
            shutil.copyfile(ab.REPO/'experiments'/name,target)
    frozen = ab.read(SOURCES/'manifest.json')
    assert frozen['runtime']==ab.read(ab.REPO/'out/course_dev/design.json')['runtime']
    opts = dict(model=ab.MODEL,review_model=ab.MODEL,initialization_model=ab.MODEL,temperature=0,
                target_evidence='active',arms=ARMS,ids=ids,runtime_sha256=frozen['runtime'],
                inference_files={name:content_hash((SOURCES/'experiments'/name).read_bytes()) for name in
                                 ('history_ablation.py','keyframe_history.py','history_cohort.py','fresh_history_study.py')},
                repetitions_per_episode_and_policy=1,metrics=reference['metrics'],
                rule='Each policy separately starts at raw public text/pixels. Every initialization, request '
                     'repair, primary decision, model evidence assessment and independent review receives a '
                     'new remote model answer. No cross-episode, cross-arm, failure-prefix or previous-run '
                     'answer reuse. Local deterministic geometry and normal same-flight observation handling '
                     'are retained. Errors in transport rerun the whole attempt. Five unusable online '
                     'initialization outputs for one stage count as an agent failure. Score all fixed IDs. '
                     'First one ID per dataset in each arm is the included online smoke test.')
    immutable(ROOT/'protocol.json',opts)
    immutable(ROOT/'training-text-prior.json',cohort.training_prior())
    rows={i:(a,c) for i,a,_,c in avdn.load_episodes(cohort.DATASETS/'FULL/test_unseen_full_data.json')}
    sat={f"satnav-{s}-{r['scene_id']}-{r['episode_id']}":r for s in ('val_seen','val_unseen') for r in cohort.raw_sat(s)}
    hashes={}
    for ds in DS:
        hashes[ds]={}
        for ident in ids[ds]:
            if ds=='AVDN':
                agent,ctx=rows[ident]
                raw=ctx['row']
                geometry={k:raw[k] for k in ('map_name','gps_botm_left','gps_top_right')}
                geometry['gt_path_corners']=[raw['gt_path_corners'][0]]
                public=dict(agent=agent,context=dict(start=ctx['start'],row=geometry))
            else:
                raw=sat[ident]
                public={k:raw[k] for k in ('scene_id','start_rotation','start_position')}
                public['instruction']=dict(instruction_text=raw['instruction']['instruction_text'])
                agent=public_input(public)
            assert agent==ab.read(ab.DATA/ds/(ident+'.json'))['episode']['agent_input']
            immutable(ROOT/'raw'/ds/(ident+'.json'),public)
            hashes[ds][ident]=json_hash(public)
    immutable(ROOT/'public-hashes.json',hashes)


def init_worker():
    global cohort, live_client, hashes, training
    ab.initialize(SOURCES,SOURCES/'experiments/history_ablation.py')
    spec=spec_from_file_location('fresh_initialization',SOURCES/'experiments/history_cohort.py')
    cohort=module_from_spec(spec)
    spec.loader.exec_module(cohort)
    live_client=import_module('AVDN.initialization.client')
    hashes=ab.read(ROOT/'public-hashes.json')
    training=ab.read(ROOT/'training-text-prior.json')


def traced_model(directory, phase):
    """Bind each successful answer to its own observed outgoing HTTPS POST."""
    import requests

    def invoke(url, model, key, messages, *args, **settings):
        assert url==live_client.DEFAULT_URL and model==ab.MODEL
        original=requests.sessions.Session.send
        calls=[]

        def trace(session, request, **kwargs):
            assert request.method=='POST' and urlsplit(request.url).hostname==urlsplit(url).hostname
            body=request.body if isinstance(request.body,bytes) else request.body.encode('utf8')
            call=dict(id=uuid.uuid4().hex,phase=phase,request_sha256=content_hash(body),time_ns=time.time_ns())
            calls.append(call)
            try:
                response=original(session,request,**kwargs)
                call['http']=response.status_code
                return response
            finally:
                append(directory/'http.jsonl',call)

        with patch.object(requests.sessions.Session,'send',trace):
            reply=live_client.call_model(url,model,key,messages,*args,**settings)
        if reply['status']==200:
            assert len(calls)==1 and calls[0]['http']==200
            append(directory/'answers.jsonl',dict(calls[0],response_sha256=json_hash(reply),
                                                  text_sha256=content_hash(reply['text'].encode('utf8'))))
        return reply
    return invoke


def verify_online(directory, ident, *, initialized):
    answers=records(directory/'answers.jsonl')
    posts=records(directory/'http.jsonl')
    wires={r['id']:r for r in posts}
    assert len(wires)==len(posts) and len({r['id'] for r in answers})==len(answers)
    for answer in answers:
        packet=wires[answer['id']]
        assert packet['http']==200 and packet['phase']==answer['phase']
        assert packet['request_sha256']==answer['request_sha256']
    init=[r for r in answers if r['phase']=='initialization']
    init_dir=directory/'initialization'/ident
    journals=[ab.read(f) for f in init_dir.glob('*-[0-9].json')]
    assert init and all(row['model']==ab.MODEL for row in journals)
    assert Counter(r['response_sha256'] for r in init)==Counter(json_hash(r['response']) for r in journals)
    nav=[r for r in answers if r['phase']=='navigation']
    if initialized:
        receipt=ab.read(directory/'nav/verified.json')
        assert receipt['clean'] and not receipt['reference'] and not receipt['prefix_sources']
        assert receipt['replayed']==0 and len(nav)==receipt['requests']==receipt['live'] and nav
        paths=sorted((directory/'nav/requests').glob('[0-9]*.json'))
        assert len(paths)==len(nav)
        for wire,path in zip(nav,paths):
            entry=ab.read(path)
            assert entry['model']==ab.MODEL and entry['status']=='ok' and not entry.get('prefix_replayed')
            assert json_hash(entry['response'])==wire['response_sha256']
    else:
        assert not nav and any((init_dir/f'{stage}-4.json').is_file() for stage in ('stages','plan'))
    return dict(initialization_live=len(init),navigation_live=len(nav),replayed=0,http_attempts=len(posts),
                first_input=init[0]['request_sha256'],first_text=init[0]['text_sha256'])


def run_one(job):
    ds,ident,arm=job
    base=episode_directory(ds,ident,arm)
    directory=base/f'run-{time.time_ns()}'
    directory.mkdir(parents=True,exist_ok=False)
    phase='initialization'
    try:
        data=ab.read(ROOT/'raw'/ds/(ident+'.json'))
        assert json_hash(data)==hashes[ds][ident]
        cohort.call_model=traced_model(directory,phase)
        key=os.environ['DASHSCOPE_API_KEY']
        try:
            if ds=='AVDN':
                ep,options=cohort.avdn_input(directory,ident,(data['agent'],data['context']),key)
            else:
                ep,options=cohort.sat_input(directory,ident,data,key,training)
        except (ValueError,KeyError,TypeError,cohort.ValidationError) as exc:
            init_dir=directory/'initialization'/ident
            if not any((init_dir/f'{stage}-4.json').is_file() for stage in ('stages','plan')):
                raise
            counts=verify_online(directory,ident,initialized=False)
            # Formatting corrections are part of the live policy. Never reroll a legitimate failure.
            result=dict(terminal='initialization_failure',init_error=type(exc).__name__,**counts)
        else:
            row=dict(episode=ep,sat=options,catalog=False)
            public=directory/'input'
            write(public/ds/(ident+'.json'),row)
            phase='navigation'
            import_module('AVDN.tools.llm').call_model=traced_model(directory,phase)
            ab.frozen_worker.__globals__['DATA']=public
            receipt=ab.dispatch_frozen((ds,ident,arm,directory/'nav',None,[],json_hash(row)))
            if not receipt['clean']:
                raise RuntimeError('Navigation transport/tool failure '+str(receipt['http_errors']))
            counts=verify_online(directory,ident,initialized=True)
            result=dict(terminal=receipt['terminal'],initialization_sha256=json_hash([ep['initialization'],options]),
                        **counts)
        result.update(dataset=ds,id=ident,arm=arm,directory=directory.name)
        write(base/'accepted.json',result)
        return dict(clean=True,**result)
    except Exception as exc:
        safe=str(exc).replace(os.environ['DASHSCOPE_API_KEY'],'[redacted]')[:350]
        failed=dict(clean=False,dataset=ds,id=ident,arm=arm,phase=phase,error=type(exc).__name__,detail=safe,
                    directory=directory.name)
        write(directory/'failure.json',failed)
        return failed


def scheduled(plan, pilot):
    cohorts=[(ds,i,ident) for ds,ids in plan['ids'].items() for i,ident in enumerate(ids[:1] if pilot else ids)]
    tasks=[]
    for ds,i,ident in sorted(cohorts,key=lambda row:content_hash(row[-1].encode())):
        # Rotate the order on each route so a single arm is not always sent earliest.
        for offset in range(len(ARMS)):
            arm=ARMS[(i+offset)%len(ARMS)]
            if not (episode_directory(ds,ident,arm)/'accepted.json').is_file():
                tasks.append((ds,ident,arm))
    return tasks


def verify_driver(plan):
    """Permit recorded postflight/scheduling fixes only while the live inference functions stay identical."""
    import ast
    from experiments.history_factorial import immutable
    current=Path(__file__).read_bytes()
    initial=(SOURCES/'experiments/fresh_history_study.py').read_bytes()
    if current==initial:
        return
    def inference(source):
        tree=ast.parse(source)
        names={'episode_directory','content_hash','json_hash','write','append','records',
               'init_worker','traced_model','run_one'}
        return [ast.dump(node) for node in tree.body if isinstance(node,ast.Assign)
                or isinstance(node,ast.FunctionDef) and node.name in names]
    assert inference(initial)==inference(current)
    revision=content_hash(current)
    folder=ROOT/'postflight-revisions'/revision
    immutable(folder/'record.json',dict(initial=plan['inference_files']['fresh_history_study.py'],
        current=revision,model_and_request_functions_identical=True))
    if not (folder/'fresh_history_study.py').exists():
        (folder/'fresh_history_study.py').write_bytes(current)


def recover_completed(jobs):
    """Accept a completed native flight after interruption during offline checking, without calling a model."""
    for ds,ident,arm in jobs:
        base=episode_directory(ds,ident,arm)
        for folder in sorted(base.glob('run-*')):
            if not ab.clean(folder/'nav'):
                continue
            counts=verify_online(folder,ident,initialized=True)
            candidate=ab.read(folder/'input'/ds/(ident+'.json'))
            parsed=json_hash([candidate['episode']['initialization'],candidate['sat']])
            native=ab.read(folder/'nav/verified.json')
            assert (native['dataset'],native['id'],native['policy'])==(ds,ident,arm)
            item=dict(dataset=ds,id=ident,arm=arm,directory=folder.name,terminal=native['terminal'],
                      initialization_sha256=parsed,**counts)
            write(base/'accepted.json',item)
            append(ROOT/'progress.jsonl',dict(clean=True,postflight_recovered=True,**item))
            break


def reconcile_scheduler_log(plan):
    """A worker publishes its accepted receipt before returning it to the scheduler."""
    reported={(r['dataset'],r['id'],r['arm']) for r in records(ROOT/'progress.jsonl') if r['clean']}
    for ds,ids in plan['ids'].items():
        for ident in ids:
            for arm in ARMS:
                receipt=episode_directory(ds,ident,arm)/'accepted.json'
                if (ds,ident,arm) not in reported and receipt.is_file():
                    item=ab.read(receipt)
                    assert (item['dataset'],item['id'],item['arm'])==(ds,ident,arm)
                    append(ROOT/'progress.jsonl',dict(clean=True,drained_worker=True,**item))


def run(pilot,workers, *, worker_initializer=None):
    from filelock import FileLock
    from collections import deque
    plan=ab.read(ROOT/'protocol.json')
    assert tuple(plan['arms'])==ARMS and plan['runtime_sha256']==ab.read(SOURCES/'manifest.json')['runtime']
    for name,checksum in plan['inference_files'].items():
        assert content_hash((SOURCES/'experiments'/name).read_bytes())==checksum
    verify_driver(plan)
    if not os.environ.get('DASHSCOPE_API_KEY'):
        os.environ['DASHSCOPE_API_KEY']=getpass.getpass('Qwen credential: ').strip()
    for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[variable]='1'
    os.environ['GDAL_CACHEMAX']='64'
    with FileLock(str(ROOT/'scheduler.lock'),timeout=0):
        reconcile_scheduler_log(plan)
        recover_completed(scheduled(plan,pilot))
        jobs=deque(scheduled(plan,pilot))
        retries=Counter()
        total=len(jobs)
        finished=0
        print('Independent online episodes scheduled',total,flush=True)
        with ProcessPoolExecutor(workers,initializer=worker_initializer or init_worker) as pool:
            active={}
            while jobs or active:
                control=ROOT/'parallelism.json'
                target=ab.read(control)['submit_workers'] if control.is_file() else workers
                if not isinstance(target,int) or target < 0:
                    raise ValueError('submit_workers must be nonnegative')
                if target==0 and not active:
                    print('Drained all in-flight trajectories',flush=True)
                    return
                while jobs and len(active)<min(target,workers):
                    job=jobs.popleft()
                    active[pool.submit(run_one,job)]=job
                ready,_=wait(active,return_when=FIRST_COMPLETED)
                for future in ready:
                    job=active.pop(future)
                    item=future.result()
                    append(ROOT/'progress.jsonl',item)
                    if item['clean']:
                        finished+=1
                        if finished%25==0 or pilot:
                            print('Verified',finished,'/',total,flush=True)
                    else:
                        retries[job]+=1
                        print('Incomplete attempt',item['phase'],item['error'],item['detail'],flush=True)
                        if (item['error'] in ('AssertionError','TypeError','NameError','ImportError')
                                or retries[job]>=3 or any(str(code) in item['detail'] for code in (401,402,403))):
                            raise RuntimeError('Repeated or access-related failure; see recorded attempt')
                        jobs.append(job)


def audit(pilot, *, truth_root=None, prior_prefix=True):
    from collections import defaultdict
    from shapely.geometry import Polygon
    from navcore.metrics import avdn_success
    plan=ab.read(ROOT/'protocol.json')
    if truth_root is None:
        truth_root = ab.REPO/'out/target_evidence_20261127/scoring'
    rows={ds:[] for ds in DS}
    differences={}
    totals=Counter()
    excluded=Counter()
    seen_calls=set()
    for ds in DS:
        first_text_changes=semantic_changes=0
        matched_navigation=changed_navigation=0
        ids=plan['ids'][ds][:1] if pilot else plan['ids'][ds]
        for ident in ids:
            truth=ab.read(truth_root/ds/(ident+'.json'))['truth']
            inputs,texts,parses=set(),set(),set()
            choices={}
            common_navigation=defaultdict(lambda:defaultdict(set))
            for arm in ARMS:
                base=episode_directory(ds,ident,arm)
                row=ab.read(base/'accepted.json')
                assert (row['dataset'],row['id'],row['arm']) == (ds,ident,arm)
                directory=base/row['directory']
                for other in base.glob('run-*'):
                    if other!=directory:
                        excluded['attempt_directories']+=1
                        excluded['recorded_http_attempts']+=len(records(other/'http.jsonl'))
                        excluded['recorded_online_answers']+=len(records(other/'answers.jsonl'))
                ok=row['terminal']!='initialization_failure'
                counts=verify_online(directory,ident,initialized=ok)
                assert all(counts[k]==row[k] for k in counts)
                answers=records(directory/'answers.jsonl')
                ids_used={r['id'] for r in answers}
                assert not seen_calls.intersection(ids_used)
                seen_calls.update(ids_used)
                for answer in answers:
                    if answer['phase']=='navigation':
                        common_navigation[answer['request_sha256']][arm].add(answer['text_sha256'])
                for k in ('initialization_live','navigation_live','replayed','http_attempts'):
                    totals[k]+=counts[k]
                inputs.add(counts['first_input'])
                texts.add(counts['first_text'])
                parses.add(row.get('initialization_sha256','failure'))
                success=False
                value=None
                if ok:
                    result=ab.read(directory/'nav/result.json')
                    assert result['termination']==row['terminal']
                    if ds=='AVDN':
                        region=Polygon(result['final']['evaluation_polygon_xy_m']) if result['final'] else Polygon()
                        target=Polygon(truth)
                        value=region.intersection(target).area/region.union(target).area
                        success=avdn_success(value)
                    else:
                        value=math.dist(result['actual_stop_xy_m'],truth)
                        success=row['terminal']=='confirmed_final' and value<=30
                choices[arm]=dict(success=bool(success),value=value,**row)
            assert len(inputs)==1, (ds,ident)
            first_text_changes+=len(texts)>1
            semantic_changes+=len(parses)>1
            for appearances in common_navigation.values():
                if len(appearances)>1:
                    matched_navigation+=1
                    changed_navigation+=len(set.union(*appearances.values()))>1
            rows[ds].append(dict(id=ident,arms=choices))
        differences[ds]=dict(episodes=len(ids),first_answer_differed=first_text_changes,
                             parsed_initialization_differed=semantic_changes,
                             identical_navigation_payloads_across_arms=matched_navigation,
                             differing_texts_on_those_payloads=changed_navigation)
    steps={ds:[ab.paired_counts([r['arms'] for r in episodes],a,b) for a,b in zip(ARMS,ARMS[1:])]
           for ds,episodes in rows.items()}
    against_off={ds:ab.paired_counts([r['arms'] for r in episodes],ARMS[0],ARMS[-1]) for ds,episodes in rows.items()}
    data=dict(datasets=DS,arms=ARMS,steps=steps,calls=totals,excluded_attempts=excluded,
              replicated_initial_inputs=differences,
              every_step_positive=all(r['after']>r['before'] for metrics in steps.values() for r in metrics),
              episodes=rows)
    data['against_off' if ARMS[0]=='off' else 'against_baseline']=against_off
    if not pilot and prior_prefix:
        earlier={ (r['dataset'],r['id']):r['arms'] for r in ab.read(ab.REPO/'out/course_std/scores.json')['episodes']}
        data['prior_prefix_study_vs_fresh']={ds:{
            arm:ab.paired_counts([dict(previous=earlier[ds,r['id']][arm],fresh=r['arms'][arm]) for r in episodes],
                                 'previous','fresh') for arm in ARMS} for ds,episodes in rows.items()}
    write(ROOT/('pilot-audit.json' if pilot else 'result.json'),data)
    print('Verified online calls',dict(totals),'independent initial answers',differences,flush=True)
    print({ds:[s[0]['before'],*[r['after'] for r in s]] for ds,s in steps.items()},flush=True)


def bearing_diagnosis():
    """Partition AVDN by the public eligibility condition of the final camera check."""
    from shapely.geometry import Polygon
    from navcore.geometry import project,square_bbox
    spec = spec_from_file_location('navcore.frozen_bearing', SOURCES/'navcore/history_bearing.py')
    bearing_module = module_from_spec(spec)
    spec.loader.exec_module(bearing_module)
    launch_reference = bearing_module.launch_reference
    fresh=ab.read(ROOT/'result.json')
    previous={r['id']:r['arms'] for r in ab.read(ab.REPO/'out/course_std/scores.json')['episodes'] if r['dataset']=='AVDN'}
    grouped={name:[] for name in ('eligible','ineligible')}
    triggered=Counter()
    comparisons=[]
    for row in fresh['episodes']['AVDN']:
        ident=row['id']
        public=ab.read(ROOT/'raw/AVDN'/(ident+'.json'))['agent']
        group='eligible' if launch_reference(public) else 'ineligible'
        grouped[group].append(row)
        final=row['arms'][ARMS[-1]]
        if final['terminal']!='initialization_failure':
            p=episode_directory('AVDN',ident,ARMS[-1])/final['directory']/'nav'
            if ab.read(p/'verified.json')['interventions'].get('history_course_probe',0):
                triggered[group]+=1
                trace=ab.read(p/'trace.json')
                draft=next(e for e in trace['events'] if e['kind']=='history_course_probe')
                comparison=next(e for e in trace['events'] if e['kind']=='history_forward_comparison')
                truth=Polygon(ab.read(ab.REPO/'out/target_evidence_20261127/scoring/AVDN'/(ident+'.json'))['truth'])
                views={v['view_id']:v for v in trace['views']}
                source=views[draft['provisional_view']]
                assert source['image_size']==[768,768]
                pixels=[x*767/1000 for x in draft['provisional_bbox']]
                provisional=Polygon(project(source['pixel_to_world'],square_bbox(pixels)))
                overlap=provisional.intersection(truth).area/provisional.union(truth).area
                coverage=[Polygon(views[comparison[k]]['world_corners_xy_m']).intersection(truth).area/truth.area
                          for k in ('earlier_view','new_view')]
                comparisons.append(dict(id=ident,unreviewed_draft_iou=overlap,reviewed_final_iou=final['value'],
                                   old_footprint_coverage=coverage[0],new_footprint_coverage=coverage[1]))
    result={group:dict(episodes=len(rows),actual_course_probe=triggered[group],
            fresh=ab.paired_counts([r['arms'] for r in rows],*ARMS[-2:]),
            exact_prefix=ab.paired_counts([previous[r['id']] for r in rows],*ARMS[-2:]))
            for group,rows in grouped.items()}
    assert result['ineligible']['actual_course_probe']==0
    assert result['ineligible']['exact_prefix']['gained']==result['ineligible']['exact_prefix']['lost']==0
    write(ROOT/'avdn-bearing-diagnosis.json',result)
    readout=dict(probes=len(comparisons),unreviewed_draft_above_threshold=sum(r['unreviewed_draft_iou']>.4 for r in comparisons),
        reviewed_final_above_threshold=sum(r['reviewed_final_iou']>.4 for r in comparisons),
        newly_fully_framed=sum(r['old_footprint_coverage']<.999 and r['new_footprint_coverage']>=.999 for r in comparisons),
        successful_among_newly_framed=sum(r['old_footprint_coverage']<.999 and r['new_footprint_coverage']>=.999
                                          and r['reviewed_final_iou']>.4 for r in comparisons),rows=comparisons)
    write(ROOT/'avdn-probe-readout.json',readout)
    print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','audit','diagnose'))
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    if args.action=='prepare':
        prepare()
    elif args.action=='run':
        run(args.pilot,args.workers)
    elif args.action=='diagnose':
        bearing_diagnosis()
    else:
        audit(args.pilot)
